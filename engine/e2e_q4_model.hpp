#ifndef APPLE7_E2E_Q4_MODEL_HPP
#define APPLE7_E2E_Q4_MODEL_HPP

// =============================================================================
// e2e_q4_model.hpp
// Real-weight end-to-end multi-layer GQA Transformer forward + greedy decode
// engine for MLX Q4_G64 .safetensors checkpoints (Qwen2 / Qwen2.5 / Qwen3 /
// Llama-3 family).
//
// Uses the exact Q4G64Block affine dequantization (w = q * scale + bias) and
// kernel-faithful CPU parity ops from cpu_ref_ops.hpp so Metal GPU dispatch in
// engine_host.mm can mirror the exact same layer & KV-cache layout.
// =============================================================================

#include "cpu_ref_ops.hpp"
#include "q4_types.h"
#include "safetensors_loader.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <limits>
#include <string>
#include <vector>

namespace a7 {

enum class E2eKvFormat {
    Q8_G32,
    FP32,
    FP16
};

inline const char* e2e_kv_format_name(E2eKvFormat f) {
    switch (f) {
        case E2eKvFormat::Q8_G32: return "Q8_G32";
        case E2eKvFormat::FP32:   return "FP32";
        case E2eKvFormat::FP16:   return "FP16";
    }
    return "UNKNOWN";
}


// -----------------------------------------------------------------------------
// Prompt token-ID helpers (shared by engine_host.mm and model_runner.cpp)
// -----------------------------------------------------------------------------
// 64-bit FNV-1a over the exact uint32_t token IDs, each serialized as 4
// little-endian bytes. offset = 0xcbf29ce484222325, prime = 0x100000001b3.
inline uint64_t fnv1a64_prompt_ids(const std::vector<uint32_t>& ids) {
    uint64_t h = 0xcbf29ce484222325ULL;
    for (uint32_t id : ids) {
        for (uint32_t b = 0; b < 4u; ++b) {
            h ^= static_cast<uint64_t>((id >> (8u * b)) & 0xFFu);
            h *= 0x100000001b3ULL;
        }
    }
    return h;
}

inline std::string fnv1a64_prompt_ids_hex(const std::vector<uint32_t>& ids) {
    char buf[17];
    std::snprintf(buf, sizeof(buf), "%016llx", static_cast<unsigned long long>(fnv1a64_prompt_ids(ids)));
    return std::string(buf);
}

// Parse comma- and/or whitespace-separated unsigned integer token IDs.
inline bool parse_prompt_ids_text(const std::string& text, std::vector<uint32_t>& out, std::string& err) {
    size_t i = 0;
    const size_t n = text.size();
    while (i < n) {
        const char c = text[i];
        if (c == ',' || c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v') {
            ++i;
            continue;
        }
        if (c < '0' || c > '9') {
            err = std::string("invalid character '") + c + "' in prompt token ids";
            return false;
        }
        uint64_t v = 0u;
        while (i < n && text[i] >= '0' && text[i] <= '9') {
            v = v * 10u + static_cast<uint64_t>(text[i] - '0');
            if (v > 0xFFFFFFFFULL) {
                err = "prompt token id exceeds uint32 range";
                return false;
            }
            ++i;
        }
        if (i < n) {
            const char d = text[i];
            if (!(d == ',' || d == ' ' || d == '\t' || d == '\n' || d == '\r' || d == '\f' || d == '\v')) {
                err = std::string("invalid character '") + d + "' after prompt token id";
                return false;
            }
        }
        out.push_back(static_cast<uint32_t>(v));
    }
    return true;
}

inline bool read_prompt_ids_file(const std::string& path, std::vector<uint32_t>& out, std::string& err) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        err = "failed to open --prompt-ids-file: " + path;
        return false;
    }
    std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    return parse_prompt_ids_text(text, out, err);
}

// Resolve the E2E prompt from --prompt-ids / --prompt-ids-file / --prefill-len.
//   - --prompt-ids and --prompt-ids-file are mutually exclusive.
//   - Explicit prompt ids are NEVER tiled or truncated: if --prefill-len is also
//     given, it must equal the explicit prompt length, else an error is returned.
//   - If ONLY --prefill-len N is given, a deterministic synthetic prompt of N
//     tokens is generated: ids[i] = 100 + (i % 997) (prompt_source="synthetic_prefill_len").
inline bool resolve_e2e_prompt_ids(const std::string& prompt_ids_csv,
                                   const std::string& prompt_ids_file,
                                   bool prefill_len_set,
                                   uint32_t prefill_len,
                                   std::vector<uint32_t>& out,
                                   std::string& prompt_source,
                                   std::string& err) {
    out.clear();
    const bool have_csv = !prompt_ids_csv.empty();
    const bool have_file = !prompt_ids_file.empty();
    if (have_csv && have_file) {
        err = "--prompt-ids and --prompt-ids-file are mutually exclusive";
        return false;
    }
    if (have_csv) {
        if (!parse_prompt_ids_text(prompt_ids_csv, out, err)) return false;
        prompt_source = "prompt_ids";
    } else if (have_file) {
        if (!read_prompt_ids_file(prompt_ids_file, out, err)) return false;
        prompt_source = "prompt_ids_file";
    }
    if (have_csv || have_file) {
        if (out.empty()) {
            err = "explicit prompt token ids are empty";
            return false;
        }
        if (prefill_len_set && static_cast<size_t>(prefill_len) != out.size()) {
            err = "--prefill-len " + std::to_string(prefill_len) + " does not match explicit prompt length " +
                  std::to_string(out.size()) + " (explicit prompt ids are never tiled or truncated)";
            return false;
        }
        return true;
    }
    if (prefill_len_set) {
        if (prefill_len == 0u) {
            err = "--prefill-len must be >= 1";
            return false;
        }
        out.resize(prefill_len);
        for (uint32_t i = 0; i < prefill_len; ++i) out[i] = 100u + (i % 997u);
        prompt_source = "synthetic_prefill_len";
        return true;
    }
    err = "--prompt-ids, --prompt-ids-file, or --prefill-len must specify at least one token";
    return false;
}


// KV-cache sequence capacity for E2E runs (engine_host.mm Metal + model_runner.cpp CPU).
// Teacher-forced mode feeds up to tf_len tokens after the prompt (tf_len - 1 forwards),
// which can exceed --max-new-tokens (e.g. --max-new-tokens 1 with N_tf = 50), so the
// continuation length is max(max_new_tokens, tf_len). Non-teacher-forced runs pass
// tf_len = 0 and get the original prompt_len + max_new_tokens + safety_margin.
inline size_t compute_kv_max_seq(size_t prompt_len,
                                size_t max_new_tokens,
                                size_t tf_len,
                                size_t safety_margin = 16u) {
    const size_t continuation = std::max<size_t>(max_new_tokens, tf_len);
    return prompt_len + continuation + safety_margin;
}

// Resolve teacher-forced continuation token IDs from CSV or file.
//   - --teacher-force-ids / --teacher-forced-ids and --teacher-force-ids-file / --teacher-forced-ids-file
//     are mutually exclusive.
inline bool resolve_teacher_forced_ids(const std::string& tf_csv,
                                       const std::string& tf_file,
                                       std::vector<uint32_t>& out,
                                       std::string& err) {
    out.clear();
    const bool have_csv  = !tf_csv.empty();
    const bool have_file = !tf_file.empty();
    if (have_csv && have_file) {
        err = "--teacher-forced-ids and --teacher-forced-ids-file are mutually exclusive";
        return false;
    }
    if (have_csv) {
        if (!parse_prompt_ids_text(tf_csv, out, err)) return false;
    } else if (have_file) {
        std::ifstream in(tf_file, std::ios::binary);
        if (!in) {
            err = "failed to open --teacher-forced-ids-file: " + tf_file;
            return false;
        }
        std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        if (!parse_prompt_ids_text(text, out, err)) return false;
    } else {
        return true;
    }
    if (out.empty()) {
        err = "teacher-forced token ids are empty";
        return false;
    }
    return true;
}

struct E2eLayerWeights {
    std::vector<uint16_t> input_ln;
    std::vector<uint16_t> post_attn_ln;

    MlxQ4Layer q_proj;
    MlxQ4Layer k_proj;
    MlxQ4Layer v_proj;
    MlxQ4Layer o_proj;

    // Optional additive biases (present in Qwen2 / Qwen2.5)
    std::vector<float> q_bias;
    std::vector<float> k_bias;
    std::vector<float> v_bias;

    // Optional per-head QK-norm weights (present in Qwen3)
    std::vector<uint16_t> q_norm;
    std::vector<uint16_t> k_norm;

    MlxQ4Layer gate_proj;
    MlxQ4Layer up_proj;
    MlxQ4Layer down_proj;
};

struct E2eKvLayerCache {
    // Q8_G32 native engine KV cache: [n_kv_heads, max_seq_len, head_dim / 32]
    std::vector<Q8G32Block> k_q8;
    std::vector<Q8G32Block> v_q8;
    // FP32 reference KV cache: [n_kv_heads, max_seq_len, head_dim]
    std::vector<float> k_f32;
    std::vector<float> v_f32;
    // Plain IEEE-754 FP16 KV cache: [n_kv_heads, max_seq_len, head_dim]
    std::vector<uint16_t> k_f16;
    std::vector<uint16_t> v_f16;
};

// Kernel-faithful factored Q4_G64 GEMV matching sim_q4_g64_gemv_f16 lane-by-lane
// math, with x_f16 pre-decoded once to float for CPU speed and optional FP32 bias.
inline void q4_g64_gemv_f16_bias(
    const MlxQ4Layer& layer,
    const uint16_t* x_f16,
    const float* bias_f32,
    uint16_t* y_f16,
    float* y_f32_opt = nullptr
) {
    const uint32_t M = layer.N;
    const uint32_t K = layer.K;
    const uint32_t nb = K / A7_Q4_GROUP_SIZE;
    std::vector<float> x_f(K);
    for (uint32_t k = 0; k < K; ++k) {
        x_f[k] = f16_to_f32(x_f16[k]);
    }

    const Q4G64Block* W = layer.blocks.data();
    for (uint32_t r = 0; r < M; ++r) {
        const Q4G64Block* row = W + static_cast<size_t>(r) * nb;
        float lane_acc[32] = {0.0f};
        for (uint32_t b = 0; b < nb; ++b) {
            const float scale = f16_to_f32(row[b].scale);
            const float bias  = f16_to_f32(row[b].bias);
            const float* xb   = x_f.data() + static_cast<size_t>(b) * A7_Q4_GROUP_SIZE;
            const uint8_t* qs = row[b].qs;
            for (uint32_t lane = 0; lane < 32u; ++lane) {
                const float x0 = xb[2u * lane];
                const float x1 = xb[2u * lane + 1u];
                const float sum_x = x0 + x1;
                const uint8_t p = qs[lane];
                const float q0 = static_cast<float>(p & 0x0Fu);
                const float q1 = static_cast<float>(p >> 4u);
                const float dot_q = std::fma(q0, x0, q1 * x1);
                lane_acc[lane] = std::fma(scale, dot_q, std::fma(bias, sum_x, lane_acc[lane]));
            }
        }
        float total = 0.0f;
        for (uint32_t lane = 0; lane < 32u; ++lane) {
            total += lane_acc[lane];
        }
        if (bias_f32 != nullptr) {
            total += bias_f32[r];
        }
        if (y_f32_opt != nullptr) {
            y_f32_opt[r] = total;
        }
        if (y_f16 != nullptr) {
            y_f16[r] = f32_to_f16(total);
        }
    }
}

inline bool load_tensor_as_f16(const SafetensorsArchive& archive,
                               const std::string& name,
                               std::vector<uint16_t>& out,
                               std::string& err) {
    const TensorInfo* ti = archive.find(name);
    if (!ti) {
        err = "missing tensor: " + name;
        return false;
    }
    if (ti->dtype == SafetensorsDType::F16) {
        std::vector<uint8_t> raw;
        if (!archive.read_tensor_bytes(name, raw, err)) return false;
        const size_t n = raw.size() / 2u;
        out.resize(n);
        for (size_t i = 0; i < n; ++i) {
            out[i] = static_cast<uint16_t>(raw[2u * i]) |
                     (static_cast<uint16_t>(raw[2u * i + 1u]) << 8u);
        }
        return true;
    }
    std::vector<float> fv;
    if (!archive.read_tensor_f32(name, fv, err)) return false;
    out = vec_f32_to_f16(fv);
    return true;
}

class E2eQ4Model {
public:
    ModelConfigInfo cfg{};
    E2eKvFormat kv_fmt = E2eKvFormat::Q8_G32;
    int32_t split_kv_mode = 0; // 0/1 = serial, -1 = auto, >1 = explicit N splits
    uint32_t max_seq_len = 512u;
    SafetensorsIoStats load_io_stats;
    uint64_t total_packed_q4_bytes = 0u;

    // Embeddings & LM head (Q4_G64 or unquantized F16 fallback)
    bool embed_is_q4 = false;
    MlxQ4Layer embed_q4;
    std::vector<uint16_t> embed_f16;

    bool tied_lm_head = true;
    bool lm_head_is_q4 = false;
    MlxQ4Layer lm_head_q4;
    std::vector<uint16_t> lm_head_f16;

    std::vector<E2eLayerWeights> layers;
    std::vector<uint16_t> final_norm;
    std::vector<E2eKvLayerCache> kv_caches;

    bool load(const std::string& checkpoint_dir,
              uint32_t max_seq,
              E2eKvFormat fmt,
              std::string& err,
              const SafetensorsLoadOptions& load_opts = default_safetensors_load_options(),
              int32_t split_kv_cfg = 0) {
        const auto t0 = std::chrono::steady_clock::now();
        split_kv_mode = split_kv_cfg;
        load_io_stats = SafetensorsIoStats{};
        kv_fmt = fmt;
        max_seq_len = max_seq;
        total_packed_q4_bytes = 0u;

        if (!load_model_config(checkpoint_dir, cfg, err)) return false;
        if (cfg.hidden_size == 0u || cfg.num_hidden_layers == 0u ||
            cfg.num_attention_heads == 0u || cfg.vocab_size == 0u ||
            cfg.head_dim == 0u) {
            err = "incomplete model dimensions in config.json";
            return false;
        }
        if (cfg.quant_bits != 4u || cfg.quant_group_size != 64u) {
            err = "unsupported quantization config (expected bits=4, group_size=64)";
            return false;
        }

        SafetensorsArchive archive(load_opts);
        if (!archive.open(checkpoint_dir, err)) return false;

        // Load embed_tokens
        if (archive.find("model.embed_tokens.scales") != nullptr) {
            embed_is_q4 = true;
            if (!load_mlx_q4_g64_layer(archive, "model.embed_tokens", embed_q4, err)) return false;
            total_packed_q4_bytes += static_cast<uint64_t>(embed_q4.blocks.size()) * sizeof(Q4G64Block);
        } else {
            embed_is_q4 = false;
            if (!load_tensor_as_f16(archive, "model.embed_tokens.weight", embed_f16, err)) return false;
        }

        // Load lm_head (or tie to embed_tokens)
        if (archive.find("lm_head.weight") != nullptr) {
            tied_lm_head = false;
            if (archive.find("lm_head.scales") != nullptr) {
                lm_head_is_q4 = true;
                if (!load_mlx_q4_g64_layer(archive, "lm_head", lm_head_q4, err)) return false;
                total_packed_q4_bytes += static_cast<uint64_t>(lm_head_q4.blocks.size()) * sizeof(Q4G64Block);
            } else {
                lm_head_is_q4 = false;
                if (!load_tensor_as_f16(archive, "lm_head.weight", lm_head_f16, err)) return false;
            }
        } else {
            tied_lm_head = true;
            lm_head_is_q4 = embed_is_q4;
        }

        // Load final norm
        if (!load_tensor_as_f16(archive, "model.norm.weight", final_norm, err)) return false;

        // Load all transformer layers
        layers.clear();
        layers.resize(cfg.num_hidden_layers);
        for (uint32_t l = 0; l < cfg.num_hidden_layers; ++l) {
            const std::string pfx = "model.layers." + std::to_string(l) + ".";
            E2eLayerWeights& lw = layers[l];

            if (!load_tensor_as_f16(archive, pfx + "input_layernorm.weight", lw.input_ln, err)) return false;
            if (!load_tensor_as_f16(archive, pfx + "post_attention_layernorm.weight", lw.post_attn_ln, err)) return false;

            auto load_q4 = [&](const std::string& sub, MlxQ4Layer& dst) -> bool {
                if (!load_mlx_q4_g64_layer(archive, pfx + sub, dst, err)) return false;
                total_packed_q4_bytes += static_cast<uint64_t>(dst.blocks.size()) * sizeof(Q4G64Block);
                return true;
            };

            if (!load_q4("self_attn.q_proj", lw.q_proj)) return false;
            if (!load_q4("self_attn.k_proj", lw.k_proj)) return false;
            if (!load_q4("self_attn.v_proj", lw.v_proj)) return false;
            if (!load_q4("self_attn.o_proj", lw.o_proj)) return false;
            if (!load_q4("mlp.gate_proj",    lw.gate_proj)) return false;
            if (!load_q4("mlp.up_proj",      lw.up_proj)) return false;
            if (!load_q4("mlp.down_proj",    lw.down_proj)) return false;

            if (archive.find(pfx + "self_attn.q_proj.bias") != nullptr) {
                if (!archive.read_tensor_f32(pfx + "self_attn.q_proj.bias", lw.q_bias, err)) return false;
            }
            if (archive.find(pfx + "self_attn.k_proj.bias") != nullptr) {
                if (!archive.read_tensor_f32(pfx + "self_attn.k_proj.bias", lw.k_bias, err)) return false;
            }
            if (archive.find(pfx + "self_attn.v_proj.bias") != nullptr) {
                if (!archive.read_tensor_f32(pfx + "self_attn.v_proj.bias", lw.v_bias, err)) return false;
            }
            if (archive.find(pfx + "self_attn.q_norm.weight") != nullptr) {
                if (!load_tensor_as_f16(archive, pfx + "self_attn.q_norm.weight", lw.q_norm, err)) return false;
            }
            if (archive.find(pfx + "self_attn.k_norm.weight") != nullptr) {
                if (!load_tensor_as_f16(archive, pfx + "self_attn.k_norm.weight", lw.k_norm, err)) return false;
            }
        }

        const auto t1 = std::chrono::steady_clock::now();
        load_io_stats = archive.io_stats();
        load_io_stats.load_wall_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        load_io_stats.peak_rss_bytes = get_peak_rss_bytes();

        reset_cache();
        return true;
    }

    size_t kv_cache_bytes_total() const {
        const size_t elems_per_layer = static_cast<size_t>(cfg.num_key_value_heads) * max_seq_len * cfg.head_dim;
        size_t bytes_per_layer_kv = 0u;
        if (kv_fmt == E2eKvFormat::Q8_G32) {
            const size_t n_blk = static_cast<size_t>(cfg.num_key_value_heads) * max_seq_len * (cfg.head_dim / A7_Q8_GROUP_SIZE);
            bytes_per_layer_kv = 2u * n_blk * sizeof(Q8G32Block);
        } else if (kv_fmt == E2eKvFormat::FP16) {
            bytes_per_layer_kv = 2u * elems_per_layer * sizeof(uint16_t);
        } else {
            bytes_per_layer_kv = 2u * elems_per_layer * sizeof(float);
        }
        return static_cast<size_t>(cfg.num_hidden_layers) * bytes_per_layer_kv;
    }

    void reset_cache() {
        kv_caches.clear();
        kv_caches.resize(cfg.num_hidden_layers);
        const uint32_t blocks_per_head = cfg.head_dim / A7_Q8_GROUP_SIZE;
        for (uint32_t l = 0; l < cfg.num_hidden_layers; ++l) {
            if (kv_fmt == E2eKvFormat::Q8_G32) {
                const size_t n_blk = static_cast<size_t>(cfg.num_key_value_heads) * max_seq_len * blocks_per_head;
                kv_caches[l].k_q8.assign(n_blk, Q8G32Block{});
                kv_caches[l].v_q8.assign(n_blk, Q8G32Block{});
            } else if (kv_fmt == E2eKvFormat::FP16) {
                const size_t n_el = static_cast<size_t>(cfg.num_key_value_heads) * max_seq_len * cfg.head_dim;
                kv_caches[l].k_f16.assign(n_el, static_cast<uint16_t>(0u));
                kv_caches[l].v_f16.assign(n_el, static_cast<uint16_t>(0u));
            } else {
                const size_t n_el = static_cast<size_t>(cfg.num_key_value_heads) * max_seq_len * cfg.head_dim;
                kv_caches[l].k_f32.assign(n_el, 0.0f);
                kv_caches[l].v_f32.assign(n_el, 0.0f);
            }
        }
    }

    void embed_lookup(uint32_t token_id, std::vector<uint16_t>& h_f16) const {
        h_f16.resize(cfg.hidden_size);
        if (embed_is_q4) {
            const uint32_t nb = cfg.hidden_size / A7_Q4_GROUP_SIZE;
            const Q4G64Block* row = embed_q4.blocks.data() + static_cast<size_t>(token_id) * nb;
            std::vector<float> tmp(cfg.hidden_size);
            dequantize_q4_g64(row, nb, tmp.data());
            for (uint32_t i = 0; i < cfg.hidden_size; ++i) {
                h_f16[i] = f32_to_f16(tmp[i]);
            }
        } else {
            const uint16_t* row = embed_f16.data() + static_cast<size_t>(token_id) * cfg.hidden_size;
            std::copy(row, row + cfg.hidden_size, h_f16.begin());
        }
    }

    bool forward_token(uint32_t token_id,
                       uint32_t pos,
                       std::vector<float>& logits_out,
                       bool compute_logits) {
        if (token_id >= cfg.vocab_size || pos >= max_seq_len) return false;

        const uint32_t D      = cfg.hidden_size;
        const uint32_t n_h    = cfg.num_attention_heads;
        const uint32_t n_kv   = cfg.num_key_value_heads;
        const uint32_t hd     = cfg.head_dim;
        const uint32_t q_dim  = n_h * hd;
        const uint32_t kv_dim = n_kv * hd;
        const uint32_t inter  = cfg.intermediate_size;
        const float    eps    = static_cast<float>(cfg.rms_norm_eps);
        const float    theta  = static_cast<float>(cfg.rope_theta);

        std::vector<uint16_t> h(D), norm_out(D);
        std::vector<uint16_t> q(q_dim), k(kv_dim), v(kv_dim);
        std::vector<uint16_t> attn_ctx(q_dim), o_out(D);
        std::vector<uint16_t> gate(inter), up(inter), silu_out(inter), mlp_out(D);

        embed_lookup(token_id, h);

        for (uint32_t l = 0; l < cfg.num_hidden_layers; ++l) {
            const E2eLayerWeights& lw = layers[l];
            E2eKvLayerCache& kv = kv_caches[l];

            // 1. Pre-attention RMSNorm
            const RmsNormParams rn_in{D, eps, 0u, 0u};
            sim_rmsnorm_f16_f32(h.data(), nullptr, lw.input_ln.data(), norm_out.data(), rn_in);

            // 2. Q, K, V projections (+ optional Qwen2 biases)
            q4_g64_gemv_f16_bias(lw.q_proj, norm_out.data(), lw.q_bias.empty() ? nullptr : lw.q_bias.data(), q.data());
            q4_g64_gemv_f16_bias(lw.k_proj, norm_out.data(), lw.k_bias.empty() ? nullptr : lw.k_bias.data(), k.data());
            q4_g64_gemv_f16_bias(lw.v_proj, norm_out.data(), lw.v_bias.empty() ? nullptr : lw.v_bias.data(), v.data());

            // Optional per-head QK-norm (Qwen3)
            if (!lw.q_norm.empty()) {
                const RmsNormParams rn_hd{hd, eps, 0u, 0u};
                for (uint32_t hh = 0; hh < n_h; ++hh) {
                    sim_rmsnorm_f16_f32(q.data() + hh * hd, nullptr, lw.q_norm.data(), q.data() + hh * hd, rn_hd);
                }
            }
            if (!lw.k_norm.empty()) {
                const RmsNormParams rn_hd{hd, eps, 0u, 0u};
                for (uint32_t kh = 0; kh < n_kv; ++kh) {
                    sim_rmsnorm_f16_f32(k.data() + kh * hd, nullptr, lw.k_norm.data(), k.data() + kh * hd, rn_hd);
                }
            }

            // 3. RoPE + KV cache append + GQA decode attention
            const uint32_t seq_len = pos + 1u;
            const float attn_scale = 1.0f / std::sqrt(static_cast<float>(hd));

            const RopeKvParams rp{n_h, n_kv, hd, pos, max_seq_len, theta, 1.0f, 0u};
            const uint32_t eff_splits = resolve_split_kv_count(split_kv_mode, seq_len);
            const DecodeAttnParams ap{n_h, n_kv, hd, seq_len, max_seq_len, eff_splits, attn_scale, 0u};

            if (kv_fmt == E2eKvFormat::Q8_G32) {
                sim_rope_kv_quant_append_q8(q.data(), k.data(), v.data(),
                                            kv.k_q8.data(), kv.v_q8.data(), rp);
                sim_decode_attn_q8_split_reduce(q.data(), kv.k_q8.data(), kv.v_q8.data(),
                                                attn_ctx.data(), ap);
            } else if (kv_fmt == E2eKvFormat::FP16) {
                std::vector<float> q_rot(q_dim);
                sim_rope_kv_append_f16(q.data(), k.data(), v.data(),
                                       q_rot.data(), kv.k_f16.data(), kv.v_f16.data(), rp);
                if (eff_splits > 1u) {
                    sim_decode_attn_f16_split_reduce(q_rot.data(), kv.k_f16.data(), kv.v_f16.data(),
                                                     attn_ctx.data(), ap);
                } else {
                    ref_decode_attn_f16_serial(q_rot.data(), kv.k_f16.data(), kv.v_f16.data(),
                                               attn_ctx.data(), ap);
                }
            } else {
                std::vector<float> q_rot(q_dim);
                sim_rope_kv_append_f32(q.data(), k.data(), v.data(),
                                       q_rot.data(), kv.k_f32.data(), kv.v_f32.data(), rp);
                if (eff_splits > 1u) {
                    sim_decode_attn_f32_split_reduce(q_rot.data(), kv.k_f32.data(), kv.v_f32.data(),
                                                     attn_ctx.data(), ap);
                } else {
                    ref_decode_attn_f32_serial(q_rot.data(), kv.k_f32.data(), kv.v_f32.data(),
                                               attn_ctx.data(), ap);
                }
            }

            // 4. Output projection
            q4_g64_gemv_f16_bias(lw.o_proj, attn_ctx.data(), nullptr, o_out.data());

            // 5. Fused residual add (h += o_out) + post-attention RMSNorm
            const RmsNormParams rn_post{D, eps, 1u, 0u};
            sim_rmsnorm_f16_f32(h.data(), o_out.data(), lw.post_attn_ln.data(), norm_out.data(), rn_post);

            // 6. SwiGLU MLP: gate_proj, up_proj, SiLU-mul, down_proj
            q4_g64_gemv_f16_bias(lw.gate_proj, norm_out.data(), nullptr, gate.data());
            q4_g64_gemv_f16_bias(lw.up_proj,   norm_out.data(), nullptr, up.data());
            sim_silu_mul_f16(gate.data(), up.data(), silu_out.data(), inter);
            q4_g64_gemv_f16_bias(lw.down_proj, silu_out.data(), nullptr, mlp_out.data());

            // 7. MLP residual add
            for (uint32_t i = 0; i < D; ++i) {
                h[i] = f32_to_f16(f16_to_f32(h[i]) + f16_to_f32(mlp_out[i]));
            }
        }

        if (!compute_logits) {
            return true;
        }

        // 8. Final RMSNorm + LM Head -> FP32 logits
        const RmsNormParams rn_fin{D, eps, 0u, 0u};
        sim_rmsnorm_f16_f32(h.data(), nullptr, final_norm.data(), norm_out.data(), rn_fin);

        logits_out.resize(cfg.vocab_size);
        const MlxQ4Layer* lm_q4 = tied_lm_head ? &embed_q4 : &lm_head_q4;
        if (lm_head_is_q4) {
            q4_g64_gemv_f16_bias(*lm_q4, norm_out.data(), nullptr, nullptr, logits_out.data());
        } else {
            const std::vector<uint16_t>& lm_f = tied_lm_head ? embed_f16 : lm_head_f16;
            std::vector<float> x_f(D);
            for (uint32_t k = 0; k < D; ++k) x_f[k] = f16_to_f32(norm_out[k]);
            for (uint32_t r = 0; r < cfg.vocab_size; ++r) {
                const uint16_t* row = lm_f.data() + static_cast<size_t>(r) * D;
                float acc = 0.0f;
                for (uint32_t k = 0; k < D; ++k) acc = std::fma(f16_to_f32(row[k]), x_f[k], acc);
                logits_out[r] = acc;
            }
        }
        return true;
    }

    // Chunked batched prefill over C prompt tokens starting at pos0.
    // Feeds directly into the exact same KV cache layout used by forward_token().
    // Only runs final_norm + lm_head on the LAST token (t = C - 1) when compute_last_logits == true.
    bool forward_prefill_chunk(const uint32_t* token_ids,
                               uint32_t chunk_len,
                               uint32_t pos0,
                               std::vector<float>& logits_out,
                               bool compute_last_logits) {
        if (chunk_len == 0u || pos0 + chunk_len > max_seq_len) return false;
        for (uint32_t t = 0; t < chunk_len; ++t) {
            if (token_ids[t] >= cfg.vocab_size) return false;
        }
        if (kv_fmt == E2eKvFormat::Q8_G32) {
            for (uint32_t t = 0; t < chunk_len; ++t) {
                const bool need = compute_last_logits && (t + 1u == chunk_len);
                if (!forward_token(token_ids[t], pos0 + t, logits_out, need)) return false;
            }
            return true;
        }

        const uint32_t C      = chunk_len;
        const uint32_t D      = cfg.hidden_size;
        const uint32_t n_h    = cfg.num_attention_heads;
        const uint32_t n_kv   = cfg.num_key_value_heads;
        const uint32_t hd     = cfg.head_dim;
        const uint32_t q_dim  = n_h * hd;
        const uint32_t kv_dim = n_kv * hd;
        const uint32_t inter  = cfg.intermediate_size;
        const float    eps    = static_cast<float>(cfg.rms_norm_eps);
        const float    theta  = static_cast<float>(cfg.rope_theta);
        const float    attn_scale = 1.0f / std::sqrt(static_cast<float>(hd));

        std::vector<uint16_t> h(static_cast<size_t>(C) * D);
        std::vector<uint16_t> norm_out(static_cast<size_t>(C) * D);
        std::vector<uint16_t> q(static_cast<size_t>(C) * q_dim);
        std::vector<uint16_t> k(static_cast<size_t>(C) * kv_dim);
        std::vector<uint16_t> v(static_cast<size_t>(C) * kv_dim);
        std::vector<float>    q_rot(static_cast<size_t>(C) * q_dim);
        std::vector<uint16_t> attn_ctx(static_cast<size_t>(C) * q_dim);
        std::vector<uint16_t> o_out(static_cast<size_t>(C) * D);
        std::vector<uint16_t> gate(static_cast<size_t>(C) * inter);
        std::vector<uint16_t> up(static_cast<size_t>(C) * inter);
        std::vector<uint16_t> silu_out(static_cast<size_t>(C) * inter);
        std::vector<uint16_t> mlp_out(static_cast<size_t>(C) * D);

        {
            std::vector<uint16_t> row_tmp(D);
            for (uint32_t t = 0; t < C; ++t) {
                embed_lookup(token_ids[t], row_tmp);
                std::copy(row_tmp.begin(), row_tmp.end(), h.data() + static_cast<size_t>(t) * D);
            }
        }

        auto run_gemm = [&](const MlxQ4Layer& w, const uint16_t* x_in, uint16_t* y_out,
                            const std::vector<float>& bias_f32) {
            const Q4GemmParams gp{C, w.N, w.K, w.K / A7_Q4_GROUP_SIZE,
                                  bias_f32.empty() ? 0u : 1u, 0u, 0u, 0u};
            sim_q4_g64_gemm_f16(w.blocks.data(), x_in, y_out, gp,
                                nullptr, bias_f32.empty() ? nullptr : bias_f32.data());
        };
        const std::vector<float> empty_bias;

        for (uint32_t l = 0; l < cfg.num_hidden_layers; ++l) {
            const E2eLayerWeights& lw = layers[l];
            E2eKvLayerCache& kv = kv_caches[l];

            const PrefillRmsNormParams rn_in{D, eps, 0u, C};
            sim_rmsnorm_batch_f16_f32(h.data(), nullptr, lw.input_ln.data(), norm_out.data(), rn_in);

            run_gemm(lw.q_proj, norm_out.data(), q.data(), lw.q_bias);
            run_gemm(lw.k_proj, norm_out.data(), k.data(), lw.k_bias);
            run_gemm(lw.v_proj, norm_out.data(), v.data(), lw.v_bias);

            if (!lw.q_norm.empty()) {
                const PrefillQkNormParams qkn{hd, eps, n_h, C};
                sim_qk_norm_batch_f16(q.data(), lw.q_norm.data(), qkn);
            }
            if (!lw.k_norm.empty()) {
                const PrefillQkNormParams qkn{hd, eps, n_kv, C};
                sim_qk_norm_batch_f16(k.data(), lw.k_norm.data(), qkn);
            }

            const PrefillRopeKvParams rp{n_h, n_kv, hd, pos0, max_seq_len, C, theta, 1.0f};
            const PrefillAttnParams   ap{n_h, n_kv, hd, pos0, C, max_seq_len, attn_scale, 0u};
            if (kv_fmt == E2eKvFormat::FP16) {
                sim_rope_kv_append_batch_f16(q.data(), k.data(), v.data(),
                                             q_rot.data(), kv.k_f16.data(), kv.v_f16.data(), rp);
                sim_prefill_causal_attn_f16(q_rot.data(), kv.k_f16.data(), kv.v_f16.data(),
                                            attn_ctx.data(), ap);
            } else {
                sim_rope_kv_append_batch_f32(q.data(), k.data(), v.data(),
                                             q_rot.data(), kv.k_f32.data(), kv.v_f32.data(), rp);
                sim_prefill_causal_attn_f32(q_rot.data(), kv.k_f32.data(), kv.v_f32.data(),
                                            attn_ctx.data(), ap);
            }

            run_gemm(lw.o_proj, attn_ctx.data(), o_out.data(), empty_bias);

            const PrefillRmsNormParams rn_post{D, eps, 1u, C};
            sim_rmsnorm_batch_f16_f32(h.data(), o_out.data(), lw.post_attn_ln.data(), norm_out.data(), rn_post);

            run_gemm(lw.gate_proj, norm_out.data(), gate.data(), empty_bias);
            run_gemm(lw.up_proj,   norm_out.data(), up.data(),   empty_bias);
            sim_swiglu_batch_f16(gate.data(), up.data(), silu_out.data(), C * inter);
            run_gemm(lw.down_proj, silu_out.data(), mlp_out.data(), empty_bias);

            sim_residual_add_batch_f16(h.data(), mlp_out.data(), C * D);
        }

        if (!compute_last_logits) {
            return true;
        }

        std::vector<uint16_t> last_norm(D);
        const RmsNormParams rn_fin{D, eps, 0u, 0u};
        sim_rmsnorm_f16_f32(h.data() + static_cast<size_t>(C - 1u) * D, nullptr,
                            final_norm.data(), last_norm.data(), rn_fin);

        logits_out.resize(cfg.vocab_size);
        const MlxQ4Layer* lm_q4 = tied_lm_head ? &embed_q4 : &lm_head_q4;
        if (lm_head_is_q4) {
            q4_g64_gemv_f16_bias(*lm_q4, last_norm.data(), nullptr, nullptr, logits_out.data());
        } else {
            const std::vector<uint16_t>& lm_f = tied_lm_head ? embed_f16 : lm_head_f16;
            std::vector<float> x_f(D);
            for (uint32_t j = 0; j < D; ++j) x_f[j] = f16_to_f32(last_norm[j]);
            for (uint32_t r = 0; r < cfg.vocab_size; ++r) {
                const uint16_t* row = lm_f.data() + static_cast<size_t>(r) * D;
                float acc = 0.0f;
                for (uint32_t j = 0; j < D; ++j) acc = std::fma(f16_to_f32(row[j]), x_f[j], acc);
                logits_out[r] = acc;
            }
        }
        return true;
    }
};

inline uint32_t argmax_f32(const std::vector<float>& v, float& out_max) {
    uint32_t best_id = 0u;
    float best_val = -std::numeric_limits<float>::infinity();
    for (uint32_t i = 0; i < static_cast<uint32_t>(v.size()); ++i) {
        if (v[i] > best_val) {
            best_val = v[i];
            best_id = i;
        }
    }
    out_max = best_val;
    return best_id;
}

} // namespace a7

#endif // APPLE7_E2E_Q4_MODEL_HPP
