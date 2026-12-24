#ifndef APPLE7_E2E_MLA_MOE_MODEL_HPP
#define APPLE7_E2E_MLA_MOE_MODEL_HPP

// =============================================================================
// e2e_mla_moe_model.hpp
// Header-only C++17 CPU reference & Q4_G64 end-to-end forward/decode engine for
// DeepSeek-V2-Lite-16B (deepseek_v2):
//   - Absorbed Latent MLA-576 (d_c=512, d_r=64, zero materialized K/V cache)
//   - Explicit Unabsorbed MHA reference path for mathematical parity testing
//   - Hybrid Dense (l < first_k_dense_replace) + Sparse MoE (top-K router +
//     shared expert + routed experts SwiGLU, plus #5 fixed/clamped adaptive K)
//   - Strict non-ternarized kv_b guard (W_UK / W_UV in Q4_G64 or FP32 only)
//   - Safetensors loader supporting both HF per-expert (experts.{e}.*) and
//     stacked MLX (switch_mlp.*) Q4_G64 / FP16 / BF16 / FP32 checkpoints
// =============================================================================

#include "cpu_ref_ops.hpp"
#include "q4_types.h"
#include "safetensors_loader.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(__unix__) || defined(__APPLE__)
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace a7 {

enum class MlaRopeStyle {
    Interleaved, // HF DeepSeekV2Attention default: pairs (2*i, 2*i + 1)
    NeoX         // Split-half pairs (i, i + d_r/2)
};

// -----------------------------------------------------------------------------
// MlaMoeConfig: defaults match DeepSeek-V2-Lite-16B config.json
// -----------------------------------------------------------------------------
struct MlaMoeConfig {
    uint32_t hidden_size            = 2048u;
    uint32_t num_hidden_layers      = 27u;
    uint32_t first_k_dense_replace  = 1u;
    uint32_t num_attention_heads    = 16u;
    uint32_t kv_lora_rank           = 512u;   // d_c
    uint32_t qk_nope_head_dim       = 128u;   // d_nope
    uint32_t qk_rope_head_dim       = 64u;    // d_r
    uint32_t v_head_dim             = 128u;   // d_v
    uint32_t q_lora_rank            = 0u;     // 0 for DeepSeek-V2-Lite; >0 for V2/V3 LoRA Q
    uint32_t n_routed_experts       = 64u;
    uint32_t n_shared_experts       = 2u;
    uint32_t num_experts_per_tok    = 6u;
    uint32_t moe_intermediate_size  = 1408u;
    uint32_t intermediate_size      = 10944u; // Dense MLP intermediate width
    float    routed_scaling_factor  = 1.0f;
    bool     norm_topk_prob         = false;
    float    rms_norm_eps           = 1e-6f;
    float    rope_theta             = 10000.0f;
    float    rope_scale             = 1.0f;
    float    attn_scale             = 0.0f;   // <= 0 => 1 / sqrt(qk_nope_head_dim + qk_rope_head_dim) [* yarn_mscale^2]

    // YaRN RoPE scaling (matches HF transformers DeepseekV2RotaryEmbedding + yarn_apply_mscale)
    bool     use_yarn_rope          = false;
    float    yarn_factor            = 1.0f;
    float    yarn_beta_fast         = 32.0f;
    float    yarn_beta_slow         = 1.0f;
    float    yarn_mscale            = 1.0f;
    float    yarn_mscale_all_dim    = 0.0f;
    uint32_t yarn_original_max_pos  = 4096u;
    bool     yarn_truncate          = true;
    uint32_t vocab_size             = 102400u;
    uint32_t max_seq_len            = 4096u;
    bool     tie_word_embeddings    = false;
    MlaRopeStyle rope_style         = MlaRopeStyle::Interleaved;

    // Optional #5 Adaptive Top-K (fixed/clamped p_thresh only — NO unclamped EMA)
    uint32_t active_k_override      = 0u;     // >0 overrides num_experts_per_tok
    bool     enable_adaptive_topk   = false;
    float    adaptive_p_thresh      = 0.0f;   // Clamped to [0.0f, 1.0f]
    uint32_t adaptive_k_min         = 2u;
    uint32_t adaptive_k_max         = 6u;

    // Strict Wave 5 safety guard: kv_b (W_UK, W_UV) must NEVER be ternarized.
    bool     forbid_ternary_kv_b    = true;

    inline uint32_t q_head_dim() const {
        return qk_nope_head_dim + qk_rope_head_dim;
    }

    inline uint32_t shared_intermediate_size() const {
        return n_shared_experts * moe_intermediate_size;
    }

    static inline float yarn_get_mscale(float scale, float mscale = 1.0f) {
        if (scale <= 1.0f) return 1.0f;
        return 0.1f * mscale * std::log(scale) + 1.0f;
    }

    inline float effective_attn_scale() const {
        if (attn_scale > 0.0f) return attn_scale;
        float s = 1.0f / std::sqrt(static_cast<float>(qk_nope_head_dim + qk_rope_head_dim));
        if (use_yarn_rope && yarn_mscale_all_dim != 0.0f) {
            const float ms = yarn_get_mscale(yarn_factor, yarn_mscale_all_dim);
            s = s * ms * ms;
        }
        return s;
    }

    inline uint32_t effective_max_k() const {
        uint32_t k = (active_k_override > 0u) ? active_k_override : num_experts_per_tok;
        if (enable_adaptive_topk) {
            k = std::max(k, adaptive_k_max);
        }
        return std::min(k, n_routed_experts);
    }

    inline bool validate(std::string& err) const {
        if (!forbid_ternary_kv_b) {
            err = "forbid_ternary_kv_b must remain true (kv_b ternarization is banned)";
            return false;
        }
        if (hidden_size == 0u || num_hidden_layers == 0u ||
            num_attention_heads == 0u || vocab_size == 0u || max_seq_len == 0u) {
            err = "MlaMoeConfig has zero core dimension";
            return false;
        }
        if (kv_lora_rank == 0u || kv_lora_rank > A7_MLA_MAX_DC) {
            err = "kv_lora_rank must be in [1, " + std::to_string(A7_MLA_MAX_DC) + "]";
            return false;
        }
        if (qk_rope_head_dim == 0u || qk_rope_head_dim > A7_MLA_MAX_DR || (qk_rope_head_dim % 2u) != 0u) {
            err = "qk_rope_head_dim must be even and in [2, " + std::to_string(A7_MLA_MAX_DR) + "]";
            return false;
        }
        if (qk_nope_head_dim == 0u || v_head_dim == 0u) {
            err = "qk_nope_head_dim and v_head_dim must be positive";
            return false;
        }
        if (num_hidden_layers > first_k_dense_replace) {
            if (n_routed_experts == 0u || num_experts_per_tok == 0u ||
                num_experts_per_tok > n_routed_experts || moe_intermediate_size == 0u) {
                err = "invalid MoE dimensions for sparse layers";
                return false;
            }
        }
        if (enable_adaptive_topk) {
            if (adaptive_k_min == 0u || adaptive_k_min > adaptive_k_max || adaptive_k_max > n_routed_experts) {
                err = "invalid adaptive_k_min / adaptive_k_max bounds";
                return false;
            }
        }
        return true;
    }
};

// Parse deepseek_v2 config.json using JsonParser from safetensors_loader.hpp
inline bool load_mla_moe_config(const std::string& dir_or_file,
                                MlaMoeConfig& out,
                                std::string& err) {
    out = MlaMoeConfig{};
    const std::string cfg_path = detail::path_is_dir(dir_or_file)
                                     ? detail::join_path(dir_or_file, "config.json")
                                     : dir_or_file;
    std::string text;
    if (!detail::read_file_text(cfg_path, text, err)) return false;

    JsonVal root;
    JsonParser parser(text);
    if (!parser.parse(root, err) || root.kind != JsonVal::Kind::Object) {
        if (err.empty()) err = "config.json root is not a JSON object";
        return false;
    }

    auto get_u32 = [&](const char* k, uint32_t& dst) {
        if (const JsonVal* v = root.get(k)) {
            if (v->kind == JsonVal::Kind::Number && v->nval >= 0.0) {
                dst = static_cast<uint32_t>(v->as_u64(dst));
            }
        }
    };
    auto get_f32 = [&](const char* k, float& dst) {
        if (const JsonVal* v = root.get(k)) {
            if (v->kind == JsonVal::Kind::Number) dst = static_cast<float>(v->nval);
        }
    };
    auto get_bool = [&](const char* k, bool& dst) {
        if (const JsonVal* v = root.get(k)) {
            if (v->kind == JsonVal::Kind::Bool) dst = v->bval;
        }
    };

    get_u32("hidden_size", out.hidden_size);
    get_u32("num_hidden_layers", out.num_hidden_layers);
    get_u32("first_k_dense_replace", out.first_k_dense_replace);
    get_u32("num_attention_heads", out.num_attention_heads);
    get_u32("kv_lora_rank", out.kv_lora_rank);
    get_u32("qk_nope_head_dim", out.qk_nope_head_dim);
    get_u32("qk_rope_head_dim", out.qk_rope_head_dim);
    get_u32("v_head_dim", out.v_head_dim);
    get_u32("q_lora_rank", out.q_lora_rank);
    get_u32("n_routed_experts", out.n_routed_experts);
    get_u32("n_shared_experts", out.n_shared_experts);
    get_u32("num_experts_per_tok", out.num_experts_per_tok);
    get_u32("moe_intermediate_size", out.moe_intermediate_size);
    get_u32("intermediate_size", out.intermediate_size);
    get_f32("routed_scaling_factor", out.routed_scaling_factor);
    get_bool("norm_topk_prob", out.norm_topk_prob);
    get_f32("rms_norm_eps", out.rms_norm_eps);
    get_f32("rope_theta", out.rope_theta);
    get_u32("vocab_size", out.vocab_size);
    get_u32("max_position_embeddings", out.max_seq_len);
    get_bool("tie_word_embeddings", out.tie_word_embeddings);

    const JsonVal* rs = root.get("rope_scaling");
    if (!rs || rs->kind != JsonVal::Kind::Object) rs = root.get("rope_parameters");
    if (rs && rs->kind == JsonVal::Kind::Object) {
        std::string rtype;
        if (const JsonVal* vt = rs->get("type"); vt && vt->kind == JsonVal::Kind::String) rtype = vt->sval;
        if (const JsonVal* vt = rs->get("rope_type"); vt && vt->kind == JsonVal::Kind::String) rtype = vt->sval;
        if (rtype == "yarn") {
            out.use_yarn_rope = true;
            if (const JsonVal* v = rs->get("factor"); v && v->kind == JsonVal::Kind::Number) out.yarn_factor = static_cast<float>(v->nval);
            if (const JsonVal* v = rs->get("beta_fast"); v && v->kind == JsonVal::Kind::Number) out.yarn_beta_fast = static_cast<float>(v->nval);
            if (const JsonVal* v = rs->get("beta_slow"); v && v->kind == JsonVal::Kind::Number) out.yarn_beta_slow = static_cast<float>(v->nval);
            if (const JsonVal* v = rs->get("mscale"); v && v->kind == JsonVal::Kind::Number) out.yarn_mscale = static_cast<float>(v->nval);
            if (const JsonVal* v = rs->get("mscale_all_dim"); v && v->kind == JsonVal::Kind::Number) out.yarn_mscale_all_dim = static_cast<float>(v->nval);
            if (const JsonVal* v = rs->get("original_max_position_embeddings"); v && v->kind == JsonVal::Kind::Number && v->nval > 0.0) {
                out.yarn_original_max_pos = static_cast<uint32_t>(v->as_u64(4096u));
            }
            if (const JsonVal* v = rs->get("truncate"); v && v->kind == JsonVal::Kind::Bool) out.yarn_truncate = v->bval;
        }
    }

    return out.validate(err);
}

// -----------------------------------------------------------------------------
// MlaLinearWeight: unified FP32 or Q4_G64 linear weight [N, K]
//   Never stores ternary weights (enforcing non-ternarized kv_b and clean Q4).
// -----------------------------------------------------------------------------
// RAII read-only memory-mapped safetensors shard (zero-copy 4-bit weight backing)
struct MmapShard {
    void* data = nullptr;
    size_t size = 0u;
    std::string path;

    MmapShard() = default;
    MmapShard(const MmapShard&) = delete;
    MmapShard& operator=(const MmapShard&) = delete;

    ~MmapShard() {
#if defined(__unix__) || defined(__APPLE__)
        if (data && data != MAP_FAILED && size > 0u) {
            ::munmap(data, size);
        }
#endif
        data = nullptr;
        size = 0u;
    }

    inline bool map_file(const std::string& file_path, std::string& err) {
#if defined(__unix__) || defined(__APPLE__)
        const int fd = ::open(file_path.c_str(), O_RDONLY);
        if (fd < 0) {
            err = "mmap open failed: " + file_path;
            return false;
        }
        struct stat st{};
        if (::fstat(fd, &st) != 0 || st.st_size <= 0) {
            ::close(fd);
            err = "mmap fstat failed or empty file: " + file_path;
            return false;
        }
        void* p = ::mmap(nullptr, static_cast<size_t>(st.st_size), PROT_READ, MAP_PRIVATE, fd, 0);
        ::close(fd);
        if (p == MAP_FAILED) {
            err = "mmap failed: " + file_path;
            return false;
        }
        data = p;
        size = static_cast<size_t>(st.st_size);
        path = file_path;
        return true;
#else
        (void)file_path;
        err = "mmap not supported on this platform";
        return false;
#endif
    }

    inline const uint8_t* ptr_at(uint64_t offset, uint64_t len) const {
        if (!data || offset > size || len > size - offset) return nullptr;
        return static_cast<const uint8_t*>(data) + offset;
    }
};

struct MlaLinearWeight {
    uint32_t N = 0u;
    uint32_t K = 0u;
    bool is_q4 = false;
    bool is_mmap_q4 = false;
    MlxQ4Layer q4;                  // valid when is_q4 && !is_mmap_q4
    std::vector<float> f32;         // valid when !is_q4 && !is_mmap_q4 (row-major [N, K])
    const uint8_t*  mmap_qs = nullptr;     // [N, K/2] packed LSB-first nibbles
    const uint8_t*  mmap_scales = nullptr; // [N, K/64] FP16 scales (raw bytes, unaligned-safe)
    const uint8_t*  mmap_biases = nullptr; // [N, K/64] FP16 biases (raw bytes, unaligned-safe)

    static inline uint16_t load_u16_unaligned(const uint8_t* base, size_t idx) {
        uint16_t v = 0u;
        std::memcpy(&v, base + idx * 2u, sizeof(uint16_t));
        return v;
    }

    inline bool empty() const {
        if (N == 0u || K == 0u) return true;
        if (is_mmap_q4) return (mmap_qs == nullptr || mmap_scales == nullptr || mmap_biases == nullptr);
        return is_q4 ? q4.blocks.empty() : f32.empty();
    }

    inline void init_f32(uint32_t rows, uint32_t cols, std::vector<float> data) {
        N = rows;
        K = cols;
        is_q4 = false;
        is_mmap_q4 = false;
        mmap_qs = nullptr;
        mmap_scales = nullptr;
        mmap_biases = nullptr;
        q4 = MlxQ4Layer{};
        f32 = std::move(data);
    }

    inline void init_q4_from_f32(uint32_t rows, uint32_t cols, const float* src) {
        N = rows;
        K = cols;
        is_q4 = true;
        is_mmap_q4 = false;
        mmap_qs = nullptr;
        mmap_scales = nullptr;
        mmap_biases = nullptr;
        f32.clear();
        q4 = MlxQ4Layer{};
        q4.N = rows;
        q4.K = cols;
        const size_t n_blocks = static_cast<size_t>(rows) * (cols / A7_Q4_GROUP_SIZE);
        q4.blocks.resize(n_blocks);
        quantize_q4_g64(src, static_cast<size_t>(rows) * cols, q4.blocks.data());
    }

    inline void init_q4_layer(MlxQ4Layer layer) {
        N = layer.N;
        K = layer.K;
        is_q4 = true;
        is_mmap_q4 = false;
        mmap_qs = nullptr;
        mmap_scales = nullptr;
        mmap_biases = nullptr;
        f32.clear();
        q4 = std::move(layer);
    }

    inline void init_mmap_q4(uint32_t rows, uint32_t cols,
                             const uint8_t* qs_ptr,
                             const uint8_t* scales_ptr,
                             const uint8_t* biases_ptr) {
        N = rows;
        K = cols;
        is_q4 = true;
        is_mmap_q4 = true;
        mmap_qs = qs_ptr;
        mmap_scales = scales_ptr;
        mmap_biases = biases_ptr;
        f32.clear();
        q4 = MlxQ4Layer{};
    }

    inline void dequantize_row_f32(uint32_t row, float* dst) const {
        if (!is_q4) {
            const float* src = f32.data() + static_cast<size_t>(row) * K;
            std::memcpy(dst, src, static_cast<size_t>(K) * sizeof(float));
            return;
        }
        const uint32_t nb = K / A7_Q4_GROUP_SIZE;
        if (is_mmap_q4) {
            const size_t row_grp = static_cast<size_t>(row) * nb;
            const uint8_t* row_qs = mmap_qs + row_grp * 32u;
            for (uint32_t b = 0u; b < nb; ++b) {
                const float scale = f16_to_f32(load_u16_unaligned(mmap_scales, row_grp + b));
                const float bias  = f16_to_f32(load_u16_unaligned(mmap_biases, row_grp + b));
                const uint8_t* qs = row_qs + static_cast<size_t>(b) * 32u;
                float* out_b = dst + static_cast<size_t>(b) * A7_Q4_GROUP_SIZE;
                for (uint32_t j = 0u; j < 32u; ++j) {
                    const uint8_t p = qs[j];
                    out_b[2u * j]      = static_cast<float>(p & 0x0Fu) * scale + bias;
                    out_b[2u * j + 1u] = static_cast<float>(p >> 4u)   * scale + bias;
                }
            }
            return;
        }
        const Q4G64Block* blk = q4.blocks.data() + static_cast<size_t>(row) * nb;
        dequantize_q4_g64(blk, nb, dst);
    }

    inline void dequantize_all_f32(std::vector<float>& dst) const {
        dst.resize(static_cast<size_t>(N) * K);
        if (!is_q4) {
            dst = f32;
            return;
        }
        if (is_mmap_q4) {
            for (uint32_t r = 0u; r < N; ++r) {
                dequantize_row_f32(r, dst.data() + static_cast<size_t>(r) * K);
            }
            return;
        }
        dequantize_q4_g64(q4.blocks.data(), q4.blocks.size(), dst.data());
    }

    inline void dequantize_all_f16(std::vector<uint16_t>& dst) const {
        std::vector<float> tmp;
        dequantize_all_f32(tmp);
        dst = vec_f32_to_f16(tmp);
    }

    // Kernel-faithful factored matvec: y[r] = dot(W[r], x)
    inline void matvec(const float* x, float* y) const {
        if (!is_q4) {
            for (uint32_t r = 0u; r < N; ++r) {
                const float* row = f32.data() + static_cast<size_t>(r) * K;
                float acc = 0.0f;
                for (uint32_t c = 0u; c < K; ++c) {
                    acc = std::fma(row[c], x[c], acc);
                }
                y[r] = acc;
            }
            return;
        }
        const uint32_t nb = K / A7_Q4_GROUP_SIZE;
        if (is_mmap_q4) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (N >= 256u)
#endif
            for (uint32_t r = 0u; r < N; ++r) {
                const size_t row_grp = static_cast<size_t>(r) * nb;
                const uint8_t* row_qs = mmap_qs + row_grp * 32u;
                float lane_acc[32] = {0.0f};
                for (uint32_t b = 0u; b < nb; ++b) {
                    const float scale = f16_to_f32(load_u16_unaligned(mmap_scales, row_grp + b));
                    const float bias  = f16_to_f32(load_u16_unaligned(mmap_biases, row_grp + b));
                    const float* xb   = x + static_cast<size_t>(b) * A7_Q4_GROUP_SIZE;
                    const uint8_t* qs = row_qs + static_cast<size_t>(b) * 32u;
                    for (uint32_t lane = 0u; lane < 32u; ++lane) {
                        const float x0 = xb[2u * lane];
                        const float x1 = xb[2u * lane + 1u];
                        const uint8_t p = qs[lane];
                        const float q0 = static_cast<float>(p & 0x0Fu);
                        const float q1 = static_cast<float>(p >> 4u);
                        const float dot_q = std::fma(q0, x0, q1 * x1);
                        lane_acc[lane] = std::fma(scale, dot_q, std::fma(bias, x0 + x1, lane_acc[lane]));
                    }
                }
                float total = 0.0f;
                for (uint32_t lane = 0u; lane < 32u; ++lane) total += lane_acc[lane];
                y[r] = total;
            }
            return;
        }
        const Q4G64Block* W = q4.blocks.data();
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (N >= 256u)
#endif
        for (uint32_t r = 0u; r < N; ++r) {
            const Q4G64Block* row = W + static_cast<size_t>(r) * nb;
            float lane_acc[32] = {0.0f};
            for (uint32_t b = 0u; b < nb; ++b) {
                const float scale = f16_to_f32(row[b].scale);
                const float bias  = f16_to_f32(row[b].bias);
                const float* xb   = x + static_cast<size_t>(b) * A7_Q4_GROUP_SIZE;
                const uint8_t* qs = row[b].qs;
                for (uint32_t lane = 0u; lane < 32u; ++lane) {
                    const float x0 = xb[2u * lane];
                    const float x1 = xb[2u * lane + 1u];
                    const uint8_t p = qs[lane];
                    const float q0 = static_cast<float>(p & 0x0Fu);
                    const float q1 = static_cast<float>(p >> 4u);
                    const float dot_q = std::fma(q0, x0, q1 * x1);
                    lane_acc[lane] = std::fma(scale, dot_q, std::fma(bias, x0 + x1, lane_acc[lane]));
                }
            }
            float total = 0.0f;
            for (uint32_t lane = 0u; lane < 32u; ++lane) total += lane_acc[lane];
            y[r] = total;
        }
    }

    // Transposed matvec over a contiguous row slice [row_begin, row_begin + n_rows):
    //   y[c] = sum_{i=0}^{n_rows-1} W[row_begin + i, c] * x[i]   for c in [0, K)
    // Used by Absorbed MLA query projection: q_abs[h] = W_UK[h]^T @ q_nope[h].
    inline void matvec_transpose_slice(uint32_t row_begin, uint32_t n_rows,
                                       const float* x, float* y) const {
        std::fill(y, y + K, 0.0f);
        if (!is_q4) {
            for (uint32_t i = 0u; i < n_rows; ++i) {
                const float xv = x[i];
                const float* row = f32.data() + static_cast<size_t>(row_begin + i) * K;
                for (uint32_t c = 0u; c < K; ++c) {
                    y[c] = std::fma(row[c], xv, y[c]);
                }
            }
            return;
        }
        std::vector<float> row_buf(K);
        for (uint32_t i = 0u; i < n_rows; ++i) {
            const float xv = x[i];
            dequantize_row_f32(row_begin + i, row_buf.data());
            for (uint32_t c = 0u; c < K; ++c) {
                y[c] = std::fma(row_buf[c], xv, y[c]);
            }
        }
    }

    // Matvec over a contiguous row slice [row_begin, row_begin + n_rows):
    //   y[i] = dot(W[row_begin + i], x)   for i in [0, n_rows)
    // Used by Absorbed MLA value projection: o_head[h] = W_UV[h] @ o_latent[h].
    inline void matvec_slice(uint32_t row_begin, uint32_t n_rows,
                             const float* x, float* y) const {
        if (!is_q4) {
            for (uint32_t i = 0u; i < n_rows; ++i) {
                const float* row = f32.data() + static_cast<size_t>(row_begin + i) * K;
                float acc = 0.0f;
                for (uint32_t c = 0u; c < K; ++c) {
                    acc = std::fma(row[c], x[c], acc);
                }
                y[i] = acc;
            }
            return;
        }
        const uint32_t nb = K / A7_Q4_GROUP_SIZE;
        if (is_mmap_q4) {
            for (uint32_t i = 0u; i < n_rows; ++i) {
                const size_t row_grp = static_cast<size_t>(row_begin + i) * nb;
                const uint8_t* row_qs = mmap_qs + row_grp * 32u;
                float lane_acc[32] = {0.0f};
                for (uint32_t b = 0u; b < nb; ++b) {
                    const float scale = f16_to_f32(load_u16_unaligned(mmap_scales, row_grp + b));
                    const float bias  = f16_to_f32(load_u16_unaligned(mmap_biases, row_grp + b));
                    const float* xb   = x + static_cast<size_t>(b) * A7_Q4_GROUP_SIZE;
                    const uint8_t* qs = row_qs + static_cast<size_t>(b) * 32u;
                    for (uint32_t lane = 0u; lane < 32u; ++lane) {
                        const float x0 = xb[2u * lane];
                        const float x1 = xb[2u * lane + 1u];
                        const uint8_t p = qs[lane];
                        const float q0 = static_cast<float>(p & 0x0Fu);
                        const float q1 = static_cast<float>(p >> 4u);
                        const float dot_q = std::fma(q0, x0, q1 * x1);
                        lane_acc[lane] = std::fma(scale, dot_q, std::fma(bias, x0 + x1, lane_acc[lane]));
                    }
                }
                float total = 0.0f;
                for (uint32_t lane = 0u; lane < 32u; ++lane) total += lane_acc[lane];
                y[i] = total;
            }
            return;
        }
        const Q4G64Block* W = q4.blocks.data();
        for (uint32_t i = 0u; i < n_rows; ++i) {
            const Q4G64Block* row = W + static_cast<size_t>(row_begin + i) * nb;
            float lane_acc[32] = {0.0f};
            for (uint32_t b = 0u; b < nb; ++b) {
                const float scale = f16_to_f32(row[b].scale);
                const float bias  = f16_to_f32(row[b].bias);
                const float* xb   = x + static_cast<size_t>(b) * A7_Q4_GROUP_SIZE;
                const uint8_t* qs = row[b].qs;
                for (uint32_t lane = 0u; lane < 32u; ++lane) {
                    const float x0 = xb[2u * lane];
                    const float x1 = xb[2u * lane + 1u];
                    const uint8_t p = qs[lane];
                    const float q0 = static_cast<float>(p & 0x0Fu);
                    const float q1 = static_cast<float>(p >> 4u);
                    const float dot_q = std::fma(q0, x0, q1 * x1);
                    lane_acc[lane] = std::fma(scale, dot_q, std::fma(bias, x0 + x1, lane_acc[lane]));
                }
            }
            float total = 0.0f;
            for (uint32_t lane = 0u; lane < 32u; ++lane) total += lane_acc[lane];
            y[i] = total;
        }
    }
};

// -----------------------------------------------------------------------------
// Layer & Model Weight Structs
// -----------------------------------------------------------------------------
struct MlaAttnWeights {
    // Q projection: either direct q_proj (q_lora_rank == 0) or LoRA q_a + q_a_ln + q_b
    MlaLinearWeight q_proj;
    MlaLinearWeight q_a_proj;
    std::vector<float> q_a_layernorm;
    MlaLinearWeight q_b_proj;

    // Compressed KV projection: [d_c + d_r, hidden_size]
    MlaLinearWeight kv_a_proj_with_mqa;
    std::vector<float> kv_a_layernorm; // [d_c]

    // Absorbed MLA projections split from kv_b_proj ([n_heads*(d_nope+d_v), d_c]):
    //   W_UK: [n_heads * d_nope, d_c]  (Q4_G64 or FP32 — NEVER ternarized!)
    //   W_UV: [n_heads * d_v,    d_c]  (Q4_G64 or FP32 — NEVER ternarized!)
    MlaLinearWeight W_UK;
    MlaLinearWeight W_UV;

    MlaLinearWeight o_proj; // [hidden_size, n_heads * d_v]
};

struct DenseMlpWeights {
    MlaLinearWeight gate_proj; // [inter, hidden]
    MlaLinearWeight up_proj;   // [inter, hidden]
    MlaLinearWeight down_proj; // [hidden, inter]
};

struct SparseMoEWeights {
    MlaLinearWeight gate;            // Router [n_routed_experts, hidden]
    bool has_shared_experts = false;
    DenseMlpWeights shared_experts;  // Fused shared expert MLP [n_shared * moe_inter]
    std::vector<DenseMlpWeights> experts; // [n_routed_experts]
};

struct MlaMoeLayerWeights {
    std::vector<float> input_layernorm;          // [hidden_size]
    std::vector<float> post_attention_layernorm; // [hidden_size]
    MlaAttnWeights attn;
    bool is_moe = false;
    DenseMlpWeights dense_mlp;
    SparseMoEWeights moe;
};

// Compressed Latent MLA-576 KV Cache: stores ONLY (c_kv[d_c], k_pe[d_r]) per token
struct MlaLatentKvCache {
    uint32_t max_seq_len = 0u;
    uint32_t d_c = 0u;
    uint32_t d_r = 0u;
    uint32_t seq_len = 0u;
    std::vector<float> c_kv; // [max_seq_len, d_c]
    std::vector<float> k_pe; // [max_seq_len, d_r]

    inline void init(uint32_t max_seq, uint32_t dc, uint32_t dr) {
        max_seq_len = max_seq;
        d_c = dc;
        d_r = dr;
        seq_len = 0u;
        c_kv.assign(static_cast<size_t>(max_seq) * dc, 0.0f);
        k_pe.assign(static_cast<size_t>(max_seq) * dr, 0.0f);
    }

    inline void reset() {
        seq_len = 0u;
    }

    inline void append(uint32_t pos, const float* c_kv_in, const float* k_pe_in) {
        if (pos >= max_seq_len) return;
        std::memcpy(c_kv.data() + static_cast<size_t>(pos) * d_c, c_kv_in, d_c * sizeof(float));
        std::memcpy(k_pe.data() + static_cast<size_t>(pos) * d_r, k_pe_in, d_r * sizeof(float));
        if (pos + 1u > seq_len) seq_len = pos + 1u;
    }
};

// -----------------------------------------------------------------------------
// DeepSeek-V2-Lite Tensor Name Mapper (HF & MLX conventions)
// -----------------------------------------------------------------------------
struct MlaMoeTensorNames {
    static std::string embed_tokens() { return "model.embed_tokens"; }
    static std::string final_norm()   { return "model.norm.weight"; }
    static std::string lm_head()      { return "lm_head"; }

    static std::string layer_prefix(uint32_t l) {
        return "model.layers." + std::to_string(l);
    }
    static std::string input_ln(uint32_t l)     { return layer_prefix(l) + ".input_layernorm.weight"; }
    static std::string post_attn_ln(uint32_t l) { return layer_prefix(l) + ".post_attention_layernorm.weight"; }

    static std::string q_proj(uint32_t l)       { return layer_prefix(l) + ".self_attn.q_proj"; }
    static std::string q_a_proj(uint32_t l)     { return layer_prefix(l) + ".self_attn.q_a_proj"; }
    static std::string q_a_ln(uint32_t l)       { return layer_prefix(l) + ".self_attn.q_a_layernorm.weight"; }
    static std::string q_b_proj(uint32_t l)     { return layer_prefix(l) + ".self_attn.q_b_proj"; }
    static std::string kv_a_proj(uint32_t l)    { return layer_prefix(l) + ".self_attn.kv_a_proj_with_mqa"; }
    static std::string kv_a_ln(uint32_t l)      { return layer_prefix(l) + ".self_attn.kv_a_layernorm.weight"; }
    static std::string kv_b_proj(uint32_t l)    { return layer_prefix(l) + ".self_attn.kv_b_proj"; }
    static std::string o_proj(uint32_t l)       { return layer_prefix(l) + ".self_attn.o_proj"; }

    static std::string dense_gate(uint32_t l)   { return layer_prefix(l) + ".mlp.gate_proj"; }
    static std::string dense_up(uint32_t l)     { return layer_prefix(l) + ".mlp.up_proj"; }
    static std::string dense_down(uint32_t l)   { return layer_prefix(l) + ".mlp.down_proj"; }

    static std::string moe_gate(uint32_t l)     { return layer_prefix(l) + ".mlp.gate"; }
    static std::string shared_gate(uint32_t l)  { return layer_prefix(l) + ".mlp.shared_experts.gate_proj"; }
    static std::string shared_up(uint32_t l)    { return layer_prefix(l) + ".mlp.shared_experts.up_proj"; }
    static std::string shared_down(uint32_t l)  { return layer_prefix(l) + ".mlp.shared_experts.down_proj"; }

    static std::string expert_gate(uint32_t l, uint32_t e) {
        return layer_prefix(l) + ".mlp.experts." + std::to_string(e) + ".gate_proj";
    }
    static std::string expert_up(uint32_t l, uint32_t e) {
        return layer_prefix(l) + ".mlp.experts." + std::to_string(e) + ".up_proj";
    }
    static std::string expert_down(uint32_t l, uint32_t e) {
        return layer_prefix(l) + ".mlp.experts." + std::to_string(e) + ".down_proj";
    }

    // Stacked MLX naming (mlx-community DeepSeek-V2-Lite-4bit)
    static std::string switch_gate(uint32_t l)  { return layer_prefix(l) + ".mlp.switch_mlp.gate_proj"; }
    static std::string switch_up(uint32_t l)    { return layer_prefix(l) + ".mlp.switch_mlp.up_proj"; }
    static std::string switch_down(uint32_t l)  { return layer_prefix(l) + ".mlp.switch_mlp.down_proj"; }
};

// -----------------------------------------------------------------------------
// Math Primitives: RMSNorm, RoPE (Interleaved / NeoX), SiLU, Softmax
// -----------------------------------------------------------------------------
inline void mla_rmsnorm_f32(const float* x, const float* weight, float* out,
                            uint32_t dim, float eps) {
    float ss = 0.0f;
    for (uint32_t i = 0u; i < dim; ++i) {
        ss = std::fma(x[i], x[i], ss);
    }
    const float inv_rms = 1.0f / std::sqrt(ss / static_cast<float>(dim) + eps);
    for (uint32_t i = 0u; i < dim; ++i) {
        out[i] = x[i] * inv_rms * weight[i];
    }
}

inline void mla_apply_rope_vec(float* v, uint32_t dim, uint32_t pos,
                               float rope_theta, float rope_scale,
                               MlaRopeStyle style) {
    const uint32_t half = dim / 2u;
    const float p = static_cast<float>(pos) * rope_scale;
    for (uint32_t i = 0u; i < half; ++i) {
        const float freq = 1.0f / std::pow(rope_theta, static_cast<float>(2u * i) / static_cast<float>(dim));
        const float angle = p * freq;
        const float cs = std::cos(angle);
        const float sn = std::sin(angle);
        if (style == MlaRopeStyle::Interleaved) {
            const float x0 = v[2u * i];
            const float x1 = v[2u * i + 1u];
            v[2u * i]      = x0 * cs - x1 * sn;
            v[2u * i + 1u] = x0 * sn + x1 * cs;
        } else {
            const float x0 = v[i];
            const float x1 = v[i + half];
            v[i]        = x0 * cs - x1 * sn;
            v[i + half] = x0 * sn + x1 * cs;
        }
    }
}

inline void mla_apply_rope_vec(float* v, uint32_t dim, uint32_t pos,
                               const MlaMoeConfig& cfg) {
    if (!cfg.use_yarn_rope) {
        mla_apply_rope_vec(v, dim, pos, cfg.rope_theta, cfg.rope_scale, cfg.rope_style);
        return;
    }
    const uint32_t half = dim / 2u;
    const double base = static_cast<double>(cfg.rope_theta);
    const double d_dim = static_cast<double>(dim);
    const double orig_max = static_cast<double>(cfg.yarn_original_max_pos);
    const double two_pi = 2.0 * 3.14159265358979323846;

    auto find_corr = [&](double rot) -> double {
        return (d_dim * std::log(orig_max / (rot * two_pi))) / (2.0 * std::log(base));
    };
    double low = find_corr(static_cast<double>(cfg.yarn_beta_fast));
    double high = find_corr(static_cast<double>(cfg.yarn_beta_slow));
    if (cfg.yarn_truncate) {
        low = std::floor(low);
        high = std::ceil(high);
    }
    if (low < 0.0) low = 0.0;
    if (high > d_dim - 1.0) high = d_dim - 1.0;
    if (low == high) high += 0.001;

    float attn_factor = 1.0f;
    if (cfg.yarn_mscale != 0.0f && cfg.yarn_mscale_all_dim != 0.0f) {
        attn_factor = MlaMoeConfig::yarn_get_mscale(cfg.yarn_factor, cfg.yarn_mscale) /
                      MlaMoeConfig::yarn_get_mscale(cfg.yarn_factor, cfg.yarn_mscale_all_dim);
    } else {
        attn_factor = MlaMoeConfig::yarn_get_mscale(cfg.yarn_factor, 1.0f);
    }

    const float p = static_cast<float>(pos);
    for (uint32_t i = 0u; i < half; ++i) {
        const float pos_freq = std::pow(cfg.rope_theta, static_cast<float>(2u * i) / static_cast<float>(dim));
        const float inv_extrap = 1.0f / pos_freq;
        const float inv_interp = 1.0f / (cfg.yarn_factor * pos_freq);
        float ramp = static_cast<float>((static_cast<double>(i) - low) / (high - low));
        if (ramp < 0.0f) ramp = 0.0f;
        if (ramp > 1.0f) ramp = 1.0f;
        const float extrap_factor = 1.0f - ramp;
        const float inv_freq = inv_interp * (1.0f - extrap_factor) + inv_extrap * extrap_factor;

        const float angle = p * inv_freq;
        const float cs = std::cos(angle) * attn_factor;
        const float sn = std::sin(angle) * attn_factor;
        if (cfg.rope_style == MlaRopeStyle::Interleaved) {
            const float x0 = v[2u * i];
            const float x1 = v[2u * i + 1u];
            v[2u * i]      = x0 * cs - x1 * sn;
            v[2u * i + 1u] = x0 * sn + x1 * cs;
        } else {
            const float x0 = v[i];
            const float x1 = v[i + half];
            v[i]        = x0 * cs - x1 * sn;
            v[i + half] = x0 * sn + x1 * cs;
        }
    }
}

inline float mla_silu(float x) {
    return x / (1.0f + std::exp(-x));
}

// -----------------------------------------------------------------------------
// Helper: Split kv_b_proj ([n_heads * (d_nope + d_v), d_c]) into W_UK & W_UV
//   Preserves Q4_G64 block layout when kv_b_proj is Q4_G64 (never ternarized).
// -----------------------------------------------------------------------------
inline bool split_kv_b_proj(const MlaLinearWeight& kv_b,
                            uint32_t n_heads, uint32_t d_nope, uint32_t d_v, uint32_t d_c,
                            MlaLinearWeight& out_w_uk,
                            MlaLinearWeight& out_w_uv,
                            std::string& err) {
    const uint32_t expected_rows = n_heads * (d_nope + d_v);
    if (kv_b.N != expected_rows || kv_b.K != d_c) {
        err = "kv_b_proj shape mismatch: expected [" + std::to_string(expected_rows) +
              "," + std::to_string(d_c) + "], got [" + std::to_string(kv_b.N) +
              "," + std::to_string(kv_b.K) + "]";
        return false;
    }

    if (!kv_b.is_q4) {
        std::vector<float> uk(static_cast<size_t>(n_heads) * d_nope * d_c);
        std::vector<float> uv(static_cast<size_t>(n_heads) * d_v * d_c);
        for (uint32_t h = 0u; h < n_heads; ++h) {
            const size_t src_base = static_cast<size_t>(h) * (d_nope + d_v) * d_c;
            std::memcpy(uk.data() + static_cast<size_t>(h) * d_nope * d_c,
                        kv_b.f32.data() + src_base,
                        static_cast<size_t>(d_nope) * d_c * sizeof(float));
            std::memcpy(uv.data() + static_cast<size_t>(h) * d_v * d_c,
                        kv_b.f32.data() + src_base + static_cast<size_t>(d_nope) * d_c,
                        static_cast<size_t>(d_v) * d_c * sizeof(float));
        }
        out_w_uk.init_f32(n_heads * d_nope, d_c, std::move(uk));
        out_w_uv.init_f32(n_heads * d_v, d_c, std::move(uv));
        return true;
    }

    const uint32_t nb = d_c / A7_Q4_GROUP_SIZE;
    MlxQ4Layer uk_q4;
    uk_q4.prefix = kv_b.q4.prefix + ".W_UK";
    uk_q4.N = n_heads * d_nope;
    uk_q4.K = d_c;
    uk_q4.blocks.resize(static_cast<size_t>(uk_q4.N) * nb);

    MlxQ4Layer uv_q4;
    uv_q4.prefix = kv_b.q4.prefix + ".W_UV";
    uv_q4.N = n_heads * d_v;
    uv_q4.K = d_c;
    uv_q4.blocks.resize(static_cast<size_t>(uv_q4.N) * nb);

    for (uint32_t h = 0u; h < n_heads; ++h) {
        const size_t src_blk = static_cast<size_t>(h) * (d_nope + d_v) * nb;
        std::memcpy(uk_q4.blocks.data() + static_cast<size_t>(h) * d_nope * nb,
                    kv_b.q4.blocks.data() + src_blk,
                    static_cast<size_t>(d_nope) * nb * sizeof(Q4G64Block));
        std::memcpy(uv_q4.blocks.data() + static_cast<size_t>(h) * d_v * nb,
                    kv_b.q4.blocks.data() + src_blk + static_cast<size_t>(d_nope) * nb,
                    static_cast<size_t>(d_v) * nb * sizeof(Q4G64Block));
    }
    out_w_uk.init_q4_layer(std::move(uk_q4));
    out_w_uv.init_q4_layer(std::move(uv_q4));
    return true;
}

// -----------------------------------------------------------------------------
// Absorbed MLA-576 Forward Step (Wave 5 Candidate #9)
//   Caches ONLY (c_kv[d_c], k_pe[d_r]) per token per layer (576 elems).
// -----------------------------------------------------------------------------
inline void forward_mla_absorbed_step(const MlaMoeConfig& cfg,
                                      const MlaAttnWeights& attn,
                                      MlaLatentKvCache& cache,
                                      const float* x_norm,
                                      uint32_t pos,
                                      float* out) {
    const uint32_t n_heads = cfg.num_attention_heads;
    const uint32_t d_c     = cfg.kv_lora_rank;
    const uint32_t d_r     = cfg.qk_rope_head_dim;
    const uint32_t d_nope  = cfg.qk_nope_head_dim;
    const uint32_t d_v     = cfg.v_head_dim;
    const uint32_t q_hd    = d_nope + d_r;
    const float    scale   = cfg.effective_attn_scale();

    // 1. Project Q -> [n_heads, d_nope + d_r]
    std::vector<float> q_all(static_cast<size_t>(n_heads) * q_hd);
    if (cfg.q_lora_rank > 0u) {
        std::vector<float> q_a(cfg.q_lora_rank);
        std::vector<float> q_a_norm(cfg.q_lora_rank);
        attn.q_a_proj.matvec(x_norm, q_a.data());
        mla_rmsnorm_f32(q_a.data(), attn.q_a_layernorm.data(), q_a_norm.data(),
                        cfg.q_lora_rank, cfg.rms_norm_eps);
        attn.q_b_proj.matvec(q_a_norm.data(), q_all.data());
    } else {
        attn.q_proj.matvec(x_norm, q_all.data());
    }

    // Split q_all into q_nope [n_heads, d_nope] and q_pe [n_heads, d_r]
    std::vector<float> q_nope(static_cast<size_t>(n_heads) * d_nope);
    std::vector<float> q_pe(static_cast<size_t>(n_heads) * d_r);
    for (uint32_t h = 0u; h < n_heads; ++h) {
        const float* qh = q_all.data() + static_cast<size_t>(h) * q_hd;
        std::memcpy(q_nope.data() + static_cast<size_t>(h) * d_nope, qh, d_nope * sizeof(float));
        std::memcpy(q_pe.data() + static_cast<size_t>(h) * d_r, qh + d_nope, d_r * sizeof(float));
        mla_apply_rope_vec(q_pe.data() + static_cast<size_t>(h) * d_r, d_r, pos, cfg);
    }

    // 2. Project kv_a_proj_with_mqa -> c_kv_raw [d_c] + k_pe [d_r]
    std::vector<float> kv_a(d_c + d_r);
    attn.kv_a_proj_with_mqa.matvec(x_norm, kv_a.data());

    std::vector<float> c_kv(d_c);
    mla_rmsnorm_f32(kv_a.data(), attn.kv_a_layernorm.data(), c_kv.data(), d_c, cfg.rms_norm_eps);

    std::vector<float> k_pe(kv_a.data() + d_c, kv_a.data() + d_c + d_r);
    mla_apply_rope_vec(k_pe.data(), d_r, pos, cfg);

    // 3. Append compressed (c_kv, k_pe) to latent KV cache
    cache.append(pos, c_kv.data(), k_pe.data());
    const uint32_t valid_len = pos + 1u;

    // 4. Per-head absorbed query, latent attention, and absorbed value projection
    std::vector<float> q_abs(d_c);
    std::vector<float> scores(valid_len);
    std::vector<float> o_latent(d_c);
    std::vector<float> o_heads(static_cast<size_t>(n_heads) * d_v);

    for (uint32_t h = 0u; h < n_heads; ++h) {
        const float* qn_h = q_nope.data() + static_cast<size_t>(h) * d_nope;
        const float* qp_h = q_pe.data() + static_cast<size_t>(h) * d_r;

        // q_abs[h] = W_UK[h]^T @ q_nope[h]  (dim d_c)
        attn.W_UK.matvec_transpose_slice(h * d_nope, d_nope, qn_h, q_abs.data());

        // Causal latent attention scores over t = 0..pos
        float max_s = -std::numeric_limits<float>::infinity();
        for (uint32_t t = 0u; t < valid_len; ++t) {
            const float* c_t = cache.c_kv.data() + static_cast<size_t>(t) * d_c;
            const float* k_t = cache.k_pe.data() + static_cast<size_t>(t) * d_r;
            float dot = 0.0f;
            for (uint32_t r = 0u; r < d_c; ++r) dot = std::fma(q_abs[r], c_t[r], dot);
            for (uint32_t r = 0u; r < d_r; ++r) dot = std::fma(qp_h[r], k_t[r], dot);
            const float s = dot * scale;
            scores[t] = s;
            if (s > max_s) max_s = s;
        }

        // Softmax & weighted sum in latent space: o_latent[h] = sum_t p[t] * c_kv[t]
        float sum_exp = 0.0f;
        for (uint32_t t = 0u; t < valid_len; ++t) {
            scores[t] = std::exp(scores[t] - max_s);
            sum_exp += scores[t];
        }
        const float inv_sum = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;

        std::fill(o_latent.begin(), o_latent.end(), 0.0f);
        for (uint32_t t = 0u; t < valid_len; ++t) {
            const float p = scores[t] * inv_sum;
            const float* c_t = cache.c_kv.data() + static_cast<size_t>(t) * d_c;
            for (uint32_t r = 0u; r < d_c; ++r) {
                o_latent[r] = std::fma(p, c_t[r], o_latent[r]);
            }
        }

        // Absorbed value projection: o_head[h] = W_UV[h] @ o_latent[h]
        attn.W_UV.matvec_slice(h * d_v, d_v, o_latent.data(),
                               o_heads.data() + static_cast<size_t>(h) * d_v);
    }

    // 5. Output projection: out = o_proj(o_heads)
    attn.o_proj.matvec(o_heads.data(), out);
}

// -----------------------------------------------------------------------------
// Explicit Unabsorbed MHA Reference Step (for mathematical equivalence tests)
//   Materializes K_nope[h, t] = W_UK[h] @ c_kv[t] and V[h, t] = W_UV[h] @ c_kv[t].
// -----------------------------------------------------------------------------
inline void forward_mla_explicit_ref_step(const MlaMoeConfig& cfg,
                                          const MlaAttnWeights& attn,
                                          MlaLatentKvCache& cache,
                                          const float* x_norm,
                                          uint32_t pos,
                                          float* out) {
    const uint32_t n_heads = cfg.num_attention_heads;
    const uint32_t d_c     = cfg.kv_lora_rank;
    const uint32_t d_r     = cfg.qk_rope_head_dim;
    const uint32_t d_nope  = cfg.qk_nope_head_dim;
    const uint32_t d_v     = cfg.v_head_dim;
    const uint32_t q_hd    = d_nope + d_r;
    const float    scale   = cfg.effective_attn_scale();

    std::vector<float> q_all(static_cast<size_t>(n_heads) * q_hd);
    if (cfg.q_lora_rank > 0u) {
        std::vector<float> q_a(cfg.q_lora_rank);
        std::vector<float> q_a_norm(cfg.q_lora_rank);
        attn.q_a_proj.matvec(x_norm, q_a.data());
        mla_rmsnorm_f32(q_a.data(), attn.q_a_layernorm.data(), q_a_norm.data(),
                        cfg.q_lora_rank, cfg.rms_norm_eps);
        attn.q_b_proj.matvec(q_a_norm.data(), q_all.data());
    } else {
        attn.q_proj.matvec(x_norm, q_all.data());
    }

    std::vector<float> q_nope(static_cast<size_t>(n_heads) * d_nope);
    std::vector<float> q_pe(static_cast<size_t>(n_heads) * d_r);
    for (uint32_t h = 0u; h < n_heads; ++h) {
        const float* qh = q_all.data() + static_cast<size_t>(h) * q_hd;
        std::memcpy(q_nope.data() + static_cast<size_t>(h) * d_nope, qh, d_nope * sizeof(float));
        std::memcpy(q_pe.data() + static_cast<size_t>(h) * d_r, qh + d_nope, d_r * sizeof(float));
        mla_apply_rope_vec(q_pe.data() + static_cast<size_t>(h) * d_r, d_r, pos, cfg);
    }

    std::vector<float> kv_a(d_c + d_r);
    attn.kv_a_proj_with_mqa.matvec(x_norm, kv_a.data());

    std::vector<float> c_kv(d_c);
    mla_rmsnorm_f32(kv_a.data(), attn.kv_a_layernorm.data(), c_kv.data(), d_c, cfg.rms_norm_eps);

    std::vector<float> k_pe(kv_a.data() + d_c, kv_a.data() + d_c + d_r);
    mla_apply_rope_vec(k_pe.data(), d_r, pos, cfg);

    cache.append(pos, c_kv.data(), k_pe.data());
    const uint32_t valid_len = pos + 1u;

    std::vector<float> k_nope_t(d_nope);
    std::vector<float> v_t(d_v);
    std::vector<float> scores(valid_len);
    std::vector<float> o_heads(static_cast<size_t>(n_heads) * d_v, 0.0f);

    for (uint32_t h = 0u; h < n_heads; ++h) {
        const float* qn_h = q_nope.data() + static_cast<size_t>(h) * d_nope;
        const float* qp_h = q_pe.data() + static_cast<size_t>(h) * d_r;

        float max_s = -std::numeric_limits<float>::infinity();
        for (uint32_t t = 0u; t < valid_len; ++t) {
            const float* c_t = cache.c_kv.data() + static_cast<size_t>(t) * d_c;
            const float* k_t = cache.k_pe.data() + static_cast<size_t>(t) * d_r;
            // Explicitly materialize K_nope[h, t] = W_UK[h] @ c_kv[t]
            attn.W_UK.matvec_slice(h * d_nope, d_nope, c_t, k_nope_t.data());

            float dot = 0.0f;
            for (uint32_t d = 0u; d < d_nope; ++d) dot = std::fma(qn_h[d], k_nope_t[d], dot);
            for (uint32_t r = 0u; r < d_r; ++r)    dot = std::fma(qp_h[r], k_t[r], dot);
            const float s = dot * scale;
            scores[t] = s;
            if (s > max_s) max_s = s;
        }

        float sum_exp = 0.0f;
        for (uint32_t t = 0u; t < valid_len; ++t) {
            scores[t] = std::exp(scores[t] - max_s);
            sum_exp += scores[t];
        }
        const float inv_sum = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;

        float* oh = o_heads.data() + static_cast<size_t>(h) * d_v;
        for (uint32_t t = 0u; t < valid_len; ++t) {
            const float p = scores[t] * inv_sum;
            const float* c_t = cache.c_kv.data() + static_cast<size_t>(t) * d_c;
            // Explicitly materialize V[h, t] = W_UV[h] @ c_kv[t]
            attn.W_UV.matvec_slice(h * d_v, d_v, c_t, v_t.data());
            for (uint32_t v = 0u; v < d_v; ++v) {
                oh[v] = std::fma(p, v_t[v], oh[v]);
            }
        }
    }

    attn.o_proj.matvec(o_heads.data(), out);
}

// -----------------------------------------------------------------------------
// Dense SwiGLU MLP Forward Step
// -----------------------------------------------------------------------------
inline void forward_dense_mlp_step(const DenseMlpWeights& mlp,
                                   const float* x_norm,
                                   float* out) {
    const uint32_t inter = mlp.gate_proj.N;
    std::vector<float> gate(inter);
    std::vector<float> up(inter);
    mlp.gate_proj.matvec(x_norm, gate.data());
    mlp.up_proj.matvec(x_norm, up.data());
    for (uint32_t i = 0u; i < inter; ++i) {
        gate[i] = mla_silu(gate[i]) * up[i];
    }
    mlp.down_proj.matvec(gate.data(), out);
}

// -----------------------------------------------------------------------------
// Sparse MoE Router + Top-K Selection (with optional #5 clamped Adaptive Top-K)
// -----------------------------------------------------------------------------
struct MlaMoeRouteResult {
    std::vector<uint32_t> expert_ids;
    std::vector<float>    expert_weights;
    uint32_t              active_k = 0u;
};

inline MlaMoeRouteResult route_sparse_moe(const MlaMoeConfig& cfg,
                                          const MlaLinearWeight& gate_weight,
                                          const float* x_norm) {
    const uint32_t n_exp = cfg.n_routed_experts;
    std::vector<float> logits(n_exp);
    gate_weight.matvec(x_norm, logits.data());

    // Softmax over router logits
    float max_l = -std::numeric_limits<float>::infinity();
    for (uint32_t e = 0u; e < n_exp; ++e) {
        if (logits[e] > max_l) max_l = logits[e];
    }
    std::vector<float> probs(n_exp);
    float sum_p = 0.0f;
    for (uint32_t e = 0u; e < n_exp; ++e) {
        probs[e] = std::exp(logits[e] - max_l);
        sum_p += probs[e];
    }
    const float inv_sum = (sum_p > 0.0f) ? (1.0f / sum_p) : 0.0f;
    for (uint32_t e = 0u; e < n_exp; ++e) {
        probs[e] *= inv_sum;
    }

    // Deterministic sort by descending probability, tie-break by smaller expert index
    std::vector<uint32_t> order(n_exp);
    std::iota(order.begin(), order.end(), 0u);
    std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
        if (probs[a] != probs[b]) return probs[a] > probs[b];
        return a < b;
    });

    uint32_t k = (cfg.active_k_override > 0u) ? cfg.active_k_override : cfg.num_experts_per_tok;
    if (cfg.enable_adaptive_topk) {
        // #5 Fixed/clamped p_thresh adaptive Top-K (no unclamped EMA)
        const float p_thresh = std::min(1.0f, std::max(0.0f, cfg.adaptive_p_thresh));
        const uint32_t k_min = std::min(cfg.adaptive_k_min, n_exp);
        const uint32_t k_max = std::min(cfg.adaptive_k_max, n_exp);
        float cum = 0.0f;
        uint32_t chosen = 0u;
        for (uint32_t i = 0u; i < k_max; ++i) {
            cum += probs[order[i]];
            chosen = i + 1u;
            if (chosen >= k_min && cum >= p_thresh) break;
        }
        k = std::max(k_min, std::min(chosen, k_max));
    }
    k = std::min(k, n_exp);

    MlaMoeRouteResult res;
    res.active_k = k;
    res.expert_ids.resize(k);
    res.expert_weights.resize(k);

    float topk_sum = 0.0f;
    for (uint32_t i = 0u; i < k; ++i) {
        res.expert_ids[i] = order[i];
        res.expert_weights[i] = probs[order[i]];
        topk_sum += res.expert_weights[i];
    }

    if (cfg.norm_topk_prob && topk_sum > 0.0f) {
        const float inv_topk = 1.0f / topk_sum;
        for (uint32_t i = 0u; i < k; ++i) {
            res.expert_weights[i] *= inv_topk;
        }
    }

    if (cfg.routed_scaling_factor != 1.0f) {
        for (uint32_t i = 0u; i < k; ++i) {
            res.expert_weights[i] *= cfg.routed_scaling_factor;
        }
    }

    return res;
}

// -----------------------------------------------------------------------------
// Sparse MoE Forward Step (Router + Shared Expert + Top-K Routed Experts)
//   Inactive experts are NEVER read or evaluated.
// -----------------------------------------------------------------------------
inline MlaMoeRouteResult forward_sparse_moe_step(const MlaMoeConfig& cfg,
                                                 const SparseMoEWeights& moe,
                                                 const float* x_norm,
                                                 float* out) {
    const uint32_t hidden = cfg.hidden_size;
    std::fill(out, out + hidden, 0.0f);

    const MlaMoeRouteResult route = route_sparse_moe(cfg, moe.gate, x_norm);

    std::vector<float> exp_out(hidden);
    for (uint32_t s = 0u; s < route.active_k; ++s) {
        const uint32_t eid = route.expert_ids[s];
        const float    w   = route.expert_weights[s];
        forward_dense_mlp_step(moe.experts[eid], x_norm, exp_out.data());
        for (uint32_t i = 0u; i < hidden; ++i) {
            out[i] = std::fma(w, exp_out[i], out[i]);
        }
    }

    if (moe.has_shared_experts) {
        std::vector<float> sh_out(hidden);
        forward_dense_mlp_step(moe.shared_experts, x_norm, sh_out.data());
        for (uint32_t i = 0u; i < hidden; ++i) {
            out[i] += sh_out[i];
        }
    }

    return route;
}

// -----------------------------------------------------------------------------
// MlaMoeModel: Full multi-layer hybrid Dense + Sparse MoE + Absorbed MLA-576
// -----------------------------------------------------------------------------
struct MlaMoeStepTrace {
    std::vector<float> embed_hidden;
    std::vector<std::vector<float>> layer_hidden;
    std::vector<std::vector<uint32_t>> layer_expert_ids;
    std::vector<std::vector<float>> layer_expert_weights;
    std::vector<float> final_norm_hidden;
};

class MlaMoeModel {
public:
    MlaMoeConfig cfg{};
    MlaLinearWeight embed_tokens; // [vocab_size, hidden_size]
    std::vector<MlaMoeLayerWeights> layers;
    std::vector<float> final_norm; // [hidden_size]
    MlaLinearWeight lm_head;       // [vocab_size, hidden_size] (empty if tied)
    std::vector<MlaLatentKvCache> kv_caches;
    std::vector<std::shared_ptr<MmapShard>> mmap_shards; // keeps zero-copy Q4 shards alive

    inline void init_kv_caches() {
        kv_caches.resize(cfg.num_hidden_layers);
        for (uint32_t l = 0u; l < cfg.num_hidden_layers; ++l) {
            kv_caches[l].init(cfg.max_seq_len, cfg.kv_lora_rank, cfg.qk_rope_head_dim);
        }
    }

    inline void reset_cache() {
        for (auto& c : kv_caches) c.reset();
    }

    inline void forward_token(uint32_t token_id, uint32_t pos,
                              std::vector<float>& logits,
                              bool use_explicit_mla_ref = false,
                              MlaMoeStepTrace* trace = nullptr,
                              bool compute_logits = true) {
        const uint32_t H = cfg.hidden_size;
        std::vector<float> x(H);
        embed_tokens.dequantize_row_f32(token_id, x.data());

        if (trace) {
            trace->embed_hidden = x;
            trace->layer_hidden.assign(cfg.num_hidden_layers, {});
            trace->layer_expert_ids.assign(cfg.num_hidden_layers, {});
            trace->layer_expert_weights.assign(cfg.num_hidden_layers, {});
        }

        std::vector<float> x_norm(H);
        std::vector<float> attn_out(H);
        std::vector<float> mlp_out(H);

        for (uint32_t l = 0u; l < cfg.num_hidden_layers; ++l) {
            const auto& layer = layers[l];

            // 1. Pre-attention RMSNorm + Absorbed MLA-576 (or Explicit Ref)
            mla_rmsnorm_f32(x.data(), layer.input_layernorm.data(), x_norm.data(), H, cfg.rms_norm_eps);
            if (use_explicit_mla_ref) {
                forward_mla_explicit_ref_step(cfg, layer.attn, kv_caches[l], x_norm.data(), pos, attn_out.data());
            } else {
                forward_mla_absorbed_step(cfg, layer.attn, kv_caches[l], x_norm.data(), pos, attn_out.data());
            }
            for (uint32_t i = 0u; i < H; ++i) x[i] += attn_out[i];

            // 2. Post-attention RMSNorm + Dense MLP or Sparse MoE
            mla_rmsnorm_f32(x.data(), layer.post_attention_layernorm.data(), x_norm.data(), H, cfg.rms_norm_eps);
            if (layer.is_moe) {
                const MlaMoeRouteResult route = forward_sparse_moe_step(cfg, layer.moe, x_norm.data(), mlp_out.data());
                if (trace) {
                    trace->layer_expert_ids[l] = route.expert_ids;
                    trace->layer_expert_weights[l] = route.expert_weights;
                }
            } else {
                forward_dense_mlp_step(layer.dense_mlp, x_norm.data(), mlp_out.data());
            }
            for (uint32_t i = 0u; i < H; ++i) x[i] += mlp_out[i];
            if (trace) {
                trace->layer_hidden[l] = x;
            }
        }

        // 3. Final RMSNorm + LM Head
        if (!compute_logits && !trace) return;
        mla_rmsnorm_f32(x.data(), final_norm.data(), x_norm.data(), H, cfg.rms_norm_eps);
        if (trace) {
            trace->final_norm_hidden = x_norm;
        }
        if (!compute_logits) return;
        logits.resize(cfg.vocab_size);
        if (cfg.tie_word_embeddings || lm_head.empty()) {
            embed_tokens.matvec(x_norm.data(), logits.data());
        } else {
            lm_head.matvec(x_norm.data(), logits.data());
        }
    }

    inline uint32_t argmax_token(const std::vector<float>& logits) const {
        uint32_t best = 0u;
        float best_v = -std::numeric_limits<float>::infinity();
        for (uint32_t i = 0u; i < logits.size(); ++i) {
            if (logits[i] > best_v) {
                best_v = logits[i];
                best = i;
            }
        }
        return best;
    }

    inline void generate_greedy(const std::vector<uint32_t>& prompt_tokens,
                                uint32_t max_new_tokens,
                                std::vector<uint32_t>& out_tokens,
                                bool use_explicit_mla_ref = false,
                                std::vector<std::vector<float>>* out_step_logits = nullptr) {
        out_tokens.clear();
        if (out_step_logits) out_step_logits->clear();
        if (prompt_tokens.empty()) return;

        reset_cache();
        std::vector<float> logits;
        uint32_t pos = 0u;

        // Prefill prompt tokens
        for (size_t i = 0u; i < prompt_tokens.size(); ++i) {
            forward_token(prompt_tokens[i], pos, logits, use_explicit_mla_ref);
            ++pos;
        }

        // Autoregressive greedy decode
        for (uint32_t step = 0u; step < max_new_tokens; ++step) {
            const uint32_t next_tok = argmax_token(logits);
            out_tokens.push_back(next_tok);
            if (out_step_logits) out_step_logits->push_back(logits);
            if (step + 1u < max_new_tokens && pos < cfg.max_seq_len) {
                forward_token(next_tok, pos, logits, use_explicit_mla_ref);
                ++pos;
            }
        }
    }
};

// -----------------------------------------------------------------------------
// Safetensors Loader Helpers for DeepSeek-V2-Lite (HF & MLX Q4_G64 / FP32)
// -----------------------------------------------------------------------------
namespace detail {

using MmapShardMap = std::unordered_map<std::string, std::shared_ptr<MmapShard>>;

inline const MmapShard* get_or_map_shard(const std::string& shard_path,
                                         MmapShardMap& shard_map,
                                         std::vector<std::shared_ptr<MmapShard>>& owner_vec,
                                         std::string& err) {
    auto it = shard_map.find(shard_path);
    if (it != shard_map.end()) return it->second.get();
    auto sh = std::make_shared<MmapShard>();
    if (!sh->map_file(shard_path, err)) return nullptr;
    const MmapShard* ptr = sh.get();
    shard_map[shard_path] = sh;
    owner_vec.push_back(std::move(sh));
    return ptr;
}

inline bool load_mla_linear_mmap(const SafetensorsArchive& archive,
                                 const std::string& prefix,
                                 MmapShardMap& shard_map,
                                 std::vector<std::shared_ptr<MmapShard>>& owner_vec,
                                 MlaLinearWeight& out,
                                 std::string& err) {
    const TensorInfo* tw = archive.find(prefix + ".weight");
    const TensorInfo* ts = archive.find(prefix + ".scales");
    const TensorInfo* tb = archive.find(prefix + ".biases");
    if (tw && ts && tb && tw->shape.size() == 2u && ts->shape.size() == 2u && tb->shape.size() == 2u &&
        tw->dtype == SafetensorsDType::U32 &&
        ts->dtype == SafetensorsDType::F16 &&
        tb->dtype == SafetensorsDType::F16) {
        const uint32_t N = static_cast<uint32_t>(tw->shape[0]);
        const uint32_t K_words = static_cast<uint32_t>(tw->shape[1]);
        const uint32_t K = K_words * 8u;
        const uint32_t nb = K / A7_Q4_GROUP_SIZE;
        if (ts->shape[0] == N && ts->shape[1] == nb && tb->shape[0] == N && tb->shape[1] == nb) {
            const MmapShard* sh_w = get_or_map_shard(tw->shard_path, shard_map, owner_vec, err);
            const MmapShard* sh_s = sh_w ? get_or_map_shard(ts->shard_path, shard_map, owner_vec, err) : nullptr;
            const MmapShard* sh_b = sh_s ? get_or_map_shard(tb->shard_path, shard_map, owner_vec, err) : nullptr;
            if (!sh_w || !sh_s || !sh_b) return false;
            const uint8_t* pw = sh_w->ptr_at(tw->data_base_offset + tw->data_begin, tw->nbytes());
            const uint8_t* ps = sh_s->ptr_at(ts->data_base_offset + ts->data_begin, ts->nbytes());
            const uint8_t* pb = sh_b->ptr_at(tb->data_base_offset + tb->data_begin, tb->nbytes());
            if (!pw || !ps || !pb) {
                err = "mmap out-of-bounds tensor view for " + prefix;
                return false;
            }
            out.init_mmap_q4(N, K, pw, ps, pb);
            return true;
        }
    }
    return false;
}

inline bool load_stacked_switch_mlp_proj_mmap(const SafetensorsArchive& archive,
                                              const std::string& prefix,
                                              uint32_t n_experts,
                                              MmapShardMap& shard_map,
                                              std::vector<std::shared_ptr<MmapShard>>& owner_vec,
                                              std::vector<MlaLinearWeight>& out_per_expert,
                                              std::string& err) {
    const TensorInfo* tw = archive.find(prefix + ".weight");
    const TensorInfo* ts = archive.find(prefix + ".scales");
    const TensorInfo* tb = archive.find(prefix + ".biases");
    if (!tw || !ts || !tb || tw->shape.size() != 3u || ts->shape.size() != 3u || tb->shape.size() != 3u ||
        tw->dtype != SafetensorsDType::U32 ||
        ts->dtype != SafetensorsDType::F16 ||
        tb->dtype != SafetensorsDType::F16) {
        return false;
    }
    if (tw->shape[0] != n_experts || ts->shape[0] != n_experts || tb->shape[0] != n_experts) {
        return false;
    }
    const uint32_t N = static_cast<uint32_t>(tw->shape[1]);
    const uint32_t K_words = static_cast<uint32_t>(tw->shape[2]);
    const uint32_t K = K_words * 8u;
    const uint32_t nb = K / A7_Q4_GROUP_SIZE;
    if (ts->shape[1] != N || ts->shape[2] != nb || tb->shape[1] != N || tb->shape[2] != nb) {
        return false;
    }
    const MmapShard* sh_w = get_or_map_shard(tw->shard_path, shard_map, owner_vec, err);
    const MmapShard* sh_s = sh_w ? get_or_map_shard(ts->shard_path, shard_map, owner_vec, err) : nullptr;
    const MmapShard* sh_b = sh_s ? get_or_map_shard(tb->shard_path, shard_map, owner_vec, err) : nullptr;
    if (!sh_w || !sh_s || !sh_b) return false;
    const uint8_t* pw = sh_w->ptr_at(tw->data_base_offset + tw->data_begin, tw->nbytes());
    const uint8_t* ps = sh_s->ptr_at(ts->data_base_offset + ts->data_begin, ts->nbytes());
    const uint8_t* pb = sh_b->ptr_at(tb->data_base_offset + tb->data_begin, tb->nbytes());
    if (!pw || !ps || !pb) {
        err = "mmap out-of-bounds stacked tensor view for " + prefix;
        return false;
    }
    const size_t qs_stride = static_cast<size_t>(N) * nb * 32u;
    const size_t sb_bytes_stride = static_cast<size_t>(N) * nb * 2u;
    out_per_expert.resize(n_experts);
    for (uint32_t e = 0u; e < n_experts; ++e) {
        out_per_expert[e].init_mmap_q4(N, K,
                                       pw + static_cast<size_t>(e) * qs_stride,
                                       ps + static_cast<size_t>(e) * sb_bytes_stride,
                                       pb + static_cast<size_t>(e) * sb_bytes_stride);
    }
    return true;
}

inline bool load_mla_linear(const SafetensorsArchive& archive,
                            const std::string& prefix,
                            MlaLinearWeight& out,
                            std::string& err) {
    if (archive.find(prefix + ".scales") != nullptr &&
        archive.find(prefix + ".biases") != nullptr) {
        MlxQ4Layer q4;
        if (!load_mlx_q4_g64_layer(archive, prefix, q4, err)) return false;
        out.init_q4_layer(std::move(q4));
        return true;
    }
    const std::string wname = prefix + ".weight";
    const TensorInfo* ti = archive.find(wname);
    if (!ti || ti->shape.size() != 2u) {
        err = "missing or non-2D weight tensor: " + wname;
        return false;
    }
    std::vector<float> fv;
    if (!archive.read_tensor_f32(wname, fv, err)) return false;
    out.init_f32(static_cast<uint32_t>(ti->shape[0]),
                 static_cast<uint32_t>(ti->shape[1]),
                 std::move(fv));
    return true;
}

// Load stacked 3D MLX switch_mlp tensor [E, N, K_words] (+ .scales, .biases) or FP32 [E, N, K]
inline bool load_stacked_switch_mlp_proj(const SafetensorsArchive& archive,
                                         const std::string& prefix,
                                         uint32_t n_experts,
                                         std::vector<MlaLinearWeight>& out_per_expert,
                                         std::string& err) {
    out_per_expert.resize(n_experts);
    const TensorInfo* tw = archive.find(prefix + ".weight");
    const TensorInfo* ts = archive.find(prefix + ".scales");
    const TensorInfo* tb = archive.find(prefix + ".biases");
    if (!tw || tw->shape.size() != 3u || tw->shape[0] != n_experts) {
        err = "expected 3D stacked switch_mlp tensor [E, N, *] at " + prefix + ".weight";
        return false;
    }

    if (ts && tb) {
        if (tw->dtype != SafetensorsDType::U32) {
            err = "expected U32 weight for Q4 switch_mlp: " + prefix;
            return false;
        }
        const uint64_t N = tw->shape[1];
        const uint64_t K_words = tw->shape[2];
        const uint64_t K = K_words * 8u;
        if (K == 0u || (K % 64u) != 0u) {
            err = "switch_mlp K must be multiple of 64: " + prefix;
            return false;
        }
        const uint64_t n_groups = K / 64u;
        if (ts->shape.size() != 3u || ts->shape[0] != n_experts ||
            ts->shape[1] != N || ts->shape[2] != n_groups ||
            tb->shape.size() != 3u || tb->shape[0] != n_experts ||
            tb->shape[1] != N || tb->shape[2] != n_groups) {
            err = "switch_mlp scales/biases shape mismatch: " + prefix;
            return false;
        }
        std::vector<uint8_t> w_raw;
        if (!archive.read_tensor_bytes(prefix + ".weight", w_raw, err)) return false;
        std::vector<float> s_f32, b_f32;
        if (!archive.read_tensor_f32(prefix + ".scales", s_f32, err)) return false;
        if (!archive.read_tensor_f32(prefix + ".biases", b_f32, err)) return false;

        for (uint32_t e = 0u; e < n_experts; ++e) {
            MlxQ4Layer layer;
            layer.prefix = prefix + "[" + std::to_string(e) + "]";
            layer.N = static_cast<uint32_t>(N);
            layer.K = static_cast<uint32_t>(K);
            layer.blocks.resize(static_cast<size_t>(N * n_groups));
            for (uint64_t r = 0u; r < N; ++r) {
                for (uint64_t g = 0u; g < n_groups; ++g) {
                    const size_t local_blk = static_cast<size_t>(r * n_groups + g);
                    const size_t global_blk = static_cast<size_t>((static_cast<uint64_t>(e) * N + r) * n_groups + g);
                    Q4G64Block& blk = layer.blocks[local_blk];
                    blk.scale = f32_to_f16(s_f32[global_blk]);
                    blk.bias  = f32_to_f16(b_f32[global_blk]);
                    const size_t word_base = static_cast<size_t>(((static_cast<uint64_t>(e) * N + r) * K_words + g * 8u) * 4u);
                    std::memcpy(blk.qs, w_raw.data() + word_base, 32u);
                }
            }
            out_per_expert[e].init_q4_layer(std::move(layer));
        }
        return true;
    }

    // Unquantized 3D FP32/FP16/BF16 fallback
    std::vector<float> all_f32;
    if (!archive.read_tensor_f32(prefix + ".weight", all_f32, err)) return false;
    const uint32_t N = static_cast<uint32_t>(tw->shape[1]);
    const uint32_t K = static_cast<uint32_t>(tw->shape[2]);
    const size_t stride = static_cast<size_t>(N) * K;
    for (uint32_t e = 0u; e < n_experts; ++e) {
        std::vector<float> slice(all_f32.begin() + static_cast<std::ptrdiff_t>(e * stride),
                                 all_f32.begin() + static_cast<std::ptrdiff_t>((e + 1u) * stride));
        out_per_expert[e].init_f32(N, K, std::move(slice));
    }
    return true;
}

} // namespace detail

inline bool load_mla_moe_from_safetensors(const std::string& checkpoint_dir,
                                          MlaMoeModel& model,
                                          std::string& err,
                                          uint32_t max_seq_override = 0u,
                                          bool use_mmap = true) {
    model = MlaMoeModel{};
    if (!load_mla_moe_config(checkpoint_dir, model.cfg, err)) return false;
    if (max_seq_override > 0u) model.cfg.max_seq_len = max_seq_override;
    if (!model.cfg.validate(err)) return false;

    SafetensorsArchive archive;
    if (!archive.open(checkpoint_dir, err)) return false;

    detail::MmapShardMap shard_map;
    auto load_lin = [&](const std::string& prefix, MlaLinearWeight& dst) -> bool {
        if (use_mmap) {
            std::string merr;
            if (detail::load_mla_linear_mmap(archive, prefix, shard_map, model.mmap_shards, dst, merr)) {
                return true;
            }
            if (!merr.empty()) {
                err = merr;
                return false;
            }
        }
        return detail::load_mla_linear(archive, prefix, dst, err);
    };

    if (!load_lin(MlaMoeTensorNames::embed_tokens(), model.embed_tokens)) {
        return false;
    }
    if (!archive.read_tensor_f32(MlaMoeTensorNames::final_norm(), model.final_norm, err)) {
        return false;
    }
    if (!model.cfg.tie_word_embeddings &&
        (archive.find(MlaMoeTensorNames::lm_head() + ".weight") != nullptr ||
         archive.find(MlaMoeTensorNames::lm_head() + ".scales") != nullptr)) {
        if (!load_lin(MlaMoeTensorNames::lm_head(), model.lm_head)) {
            return false;
        }
    } else {
        model.cfg.tie_word_embeddings = true;
    }

    model.layers.resize(model.cfg.num_hidden_layers);
    for (uint32_t l = 0u; l < model.cfg.num_hidden_layers; ++l) {
        auto& layer = model.layers[l];
        if (!archive.read_tensor_f32(MlaMoeTensorNames::input_ln(l), layer.input_layernorm, err)) return false;
        if (!archive.read_tensor_f32(MlaMoeTensorNames::post_attn_ln(l), layer.post_attention_layernorm, err)) return false;

        // MLA attention weights
        if (model.cfg.q_lora_rank > 0u) {
            if (!load_lin(MlaMoeTensorNames::q_a_proj(l), layer.attn.q_a_proj)) return false;
            if (!archive.read_tensor_f32(MlaMoeTensorNames::q_a_ln(l), layer.attn.q_a_layernorm, err)) return false;
            if (!load_lin(MlaMoeTensorNames::q_b_proj(l), layer.attn.q_b_proj)) return false;
        } else {
            if (!load_lin(MlaMoeTensorNames::q_proj(l), layer.attn.q_proj)) return false;
        }
        if (!load_lin(MlaMoeTensorNames::kv_a_proj(l), layer.attn.kv_a_proj_with_mqa)) return false;
        if (!archive.read_tensor_f32(MlaMoeTensorNames::kv_a_ln(l), layer.attn.kv_a_layernorm, err)) return false;

        // kv_b_proj is small (~1.18 MB/layer = 31.8 MB across 27 layers); keep in Q4G64Block and split into W_UK/W_UV
        MlaLinearWeight kv_b_full;
        if (!detail::load_mla_linear(archive, MlaMoeTensorNames::kv_b_proj(l), kv_b_full, err)) return false;
        if (!split_kv_b_proj(kv_b_full, model.cfg.num_attention_heads,
                             model.cfg.qk_nope_head_dim, model.cfg.v_head_dim,
                             model.cfg.kv_lora_rank,
                             layer.attn.W_UK, layer.attn.W_UV, err)) {
            return false;
        }
        if (!load_lin(MlaMoeTensorNames::o_proj(l), layer.attn.o_proj)) return false;

        // Dense MLP vs Sparse MoE
        layer.is_moe = (l >= model.cfg.first_k_dense_replace);
        if (!layer.is_moe) {
            if (!load_lin(MlaMoeTensorNames::dense_gate(l), layer.dense_mlp.gate_proj)) return false;
            if (!load_lin(MlaMoeTensorNames::dense_up(l), layer.dense_mlp.up_proj)) return false;
            if (!load_lin(MlaMoeTensorNames::dense_down(l), layer.dense_mlp.down_proj)) return false;
        } else {
            if (!load_lin(MlaMoeTensorNames::moe_gate(l), layer.moe.gate)) return false;

            if (model.cfg.n_shared_experts > 0u &&
                (archive.find(MlaMoeTensorNames::shared_gate(l) + ".weight") != nullptr ||
                 archive.find(MlaMoeTensorNames::shared_gate(l) + ".scales") != nullptr)) {
                layer.moe.has_shared_experts = true;
                if (!load_lin(MlaMoeTensorNames::shared_gate(l), layer.moe.shared_experts.gate_proj)) return false;
                if (!load_lin(MlaMoeTensorNames::shared_up(l), layer.moe.shared_experts.up_proj)) return false;
                if (!load_lin(MlaMoeTensorNames::shared_down(l), layer.moe.shared_experts.down_proj)) return false;
            } else {
                layer.moe.has_shared_experts = false;
            }

            layer.moe.experts.resize(model.cfg.n_routed_experts);
            const bool has_switch = (archive.find(MlaMoeTensorNames::switch_gate(l) + ".weight") != nullptr);
            if (has_switch) {
                std::vector<MlaLinearWeight> gates, ups, downs;
                auto load_sw = [&](const std::string& pfx, std::vector<MlaLinearWeight>& dst) -> bool {
                    if (use_mmap) {
                        std::string merr;
                        if (detail::load_stacked_switch_mlp_proj_mmap(archive, pfx, model.cfg.n_routed_experts,
                                                                      shard_map, model.mmap_shards, dst, merr)) {
                            return true;
                        }
                        if (!merr.empty()) {
                            err = merr;
                            return false;
                        }
                    }
                    return detail::load_stacked_switch_mlp_proj(archive, pfx, model.cfg.n_routed_experts, dst, err);
                };
                if (!load_sw(MlaMoeTensorNames::switch_gate(l), gates)) return false;
                if (!load_sw(MlaMoeTensorNames::switch_up(l), ups)) return false;
                if (!load_sw(MlaMoeTensorNames::switch_down(l), downs)) return false;
                for (uint32_t e = 0u; e < model.cfg.n_routed_experts; ++e) {
                    layer.moe.experts[e].gate_proj = std::move(gates[e]);
                    layer.moe.experts[e].up_proj   = std::move(ups[e]);
                    layer.moe.experts[e].down_proj = std::move(downs[e]);
                }
            } else {
                for (uint32_t e = 0u; e < model.cfg.n_routed_experts; ++e) {
                    if (!load_lin(MlaMoeTensorNames::expert_gate(l, e), layer.moe.experts[e].gate_proj)) return false;
                    if (!load_lin(MlaMoeTensorNames::expert_up(l, e), layer.moe.experts[e].up_proj)) return false;
                    if (!load_lin(MlaMoeTensorNames::expert_down(l, e), layer.moe.experts[e].down_proj)) return false;
                }
            }
        }
    }

    model.init_kv_caches();
    return true;
}

} // namespace a7

#endif // APPLE7_E2E_MLA_MOE_MODEL_HPP
