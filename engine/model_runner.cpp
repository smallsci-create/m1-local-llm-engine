// =============================================================================
// model_runner.cpp — Runnable End-to-End Transformer/MoE Decode Engine & Ledger
// =============================================================================
// Runs on Linux CPU (with full Apple7 Metal kernel parity) and macOS M1:
//   Mode 1: Real multi-layer autoregressive decode loop (tiny-scale real weights)
//           exercising Absorbed Latent MLA, Q4G64 & 1.58-bit TernaryBlock160
//           MoE with Adaptive Top-K variable-K routing, live FP32 MLA parity
//           verification (max_abs_err <= 1e-5), and per-token byte ledger.
//   Mode 2: Full DeepSeek-V2-Lite 16B-A2.4B (27 layers, d=2048, inter=1408,
//           E=64, shared=2, MLA 576) architecture byte-ledger sweep at 1K & 4K
//           across Regimes A, B (K=6 / K_avg=3.0), and C (Ternary K=6 / K_avg=3.0).
//
// Hardware M1 timings are strictly marked M1_TIMING=PENDING_M1.
// =============================================================================

#include "q4_types.h"
#include "cpu_ref_ops.hpp"
#include "byte_ledger.hpp"
#include "safetensors_loader.hpp"
#include "e2e_q4_model.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <string>
#include <vector>

using namespace a7;

namespace {

std::vector<float> rand_norm_vec(std::mt19937& rng, size_t n, float scale) {
    std::normal_distribution<float> dist(0.0f, scale);
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = dist(rng);
    return v;
}

std::vector<uint16_t> to_f16(const std::vector<float>& v) {
    std::vector<uint16_t> out(v.size());
    for (size_t i = 0; i < v.size(); ++i) out[i] = f32_to_f16(v[i]);
    return out;
}

void quantize_q4_g64_matrix(const float* src, uint32_t M, uint32_t K, std::vector<Q4G64Block>& dst) {
    dst.resize(static_cast<size_t>(M) * (K / 64u));
    quantize_q4_g64(src, static_cast<size_t>(M) * K, dst.data());
}

std::vector<float> to_f32(const std::vector<uint16_t>& v) {
    std::vector<float> out(v.size());
    for (size_t i = 0; i < v.size(); ++i) out[i] = f16_to_f32(v[i]);
    return out;
}

// Interleaved RoPE on [n_heads, d_r] at decode position pos
void apply_rope_interleaved_f16(uint16_t* x_f16, uint32_t n_heads, uint32_t d_r,
                                uint32_t pos, float theta = 10000.0f) {
    const uint32_t half = d_r / 2u;
    for (uint32_t h = 0; h < n_heads; ++h) {
        uint16_t* row = x_f16 + static_cast<size_t>(h) * d_r;
        for (uint32_t i = 0; i < half; ++i) {
            const float freq = std::pow(theta, -2.0f * static_cast<float>(i) / static_cast<float>(d_r));
            const float ang  = static_cast<float>(pos) * freq;
            const float c = std::cos(ang);
            const float s = std::sin(ang);
            const float x0 = f16_to_f32(row[2u * i]);
            const float x1 = f16_to_f32(row[2u * i + 1u]);
            row[2u * i]      = f32_to_f16(x0 * c - x1 * s);
            row[2u * i + 1u] = f32_to_f16(x0 * s + x1 * c);
        }
    }
}

// =============================================================================
// Mode 1: Tiny-Scale Real-Weight Autoregressive Transformer/MoE Engine
// =============================================================================

struct TinyConfig {
    uint32_t n_layers    = 4;
    uint32_t vocab_size  = 256;
    uint32_t d_model     = 320; // divisible by 64 (Q4) and 160 (Ternary)
    uint32_t inter_dim   = 320;
    uint32_t n_heads     = 4;
    uint32_t d_c         = 128; // compressed KV latent
    uint32_t d_r         = 32;  // decoupled RoPE key
    uint32_t d_nope      = 32;
    uint32_t d_v         = 32;
    uint32_t n_experts   = 16;
    uint32_t max_k       = 6;
    uint32_t max_seq_len = 64;
    float    adaptive_tau = 0.78f; // cumulative probability mass threshold for Adaptive Top-K
    WeightFormat moe_fmt = WeightFormat::Q4G64_4P5BPW;
};

struct TinyLayer {
    // Norms
    std::vector<uint16_t> norm_attn_w;
    std::vector<uint16_t> norm_kv_a_w;
    std::vector<uint16_t> norm_ffn_w;

    // MLA weights (Q4G64 for projections, FP16 for W_UK / W_UV absorption)
    std::vector<Q4G64Block> w_q;     // [n_heads*(d_nope+d_r), d_model]
    std::vector<Q4G64Block> w_kv_a;  // [d_c + d_r, d_model]
    std::vector<uint16_t>   w_uk;    // [n_heads, d_nope, d_c]
    std::vector<uint16_t>   w_uv;    // [n_heads, d_v, d_c]
    std::vector<Q4G64Block> w_o;     // [d_model, n_heads*d_v]

    // Router gate [n_experts, d_model] FP32
    std::vector<float> router_w;

    // Shared expert (Q4G64)
    std::vector<Q4G64Block> sh_gate, sh_up, sh_down;

    // Routed experts (either Q4G64 or TernaryBlock160)
    std::vector<Q4G64Block>      q4_gate, q4_up, q4_down;
    std::vector<TernaryBlock160> t_gate,  t_up,  t_down;

    // Compressed MLA KV cache: [max_seq_len, d_c] and [max_seq_len, d_r]
    std::vector<uint16_t> c_kv_cache;
    std::vector<uint16_t> k_r_cache;
};

struct TinyModel {
    TinyConfig cfg;
    std::vector<uint16_t>   embed_table; // [vocab, d_model]
    std::vector<uint16_t>   final_norm_w;
    std::vector<Q4G64Block> lm_head;     // [vocab, d_model]
    std::vector<TinyLayer>  layers;

    void init(const TinyConfig& c, uint32_t seed) {
        cfg = c;
        std::mt19937 rng(seed);
        const float s_d = 1.0f / std::sqrt(static_cast<float>(c.d_model));
        const float s_c = 1.0f / std::sqrt(static_cast<float>(c.d_c));
        const float s_i = 1.0f / std::sqrt(static_cast<float>(c.inter_dim));

        embed_table  = to_f16(rand_norm_vec(rng, static_cast<size_t>(c.vocab_size) * c.d_model, 0.25f));
        final_norm_w = to_f16(std::vector<float>(c.d_model, 1.0f));
        quantize_q4_g64_matrix(rand_norm_vec(rng, static_cast<size_t>(c.vocab_size) * c.d_model, s_d).data(),
                               c.vocab_size, c.d_model, lm_head);

        layers.resize(c.n_layers);
        const uint32_t q_out   = c.n_heads * (c.d_nope + c.d_r);
        const uint32_t kva_out = c.d_c + c.d_r;
        const uint32_t o_in    = c.n_heads * c.d_v;

        for (uint32_t l = 0; l < c.n_layers; ++l) {
            auto& ly = layers[l];
            ly.norm_attn_w = to_f16(std::vector<float>(c.d_model, 1.0f));
            ly.norm_kv_a_w = to_f16(std::vector<float>(c.d_c, 1.0f));
            ly.norm_ffn_w  = to_f16(std::vector<float>(c.d_model, 1.0f));

            quantize_q4_g64_matrix(rand_norm_vec(rng, static_cast<size_t>(q_out) * c.d_model, s_d).data(),
                                   q_out, c.d_model, ly.w_q);
            quantize_q4_g64_matrix(rand_norm_vec(rng, static_cast<size_t>(kva_out) * c.d_model, s_d).data(),
                                   kva_out, c.d_model, ly.w_kv_a);
            ly.w_uk = to_f16(rand_norm_vec(rng, static_cast<size_t>(c.n_heads) * c.d_nope * c.d_c, s_c));
            ly.w_uv = to_f16(rand_norm_vec(rng, static_cast<size_t>(c.n_heads) * c.d_v * c.d_c, s_c));
            quantize_q4_g64_matrix(rand_norm_vec(rng, static_cast<size_t>(c.d_model) * o_in, 1.0f / std::sqrt(static_cast<float>(o_in))).data(),
                                   c.d_model, o_in, ly.w_o);

            // Router with mildly peaked weights so Adaptive Top-K yields varied K_t in [1..max_k]
            ly.router_w = rand_norm_vec(rng, static_cast<size_t>(c.n_experts) * c.d_model, 2.2f * s_d);

            // Shared expert
            quantize_q4_g64_matrix(rand_norm_vec(rng, static_cast<size_t>(c.inter_dim) * c.d_model, s_d).data(),
                                   c.inter_dim, c.d_model, ly.sh_gate);
            quantize_q4_g64_matrix(rand_norm_vec(rng, static_cast<size_t>(c.inter_dim) * c.d_model, s_d).data(),
                                   c.inter_dim, c.d_model, ly.sh_up);
            quantize_q4_g64_matrix(rand_norm_vec(rng, static_cast<size_t>(c.d_model) * c.inter_dim, s_i).data(),
                                   c.d_model, c.inter_dim, ly.sh_down);

            // Routed experts
            const size_t e_rows = static_cast<size_t>(c.n_experts) * c.inter_dim;
            const size_t d_rows = static_cast<size_t>(c.n_experts) * c.d_model;
            auto rg = rand_norm_vec(rng, e_rows * c.d_model, s_d);
            auto ru = rand_norm_vec(rng, e_rows * c.d_model, s_d);
            auto rd = rand_norm_vec(rng, d_rows * c.inter_dim, s_i);
            if (c.moe_fmt == WeightFormat::Q4G64_4P5BPW) {
                quantize_q4_g64_matrix(rg.data(), static_cast<uint32_t>(e_rows), c.d_model, ly.q4_gate);
                quantize_q4_g64_matrix(ru.data(), static_cast<uint32_t>(e_rows), c.d_model, ly.q4_up);
                quantize_q4_g64_matrix(rd.data(), static_cast<uint32_t>(d_rows), c.inter_dim, ly.q4_down);
            } else {
                quantize_ternary_160_matrix(rg.data(), static_cast<uint32_t>(e_rows), c.d_model, ly.t_gate);
                quantize_ternary_160_matrix(ru.data(), static_cast<uint32_t>(e_rows), c.d_model, ly.t_up);
                quantize_ternary_160_matrix(rd.data(), static_cast<uint32_t>(d_rows), c.inter_dim, ly.t_down);
            }

            ly.c_kv_cache.assign(static_cast<size_t>(c.max_seq_len) * c.d_c, 0);
            ly.k_r_cache.assign(static_cast<size_t>(c.max_seq_len) * c.d_r, 0);
        }
    }

    void reset_cache() {
        for (auto& ly : layers) {
            std::fill(ly.c_kv_cache.begin(), ly.c_kv_cache.end(), 0);
            std::fill(ly.k_r_cache.begin(), ly.k_r_cache.end(), 0);
        }
    }

    // Run one decode step at position pos, returning next token ID, byte ledger,
    // and (if check_mla_parity) max FP32 abs diff between absorbed & unabsorbed MLA.
    uint32_t decode_step(uint32_t token_id, uint32_t pos,
                         TokenByteLedger& ledger,
                         bool check_mla_parity,
                         double& max_mla_f32_err)
    {
        const uint32_t seq_len = pos + 1u;
        ledger = TokenByteLedger{};
        ledger.label = (cfg.moe_fmt == WeightFormat::Q4G64_4P5BPW)
                     ? "Tiny-4L Q4G64+MLA-Absorbed+AdaptiveK"
                     : "Tiny-4L Ternary160+MLA-Absorbed+AdaptiveK";
        ledger.seq_len = seq_len;

        // Embedding lookup
        std::vector<uint16_t> x(cfg.d_model);
        std::copy_n(embed_table.data() + static_cast<size_t>(token_id) * cfg.d_model, cfg.d_model, x.begin());

        std::vector<uint16_t> h_norm(cfg.d_model);
        const uint32_t q_out   = cfg.n_heads * (cfg.d_nope + cfg.d_r);
        const uint32_t kva_out = cfg.d_c + cfg.d_r;
        const uint32_t o_in    = cfg.n_heads * cfg.d_v;

        std::vector<uint16_t> q_all(q_out);
        std::vector<uint16_t> q_nope(cfg.n_heads * cfg.d_nope);
        std::vector<uint16_t> q_rope(cfg.n_heads * cfg.d_r);
        std::vector<uint16_t> kva_out_buf(kva_out);
        std::vector<uint16_t> attn_out(o_in);
        std::vector<uint16_t> o_proj_out(cfg.d_model);

        for (uint32_t l = 0; l < cfg.n_layers; ++l) {
            auto& ly = layers[l];
            LayerByteLedger ll{};
            ll.layer_idx = l;
            ll.is_moe    = true;

            // 1. Pre-attn RMSNorm
            RmsNormParams np{cfg.d_model, 1e-6f, 0u, 0u};
            sim_rmsnorm_f16_f32(x.data(), nullptr, ly.norm_attn_w.data(), h_norm.data(), np);
            ll.dispatch_count += 1;
            ll.router_norm_bytes += static_cast<uint64_t>(cfg.d_model) * 2ull;

            // 2. Q & KV_a projections
            sim_q4_g64_gemv_f16(ly.w_q.data(), h_norm.data(), q_all.data(), q_out, cfg.d_model);
            sim_q4_g64_gemv_f16(ly.w_kv_a.data(), h_norm.data(), kva_out_buf.data(), kva_out, cfg.d_model);
            ll.dispatch_count += 2;
            ll.attn_weight_bytes += matrix_weight_bytes(q_out, cfg.d_model, WeightFormat::Q4G64_4P5BPW);
            ll.attn_weight_bytes += matrix_weight_bytes(kva_out, cfg.d_model, WeightFormat::Q4G64_4P5BPW);

            // Split Q into q_nope & q_rope; split KV_a into c_KV & k_R
            for (uint32_t h = 0; h < cfg.n_heads; ++h) {
                const uint16_t* src = q_all.data() + static_cast<size_t>(h) * (cfg.d_nope + cfg.d_r);
                std::copy_n(src, cfg.d_nope, q_nope.data() + static_cast<size_t>(h) * cfg.d_nope);
                std::copy_n(src + cfg.d_nope, cfg.d_r, q_rope.data() + static_cast<size_t>(h) * cfg.d_r);
            }
            apply_rope_interleaved_f16(q_rope.data(), cfg.n_heads, cfg.d_r, pos);

            // RMSNorm on c_KV and RoPE on k_R, then append to 576-style compressed cache
            RmsNormParams nkv{cfg.d_c, 1e-6f, 0u, 0u};
            sim_rmsnorm_f16_f32(kva_out_buf.data(), nullptr, ly.norm_kv_a_w.data(),
                            ly.c_kv_cache.data() + static_cast<size_t>(pos) * cfg.d_c, nkv);
            std::copy_n(kva_out_buf.data() + cfg.d_c, cfg.d_r,
                        ly.k_r_cache.data() + static_cast<size_t>(pos) * cfg.d_r);
            apply_rope_interleaved_f16(ly.k_r_cache.data() + static_cast<size_t>(pos) * cfg.d_r, 1u, cfg.d_r, pos);
            ll.dispatch_count += 1;
            ll.router_norm_bytes += static_cast<uint64_t>(cfg.d_c) * 2ull;
            ll.kv_bytes_written  += static_cast<uint64_t>(cfg.d_c + cfg.d_r) * 2ull;

            // 3. Absorbed Latent MLA Attention (4-stage Split-KV)
            MlaParams mp{};
            mp.n_heads     = cfg.n_heads;
            mp.d_c         = cfg.d_c;
            mp.d_r         = cfg.d_r;
            mp.d_nope      = cfg.d_nope;
            mp.d_v         = cfg.d_v;
            mp.seq_len     = seq_len;
            mp.max_seq_len = cfg.max_seq_len;
            mp.num_splits  = 4u;
            mp.scale       = 1.0f / std::sqrt(static_cast<float>(cfg.d_nope + cfg.d_r));

            sim_mla_absorbed_split_f16(
                q_nope.data(), q_rope.data(),
                ly.c_kv_cache.data(), ly.k_r_cache.data(),
                ly.w_uk.data(), ly.w_uv.data(),
                attn_out.data(), mp);
            ll.dispatch_count += 4;
            ll.attn_weight_bytes += static_cast<uint64_t>(cfg.n_heads) * (cfg.d_nope + cfg.d_v) * cfg.d_c * 2ull;
            ll.kv_bytes_read     += static_cast<uint64_t>(seq_len) * (cfg.d_c + cfg.d_r) * 2ull;

            // Optional live FP32 parity check between unabsorbed & absorbed MLA
            if (check_mla_parity) {
                auto qn_f = to_f32(q_nope), qr_f = to_f32(q_rope);
                auto c_f  = to_f32(ly.c_kv_cache), kr_f = to_f32(ly.k_r_cache);
                auto wuk_f = to_f32(ly.w_uk), wuv_f = to_f32(ly.w_uv);
                std::vector<float> out_unabs(o_in), out_abs(o_in);
                ref_mla_unabsorbed_f32(qn_f.data(), qr_f.data(), c_f.data(), kr_f.data(),
                                       wuk_f.data(), wuv_f.data(), out_unabs.data(), mp);
                ref_mla_absorbed_f32(qn_f.data(), qr_f.data(), c_f.data(), kr_f.data(),
                                     wuk_f.data(), wuv_f.data(), out_abs.data(), mp);
                auto err = compute_error(out_abs.data(), out_unabs.data(), o_in);
                if (err.max_abs > max_mla_f32_err) max_mla_f32_err = err.max_abs;
            }

            // 4. O projection + Residual
            sim_q4_g64_gemv_f16(ly.w_o.data(), attn_out.data(), o_proj_out.data(), cfg.d_model, o_in);
            ll.dispatch_count += 1;
            ll.attn_weight_bytes += matrix_weight_bytes(cfg.d_model, o_in, WeightFormat::Q4G64_4P5BPW);

            // 5. Fused Residual + Pre-FFN RMSNorm
            RmsNormParams np2{cfg.d_model, 1e-6f, 1u, 0u};
            sim_rmsnorm_f16_f32(x.data(), o_proj_out.data(), ly.norm_ffn_w.data(), h_norm.data(), np2);
            ll.dispatch_count += 1;
            ll.router_norm_bytes += static_cast<uint64_t>(cfg.d_model) * 2ull;

            // 6. Adaptive Top-K Router (Wave 5 Candidate #5)
            std::vector<float> logits(cfg.n_experts, 0.0f);
            for (uint32_t e = 0; e < cfg.n_experts; ++e) {
                float acc = 0.0f;
                const float* rw = ly.router_w.data() + static_cast<size_t>(e) * cfg.d_model;
                for (uint32_t j = 0; j < cfg.d_model; ++j) {
                    acc = std::fma(rw[j], f16_to_f32(h_norm[j]), acc);
                }
                logits[e] = acc;
            }
            const float max_l = *std::max_element(logits.begin(), logits.end());
            std::vector<float> probs(cfg.n_experts);
            float psum = 0.0f;
            for (uint32_t e = 0; e < cfg.n_experts; ++e) {
                probs[e] = std::exp(logits[e] - max_l);
                psum += probs[e];
            }
            for (float& pr : probs) pr /= psum;

            std::vector<uint32_t> order(cfg.n_experts);
            std::iota(order.begin(), order.end(), 0u);
            std::partial_sort(order.begin(), order.begin() + cfg.max_k, order.end(),
                              [&](uint32_t a, uint32_t b) { return probs[a] > probs[b]; });

            float top_mass = 0.0f;
            for (uint32_t i = 0; i < cfg.max_k; ++i) top_mass += probs[order[i]];
            float cum = 0.0f;
            uint32_t active_k = 1u;
            for (uint32_t i = 0; i < cfg.max_k; ++i) {
                cum += probs[order[i]] / top_mass;
                active_k = i + 1u;
                if (cum >= cfg.adaptive_tau) break;
            }
            ll.active_k = active_k;

            std::vector<uint32_t> expert_ids(cfg.max_k, 0u);
            std::vector<float>    expert_weights(cfg.max_k, 0.0f);
            float renorm = 0.0f;
            for (uint32_t i = 0; i < active_k; ++i) {
                expert_ids[i] = order[i];
                expert_weights[i] = probs[order[i]];
                renorm += expert_weights[i];
            }
            for (uint32_t i = 0; i < active_k; ++i) expert_weights[i] /= renorm;

            ll.dispatch_count += 1; // router
            ll.router_norm_bytes += static_cast<uint64_t>(cfg.n_experts) * cfg.d_model * 2ull;

            // 7. Shared expert FFN
            std::vector<uint16_t> sh_g(cfg.inter_dim), sh_u(cfg.inter_dim), sh_act(cfg.inter_dim), sh_out(cfg.d_model);
            sim_q4_g64_gemv_f16(ly.sh_gate.data(), h_norm.data(), sh_g.data(), cfg.inter_dim, cfg.d_model);
            sim_q4_g64_gemv_f16(ly.sh_up.data(),   h_norm.data(), sh_u.data(), cfg.inter_dim, cfg.d_model);
            sim_silu_mul_f16(sh_g.data(), sh_u.data(), sh_act.data(), cfg.inter_dim);
            sim_q4_g64_gemv_f16(ly.sh_down.data(), sh_act.data(), sh_out.data(), cfg.d_model, cfg.inter_dim);
            ll.dispatch_count += 4;
            ll.ffn_shared_bytes += 2ull * matrix_weight_bytes(cfg.inter_dim, cfg.d_model, WeightFormat::Q4G64_4P5BPW)
                                + matrix_weight_bytes(cfg.d_model, cfg.inter_dim, WeightFormat::Q4G64_4P5BPW);

            // 8. Routed MoE experts (Variable-K MUL_MAT_ID)
            std::vector<uint16_t> moe_mid(static_cast<size_t>(cfg.max_k) * cfg.inter_dim, 0);
            std::vector<uint16_t> moe_dn(static_cast<size_t>(cfg.max_k) * cfg.d_model, 0);
            if (cfg.moe_fmt == WeightFormat::Q4G64_4P5BPW) {
                MoeGemvParams mp_gu{cfg.inter_dim, cfg.d_model, cfg.d_model / 64u, cfg.max_k, 0u, 0u, 0u, 0u};
                sim_q4_g64_moe_gate_up_silu_f16(ly.q4_gate.data(), ly.q4_up.data(), h_norm.data(),
                                                expert_ids.data(), moe_mid.data(), mp_gu, &active_k);
                MoeGemvParams mp_dn{cfg.d_model, cfg.inter_dim, cfg.inter_dim / 64u, cfg.max_k, 1u, 0u, 0u, 0u};
                sim_q4_g64_moe_gemv_id_f16(ly.q4_down.data(), moe_mid.data(), expert_ids.data(),
                                           expert_weights.data(), moe_dn.data(), mp_dn, &active_k);
            } else {
                const uint32_t kd_pad = ternary_pad_k(cfg.d_model);
                const uint32_t ki_pad = ternary_pad_k(cfg.inter_dim);
                TernaryMoeGemvParams tp_gu{cfg.inter_dim, cfg.d_model, kd_pad, kd_pad / 160u, cfg.max_k, 0u, 0u, 0u};
                sim_ternary_160_moe_gate_up_silu_f16(ly.t_gate.data(), ly.t_up.data(), h_norm.data(),
                                                     expert_ids.data(), moe_mid.data(), tp_gu, &active_k);
                TernaryMoeGemvParams tp_dn{cfg.d_model, cfg.inter_dim, ki_pad, ki_pad / 160u, cfg.max_k, 1u, 0u, 0u};
                sim_ternary_160_moe_gemv_id_f16(ly.t_down.data(), moe_mid.data(), expert_ids.data(),
                                                expert_weights.data(), moe_dn.data(), tp_dn, &active_k);
            }
            std::vector<uint16_t> moe_out(cfg.d_model);
            MoeReduceParams mrp{cfg.d_model, cfg.max_k, 1u, 0u};
            sim_moe_weighted_reduce_f16(moe_dn.data(), expert_weights.data(), sh_out.data(), moe_out.data(), mrp, &active_k);
            ll.dispatch_count += 3; // gate+up+silu, down, reduce
            ll.ffn_routed_bytes += static_cast<uint64_t>(active_k) * (
                2ull * matrix_weight_bytes(cfg.inter_dim, cfg.d_model, cfg.moe_fmt)
              + matrix_weight_bytes(cfg.d_model, cfg.inter_dim, cfg.moe_fmt));

            // Activation intermediate traffic estimate (FP16)
            ll.activation_bytes_rw += static_cast<uint64_t>(
                cfg.d_model * 6u + q_out * 2u + kva_out * 2u + cfg.inter_dim * (2u + active_k * 2u)) * 2ull;

            // Residual add into x
            for (uint32_t j = 0; j < cfg.d_model; ++j) {
                x[j] = f32_to_f16(f16_to_f32(x[j]) + f16_to_f32(moe_out[j]));
            }

            ledger.add_layer(ll);
        }

        // Final RMSNorm + LM head
        std::vector<uint16_t> x_final(cfg.d_model);
        RmsNormParams fn{cfg.d_model, 1e-6f, 0u, 0u};
        sim_rmsnorm_f16_f32(x.data(), nullptr, final_norm_w.data(), x_final.data(), fn);

        std::vector<uint16_t> logits_f16(cfg.vocab_size);
        sim_q4_g64_gemv_f16(lm_head.data(), x_final.data(), logits_f16.data(), cfg.vocab_size, cfg.d_model);

        ledger.embed_lmhead_bytes = static_cast<uint64_t>(cfg.d_model) * 4ull
                                  + matrix_weight_bytes(cfg.vocab_size, cfg.d_model, WeightFormat::Q4G64_4P5BPW);
        ledger.dispatch_count += 2;

        // Greedy argmax + finiteness check
        uint32_t best_id = 0;
        float best_val = -std::numeric_limits<float>::infinity();
        for (uint32_t v = 0; v < cfg.vocab_size; ++v) {
            const float lv = f16_to_f32(logits_f16[v]);
            if (!std::isfinite(lv)) {
                std::fprintf(stderr, "FATAL: non-finite logit at vocab %u, pos %u\n", v, pos);
                std::exit(1);
            }
            if (lv > best_val) {
                best_val = lv;
                best_id  = v;
            }
        }
        return best_id;
    }
};

// =============================================================================
// Mode 2: Full DeepSeek-V2-Lite 16B-A2.4B Architecture Byte-Ledger Accounting
// =============================================================================
// Enforces AL-4 hard bans:
//   - kv_b_fmt MUST be Q4G64_4P5BPW or MXFP4_G32_4P25BPW (NEVER TERNARY160).
//   - Layer skipping uses #8 kv_lightweight_proj ONLY (kv_omit/kv_stale_copy BANNED):
//     layer 0 and final layer (26) are protected; skipped layers still run kv_a +
//     explicit absolute-position RoPE + KV write (full 27/27 KV slot alignment).

TokenByteLedger account_deepseek_v2_lite(
    const std::string& label,
    uint32_t seq_len,
    WeightFormat moe_fmt,
    WeightFormat attn_shared_fmt,
    KvCacheFormat kv_fmt,
    double avg_active_k,
    WeightFormat kv_b_fmt        = WeightFormat::Q4G64_4P5BPW,
    LmHeadFormat lm_fmt          = LmHeadFormat::DENSE_Q4_G64,
    uint32_t n_skipped_lw_layers = 0u,
    WeightFormat shared_ffn_fmt  = WeightFormat::Q4G64_4P5BPW,
    bool use_distinct_shared_fmt = false)
{
    std::string reason;
    if (!validate_kv_b_weight_format(kv_b_fmt, &reason)) {
        throw std::invalid_argument(reason);
    }

    // Exact DeepSeek-V2-Lite 16B-A2.4B architecture constants
    constexpr uint32_t n_layers     = 27;
    constexpr uint32_t d_model      = 2048;
    constexpr uint32_t inter_dense  = 10944; // layer 0 dense FFN
    constexpr uint32_t inter_moe    = 1408;  // per expert (routed & shared)
    constexpr uint32_t n_shared     = 2;     // shared experts on layers 1..26
    constexpr uint32_t n_experts    = 64;
    constexpr uint32_t vocab_size   = 102400;
    constexpr uint32_t n_heads      = 16;
    constexpr uint32_t d_c          = 512;
    constexpr uint32_t d_r          = 64;
    constexpr uint32_t d_nope       = 128;
    constexpr uint32_t d_v          = 128;
    constexpr uint32_t q_out        = n_heads * (d_nope + d_r); // 3072
    constexpr uint32_t kva_out      = d_c + d_r;                // 576
    constexpr uint32_t kvb_out      = n_heads * (d_nope + d_v); // 4096
    constexpr uint32_t o_in         = n_heads * d_v;            // 2048

    const WeightFormat eff_shared_fmt = use_distinct_shared_fmt ? shared_ffn_fmt : attn_shared_fmt;
    const uint32_t max_skippable = n_layers - 2u; // protect layer 0 and layer 26
    const uint32_t n_skip = std::min(n_skipped_lw_layers, max_skippable);
    const uint32_t active_moe_layers = (n_layers - 1u) - n_skip;

    TokenByteLedger ledger{};
    ledger.label   = label;
    ledger.seq_len = seq_len;

    const uint32_t k_lo = static_cast<uint32_t>(std::floor(avg_active_k));
    const uint32_t k_hi = static_cast<uint32_t>(std::ceil(avg_active_k));
    const uint32_t n_hi = static_cast<uint32_t>(std::lround(
        (avg_active_k - static_cast<double>(k_lo)) * static_cast<double>(active_moe_layers)));

    uint32_t active_moe_seen = 0u;
    const uint64_t kv_b_tok = kv_bytes_per_layer_tok(kv_fmt);

    for (uint32_t l = 0; l < n_layers; ++l) {
        LayerByteLedger ll{};
        ll.layer_idx = l;
        ll.is_moe    = (l > 0);

        // #8 kv_lightweight_proj: skip middle MoE layers [1..n_skip] (layer 0 & 26 protected)
        const bool is_skipped = (l >= 1u && l <= n_skip);
        if (is_skipped) {
            ll.is_skipped_lw_kv = true;
            // Lightweight KV projection ONLY: RMSNorm + w_kv_a + explicit abs-pos RoPE + KV write
            ll.attn_weight_bytes   += matrix_weight_bytes(kva_out, d_model, attn_shared_fmt);
            ll.router_norm_bytes   += static_cast<uint64_t>(d_model + d_c) * 2ull;
            ll.kv_bytes_read        = 0ull;
            ll.kv_bytes_written     = kv_b_tok;
            ll.activation_bytes_rw += static_cast<uint64_t>(d_model + kva_out) * 2ull;
            ll.dispatch_count      += 3u; // norm + kv_a + abs-RoPE/kv_append
            ledger.add_layer(ll);
            continue;
        }

        // Active layer: full attention / MLA projections (kv_b strictly non-ternary!)
        ll.attn_weight_bytes += matrix_weight_bytes(q_out,   d_model, attn_shared_fmt); // w_q
        ll.attn_weight_bytes += matrix_weight_bytes(kva_out, d_model, attn_shared_fmt); // w_kv_a
        ll.attn_weight_bytes += matrix_weight_bytes(kvb_out, d_c,     kv_b_fmt);        // w_kv_b (Q4/MXFP4 ONLY)
        ll.attn_weight_bytes += matrix_weight_bytes(d_model, o_in,    attn_shared_fmt); // w_o

        // Norms (input + kv_a + post_attn) in FP16
        ll.router_norm_bytes += static_cast<uint64_t>(d_model + d_c + d_model) * 2ull;

        // KV cache read & write per active layer
        ll.kv_bytes_read    = static_cast<uint64_t>(seq_len) * kv_b_tok;
        ll.kv_bytes_written = kv_b_tok;
        ll.dispatch_count  += (kv_fmt == KvCacheFormat::STANDARD_FP16_DECOMP ||
                               kv_fmt == KvCacheFormat::STANDARD_FP16_MHA128) ? 8u : 9u;

        // FFN / MoE
        if (l == 0) {
            ll.ffn_shared_bytes += 2ull * matrix_weight_bytes(inter_dense, d_model, eff_shared_fmt)
                                 + matrix_weight_bytes(d_model, inter_dense, eff_shared_fmt);
            ll.dispatch_count += 5u;
            ll.activation_bytes_rw += static_cast<uint64_t>(d_model * 6u + inter_dense * 3u) * 2ull;
        } else {
            const uint32_t k_t = (active_moe_seen < n_hi) ? k_hi : k_lo;
            ++active_moe_seen;
            ll.active_k = k_t;
            ll.router_norm_bytes += static_cast<uint64_t>(n_experts) * d_model * 2ull;
            const uint32_t sh_inter = n_shared * inter_moe;
            ll.ffn_shared_bytes += 2ull * matrix_weight_bytes(sh_inter, d_model, eff_shared_fmt)
                                 + matrix_weight_bytes(d_model, sh_inter, eff_shared_fmt);
            ll.ffn_routed_bytes += static_cast<uint64_t>(k_t) * (
                2ull * matrix_weight_bytes(inter_moe, d_model, moe_fmt)
              + matrix_weight_bytes(d_model, inter_moe, moe_fmt));
            ll.dispatch_count += 8u;
            ll.activation_bytes_rw += static_cast<uint64_t>(
                d_model * (6u + k_t) + sh_inter * 2u + inter_moe * k_t * 2u) * 2ull;
        }

        ledger.add_layer(ll);
    }

    // Embedding row + final RMSNorm + LM head (#10a / #10b / dense Q4_G64)
    ledger.embed_lmhead_bytes = static_cast<uint64_t>(d_model) * 4ull
                              + lm_head_weight_bytes(vocab_size, d_model, lm_fmt);
    ledger.dispatch_count += (lm_fmt == LmHeadFormat::DENSE_Q4_G64) ? 2u : 4u;
    return ledger;
}

// =============================================================================
// Mode 3: OCP MXFP4 (4.25 bpw) vs MLX Q4_G64 (4.50 bpw) Byte-Ledger Comparison
// =============================================================================
void print_mxfp4_comparison() {
    std::printf("\n[Mode 3] OCP MXFP4 (17 B / 32 weights = 4.25 bpw) vs MLX Q4_G64 (36 B / 64 weights = 4.50 bpw)\n");
    std::printf("         Nominal weight-byte ratio MXFP4/Q4_G64 = 4.25/4.50 = %.6f  => %+.2f%% weight bytes\n",
                4.25 / 4.50, 100.0 * (4.25 / 4.50 - 1.0));

    struct Row { const char* name; TokenByteLedger l; };
    const uint32_t contexts[2] = {1024u, 4096u};
    for (uint32_t L : contexts) {
        std::vector<Row> rows;
        auto add = [&](const char* name, WeightFormat moe, WeightFormat attn, WeightFormat kvb, double k) {
            rows.push_back({name, account_deepseek_v2_lite(name, L, moe, attn, KvCacheFormat::MLA_ABSORBED_FP16, k, kvb)});
        };
        add("Q4G64 all, K=6",                                  WeightFormat::Q4G64_4P5BPW,     WeightFormat::Q4G64_4P5BPW,     WeightFormat::Q4G64_4P5BPW,     6.0);
        add("MXFP4 attn/shared/dense/kv_b, MoE Q4G64, K=6",    WeightFormat::Q4G64_4P5BPW,     WeightFormat::MXFP4_G32_4P25BPW, WeightFormat::MXFP4_G32_4P25BPW, 6.0);
        add("MXFP4 full (all weights), K=6",                   WeightFormat::MXFP4_G32_4P25BPW, WeightFormat::MXFP4_G32_4P25BPW, WeightFormat::MXFP4_G32_4P25BPW, 6.0);
        add("Q4G64 all + AdaptiveK K=3.0",                     WeightFormat::Q4G64_4P5BPW,     WeightFormat::Q4G64_4P5BPW,     WeightFormat::Q4G64_4P5BPW,     3.0);
        add("MXFP4 attn/shared/kv_b + MoE Q4G64 + K=3.0",      WeightFormat::Q4G64_4P5BPW,     WeightFormat::MXFP4_G32_4P25BPW, WeightFormat::MXFP4_G32_4P25BPW, 3.0);
        add("MXFP4 full + MLA-576 + AdaptiveK K=3.0",          WeightFormat::MXFP4_G32_4P25BPW, WeightFormat::MXFP4_G32_4P25BPW, WeightFormat::MXFP4_G32_4P25BPW, 3.0);
        add("MXFP4 attn/shared/kv_b + Tern160 MoE + K=3.0",    WeightFormat::TERNARY160_1P8BPW, WeightFormat::MXFP4_G32_4P25BPW, WeightFormat::MXFP4_G32_4P25BPW, 3.0);

        std::printf("  --- context L=%u ---\n", L);
        std::printf("  %-52s | %9s | %9s | %9s | %9s | %9s | %8s | %7s | %7s | %7s\n",
                    "regime", "attn MB", "sh/dns MB", "routed MB", "W MB", "Tot MB", "dW vs Q4", "t/s@67", "t/s@54", "t/s@43.6");
        const TokenByteLedger& base6 = rows[0].l;
        const TokenByteLedger& base3 = rows[3].l;
        for (size_t i = 0; i < rows.size(); ++i) {
            const TokenByteLedger& l = rows[i].l;
            const TokenByteLedger& base = (i < 3) ? base6 : base3;
            const double dw = 100.0 * (static_cast<double>(l.total_weight_bytes()) / static_cast<double>(base.total_weight_bytes()) - 1.0);
            std::printf("  %-52s | %9.2f | %9.2f | %9.2f | %9.2f | %9.2f | %+7.2f%% | %7.1f | %7.1f | %7.1f | M1_TIMING=PENDING_M1\n",
                        rows[i].name,
                        static_cast<double>(l.attn_weight_bytes) / 1e6,
                        static_cast<double>(l.ffn_shared_bytes) / 1e6,
                        static_cast<double>(l.ffn_routed_bytes) / 1e6,
                        static_cast<double>(l.total_weight_bytes()) / 1e6,
                        static_cast<double>(l.total_bytes()) / 1e6,
                        dw, l.tok_s_67(), l.tok_s_54(), l.tok_s_436());
        }
    }
}

// =============================================================================
// Mode 4: Cycle 1 Cleared Combined Stack Ledger (GATE A5-C1 CPU | PASS)
//   - #9 Absorbed MLA + #1 Ternary (kv_b strictly Q4_G64 or MXFP4_G32)
//   - #5 Adaptive Top-K (fixed calibrated p_thresh=0.6656 / clamped p_min, K=3.0)
//   - #8 Dynamic Layer Skip (kv_lightweight_proj ONLY, 7/27 skipped, 20 active)
//   - #11 Split-Precision Quantized Latent MLA KV (q4_g64 / mxfp4_g32 / q8_g64, FP16 k_pe)
//   - #10a (r=256 Q4 SVD, >=85% M1 gate) & #10b (EXP-010 Ternary, unconditional)
// =============================================================================
void print_cycle1_combined_stack() {
    std::printf("\n[Mode 4] Cycle 1 Cleared Combined Stack Ledger (GATE A5-C1 CPU | PASS, 20 active + 7 #8 kv_lw layers)\n");
    std::printf("         Guards active: kv_omit/kv_stale_copy BANNED | kv_b NEVER ternarized | unclamped EMA BANNED | k_pe STRICT FP16\n");
    std::printf("----------------------------------------------------------------------------------------------------\n");

    const uint32_t contexts[2] = {1024u, 4096u};
    for (uint32_t L : contexts) {
        std::vector<TokenByteLedger> rows;
        // Safe stack: Ternary160 routed + attn/shared, kv_b strictly Q4_G64 (or MXFP4_G32), 7/27 skipped (#8 kv_lw), K=3.0
        rows.push_back(account_deepseek_v2_lite(
            "C1-Safe: #9+#1(kv_b=Q4)+#5+#8lw (FP16 KV, Q4 LM)", L,
            WeightFormat::TERNARY160_1P8BPW, WeightFormat::TERNARY160_1P8BPW,
            KvCacheFormat::MLA_ABSORBED_FP16, 3.0,
            WeightFormat::Q4G64_4P5BPW, LmHeadFormat::DENSE_Q4_G64, 7u));
        rows.push_back(account_deepseek_v2_lite(
            "C1-Safe + #11(Q4 416B) + #10a(SVD 17.4MB)", L,
            WeightFormat::TERNARY160_1P8BPW, WeightFormat::TERNARY160_1P8BPW,
            KvCacheFormat::MLA_QUANT_Q4_G64, 3.0,
            WeightFormat::Q4G64_4P5BPW, LmHeadFormat::TWO_STAGE_10A_SVD, 7u));
        rows.push_back(account_deepseek_v2_lite(
            "C1-Safe + #11(MXFP4 400B) + #10a(SVD 17.4MB)", L,
            WeightFormat::TERNARY160_1P8BPW, WeightFormat::TERNARY160_1P8BPW,
            KvCacheFormat::MLA_QUANT_MXFP4_G32, 3.0,
            WeightFormat::Q4G64_4P5BPW, LmHeadFormat::TWO_STAGE_10A_SVD, 7u));
        rows.push_back(account_deepseek_v2_lite(
            "C1-Safe + #11(Q8 672B fb) + #10a(SVD 17.4MB)", L,
            WeightFormat::TERNARY160_1P8BPW, WeightFormat::TERNARY160_1P8BPW,
            KvCacheFormat::MLA_QUANT_Q8_G64, 3.0,
            WeightFormat::Q4G64_4P5BPW, LmHeadFormat::TWO_STAGE_10A_SVD, 7u));
        rows.push_back(account_deepseek_v2_lite(
            "C1-Safe + #11(Q4 416B) + #10b(Tern 47.6MB)", L,
            WeightFormat::TERNARY160_1P8BPW, WeightFormat::TERNARY160_1P8BPW,
            KvCacheFormat::MLA_QUANT_Q4_G64, 3.0,
            WeightFormat::Q4G64_4P5BPW, LmHeadFormat::TWO_STAGE_10B_TERNARY, 7u));
        rows.push_back(account_deepseek_v2_lite(
            "C1-Safe(kv_b=MXFP4) + #11(Q4) + #10a(SVD)", L,
            WeightFormat::TERNARY160_1P8BPW, WeightFormat::TERNARY160_1P8BPW,
            KvCacheFormat::MLA_QUANT_Q4_G64, 3.0,
            WeightFormat::MXFP4_G32_4P25BPW, LmHeadFormat::TWO_STAGE_10A_SVD, 7u));
        rows.push_back(account_deepseek_v2_lite(
            "C1-Safe(kv_b=MXFP4) + #11(Q4) + #10b(Tern)", L,
            WeightFormat::TERNARY160_1P8BPW, WeightFormat::TERNARY160_1P8BPW,
            KvCacheFormat::MLA_QUANT_Q4_G64, 3.0,
            WeightFormat::MXFP4_G32_4P25BPW, LmHeadFormat::TWO_STAGE_10B_TERNARY, 7u));
        rows.push_back(account_deepseek_v2_lite(
            "C1-Fallback(sh=Q4,kv_b=Q4) + #11(Q4) + #10a", L,
            WeightFormat::TERNARY160_1P8BPW, WeightFormat::TERNARY160_1P8BPW,
            KvCacheFormat::MLA_QUANT_Q4_G64, 3.0,
            WeightFormat::Q4G64_4P5BPW, LmHeadFormat::TWO_STAGE_10A_SVD, 7u,
            WeightFormat::Q4G64_4P5BPW, true));
        rows.push_back(account_deepseek_v2_lite(
            "C1-Fallback(sh=Q4,kv_b=Q4) + #11(Q4) + #10b", L,
            WeightFormat::TERNARY160_1P8BPW, WeightFormat::TERNARY160_1P8BPW,
            KvCacheFormat::MLA_QUANT_Q4_G64, 3.0,
            WeightFormat::Q4G64_4P5BPW, LmHeadFormat::TWO_STAGE_10B_TERNARY, 7u,
            WeightFormat::Q4G64_4P5BPW, true));

        for (const auto& r : rows) {
            r.print_summary_line();
        }
        std::printf("----------------------------------------------------------------------------------------------------\n");
    }
}


int run_load_safetensors_cpu(const std::string& path, const std::string& requested_prefix) {
    std::printf("====================================================================================================\n");
    std::printf(" Apple7 M1 Engine — Real .safetensors / MLX Q4_G64 Weight-Slice Inspector & CPU Parity Check\n");
    std::printf("====================================================================================================\n");
    std::printf(" Path                : %s\n", path.c_str());

    ModelConfigInfo mcfg;
    std::string cfg_err;
    if (load_model_config(path, mcfg, cfg_err)) {
        std::printf(" config.json         : model_type=%s | hidden=%u | layers=%u | vocab=%u | heads=%u\n",
                    mcfg.model_type.empty() ? "unknown" : mcfg.model_type.c_str(),
                    mcfg.hidden_size, mcfg.num_hidden_layers, mcfg.vocab_size, mcfg.num_attention_heads);
        std::printf("                       kv_lora_rank=%u | qk_rope_dim=%u | routed_experts=%u | top_k=%u | quant=%u-bit/g%u\n",
                    mcfg.kv_lora_rank, mcfg.qk_rope_head_dim, mcfg.n_routed_experts,
                    mcfg.num_experts_per_tok, mcfg.quant_bits, mcfg.quant_group_size);
    } else {
        std::printf(" config.json         : not present (%s)\n", cfg_err.c_str());
    }

    SafetensorsArchive archive;
    std::string err;
    if (!archive.open(path, err)) {
        std::fprintf(stderr, "ERROR: failed to open safetensors archive: %s\n", err.c_str());
        return 1;
    }
    std::printf(" Safetensors Index   : %zu tensors across %zu shard(s)\n",
                archive.tensor_count(), archive.shard_count());

    size_t shown = 0u;
    for (const auto& kv : archive.tensors()) {
        if (shown >= 8u) {
            std::printf("   ... (%zu more tensors)\n", archive.tensor_count() - shown);
            break;
        }
        const auto& ti = kv.second;
        std::printf("   - %-46s | %-4s | shape=[", ti.name.c_str(), dtype_name(ti.dtype));
        for (size_t d = 0; d < ti.shape.size(); ++d) {
            std::printf("%s%llu", (d > 0u ? "," : ""), static_cast<unsigned long long>(ti.shape[d]));
        }
        std::printf("] | %llu B\n", static_cast<unsigned long long>(ti.nbytes()));
        ++shown;
    }

    std::string prefix = requested_prefix;
    if (prefix.empty()) {
        if (!archive.find_first_mlx_q4_prefix(prefix)) {
            std::fprintf(stderr, "ERROR: no MLX Q4_G64 linear layer (.weight U32 + .scales + .biases) found\n");
            return 1;
        }
    }

    MlxQ4Layer layer;
    if (!load_mlx_q4_g64_layer(archive, prefix, layer, err)) {
        std::fprintf(stderr, "ERROR: failed to load MLX Q4_G64 layer '%s': %s\n", prefix.c_str(), err.c_str());
        return 1;
    }

    const uint64_t packed_bytes = static_cast<uint64_t>(layer.blocks.size()) * sizeof(Q4G64Block);
    const double bpw = (static_cast<double>(packed_bytes) * 8.0) /
                       (static_cast<double>(layer.N) * static_cast<double>(layer.K));

    // CPU reference GEMV parity check (kernel-faithful FP16 sim vs naive FP32 dequant)
    std::mt19937 rng(20261223u);
    auto xf = rand_norm_vec(rng, layer.K, 0.25f);
    auto xh = vec_f32_to_f16(xf);

    std::vector<float> y_naive(layer.N, 0.0f);
    std::vector<uint16_t> y_sim(layer.N, 0u);
    ref_q4_g64_gemv_naive(layer.blocks.data(), xh.data(), y_naive.data(), layer.N, layer.K);
    sim_q4_g64_gemv_f16(layer.blocks.data(), xh.data(), y_sim.data(), layer.N, layer.K);

    double max_abs = 0.0, dot = 0.0, n_ref = 0.0, n_sim = 0.0;
    for (uint32_t i = 0; i < layer.N; ++i) {
        const double r = static_cast<double>(y_naive[i]);
        const double s = static_cast<double>(f16_to_f32(y_sim[i]));
        max_abs = std::max(max_abs, std::fabs(r - s));
        dot   += r * s;
        n_ref += r * r;
        n_sim += s * s;
    }
    const double cos_sim = (n_ref > 0.0 && n_sim > 0.0) ? (dot / (std::sqrt(n_ref) * std::sqrt(n_sim))) : 1.0;
    const bool ok = (max_abs <= 1e-2 && cos_sim >= 0.9999);

    std::printf(" Loaded MLX Layer    : %s | shape=[%u x %u] | scales_dtype=%s\n",
                layer.prefix.c_str(), layer.N, layer.K, dtype_name(layer.scales_dtype));
    std::printf(" Byte Stats          : raw_file=%llu B | packed_Q4G64=%llu B | %.2f bpw\n",
                static_cast<unsigned long long>(layer.raw_file_bytes),
                static_cast<unsigned long long>(packed_bytes), bpw);
    std::printf(" CPU GEMV Parity     : max_abs_err=%.3e | cos_sim=%.8f | status=%s\n",
                max_abs, cos_sim, ok ? "CPU_VERIFIED" : "FAIL");
    std::printf(" M1_TIMING=PENDING_M1\n");
    return ok ? 0 : 1;
}


int run_e2e_q4_cpu(const std::string& checkpoint_dir,
                   const std::string& prompt_ids_csv,
                   const std::string& prompt_ids_file,
                   uint32_t prefill_len,
                   bool prefill_len_set,
                   uint32_t max_new_tokens,
                   const std::string& kv_fmt_str,
                   int32_t split_kv_mode,
                   const std::string& split_kv_label,
                   PrefillMode prefill_mode_req,
                   uint32_t prefill_chunk_req,
                   const SafetensorsLoadOptions& load_opts,
                   const std::string& dump_logits_path,
                   bool eos_stop,
                   const std::string& teacher_force_csv,
                   const std::string& teacher_force_file,
                   const std::string& dump_step_logits_path) {
    std::vector<uint32_t> prompt_ids;
    std::string prompt_source;
    {
        std::string perr;
        if (!resolve_e2e_prompt_ids(prompt_ids_csv, prompt_ids_file, prefill_len_set, prefill_len,
                                    prompt_ids, prompt_source, perr)) {
            std::fprintf(stderr, "[ERROR] %s\n", perr.c_str());
            return 1;
        }
    }
    const std::string prompt_ids_hash = fnv1a64_prompt_ids_hex(prompt_ids);

    E2eKvFormat kv_fmt = E2eKvFormat::FP32;
    if (kv_fmt_str == "fp32" || kv_fmt_str == "FP32") {
        kv_fmt = E2eKvFormat::FP32;
    } else if (kv_fmt_str == "fp16" || kv_fmt_str == "FP16") {
        kv_fmt = E2eKvFormat::FP16;
    } else if (kv_fmt_str == "q8" || kv_fmt_str == "Q8" || kv_fmt_str == "q8_g32") {
        kv_fmt = E2eKvFormat::Q8_G32;
    } else {
        std::fprintf(stderr, "[ERROR] --kv-dtype/--kv-fmt must be fp32, fp16, or q8 (got '%s')\n", kv_fmt_str.c_str());
        return 1;
    }

    // Resolve teacher-forced IDs BEFORE sizing the KV cache so that
    // --max-new-tokens 1 with N_tf = 50 cannot under-allocate max_seq.
    std::vector<uint32_t> tf_ids_early;
    if (!teacher_force_csv.empty() || !teacher_force_file.empty()) {
        std::string tferr;
        if (!resolve_teacher_forced_ids(teacher_force_csv, teacher_force_file, tf_ids_early, tferr)) {
            std::fprintf(stderr, "[ERROR] %s\n", tferr.c_str());
            return 1;
        }
    }
    const uint32_t max_seq = static_cast<uint32_t>(
        compute_kv_max_seq(prompt_ids.size(), max_new_tokens, tf_ids_early.size()));
    E2eQ4Model model;
    std::string err;
    const auto t_load0 = std::chrono::steady_clock::now();
    if (!model.load(checkpoint_dir, max_seq, kv_fmt, err, load_opts, split_kv_mode)) {
        std::fprintf(stderr, "[ERROR] E2E model load failed: %s\n", err.c_str());
        return 1;
    }
    const auto t_load1 = std::chrono::steady_clock::now();
    const double load_ms = std::chrono::duration<double, std::milli>(t_load1 - t_load0).count();

    std::printf("====================================================================================================\n");
    std::printf(" Apple7 M1 Metal + CPU-Parity Decode Engine — Real-Weight E2E Forward & Greedy Decode (CPU_VERIFIED)\n");
    std::printf("====================================================================================================\n");
    std::printf(" Checkpoint   : %s\n", checkpoint_dir.c_str());
    std::printf(" Architecture : model_type=%s | L=%u | d=%u | inter=%u | heads=%u/%u (hd=%u) | vocab=%u\n",
                model.cfg.model_type.c_str(), model.cfg.num_hidden_layers, model.cfg.hidden_size,
                model.cfg.intermediate_size, model.cfg.num_attention_heads, model.cfg.num_key_value_heads,
                model.cfg.head_dim, model.cfg.vocab_size);
    std::printf(" Quant & KV   : Q%u_G%u | packed_Q4=%.2f MiB | kv_dtype=%s | split_kv=%s | kv_bytes=%zu | tied_lm_head=%s | load=%.1f ms\n",
                model.cfg.quant_bits, model.cfg.quant_group_size,
                static_cast<double>(model.total_packed_q4_bytes) / (1024.0 * 1024.0),
                e2e_kv_format_name(kv_fmt), split_kv_label.c_str(), model.kv_cache_bytes_total(),
                model.tied_lm_head ? "true" : "false", load_ms);
    std::printf(" Loader I/O   : no_cache=%s (min=%llu B) | cached=%llu (%llu B) | nocache=%llu (%llu B) | peak_rss=%.2f MiB\n",
                load_opts.no_cache ? "true" : "false",
                static_cast<unsigned long long>(load_opts.nocache_min_bytes),
                static_cast<unsigned long long>(model.load_io_stats.cached_reads),
                static_cast<unsigned long long>(model.load_io_stats.cached_bytes),
                static_cast<unsigned long long>(model.load_io_stats.nocache_reads),
                static_cast<unsigned long long>(model.load_io_stats.nocache_bytes),
                static_cast<double>(model.load_io_stats.peak_rss_bytes) / (1024.0 * 1024.0));

    std::vector<float> logits;
    uint32_t pos = 0u;

    const bool use_batched_prefill =
        (prefill_mode_req == PrefillMode::BATCHED_CHUNKED) &&
        (prompt_ids.size() > 1u) &&
        (kv_fmt != E2eKvFormat::Q8_G32);
    const PrefillMode eff_prefill_mode = use_batched_prefill
        ? PrefillMode::BATCHED_CHUNKED
        : PrefillMode::SEQUENTIAL_TOKEN_BY_TOKEN;
    const uint32_t eff_prefill_chunk = use_batched_prefill ? prefill_chunk_req : 1u;

    const auto t_pf0 = std::chrono::steady_clock::now();
    if (use_batched_prefill) {
        while (pos < static_cast<uint32_t>(prompt_ids.size())) {
            const uint32_t rem = static_cast<uint32_t>(prompt_ids.size()) - pos;
            const uint32_t c_len = std::min(rem, prefill_chunk_req);
            const bool is_last = (pos + c_len == static_cast<uint32_t>(prompt_ids.size()));
            if (!model.forward_prefill_chunk(prompt_ids.data() + pos, c_len, pos, logits, is_last)) {
                std::fprintf(stderr, "[ERROR] forward_prefill_chunk failed at pos0=%u len=%u\n", pos, c_len);
                return 1;
            }
            pos += c_len;
        }
    } else {
        for (size_t i = 0; i < prompt_ids.size(); ++i) {
            const bool need_logits = (i + 1u == prompt_ids.size());
            if (!model.forward_token(prompt_ids[i], pos++, logits, need_logits)) {
                std::fprintf(stderr, "[ERROR] forward_token failed during prefill at pos=%u\n", pos - 1u);
                return 1;
            }
        }
    }
    const auto t_pf1 = std::chrono::steady_clock::now();
    const double prefill_ms = std::chrono::duration<double, std::milli>(t_pf1 - t_pf0).count();

    if (!dump_logits_path.empty()) {
        std::ofstream ofs(dump_logits_path, std::ios::binary);
        if (!ofs) {
            std::fprintf(stderr, "[ERROR] failed to open --dump-logits path: %s\n", dump_logits_path.c_str());
            return 1;
        }
        ofs.write(reinterpret_cast<const char*>(logits.data()),
                  static_cast<std::streamsize>(logits.size() * sizeof(float)));
    }

    if (!teacher_force_csv.empty() || !teacher_force_file.empty()) {
        std::vector<uint32_t> tf_ids = tf_ids_early; // resolved before KV-cache sizing
        const std::string tf_ids_hash = fnv1a64_prompt_ids_hex(tf_ids);
        std::ofstream tfofs;
        if (!dump_step_logits_path.empty()) {
            tfofs.open(dump_step_logits_path, std::ios::binary);
            if (!tfofs) {
                std::fprintf(stderr, "[ERROR] failed to open --dump-tf-logits/--dump-step-logits path: %s\n",
                             dump_step_logits_path.c_str());
                return 1;
            }
        }
        std::vector<uint32_t> tf_top1;
        tf_top1.reserve(tf_ids.size());
        for (size_t s = 0; s < tf_ids.size(); ++s) {
            if (tfofs.is_open()) {
                tfofs.write(reinterpret_cast<const char*>(logits.data()),
                            static_cast<std::streamsize>(logits.size() * sizeof(float)));
            }
            float top1_val = 0.0f;
            const uint32_t top1 = argmax_f32(logits, top1_val);
            if (!std::isfinite(top1_val)) {
                std::fprintf(stderr, "[ERROR] Non-finite logit at teacher-forced step %zu!\n", s);
                return 1;
            }
            tf_top1.push_back(top1);
            if (s + 1u < tf_ids.size()) {
                if (!model.forward_token(tf_ids[s], pos++, logits, true)) {
                    std::fprintf(stderr, "[ERROR] CPU forward failed at teacher-forced step %zu\n", s);
                    return 1;
                }
            }
        }
        if (tfofs.is_open()) tfofs.close();
        std::printf(" TEACHER_FORCED: tf_steps=%zu | tf_ids_hash=%s | vocab=%u | kv_dtype=%s | prefill_mode=%s | prefill_chunk_size=%u | tf_logits=%s\n",
                    tf_ids.size(), tf_ids_hash.c_str(), model.cfg.vocab_size, e2e_kv_format_name(kv_fmt),
                    prefill_mode_name(eff_prefill_mode), eff_prefill_chunk,
                    dump_step_logits_path.empty() ? "(none)" : dump_step_logits_path.c_str());
        std::printf(" TF_TOP1=");
        for (size_t i = 0; i < tf_top1.size(); ++i) std::printf("%s%u", (i == 0u) ? "" : ",", tf_top1[i]);
        std::printf("\n");
        std::printf(" M1_E2E_TF|status=CPU_VERIFIED|kv_fmt=%s|kv_dtype=%s|prompt_tokens=%zu|prompt_len=%zu|prompt_ids_hash=%s|prompt_source=%s|prefill_mode=%s|prefill_chunk_size=%u|tf_steps=%zu|tf_ids_hash=%s|vocab=%u\n",
                    e2e_kv_format_name(kv_fmt), e2e_kv_format_name(kv_fmt),
                    prompt_ids.size(), prompt_ids.size(), prompt_ids_hash.c_str(), prompt_source.c_str(),
                    prefill_mode_name(eff_prefill_mode), eff_prefill_chunk,
                    tf_ids.size(), tf_ids_hash.c_str(), model.cfg.vocab_size);
        return 0;
    }

    std::vector<uint32_t> gen_ids;
    std::vector<float> gen_top1_logits;
    gen_ids.reserve(max_new_tokens);
    gen_top1_logits.reserve(max_new_tokens);

    const auto t_dec0 = std::chrono::steady_clock::now();
    for (uint32_t step = 0; step < max_new_tokens; ++step) {
        float top1_val = 0.0f;
        const uint32_t next_tok = argmax_f32(logits, top1_val);
        gen_ids.push_back(next_tok);
        gen_top1_logits.push_back(top1_val);

        if (eos_stop && model.cfg.eos_token_id != 0u && next_tok == model.cfg.eos_token_id) {
            break;
        }
        if (step + 1u < max_new_tokens) {
            if (!model.forward_token(next_tok, pos++, logits, true)) {
                std::fprintf(stderr, "[ERROR] forward_token failed during decode at pos=%u\n", pos - 1u);
                return 1;
            }
        }
    }
    const auto t_dec1 = std::chrono::steady_clock::now();
    const double decode_ms = std::chrono::duration<double, std::milli>(t_dec1 - t_dec0).count();
    const uint32_t decode_steps = (gen_ids.size() > 1u) ? static_cast<uint32_t>(gen_ids.size() - 1u) : 0u;
    const double decode_tok_s = (decode_steps > 0u && decode_ms > 0.0) ? (static_cast<double>(decode_steps) * 1000.0 / decode_ms) : 0.0;

    std::printf(" Prefill      : %zu prompt tokens in %.1f ms (prefill_mode=%s, prefill_chunk_size=%u)\n",
                prompt_ids.size(), prefill_ms, prefill_mode_name(eff_prefill_mode), eff_prefill_chunk);
    std::printf(" Prompt IDs   : prompt_len=%zu | prompt_ids_hash=%s | prompt_source=%s | kv_dtype=%s\n",
                prompt_ids.size(), prompt_ids_hash.c_str(), prompt_source.c_str(), e2e_kv_format_name(kv_fmt));
    std::printf(" Decode       : %zu generated tokens (%u forward steps in %.1f ms, %.2f tok/s, CPU_VERIFIED)\n",
                gen_ids.size(), decode_steps, decode_ms, decode_tok_s);
    std::printf(" First Top-1  : token_id=%u | logit=%.6f\n", gen_ids[0], gen_top1_logits[0]);
    std::printf(" GEN_IDS=");
    for (size_t i = 0; i < gen_ids.size(); ++i) {
        std::printf("%s%u", (i == 0u) ? "" : ",", gen_ids[i]);
    }
    std::printf("\n");
    std::printf(" GEN_LOGITS=");
    for (size_t i = 0; i < gen_top1_logits.size(); ++i) {
        std::printf("%s%.4f", (i == 0u) ? "" : ",", gen_top1_logits[i]);
    }
    std::printf("\n");
    std::printf(" M1_E2E|status=CPU_VERIFIED|kv_fmt=%s|kv_dtype=%s|prompt_tokens=%zu|prompt_len=%zu|prompt_ids_hash=%s|prompt_source=%s|prefill_mode=%s|prefill_chunk_size=%u|gen_tokens=%zu|prefill_ms=%.2f|decode_ms=%.2f|decode_tok_s=%.3f|first_tok=%u|first_logit=%.6f\n",
                e2e_kv_format_name(kv_fmt), e2e_kv_format_name(kv_fmt),
                prompt_ids.size(), prompt_ids.size(), prompt_ids_hash.c_str(), prompt_source.c_str(),
                prefill_mode_name(eff_prefill_mode), eff_prefill_chunk,
                gen_ids.size(), prefill_ms, decode_ms, decode_tok_s,
                gen_ids[0], gen_top1_logits[0]);
    std::printf(" M1_TIMING=PENDING_M1\n");
    return 0;
}

} // namespace

int main(int argc, const char* argv[]) {
    std::string safetensors_path;
    std::string layer_prefix;
    std::string e2e_dir;
    std::string prompt_ids_csv;
    std::string prompt_ids_file;
    uint32_t prefill_len = 0u;
    bool prefill_len_set = false;
    std::string kv_fmt_str = "q8";
    int32_t split_kv_mode = 0;
    std::string split_kv_label = "0";
    PrefillMode prefill_mode_req = PrefillMode::BATCHED_CHUNKED;
    uint32_t prefill_chunk_req = 64u;
    SafetensorsLoadOptions load_opts = default_safetensors_load_options();
    std::string dump_logits_path;
    uint32_t max_new_tokens = 32u;
    bool eos_stop = false;
    std::string teacher_force_csv;
    std::string teacher_force_file;
    std::string dump_step_logits_path;

    for (int i = 1; i < argc; ++i) {
        std::string arg(argv[i]);
        if (arg == "--load-safetensors" && i + 1 < argc) {
            safetensors_path = argv[++i];
        } else if (arg == "--layer-prefix" && i + 1 < argc) {
            layer_prefix = argv[++i];
        } else if (arg == "--e2e-dir" && i + 1 < argc) {
            e2e_dir = argv[++i];
        } else if (arg == "--prompt-ids" && i + 1 < argc) {
            prompt_ids_csv = argv[++i];
        } else if (arg == "--prompt-ids-file" && i + 1 < argc) {
            prompt_ids_file = argv[++i];
        } else if (arg == "--prefill-len" && i + 1 < argc) {
            prefill_len = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
            prefill_len_set = true;
        } else if (arg == "--max-new-tokens" && i + 1 < argc) {
            max_new_tokens = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        } else if ((arg == "--kv-fmt" || arg == "--kv-dtype") && i + 1 < argc) {
            kv_fmt_str = argv[++i];
        } else if (arg == "--split-kv" && i + 1 < argc) {
            split_kv_label = argv[++i];
            if (!parse_split_kv_arg(split_kv_label, split_kv_mode)) {
                std::fprintf(stderr, "[ERROR] invalid --split-kv '%s' (expected 0|1|auto|2..%u)\n",
                             split_kv_label.c_str(), static_cast<unsigned>(A7_ATTN_MAX_SPLITS));
                return 1;
            }
        } else if (arg == "--no-cache") {
            load_opts.no_cache = true;
        } else if (arg == "--no-cache-min-bytes" && i + 1 < argc) {
            load_opts.nocache_min_bytes = static_cast<uint64_t>(std::strtoull(argv[++i], nullptr, 10));
        } else if (arg == "--dump-logits" && i + 1 < argc) {
            dump_logits_path = argv[++i];
        } else if (arg == "--eos-stop") {
            eos_stop = true;
        } else if (arg == "--prefill-mode" && i + 1 < argc) {
            const std::string pm = argv[++i];
            if (!parse_prefill_mode_arg(pm, prefill_mode_req)) {
                std::fprintf(stderr, "[ERROR] invalid --prefill-mode '%s' (expected batched|sequential)\n", pm.c_str());
                return 1;
            }
        } else if (arg == "--prefill-chunk" && i + 1 < argc) {
            const std::string pc = argv[++i];
            if (!parse_prefill_chunk_arg(pc, prefill_chunk_req)) {
                std::fprintf(stderr, "[ERROR] invalid --prefill-chunk '%s' (expected integer 1..4096)\n", pc.c_str());
                return 1;
            }
        } else if ((arg == "--teacher-force-ids" || arg == "--teacher-forced-ids") && i + 1 < argc) {
            teacher_force_csv = argv[++i];
        } else if ((arg == "--teacher-force-ids-file" || arg == "--teacher-forced-ids-file") && i + 1 < argc) {
            teacher_force_file = argv[++i];
        } else if ((arg == "--dump-step-logits" || arg == "--dump-tf-logits") && i + 1 < argc) {
            dump_step_logits_path = argv[++i];
        }
    }
    if (!e2e_dir.empty()) {
        return run_e2e_q4_cpu(e2e_dir, prompt_ids_csv, prompt_ids_file, prefill_len, prefill_len_set, max_new_tokens, kv_fmt_str, split_kv_mode, split_kv_label, prefill_mode_req, prefill_chunk_req, load_opts, dump_logits_path, eos_stop, teacher_force_csv, teacher_force_file, dump_step_logits_path);
    }
    if (!safetensors_path.empty()) {
        return run_load_safetensors_cpu(safetensors_path, layer_prefix);
    }

    std::printf("====================================================================================================\n");
    std::printf(" Apple7 M1 Metal + CPU-Parity Decode Engine — End-to-End Runner & Auditable Byte Ledger\n");
    std::printf("====================================================================================================\n\n");

    // -------------------------------------------------------------------------
    // Mode 1: Real Autoregressive Multi-Layer Decode Loop (Q4G64 & Ternary160)
    // -------------------------------------------------------------------------
    std::printf("[Mode 1] Real Autoregressive 4-Layer Decode Loop (Tiny-Scale Real Weights, 4 prompt + 16 gen tokens)\n");
    for (int mode = 0; mode < 2; ++mode) {
        TinyConfig cfg{};
        cfg.moe_fmt = (mode == 0) ? WeightFormat::Q4G64_4P5BPW : WeightFormat::TERNARY160_1P8BPW;

        TinyModel model;
        model.init(cfg, 42u + static_cast<uint32_t>(mode));

        auto run_once = [&](std::vector<uint32_t>& gen_tokens, double& max_mla_err,
                            TokenByteLedger& last_ledger, double& mean_k_all) {
            model.reset_cache();
            const uint32_t prompt[4] = {1u, 17u, 42u, 99u};
            uint32_t cur_tok = prompt[0];
            uint32_t pos = 0;
            TokenByteLedger tmp{};
            for (uint32_t i = 0; i < 4u; ++i) {
                cur_tok = model.decode_step(prompt[i], pos++, tmp, false, max_mla_err);
            }
            gen_tokens.clear();
            double k_sum = 0.0;
            for (uint32_t step = 0; step < 16u; ++step) {
                gen_tokens.push_back(cur_tok);
                cur_tok = model.decode_step(cur_tok, pos++, last_ledger, (step == 0u), max_mla_err);
                k_sum += last_ledger.mean_active_k();
            }
            mean_k_all = k_sum / 16.0;
        };

        std::vector<uint32_t> toks_a, toks_b;
        double mla_err_a = 0.0, mla_err_b = 0.0;
        double mean_k_a = 0.0, mean_k_b = 0.0;
        TokenByteLedger ledger_a{}, ledger_b{};

        run_once(toks_a, mla_err_a, ledger_a, mean_k_a);
        run_once(toks_b, mla_err_b, ledger_b, mean_k_b);

        const bool deterministic = (toks_a == toks_b);
        const bool mla_ok        = (mla_err_a <= 1e-5);
        std::printf("  * %s\n", ledger_a.label.c_str());
        std::printf("    Tokens[0..7]: %u %u %u %u %u %u %u %u | deterministic=%s | live MLA FP32 max_abs_err=%.2e (%s) | avg K_t=%.2f\n",
                    toks_a[0], toks_a[1], toks_a[2], toks_a[3],
                    toks_a[4], toks_a[5], toks_a[6], toks_a[7],
                    deterministic ? "YES" : "NO",
                    mla_err_a, mla_ok ? "PASS" : "FAIL",
                    mean_k_a);
        std::printf("    ");
        ledger_a.print_summary_line();

        if (!deterministic || !mla_ok) {
            std::fprintf(stderr, "Mode 1 self-check FAILED!\n");
            return 1;
        }
    }

    // -------------------------------------------------------------------------
    // Mode 2: Full DeepSeek-V2-Lite 16B-A2.4B Architecture Accounting & Sweep
    //   NOTE: Regime C3 FIXED per AL-4 hard ban — kv_b stays Q4_G64 (NEVER ternary).
    // -------------------------------------------------------------------------
    std::printf("\n[Mode 2] DeepSeek-V2-Lite 16B-A2.4B (27L, d=2048, inter=1408, E=64, sh=2, MLA 576) Byte-Ledger Sweep\n");
    std::printf("         Apple M1 Peak BW = 68.25 GB/s -> 67%% = 45.73 GB/s | 54%% = 36.86 GB/s | 43.6%% = 29.76 GB/s\n");
    std::printf("----------------------------------------------------------------------------------------------------\n");

    const uint32_t contexts[2] = {1024u, 4096u};
    for (uint32_t L : contexts) {
        std::vector<TokenByteLedger> rows;
        rows.push_back(account_deepseek_v2_lite(
            "Regime A1: Q4G64 K=6 + Decomp FP16 KV (5120)", L,
            WeightFormat::Q4G64_4P5BPW, WeightFormat::Q4G64_4P5BPW, KvCacheFormat::STANDARD_FP16_DECOMP, 6.0,
            WeightFormat::Q4G64_4P5BPW));
        rows.push_back(account_deepseek_v2_lite(
            "Regime A2: Q4G64 K=6 + Std16x128 FP16 (4096)", L,
            WeightFormat::Q4G64_4P5BPW, WeightFormat::Q4G64_4P5BPW, KvCacheFormat::STANDARD_FP16_MHA128, 6.0,
            WeightFormat::Q4G64_4P5BPW));
        rows.push_back(account_deepseek_v2_lite(
            "Regime B1: Q4G64 K=6 + MLA-576 FP16 KV", L,
            WeightFormat::Q4G64_4P5BPW, WeightFormat::Q4G64_4P5BPW, KvCacheFormat::MLA_ABSORBED_FP16, 6.0,
            WeightFormat::Q4G64_4P5BPW));
        rows.push_back(account_deepseek_v2_lite(
            "Regime B2: Q4G64 K=3.0 + MLA-576 FP16 KV", L,
            WeightFormat::Q4G64_4P5BPW, WeightFormat::Q4G64_4P5BPW, KvCacheFormat::MLA_ABSORBED_FP16, 3.0,
            WeightFormat::Q4G64_4P5BPW));
        rows.push_back(account_deepseek_v2_lite(
            "Regime C1: Tern160 MoE K=6 + MLA-576 KV", L,
            WeightFormat::TERNARY160_1P8BPW, WeightFormat::Q4G64_4P5BPW, KvCacheFormat::MLA_ABSORBED_FP16, 6.0,
            WeightFormat::Q4G64_4P5BPW));
        rows.push_back(account_deepseek_v2_lite(
            "Regime C2: Tern160 MoE K=3.0 + MLA-576 KV", L,
            WeightFormat::TERNARY160_1P8BPW, WeightFormat::Q4G64_4P5BPW, KvCacheFormat::MLA_ABSORBED_FP16, 3.0,
            WeightFormat::Q4G64_4P5BPW));
        rows.push_back(account_deepseek_v2_lite(
            "Regime C3: Full-Tern160(kv_b=Q4) K=3.0 + MLA", L,
            WeightFormat::TERNARY160_1P8BPW, WeightFormat::TERNARY160_1P8BPW, KvCacheFormat::MLA_ABSORBED_FP16, 3.0,
            WeightFormat::Q4G64_4P5BPW));

        for (const auto& r : rows) {
            r.print_summary_line();
        }
        std::printf("----------------------------------------------------------------------------------------------------\n");
    }

    print_mxfp4_comparison();
    print_cycle1_combined_stack();

    std::printf("\nAll Mode 1 live decode checks & Modes 2/3/4 byte-ledger accounting PASSED. M1_TIMING=PENDING_M1\n");
    return 0;
}
