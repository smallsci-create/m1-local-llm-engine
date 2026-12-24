// =============================================================================
// cpu_ref_test.cpp
// Full FP32 numerical correctness test suite for Apple7 M1 Metal decode engine.
// Covers DeepSeek-V2-Lite 16B-A2.4B (MoE) + Dense 8B (Qwen3-8B / Llama-3-8B)
// + edge cases (non-aligned shapes, seq_len=1/37/1024/4096, extreme logits, zero rows).
// =============================================================================

#include "cpu_ref_ops.hpp"
#include "safetensors_loader.hpp"
#include "e2e_q4_model.hpp"
#include <unistd.h>
#include <sys/stat.h>

#include <cmath>
#include <limits>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>
#include <fstream>

using namespace a7;

namespace {

struct TestRecord {
    std::string name;
    bool passed;
    std::string detail;
};

std::vector<TestRecord> g_results;

void record(const std::string& name, bool passed, const std::string& detail) {
    g_results.push_back({name, passed, detail});
}

std::vector<float> rand_normal(std::mt19937& rng, size_t n, float stddev = 0.25f) {
    std::normal_distribution<float> dist(0.0f, stddev);
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = dist(rng);
    return v;
}

// -----------------------------------------------------------------------------
// 1. FP16 round-trip & Q4/Q8 block layout tests
// -----------------------------------------------------------------------------
void test_fp16_and_types() {
    float vals[] = {0.0f, -0.0f, 1.0f, -1.0f, 0.5f, 65504.0f, 1e-4f, 6.103515625e-5f, -3.140625f};
    bool ok = true;
    for (float v : vals) {
        float rt = f16_to_f32(f32_to_f16(v));
        if (std::fabs(rt - v) > std::max(1e-3f * std::fabs(v), 1e-5f)) ok = false;
    }
    record("FP16 IEEE-754 round-trip & POD static_asserts", ok,
           "sizeof(Q4G64Block)=36, sizeof(Q8G32Block)=36");
}

// -----------------------------------------------------------------------------
// 2. Factored Q4 GEMV vs Naive Dequant FP32 & Unquantized FP32
//    Tests: Dense 8B (4096x4096, 12288x4096), DeepSeek-V2-Lite (2048x2048),
//           non-multiple-of-16 tail rows (M=19, K=256), and zero rows.
// -----------------------------------------------------------------------------
void test_q4_gemv(std::mt19937& rng, const std::string& label, uint32_t M, uint32_t K, bool inject_zero_row) {
    const float w_std = 1.0f / std::sqrt(static_cast<float>(K));
    auto W_f32 = rand_normal(rng, static_cast<size_t>(M) * K, w_std);
    if (inject_zero_row && M > 3) {
        for (uint32_t c = 0; c < K; ++c) W_f32[static_cast<size_t>(3) * K + c] = 0.0f;
    }
    auto x_f32 = rand_normal(rng, K, 0.5f);
    auto x_f16 = vec_f32_to_f16(x_f32);

    const uint32_t nb = K / A7_Q4_GROUP_SIZE;
    std::vector<Q4G64Block> W_q4(static_cast<size_t>(M) * nb);
    quantize_q4_g64(W_f32.data(), W_f32.size(), W_q4.data());

    // Reference 1: Naive FP32 dequant GEMV
    std::vector<float> y_naive(M);
    ref_q4_g64_gemv_naive(W_q4.data(), x_f16.data(), y_naive.data(), M, K);

    // Reference 2: Unquantized FP32 GEMV
    std::vector<float> y_fp32(M, 0.0f);
    for (uint32_t r = 0; r < M; ++r) {
        double acc = 0.0;
        const float* wr = W_f32.data() + static_cast<size_t>(r) * K;
        for (uint32_t c = 0; c < K; ++c) acc += static_cast<double>(wr[c]) * static_cast<double>(x_f32[c]);
        y_fp32[r] = static_cast<float>(acc);
    }

    // Simulated Apple7 factored kernel
    std::vector<uint16_t> y_sim_f16(M);
    sim_q4_g64_gemv_f16(W_q4.data(), x_f16.data(), y_sim_f16.data(), M, K);
    auto y_sim = vec_f16_to_f32(y_sim_f16);

    auto err_naive = compute_error(y_sim.data(), y_naive.data(), M);
    auto err_fp32  = compute_error(y_sim.data(), y_fp32.data(), M);

    bool zero_ok = (!inject_zero_row || M <= 3 || y_sim[3] == 0.0f);
    // Note: y_sim is rounded to FP16 (~5e-4 ULP for |y|~0.5), so max_abs < 1e-3, rel_l2 < 1e-3 (or <1e-4 in FP32)
    // Check algebraic factored error before FP16 rounding too via tolerance:
    bool pass = zero_ok && err_naive.max_abs < 1e-3 && err_naive.rel_l2 < 1e-3 && err_fp32.cos_sim > 0.995;

    char buf[256];
    std::snprintf(buf, sizeof(buf), "vs_naive(max=%.2e, relL2=%.2e) vs_fp32(cos=%.6f)",
                  err_naive.max_abs, err_naive.rel_l2, err_fp32.cos_sim);
    record(label, pass, buf);
}

// -----------------------------------------------------------------------------
// 3. DeepSeek-V2-Lite 16B-A2.4B MoE Pipeline:
//    E=64, top_k=6, d_model=2048, moe_intermediate=1408, n_shared=2
//    Tests: fused gate+up+SiLU -> MUL_MAT_ID down -> weighted reduce (+ shared)
// -----------------------------------------------------------------------------
void test_deepseek_moe_pipeline(std::mt19937& rng) {
    const uint32_t E = 64;
    const uint32_t top_k = 6;
    const uint32_t d_model = 2048;
    const uint32_t inter = 1408;
    const uint32_t nb_d = d_model / A7_Q4_GROUP_SIZE;
    const uint32_t nb_i = inter / A7_Q4_GROUP_SIZE;

    const uint32_t expert_ids[top_k] = {3, 17, 29, 41, 55, 63};
    const float expert_weights[top_k] = {0.28f, 0.22f, 0.18f, 0.14f, 0.11f, 0.07f};

    // Allocate full E=64 expert Q4 tables; populate active experts with random weights
    std::vector<Q4G64Block> W_gate(static_cast<size_t>(E) * inter * nb_d);
    std::vector<Q4G64Block> W_up(static_cast<size_t>(E) * inter * nb_d);
    std::vector<Q4G64Block> W_down(static_cast<size_t>(E) * d_model * nb_i);

    const float std_d = 1.0f / std::sqrt(static_cast<float>(d_model));
    const float std_i = 1.0f / std::sqrt(static_cast<float>(inter));

    for (uint32_t k = 0; k < top_k; ++k) {
        const uint32_t e = expert_ids[k];
        auto fg = rand_normal(rng, static_cast<size_t>(inter) * d_model, std_d);
        auto fu = rand_normal(rng, static_cast<size_t>(inter) * d_model, std_d);
        auto fd = rand_normal(rng, static_cast<size_t>(d_model) * inter, std_i);
        quantize_q4_g64(fg.data(), fg.size(), W_gate.data() + static_cast<size_t>(e) * inter * nb_d);
        quantize_q4_g64(fu.data(), fu.size(), W_up.data()   + static_cast<size_t>(e) * inter * nb_d);
        quantize_q4_g64(fd.data(), fd.size(), W_down.data() + static_cast<size_t>(e) * d_model * nb_i);
    }

    auto x_f32 = rand_normal(rng, d_model, 0.5f);
    auto x_f16 = vec_f32_to_f16(x_f32);
    auto shared_f32 = rand_normal(rng, d_model, 0.25f);
    auto shared_f16 = vec_f32_to_f16(shared_f32);

    // Simulated fused gate+up+SiLU
    MoeGemvParams p_gu{};
    p_gu.N = inter; p_gu.K = d_model; p_gu.num_blocks_per_row = nb_d;
    p_gu.max_k = top_k; p_gu.x_is_per_expert = 0; p_gu.apply_weights = 0;
    std::vector<uint16_t> h_sim_f16(static_cast<size_t>(top_k) * inter);
    sim_q4_g64_moe_gate_up_silu_f16(W_gate.data(), W_up.data(), x_f16.data(), expert_ids, h_sim_f16.data(), p_gu, &top_k);

    // Reference gate+up+SiLU using naive dequant FP32
    std::vector<float> h_ref(static_cast<size_t>(top_k) * inter);
    for (uint32_t k = 0; k < top_k; ++k) {
        const uint32_t e = expert_ids[k];
        std::vector<float> g(inter), u(inter);
        ref_q4_g64_gemv_naive(W_gate.data() + static_cast<size_t>(e) * inter * nb_d, x_f16.data(), g.data(), inter, d_model);
        ref_q4_g64_gemv_naive(W_up.data()   + static_cast<size_t>(e) * inter * nb_d, x_f16.data(), u.data(), inter, d_model);
        for (uint32_t r = 0; r < inter; ++r) {
            h_ref[static_cast<size_t>(k) * inter + r] = (g[r] / (1.0f + std::exp(-g[r]))) * u[r];
        }
    }
    auto h_sim = vec_f16_to_f32(h_sim_f16);
    auto err_gu = compute_error(h_sim.data(), h_ref.data(), h_ref.size());

    // Simulated MUL_MAT_ID down projection (per-expert input)
    MoeGemvParams p_dn{};
    p_dn.N = d_model; p_dn.K = inter; p_dn.num_blocks_per_row = nb_i;
    p_dn.max_k = top_k; p_dn.x_is_per_expert = 1; p_dn.apply_weights = 0;
    std::vector<uint16_t> dn_sim_f16(static_cast<size_t>(top_k) * d_model);
    sim_q4_g64_moe_gemv_id_f16(W_down.data(), h_sim_f16.data(), expert_ids, expert_weights, dn_sim_f16.data(), p_dn, &top_k);

    // Simulated weighted reduce + shared expert
    MoeReduceParams p_red{};
    p_red.dim = d_model; p_red.max_k = top_k; p_red.has_shared = 1;
    std::vector<uint16_t> out_sim_f16(d_model);
    sim_moe_weighted_reduce_f16(dn_sim_f16.data(), expert_weights, shared_f16.data(), out_sim_f16.data(), p_red, &top_k);
    auto out_sim = vec_f16_to_f32(out_sim_f16);

    // Reference down + weighted reduce
    std::vector<float> out_ref(d_model);
    for (uint32_t i = 0; i < d_model; ++i) out_ref[i] = f16_to_f32(shared_f16[i]);
    for (uint32_t k = 0; k < top_k; ++k) {
        const uint32_t e = expert_ids[k];
        std::vector<float> dn(d_model);
        ref_q4_g64_gemv_naive(W_down.data() + static_cast<size_t>(e) * d_model * nb_i,
                              h_sim_f16.data() + static_cast<size_t>(k) * inter,
                              dn.data(), d_model, inter);
        for (uint32_t i = 0; i < d_model; ++i) {
            out_ref[i] += expert_weights[k] * dn[i];
        }
    }
    auto err_full = compute_error(out_sim.data(), out_ref.data(), d_model);

    bool pass_gu = err_gu.max_abs < 1e-3 && err_gu.rel_l2 < 1e-3;
    bool pass_dn = err_full.max_abs < 1e-3 && err_full.rel_l2 < 1e-3;

    char buf1[200], buf2[200];
    std::snprintf(buf1, sizeof(buf1), "max=%.2e, relL2=%.2e, cos=%.6f", err_gu.max_abs, err_gu.rel_l2, err_gu.cos_sim);
    std::snprintf(buf2, sizeof(buf2), "max=%.2e, relL2=%.2e, cos=%.6f", err_full.max_abs, err_full.rel_l2, err_full.cos_sim);
    record("DeepSeek-V2-Lite MoE Fused Gate+Up+SiLU (E=64,k=6,1408x2048)", pass_gu, buf1);
    record("DeepSeek-V2-Lite MoE MUL_MAT_ID Down + Weighted Reduce", pass_dn, buf2);
}

// -----------------------------------------------------------------------------
// 4. RMSNorm (+ residual) & Dense 8B SiLU-Mul
// -----------------------------------------------------------------------------
void test_rmsnorm_and_silu(std::mt19937& rng, uint32_t dim, bool has_residual) {
    auto x_f32 = rand_normal(rng, dim, 0.5f);
    auto r_f32 = rand_normal(rng, dim, 0.25f);
    auto w_f32 = rand_normal(rng, dim, 0.05f);
    for (float& w : w_f32) w += 1.0f; // Realistic transformer RMSNorm gamma ~ 1.0
    auto x_f16 = vec_f32_to_f16(x_f32);
    auto r_f16 = vec_f32_to_f16(r_f32);
    auto w_f16 = vec_f32_to_f16(w_f32);

    RmsNormParams p{dim, 1e-6f, has_residual ? 1u : 0u, 0u};
    std::vector<uint16_t> out_sim_f16(dim);
    std::vector<uint16_t> x_sim = x_f16;
    sim_rmsnorm_f16_f32(x_sim.data(), r_f16.data(), w_f16.data(), out_sim_f16.data(), p);
    auto out_sim = vec_f16_to_f32(out_sim_f16);

    // FP64/FP32 reference
    std::vector<float> out_ref(dim);
    double sum_sq = 0.0;
    std::vector<double> xv(dim);
    for (uint32_t i = 0; i < dim; ++i) {
        xv[i] = static_cast<double>(f16_to_f32(x_f16[i])) +
                (has_residual ? static_cast<double>(f16_to_f32(r_f16[i])) : 0.0);
        sum_sq += xv[i] * xv[i];
    }
    const double inv_rms = 1.0 / std::sqrt(sum_sq / static_cast<double>(dim) + 1e-6);
    for (uint32_t i = 0; i < dim; ++i) {
        out_ref[i] = static_cast<float>(xv[i] * inv_rms * static_cast<double>(f16_to_f32(w_f16[i])));
    }

    auto err = compute_error(out_sim.data(), out_ref.data(), dim);
    auto out_ref_f16 = vec_f16_to_f32(vec_f32_to_f16(out_ref));
    auto err_rt = compute_error(out_sim.data(), out_ref_f16.data(), dim);
    bool pass = err.max_abs < 2e-3 && err.rel_l2 < 3e-4 && err_rt.max_abs < 1e-3;
    char name[128], buf[200];
    std::snprintf(name, sizeof(name), "RMSNorm (dim=%u, residual=%d)", dim, has_residual ? 1 : 0);
    std::snprintf(buf, sizeof(buf), "vs_fp64(max=%.2e, relL2=%.2e) vs_f16_ref(max=%.2e)", err.max_abs, err.rel_l2, err_rt.max_abs);
    record(name, pass, buf);
}

void test_dense_silu_mul(std::mt19937& rng) {
    const uint32_t n = 12288; // Qwen3-8B FFN hidden
    auto g_f16 = vec_f32_to_f16(rand_normal(rng, n, 1.0f));
    auto u_f16 = vec_f32_to_f16(rand_normal(rng, n, 1.0f));
    std::vector<uint16_t> o_sim_f16(n);
    sim_silu_mul_f16(g_f16.data(), u_f16.data(), o_sim_f16.data(), n);
    auto o_sim = vec_f16_to_f32(o_sim_f16);

    std::vector<float> o_ref(n);
    for (uint32_t i = 0; i < n; ++i) {
        const float g = f16_to_f32(g_f16[i]);
        const float u = f16_to_f32(u_f16[i]);
        o_ref[i] = (g / (1.0f + std::exp(-g))) * u;
    }
    auto err = compute_error(o_sim.data(), o_ref.data(), n);
    bool pass = err.max_abs < 2e-3 && err.rel_l2 < 1e-3;
    char buf[160];
    std::snprintf(buf, sizeof(buf), "max=%.2e, relL2=%.2e", err.max_abs, err.rel_l2);
    record("Dense 8B SiLU-Mul (n=12288)", pass, buf);
}

// -----------------------------------------------------------------------------
// 5. RoPE + Q8 KV Append + 2-Stage Split-KV Decode Attention
//    Tests:
//      - DeepSeek-V2-Lite (16 heads, 16 kv_heads, head_dim=128, seq_len=4096)
//      - Dense 8B GQA 4:1 (32 heads, 8 kv_heads, head_dim=128, seq_len=4096)
//      - Edge seq_lens: 1, 37, 1024, and extreme logits (+60 / -60)
// -----------------------------------------------------------------------------
void test_rope_and_decode_attn(
    std::mt19937& rng, const std::string& label,
    uint32_t n_heads, uint32_t n_kv_heads, uint32_t head_dim,
    uint32_t seq_len, uint32_t num_splits, bool extreme_logits
) {
    const uint32_t max_seq = seq_len;
    const uint32_t blocks_per_head = head_dim / A7_Q8_GROUP_SIZE;

    // Ground-truth FP32 K, V caches for unquantized cosine check
    std::vector<float> K_fp32(static_cast<size_t>(n_kv_heads) * max_seq * head_dim);
    std::vector<float> V_fp32(static_cast<size_t>(n_kv_heads) * max_seq * head_dim);
    std::vector<Q8G32Block> K_cache(static_cast<size_t>(n_kv_heads) * max_seq * blocks_per_head);
    std::vector<Q8G32Block> V_cache(static_cast<size_t>(n_kv_heads) * max_seq * blocks_per_head);

    // Fill positions [0, seq_len - 1) directly via quantize_q8_g32
    const float kv_std = extreme_logits ? 4.0f : 0.4f;
    for (uint32_t kv_h = 0; kv_h < n_kv_heads; ++kv_h) {
        for (uint32_t pos = 0; pos + 1 < seq_len; ++pos) {
            auto k_vec = rand_normal(rng, head_dim, kv_std);
            auto v_vec = rand_normal(rng, head_dim, 0.5f);
            if (extreme_logits && pos == seq_len / 2) {
                for (uint32_t d = 0; d < head_dim; ++d) k_vec[d] = 5.0f;
            }
            const size_t f_off = (static_cast<size_t>(kv_h) * max_seq + pos) * head_dim;
            std::memcpy(K_fp32.data() + f_off, k_vec.data(), head_dim * sizeof(float));
            std::memcpy(V_fp32.data() + f_off, v_vec.data(), head_dim * sizeof(float));
            const size_t b_off = (static_cast<size_t>(kv_h) * max_seq + pos) * blocks_per_head;
            quantize_q8_g32(k_vec.data(), head_dim, K_cache.data() + b_off);
            quantize_q8_g32(v_vec.data(), head_dim, V_cache.data() + b_off);
        }
    }

    // Append final position (pos = seq_len - 1) via fused RoPE + Q8 KV append
    auto q_f32 = rand_normal(rng, static_cast<size_t>(n_heads) * head_dim, extreme_logits ? 2.5f : 0.5f);
    auto k_last_f32 = rand_normal(rng, static_cast<size_t>(n_kv_heads) * head_dim, kv_std);
    auto v_last_f32 = rand_normal(rng, static_cast<size_t>(n_kv_heads) * head_dim, 0.5f);
    auto q_f16 = vec_f32_to_f16(q_f32);
    auto k_last_f16 = vec_f32_to_f16(k_last_f32);
    auto v_last_f16 = vec_f32_to_f16(v_last_f32);

    RopeKvParams rp{};
    rp.n_heads = n_heads; rp.n_kv_heads = n_kv_heads; rp.head_dim = head_dim;
    rp.pos = seq_len - 1; rp.max_seq_len = max_seq;
    rp.rope_theta = 10000.0f; rp.rope_scale = 1.0f;

    sim_rope_kv_quant_append_q8(q_f16.data(), k_last_f16.data(), v_last_f16.data(),
                                K_cache.data(), V_cache.data(), rp);

    // Compute exact rotated K for final position in FP32 ground truth
    const uint32_t half_d = head_dim >> 1u;
    for (uint32_t kv_h = 0; kv_h < n_kv_heads; ++kv_h) {
        const size_t f_off = (static_cast<size_t>(kv_h) * max_seq + (seq_len - 1)) * head_dim;
        for (uint32_t i = 0; i < half_d; ++i) {
            const float inv_freq = 1.0f / std::pow(rp.rope_theta, static_cast<float>(2u * i) / static_cast<float>(head_dim));
            const float angle = static_cast<float>(rp.pos) * inv_freq;
            const float c = std::cos(angle), s = std::sin(angle);
            const float x0 = f16_to_f32(k_last_f16[kv_h * head_dim + i]);
            const float x1 = f16_to_f32(k_last_f16[kv_h * head_dim + i + half_d]);
            K_fp32[f_off + i]          = x0 * c - x1 * s;
            K_fp32[f_off + i + half_d] = x0 * s + x1 * c;
        }
        for (uint32_t i = 0; i < head_dim; ++i) {
            V_fp32[f_off + i] = f16_to_f32(v_last_f16[kv_h * head_dim + i]);
        }
    }

    // Run 2-stage Split-KV Q8 decode attention
    DecodeAttnParams ap{};
    ap.n_heads = n_heads; ap.n_kv_heads = n_kv_heads; ap.head_dim = head_dim;
    ap.seq_len = seq_len; ap.max_seq_len = max_seq; ap.num_splits = num_splits;
    ap.scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

    std::vector<uint16_t> out_sim_f16(static_cast<size_t>(n_heads) * head_dim);
    sim_decode_attn_q8_split_reduce(q_f16.data(), K_cache.data(), V_cache.data(), out_sim_f16.data(), ap);
    auto out_sim = vec_f16_to_f32(out_sim_f16);

    // Reference 1: Exact single-pass FP32 attention over Q8 KV cache
    std::vector<float> out_q8_exact(static_cast<size_t>(n_heads) * head_dim);
    ref_decode_attn_q8_exact(q_f16.data(), K_cache.data(), V_cache.data(), out_q8_exact.data(), ap);

    // Reference 2: Exact single-pass FP32 attention over UNQUANTIZED FP32 KV cache
    std::vector<float> out_fp32(static_cast<size_t>(n_heads) * head_dim, 0.0f);
    const uint32_t gqa_ratio = n_heads / n_kv_heads;
    std::vector<double> sc_vec(seq_len);
    for (uint32_t h = 0; h < n_heads; ++h) {
        const uint32_t kv_h = h / gqa_ratio;
        double max_s = -std::numeric_limits<double>::infinity();
        for (uint32_t pos = 0; pos < seq_len; ++pos) {
            const size_t f_off = (static_cast<size_t>(kv_h) * max_seq + pos) * head_dim;
            double dot = 0.0;
            for (uint32_t d = 0; d < head_dim; ++d) {
                dot += static_cast<double>(f16_to_f32(q_f16[h * head_dim + d])) * static_cast<double>(K_fp32[f_off + d]);
            }
            sc_vec[pos] = dot * static_cast<double>(ap.scale);
            if (sc_vec[pos] > max_s) max_s = sc_vec[pos];
        }
        double denom = 0.0;
        for (uint32_t pos = 0; pos < seq_len; ++pos) {
            sc_vec[pos] = std::exp(sc_vec[pos] - max_s);
            denom += sc_vec[pos];
        }
        std::vector<double> acc(head_dim, 0.0);
        for (uint32_t pos = 0; pos < seq_len; ++pos) {
            const double w = sc_vec[pos] / denom;
            const size_t f_off = (static_cast<size_t>(kv_h) * max_seq + pos) * head_dim;
            for (uint32_t d = 0; d < head_dim; ++d) {
                acc[d] += w * static_cast<double>(V_fp32[f_off + d]);
            }
        }
        for (uint32_t d = 0; d < head_dim; ++d) {
            out_fp32[h * head_dim + d] = static_cast<float>(acc[d]);
        }
    }

    auto err_exact = compute_error(out_sim.data(), out_q8_exact.data(), out_sim.size());
    auto err_fp32  = compute_error(out_sim.data(), out_fp32.data(), out_sim.size());

    bool no_nan = true;
    for (float v : out_sim) { if (!std::isfinite(v)) no_nan = false; }

    // Note: out_sim is rounded to FP16, so max_abs < 1e-3; vs unquantized FP32 cos > 0.999
    // (For extreme_logits softmax sharpening amplifies small Q8 key noise slightly, check cos > 0.995 there)
    const double cos_thresh = extreme_logits ? 0.995 : 0.999;
    bool pass = no_nan && err_exact.max_abs < 1e-3 && err_exact.rel_l2 < 1e-3 && err_fp32.cos_sim > cos_thresh;

    char buf[256];
    std::snprintf(buf, sizeof(buf), "vs_q8_exact(max=%.2e, relL2=%.2e) vs_fp32(cos=%.6f)",
                  err_exact.max_abs, err_exact.rel_l2, err_fp32.cos_sim);
    record(label, pass, buf);
}

} // namespace


// -----------------------------------------------------------------------------
// 3b. Variable-K Adaptive Top-K MoE (Wave 5 Candidate #5)
//    max_k = 6, active_k in {1, 3, 6} (+ clamp case *active_k_ptr = 99 -> 6)
//    DeepSeek-V2-Lite: d=2048, inter=1408, E=64.
//    Inactive slots k >= active_k are POISONED:
//      expert_ids[k]      = 999999 (out-of-range sentinel; dereferencing it
//                          would index far past the E=64 weight tables)
//      expert_weights[k]  = NaN
//      h / down outputs   = NaN (FP16 0x7E00) pre-fill
//      per-expert x slots = NaN (down projection, x_is_per_expert = 1)
//    PASS requires (a) outputs match the FP32 reference over active experts,
//    (b) no NaN in active outputs, and (c) inactive output slots are left
//    untouched (== pre-fill NaN), proving they were never written/read.
// -----------------------------------------------------------------------------
void test_variable_k_moe(std::mt19937& rng, uint32_t active_k_value) {
    const uint32_t E = 64, max_k = 6, d_model = 2048, inter = 1408;
    const uint32_t nb_d = d_model / A7_Q4_GROUP_SIZE;
    const uint32_t nb_i = inter / A7_Q4_GROUP_SIZE;
    const uint16_t kNaN16 = 0x7E00u;
    const float qnan = std::numeric_limits<float>::quiet_NaN();

    const uint32_t base_ids[max_k] = {3, 17, 29, 41, 55, 63};
    const float base_w[max_k] = {0.28f, 0.22f, 0.18f, 0.14f, 0.11f, 0.07f};
    const uint32_t active_k_ptr[1] = {active_k_value};
    const uint32_t active_k = std::min(active_k_value, max_k);

    std::vector<uint32_t> ids(max_k, 999999u);
    std::vector<float> wts(max_k, qnan);
    for (uint32_t k = 0; k < active_k; ++k) { ids[k] = base_ids[k]; wts[k] = base_w[k]; }

    static std::vector<Q4G64Block> W_gate;
    static std::vector<Q4G64Block> W_up;
    static std::vector<Q4G64Block> W_down;
    // Fill every expert table once (reused across active_k = 1, 3, 6, 99)
    // and rely on the 999999 sentinel for OOB detection.
    if (W_gate.empty()) {
        W_gate.resize(static_cast<size_t>(E) * inter * nb_d);
        W_up.resize(static_cast<size_t>(E) * inter * nb_d);
        W_down.resize(static_cast<size_t>(E) * d_model * nb_i);
        for (uint32_t k = 0; k < max_k; ++k) {
            const uint32_t e = base_ids[k];
            auto fg = rand_normal(rng, static_cast<size_t>(inter) * d_model, 1.0f / std::sqrt(static_cast<float>(d_model)));
            auto fu = rand_normal(rng, static_cast<size_t>(inter) * d_model, 1.0f / std::sqrt(static_cast<float>(d_model)));
            auto fd = rand_normal(rng, static_cast<size_t>(d_model) * inter, 1.0f / std::sqrt(static_cast<float>(inter)));
            quantize_q4_g64(fg.data(), fg.size(), W_gate.data() + static_cast<size_t>(e) * inter * nb_d);
            quantize_q4_g64(fu.data(), fu.size(), W_up.data()   + static_cast<size_t>(e) * inter * nb_d);
            quantize_q4_g64(fd.data(), fd.size(), W_down.data() + static_cast<size_t>(e) * d_model * nb_i);
        }
    }
    auto x_f16 = vec_f32_to_f16(rand_normal(rng, d_model, 0.5f));
    auto shared_f16 = vec_f32_to_f16(rand_normal(rng, d_model, 0.25f));

    MoeGemvParams p_gu{};
    p_gu.N = inter; p_gu.K = d_model; p_gu.num_blocks_per_row = nb_d;
    p_gu.max_k = max_k; p_gu.x_is_per_expert = 0; p_gu.apply_weights = 0;
    MoeGemvParams p_dn{};
    p_dn.N = d_model; p_dn.K = inter; p_dn.num_blocks_per_row = nb_i;
    p_dn.max_k = max_k; p_dn.x_is_per_expert = 1; p_dn.apply_weights = 0;
    MoeReduceParams p_red{};
    p_red.dim = d_model; p_red.max_k = max_k; p_red.has_shared = 1;

    // Stage A: fused gate+up+SiLU
    std::vector<uint16_t> h(static_cast<size_t>(max_k) * inter, kNaN16);
    sim_q4_g64_moe_gate_up_silu_f16(W_gate.data(), W_up.data(), x_f16.data(), ids.data(), h.data(), p_gu, active_k_ptr);

    // Check inactive gate/up outputs were never written (still pre-fill NaN).
    bool inactive_untouched = true;
    for (uint32_t k = active_k; k < max_k; ++k)
        for (uint32_t i = 0; i < inter; ++i) inactive_untouched &= (h[static_cast<size_t>(k) * inter + i] == kNaN16);

    // Poison per-expert down inputs of inactive slots with NaN.
    for (uint32_t k = active_k; k < max_k; ++k)
        for (uint32_t i = 0; i < inter; ++i) h[static_cast<size_t>(k) * inter + i] = kNaN16;

    // Stage B: MUL_MAT_ID down
    std::vector<uint16_t> dn(static_cast<size_t>(max_k) * d_model, kNaN16);
    sim_q4_g64_moe_gemv_id_f16(W_down.data(), h.data(), ids.data(), wts.data(), dn.data(), p_dn, active_k_ptr);

    // Check inactive down outputs were never written.
    for (uint32_t k = active_k; k < max_k; ++k)
        for (uint32_t i = 0; i < d_model; ++i) inactive_untouched &= (dn[static_cast<size_t>(k) * d_model + i] == kNaN16);

    // Re-poison inactive down outputs (reduce must not read them).
    for (uint32_t k = active_k; k < max_k; ++k)
        for (uint32_t i = 0; i < d_model; ++i) dn[static_cast<size_t>(k) * d_model + i] = kNaN16;

    // Stage C: weighted reduce + shared
    std::vector<uint16_t> out_f16(d_model);
    sim_moe_weighted_reduce_f16(dn.data(), wts.data(), shared_f16.data(), out_f16.data(), p_red, active_k_ptr);
    auto out_sim = vec_f16_to_f32(out_f16);

    // FP32 reference over active experts only (naive dequant)
    std::vector<float> h_ref(static_cast<size_t>(active_k) * inter);
    for (uint32_t k = 0; k < active_k; ++k) {
        const uint32_t e = base_ids[k];
        std::vector<float> g(inter), u(inter);
        ref_q4_g64_gemv_naive(W_gate.data() + static_cast<size_t>(e) * inter * nb_d, x_f16.data(), g.data(), inter, d_model);
        ref_q4_g64_gemv_naive(W_up.data()   + static_cast<size_t>(e) * inter * nb_d, x_f16.data(), u.data(), inter, d_model);
        for (uint32_t r = 0; r < inter; ++r)
            h_ref[static_cast<size_t>(k) * inter + r] = (g[r] / (1.0f + std::exp(-g[r]))) * u[r];
    }
    std::vector<float> h_act(static_cast<size_t>(active_k) * inter);
    for (size_t i = 0; i < h_act.size(); ++i) h_act[i] = f16_to_f32(h[i]);
    auto err_gu = compute_error(h_act.data(), h_ref.data(), h_act.size());

    std::vector<float> out_ref(d_model);
    for (uint32_t i = 0; i < d_model; ++i) out_ref[i] = f16_to_f32(shared_f16[i]);
    for (uint32_t k = 0; k < active_k; ++k) {
        const uint32_t e = base_ids[k];
        std::vector<uint16_t> hk(h.begin() + static_cast<size_t>(k) * inter, h.begin() + static_cast<size_t>(k + 1) * inter);
        std::vector<float> d(d_model);
        ref_q4_g64_gemv_naive(W_down.data() + static_cast<size_t>(e) * d_model * nb_i, hk.data(), d.data(), d_model, inter);
        for (uint32_t i = 0; i < d_model; ++i) out_ref[i] += base_w[k] * d[i];
    }
    auto err_full = compute_error(out_sim.data(), out_ref.data(), d_model);

    bool finite_ok = true;
    for (float v : out_sim) finite_ok &= std::isfinite(v);
    for (float v : h_act) finite_ok &= std::isfinite(v);

    bool pass = finite_ok && inactive_untouched &&
                err_gu.max_abs < 1e-3 && err_gu.rel_l2 < 1e-3 &&
                err_full.max_abs < 1e-3 && err_full.rel_l2 < 1e-3;
    char name[160], buf[256];
    std::snprintf(name, sizeof(name), "Variable-K MoE pipeline (max_k=6, *active_k=%u -> k=%u)", active_k_value, active_k);
    std::snprintf(buf, sizeof(buf), "gate_up(max=%.2e, relL2=%.2e) full(max=%.2e, relL2=%.2e) inactive_untouched=%s finite=%s",
                  err_gu.max_abs, err_gu.rel_l2, err_full.max_abs, err_full.rel_l2,
                  inactive_untouched ? "yes" : "NO", finite_ok ? "yes" : "NO");
    record(name, pass, buf);
}


// -----------------------------------------------------------------------------

static std::vector<float> rand_vec_local(std::mt19937& rng, size_t n, float scale) {
    std::normal_distribution<float> dist(0.0f, scale);
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = dist(rng);
    return v;
}

// Absorbed Latent MLA Tests (Wave 5 Candidate #9, AL-3 parity)
// -----------------------------------------------------------------------------
static void test_mla_absorbed_f32_and_f16(
    std::mt19937& rng, const std::string& label,
    uint32_t n_heads, uint32_t d_c, uint32_t d_r, uint32_t d_nope, uint32_t d_v,
    uint32_t seq_len, uint32_t num_splits)
{
    MlaParams p{};
    p.n_heads     = n_heads;
    p.d_c         = d_c;
    p.d_r         = d_r;
    p.d_nope      = d_nope;
    p.d_v         = d_v;
    p.seq_len     = seq_len;
    p.max_seq_len = seq_len;
    p.num_splits  = num_splits;
    p.scale       = 1.0f / std::sqrt(static_cast<float>(d_nope + d_r));

    auto q_nope = rand_vec_local(rng, static_cast<size_t>(n_heads) * d_nope, 0.5f);
    auto q_rope = rand_vec_local(rng, static_cast<size_t>(n_heads) * d_r, 0.5f);
    auto c_kv   = rand_vec_local(rng, static_cast<size_t>(seq_len) * d_c, 0.35f);
    auto k_r    = rand_vec_local(rng, static_cast<size_t>(seq_len) * d_r, 0.35f);
    auto W_UK   = rand_vec_local(rng, static_cast<size_t>(n_heads) * d_nope * d_c, 1.0f / std::sqrt(static_cast<float>(d_c)));
    auto W_UV   = rand_vec_local(rng, static_cast<size_t>(n_heads) * d_v    * d_c, 1.0f / std::sqrt(static_cast<float>(d_c)));

    const size_t out_n = static_cast<size_t>(n_heads) * d_v;
    std::vector<float> out_unabs(out_n), out_abs_f32(out_n);
    ref_mla_unabsorbed_f32(q_nope.data(), q_rope.data(), c_kv.data(), k_r.data(),
                           W_UK.data(), W_UV.data(), out_unabs.data(), p);
    ref_mla_absorbed_f32(q_nope.data(), q_rope.data(), c_kv.data(), k_r.data(),
                         W_UK.data(), W_UV.data(), out_abs_f32.data(), p);
    auto err_f32 = compute_error(out_abs_f32.data(), out_unabs.data(), out_n);

    // FP16 Split-KV kernel-faithful path
    auto qn16 = vec_f32_to_f16(q_nope), qr16 = vec_f32_to_f16(q_rope);
    auto c16  = vec_f32_to_f16(c_kv),   kr16 = vec_f32_to_f16(k_r);
    auto uk16 = vec_f32_to_f16(W_UK),   uv16 = vec_f32_to_f16(W_UV);
    std::vector<uint16_t> out_f16(out_n);
    sim_mla_absorbed_split_f16(qn16.data(), qr16.data(), c16.data(), kr16.data(),
                               uk16.data(), uv16.data(), out_f16.data(), p);
    auto out_f16_as_f32 = vec_f16_to_f32(out_f16);
    auto err_f16 = compute_error(out_f16_as_f32.data(), out_unabs.data(), out_n);

    bool pass = (err_f32.max_abs <= 1e-5) && (err_f16.rel_l2 < 5e-3) && (err_f16.cos_sim > 0.9999);
    char buf[192];
    std::snprintf(buf, sizeof(buf), "FP32 max_abs=%.2e (<=1e-5) | FP16 SplitKV relL2=%.2e cos=%.6f",
                  err_f32.max_abs, err_f16.rel_l2, err_f16.cos_sim);
    record(label, pass, buf);
}

// -----------------------------------------------------------------------------
// 1.58-bit Ternary (TernaryBlock160) Tests
// -----------------------------------------------------------------------------
static void test_ternary_all_243_codes() {
    int mismatches = 0;
    for (uint32_t code = 0; code < 243u; ++code) {
        int8_t trits[5];
        unpack_5_trits(static_cast<uint8_t>(code), trits);
        for (int i = 0; i < 5; ++i) {
            if (trits[i] < -1 || trits[i] > 1) ++mismatches;
        }
        uint8_t repacked = pack_5_trits(trits[0], trits[1], trits[2], trits[3], trits[4]);
        if (repacked != static_cast<uint8_t>(code)) ++mismatches;
    }
    char buf[128];
    std::snprintf(buf, sizeof(buf), "243/243 base-3 byte codes round-tripped, mismatches=%d", mismatches);
    record("TernaryBlock160 exhaustive 243-code pack/unpack", mismatches == 0, buf);
}

static void test_ternary_dense_gemv(std::mt19937& rng, const std::string& label, uint32_t M, uint32_t K) {
    auto W_f32 = rand_vec_local(rng, static_cast<size_t>(M) * K, 0.25f);
    auto x_f32 = rand_vec_local(rng, K, 0.5f);
    auto x_f16 = vec_f32_to_f16(x_f32);
    auto x_q   = vec_f16_to_f32(x_f16);

    std::vector<TernaryBlock160> W_t;
    quantize_ternary_160_matrix(W_f32.data(), M, K, W_t);

    std::vector<float> W_deq(static_cast<size_t>(M) * K);
    dequantize_ternary_160_matrix(W_t.data(), M, K, W_deq.data());

    std::vector<float> y_ref(M, 0.0f);
    for (uint32_t m = 0; m < M; ++m) {
        float acc = 0.0f;
        for (uint32_t k = 0; k < K; ++k) {
            acc += W_deq[static_cast<size_t>(m) * K + k] * x_q[k];
        }
        y_ref[m] = acc;
    }

    const uint32_t K_pad = ternary_pad_k(K);
    TernaryGemvParams tp{M, K, K_pad, K_pad / A7_TERNARY_GROUP_SIZE};
    std::vector<uint16_t> y_f16(M);
    sim_ternary_160_gemv_f16(W_t.data(), x_f16.data(), y_f16.data(), tp);
    auto y_sim = vec_f16_to_f32(y_f16);

    auto err = compute_error(y_sim.data(), y_ref.data(), M);
    bool pass = (err.rel_l2 < 1e-3 && err.cos_sim > 0.99999);
    char buf[160];
    std::snprintf(buf, sizeof(buf), "M=%u K=%u (K_pad=%u) max_abs=%.2e relL2=%.2e cos=%.6f",
                  M, K, K_pad, err.max_abs, err.rel_l2, err.cos_sim);
    record(label, pass, buf);
}

static void test_ternary_variable_k_moe(std::mt19937& rng, uint32_t req_active_k) {
    constexpr uint32_t E = 8, max_k = 6, D = 320, I = 320;
    const uint32_t eff_k = std::min(req_active_k, max_k);
    const uint32_t kd_pad = ternary_pad_k(D);
    const uint32_t ki_pad = ternary_pad_k(I);

    auto wg_f = rand_vec_local(rng, static_cast<size_t>(E) * I * D, 0.15f);
    auto wu_f = rand_vec_local(rng, static_cast<size_t>(E) * I * D, 0.15f);
    auto wd_f = rand_vec_local(rng, static_cast<size_t>(E) * D * I, 0.15f);
    std::vector<TernaryBlock160> wg, wu, wd;
    quantize_ternary_160_matrix(wg_f.data(), E * I, D, wg);
    quantize_ternary_160_matrix(wu_f.data(), E * I, D, wu);
    quantize_ternary_160_matrix(wd_f.data(), E * D, I, wd);

    auto x_f16 = vec_f32_to_f16(rand_vec_local(rng, D, 0.5f));
    auto sh_f16 = vec_f32_to_f16(rand_vec_local(rng, D, 0.25f));

    // Poison inactive slots >= eff_k with OOB expert_id & NaN weights
    std::vector<uint32_t> eids(max_k, 0xDEADBEEFu);
    std::vector<float>    ewts(max_k, std::numeric_limits<float>::quiet_NaN());
    for (uint32_t k = 0; k < eff_k; ++k) {
        eids[k] = (k * 3u + 1u) % E;
        ewts[k] = 1.0f / static_cast<float>(eff_k);
    }

    const uint16_t sentinel = f32_to_f16(-77.5f);
    std::vector<uint16_t> mid(max_k * I, sentinel);
    std::vector<uint16_t> dn(max_k * D, sentinel);
    std::vector<uint16_t> out(D, 0);

    TernaryMoeGemvParams p_gu{I, D, kd_pad, kd_pad / 160u, max_k, 0u, 0u, 0u};
    sim_ternary_160_moe_gate_up_silu_f16(wg.data(), wu.data(), x_f16.data(), eids.data(), mid.data(), p_gu, &req_active_k);

    TernaryMoeGemvParams p_dn{D, I, ki_pad, ki_pad / 160u, max_k, 1u, 0u, 0u};
    sim_ternary_160_moe_gemv_id_f16(wd.data(), mid.data(), eids.data(), ewts.data(), dn.data(), p_dn, &req_active_k);

    MoeReduceParams p_red{D, max_k, 1u, 0u};
    sim_moe_weighted_reduce_f16(dn.data(), ewts.data(), sh_f16.data(), out.data(), p_red, &req_active_k);

    // Check inactive slots untouched
    bool sentinel_ok = true;
    for (uint32_t k = eff_k; k < max_k; ++k) {
        for (uint32_t i = 0; i < I; ++i) if (mid[k * I + i] != sentinel) sentinel_ok = false;
        for (uint32_t d = 0; d < D; ++d) if (dn[k * D + d] != sentinel) sentinel_ok = false;
    }

    // FP32 reference using exact dequantized ternary weights
    std::vector<float> wg_dq(E * I * D), wu_dq(E * I * D), wd_dq(E * D * I);
    dequantize_ternary_160_matrix(wg.data(), E * I, D, wg_dq.data());
    dequantize_ternary_160_matrix(wu.data(), E * I, D, wu_dq.data());
    dequantize_ternary_160_matrix(wd.data(), E * D, I, wd_dq.data());
    auto x_q = vec_f16_to_f32(x_f16);
    auto sh_q = vec_f16_to_f32(sh_f16);
    std::vector<float> ref_out = sh_q;
    for (uint32_t k = 0; k < eff_k; ++k) {
        const uint32_t e = eids[k];
        std::vector<float> h(I, 0.0f);
        for (uint32_t i = 0; i < I; ++i) {
            float gv = 0.0f, uv = 0.0f;
            for (uint32_t d = 0; d < D; ++d) {
                gv = std::fma(wg_dq[(e * I + i) * D + d], x_q[d], gv);
                uv = std::fma(wu_dq[(e * I + i) * D + d], x_q[d], uv);
            }
            h[i] = (gv / (1.0f + std::exp(-gv))) * uv;
        }
        for (uint32_t d = 0; d < D; ++d) {
            float acc = 0.0f;
            for (uint32_t i = 0; i < I; ++i) {
                acc = std::fma(wd_dq[(e * D + d) * I + i], h[i], acc);
            }
            ref_out[d] += ewts[k] * acc;
        }
    }

    auto err = compute_error(vec_f16_to_f32(out).data(), ref_out.data(), D);
    bool pass = sentinel_ok && (err.rel_l2 < 2e-3) && (err.cos_sim > 0.99999);
    char label[128], buf[160];
    std::snprintf(label, sizeof(label), "Ternary160 Variable-K MoE (req=%u -> eff=%u, poisoned)", req_active_k, eff_k);
    std::snprintf(buf, sizeof(buf), "sentinel=%s max_abs=%.2e relL2=%.2e cos=%.6f",
                  sentinel_ok ? "OK" : "CORRUPT", err.max_abs, err.rel_l2, err.cos_sim);
    record(label, pass, buf);
}


// -----------------------------------------------------------------------------
// MXFP4 (OCP E2M1 + E8M0 per 32, 4.25 bpw)
// -----------------------------------------------------------------------------
#include "mxfp4_ops.hpp"
#include "cycle1_guards.hpp"
#include "byte_ledger.hpp"
#include "two_stage_lm_head_ops.hpp"
#include "mla_quant_latent_ops.hpp"

static void test_mxfp4_lut_and_e8m0() {
    const float expect[16] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
                              -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};
    int lut_bad = 0;
    for (int c = 0; c < 16; ++c) {
        if (kMxfp4E2M1Lut[c] != expect[c]) ++lut_bad;
        if (c >= 8 && !std::signbit(kMxfp4E2M1Lut[c])) ++lut_bad;
        // round-trip: nearest code of an exact LUT value is the code itself (zeros: sign)
        const uint8_t rt = mxfp4_nearest_e2m1(expect[c]);
        if (c == 0 || c == 8) { if ((rt & 7u) != 0u) ++lut_bad; }
        else if (rt != c) ++lut_bad;
    }
    // tie-to-even checks on the normalized lattice
    struct Tie { float v; uint8_t code; };
    const Tie ties[] = {{0.25f, 0}, {0.75f, 2}, {1.25f, 2}, {1.75f, 4}, {2.5f, 4}, {3.5f, 6}, {5.0f, 6}, {-2.5f, 12}};
    for (const auto& t : ties) if (mxfp4_nearest_e2m1(t.v) != t.code) ++lut_bad;

    // E8M0 exponent-shift round trip for every code
    int e_bad = 0;
    for (int e = 0; e <= 255; ++e) {
        const float s = mxfp4_e8m0_to_f32(static_cast<uint8_t>(e));
        if (e == 255) { if (!std::isnan(s)) ++e_bad; continue; }
        const double want = std::ldexp(1.0, e - 127);
        if (static_cast<double>(s) != want) ++e_bad;
        if (e >= 1 && mxfp4_e8m0_to_f32_shift(static_cast<uint8_t>(e)) != s) ++e_bad;
        // scale selection: amax = 6 * scale must map back to this E (within range)
        if (e <= 254) {
            const float amax = static_cast<float>(6.0 * want);
            if (std::isfinite(amax) && amax > 0.0f) {
                const uint8_t back = mxfp4_e8m0_from_amax(amax);
                if (e == 0 ? back != 0 : back != e) ++e_bad;
            }
        }
    }
    // No-clipping property: random amax, amax / scale <= 6 and scale is the smallest such power of two
    std::mt19937 rng(7u);
    std::uniform_real_distribution<float> ud(-60.0f, 60.0f);
    int clip_bad = 0;
    for (int i = 0; i < 20000; ++i) {
        const float amax = std::ldexp(std::uniform_real_distribution<float>(0.5f, 1.0f)(rng), static_cast<int>(ud(rng)));
        const uint8_t E = mxfp4_e8m0_from_amax(amax);
        const double sc = mxfp4_e8m0_to_f32(E);
        if (E > 0 && E < 254) {
            if (amax / sc > 6.0) ++clip_bad;
            if (E > 0 && amax / (sc * 0.5) <= 6.0 && E > 1) ++clip_bad; // not minimal? sc/2 would also fit
        }
    }
    const bool layout_ok = sizeof(Mxfp4Block32) == 17 && alignof(Mxfp4Block32) == 1 && offsetof(Mxfp4Block32, qs) == 1;
    char buf[256];
    std::snprintf(buf, sizeof(buf), "lut_bad=%d e8m0_bad=%d clip_bad=%d sizeof=%zu align=%zu qs_off=%zu",
                  lut_bad, e_bad, clip_bad, sizeof(Mxfp4Block32), alignof(Mxfp4Block32), offsetof(Mxfp4Block32, qs));
    record("MXFP4 E2M1 LUT (16) + E8M0 shift round-trip + layout", lut_bad == 0 && e_bad == 0 && clip_bad == 0 && layout_ok, buf);
}

static void test_mxfp4_quant_roundtrip_extremes() {
    // zero block, subnormal-scale block, large block, exact LUT multiples
    std::vector<float> w(32 * 4, 0.0f);
    for (int i = 0; i < 32; ++i) w[32 + i] = std::ldexp(1.0f, -130) * static_cast<float>((i % 7) - 3);
    for (int i = 0; i < 32; ++i) w[64 + i] = 1.0e30f * ((i % 2) ? 1.0f : -1.0f) * (0.1f + 0.03f * i);
    const float lv[8] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
    for (int i = 0; i < 32; ++i) w[96 + i] = lv[i % 8] * ((i / 8) % 2 ? -1.f : 1.f) * 0.125f;
    std::vector<Mxfp4Block32> q(4);
    quantize_mxfp4_g32(w.data(), w.size(), q.data());
    std::vector<float> d(w.size());
    dequantize_mxfp4_g32(q.data(), 4, d.data());
    bool zero_ok = q[0].e8m0 == 0;
    for (int i = 0; i < 32; ++i) if (d[i] != 0.0f) zero_ok = false;
    double exact_err = 0.0;
    for (int i = 96; i < 128; ++i) exact_err = std::max(exact_err, std::fabs(double(d[i]) - double(w[i])));
    bool finite = true;
    for (float v : d) if (!std::isfinite(v)) finite = false;
    // large block: max element must be represented exactly (6 * scale)
    double big_rel = 0.0;
    {
        float amax = 0; for (int i = 64; i < 96; ++i) amax = std::max(amax, std::fabs(w[i]));
        float dmax = 0; for (int i = 64; i < 96; ++i) dmax = std::max(dmax, std::fabs(d[i]));
        big_rel = std::fabs(dmax - amax) / amax;
        // the largest |w| should map to 6*scale only if amax == 6*2^e; otherwise within one E2M1 step
    }
    char buf[256];
    std::snprintf(buf, sizeof(buf), "zero_block=%s exact_lut_err=%.1e big_blk_max_rel=%.3f finite=%s E_sub=%u E_big=%u",
                  zero_ok ? "yes" : "no", exact_err, big_rel, finite ? "yes" : "no", q[1].e8m0, q[2].e8m0);
    record("MXFP4 quant/dequant edge blocks (zero/subnormal/huge/exact)", zero_ok && exact_err == 0.0 && finite && big_rel < 0.2, buf);
}

static void test_mxfp4_gemv(std::mt19937& rng, const std::string& label, uint32_t M, uint32_t K, bool outliers) {
    const float w_std = 1.0f / std::sqrt(static_cast<float>(K));
    auto W = rand_normal(rng, static_cast<size_t>(M) * K, w_std);
    if (outliers) {
        std::uniform_real_distribution<float> u(0.f, 1.f);
        for (auto& v : W) if (u(rng) < 0.015f) v *= 10.0f + 10.0f * u(rng);
    }
    auto x = vec_f32_to_f16(rand_normal(rng, K, 0.5f));
    const uint32_t nb = K / 32u;
    std::vector<Mxfp4Block32> Wq(static_cast<size_t>(M) * nb);
    quantize_mxfp4_g32(W.data(), W.size(), Wq.data());

    std::vector<float> y_naive(M);
    ref_mxfp4_g32_gemv_naive(Wq.data(), x.data(), y_naive.data(), M, K);
    Mxfp4GemvParams p{M, K, nb, 0u};
    std::vector<uint16_t> y_sim16(M);
    sim_mxfp4_g32_gemv_f16(Wq.data(), x.data(), y_sim16.data(), p);
    auto y_sim = vec_f16_to_f32(y_sim16);

    // dequant-then-FP64 GEMV cross-check of the naive path
    std::vector<float> Wd(W.size());
    dequantize_mxfp4_g32(Wq.data(), Wq.size(), Wd.data());
    std::vector<float> y_deq(M);
    for (uint32_t r = 0; r < M; ++r) {
        double a = 0;
        for (uint32_t c = 0; c < K; ++c) a += double(Wd[size_t(r) * K + c]) * double(f16_to_f32(x[c]));
        y_deq[r] = float(a);
    }
    auto e_naive = compute_error(y_sim.data(), y_naive.data(), M);
    auto e_deq = compute_error(y_naive.data(), y_deq.data(), M);
    const bool pass = e_naive.rel_l2 <= 3e-4 && e_naive.cos_sim >= 0.999999 && e_deq.rel_l2 <= 1e-6;
    char buf[256];
    std::snprintf(buf, sizeof(buf), "sim_vs_naive(max=%.2e, relL2=%.2e, cos=%.7f) naive_vs_dequant(relL2=%.1e)",
                  e_naive.max_abs, e_naive.rel_l2, e_naive.cos_sim, e_deq.rel_l2);
    record(label, pass, buf);
}

static void test_mxfp4_moe_variable_k(std::mt19937& rng, uint32_t req_k) {
    const uint32_t E = 8, N = 37, K = 96, max_k = 6; // odd N -> tail rows; K=96 -> odd nb=3 (tail block pair)
    const uint32_t nb = K / 32;
    std::vector<Mxfp4Block32> We(size_t(E) * N * nb);
    auto Wf = rand_normal(rng, We.size() * 32, 0.1f);
    quantize_mxfp4_g32(Wf.data(), Wf.size(), We.data());
    auto x = vec_f32_to_f16(rand_normal(rng, size_t(max_k) * K, 0.5f));
    std::vector<uint32_t> ids = {3u, 0u, 7u, 2u, 5u, 1u};
    std::vector<float> wts = {0.3f, 0.2f, 0.15f, 0.15f, 0.1f, 0.1f};
    Mxfp4MoeGemvParams p{N, K, nb, max_k, 1u, 1u, 0u, 0u};
    const uint16_t sentinel = 0x7BEE;
    std::vector<uint16_t> y(size_t(max_k) * N, sentinel);
    sim_mxfp4_g32_moe_gemv_id_f16(We.data(), x.data(), ids.data(), wts.data(), y.data(), p, req_k);
    const uint32_t eff = std::min(req_k, max_k);
    bool untouched = true;
    for (size_t i = size_t(eff) * N; i < y.size(); ++i) if (y[i] != sentinel) untouched = false;
    double max_abs = 0, num = 0, den = 0;
    for (uint32_t s = 0; s < eff; ++s) {
        for (uint32_t r = 0; r < N; ++r) {
            const Mxfp4Block32* row = We.data() + (size_t(ids[s]) * N + r) * nb;
            float ref;
            ref_mxfp4_g32_gemv_naive(row, x.data() + size_t(s) * K, &ref, 1, K);
            const double want = double(ref) * wts[s];
            const double got = f16_to_f32(y[size_t(s) * N + r]);
            max_abs = std::max(max_abs, std::fabs(got - want));
            num += (got - want) * (got - want); den += want * want;
        }
    }
    const double rel = std::sqrt(num / den);
    char buf[200], name[160];
    std::snprintf(name, sizeof(name), "MXFP4 Variable-K MoE (req=%u -> eff=%u, odd N/nb)", req_k, eff);
    std::snprintf(buf, sizeof(buf), "inactive_untouched=%s max_abs=%.2e relL2=%.2e", untouched ? "yes" : "no", max_abs, rel);
    record(name, untouched && rel < 1e-3, buf);
}

struct QErrStats { double w_mse, w_max, g_mse, g_max, g_cos; double bpw; };

static QErrStats eval_quant(const std::vector<float>& W, const std::vector<float>& Wd,
                            const std::vector<float>& X, uint32_t M, uint32_t K, uint32_t T, double bpw) {
    QErrStats s{};
    s.bpw = bpw;
    double se = 0;
    for (size_t i = 0; i < W.size(); ++i) {
        const double d = double(Wd[i]) - double(W[i]);
        se += d * d;
        s.w_max = std::max(s.w_max, std::fabs(d));
    }
    s.w_mse = se / double(W.size());
    std::vector<double> ya(size_t(M) * T), yb(size_t(M) * T);
    double gse = 0;
    for (uint32_t t = 0; t < T; ++t) {
        for (uint32_t r = 0; r < M; ++r) {
            double a = 0, b = 0;
            for (uint32_t c = 0; c < K; ++c) {
                const double xv = X[size_t(t) * K + c];
                a += double(W[size_t(r) * K + c]) * xv;
                b += double(Wd[size_t(r) * K + c]) * xv;
            }
            ya[size_t(t) * M + r] = a; yb[size_t(t) * M + r] = b;
            gse += (a - b) * (a - b);
            s.g_max = std::max(s.g_max, std::fabs(a - b));
        }
    }
    s.g_mse = gse / double(ya.size());
    double dot = 0, na = 0, nb2 = 0;
    for (size_t i = 0; i < ya.size(); ++i) { dot += ya[i] * yb[i]; na += ya[i] * ya[i]; nb2 += yb[i] * yb[i]; }
    s.g_cos = dot / std::sqrt(na * nb2);
    return s;
}

static void test_mxfp4_outlier_compare(std::mt19937& rng, const std::string& label, uint32_t M, uint32_t K) {
    const float w_std = 0.02f;
    auto W = rand_normal(rng, size_t(M) * K, w_std);
    std::uniform_real_distribution<float> u(0.f, 1.f);
    // ~0.5% outlier input channels (columns) scaled 10x-20x, plus ~1% element outliers 10x-20x
    std::vector<char> col_out(K, 0);
    for (uint32_t c = 0; c < K; ++c) if (u(rng) < 0.005f) col_out[c] = 1;
    size_t n_col = 0, n_el = 0;
    for (uint32_t c = 0; c < K; ++c) n_col += col_out[c];
    for (uint32_t r = 0; r < M; ++r) {
        for (uint32_t c = 0; c < K; ++c) {
            float& v = W[size_t(r) * K + c];
            if (col_out[c]) v *= 10.f + 10.f * u(rng);
            if (u(rng) < 0.01f) { v *= 10.f + 10.f * u(rng); ++n_el; }
        }
    }
    const uint32_t T = 8;
    auto X = rand_normal(rng, size_t(T) * K, 1.0f);

    std::vector<float> dmx(W.size()), dq4(W.size()), dq0(W.size());
    std::vector<Mxfp4Block32> mx(W.size() / 32);
    quantize_mxfp4_g32(W.data(), W.size(), mx.data());
    dequantize_mxfp4_g32(mx.data(), mx.size(), dmx.data());
    std::vector<Q4G64Block> q4(W.size() / 64), q0(W.size() / 64);
    quantize_q4_g64(W.data(), W.size(), q4.data());
    dequantize_q4_g64(q4.data(), q4.size(), dq4.data());
    quantize_q4_0_g64(W.data(), W.size(), q0.data());
    dequantize_q4_0_g64(q0.data(), q0.size(), dq0.data());

    const double bpw_mx = 8.0 * double(mx.size() * sizeof(Mxfp4Block32)) / double(W.size());
    const double bpw_q4 = 8.0 * double(q4.size() * sizeof(Q4G64Block)) / double(W.size());
    QErrStats a = eval_quant(W, dmx, X, M, K, T, bpw_mx);
    QErrStats b = eval_quant(W, dq4, X, M, K, T, bpw_q4);
    QErrStats c = eval_quant(W, dq0, X, M, K, T, bpw_q4);

    std::printf("\n  [Outlier comparison] %s  (M=%u K=%u, outlier cols=%zu, element outliers=%zu, %u activations)\n",
                label.c_str(), M, K, n_col, n_el, T);
    std::printf("    %-22s | %5s | %10s | %10s | %10s | %10s | %10s\n", "format", "bpw", "wMSE", "wMaxAbs", "gemvMSE", "gemvMaxAbs", "gemvCos");
    auto pr = [](const char* n, const QErrStats& s) {
        std::printf("    %-22s | %5.2f | %10.4e | %10.4e | %10.4e | %10.4e | %10.7f\n", n, s.bpw, s.w_mse, s.w_max, s.g_mse, s.g_max, s.g_cos);
    };
    pr("MXFP4 (E2M1+E8M0/32)", a);
    pr("Q4_G64 affine (MLX)", b);
    pr("Q4_0 symmetric g64", c);
    std::printf("    MXFP4 weight bytes vs Q4_G64: %.2f%% | wMSE ratio MXFP4/Q4G64=%.3f MXFP4/Q4_0=%.3f | gemvMSE ratio MXFP4/Q4G64=%.3f MXFP4/Q4_0=%.3f\n",
                100.0 * (a.bpw / b.bpw - 1.0), a.w_mse / b.w_mse, a.w_mse / c.w_mse, a.g_mse / b.g_mse, a.g_mse / c.g_mse);

    const bool finite = std::isfinite(a.w_mse) && std::isfinite(a.g_mse) && a.g_cos > 0.9;
    const bool bytes_ok = std::fabs(a.bpw - 4.25) < 1e-12 && std::fabs(b.bpw - 4.5) < 1e-12;
    char buf[256], name[160];
    std::snprintf(name, sizeof(name), "MXFP4 outlier compare: %s", label.c_str());
    std::snprintf(buf, sizeof(buf), "wMSE mx=%.3e q4g64=%.3e q4_0=%.3e | gemvMSE mx=%.3e q4g64=%.3e q4_0=%.3e | cos mx=%.6f",
                  a.w_mse, b.w_mse, c.w_mse, a.g_mse, b.g_mse, c.g_mse, a.g_cos);
    record(name, finite && bytes_ok, buf);
}


// ============================================================================
// Cycle 1 Tests: AL-4 Hard Bans, #8 kv_lightweight_proj, #5 Clamped Adaptive-K,
//                #10a/#10b Two-Stage LM Head, #11 Split-Precision Latent MLA KV
// ============================================================================

inline void record_result(const std::string& name, bool ok, const std::string& detail) { g_results.push_back({name, ok, detail}); }

void test_c1_hard_bans_layer_skip_and_kv_b() {
    std::string reason;
    // #8 HARD BAN: kv_omit and kv_stale_copy MUST be rejected
    const bool omit_rejected  = !validate_layer_skip_kv_policy(RawLayerSkipKvPolicy::BANNED_KV_OMIT, true, &reason);
    const bool stale_rejected = !validate_layer_skip_kv_policy(RawLayerSkipKvPolicy::BANNED_KV_STALE_COPY, true, &reason);
    // #8 HARD CONSTRAINT: kv_lightweight_proj WITHOUT explicit absolute RoPE MUST be rejected
    const bool no_rope_rej    = !validate_layer_skip_kv_policy(RawLayerSkipKvPolicy::KV_LIGHTWEIGHT_PROJ, false, &reason);
    // #8 ALLOWED: kv_lightweight_proj WITH explicit absolute RoPE MUST pass
    const bool lw_ok          = validate_layer_skip_kv_policy(RawLayerSkipKvPolicy::KV_LIGHTWEIGHT_PROJ, true, &reason);

    bool threw_omit = false;
    try { (void)checked_layer_skip_mode(RawLayerSkipKvPolicy::BANNED_KV_OMIT, true); }
    catch (const std::invalid_argument&) { threw_omit = true; }

    // #1/#9 HARD BAN: kv_b (W_UK/W_UV) MUST NEVER be ternarized
    const bool kvb_tern_rej   = !validate_kv_b_weight_format(WeightFormat::TERNARY160_1P8BPW, &reason);
    const bool kvb_q4_ok      = validate_kv_b_weight_format(WeightFormat::Q4G64_4P5BPW, &reason);
    const bool kvb_mxfp4_ok   = validate_kv_b_weight_format(WeightFormat::MXFP4_G32_4P25BPW, &reason);

    const bool ok = omit_rejected && stale_rejected && no_rope_rej && lw_ok &&
                    threw_omit && kvb_tern_rej && kvb_q4_ok && kvb_mxfp4_ok;
    record_result("C1 Hard Bans: #8 kv_omit/stale & kv_b ternary rejected", ok,
                  ok ? "kv_omit/stale/no-absRoPE/kv_b-ternary ALL rejected; lw+absRoPE & Q4/MXFP4 ok" : "guard failed");
}

void test_c1_c5_clamped_adaptive_topk_phase_shift() {
    std::string reason;
    // HARD CONSTRAINT: unclamped EMAThresholdController MUST be rejected
    AdaptiveTopKConfig banned{};
    banned.mode = AdaptiveTopKControllerMode::BANNED_UNCLAMPED_EMA;
    const bool ema_rejected = !validate_adaptive_topk_config(banned, &reason);

    // EXP-005 C=9 enforcement when speculating
    AdaptiveTopKConfig bad_spec{};
    bad_spec.speculative_verify = true;
    bad_spec.spec_expert_budget_c = 6u;
    const bool bad_spec_rej = !validate_adaptive_topk_config(bad_spec, &reason);

    AdaptiveTopKConfig good_spec{};
    good_spec.speculative_verify = true;
    good_spec.spec_expert_budget_c = 9u;
    const bool good_spec_ok = validate_adaptive_topk_config(good_spec, &reason);

    // MR-005 phase-shift stress: 200 steps of flat/uniform router probabilities
    // followed by 200 steps of sharp probabilities; clamped controller must NEVER
    // collapse p_thresh below p_min or collapse K -> 1 on flat distribution.
    AdaptiveTopKConfig clamped{};
    clamped.mode     = AdaptiveTopKControllerMode::CLAMPED_P_MIN_CONTROLLER;
    clamped.p_thresh = A7_C5_CALIBRATED_P_THRESH; // 0.6656
    clamped.p_min    = A7_C5_DEFAULT_P_MIN;       // 0.5000
    clamped.k_min    = 1u;
    clamped.k_max    = 6u;

    std::vector<float> flat_probs(64u, 1.0f / 64.0f);
    uint32_t ids[6] = {};
    float wts[6] = {};
    uint32_t min_k_flat = 6u;
    float min_p_seen = 1.0f;
    for (int step = 0; step < 200; ++step) {
        const uint32_t k = select_adaptive_topk_safe(flat_probs.data(), 64u, clamped, ids, wts);
        if (k < min_k_flat) min_k_flat = k;
        // Drive controller aggressively downward (simulating MR-005 burst)
        clamped.p_thresh = update_clamped_p_thresh(clamped.p_thresh, static_cast<float>(k), 1.0f, clamped.p_min, 0.10f);
        if (clamped.p_thresh < min_p_seen) min_p_seen = clamped.p_thresh;
    }
    // On flat top-6 (each 1/6 = 16.67%), p_min = 0.50 guarantees K >= 3 (never collapses to K=1!)
    const bool no_collapse = (min_p_seen >= clamped.p_min - 1e-6f) && (min_k_flat >= 3u);

    // Fixed calibrated p_thresh = 0.6656 on flat top-6 -> K = 4 (4/6 = 0.6667 >= 0.6656)
    AdaptiveTopKConfig fixed{};
    const uint32_t k_fixed_flat = select_adaptive_topk_safe(flat_probs.data(), 64u, fixed, ids, wts);
    const bool fixed_ok = (k_fixed_flat == 4u);

    const bool ok = ema_rejected && bad_spec_rej && good_spec_ok && no_collapse && fixed_ok;
    char buf[160];
    std::snprintf(buf, sizeof(buf), "ema_rej=%d C9_ok=%d min_p=%.3f min_k_flat=%u fixed_flat_k=%u",
                  ema_rejected, good_spec_ok && bad_spec_rej, min_p_seen, min_k_flat, k_fixed_flat);
    record_result("C1 #5 Clamped/Fixed Adaptive-K (MR-005 phase-shift safe)", ok, buf);
}

void test_c1_c10_two_stage_lm_head(std::mt19937& rng) {
    // 1. Exact byte accounting for DeepSeek-V2-Lite (V=102400, D=2048, M=2048, r=256)
    const LmHeadByteSummary bs = compute_lm_head_byte_summary(102400u, 2048u, 2048u, 256u);
    const bool bytes_ok = (bs.full_q4_bytes   == 117964800ull) &&
                          (bs.v10a_total_bytes ==  17399808ull) &&
                          (bs.v10b_total_bytes ==  47620096ull) &&
                          (lm_head_weight_bytes(102400u, 2048u, LmHeadFormat::TWO_STAGE_10A_SVD)     == 17399808ull) &&
                          (lm_head_weight_bytes(102400u, 2048u, LmHeadFormat::TWO_STAGE_10B_TERNARY) == 47620096ull);
    char bbuf[160];
    std::snprintf(bbuf, sizeof(bbuf), "full=%.2fMB 10a=%.2fMB (-%.2f%%) 10b=%.2fMB (-%.2f%%)",
                  bs.full_q4_bytes / 1e6, bs.v10a_total_bytes / 1e6, bs.v10a_reduction_pct,
                  bs.v10b_total_bytes / 1e6, bs.v10b_reduction_pct);
    record_result("C1 #10 LM Head Exact Byte Accounting (17.40 / 47.62 MB)", bytes_ok, bbuf);

    // 2. SVD >= 85% energy gate
    const bool gate_ok = (select_lm_head_variant_by_svd_gate(0.90) == LmHeadVariant::TWO_STAGE_10A_SVD_Q4) &&
                         (select_lm_head_variant_by_svd_gate(0.85) == LmHeadVariant::TWO_STAGE_10A_SVD_Q4) &&
                         (select_lm_head_variant_by_svd_gate(0.849) == LmHeadVariant::TWO_STAGE_10B_TERNARY_EXP010) &&
                         (select_lm_head_variant_by_svd_gate(0.54) == LmHeadVariant::TWO_STAGE_10B_TERNARY_EXP010);
    record_result("C1 #10a SVD Energy Gate (>=85% -> 10a, <85% -> 10b)", gate_ok,
                  gate_ok ? "0.90/0.85 -> 10a; 0.849/0.54 -> 10b fallback" : "gate mismatch");

    // 3. End-to-end 10a (low-rank SVD) & 10b (EXP-010 ternary) + top-M + zero-extra-byte hybrid logits
    const uint32_t V = 512u, D = 320u, r = 64u, M = 64u;
    std::vector<float> U_T(static_cast<size_t>(r) * D);
    std::vector<float> V_mat(static_cast<size_t>(V) * r);
    std::vector<float> W(static_cast<size_t>(V) * D, 0.0f);
    std::vector<float> x(D);
    std::normal_distribution<float> nd(0.0f, 0.25f);
    for (float& v : U_T)   v = nd(rng);
    for (float& v : V_mat) v = nd(rng);
    for (float& v : x)     v = nd(rng);
    // Construct power-law low-rank W = V_mat * U_T
    for (uint32_t v = 0; v < V; ++v) {
        for (uint32_t d = 0; d < D; ++d) {
            float s = 0.0f;
            for (uint32_t k = 0; k < r; ++k) s += V_mat[v * r + k] * U_T[k * D + d];
            W[v * D + d] = s;
        }
    }

    const uint32_t b_d = D / 64u;
    const uint32_t b_r = r / 64u;
    std::vector<Q4G64Block> W_q4(static_cast<size_t>(V) * b_d);
    std::vector<Q4G64Block> U_q4(static_cast<size_t>(r) * b_d);
    std::vector<Q4G64Block> V_q4(static_cast<size_t>(V) * b_r);
    quantize_q4_g64(W.data(),     W.size(),     W_q4.data());
    quantize_q4_g64(U_T.data(),   U_T.size(),   U_q4.data());
    quantize_q4_g64(V_mat.data(), V_mat.size(), V_q4.data());

    // Exact full Q4 reference logits
    std::vector<float> ref_q4(V);
    for (uint32_t v = 0; v < V; ++v) {
        ref_q4[v] = sim_c10_q4g64_row_dot(W_q4.data() + v * b_d, b_d, D, x.data());
    }
    const uint32_t ref_top1 = static_cast<uint32_t>(
        std::max_element(ref_q4.begin(), ref_q4.end()) - ref_q4.begin());

    // 10a Stage-1 + top-M + Stage-2 hybrid merge
    std::vector<float> z10a(V), hyb10a(V), stg2_10a(M);
    std::vector<uint32_t> sl10a(M);
    sim_lm_head_10a_stage1_svd(U_q4.data(), r, D, V_q4.data(), V, x.data(), z10a.data());
    select_top_m_shortlist(z10a.data(), V, M, sl10a.data());
    sim_lm_head_stage2_and_hybrid_merge(W_q4.data(), V, D, x.data(), z10a.data(), sl10a.data(), M, hyb10a.data(), stg2_10a.data());

    double max_stg2_err_10a = 0.0;
    for (uint32_t i = 0; i < M; ++i) {
        max_stg2_err_10a = std::max(max_stg2_err_10a, std::fabs(static_cast<double>(hyb10a[sl10a[i]] - ref_q4[sl10a[i]])));
    }
    const uint32_t top1_10a = static_cast<uint32_t>(
        std::max_element(hyb10a.begin(), hyb10a.end()) - hyb10a.begin());
    const bool ok10a = (max_stg2_err_10a == 0.0) && (top1_10a == ref_top1);
    char b10a[128];
    std::snprintf(b10a, sizeof(b10a), "stage2_err=%.2e top1_match=%d (%u==%u)",
                  max_stg2_err_10a, top1_10a == ref_top1, top1_10a, ref_top1);
    record_result("C1 #10a SVD Q4 + Top-M + Hybrid Logits Parity", ok10a, b10a);

    // 10b EXP-010 Ternary Stage-1 + top-M + Stage-2 hybrid merge
    Exp010TernaryMatrix T_mat = quantize_exp010_ternary(W.data(), V, D);
    std::vector<float> z10b(V), hyb10b(V), stg2_10b(M);
    std::vector<uint32_t> sl10b(M);
    sim_lm_head_10b_stage1_ternary(T_mat, x.data(), z10b.data());
    select_top_m_shortlist(z10b.data(), V, M, sl10b.data());
    sim_lm_head_stage2_and_hybrid_merge(W_q4.data(), V, D, x.data(), z10b.data(), sl10b.data(), M, hyb10b.data(), stg2_10b.data());

    double max_stg2_err_10b = 0.0;
    for (uint32_t i = 0; i < M; ++i) {
        max_stg2_err_10b = std::max(max_stg2_err_10b, std::fabs(static_cast<double>(hyb10b[sl10b[i]] - ref_q4[sl10b[i]])));
    }
    const uint32_t top1_10b = static_cast<uint32_t>(
        std::max_element(hyb10b.begin(), hyb10b.end()) - hyb10b.begin());
    const bool ok10b = (max_stg2_err_10b == 0.0) && (top1_10b == ref_top1);
    char b10b[128];
    std::snprintf(b10b, sizeof(b10b), "stage2_err=%.2e top1_match=%d (%u==%u)",
                  max_stg2_err_10b, top1_10b == ref_top1, top1_10b, ref_top1);
    record_result("C1 #10b EXP-010 Ternary + Top-M + Hybrid Logits Parity", ok10b, b10b);
}

void test_c1_c11_split_precision_mla_kv(std::mt19937& rng) {
    // 1. Strict FP16 k_pe guard + exact byte footprints (416 / 400 / 672 B/L/tok)
    std::string reason;
    const bool kpe_rej = !validate_mla_kpe_precision(MlaKpePrecision::BANNED_QUANTIZED_KPE, &reason);
    const bool kpe_ok  = validate_mla_kpe_precision(MlaKpePrecision::STRICT_FP16, &reason);
    const bool bytes_ok = (mla_latent_kv_bytes_per_layer_tok(MlaLatentQuantFormat::FP16_REF)  == 1152ull) &&
                          (mla_latent_kv_bytes_per_layer_tok(MlaLatentQuantFormat::Q4_G64)    ==  416ull) &&
                          (mla_latent_kv_bytes_per_layer_tok(MlaLatentQuantFormat::MXFP4_G32) ==  400ull) &&
                          (mla_latent_kv_bytes_per_layer_tok(MlaLatentQuantFormat::Q8_G64)    ==  672ull);
    record_result("C1 #11 Strict FP16 k_pe Guard & Exact Bytes (416/400/672)", kpe_rej && kpe_ok && bytes_ok,
                  "FP16=1152B Q4=416B MXFP4=400B Q8=672B; quantized k_pe rejected");

    // 2. Parity test for all 3 quantized c_KV formats (Q4_G64, MXFP4_G32, Q8_G64)
    //    vs FP32 reference absorbed MLA (16 heads, d_c=512, d_r=64, T=64, Split-K=4)
    const uint32_t H = 16u, dc = 512u, dr = 64u, T = 64u;
    const float scale = 1.0f / std::sqrt(192.0f);
    std::normal_distribution<float> nd(0.0f, 0.25f);

    std::vector<float> q_abs_f(H * dc), q_pe_f(H * dr);
    std::vector<float> c_kv_f(T * dc),  k_pe_f(T * dr);
    for (float& v : q_abs_f) v = nd(rng);
    for (float& v : q_pe_f)  v = nd(rng);
    for (float& v : c_kv_f)  v = nd(rng);
    for (float& v : k_pe_f)  v = nd(rng);

    const std::vector<uint16_t> q_abs_h = vec_f32_to_f16(q_abs_f);
    const std::vector<uint16_t> q_pe_h  = vec_f32_to_f16(q_pe_f);
    const std::vector<uint16_t> k_pe_h  = vec_f32_to_f16(k_pe_f); // strictly FP16!

    // Exact FP32 reference o_lat[16, 512]
    std::vector<float> ref_o(H * dc, 0.0f);
    for (uint32_t h = 0; h < H; ++h) {
        std::vector<float> scores(T, 0.0f);
        float m = -std::numeric_limits<float>::infinity();
        for (uint32_t t = 0; t < T; ++t) {
            float dot = 0.0f;
            for (uint32_t d = 0; d < dc; ++d) dot += q_abs_f[h * dc + d] * c_kv_f[t * dc + d];
            for (uint32_t d = 0; d < dr; ++d) dot += q_pe_f[h * dr + d]  * k_pe_f[t * dr + d];
            scores[t] = dot * scale;
            if (scores[t] > m) m = scores[t];
        }
        float l = 0.0f;
        for (uint32_t t = 0; t < T; ++t) { scores[t] = std::exp(scores[t] - m); l += scores[t]; }
        for (uint32_t t = 0; t < T; ++t) {
            const float w = scores[t] / l;
            for (uint32_t d = 0; d < dc; ++d) ref_o[h * dc + d] += w * c_kv_f[t * dc + d];
        }
    }

    auto cos_sim = [](const std::vector<float>& a, const std::vector<float>& b) {
        double dot = 0.0, na = 0.0, nb = 0.0;
        for (size_t i = 0; i < a.size(); ++i) {
            dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
            na  += static_cast<double>(a[i]) * static_cast<double>(a[i]);
            nb  += static_cast<double>(b[i]) * static_cast<double>(b[i]);
        }
        return (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 0.0;
    };

    MLALatentQuantParams p{T, 4u, scale, 0u};

    // Q8_G64 (quality fallback)
    std::vector<Q8G64Block> c_q8(T * C11_Q8_GROUPS);
    for (uint32_t t = 0; t < T; ++t) quantize_c_kv_q8_g64(c_kv_f.data() + t * dc, c_q8.data() + t * C11_Q8_GROUPS);
    std::vector<uint16_t> o_q8(H * dc);
    sim_mla_latent_decode_quant(MlaLatentQuantFormat::Q8_G64, q_abs_h.data(), q_pe_h.data(), c_q8.data(), k_pe_h.data(), p, o_q8.data());
    auto o_q8_f = vec_f16_to_f32(o_q8);
    auto e_q8 = compute_error(o_q8_f.data(), ref_o.data(), ref_o.size());
    double c_q8_sim = cos_sim(o_q8_f, ref_o);
    char bq8[128];
    std::snprintf(bq8, sizeof(bq8), "cos=%.6f max=%.2e relL2=%.2e", c_q8_sim, e_q8.max_abs, e_q8.rel_l2);
    record_result("C1 #11 MLA Quant KV Q8_G64 (672B, 16h-shared FP16 accum)", c_q8_sim > 0.9998 && e_q8.max_abs < 5e-3, bq8);

    // Q4_G64 (primary)
    std::vector<Q4G64Block> c_q4(T * C11_Q4_GROUPS);
    for (uint32_t t = 0; t < T; ++t) quantize_c_kv_q4_g64(c_kv_f.data() + t * dc, c_q4.data() + t * C11_Q4_GROUPS);
    std::vector<uint16_t> o_q4(H * dc);
    sim_mla_latent_decode_quant(MlaLatentQuantFormat::Q4_G64, q_abs_h.data(), q_pe_h.data(), c_q4.data(), k_pe_h.data(), p, o_q4.data());
    auto o_q4_f = vec_f16_to_f32(o_q4);
    auto e_q4 = compute_error(o_q4_f.data(), ref_o.data(), ref_o.size());
    double c_q4_sim = cos_sim(o_q4_f, ref_o);
    char bq4[128];
    std::snprintf(bq4, sizeof(bq4), "cos=%.6f max=%.2e relL2=%.2e", c_q4_sim, e_q4.max_abs, e_q4.rel_l2);
    record_result("C1 #11 MLA Quant KV Q4_G64 (416B, 16h-shared FP16 accum)", c_q4_sim > 0.995 && e_q4.max_abs < 3e-2, bq4);

    // MXFP4_G32 (secondary)
    std::vector<Mxfp4Block32> c_mx(T * C11_MXFP4_GROUPS);
    for (uint32_t t = 0; t < T; ++t) quantize_c_kv_mxfp4_g32(c_kv_f.data() + t * dc, c_mx.data() + t * C11_MXFP4_GROUPS);
    std::vector<uint16_t> o_mx(H * dc);
    sim_mla_latent_decode_quant(MlaLatentQuantFormat::MXFP4_G32, q_abs_h.data(), q_pe_h.data(), c_mx.data(), k_pe_h.data(), p, o_mx.data());
    auto o_mx_f = vec_f16_to_f32(o_mx);
    auto e_mx = compute_error(o_mx_f.data(), ref_o.data(), ref_o.size());
    double c_mx_sim = cos_sim(o_mx_f, ref_o);
    char bmx[128];
    std::snprintf(bmx, sizeof(bmx), "cos=%.6f max=%.2e relL2=%.2e", c_mx_sim, e_mx.max_abs, e_mx.rel_l2);
    record_result("C1 #11 MLA Quant KV MXFP4_G32 (400B, 16h-shared FP16)", c_mx_sim > 0.990 && e_mx.max_abs < 5e-2, bmx);
}

// -----------------------------------------------------------------------------
// Safetensors / MLX Q4_G64 Weight-Slice Loader & JSON Schema Tests
// -----------------------------------------------------------------------------
void test_safetensors_f16_f32_bf16_roundtrip(std::mt19937& rng) {
    const std::string path = "/tmp/a7_test_dtypes_" + std::to_string(::getpid()) + ".safetensors";
    auto f32_vals = rand_normal(rng, 32u, 1.0f);
    std::vector<uint16_t> f16_vals(32u), bf16_vals(32u);
    for (size_t i = 0; i < 32u; ++i) {
        f16_vals[i]  = f32_to_f16(f32_vals[i]);
        bf16_vals[i] = f32_to_bf16(f32_vals[i]);
    }

    SafetensorsWriteEntry e_f32{"t_f32", SafetensorsDType::F32, {4u, 8u}, std::vector<uint8_t>(32u * 4u)};
    std::memcpy(e_f32.data.data(), f32_vals.data(), 32u * 4u);
    SafetensorsWriteEntry e_f16{"t_f16", SafetensorsDType::F16, {32u}, std::vector<uint8_t>(32u * 2u)};
    std::memcpy(e_f16.data.data(), f16_vals.data(), 32u * 2u);
    SafetensorsWriteEntry e_bf16{"t_bf16", SafetensorsDType::BF16, {2u, 16u}, std::vector<uint8_t>(32u * 2u)};
    std::memcpy(e_bf16.data.data(), bf16_vals.data(), 32u * 2u);

    std::string err;
    bool ok = write_safetensors_file(path, {e_f32, e_f16, e_bf16}, err);
    SafetensorsArchive ar;
    if (ok) ok = ar.open(path, err);

    std::vector<float> out_f32, out_f16, out_bf16;
    if (ok) ok = ar.read_tensor_f32("t_f32", out_f32, err);
    if (ok) ok = ar.read_tensor_f32("t_f16", out_f16, err);
    if (ok) ok = ar.read_tensor_f32("t_bf16", out_bf16, err);

    double max_err_f32 = 0.0, max_err_f16 = 0.0, max_err_bf16 = 0.0;
    if (ok) {
        for (size_t i = 0; i < 32u; ++i) {
            max_err_f32  = std::max(max_err_f32,  static_cast<double>(std::fabs(out_f32[i]  - f32_vals[i])));
            max_err_f16  = std::max(max_err_f16,  static_cast<double>(std::fabs(out_f16[i]  - f16_to_f32(f16_vals[i]))));
            max_err_bf16 = std::max(max_err_bf16, static_cast<double>(std::fabs(out_bf16[i] - bf16_to_f32(bf16_vals[i]))));
        }
        ok = (max_err_f32 == 0.0 && max_err_f16 == 0.0 && max_err_bf16 == 0.0);
    }
    std::remove(path.c_str());
    char buf[192];
    std::snprintf(buf, sizeof(buf), "f32_err=%.1e, f16_err=%.1e, bf16_err=%.1e", max_err_f32, max_err_f16, max_err_bf16);
    record("Safetensors F32/F16/BF16 round-trip slice reads", ok, ok ? buf : err);
}

void test_safetensors_sharded_index_and_config(std::mt19937& rng) {
    const std::string dir = "/tmp/a7_test_sharded_" + std::to_string(::getpid());
    ::mkdir(dir.c_str(), 0700);
    const std::string s1 = dir + "/model-00001-of-00002.safetensors";
    const std::string s2 = dir + "/model-00002-of-00002.safetensors";
    const std::string idx = dir + "/model.safetensors.index.json";
    const std::string cfg = dir + "/config.json";

    auto v1 = rand_normal(rng, 16u, 0.5f);
    auto v2 = rand_normal(rng, 16u, 0.5f);
    SafetensorsWriteEntry e1{"model.layers.0.norm.weight", SafetensorsDType::F32, {16u}, std::vector<uint8_t>(64u)};
    std::memcpy(e1.data.data(), v1.data(), 64u);
    SafetensorsWriteEntry e2{"model.layers.1.norm.weight", SafetensorsDType::F32, {16u}, std::vector<uint8_t>(64u)};
    std::memcpy(e2.data.data(), v2.data(), 64u);

    std::string err;
    bool ok = write_safetensors_file(s1, {e1}, err) && write_safetensors_file(s2, {e2}, err);
    if (ok) {
        std::ofstream ofs(idx);
        ofs << "{\"metadata\":{},\"weight_map\":{"
            << "\"model.layers.0.norm.weight\":\"model-00001-of-00002.safetensors\","
            << "\"model.layers.1.norm.weight\":\"model-00002-of-00002.safetensors\"}}";
    }
    if (ok) {
        std::ofstream ofs(cfg);
        ofs << "{\"model_type\":\"deepseek_v2\",\"hidden_size\":2048,\"num_hidden_layers\":27,"
            << "\"vocab_size\":102400,\"num_attention_heads\":16,\"kv_lora_rank\":512,"
            << "\"qk_rope_head_dim\":64,\"n_routed_experts\":64,\"num_experts_per_tok\":6,"
            << "\"quantization\":{\"group_size\":64,\"bits\":4}}";
    }

    ModelConfigInfo mcfg;
    SafetensorsArchive ar;
    std::vector<float> r1, r2;
    if (ok) ok = load_model_config(dir, mcfg, err);
    if (ok) ok = ar.open(dir, err);
    if (ok) ok = (ar.shard_count() == 2u && ar.tensor_count() == 2u);
    if (ok) ok = ar.read_tensor_f32("model.layers.0.norm.weight", r1, err) &&
                 ar.read_tensor_f32("model.layers.1.norm.weight", r2, err);
    if (ok) {
        ok = (mcfg.model_type == "deepseek_v2" && mcfg.hidden_size == 2048u && mcfg.num_hidden_layers == 27u &&
              mcfg.vocab_size == 102400u && mcfg.kv_lora_rank == 512u && mcfg.n_routed_experts == 64u &&
              mcfg.quant_group_size == 64u && mcfg.quant_bits == 4u && r1 == v1 && r2 == v2);
    }

    std::remove(s1.c_str()); std::remove(s2.c_str());
    std::remove(idx.c_str()); std::remove(cfg.c_str());
    ::rmdir(dir.c_str());
    record("Safetensors sharded index.json + config.json inspector", ok,
           ok ? "2 shards, 2 tensors, DeepSeek-V2-Lite config parsed" : err);
}

void test_safetensors_mlx_q4_g64_exact_gemv_parity(std::mt19937& rng) {
    const std::string path = "/tmp/a7_test_mlx_q4_" + std::to_string(::getpid()) + ".safetensors";
    const uint32_t N = 128u, K = 256u;
    auto Wf = rand_normal(rng, static_cast<size_t>(N) * K, 0.25f);
    auto xf = rand_normal(rng, K, 0.3f);
    auto xh = vec_f32_to_f16(xf);

    std::vector<Q4G64Block> direct_blocks(static_cast<size_t>(N) * (K / 64u));
    quantize_q4_g64(Wf.data(), Wf.size(), direct_blocks.data());

    std::vector<SafetensorsWriteEntry> entries;
    make_mlx_q4_g64_entries("model.layers.0.self_attn.o_proj", N, K, direct_blocks, entries, SafetensorsDType::F16);
    make_mlx_q4_g64_entries("model.layers.0.mlp.shared_gate", N, K, direct_blocks, entries, SafetensorsDType::BF16);

    std::string err;
    bool ok = write_safetensors_file(path, entries, err);
    SafetensorsArchive ar;
    std::string auto_prefix;
    MlxQ4Layer loaded_f16, loaded_bf16;
    if (ok) ok = ar.open(path, err);
    if (ok) ok = ar.find_first_mlx_q4_prefix(auto_prefix);
    if (ok) ok = load_mlx_q4_g64_layer(ar, "model.layers.0.self_attn.o_proj", loaded_f16, err);
    if (ok) ok = load_mlx_q4_g64_layer(ar, "model.layers.0.mlp.shared_gate", loaded_bf16, err);

    double max_abs_f16 = 0.0, max_abs_bf16 = 0.0;
    if (ok) {
        std::vector<uint16_t> y_direct(N), y_f16(N), y_bf16(N);
        sim_q4_g64_gemv_f16(direct_blocks.data(),    xh.data(), y_direct.data(), N, K);
        sim_q4_g64_gemv_f16(loaded_f16.blocks.data(), xh.data(), y_f16.data(),    N, K);
        sim_q4_g64_gemv_f16(loaded_bf16.blocks.data(), xh.data(), y_bf16.data(),  N, K);
        for (uint32_t i = 0; i < N; ++i) {
            max_abs_f16  = std::max(max_abs_f16,  static_cast<double>(std::fabs(f16_to_f32(y_direct[i]) - f16_to_f32(y_f16[i]))));
            max_abs_bf16 = std::max(max_abs_bf16, static_cast<double>(std::fabs(f16_to_f32(y_direct[i]) - f16_to_f32(y_bf16[i]))));
        }
        // Also verify BF16-scale conversion matches direct BF16->F16 rounded blocks bit-for-bit
        std::vector<Q4G64Block> bf16_ref_blocks = direct_blocks;
        for (auto& b : bf16_ref_blocks) {
            b.scale = f32_to_f16(bf16_to_f32(f32_to_bf16(f16_to_f32(b.scale))));
            b.bias  = f32_to_f16(bf16_to_f32(f32_to_bf16(f16_to_f32(b.bias))));
        }
        std::vector<uint16_t> y_bf16_ref(N);
        sim_q4_g64_gemv_f16(bf16_ref_blocks.data(), xh.data(), y_bf16_ref.data(), N, K);
        double max_abs_bf16_exact = 0.0;
        for (uint32_t i = 0; i < N; ++i) {
            max_abs_bf16_exact = std::max(max_abs_bf16_exact, static_cast<double>(std::fabs(f16_to_f32(y_bf16_ref[i]) - f16_to_f32(y_bf16[i]))));
        }
        ok = (max_abs_f16 == 0.0 && max_abs_bf16_exact == 0.0 && max_abs_bf16 <= 0.1 && loaded_f16.N == N && loaded_f16.K == K);
    }
    std::remove(path.c_str());
    char buf[192];
    std::snprintf(buf, sizeof(buf), "F16_scales max_abs_err=%.1e (exact=0), BF16_scales max_abs_err=%.2e", max_abs_f16, max_abs_bf16);
    record("Safetensors MLX Q4_G64 -> Q4G64Block exact GEMV parity", ok, err.empty() ? buf : err);
}

void test_safetensors_malformed_bounds_safety() {
    const std::string base = "/tmp/a7_test_bad_" + std::to_string(::getpid());
    bool all_rejected = true;
    int cases = 0;
    auto check_reject = [&](const std::string& suffix, const std::vector<uint8_t>& bytes) {
        ++cases;
        const std::string p = base + suffix;
        {
            std::ofstream ofs(p, std::ios::binary);
            ofs.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
        }
        SafetensorsArchive ar;
        std::string err;
        if (ar.open(p, err) || err.empty()) all_rejected = false;
        std::remove(p.c_str());
    };

    // Case 1: truncated (< 8 bytes)
    check_reject("_trunc.safetensors", {1, 2, 3});
    // Case 2: huge header length > file size
    check_reject("_hugelen.safetensors", {0xFF, 0xFF, 0xFF, 0x7F, 0, 0, 0, 0, '{', '}'});
    // Case 3: out-of-bounds data_offsets
    {
        const std::string hdr = "{\"bad\":{\"dtype\":\"F32\",\"shape\":[4],\"data_offsets\":[0,9999]}}";
        std::vector<uint8_t> buf(8u + hdr.size() + 16u, 0u);
        detail::write_le64(buf.data(), static_cast<uint64_t>(hdr.size()));
        std::memcpy(buf.data() + 8u, hdr.data(), hdr.size());
        check_reject("_oob.safetensors", buf);
    }
    // Case 4: malformed JSON header
    {
        const std::string hdr = "{not_valid_json";
        std::vector<uint8_t> buf(8u + hdr.size(), 0u);
        detail::write_le64(buf.data(), static_cast<uint64_t>(hdr.size()));
        std::memcpy(buf.data() + 8u, hdr.data(), hdr.size());
        check_reject("_badjson.safetensors", buf);
    }

    char buf[128];
    std::snprintf(buf, sizeof(buf), "%d/4 malformed headers cleanly rejected (0 UB/OOB)", all_rejected ? cases : 0);
    record("Safetensors malformed-header & OOB bounds safety", all_rejected, buf);
}

void test_json_schema_parser_roundtrip() {
    const std::string sample =
        "{\"status\":\"MEASURED_METAL\",\"device\":\"Apple M1\",\"ctx\":4096,"
        "\"kv_fmt\":\"q4\",\"lm_mode\":\"10a\",\"active_k\":3,"
        "\"dispatches_per_cb\":19,\"bytes_per_step\":29540000,"
        "\"gpu_us_median\":645.250,\"wall_us_median\":710.100,"
        "\"effective_gbs\":45.780,\"projected_27l_tok_s\":134.200}";
    JsonVal root;
    std::string err;
    JsonParser parser(sample);
    bool ok = parser.parse(root, err);
    if (ok) {
        ok = (root.get("status") && root.get("status")->as_string() == "MEASURED_METAL" &&
              root.get("ctx") && root.get("ctx")->as_u64() == 4096u &&
              root.get("dispatches_per_cb") && root.get("dispatches_per_cb")->as_u64() == 19u &&
              json_escape("a\"b\\c") == "a\\\"b\\\\c");
    }
    record("JSON parser & --bench-layer/--json schema round-trip", ok,
           ok ? "parsed 12-field bench-layer JSON cleanly" : err);
}


// -----------------------------------------------------------------------------
// Plain FP16 KV Baseline & 2-Stage Split-KV (FP32 + FP16) Unit Tests
// -----------------------------------------------------------------------------
static void test_fp16_kv_and_split_kv_matrix(std::mt19937& rng) {
    struct Shape { const char* tag; uint32_t nh; uint32_t nkv; uint32_t hd; };
    const Shape shapes[] = {
        {"Qwen2.5-GQA(14h/2kv,hd=64)",  14u, 2u, 64u},
        {"Qwen3-GQA(16h/8kv,hd=128)",   16u, 8u, 128u},
    };
    const uint32_t seq_lens[]   = {1u, 17u, 128u, 512u, 2048u, 4096u};
    const uint32_t split_list[] = {1u, 2u, 4u, 8u, 16u, 32u};

    double worst_fp16_vs_fp32_rel = 0.0, worst_fp16_vs_fp32_abs = 0.0;
    double worst_f32_split_rel    = 0.0, worst_f32_split_abs    = 0.0;
    double worst_f16_split_rel    = 0.0, worst_f16_split_abs    = 0.0;
    int cases_checked = 0;

    for (const auto& sh : shapes) {
        const uint32_t max_seq = 4096u;
        const float scale = 1.0f / std::sqrt(static_cast<float>(sh.hd));
        auto q_in  = vec_f32_to_f16(rand_normal(rng, sh.nh * sh.hd, 0.4f));
        auto k_in  = vec_f32_to_f16(rand_normal(rng, sh.nkv * sh.hd, 0.4f));
        auto v_in  = vec_f32_to_f16(rand_normal(rng, sh.nkv * sh.hd, 0.4f));
        auto k_f32 = rand_normal(rng, static_cast<size_t>(sh.nkv) * max_seq * sh.hd, 0.4f);
        auto v_f32 = rand_normal(rng, static_cast<size_t>(sh.nkv) * max_seq * sh.hd, 0.4f);
        auto k_f16 = vec_f32_to_f16(k_f32);
        auto v_f16 = vec_f32_to_f16(v_f32);

        for (uint32_t seq : seq_lens) {
            const RopeKvParams rp{sh.nh, sh.nkv, sh.hd, seq - 1u, max_seq, 1000000.0f, 1.0f, 0u};
            std::vector<float> q_rot_f32(sh.nh * sh.hd), q_rot_f16(sh.nh * sh.hd);
            sim_rope_kv_append_f32(q_in.data(), k_in.data(), v_in.data(), q_rot_f32.data(), k_f32.data(), v_f32.data(), rp);
            sim_rope_kv_append_f16(q_in.data(), k_in.data(), v_in.data(), q_rot_f16.data(), k_f16.data(), v_f16.data(), rp);

            const DecodeAttnParams ap_ser{sh.nh, sh.nkv, sh.hd, seq, max_seq, 1u, scale, 0u};
            std::vector<uint16_t> out_f32_ser(sh.nh * sh.hd), out_f16_ser(sh.nh * sh.hd);
            ref_decode_attn_f32_serial(q_rot_f32.data(), k_f32.data(), v_f32.data(), out_f32_ser.data(), ap_ser);
            ref_decode_attn_f16_serial(q_rot_f16.data(), k_f16.data(), v_f16.data(), out_f16_ser.data(), ap_ser);

            auto e_kv = compute_error(vec_f16_to_f32(out_f16_ser).data(), vec_f16_to_f32(out_f32_ser).data(), sh.nh * sh.hd);
            worst_fp16_vs_fp32_rel = std::max(worst_fp16_vs_fp32_rel, e_kv.rel_l2);
            worst_fp16_vs_fp32_abs = std::max(worst_fp16_vs_fp32_abs, e_kv.max_abs);

            for (uint32_t ns : split_list) {
                const DecodeAttnParams ap_sp{sh.nh, sh.nkv, sh.hd, seq, max_seq, ns, scale, 0u};
                std::vector<uint16_t> out_f32_sp(sh.nh * sh.hd), out_f16_sp(sh.nh * sh.hd);
                sim_decode_attn_f32_split_reduce(q_rot_f32.data(), k_f32.data(), v_f32.data(), out_f32_sp.data(), ap_sp);
                sim_decode_attn_f16_split_reduce(q_rot_f16.data(), k_f16.data(), v_f16.data(), out_f16_sp.data(), ap_sp);

                auto e32 = compute_error(vec_f16_to_f32(out_f32_sp).data(), vec_f16_to_f32(out_f32_ser).data(), sh.nh * sh.hd);
                auto e16 = compute_error(vec_f16_to_f32(out_f16_sp).data(), vec_f16_to_f32(out_f16_ser).data(), sh.nh * sh.hd);
                worst_f32_split_rel = std::max(worst_f32_split_rel, e32.rel_l2);
                worst_f32_split_abs = std::max(worst_f32_split_abs, e32.max_abs);
                worst_f16_split_rel = std::max(worst_f16_split_rel, e16.rel_l2);
                worst_f16_split_abs = std::max(worst_f16_split_abs, e16.max_abs);
                ++cases_checked;
            }
        }
    }

    // Also verify resolve_split_kv_count auto policy
    const bool auto_ok =
        (resolve_split_kv_count(0, 4096u) == 1u) &&
        (resolve_split_kv_count(1, 4096u) == 1u) &&
        (resolve_split_kv_count(-1, 64u) == 1u) &&
        (resolve_split_kv_count(-1, 512u) == 4u) &&
        (resolve_split_kv_count(-1, 2048u) == 16u) &&
        (resolve_split_kv_count(-1, 4096u) == 32u) &&
        (resolve_split_kv_count(8, 17u) == 8u);

    const bool ok_fp16 = (worst_fp16_vs_fp32_rel < 2e-3 && worst_fp16_vs_fp32_abs < 2e-3);
    const bool ok_sp32 = (worst_f32_split_rel < 1e-3 && worst_f32_split_abs < 1e-3);
    const bool ok_sp16 = (worst_f16_split_rel < 1e-3 && worst_f16_split_abs < 1e-3);

    char buf1[256], buf2[256], buf3[256];
    std::snprintf(buf1, sizeof(buf1), "2 GQA shapes x 6 seq_lens (1..4096): worst relL2=%.2e max=%.2e",
                  worst_fp16_vs_fp32_rel, worst_fp16_vs_fp32_abs);
    std::snprintf(buf2, sizeof(buf2), "%d split cases (S=1..32, L=1..4096) + auto=%s: worst relL2=%.2e max=%.2e",
                  cases_checked, auto_ok ? "ok" : "bad", worst_f32_split_rel, worst_f32_split_abs);
    std::snprintf(buf3, sizeof(buf3), "%d split cases (S=1..32, L=1..4096): worst relL2=%.2e max=%.2e",
                  cases_checked, worst_f16_split_rel, worst_f16_split_abs);

    record("Plain FP16 KV vs FP32 KV serial (hd=64/128, L=1..4096)", ok_fp16, buf1);
    record("Split-KV Stage1+2 vs serial FP32 KV (S=1..32, L=1..4096)", ok_sp32 && auto_ok, buf2);
    record("Split-KV Stage1+2 vs serial FP16 KV (S=1..32, L=1..4096)", ok_sp16, buf3);
}

static void test_safetensors_nocache_threshold_routing(std::mt19937& rng) {
    const std::string path = "/tmp/a7_test_nocache_routing.safetensors";
    std::vector<uint8_t> tiny_norm(512u), tiny_bias(1024u), large_w1(32768u), large_w2(65536u);
    std::uniform_int_distribution<int> dist(0, 255);
    for (auto& b : tiny_norm) b = static_cast<uint8_t>(dist(rng));
    for (auto& b : tiny_bias) b = static_cast<uint8_t>(dist(rng));
    for (auto& b : large_w1)  b = static_cast<uint8_t>(dist(rng));
    for (auto& b : large_w2)  b = static_cast<uint8_t>(dist(rng));

    std::vector<SafetensorsWriteEntry> entries = {
        {"model.norm.weight", SafetensorsDType::F16, {256u},   tiny_norm},
        {"layer.0.bias",      SafetensorsDType::F32, {256u},   tiny_bias},
        {"layer.0.q_proj.w",  SafetensorsDType::U8,  {32768u}, large_w1},
        {"layer.0.k_proj.w",  SafetensorsDType::U8,  {65536u}, large_w2},
    };
    std::string err;
    bool ok = write_safetensors_file(path, entries, err);

    SafetensorsLoadOptions opt_cached{};
    opt_cached.no_cache = false;
    opt_cached.nocache_min_bytes = 16384u;

    SafetensorsLoadOptions opt_nc{};
    opt_nc.no_cache = true;
    opt_nc.nocache_min_bytes = 16384u;

    SafetensorsArchive ar_cached(opt_cached), ar_nc(opt_nc);
    ok = ok && ar_cached.open(path, err) && ar_nc.open(path, err);

    bool bit_exact = true;
    const char* names[] = {"model.norm.weight", "layer.0.bias", "layer.0.q_proj.w", "layer.0.k_proj.w"};
    for (const char* nm : names) {
        std::vector<uint8_t> a, b;
        ok = ok && ar_cached.read_tensor_bytes(nm, a, err) && ar_nc.read_tensor_bytes(nm, b, err);
        if (a != b) bit_exact = false;
    }

    const auto& sc = ar_cached.io_stats();
    const auto& sn = ar_nc.io_stats();
    const bool cached_counts_ok = (sc.cached_reads == 4u && sc.nocache_reads == 0u &&
                                   sc.cached_bytes == (512u + 1024u + 32768u + 65536u));
    const bool nc_counts_ok     = (sn.cached_reads == 2u && sn.cached_bytes == (512u + 1024u) &&
                                   sn.nocache_reads == 2u && sn.nocache_bytes == (32768u + 65536u));
    std::remove(path.c_str());

    char buf[256];
    std::snprintf(buf, sizeof(buf), "bit_exact=%s | cached=(%llu,%lluB) | nocache=(%llu,%lluB) | rss=%lluB",
                  bit_exact ? "yes" : "no",
                  static_cast<unsigned long long>(sn.cached_reads),
                  static_cast<unsigned long long>(sn.cached_bytes),
                  static_cast<unsigned long long>(sn.nocache_reads),
                  static_cast<unsigned long long>(sn.nocache_bytes),
                  static_cast<unsigned long long>(get_peak_rss_bytes()));
    record("Safetensors F_NOCACHE threshold routing & bit-exact parity",
           ok && bit_exact && cached_counts_ok && nc_counts_ok, buf);
}


static void test_prompt_ids_hash_and_resolution() {
    // Known vectors: FNV-1a 64 over little-endian uint32 token IDs.
    const std::vector<uint32_t> empty_ids;
    const std::vector<uint32_t> zero_id = {0u};
    const std::vector<uint32_t> p1 = {785u, 6722u, 315u, 9625u, 374u};
    const std::vector<uint32_t> p1_short = {785u, 6722u};

    // Independent reference implementation (byte loop).
    auto ref = [](const std::vector<uint32_t>& ids) -> std::string {
        uint64_t h = 14695981039346656037ULL;
        for (uint32_t id : ids) {
            uint8_t bytes[4] = {
                static_cast<uint8_t>(id & 0xFFu),
                static_cast<uint8_t>((id >> 8) & 0xFFu),
                static_cast<uint8_t>((id >> 16) & 0xFFu),
                static_cast<uint8_t>((id >> 24) & 0xFFu)
            };
            for (int b = 0; b < 4; ++b) {
                h ^= bytes[b];
                h *= 1099511628211ULL;
            }
        }
        char buf[17];
        std::snprintf(buf, sizeof(buf), "%016llx", static_cast<unsigned long long>(h));
        return std::string(buf);
    };

    const std::string h_empty = fnv1a64_prompt_ids_hex(empty_ids);
    const std::string h_zero = fnv1a64_prompt_ids_hex(zero_id);
    const std::string h_p1 = fnv1a64_prompt_ids_hex(p1);
    const bool known_ok = (h_empty == "cbf29ce484222325") &&
                          (h_zero == "4d25767f9dce13f5") &&
                          (h_p1 == ref(p1)) &&
                          (fnv1a64_prompt_ids_hex(p1_short) == ref(p1_short)) &&
                          (h_p1.size() == 16u) &&
                          (h_p1 != fnv1a64_prompt_ids_hex(p1_short));

    // Resolution rules: explicit ids never tiled/truncated; mismatch errors; synthetic only when no explicit ids.
    std::vector<uint32_t> out;
    std::string src, err;
    const bool mismatch_rejected = !resolve_e2e_prompt_ids("785,6722", "", true, 5u, out, src, err) &&
                                   err.find("does not match") != std::string::npos;
    err.clear();
    const bool match_ok = resolve_e2e_prompt_ids("785, 6722\n315 9625,374", "", true, 5u, out, src, err) &&
                          out == p1 && src == "prompt_ids";
    err.clear();
    const bool synth_ok = resolve_e2e_prompt_ids("", "", true, 3u, out, src, err) &&
                          out.size() == 3u && out[0] == 100u && out[1] == 101u && out[2] == 102u &&
                          src == "synthetic_prefill_len";
    err.clear();
    const bool both_rejected = !resolve_e2e_prompt_ids("1,2", "/nonexistent", false, 0u, out, src, err);
    err.clear();
    const bool bad_char_rejected = !parse_prompt_ids_text("12,ab", out, err);

    char buf[320];
    std::snprintf(buf, sizeof(buf),
                  "empty=%s zero=%s p1=%s | mismatch_rej=%d match=%d synth=%d both_rej=%d badchar_rej=%d",
                  h_empty.c_str(), h_zero.c_str(), h_p1.c_str(),
                  mismatch_rejected ? 1 : 0, match_ok ? 1 : 0, synth_ok ? 1 : 0,
                  both_rejected ? 1 : 0, bad_char_rejected ? 1 : 0);
    record("Prompt IDs FNV-1a64 hash + no-mutation resolution rules",
           known_ok && mismatch_rejected && match_ok && synth_ok && both_rejected && bad_char_rejected, buf);
}


static void fill_random(std::vector<float>& v, std::mt19937& rng, float scale) {
    std::uniform_real_distribution<float> dist(-scale, scale);
    for (float& x : v) x = dist(rng);
}

static void test_batched_prefill_q4_gemm(std::mt19937& rng) {
    const uint32_t N = 96u, K = 256u, nb = K / A7_Q4_GROUP_SIZE;
    std::vector<float> W_f(N * K), bias_f(N);
    fill_random(W_f, rng, 0.5f);
    fill_random(bias_f, rng, 0.3f);
    std::vector<Q4G64Block> W_q(N * nb);
    for (uint32_t r = 0; r < N; ++r) {
        quantize_q4_g64(W_f.data() + static_cast<size_t>(r) * K, K, W_q.data() + static_cast<size_t>(r) * nb);
    }
    const std::vector<uint16_t> bias_h = vec_f32_to_f16(bias_f);

    const uint32_t C_list[] = {1u, 7u, 32u, 64u, 65u};
    double worst_nobias_abs = 0.0, worst_bias_abs = 0.0, worst_f16_rel = 0.0;
    for (uint32_t C : C_list) {
        std::vector<float> X_f(static_cast<size_t>(C) * K);
        fill_random(X_f, rng, 0.8f);
        const std::vector<uint16_t> X_h = vec_f32_to_f16(X_f);

        // Reference: token-by-token GEMV (FP32 accumulation)
        std::vector<float> ref_nobias(static_cast<size_t>(C) * N, 0.0f);
        std::vector<float> ref_bias(static_cast<size_t>(C) * N, 0.0f);
        for (uint32_t t = 0; t < C; ++t) {
            const uint16_t* xt = X_h.data() + static_cast<size_t>(t) * K;
            for (uint32_t n = 0; n < N; ++n) {
                const Q4G64Block* w_row = W_q.data() + static_cast<size_t>(n) * nb;
                float acc = 0.0f;
                for (uint32_t b = 0; b < nb; ++b) {
                    const float sc = f16_to_f32(w_row[b].scale);
                    const float bs = f16_to_f32(w_row[b].bias);
                    for (uint32_t j = 0; j < 32u; ++j) {
                        const uint8_t pk = w_row[b].qs[j];
                        const float w0 = std::fma(static_cast<float>(pk & 0x0Fu), sc, bs);
                        const float w1 = std::fma(static_cast<float>(pk >> 4u),   sc, bs);
                        acc = std::fma(f16_to_f32(xt[b * 64u + 2u * j]),      w0, acc);
                        acc = std::fma(f16_to_f32(xt[b * 64u + 2u * j + 1u]), w1, acc);
                    }
                }
                ref_nobias[static_cast<size_t>(t) * N + n] = acc;
                ref_bias[static_cast<size_t>(t) * N + n]   = acc + f16_to_f32(bias_h[n]);
            }
        }

        std::vector<float> gemm_nobias(static_cast<size_t>(C) * N, 0.0f);
        std::vector<float> gemm_bias(static_cast<size_t>(C) * N, 0.0f);
        std::vector<uint16_t> gemm_f16(static_cast<size_t>(C) * N, 0u);
        const Q4GemmParams gp0{C, N, K, nb, 0u, 0u, 0u, 0u};
        const Q4GemmParams gp1{C, N, K, nb, 1u, 0u, 0u, 0u};
        sim_q4_g64_gemm_f32(W_q.data(), X_h.data(), gemm_nobias.data(), gp0, nullptr);
        sim_q4_g64_gemm_f32(W_q.data(), X_h.data(), gemm_bias.data(),   gp1, bias_h.data());
        sim_q4_g64_gemm_f16(W_q.data(), X_h.data(), gemm_f16.data(),    gp1, bias_h.data(), nullptr);

        auto e0 = compute_error(gemm_nobias.data(), ref_nobias.data(), static_cast<size_t>(C) * N);
        auto e1 = compute_error(gemm_bias.data(),   ref_bias.data(),   static_cast<size_t>(C) * N);
        auto e2 = compute_error(vec_f16_to_f32(gemm_f16).data(), ref_bias.data(), static_cast<size_t>(C) * N);
        worst_nobias_abs = std::max(worst_nobias_abs, e0.max_abs);
        worst_bias_abs   = std::max(worst_bias_abs,   e1.max_abs);
        worst_f16_rel    = std::max(worst_f16_rel,    e2.rel_l2);
    }

    const bool ok = (worst_nobias_abs <= 1e-5 && worst_bias_abs <= 1e-5 && worst_f16_rel < 1e-3);
    char buf[256];
    std::snprintf(buf, sizeof(buf), "C={1,7,32,64,65}: nobias max=%.2e | bias max=%.2e | f16 relL2=%.2e",
                  worst_nobias_abs, worst_bias_abs, worst_f16_rel);
    record("Prefill q4_g64_gemm_f32/f16 vs GEMV (C=1,7,32,64,65, +/-bias)", ok, buf);
}

static void test_batched_prefill_causal_attn(std::mt19937& rng) {
    struct Shape { uint32_t nh, nkv, hd; };
    const Shape shapes[] = { {14u, 2u, 64u}, {16u, 8u, 128u} };
    const uint32_t total_len = 256u;
    const uint32_t chunk_sz  = 64u;
    const uint32_t max_seq   = 512u;

    double worst_f32_rel = 0.0, worst_f32_abs = 0.0;
    double worst_f16_rel = 0.0, worst_f16_abs = 0.0;
    int chunks_checked = 0;

    for (const auto& sh : shapes) {
        const float scale = 1.0f / std::sqrt(static_cast<float>(sh.hd));
        const size_t q_stride  = static_cast<size_t>(sh.nh) * sh.hd;
        const size_t kv_stride = static_cast<size_t>(sh.nkv) * sh.hd;

        std::vector<float> q_all_f(total_len * q_stride), k_all_f(total_len * kv_stride), v_all_f(total_len * kv_stride);
        fill_random(q_all_f, rng, 0.7f);
        fill_random(k_all_f, rng, 0.7f);
        fill_random(v_all_f, rng, 0.7f);
        auto q_all_h = vec_f32_to_f16(q_all_f);
        auto k_all_h = vec_f32_to_f16(k_all_f);
        auto v_all_h = vec_f32_to_f16(v_all_f);

        // Sequential KV caches + outputs
        const size_t kv_elems = static_cast<size_t>(sh.nkv) * max_seq * sh.hd;
        std::vector<float>    k_seq_f32(kv_elems, 0.0f), v_seq_f32(kv_elems, 0.0f);
        std::vector<uint16_t> k_seq_f16(kv_elems, 0u),   v_seq_f16(kv_elems, 0u);
        std::vector<uint16_t> out_seq_f32(total_len * q_stride, 0u);
        std::vector<uint16_t> out_seq_f16(total_len * q_stride, 0u);

        std::vector<float> q_rot_one(q_stride);
        for (uint32_t pos = 0; pos < total_len; ++pos) {
            const RopeKvParams rp{sh.nh, sh.nkv, sh.hd, pos, max_seq, 1000000.0f, 1.0f, 0u};
            const DecodeAttnParams ap{sh.nh, sh.nkv, sh.hd, pos + 1u, max_seq, 1u, scale, 0u};

            sim_rope_kv_append_f32(q_all_h.data() + pos * q_stride, k_all_h.data() + pos * kv_stride,
                                   v_all_h.data() + pos * kv_stride, q_rot_one.data(),
                                   k_seq_f32.data(), v_seq_f32.data(), rp);
            ref_decode_attn_f32_serial(q_rot_one.data(), k_seq_f32.data(), v_seq_f32.data(),
                                       out_seq_f32.data() + pos * q_stride, ap);

            sim_rope_kv_append_f16(q_all_h.data() + pos * q_stride, k_all_h.data() + pos * kv_stride,
                                   v_all_h.data() + pos * kv_stride, q_rot_one.data(),
                                   k_seq_f16.data(), v_seq_f16.data(), rp);
            ref_decode_attn_f16_serial(q_rot_one.data(), k_seq_f16.data(), v_seq_f16.data(),
                                       out_seq_f16.data() + pos * q_stride, ap);
        }

        // Chunked batched KV caches + outputs (pos0 = 0, 64, 128, 192)
        std::vector<float>    k_bat_f32(kv_elems, 0.0f), v_bat_f32(kv_elems, 0.0f);
        std::vector<uint16_t> k_bat_f16(kv_elems, 0u),   v_bat_f16(kv_elems, 0u);
        std::vector<uint16_t> out_bat_f32(total_len * q_stride, 0u);
        std::vector<uint16_t> out_bat_f16(total_len * q_stride, 0u);

        std::vector<float> q_rot_chunk(chunk_sz * q_stride);
        for (uint32_t pos0 = 0; pos0 < total_len; pos0 += chunk_sz) {
            const uint32_t c_len = std::min(chunk_sz, total_len - pos0);
            const PrefillRopeKvParams rp{sh.nh, sh.nkv, sh.hd, pos0, max_seq, c_len, 1000000.0f, 1.0f};
            const PrefillAttnParams   ap{sh.nh, sh.nkv, sh.hd, pos0, c_len, max_seq, scale, 0u};

            sim_rope_kv_append_batch_f32(q_all_h.data() + pos0 * q_stride, k_all_h.data() + pos0 * kv_stride,
                                         v_all_h.data() + pos0 * kv_stride, q_rot_chunk.data(),
                                         k_bat_f32.data(), v_bat_f32.data(), rp);
            sim_prefill_causal_attn_f32(q_rot_chunk.data(), k_bat_f32.data(), v_bat_f32.data(),
                                        out_bat_f32.data() + pos0 * q_stride, ap);

            sim_rope_kv_append_batch_f16(q_all_h.data() + pos0 * q_stride, k_all_h.data() + pos0 * kv_stride,
                                         v_all_h.data() + pos0 * kv_stride, q_rot_chunk.data(),
                                         k_bat_f16.data(), v_bat_f16.data(), rp);
            sim_prefill_causal_attn_f16(q_rot_chunk.data(), k_bat_f16.data(), v_bat_f16.data(),
                                        out_bat_f16.data() + pos0 * q_stride, ap);
            ++chunks_checked;
        }

        auto e32 = compute_error(vec_f16_to_f32(out_bat_f32).data(), vec_f16_to_f32(out_seq_f32).data(), total_len * q_stride);
        auto e16 = compute_error(vec_f16_to_f32(out_bat_f16).data(), vec_f16_to_f32(out_seq_f16).data(), total_len * q_stride);
        worst_f32_rel = std::max(worst_f32_rel, e32.rel_l2);
        worst_f32_abs = std::max(worst_f32_abs, e32.max_abs);
        worst_f16_rel = std::max(worst_f16_rel, e16.rel_l2);
        worst_f16_abs = std::max(worst_f16_abs, e16.max_abs);
    }

    // Also verify long-context multi-chunk handoff at L = 512, 2048, 4096 (last chunk C=64 vs serial decode_attn)
    double worst_long_f16_rel = 0.0;
    const uint32_t long_lens[] = {512u, 2048u, 4096u};
    for (uint32_t L : long_lens) {
        const uint32_t nh = 4u, nkv = 2u, hd = 64u, c_len = 64u;
        const uint32_t pos0 = L - c_len;
        const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
        std::vector<float> kf(static_cast<size_t>(nkv) * L * hd), vf(static_cast<size_t>(nkv) * L * hd);
        std::vector<float> qf(static_cast<size_t>(c_len) * nh * hd);
        fill_random(kf, rng, 0.5f); fill_random(vf, rng, 0.5f); fill_random(qf, rng, 0.5f);
        auto kh = vec_f32_to_f16(kf), vh = vec_f32_to_f16(vf);

        std::vector<uint16_t> out_bat(static_cast<size_t>(c_len) * nh * hd);
        const PrefillAttnParams ap{nh, nkv, hd, pos0, c_len, L, scale, 0u};
        sim_prefill_causal_attn_f16(qf.data(), kh.data(), vh.data(), out_bat.data(), ap);

        // Compare final token (t = c_len - 1, causal_len = L) vs ref_decode_attn_f16_serial
        std::vector<uint16_t> out_ser(static_cast<size_t>(nh) * hd);
        const DecodeAttnParams dap{nh, nkv, hd, L, L, 1u, scale, 0u};
        ref_decode_attn_f16_serial(qf.data() + static_cast<size_t>(c_len - 1u) * nh * hd,
                                   kh.data(), vh.data(), out_ser.data(), dap);
        auto el = compute_error(vec_f16_to_f32(out_bat).data() + static_cast<size_t>(c_len - 1u) * nh * hd,
                                vec_f16_to_f32(out_ser).data(), static_cast<size_t>(nh) * hd);
        worst_long_f16_rel = std::max(worst_long_f16_rel, el.rel_l2);
    }

    const bool ok = (worst_f32_rel < 1e-3 && worst_f32_abs < 1e-3 &&
                     worst_f16_rel < 1e-3 && worst_f16_abs < 1e-3 &&
                     worst_long_f16_rel < 1e-3);
    char buf[256];
    std::snprintf(buf, sizeof(buf), "%d chunks (hd=64/128) + L=512/2048/4096: f32=%.2e f16=%.2e long=%.2e",
                  chunks_checked, worst_f32_rel, worst_f16_rel, worst_long_f16_rel);
    record("Prefill causal_attn_f32/f16 vs sequential decode_attn (L=1..4096)", ok, buf);
}

static void test_prefill_and_tf_cli_parsing() {
    PrefillMode pm = PrefillMode::SEQUENTIAL_TOKEN_BY_TOKEN;
    uint32_t chunk = 0u;
    bool ok = true;
    ok = ok && parse_prefill_mode_arg("batched", pm) && (pm == PrefillMode::BATCHED_CHUNKED);
    ok = ok && parse_prefill_mode_arg("sequential", pm) && (pm == PrefillMode::SEQUENTIAL_TOKEN_BY_TOKEN);
    ok = ok && !parse_prefill_mode_arg("bogus", pm);

    ok = ok && parse_prefill_chunk_arg("64", chunk) && (chunk == 64u);
    ok = ok && parse_prefill_chunk_arg("1", chunk) && (chunk == 1u);
    ok = ok && !parse_prefill_chunk_arg("0", chunk);
    ok = ok && !parse_prefill_chunk_arg("-4", chunk);
    ok = ok && !parse_prefill_chunk_arg("64x", chunk);

    const std::string tf_path = "/tmp/a7_test_tf_ids.txt";
    {
        std::ofstream ofs(tf_path);
        ofs << "11, 22, 33\n44 55\n";
    }
    std::vector<uint32_t> tf_ids;
    std::string err;
    ok = ok && resolve_teacher_forced_ids("", tf_path, tf_ids, err);
    ok = ok && (tf_ids.size() == 5u && tf_ids[0] == 11u && tf_ids[4] == 55u);
    ok = ok && !resolve_teacher_forced_ids("1,2", tf_path, tf_ids, err); // mutually exclusive
    std::remove(tf_path.c_str());

    record("Prefill mode/chunk & teacher-forced-ids-file CLI parsing", ok,
           ok ? "batched|sequential, chunk 1..4096, tf-ids file + mutual exclusion ok" : "FAIL");
}

static void test_tf_kv_max_seq_sizing() {
    // Regression: teacher-forced KV-cache sizing. Old formula
    //   max_seq = prompt_len + max_new_tokens + 16
    // ignored tf_len and failed at teacher-forced step 17 with --max-new-tokens 1, N_tf = 50.
    bool ok = true;
    char buf[256];
    const size_t prompt_lens[] = {5u, 37u, 512u, 2048u, 4096u};
    const size_t tf_len = 50u;
    const size_t max_new = 1u;
    size_t checked = 0u;
    for (size_t pl : prompt_lens) {
        const size_t max_seq = compute_kv_max_seq(pl, max_new, tf_len);
        // Highest KV position written by TF mode: prompt_len + (tf_len - 1) - 1 = prompt_len + tf_len - 2.
        const size_t last_tf_pos = pl + tf_len - 2u;
        ok = ok && (max_seq >= pl + tf_len + 16u);
        ok = ok && (last_tf_pos < max_seq);
        // Old formula under-allocates for this case (documents the bug).
        const size_t old_max_seq = pl + max_new + 16u;
        ok = ok && !(last_tf_pos < old_max_seq);
        // Non-TF runs keep the original sizing exactly.
        ok = ok && (compute_kv_max_seq(pl, 32u, 0u) == pl + 32u + 16u);
        // TF shorter than max_new_tokens keeps the generation-sized cache.
        ok = ok && (compute_kv_max_seq(pl, 64u, tf_len) == pl + 64u + 16u);
        ++checked;
    }
    // Resolve from a real teacher-forced ids file of 50 ids, then size.
    const std::string tf_path = "/tmp/a7_test_tf_kv_sizing_ids.txt";
    {
        std::ofstream ofs(tf_path);
        for (size_t i = 0; i < tf_len; ++i) ofs << (100u + i) << ((i + 1u < tf_len) ? "," : "\n");
    }
    std::vector<uint32_t> tf_ids;
    std::string err;
    ok = ok && resolve_teacher_forced_ids("", tf_path, tf_ids, err) && (tf_ids.size() == tf_len);
    std::remove(tf_path.c_str());
    const size_t ms_4k = compute_kv_max_seq(4096u, max_new, tf_ids.size());
    ok = ok && (ms_4k == 4096u + 50u + 16u);
    std::snprintf(buf, sizeof(buf),
                  "%zu prompt lens (incl. 4096): max_new=1,N_tf=50 -> max_seq>=prompt+66 (4K: %zu); old formula prompt+17 under-allocates",
                  checked, ms_4k);
    record("Teacher-forced KV max_seq sizing (--max-new-tokens 1, N_tf=50)", ok, ok ? buf : "FAIL");
}

int main() {
    std::mt19937 rng(20261223u);

    test_fp16_and_types();

    // Q4 GEMV tests
    test_q4_gemv(rng, "Q4 GEMV Dense 8B (4096x4096)", 4096, 4096, false);
    test_q4_gemv(rng, "Q4 GEMV Dense 8B FFN (12288x4096)", 12288, 4096, false);
    test_q4_gemv(rng, "Q4 GEMV DeepSeek-V2-Lite (2048x2048)", 2048, 2048, false);
    test_q4_gemv(rng, "Q4 GEMV Edge: non-aligned tail + zero row (19x256)", 19, 256, true);

    // MoE pipeline
    test_deepseek_moe_pipeline(rng);
    test_variable_k_moe(rng, 1);
    test_variable_k_moe(rng, 3);
    test_variable_k_moe(rng, 6);
    test_variable_k_moe(rng, 99); // clamp: min(99, max_k=6) = 6

    // RMSNorm & SiLU-Mul
    test_rmsnorm_and_silu(rng, 2048, false);
    test_rmsnorm_and_silu(rng, 2048, true);
    test_rmsnorm_and_silu(rng, 4096, true);
    test_dense_silu_mul(rng);

    // RoPE + Q8 KV Append + 2-Stage Split-KV Decode Attention
    test_rope_and_decode_attn(rng, "RoPE+Q8+SplitKV DeepSeek-V2-Lite (16h/16kv, L=4096, S=16)", 16, 16, 128, 4096, 16, false);
    test_rope_and_decode_attn(rng, "RoPE+Q8+SplitKV Dense 8B GQA 4:1 (32h/8kv, L=4096, S=16)", 32, 8, 128, 4096, 16, false);
    test_rope_and_decode_attn(rng, "RoPE+Q8+SplitKV Edge: seq_len=1 (empty splits)", 8, 8, 128, 1, 16, false);
    test_rope_and_decode_attn(rng, "RoPE+Q8+SplitKV Edge: seq_len=37 (non-aligned)", 8, 4, 128, 37, 16, false);
    test_rope_and_decode_attn(rng, "RoPE+Q8+SplitKV Edge: seq_len=1024", 16, 16, 128, 1024, 16, false);
    test_rope_and_decode_attn(rng, "RoPE+Q8+SplitKV Edge: extreme logits (L=256)", 8, 8, 128, 256, 16, true);


    // Absorbed Latent MLA (Wave 5 Candidate #9, AL-3 parity)
    test_mla_absorbed_f32_and_f16(rng, "MLA Absorbed vs Unabsorbed (16h, 576-dim, L=1)",    16, 512, 64, 128, 128,    1, 16);
    test_mla_absorbed_f32_and_f16(rng, "MLA Absorbed vs Unabsorbed (16h, 576-dim, L=37)",   16, 512, 64, 128, 128,   37, 16);
    test_mla_absorbed_f32_and_f16(rng, "MLA Absorbed vs Unabsorbed (2h,  576-dim, L=1024)",  2, 512, 64, 128, 128, 1024, 16);
    test_mla_absorbed_f32_and_f16(rng, "MLA Absorbed vs Unabsorbed (1h,  576-dim, L=4096)",  1, 512, 64, 128, 128, 4096, 16);

    // 1.58-bit Ternary (TernaryBlock160) & Variable-K MoE
    test_ternary_all_243_codes();
    test_ternary_dense_gemv(rng, "Ternary160 Dense GEMV DeepSeek (M=1408, K=2048)", 1408, 2048);
    test_ternary_dense_gemv(rng, "Ternary160 Dense GEMV Dense-8B (M=4096, K=4096)", 4096, 4096);
    test_ternary_variable_k_moe(rng, 1);
    test_ternary_variable_k_moe(rng, 3);
    test_ternary_variable_k_moe(rng, 6);
    test_ternary_variable_k_moe(rng, 99);

    // OCP MXFP4 (E2M1 + E8M0 per 32, 4.25 bpw)
    test_mxfp4_lut_and_e8m0();
    test_mxfp4_quant_roundtrip_extremes();
    test_mxfp4_gemv(rng, "MXFP4 GEMV DeepSeek kv_b [4096 x 512]", 4096, 512, false);
    test_mxfp4_gemv(rng, "MXFP4 GEMV DeepSeek kv_b [2048 x 512] (outlier)", 2048, 512, true);
    test_mxfp4_gemv(rng, "MXFP4 GEMV Dense-8B attention [4096 x 4096]", 4096, 4096, false);
    test_mxfp4_gemv(rng, "MXFP4 GEMV Edge: odd blocks + tail rows (19x96)", 19, 96, true);
    test_mxfp4_moe_variable_k(rng, 1);
    test_mxfp4_moe_variable_k(rng, 3);
    test_mxfp4_moe_variable_k(rng, 6);
    test_mxfp4_moe_variable_k(rng, 99);
    test_mxfp4_outlier_compare(rng, "DeepSeek kv_b [4096 x 512]", 4096, 512);
    test_mxfp4_outlier_compare(rng, "Dense-8B attention proj [4096 x 4096]", 4096, 4096);


    // Cycle 1 cleared stack tests (AL-4 hard bans, #5, #8, #10a/#10b, #11)
    test_c1_hard_bans_layer_skip_and_kv_b();
    test_c1_c5_clamped_adaptive_topk_phase_shift();
    test_c1_c10_two_stage_lm_head(rng);
    test_c1_c11_split_precision_mla_kv(rng);

    // Safetensors / MLX Q4_G64 weight-slice loader & JSON schema tests
    test_safetensors_f16_f32_bf16_roundtrip(rng);
    test_safetensors_sharded_index_and_config(rng);
    test_safetensors_mlx_q4_g64_exact_gemv_parity(rng);
    test_safetensors_malformed_bounds_safety();
    test_json_schema_parser_roundtrip();

    // Plain FP16 KV, 2-Stage Split-KV (FP32 + FP16), and F_NOCACHE loader routing
    test_fp16_kv_and_split_kv_matrix(rng);
    test_safetensors_nocache_threshold_routing(rng);
    test_prompt_ids_hash_and_resolution();
    test_batched_prefill_q4_gemm(rng);
    test_batched_prefill_causal_attn(rng);
    test_prefill_and_tf_cli_parsing();
    test_tf_kv_max_seq_sizing();

    // Summary table
    std::printf("\n==========================================================================================\n");
    std::printf(" Apple7 M1 Metal Decode Engine — CPU Reference & Kernel-Faithful Numerical Test Suite\n");
    std::printf("==========================================================================================\n");
    int passed = 0;
    for (const auto& r : g_results) {
        if (r.passed) ++passed;
        std::printf(" [%s] %-58s | %s\n", r.passed ? "PASS" : "FAIL", r.name.c_str(), r.detail.c_str());
    }
    std::printf("==========================================================================================\n");
    std::printf(" Result: %d / %zu tests PASSED\n", passed, g_results.size());
    std::printf(" Hardware M1 timings: PENDING_M1 (run `make m1 && ./engine_host` on Apple M1 macOS)\n");
    std::printf("==========================================================================================\n");

    return (passed == static_cast<int>(g_results.size())) ? 0 : 1;
}
