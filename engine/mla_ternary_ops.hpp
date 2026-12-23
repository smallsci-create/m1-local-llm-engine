#ifndef APPLE7_MLA_TERNARY_OPS_HPP
#define APPLE7_MLA_TERNARY_OPS_HPP

// CPU Reference & Kernel-Faithful Simulation for:
//   1. Absorbed Latent MLA KV Attention (mla_absorbed_apple7.metal, Wave 5 #9)
//   2. 1.58-bit Ternary GEMV & Variable-K MoE (ternary_gemv_apple7.metal, AL-2)
// Included by cpu_ref_ops.hpp inside namespace a7.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace a7 {

// =============================================================================
// 1. 1.58-bit Ternary (TernaryBlock160: 5 trits/byte base-3 + FP16 scale/160)
// =============================================================================

inline uint32_t ternary_pad_k(uint32_t K) {
    return ((K + A7_TERNARY_GROUP_SIZE - 1u) / A7_TERNARY_GROUP_SIZE) * A7_TERNARY_GROUP_SIZE;
}

inline uint8_t pack_5_trits(int8_t t0, int8_t t1, int8_t t2, int8_t t3, int8_t t4) {
    uint32_t v = static_cast<uint32_t>(t0 + 1)
               + static_cast<uint32_t>(t1 + 1) * 3u
               + static_cast<uint32_t>(t2 + 1) * 9u
               + static_cast<uint32_t>(t3 + 1) * 27u
               + static_cast<uint32_t>(t4 + 1) * 81u;
    return static_cast<uint8_t>(v);
}

// Exact division-free unpack matching ternary_gemv_apple7.metal & AL-2
inline void unpack_5_trits(uint8_t byte_val, int8_t out[5]) {
    uint32_t v = static_cast<uint32_t>(byte_val);
    for (uint32_t i = 0; i < 5u; ++i) {
        uint32_t q = (v * 171u) >> 9; // exact floor(v / 3) for v <= 242
        uint32_t d = v - q * 3u;
        v = q;
        out[i] = static_cast<int8_t>(static_cast<int32_t>(d) - 1);
    }
}

// BitNet b1.58 absmean quantization into TernaryBlock160 rows
inline void quantize_ternary_160_matrix(
    const float* W_f32, uint32_t M, uint32_t K,
    std::vector<TernaryBlock160>& W_out)
{
    const uint32_t K_pad = ternary_pad_k(K);
    const uint32_t nb = K_pad / A7_TERNARY_GROUP_SIZE;
    W_out.resize(static_cast<size_t>(M) * nb);

    for (uint32_t row = 0; row < M; ++row) {
        const float* w_row = W_f32 + static_cast<size_t>(row) * K;
        for (uint32_t b = 0; b < nb; ++b) {
            const uint32_t k0 = b * A7_TERNARY_GROUP_SIZE;
            const uint32_t k1 = std::min(k0 + A7_TERNARY_GROUP_SIZE, K);
            double sum_abs = 0.0;
            for (uint32_t k = k0; k < k1; ++k) {
                sum_abs += std::fabs(w_row[k]);
            }
            const float mean_abs = (k1 > k0) ? static_cast<float>(sum_abs / (k1 - k0)) : 0.0f;
            const uint16_t s16 = f32_to_f16(mean_abs);
            const float s = f16_to_f32(s16);
            const float inv_s = (s > 1e-8f) ? (1.0f / s) : 0.0f;

            TernaryBlock160 blk{};
            blk.scale = s16;
            blk.pad   = 0u;
            for (uint32_t lane = 0; lane < 32u; ++lane) {
                int8_t ts[5] = {0, 0, 0, 0, 0};
                for (uint32_t i = 0; i < 5u; ++i) {
                    const uint32_t idx = k0 + lane * 5u + i;
                    if (idx < K) {
                        float q = std::round(w_row[idx] * inv_s);
                        if (q > 1.0f) q = 1.0f;
                        if (q < -1.0f) q = -1.0f;
                        ts[i] = static_cast<int8_t>(q);
                    }
                }
                blk.qs[lane] = pack_5_trits(ts[0], ts[1], ts[2], ts[3], ts[4]);
            }
            W_out[static_cast<size_t>(row) * nb + b] = blk;
        }
    }
}

inline void dequantize_ternary_160_matrix(
    const TernaryBlock160* W_t, uint32_t M, uint32_t K, float* W_f32)
{
    const uint32_t nb = ternary_pad_k(K) / A7_TERNARY_GROUP_SIZE;
    for (uint32_t row = 0; row < M; ++row) {
        for (uint32_t b = 0; b < nb; ++b) {
            const TernaryBlock160& blk = W_t[static_cast<size_t>(row) * nb + b];
            const float s = f16_to_f32(blk.scale);
            const uint32_t k0 = b * A7_TERNARY_GROUP_SIZE;
            for (uint32_t lane = 0; lane < 32u; ++lane) {
                int8_t ts[5];
                unpack_5_trits(blk.qs[lane], ts);
                for (uint32_t i = 0; i < 5u; ++i) {
                    const uint32_t idx = k0 + lane * 5u + i;
                    if (idx < K) {
                        W_f32[static_cast<size_t>(row) * K + idx] = static_cast<float>(ts[i]) * s;
                    }
                }
            }
        }
    }
}

inline float sim_ternary_dot_row(
    const TernaryBlock160* row_blocks,
    const uint16_t* x_f16,
    uint32_t K,
    uint32_t num_blocks)
{
    float lane_acc[32] = {0.0f};
    for (uint32_t b = 0; b < num_blocks; ++b) {
        const TernaryBlock160& blk = row_blocks[b];
        const float scale = f16_to_f32(blk.scale);
        const uint32_t k_base = b * A7_TERNARY_GROUP_SIZE;
        for (uint32_t lane = 0; lane < 32u; ++lane) {
            uint32_t v = static_cast<uint32_t>(blk.qs[lane]);
            const uint32_t k0 = k_base + lane * 5u;
            float g_acc = 0.0f;
            for (uint32_t i = 0; i < 5u; ++i) {
                uint32_t q = (v * 171u) >> 9;
                uint32_t d = v - q * 3u;
                v = q;
                const uint32_t idx = k0 + i;
                if (idx < K) {
                    const float xv = f16_to_f32(x_f16[idx]);
                    if (d == 2u)      g_acc += xv;
                    else if (d == 0u) g_acc -= xv;
                }
            }
            lane_acc[lane] = std::fma(g_acc, scale, lane_acc[lane]);
        }
    }
    float total = 0.0f;
    for (uint32_t lane = 0; lane < 32u; ++lane) total += lane_acc[lane];
    return total;
}

inline void sim_ternary_160_gemv_f16(
    const TernaryBlock160* W,
    const uint16_t* x_f16,
    uint16_t* y_f16,
    const TernaryGemvParams& p)
{
    for (uint32_t row = 0; row < p.M; ++row) {
        const float s = sim_ternary_dot_row(
            W + static_cast<size_t>(row) * p.num_blocks_per_row,
            x_f16, p.K, p.num_blocks_per_row);
        y_f16[row] = f32_to_f16(s);
    }
}

inline void sim_ternary_160_moe_gemv_id_f16(
    const TernaryBlock160* W_experts,
    const uint16_t* x_f16,
    const uint32_t* expert_ids,
    const float* expert_weights,
    uint16_t* y_f16,
    const TernaryMoeGemvParams& p,
    const uint32_t* active_k_ptr)
{
    const uint32_t ak = std::min(active_k_ptr[0], p.max_k);
    const size_t expert_stride = static_cast<size_t>(p.N) * p.num_blocks_per_row;
    for (uint32_t k_slot = 0; k_slot < ak; ++k_slot) {
        const uint32_t eid = expert_ids[k_slot];
        const uint16_t* x_row = (p.x_is_per_expert != 0u) ? (x_f16 + static_cast<size_t>(k_slot) * p.K) : x_f16;
        for (uint32_t row = 0; row < p.N; ++row) {
            const TernaryBlock160* rb =
                W_experts + static_cast<size_t>(eid) * expert_stride
                          + static_cast<size_t>(row) * p.num_blocks_per_row;
            float s = sim_ternary_dot_row(rb, x_row, p.K, p.num_blocks_per_row);
            if (p.apply_weights != 0u) {
                s *= expert_weights[k_slot];
            }
            y_f16[static_cast<size_t>(k_slot) * p.N + row] = f32_to_f16(s);
        }
    }
}

inline void sim_ternary_160_moe_gate_up_silu_f16(
    const TernaryBlock160* W_gate,
    const TernaryBlock160* W_up,
    const uint16_t* x_f16,
    const uint32_t* expert_ids,
    uint16_t* y_f16,
    const TernaryMoeGemvParams& p,
    const uint32_t* active_k_ptr)
{
    const uint32_t ak = std::min(active_k_ptr[0], p.max_k);
    const size_t expert_stride = static_cast<size_t>(p.N) * p.num_blocks_per_row;
    for (uint32_t k_slot = 0; k_slot < ak; ++k_slot) {
        const uint32_t eid = expert_ids[k_slot];
        for (uint32_t row = 0; row < p.N; ++row) {
            const size_t off = static_cast<size_t>(eid) * expert_stride
                             + static_cast<size_t>(row) * p.num_blocks_per_row;
            const float g = sim_ternary_dot_row(W_gate + off, x_f16, p.K, p.num_blocks_per_row);
            const float u = sim_ternary_dot_row(W_up   + off, x_f16, p.K, p.num_blocks_per_row);
            const float silu_g = g / (1.0f + std::exp(-g));
            y_f16[static_cast<size_t>(k_slot) * p.N + row] = f32_to_f16(silu_g * u);
        }
    }
}

// =============================================================================
// 2. Absorbed Latent MLA KV Attention (Wave 5 #9, matching AL-3 absorbed_mla.py)
// =============================================================================

// Unabsorbed (standard decompressed) MLA reference in FP32:
//   k_nope[h, t] = W_UK[h] * c_KV[t]
//   v[h, t]      = W_UV[h] * c_KV[t]
//   score[h, t]  = (q_nope[h] . k_nope[h, t] + q_rope[h] . k_R[t]) * scale
//   out[h]       = sum_t softmax(score[h, t]) * v[h, t]
inline void ref_mla_unabsorbed_f32(
    const float* q_nope,     // [n_heads, d_nope]
    const float* q_rope,     // [n_heads, d_r]
    const float* c_kv_cache, // [max_seq_len, d_c]
    const float* k_r_cache,  // [max_seq_len, d_r]
    const float* W_UK,       // [n_heads, d_nope, d_c]
    const float* W_UV,       // [n_heads, d_v, d_c]
    float* out,              // [n_heads, d_v]
    const MlaParams& p)
{
    std::vector<float> scores(p.seq_len);
    std::vector<float> k_nope(p.d_nope);
    std::vector<float> v_vec(p.d_v);

    for (uint32_t h = 0; h < p.n_heads; ++h) {
        const float* qn_h  = q_nope + static_cast<size_t>(h) * p.d_nope;
        const float* qr_h  = q_rope + static_cast<size_t>(h) * p.d_r;
        const float* wuk_h = W_UK   + static_cast<size_t>(h) * p.d_nope * p.d_c;
        const float* wuv_h = W_UV   + static_cast<size_t>(h) * p.d_v    * p.d_c;

        float m_max = -std::numeric_limits<float>::infinity();
        for (uint32_t t = 0; t < p.seq_len; ++t) {
            const float* c_t = c_kv_cache + static_cast<size_t>(t) * p.d_c;
            const float* k_t = k_r_cache  + static_cast<size_t>(t) * p.d_r;

            // k_nope = W_UK[h] * c_KV[t]
            float dot = 0.0f;
            for (uint32_t d = 0; d < p.d_nope; ++d) {
                const float* w_row = wuk_h + static_cast<size_t>(d) * p.d_c;
                float kn = 0.0f;
                for (uint32_t r = 0; r < p.d_c; ++r) {
                    kn += w_row[r] * c_t[r];
                }
                dot += qn_h[d] * kn;
            }
            for (uint32_t r = 0; r < p.d_r; ++r) {
                dot += qr_h[r] * k_t[r];
            }
            const float sc = dot * p.scale;
            scores[t] = sc;
            if (sc > m_max) m_max = sc;
        }

        double l_sum = 0.0;
        for (uint32_t t = 0; t < p.seq_len; ++t) {
            scores[t] = std::exp(scores[t] - m_max);
            l_sum += static_cast<double>(scores[t]);
        }
        const float inv_l = (l_sum > 0.0) ? static_cast<float>(1.0 / l_sum) : 0.0f;

        float* out_h = out + static_cast<size_t>(h) * p.d_v;
        std::fill(out_h, out_h + p.d_v, 0.0f);

        for (uint32_t t = 0; t < p.seq_len; ++t) {
            const float w = scores[t] * inv_l;
            const float* c_t = c_kv_cache + static_cast<size_t>(t) * p.d_c;
            for (uint32_t v = 0; v < p.d_v; ++v) {
                const float* w_row = wuv_h + static_cast<size_t>(v) * p.d_c;
                float vv = 0.0f;
                for (uint32_t r = 0; r < p.d_c; ++r) {
                    vv += w_row[r] * c_t[r];
                }
                out_h[v] += w * vv;
            }
        }
    }
}

// Absorbed Latent MLA in pure FP32 (verifies algebraic equivalence max_abs_err <= 1e-5):
//   q_abs[h]    = W_UK[h]^T * q_nope[h]
//   score[h, t] = (q_abs[h] . c_KV[t] + q_rope[h] . k_R[t]) * scale
//   o_latent[h] = sum_t softmax(score[h, t]) * c_KV[t]
//   out[h]      = W_UV[h] * o_latent[h]
inline void ref_mla_absorbed_f32(
    const float* q_nope,     // [n_heads, d_nope]
    const float* q_rope,     // [n_heads, d_r]
    const float* c_kv_cache, // [max_seq_len, d_c]
    const float* k_r_cache,  // [max_seq_len, d_r]
    const float* W_UK,       // [n_heads, d_nope, d_c]
    const float* W_UV,       // [n_heads, d_v, d_c]
    float* out,              // [n_heads, d_v]
    const MlaParams& p)
{
    std::vector<float> q_abs(p.d_c);
    std::vector<float> o_lat(p.d_c);

    for (uint32_t h = 0; h < p.n_heads; ++h) {
        const float* qn_h  = q_nope + static_cast<size_t>(h) * p.d_nope;
        const float* qr_h  = q_rope + static_cast<size_t>(h) * p.d_r;
        const float* wuk_h = W_UK   + static_cast<size_t>(h) * p.d_nope * p.d_c;
        const float* wuv_h = W_UV   + static_cast<size_t>(h) * p.d_v    * p.d_c;

        // 1. q_abs = W_UK[h]^T * q_nope[h]
        for (uint32_t r = 0; r < p.d_c; ++r) {
            float acc = 0.0f;
            for (uint32_t d = 0; d < p.d_nope; ++d) {
                acc += wuk_h[static_cast<size_t>(d) * p.d_c + r] * qn_h[d];
            }
            q_abs[r] = acc;
        }

        // 2. Online softmax attention in 576-dim compressed latent space
        std::fill(o_lat.begin(), o_lat.end(), 0.0f);
        float m_i = -std::numeric_limits<float>::infinity();
        float l_i = 0.0f;
        for (uint32_t t = 0; t < p.seq_len; ++t) {
            const float* c_t = c_kv_cache + static_cast<size_t>(t) * p.d_c;
            const float* k_t = k_r_cache  + static_cast<size_t>(t) * p.d_r;
            float dot = 0.0f;
            for (uint32_t r = 0; r < p.d_c; ++r) dot += q_abs[r] * c_t[r];
            for (uint32_t r = 0; r < p.d_r; ++r) dot += qr_h[r] * k_t[r];
            const float score = dot * p.scale;

            const float m_new = std::max(m_i, score);
            const float alpha = (m_i == -std::numeric_limits<float>::infinity()) ? 0.0f : std::exp(m_i - m_new);
            const float p_w   = std::exp(score - m_new);
            l_i = l_i * alpha + p_w;
            m_i = m_new;
            for (uint32_t r = 0; r < p.d_c; ++r) {
                o_lat[r] = o_lat[r] * alpha + p_w * c_t[r];
            }
        }
        const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        for (uint32_t r = 0; r < p.d_c; ++r) o_lat[r] *= inv_l;

        // 3. out[h] = W_UV[h] * o_latent[h]
        float* out_h = out + static_cast<size_t>(h) * p.d_v;
        for (uint32_t v = 0; v < p.d_v; ++v) {
            const float* w_row = wuv_h + static_cast<size_t>(v) * p.d_c;
            float acc = 0.0f;
            for (uint32_t r = 0; r < p.d_c; ++r) {
                acc += w_row[r] * o_lat[r];
            }
            out_h[v] = acc;
        }
    }
}

// Kernel-faithful 4-stage FP16 Split-KV Absorbed Latent MLA simulation
// (mirrors mla_absorb_q_f16 -> mla_latent_attn_split_f16 -> reduce -> project_v)
inline void sim_mla_absorbed_split_f16(
    const uint16_t* q_nope_f16,     // [n_heads, d_nope]
    const uint16_t* q_rope_f16,     // [n_heads, d_r]
    const uint16_t* c_kv_cache_f16, // [max_seq_len, d_c]
    const uint16_t* k_r_cache_f16,  // [max_seq_len, d_r]
    const uint16_t* W_UK_f16,       // [n_heads, d_nope, d_c]
    const uint16_t* W_UV_f16,       // [n_heads, d_v, d_c]
    uint16_t* out_f16,              // [n_heads, d_v]
    const MlaParams& p)
{
    // Stage 1: mla_absorb_q_f16
    std::vector<uint16_t> q_abs_f16(static_cast<size_t>(p.n_heads) * p.d_c);
    for (uint32_t h = 0; h < p.n_heads; ++h) {
        const uint16_t* qn_h  = q_nope_f16 + static_cast<size_t>(h) * p.d_nope;
        const uint16_t* wuk_h = W_UK_f16   + static_cast<size_t>(h) * p.d_nope * p.d_c;
        for (uint32_t r = 0; r < p.d_c; ++r) {
            float acc = 0.0f;
            for (uint32_t d = 0; d < p.d_nope; ++d) {
                acc = std::fma(f16_to_f32(wuk_h[static_cast<size_t>(d) * p.d_c + r]),
                               f16_to_f32(qn_h[d]), acc);
            }
            q_abs_f16[static_cast<size_t>(h) * p.d_c + r] = f32_to_f16(acc);
        }
    }

    // Stage 2: mla_latent_attn_split_f16
    std::vector<float> partial_m(static_cast<size_t>(p.n_heads) * p.num_splits,
                                 -std::numeric_limits<float>::infinity());
    std::vector<float> partial_l(static_cast<size_t>(p.n_heads) * p.num_splits, 0.0f);
    std::vector<float> partial_o(static_cast<size_t>(p.n_heads) * p.num_splits * p.d_c, 0.0f);

    const uint32_t chunk = (p.seq_len + p.num_splits - 1u) / p.num_splits;
    for (uint32_t h = 0; h < p.n_heads; ++h) {
        const uint16_t* qa_h = q_abs_f16.data() + static_cast<size_t>(h) * p.d_c;
        const uint16_t* qr_h = q_rope_f16       + static_cast<size_t>(h) * p.d_r;
        for (uint32_t s = 0; s < p.num_splits; ++s) {
            const uint32_t t_start = s * chunk;
            const uint32_t t_end   = std::min(t_start + chunk, p.seq_len);
            const size_t slot = static_cast<size_t>(h) * p.num_splits + s;
            if (t_start >= t_end) continue;

            float* po_row = partial_o.data() + slot * p.d_c;
            float m_i = -std::numeric_limits<float>::infinity();
            float l_i = 0.0f;
            for (uint32_t t = t_start; t < t_end; ++t) {
                const uint16_t* c_t = c_kv_cache_f16 + static_cast<size_t>(t) * p.d_c;
                const uint16_t* k_t = k_r_cache_f16  + static_cast<size_t>(t) * p.d_r;
                float dot = 0.0f;
                for (uint32_t r = 0; r < p.d_c; ++r) {
                    dot += f16_to_f32(qa_h[r]) * f16_to_f32(c_t[r]);
                }
                for (uint32_t r = 0; r < p.d_r; ++r) {
                    dot += f16_to_f32(qr_h[r]) * f16_to_f32(k_t[r]);
                }
                const float score = dot * p.scale;
                const float m_new = std::max(m_i, score);
                const float alpha = (m_i == -std::numeric_limits<float>::infinity()) ? 0.0f : std::exp(m_i - m_new);
                const float p_w   = std::exp(score - m_new);
                l_i = l_i * alpha + p_w;
                m_i = m_new;
                for (uint32_t r = 0; r < p.d_c; ++r) {
                    po_row[r] = po_row[r] * alpha + p_w * f16_to_f32(c_t[r]);
                }
            }
            partial_m[slot] = m_i;
            partial_l[slot] = l_i;
        }
    }

    // Stage 3: mla_latent_attn_reduce_f16
    std::vector<uint16_t> o_lat_f16(static_cast<size_t>(p.n_heads) * p.d_c);
    for (uint32_t h = 0; h < p.n_heads; ++h) {
        const size_t base = static_cast<size_t>(h) * p.num_splits;
        float m_global = -std::numeric_limits<float>::infinity();
        for (uint32_t s = 0; s < p.num_splits; ++s) {
            m_global = std::max(m_global, partial_m[base + s]);
        }
        float l_global = 0.0f;
        for (uint32_t s = 0; s < p.num_splits; ++s) {
            if (partial_l[base + s] > 0.0f) {
                l_global += partial_l[base + s] * std::exp(partial_m[base + s] - m_global);
            }
        }
        const float inv_l = (l_global > 0.0f) ? (1.0f / l_global) : 0.0f;
        for (uint32_t r = 0; r < p.d_c; ++r) {
            float acc = 0.0f;
            for (uint32_t s = 0; s < p.num_splits; ++s) {
                if (partial_l[base + s] > 0.0f) {
                    const float w = std::exp(partial_m[base + s] - m_global);
                    acc = std::fma(w, partial_o[(base + s) * p.d_c + r], acc);
                }
            }
            o_lat_f16[static_cast<size_t>(h) * p.d_c + r] = f32_to_f16(acc * inv_l);
        }
    }

    // Stage 4: mla_project_v_f16
    for (uint32_t h = 0; h < p.n_heads; ++h) {
        const uint16_t* ol_h  = o_lat_f16.data() + static_cast<size_t>(h) * p.d_c;
        const uint16_t* wuv_h = W_UV_f16         + static_cast<size_t>(h) * p.d_v * p.d_c;
        for (uint32_t v = 0; v < p.d_v; ++v) {
            const uint16_t* w_row = wuv_h + static_cast<size_t>(v) * p.d_c;
            float acc = 0.0f;
            for (uint32_t r = 0; r < p.d_c; ++r) {
                acc = std::fma(f16_to_f32(w_row[r]), f16_to_f32(ol_h[r]), acc);
            }
            out_f16[static_cast<size_t>(h) * p.d_v + v] = f32_to_f16(acc);
        }
    }
}

} // namespace a7

#endif // APPLE7_MLA_TERNARY_OPS_HPP
