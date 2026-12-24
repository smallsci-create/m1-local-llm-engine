#ifndef APPLE7_CPU_REF_OPS_HPP
#define APPLE7_CPU_REF_OPS_HPP

// Pure C++17 CPU reference & kernel-faithful simulation for Apple7 Metal decode ops.
// Zero macOS/Metal dependencies — compiles cleanly on Linux and macOS.

#include "q4_types.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>
#include <string>
#include <cstdlib>

namespace a7 {

// -----------------------------------------------------------------------------
// Exact IEEE 754 binary16 <-> binary32 conversion (round-to-nearest-even)
// Matches Apple Silicon Metal `half` bit-for-bit for normals, subnormals,
// zeros, infinities, and NaNs.
// -----------------------------------------------------------------------------
inline uint16_t f32_to_f16(float f) {
    uint32_t x = 0;
    std::memcpy(&x, &f, sizeof(x));

    const uint32_t sign = (x >> 16) & 0x8000u;
    const uint32_t abs_x = x & 0x7FFFFFFFu;

    if (abs_x >= 0x47800000u) {
        // Inf or NaN or overflow -> Inf/NaN
        if (abs_x > 0x7F800000u) {
            return static_cast<uint16_t>(sign | 0x7E00u | ((abs_x >> 13) & 0x01FFu));
        }
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    if (abs_x < 0x38800000u) {
        // Subnormal or zero in f16
        if (abs_x < 0x33000000u) {
            return static_cast<uint16_t>(sign);
        }
        const uint32_t shift = 113u - (abs_x >> 23);
        const uint32_t mant = (abs_x & 0x007FFFFFu) | 0x00800000u;
        const uint32_t half_bit = 1u << (shift + 12u);
        const uint32_t mask = (half_bit << 1u) - 1u;
        const uint32_t rem = mant & mask;
        uint32_t res = mant >> (shift + 13u);
        if (rem > half_bit || (rem == half_bit && (res & 1u))) {
            res += 1u;
        }
        return static_cast<uint16_t>(sign | res);
    }

    // Normal f16
    const uint32_t exp = (abs_x >> 23) - 112u;
    const uint32_t mant = abs_x & 0x007FFFFFu;
    const uint32_t rem = mant & 0x1FFFu;
    uint32_t res = (exp << 10) | (mant >> 13);
    if (rem > 0x1000u || (rem == 0x1000u && (res & 1u))) {
        res += 1u;
    }
    return static_cast<uint16_t>(sign | res);
}

inline float f16_to_f32(uint16_t h) {
    const uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;

    uint32_t x = 0;
    if (exp == 0u) {
        if (mant == 0u) {
            x = sign;
        } else {
            // Subnormal
            uint32_t m = mant;
            uint32_t e = 127u - 14u;
            while ((m & 0x0400u) == 0u) {
                m <<= 1;
                --e;
            }
            m &= 0x03FFu;
            x = sign | (e << 23) | (m << 13);
        }
    } else if (exp == 31u) {
        x = sign | 0x7F800000u | (mant << 13);
    } else {
        x = sign | ((exp + 112u) << 23) | (mant << 13);
    }

    float f = 0.0f;
    std::memcpy(&f, &x, sizeof(f));
    return f;
}

inline std::vector<uint16_t> vec_f32_to_f16(const std::vector<float>& v) {
    std::vector<uint16_t> out(v.size());
    for (size_t i = 0; i < v.size(); ++i) {
        out[i] = f32_to_f16(v[i]);
    }
    return out;
}

inline std::vector<float> vec_f16_to_f32(const std::vector<uint16_t>& v) {
    std::vector<float> out(v.size());
    for (size_t i = 0; i < v.size(); ++i) {
        out[i] = f16_to_f32(v[i]);
    }
    return out;
}

// -----------------------------------------------------------------------------
// Quantizers & Dequantizers
// -----------------------------------------------------------------------------

// Quantizes FP32 weight matrix [rows, cols] (cols multiple of 64) into Q4G64Block.
inline void quantize_q4_g64(const float* src, size_t n_elems, Q4G64Block* dst) {
    const size_t n_blocks = n_elems / A7_Q4_GROUP_SIZE;
    for (size_t b = 0; b < n_blocks; ++b) {
        const float* g = src + b * A7_Q4_GROUP_SIZE;
        float vmin = g[0];
        float vmax = g[0];
        for (uint32_t i = 1; i < A7_Q4_GROUP_SIZE; ++i) {
            if (g[i] < vmin) vmin = g[i];
            if (g[i] > vmax) vmax = g[i];
        }
        const float range = vmax - vmin;
        const float scale_f = (range > 0.0f) ? (range / 15.0f) : 0.0f;
        const uint16_t scale_h = f32_to_f16(scale_f);
        const uint16_t bias_h  = f32_to_f16(vmin);
        const float scale_q = f16_to_f32(scale_h);
        const float bias_q  = f16_to_f32(bias_h);
        const float inv_scale = (scale_q > 0.0f) ? (1.0f / scale_q) : 0.0f;

        Q4G64Block& blk = dst[b];
        blk.scale = scale_h;
        blk.bias  = bias_h;
        for (uint32_t j = 0; j < 32; ++j) {
            int q0 = static_cast<int>(std::nearbyint((g[2 * j]     - bias_q) * inv_scale));
            int q1 = static_cast<int>(std::nearbyint((g[2 * j + 1] - bias_q) * inv_scale));
            q0 = std::max(0, std::min(15, q0));
            q1 = std::max(0, std::min(15, q1));
            blk.qs[j] = static_cast<uint8_t>((q0 & 0x0F) | ((q1 & 0x0F) << 4));
        }
    }
}

inline void dequantize_q4_g64(const Q4G64Block* src, size_t n_blocks, float* dst) {
    for (size_t b = 0; b < n_blocks; ++b) {
        const float scale = f16_to_f32(src[b].scale);
        const float bias  = f16_to_f32(src[b].bias);
        float* out = dst + b * A7_Q4_GROUP_SIZE;
        for (uint32_t j = 0; j < 32; ++j) {
            const uint8_t p = src[b].qs[j];
            out[2 * j]     = static_cast<float>(p & 0x0Fu) * scale + bias;
            out[2 * j + 1] = static_cast<float>(p >> 4u)   * scale + bias;
        }
    }
}

inline void quantize_q8_g32(const float* src, size_t n_elems, Q8G32Block* dst) {
    const size_t n_blocks = n_elems / A7_Q8_GROUP_SIZE;
    for (size_t b = 0; b < n_blocks; ++b) {
        const float* g = src + b * A7_Q8_GROUP_SIZE;
        float max_abs = 0.0f;
        for (uint32_t i = 0; i < A7_Q8_GROUP_SIZE; ++i) {
            max_abs = std::max(max_abs, std::fabs(g[i]));
        }
        const float scale = (max_abs > 0.0f) ? (max_abs / 127.0f) : 0.0f;
        const float inv   = (max_abs > 0.0f) ? (127.0f / max_abs) : 0.0f;
        dst[b].scale = f32_to_f16(scale);
        dst[b].pad   = 0u;
        for (uint32_t i = 0; i < A7_Q8_GROUP_SIZE; ++i) {
            int q = static_cast<int>(std::nearbyint(g[i] * inv));
            q = std::max(-127, std::min(127, q));
            dst[b].qs[i] = static_cast<int8_t>(q);
        }
    }
}

// -----------------------------------------------------------------------------
// Kernel-Faithful CPU Simulations & FP32 Ground-Truth References
// -----------------------------------------------------------------------------

// Naive FP32 dequant GEMV reference over Q4G64Block weights
inline void ref_q4_g64_gemv_naive(
    const Q4G64Block* W, const uint16_t* x_f16, float* y_out,
    uint32_t M, uint32_t K
) {
    const uint32_t nb = K / A7_Q4_GROUP_SIZE;
    for (uint32_t r = 0; r < M; ++r) {
        double acc = 0.0;
        const Q4G64Block* row = W + static_cast<size_t>(r) * nb;
        for (uint32_t b = 0; b < nb; ++b) {
            const double scale = static_cast<double>(f16_to_f32(row[b].scale));
            const double bias  = static_cast<double>(f16_to_f32(row[b].bias));
            const uint32_t k_base = b * A7_Q4_GROUP_SIZE;
            for (uint32_t j = 0; j < 32; ++j) {
                const uint8_t p = row[b].qs[j];
                const double w0 = static_cast<double>(p & 0x0Fu) * scale + bias;
                const double w1 = static_cast<double>(p >> 4u)   * scale + bias;
                acc += w0 * static_cast<double>(f16_to_f32(x_f16[k_base + 2 * j]));
                acc += w1 * static_cast<double>(f16_to_f32(x_f16[k_base + 2 * j + 1]));
            }
        }
        y_out[r] = static_cast<float>(acc);
    }
}

// Kernel-faithful factored Q4 GEMV (matches q4_g64_gemv_f16 lane-by-lane math)
inline void sim_q4_g64_gemv_f16(
    const Q4G64Block* W, const uint16_t* x_f16, uint16_t* y_f16,
    uint32_t M, uint32_t K
) {
    const uint32_t nb = K / A7_Q4_GROUP_SIZE;
    for (uint32_t r = 0; r < M; ++r) {
        const Q4G64Block* row = W + static_cast<size_t>(r) * nb;
        float lane_acc[32] = {0.0f};
        for (uint32_t b = 0; b < nb; ++b) {
            const float scale = f16_to_f32(row[b].scale);
            const float bias  = f16_to_f32(row[b].bias);
            const uint32_t k_base = b * A7_Q4_GROUP_SIZE;
            for (uint32_t lane = 0; lane < 32; ++lane) {
                const float x0 = f16_to_f32(x_f16[k_base + 2 * lane]);
                const float x1 = f16_to_f32(x_f16[k_base + 2 * lane + 1]);
                const float sum_x = x0 + x1;
                const uint8_t p = row[b].qs[lane];
                const float q0 = static_cast<float>(p & 0x0Fu);
                const float q1 = static_cast<float>(p >> 4u);
                const float dot_q = std::fma(q0, x0, q1 * x1);
                lane_acc[lane] = std::fma(scale, dot_q, std::fma(bias, sum_x, lane_acc[lane]));
            }
        }
        float total = 0.0f;
        for (uint32_t lane = 0; lane < 32; ++lane) {
            total += lane_acc[lane];
        }
        y_f16[r] = f32_to_f16(total);
    }
}

// Kernel-faithful MoE MUL_MAT_ID (matches q4_g64_moe_gemv_id_f16)
inline void sim_q4_g64_moe_gemv_id_f16(
    const Q4G64Block* W_experts, const uint16_t* x_f16,
    const uint32_t* expert_ids, const float* expert_weights,
    uint16_t* y_f16, const MoeGemvParams& p, const uint32_t* active_k_ptr
) {
    // Variable-K: slots k >= active_k early-exit without reading expert_ids/x/weights
    // (mirrors the GPU threadgroup early return).
    const uint32_t active_k = std::min(active_k_ptr[0], p.max_k);
    const size_t expert_stride = static_cast<size_t>(p.N) * p.num_blocks_per_row;
    std::vector<uint16_t> tmp(p.N);
    for (uint32_t k = 0; k < active_k; ++k) {
        const Q4G64Block* W_e = W_experts + static_cast<size_t>(expert_ids[k]) * expert_stride;
        const uint16_t* x_slot = x_f16 + (p.x_is_per_expert ? static_cast<size_t>(k) * p.K : 0u);
        sim_q4_g64_gemv_f16(W_e, x_slot, tmp.data(), p.N, p.K);
        const float w_s = (p.apply_weights != 0u) ? expert_weights[k] : 1.0f;
        uint16_t* y_slot = y_f16 + static_cast<size_t>(k) * p.N;
        for (uint32_t r = 0; r < p.N; ++r) {
            y_slot[r] = (p.apply_weights != 0u) ? f32_to_f16(f16_to_f32(tmp[r]) * w_s) : tmp[r];
        }
    }
}

// Kernel-faithful fused MoE gate + up + SiLU-mul (matches q4_g64_moe_gate_up_silu_f16)
inline void sim_q4_g64_moe_gate_up_silu_f16(
    const Q4G64Block* W_gate, const Q4G64Block* W_up,
    const uint16_t* x_f16, const uint32_t* expert_ids,
    uint16_t* out_f16, const MoeGemvParams& p, const uint32_t* active_k_ptr
) {
    const uint32_t active_k = std::min(active_k_ptr[0], p.max_k);
    const size_t expert_stride = static_cast<size_t>(p.N) * p.num_blocks_per_row;
    for (uint32_t k = 0; k < active_k; ++k) {
        const Q4G64Block* Wg = W_gate + static_cast<size_t>(expert_ids[k]) * expert_stride;
        const Q4G64Block* Wu = W_up   + static_cast<size_t>(expert_ids[k]) * expert_stride;
        const uint16_t* x_slot = x_f16 + (p.x_is_per_expert ? static_cast<size_t>(k) * p.K : 0u);
        uint16_t* o_slot = out_f16 + static_cast<size_t>(k) * p.N;

        for (uint32_t r = 0; r < p.N; ++r) {
            const Q4G64Block* rg = Wg + static_cast<size_t>(r) * p.num_blocks_per_row;
            const Q4G64Block* ru = Wu + static_cast<size_t>(r) * p.num_blocks_per_row;
            float lg[32] = {0.0f}, lu[32] = {0.0f};
            for (uint32_t b = 0; b < p.num_blocks_per_row; ++b) {
                const float sg = f16_to_f32(rg[b].scale), bg = f16_to_f32(rg[b].bias);
                const float su = f16_to_f32(ru[b].scale), bu = f16_to_f32(ru[b].bias);
                const uint32_t kb = b * A7_Q4_GROUP_SIZE;
                for (uint32_t lane = 0; lane < 32; ++lane) {
                    const float x0 = f16_to_f32(x_slot[kb + 2 * lane]);
                    const float x1 = f16_to_f32(x_slot[kb + 2 * lane + 1]);
                    const float sx = x0 + x1;
                    const uint8_t pg = rg[b].qs[lane];
                    const float dg = std::fma(static_cast<float>(pg & 0x0Fu), x0, static_cast<float>(pg >> 4u) * x1);
                    lg[lane] = std::fma(sg, dg, std::fma(bg, sx, lg[lane]));
                    const uint8_t pu = ru[b].qs[lane];
                    const float du = std::fma(static_cast<float>(pu & 0x0Fu), x0, static_cast<float>(pu >> 4u) * x1);
                    lu[lane] = std::fma(su, du, std::fma(bu, sx, lu[lane]));
                }
            }
            float g = 0.0f, u = 0.0f;
            for (uint32_t lane = 0; lane < 32; ++lane) { g += lg[lane]; u += lu[lane]; }
            const float silu_g = g / (1.0f + std::exp(-g));
            o_slot[r] = f32_to_f16(silu_g * u);
        }
    }
}

// Kernel-faithful RMSNorm + optional residual
inline void sim_rmsnorm_f16_f32(
    uint16_t* x, const uint16_t* residual, const uint16_t* weight,
    uint16_t* out, const RmsNormParams& p
) {
    std::vector<float> v_buf(p.dim);
    float sum_sq = 0.0f;
    for (uint32_t i = 0; i < p.dim; ++i) {
        float v = f16_to_f32(x[i]);
        if (p.has_residual != 0u) {
            v += f16_to_f32(residual[i]);
            x[i] = f32_to_f16(v);
        }
        v_buf[i] = v;
        sum_sq = std::fma(v, v, sum_sq);
    }
    const float inv_rms = 1.0f / std::sqrt(sum_sq / static_cast<float>(p.dim) + p.eps);
    for (uint32_t i = 0; i < p.dim; ++i) {
        out[i] = f32_to_f16(v_buf[i] * inv_rms * f16_to_f32(weight[i]));
    }
}

// Kernel-faithful SiLU-mul
inline void sim_silu_mul_f16(const uint16_t* gate, const uint16_t* up, uint16_t* out, uint32_t n) {
    for (uint32_t i = 0; i < n; ++i) {
        const float g = f16_to_f32(gate[i]);
        const float u = f16_to_f32(up[i]);
        out[i] = f32_to_f16((g / (1.0f + std::exp(-g))) * u);
    }
}

// Kernel-faithful MoE weighted reduce (+ optional shared expert)
inline void sim_moe_weighted_reduce_f16(
    const uint16_t* expert_out, const float* expert_weights,
    const uint16_t* shared_out, uint16_t* out, const MoeReduceParams& p,
    const uint32_t* active_k_ptr
) {
    const uint32_t active_k = std::min(active_k_ptr[0], p.max_k);
    for (uint32_t i = 0; i < p.dim; ++i) {
        float acc = (p.has_shared != 0u) ? f16_to_f32(shared_out[i]) : 0.0f;
        for (uint32_t k = 0; k < active_k; ++k) {
            acc = std::fma(expert_weights[k], f16_to_f32(expert_out[static_cast<size_t>(k) * p.dim + i]), acc);
        }
        out[i] = f32_to_f16(acc);
    }
}

// Kernel-faithful NeoX RoPE + Q8G32Block KV append
inline void sim_rope_kv_quant_append_q8(
    uint16_t* q_inout, const uint16_t* k_in, const uint16_t* v_in,
    Q8G32Block* k_cache, Q8G32Block* v_cache, const RopeKvParams& p
) {
    const uint32_t half_d = p.head_dim >> 1u;
    std::vector<float> cos_t(half_d), sin_t(half_d);
    for (uint32_t i = 0; i < half_d; ++i) {
        const float inv_freq = 1.0f / std::pow(p.rope_theta, static_cast<float>(2u * i) / static_cast<float>(p.head_dim));
        const float angle = (static_cast<float>(p.pos) * p.rope_scale) * inv_freq;
        cos_t[i] = std::cos(angle);
        sin_t[i] = std::sin(angle);
    }

    // Q RoPE in-place
    for (uint32_t h = 0; h < p.n_heads; ++h) {
        uint16_t* q_h = q_inout + static_cast<size_t>(h) * p.head_dim;
        for (uint32_t i = 0; i < half_d; ++i) {
            const float x0 = f16_to_f32(q_h[i]);
            const float x1 = f16_to_f32(q_h[i + half_d]);
            q_h[i]          = f32_to_f16(x0 * cos_t[i] - x1 * sin_t[i]);
            q_h[i + half_d] = f32_to_f16(x0 * sin_t[i] + x1 * cos_t[i]);
        }
    }

    // K RoPE + Q8 quantize & append for K and V
    const uint32_t blocks_per_head = p.head_dim / A7_Q8_GROUP_SIZE;
    std::vector<float> k_rot(p.head_dim), v_f(p.head_dim);
    for (uint32_t kv_h = 0; kv_h < p.n_kv_heads; ++kv_h) {
        const uint16_t* k_h = k_in + static_cast<size_t>(kv_h) * p.head_dim;
        const uint16_t* v_h = v_in + static_cast<size_t>(kv_h) * p.head_dim;
        for (uint32_t i = 0; i < half_d; ++i) {
            const float x0 = f16_to_f32(k_h[i]);
            const float x1 = f16_to_f32(k_h[i + half_d]);
            k_rot[i]          = x0 * cos_t[i] - x1 * sin_t[i];
            k_rot[i + half_d] = x0 * sin_t[i] + x1 * cos_t[i];
        }
        for (uint32_t i = 0; i < p.head_dim; ++i) {
            v_f[i] = f16_to_f32(v_h[i]);
        }
        const size_t slot_base = (static_cast<size_t>(kv_h) * p.max_seq_len + p.pos) * blocks_per_head;
        quantize_q8_g32(k_rot.data(), p.head_dim, k_cache + slot_base);
        quantize_q8_g32(v_f.data(),   p.head_dim, v_cache + slot_base);
    }
}

// Exact single-pass FP32 reference decode attention over Q8G32Block KV cache
inline void ref_decode_attn_q8_exact(
    const uint16_t* q_f16, const Q8G32Block* k_cache, const Q8G32Block* v_cache,
    float* out_f32, const DecodeAttnParams& p
) {
    const uint32_t num_blocks = p.head_dim / A7_Q8_GROUP_SIZE;
    const uint32_t gqa_ratio = p.n_heads / p.n_kv_heads;
    std::vector<float> scores(p.seq_len);

    for (uint32_t h = 0; h < p.n_heads; ++h) {
        const uint32_t kv_h = h / gqa_ratio;
        const uint16_t* q_h = q_f16 + static_cast<size_t>(h) * p.head_dim;
        const size_t kv_head_base = static_cast<size_t>(kv_h) * p.max_seq_len * num_blocks;

        float max_s = -std::numeric_limits<float>::infinity();
        for (uint32_t pos = 0; pos < p.seq_len; ++pos) {
            const size_t blk_base = kv_head_base + static_cast<size_t>(pos) * num_blocks;
            double dot = 0.0;
            for (uint32_t g = 0; g < num_blocks; ++g) {
                const Q8G32Block& kb = k_cache[blk_base + g];
                const double sc = static_cast<double>(f16_to_f32(kb.scale));
                for (uint32_t i = 0; i < A7_Q8_GROUP_SIZE; ++i) {
                    const double qv = static_cast<double>(f16_to_f32(q_h[g * 32 + i]));
                    const double kv = static_cast<double>(kb.qs[i]) * sc;
                    dot += qv * kv;
                }
            }
            const float s = static_cast<float>(dot * static_cast<double>(p.scale));
            scores[pos] = s;
            if (s > max_s) max_s = s;
        }

        double denom = 0.0;
        for (uint32_t pos = 0; pos < p.seq_len; ++pos) {
            scores[pos] = std::exp(scores[pos] - max_s);
            denom += static_cast<double>(scores[pos]);
        }

        float* o_h = out_f32 + static_cast<size_t>(h) * p.head_dim;
        std::vector<double> acc(p.head_dim, 0.0);
        for (uint32_t pos = 0; pos < p.seq_len; ++pos) {
            const double w = static_cast<double>(scores[pos]) / denom;
            const size_t blk_base = kv_head_base + static_cast<size_t>(pos) * num_blocks;
            for (uint32_t g = 0; g < num_blocks; ++g) {
                const Q8G32Block& vb = v_cache[blk_base + g];
                const double sc = static_cast<double>(f16_to_f32(vb.scale));
                for (uint32_t i = 0; i < A7_Q8_GROUP_SIZE; ++i) {
                    acc[g * 32 + i] += w * (static_cast<double>(vb.qs[i]) * sc);
                }
            }
        }
        for (uint32_t d = 0; d < p.head_dim; ++d) {
            o_h[d] = static_cast<float>(acc[d]);
        }
    }
}

// Kernel-faithful 2-stage Flash-Decoding Split-KV simulation
// (matches decode_attn_q8_split + decode_attn_reduce)
inline void sim_decode_attn_q8_split_reduce(
    const uint16_t* q_f16, const Q8G32Block* k_cache, const Q8G32Block* v_cache,
    uint16_t* out_f16, const DecodeAttnParams& p
) {
    const uint32_t num_blocks = p.head_dim / A7_Q8_GROUP_SIZE;
    const uint32_t gqa_ratio = p.n_heads / p.n_kv_heads;
    const uint32_t chunk = (p.seq_len + p.num_splits - 1u) / p.num_splits;

    const size_t total_slots = static_cast<size_t>(p.n_heads) * p.num_splits;
    std::vector<float> partial_m(total_slots, -std::numeric_limits<float>::infinity());
    std::vector<float> partial_l(total_slots, 0.0f);
    std::vector<float> partial_out(total_slots * p.head_dim, 0.0f);

    // Stage 1: decode_attn_q8_split
    for (uint32_t h = 0; h < p.n_heads; ++h) {
        const uint32_t kv_h = h / gqa_ratio;
        const size_t kv_head_base = static_cast<size_t>(kv_h) * p.max_seq_len * num_blocks;
        std::vector<float> q_scaled(p.head_dim);
        for (uint32_t d = 0; d < p.head_dim; ++d) {
            q_scaled[d] = f16_to_f32(q_f16[static_cast<size_t>(h) * p.head_dim + d]) * p.scale;
        }

        for (uint32_t split = 0; split < p.num_splits; ++split) {
            const uint32_t pos_start = split * chunk;
            const uint32_t pos_end = std::min(pos_start + chunk, p.seq_len);
            const size_t slot = static_cast<size_t>(h) * p.num_splits + split;
            if (pos_start >= pos_end) {
                continue;
            }

            float sg_m[4] = {
                -std::numeric_limits<float>::infinity(),
                -std::numeric_limits<float>::infinity(),
                -std::numeric_limits<float>::infinity(),
                -std::numeric_limits<float>::infinity()
            };
            float sg_l[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            std::vector<float> sg_acc(4 * p.head_dim, 0.0f);

            for (uint32_t sg = 0; sg < 4; ++sg) {
                for (uint32_t pos = pos_start + sg; pos < pos_end; pos += 4u) {
                    const size_t blk_base = kv_head_base + static_cast<size_t>(pos) * num_blocks;
                    float dot = 0.0f;
                    for (uint32_t g = 0; g < num_blocks; ++g) {
                        const Q8G32Block& kb = k_cache[blk_base + g];
                        const float sc = f16_to_f32(kb.scale);
                        for (uint32_t l = 0; l < 32; ++l) {
                            dot = std::fma(q_scaled[g * 32 + l], static_cast<float>(kb.qs[l]) * sc, dot);
                        }
                    }
                    const float new_m = std::max(sg_m[sg], dot);
                    const float alpha = std::isinf(sg_m[sg]) ? 0.0f : std::exp(sg_m[sg] - new_m);
                    const float pr = std::exp(dot - new_m);
                    sg_l[sg] = std::fma(sg_l[sg], alpha, pr);
                    sg_m[sg] = new_m;

                    for (uint32_t g = 0; g < num_blocks; ++g) {
                        const Q8G32Block& vb = v_cache[blk_base + g];
                        const float sc = f16_to_f32(vb.scale);
                        for (uint32_t l = 0; l < 32; ++l) {
                            float& a = sg_acc[sg * p.head_dim + g * 32 + l];
                            a = std::fma(pr, static_cast<float>(vb.qs[l]) * sc, a * alpha);
                        }
                    }
                }
            }

            // Merge 4 simdgroups
            float m_split = -std::numeric_limits<float>::infinity();
            for (uint32_t s = 0; s < 4; ++s) m_split = std::max(m_split, sg_m[s]);
            float w_s[4], l_split = 0.0f;
            for (uint32_t s = 0; s < 4; ++s) {
                w_s[s] = (sg_l[s] > 0.0f) ? std::exp(sg_m[s] - m_split) : 0.0f;
                l_split += sg_l[s] * w_s[s];
            }
            partial_m[slot] = m_split;
            partial_l[slot] = l_split;
            float* p_out = partial_out.data() + slot * p.head_dim;
            for (uint32_t d = 0; d < p.head_dim; ++d) {
                float merged = 0.0f;
                for (uint32_t s = 0; s < 4; ++s) {
                    merged = std::fma(w_s[s], sg_acc[s * p.head_dim + d], merged);
                }
                p_out[d] = merged;
            }
        }
    }

    // Stage 2: decode_attn_reduce
    for (uint32_t h = 0; h < p.n_heads; ++h) {
        const size_t base = static_cast<size_t>(h) * p.num_splits;
        float m_global = -std::numeric_limits<float>::infinity();
        for (uint32_t s = 0; s < p.num_splits; ++s) {
            m_global = std::max(m_global, partial_m[base + s]);
        }
        for (uint32_t d = 0; d < p.head_dim; ++d) {
            float l_global = 0.0f;
            float acc = 0.0f;
            for (uint32_t s = 0; s < p.num_splits; ++s) {
                const float l_s = partial_l[base + s];
                if (l_s > 0.0f) {
                    const float w = std::exp(partial_m[base + s] - m_global);
                    l_global = std::fma(l_s, w, l_global);
                    acc = std::fma(w, partial_out[(base + s) * p.head_dim + d], acc);
                }
            }
            const float val = (l_global > 0.0f) ? (acc / l_global) : 0.0f;
            out_f16[static_cast<size_t>(h) * p.head_dim + d] = f32_to_f16(val);
        }
    }
}


// -----------------------------------------------------------------------------
// Split-KV Partition Resolver & FP32 / Plain-FP16 KV Decode Attention
// -----------------------------------------------------------------------------
// split_kv_cfg:
//   0 or 1  -> serial (1 split, no Stage 2 reduce)
//   -1      -> auto: seq_len < 256 ? 1 : clamp(ceil(seq_len / 128), 2, A7_ATTN_MAX_SPLITS)
//   > 1     -> explicit N splits, clamped to A7_ATTN_MAX_SPLITS
inline uint32_t resolve_split_kv_count(int32_t split_kv_cfg, uint32_t seq_len) {
    if (split_kv_cfg == 0 || split_kv_cfg == 1) {
        return 1u;
    }
    if (split_kv_cfg < 0) {
        if (seq_len < 256u) {
            return 1u;
        }
        const uint32_t s = (seq_len + 127u) / 128u;
        return std::max(2u, std::min(s, static_cast<uint32_t>(A7_ATTN_MAX_SPLITS)));
    }
    return std::max(1u, std::min(static_cast<uint32_t>(split_kv_cfg), static_cast<uint32_t>(A7_ATTN_MAX_SPLITS)));
}

inline bool parse_split_kv_arg(const std::string& s, int32_t& out) {
    if (s == "auto") {
        out = -1;
        return true;
    }
    char* endp = nullptr;
    const long v = std::strtol(s.c_str(), &endp, 10);
    if (!endp || *endp != '\0' || v < 0 || v > static_cast<long>(A7_ATTN_MAX_SPLITS)) {
        return false;
    }
    out = static_cast<int32_t>(v);
    return true;
}

inline void sim_rope_kv_append_f32(
    const uint16_t* q_in, const uint16_t* k_in, const uint16_t* v_in,
    float* q_rot_f32, float* k_cache_f32, float* v_cache_f32,
    const RopeKvParams& p
) {
    const uint32_t hd = p.head_dim;
    const uint32_t half_d = hd >> 1u;
    std::vector<float> cos_t(half_d), sin_t(half_d);
    for (uint32_t i = 0; i < half_d; ++i) {
        const float freq = 1.0f / std::pow(p.rope_theta, static_cast<float>(2u * i) / static_cast<float>(hd));
        const float ang = static_cast<float>(p.pos) * p.rope_scale * freq;
        cos_t[i] = std::cos(ang);
        sin_t[i] = std::sin(ang);
    }
    for (uint32_t h = 0; h < p.n_heads; ++h) {
        const uint16_t* qh = q_in + static_cast<size_t>(h) * hd;
        float* qo = q_rot_f32 + static_cast<size_t>(h) * hd;
        for (uint32_t i = 0; i < half_d; ++i) {
            const float x0 = f16_to_f32(qh[i]);
            const float x1 = f16_to_f32(qh[i + half_d]);
            qo[i]          = std::fma(x0, cos_t[i], -x1 * sin_t[i]);
            qo[i + half_d] = std::fma(x0, sin_t[i],  x1 * cos_t[i]);
        }
    }
    for (uint32_t kh = 0; kh < p.n_kv_heads; ++kh) {
        const uint16_t* kh_in = k_in + static_cast<size_t>(kh) * hd;
        const uint16_t* vh_in = v_in + static_cast<size_t>(kh) * hd;
        const size_t base = (static_cast<size_t>(kh) * p.max_seq_len + p.pos) * hd;
        for (uint32_t i = 0; i < half_d; ++i) {
            const float x0 = f16_to_f32(kh_in[i]);
            const float x1 = f16_to_f32(kh_in[i + half_d]);
            k_cache_f32[base + i]          = std::fma(x0, cos_t[i], -x1 * sin_t[i]);
            k_cache_f32[base + i + half_d] = std::fma(x0, sin_t[i],  x1 * cos_t[i]);
        }
        for (uint32_t i = 0; i < hd; ++i) {
            v_cache_f32[base + i] = f16_to_f32(vh_in[i]);
        }
    }
}

inline void sim_rope_kv_append_f16(
    const uint16_t* q_in, const uint16_t* k_in, const uint16_t* v_in,
    float* q_rot_f32, uint16_t* k_cache_f16, uint16_t* v_cache_f16,
    const RopeKvParams& p
) {
    const uint32_t hd = p.head_dim;
    const uint32_t half_d = hd >> 1u;
    std::vector<float> cos_t(half_d), sin_t(half_d);
    for (uint32_t i = 0; i < half_d; ++i) {
        const float freq = 1.0f / std::pow(p.rope_theta, static_cast<float>(2u * i) / static_cast<float>(hd));
        const float ang = static_cast<float>(p.pos) * p.rope_scale * freq;
        cos_t[i] = std::cos(ang);
        sin_t[i] = std::sin(ang);
    }
    for (uint32_t h = 0; h < p.n_heads; ++h) {
        const uint16_t* qh = q_in + static_cast<size_t>(h) * hd;
        float* qo = q_rot_f32 + static_cast<size_t>(h) * hd;
        for (uint32_t i = 0; i < half_d; ++i) {
            const float x0 = f16_to_f32(qh[i]);
            const float x1 = f16_to_f32(qh[i + half_d]);
            qo[i]          = std::fma(x0, cos_t[i], -x1 * sin_t[i]);
            qo[i + half_d] = std::fma(x0, sin_t[i],  x1 * cos_t[i]);
        }
    }
    for (uint32_t kh = 0; kh < p.n_kv_heads; ++kh) {
        const uint16_t* kh_in = k_in + static_cast<size_t>(kh) * hd;
        const uint16_t* vh_in = v_in + static_cast<size_t>(kh) * hd;
        const size_t base = (static_cast<size_t>(kh) * p.max_seq_len + p.pos) * hd;
        for (uint32_t i = 0; i < half_d; ++i) {
            const float x0 = f16_to_f32(kh_in[i]);
            const float x1 = f16_to_f32(kh_in[i + half_d]);
            k_cache_f16[base + i]          = f32_to_f16(std::fma(x0, cos_t[i], -x1 * sin_t[i]));
            k_cache_f16[base + i + half_d] = f32_to_f16(std::fma(x0, sin_t[i],  x1 * cos_t[i]));
        }
        for (uint32_t i = 0; i < hd; ++i) {
            v_cache_f16[base + i] = vh_in[i];
        }
    }
}

inline void ref_decode_attn_f32_serial(
    const float* q_rot_f32, const float* k_cache_f32, const float* v_cache_f32,
    uint16_t* out_f16, const DecodeAttnParams& p
) {
    const uint32_t hd = p.head_dim;
    const uint32_t gqa_ratio = p.n_heads / p.n_kv_heads;
    std::vector<float> acc(hd, 0.0f);
    for (uint32_t h = 0; h < p.n_heads; ++h) {
        const uint32_t kv_h = h / gqa_ratio;
        const float* qh = q_rot_f32 + static_cast<size_t>(h) * hd;
        const size_t kv_head_base = static_cast<size_t>(kv_h) * p.max_seq_len * hd;
        std::fill(acc.begin(), acc.end(), 0.0f);
        float m = -std::numeric_limits<float>::infinity();
        float l_sum = 0.0f;
        for (uint32_t t = 0; t < p.seq_len; ++t) {
            const float* kt = k_cache_f32 + kv_head_base + static_cast<size_t>(t) * hd;
            const float* vt = v_cache_f32 + kv_head_base + static_cast<size_t>(t) * hd;
            float dot = 0.0f;
            for (uint32_t d = 0; d < hd; ++d) dot = std::fma(qh[d], kt[d], dot);
            const float score = dot * p.scale;
            const float m_new = std::max(m, score);
            const float alpha = std::isinf(m) ? 0.0f : std::exp(m - m_new);
            const float pr = std::exp(score - m_new);
            l_sum = l_sum * alpha + pr;
            for (uint32_t d = 0; d < hd; ++d) acc[d] = std::fma(pr, vt[d], acc[d] * alpha);
            m = m_new;
        }
        const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        uint16_t* out_h = out_f16 + static_cast<size_t>(h) * hd;
        for (uint32_t d = 0; d < hd; ++d) out_h[d] = f32_to_f16(acc[d] * inv_l);
    }
}

inline void ref_decode_attn_f16_serial(
    const float* q_rot_f32, const uint16_t* k_cache_f16, const uint16_t* v_cache_f16,
    uint16_t* out_f16, const DecodeAttnParams& p
) {
    const uint32_t hd = p.head_dim;
    const uint32_t gqa_ratio = p.n_heads / p.n_kv_heads;
    std::vector<float> acc(hd, 0.0f);
    for (uint32_t h = 0; h < p.n_heads; ++h) {
        const uint32_t kv_h = h / gqa_ratio;
        const float* qh = q_rot_f32 + static_cast<size_t>(h) * hd;
        const size_t kv_head_base = static_cast<size_t>(kv_h) * p.max_seq_len * hd;
        std::fill(acc.begin(), acc.end(), 0.0f);
        float m = -std::numeric_limits<float>::infinity();
        float l_sum = 0.0f;
        for (uint32_t t = 0; t < p.seq_len; ++t) {
            const uint16_t* kt = k_cache_f16 + kv_head_base + static_cast<size_t>(t) * hd;
            const uint16_t* vt = v_cache_f16 + kv_head_base + static_cast<size_t>(t) * hd;
            float dot = 0.0f;
            for (uint32_t d = 0; d < hd; ++d) dot = std::fma(qh[d], f16_to_f32(kt[d]), dot);
            const float score = dot * p.scale;
            const float m_new = std::max(m, score);
            const float alpha = std::isinf(m) ? 0.0f : std::exp(m - m_new);
            const float pr = std::exp(score - m_new);
            l_sum = l_sum * alpha + pr;
            for (uint32_t d = 0; d < hd; ++d) acc[d] = std::fma(pr, f16_to_f32(vt[d]), acc[d] * alpha);
            m = m_new;
        }
        const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        uint16_t* out_h = out_f16 + static_cast<size_t>(h) * hd;
        for (uint32_t d = 0; d < hd; ++d) out_h[d] = f32_to_f16(acc[d] * inv_l);
    }
}

// Kernel-faithful 2-stage Flash-Decoding Split-KV over FP32 KV
// (matches decode_attn_f32_split + decode_attn_reduce)
inline void sim_decode_attn_f32_split_reduce(
    const float* q_rot_f32, const float* k_cache_f32, const float* v_cache_f32,
    uint16_t* out_f16, const DecodeAttnParams& p
) {
    const uint32_t hd = p.head_dim;
    const uint32_t gqa_ratio = p.n_heads / p.n_kv_heads;
    const uint32_t num_splits = std::max(1u, p.num_splits);
    const uint32_t chunk = (p.seq_len + num_splits - 1u) / num_splits;

    const size_t total_slots = static_cast<size_t>(p.n_heads) * num_splits;
    std::vector<float> partial_m(total_slots, -std::numeric_limits<float>::infinity());
    std::vector<float> partial_l(total_slots, 0.0f);
    std::vector<float> partial_out(total_slots * hd, 0.0f);

    for (uint32_t h = 0; h < p.n_heads; ++h) {
        const uint32_t kv_h = h / gqa_ratio;
        const size_t kv_head_base = static_cast<size_t>(kv_h) * p.max_seq_len * hd;
        std::vector<float> q_scaled(hd);
        for (uint32_t d = 0; d < hd; ++d) {
            q_scaled[d] = q_rot_f32[static_cast<size_t>(h) * hd + d] * p.scale;
        }
        for (uint32_t split = 0; split < num_splits; ++split) {
            const uint32_t pos_start = split * chunk;
            const uint32_t pos_end = std::min(pos_start + chunk, p.seq_len);
            const size_t slot = static_cast<size_t>(h) * num_splits + split;
            if (pos_start >= pos_end) continue;

            float sg_m[4] = {
                -std::numeric_limits<float>::infinity(),
                -std::numeric_limits<float>::infinity(),
                -std::numeric_limits<float>::infinity(),
                -std::numeric_limits<float>::infinity()
            };
            float sg_l[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            std::vector<float> sg_acc(4 * hd, 0.0f);

            for (uint32_t sg = 0; sg < 4u; ++sg) {
                for (uint32_t pos = pos_start + sg; pos < pos_end; pos += 4u) {
                    const float* kt = k_cache_f32 + kv_head_base + static_cast<size_t>(pos) * hd;
                    const float* vt = v_cache_f32 + kv_head_base + static_cast<size_t>(pos) * hd;
                    float dot = 0.0f;
                    for (uint32_t d = 0; d < hd; ++d) dot = std::fma(q_scaled[d], kt[d], dot);
                    const float new_m = std::max(sg_m[sg], dot);
                    const float alpha = std::isinf(sg_m[sg]) ? 0.0f : std::exp(sg_m[sg] - new_m);
                    const float pr = std::exp(dot - new_m);
                    sg_l[sg] = std::fma(sg_l[sg], alpha, pr);
                    sg_m[sg] = new_m;
                    for (uint32_t d = 0; d < hd; ++d) {
                        float& a = sg_acc[sg * hd + d];
                        a = std::fma(pr, vt[d], a * alpha);
                    }
                }
            }

            float m_split = -std::numeric_limits<float>::infinity();
            for (uint32_t s = 0; s < 4u; ++s) m_split = std::max(m_split, sg_m[s]);
            float w_s[4], l_split = 0.0f;
            for (uint32_t s = 0; s < 4u; ++s) {
                w_s[s] = (sg_l[s] > 0.0f) ? std::exp(sg_m[s] - m_split) : 0.0f;
                l_split += sg_l[s] * w_s[s];
            }
            partial_m[slot] = m_split;
            partial_l[slot] = l_split;
            float* p_out = partial_out.data() + slot * hd;
            for (uint32_t d = 0; d < hd; ++d) {
                float merged = 0.0f;
                for (uint32_t s = 0; s < 4u; ++s) merged = std::fma(w_s[s], sg_acc[s * hd + d], merged);
                p_out[d] = merged;
            }
        }
    }

    // Stage 2: decode_attn_reduce
    for (uint32_t h = 0; h < p.n_heads; ++h) {
        const size_t base = static_cast<size_t>(h) * num_splits;
        float m_global = -std::numeric_limits<float>::infinity();
        for (uint32_t s = 0; s < num_splits; ++s) m_global = std::max(m_global, partial_m[base + s]);
        for (uint32_t d = 0; d < hd; ++d) {
            float l_global = 0.0f;
            float acc = 0.0f;
            for (uint32_t s = 0; s < num_splits; ++s) {
                const float l_s = partial_l[base + s];
                if (l_s > 0.0f) {
                    const float w = std::exp(partial_m[base + s] - m_global);
                    l_global = std::fma(l_s, w, l_global);
                    acc = std::fma(w, partial_out[(base + s) * hd + d], acc);
                }
            }
            const float val = (l_global > 0.0f) ? (acc / l_global) : 0.0f;
            out_f16[static_cast<size_t>(h) * hd + d] = f32_to_f16(val);
        }
    }
}

// Kernel-faithful 2-stage Flash-Decoding Split-KV over plain FP16 KV
// (matches decode_attn_f16_split + decode_attn_reduce)
inline void sim_decode_attn_f16_split_reduce(
    const float* q_rot_f32, const uint16_t* k_cache_f16, const uint16_t* v_cache_f16,
    uint16_t* out_f16, const DecodeAttnParams& p
) {
    const uint32_t hd = p.head_dim;
    const uint32_t gqa_ratio = p.n_heads / p.n_kv_heads;
    const uint32_t num_splits = std::max(1u, p.num_splits);
    const uint32_t chunk = (p.seq_len + num_splits - 1u) / num_splits;

    const size_t total_slots = static_cast<size_t>(p.n_heads) * num_splits;
    std::vector<float> partial_m(total_slots, -std::numeric_limits<float>::infinity());
    std::vector<float> partial_l(total_slots, 0.0f);
    std::vector<float> partial_out(total_slots * hd, 0.0f);

    for (uint32_t h = 0; h < p.n_heads; ++h) {
        const uint32_t kv_h = h / gqa_ratio;
        const size_t kv_head_base = static_cast<size_t>(kv_h) * p.max_seq_len * hd;
        std::vector<float> q_scaled(hd);
        for (uint32_t d = 0; d < hd; ++d) {
            q_scaled[d] = q_rot_f32[static_cast<size_t>(h) * hd + d] * p.scale;
        }
        for (uint32_t split = 0; split < num_splits; ++split) {
            const uint32_t pos_start = split * chunk;
            const uint32_t pos_end = std::min(pos_start + chunk, p.seq_len);
            const size_t slot = static_cast<size_t>(h) * num_splits + split;
            if (pos_start >= pos_end) continue;

            float sg_m[4] = {
                -std::numeric_limits<float>::infinity(),
                -std::numeric_limits<float>::infinity(),
                -std::numeric_limits<float>::infinity(),
                -std::numeric_limits<float>::infinity()
            };
            float sg_l[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            std::vector<float> sg_acc(4 * hd, 0.0f);

            for (uint32_t sg = 0; sg < 4u; ++sg) {
                for (uint32_t pos = pos_start + sg; pos < pos_end; pos += 4u) {
                    const uint16_t* kt = k_cache_f16 + kv_head_base + static_cast<size_t>(pos) * hd;
                    const uint16_t* vt = v_cache_f16 + kv_head_base + static_cast<size_t>(pos) * hd;
                    float dot = 0.0f;
                    for (uint32_t d = 0; d < hd; ++d) dot = std::fma(q_scaled[d], f16_to_f32(kt[d]), dot);
                    const float new_m = std::max(sg_m[sg], dot);
                    const float alpha = std::isinf(sg_m[sg]) ? 0.0f : std::exp(sg_m[sg] - new_m);
                    const float pr = std::exp(dot - new_m);
                    sg_l[sg] = std::fma(sg_l[sg], alpha, pr);
                    sg_m[sg] = new_m;
                    for (uint32_t d = 0; d < hd; ++d) {
                        float& a = sg_acc[sg * hd + d];
                        a = std::fma(pr, f16_to_f32(vt[d]), a * alpha);
                    }
                }
            }

            float m_split = -std::numeric_limits<float>::infinity();
            for (uint32_t s = 0; s < 4u; ++s) m_split = std::max(m_split, sg_m[s]);
            float w_s[4], l_split = 0.0f;
            for (uint32_t s = 0; s < 4u; ++s) {
                w_s[s] = (sg_l[s] > 0.0f) ? std::exp(sg_m[s] - m_split) : 0.0f;
                l_split += sg_l[s] * w_s[s];
            }
            partial_m[slot] = m_split;
            partial_l[slot] = l_split;
            float* p_out = partial_out.data() + slot * hd;
            for (uint32_t d = 0; d < hd; ++d) {
                float merged = 0.0f;
                for (uint32_t s = 0; s < 4u; ++s) merged = std::fma(w_s[s], sg_acc[s * hd + d], merged);
                p_out[d] = merged;
            }
        }
    }

    // Stage 2: decode_attn_reduce
    for (uint32_t h = 0; h < p.n_heads; ++h) {
        const size_t base = static_cast<size_t>(h) * num_splits;
        float m_global = -std::numeric_limits<float>::infinity();
        for (uint32_t s = 0; s < num_splits; ++s) m_global = std::max(m_global, partial_m[base + s]);
        for (uint32_t d = 0; d < hd; ++d) {
            float l_global = 0.0f;
            float acc = 0.0f;
            for (uint32_t s = 0; s < num_splits; ++s) {
                const float l_s = partial_l[base + s];
                if (l_s > 0.0f) {
                    const float w = std::exp(partial_m[base + s] - m_global);
                    l_global = std::fma(l_s, w, l_global);
                    acc = std::fma(w, partial_out[(base + s) * hd + d], acc);
                }
            }
            const float val = (l_global > 0.0f) ? (acc / l_global) : 0.0f;
            out_f16[static_cast<size_t>(h) * hd + d] = f32_to_f16(val);
        }
    }
}

// -----------------------------------------------------------------------------
// Error Metrics
// -----------------------------------------------------------------------------
struct ErrorStats {
    double max_abs = 0.0;
    double rel_l2  = 0.0;
    double cos_sim = 1.0;
};

inline ErrorStats compute_error(const float* a, const float* b, size_t n) {
    ErrorStats st;
    double num = 0.0, den_b = 0.0, den_a = 0.0, dot = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double da = static_cast<double>(a[i]);
        const double db = static_cast<double>(b[i]);
        const double diff = std::fabs(da - db);
        if (diff > st.max_abs) st.max_abs = diff;
        num   += diff * diff;
        den_a += da * da;
        den_b += db * db;
        dot   += da * db;
    }
    st.rel_l2 = (den_b > 0.0) ? std::sqrt(num / den_b) : std::sqrt(num);
    const double norm = std::sqrt(den_a) * std::sqrt(den_b);
    st.cos_sim = (norm > 0.0) ? (dot / norm) : (num == 0.0 ? 1.0 : 0.0);
    return st;
}


// -----------------------------------------------------------------------------
// Batched Chunked Prefill CLI Helpers & Kernel-Faithful CPU Reference Ops
// -----------------------------------------------------------------------------
enum class PrefillMode {
    BATCHED_CHUNKED,
    SEQUENTIAL_TOKEN_BY_TOKEN
};

inline const char* prefill_mode_name(PrefillMode m) {
    return (m == PrefillMode::BATCHED_CHUNKED) ? "batched_chunked" : "sequential_token_by_token";
}

inline bool parse_prefill_mode_arg(const std::string& s, PrefillMode& out) {
    if (s == "batched" || s == "batched_chunked" || s == "chunked") {
        out = PrefillMode::BATCHED_CHUNKED;
        return true;
    }
    if (s == "sequential" || s == "sequential_token_by_token" || s == "seq") {
        out = PrefillMode::SEQUENTIAL_TOKEN_BY_TOKEN;
        return true;
    }
    return false;
}

inline bool parse_prefill_chunk_arg(const std::string& s, uint32_t& out) {
    if (s.empty()) return false;
    char* endp = nullptr;
    const long v = std::strtol(s.c_str(), &endp, 10);
    if (!endp || *endp != '\0' || v < 1 || v > 4096) {
        return false;
    }
    out = static_cast<uint32_t>(v);
    return true;
}

// Kernel-faithful CPU reference for q4_g64_gemm_f32:
//   Y_f32[M, N] = X_f16[M, K] @ dequant(W[N, K/64])^T (+ bias_f16[N])
// Dequantizes each Q4G64Block ONCE across all M tokens in the chunk.
inline void sim_q4_g64_gemm_f32(
    const Q4G64Block* W,
    const uint16_t* X_f16,
    float* Y_f32,
    const Q4GemmParams& p,
    const uint16_t* bias_f16 = nullptr
) {
    const uint32_t M  = p.M;
    const uint32_t N  = p.N;
    const uint32_t K  = p.K;
    const uint32_t nb = p.num_blocks_per_row;

    std::vector<float> X_f32(static_cast<size_t>(M) * K);
    for (size_t i = 0; i < X_f32.size(); ++i) {
        X_f32[i] = f16_to_f32(X_f16[i]);
    }

    float w_blk[A7_Q4_GROUP_SIZE];
    std::vector<float> acc(M);
    for (uint32_t n = 0; n < N; ++n) {
        const float b_val = (p.has_bias != 0u && bias_f16 != nullptr) ? f16_to_f32(bias_f16[n]) : 0.0f;
        std::fill(acc.begin(), acc.end(), 0.0f);
        const Q4G64Block* w_row = W + static_cast<size_t>(n) * nb;
        for (uint32_t b = 0; b < nb; ++b) {
            const Q4G64Block& blk = w_row[b];
            const float sc = f16_to_f32(blk.scale);
            const float bs = f16_to_f32(blk.bias);
            for (uint32_t j = 0; j < 32u; ++j) {
                const uint8_t packed = blk.qs[j];
                w_blk[2u * j]      = std::fma(static_cast<float>(packed & 0x0Fu), sc, bs);
                w_blk[2u * j + 1u] = std::fma(static_cast<float>(packed >> 4u),   sc, bs);
            }
            const size_t k_base = static_cast<size_t>(b) * A7_Q4_GROUP_SIZE;
            for (uint32_t m = 0; m < M; ++m) {
                const float* xm = X_f32.data() + static_cast<size_t>(m) * K + k_base;
                float a = acc[m];
                for (uint32_t k = 0; k < A7_Q4_GROUP_SIZE; ++k) {
                    a = std::fma(xm[k], w_blk[k], a);
                }
                acc[m] = a;
            }
        }
        for (uint32_t m = 0; m < M; ++m) {
            Y_f32[static_cast<size_t>(m) * N + n] = acc[m] + b_val;
        }
    }
}

// Kernel-faithful CPU reference for q4_g64_gemm_f16 (with optional f16 or f32 bias)
inline void sim_q4_g64_gemm_f16(
    const Q4G64Block* W,
    const uint16_t* X_f16,
    uint16_t* Y_f16,
    const Q4GemmParams& p,
    const uint16_t* bias_f16 = nullptr,
    const float* bias_f32 = nullptr
) {
    const uint32_t M  = p.M;
    const uint32_t N  = p.N;
    const uint32_t K  = p.K;
    const uint32_t nb = p.num_blocks_per_row;

    std::vector<float> X_f32(static_cast<size_t>(M) * K);
    for (size_t i = 0; i < X_f32.size(); ++i) {
        X_f32[i] = f16_to_f32(X_f16[i]);
    }

    float w_blk[A7_Q4_GROUP_SIZE];
    std::vector<float> acc(M);
    for (uint32_t n = 0; n < N; ++n) {
        float b_val = 0.0f;
        if (p.has_bias != 0u) {
            if (bias_f32 != nullptr)      b_val = bias_f32[n];
            else if (bias_f16 != nullptr) b_val = f16_to_f32(bias_f16[n]);
        }
        std::fill(acc.begin(), acc.end(), 0.0f);
        const Q4G64Block* w_row = W + static_cast<size_t>(n) * nb;
        for (uint32_t b = 0; b < nb; ++b) {
            const Q4G64Block& blk = w_row[b];
            const float sc = f16_to_f32(blk.scale);
            const float bs = f16_to_f32(blk.bias);
            for (uint32_t j = 0; j < 32u; ++j) {
                const uint8_t packed = blk.qs[j];
                w_blk[2u * j]      = std::fma(static_cast<float>(packed & 0x0Fu), sc, bs);
                w_blk[2u * j + 1u] = std::fma(static_cast<float>(packed >> 4u),   sc, bs);
            }
            const size_t k_base = static_cast<size_t>(b) * A7_Q4_GROUP_SIZE;
            for (uint32_t m = 0; m < M; ++m) {
                const float* xm = X_f32.data() + static_cast<size_t>(m) * K + k_base;
                float a = acc[m];
                for (uint32_t k = 0; k < A7_Q4_GROUP_SIZE; ++k) {
                    a = std::fma(xm[k], w_blk[k], a);
                }
                acc[m] = a;
            }
        }
        for (uint32_t m = 0; m < M; ++m) {
            Y_f16[static_cast<size_t>(m) * N + n] = f32_to_f16(acc[m] + b_val);
        }
    }
}

inline void sim_rmsnorm_batch_f16_f32(
    uint16_t* x, const uint16_t* residual, const uint16_t* weight,
    uint16_t* out, const PrefillRmsNormParams& p
) {
    const RmsNormParams single{p.dim, p.eps, p.has_residual, 0u};
    for (uint32_t t = 0; t < p.chunk_len; ++t) {
        const size_t off = static_cast<size_t>(t) * p.dim;
        sim_rmsnorm_f16_f32(x + off, (residual != nullptr) ? (residual + off) : nullptr,
                            weight, out + off, single);
    }
}

inline void sim_qk_norm_batch_f16(
    uint16_t* x, const uint16_t* weight, const PrefillQkNormParams& p
) {
    const RmsNormParams single{p.head_dim, p.eps, 0u, 0u};
    for (uint32_t t = 0; t < p.chunk_len; ++t) {
        for (uint32_t h = 0; h < p.n_heads; ++h) {
            const size_t off = (static_cast<size_t>(t) * p.n_heads + h) * p.head_dim;
            sim_rmsnorm_f16_f32(x + off, nullptr, weight, x + off, single);
        }
    }
}

inline void sim_rope_kv_append_batch_f32(
    const uint16_t* q_in, const uint16_t* k_in, const uint16_t* v_in,
    float* q_rot_f32, float* k_cache_f32, float* v_cache_f32,
    const PrefillRopeKvParams& p
) {
    const size_t q_stride  = static_cast<size_t>(p.n_heads) * p.head_dim;
    const size_t kv_stride = static_cast<size_t>(p.n_kv_heads) * p.head_dim;
    for (uint32_t t = 0; t < p.chunk_len; ++t) {
        const RopeKvParams rp{p.n_heads, p.n_kv_heads, p.head_dim, p.pos0 + t,
                              p.max_seq_len, p.rope_theta, p.rope_scale, 0u};
        sim_rope_kv_append_f32(q_in + t * q_stride, k_in + t * kv_stride, v_in + t * kv_stride,
                               q_rot_f32 + t * q_stride, k_cache_f32, v_cache_f32, rp);
    }
}

inline void sim_rope_kv_append_batch_f16(
    const uint16_t* q_in, const uint16_t* k_in, const uint16_t* v_in,
    float* q_rot_f32, uint16_t* k_cache_f16, uint16_t* v_cache_f16,
    const PrefillRopeKvParams& p
) {
    const size_t q_stride  = static_cast<size_t>(p.n_heads) * p.head_dim;
    const size_t kv_stride = static_cast<size_t>(p.n_kv_heads) * p.head_dim;
    for (uint32_t t = 0; t < p.chunk_len; ++t) {
        const RopeKvParams rp{p.n_heads, p.n_kv_heads, p.head_dim, p.pos0 + t,
                              p.max_seq_len, p.rope_theta, p.rope_scale, 0u};
        sim_rope_kv_append_f16(q_in + t * q_stride, k_in + t * kv_stride, v_in + t * kv_stride,
                               q_rot_f32 + t * q_stride, k_cache_f16, v_cache_f16, rp);
    }
}

// Kernel-faithful CPU reference for prefill_causal_attn_f32 (4-SG striped online softmax)
inline void sim_prefill_causal_attn_f32(
    const float* q_rot_f32, const float* k_cache_f32, const float* v_cache_f32,
    uint16_t* out_f16, const PrefillAttnParams& p
) {
    const uint32_t hd = p.head_dim;
    const uint32_t gqa_ratio = p.n_heads / p.n_kv_heads;
    std::vector<float> q_scaled(hd);
    std::vector<float> sg_acc(4u * hd);

    for (uint32_t t = 0; t < p.chunk_len; ++t) {
        const uint32_t causal_len = p.pos0 + t + 1u;
        for (uint32_t h = 0; h < p.n_heads; ++h) {
            const uint32_t kv_h = h / gqa_ratio;
            const size_t q_slot = static_cast<size_t>(t) * p.n_heads + h;
            const float* qh = q_rot_f32 + q_slot * hd;
            for (uint32_t d = 0; d < hd; ++d) q_scaled[d] = qh[d] * p.scale;

            const size_t kv_head_base = static_cast<size_t>(kv_h) * p.max_seq_len * hd;
            float sg_m[4] = {
                -std::numeric_limits<float>::infinity(),
                -std::numeric_limits<float>::infinity(),
                -std::numeric_limits<float>::infinity(),
                -std::numeric_limits<float>::infinity()
            };
            float sg_l[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            std::fill(sg_acc.begin(), sg_acc.end(), 0.0f);

            for (uint32_t sg = 0; sg < 4u; ++sg) {
                for (uint32_t pos = sg; pos < causal_len; pos += 4u) {
                    const float* kt = k_cache_f32 + kv_head_base + static_cast<size_t>(pos) * hd;
                    const float* vt = v_cache_f32 + kv_head_base + static_cast<size_t>(pos) * hd;
                    float dot = 0.0f;
                    for (uint32_t d = 0; d < hd; ++d) dot = std::fma(q_scaled[d], kt[d], dot);
                    const float new_m = std::max(sg_m[sg], dot);
                    const float alpha = std::isinf(sg_m[sg]) ? 0.0f : std::exp(sg_m[sg] - new_m);
                    const float pr = std::exp(dot - new_m);
                    sg_l[sg] = std::fma(sg_l[sg], alpha, pr);
                    sg_m[sg] = new_m;
                    for (uint32_t d = 0; d < hd; ++d) {
                        float& a = sg_acc[sg * hd + d];
                        a = std::fma(pr, vt[d], a * alpha);
                    }
                }
            }

            float m_all = std::max(std::max(sg_m[0], sg_m[1]), std::max(sg_m[2], sg_m[3]));
            float w[4], l_all = 0.0f;
            for (uint32_t s = 0; s < 4u; ++s) {
                w[s] = (sg_l[s] > 0.0f) ? std::exp(sg_m[s] - m_all) : 0.0f;
                l_all += sg_l[s] * w[s];
            }
            const float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
            uint16_t* oh = out_f16 + q_slot * hd;
            for (uint32_t d = 0; d < hd; ++d) {
                const float merged =
                    w[0] * sg_acc[0u * hd + d] +
                    w[1] * sg_acc[1u * hd + d] +
                    w[2] * sg_acc[2u * hd + d] +
                    w[3] * sg_acc[3u * hd + d];
                oh[d] = f32_to_f16(merged * inv_l);
            }
        }
    }
}

// Kernel-faithful CPU reference for prefill_causal_attn_f16 (4-SG striped online softmax)
inline void sim_prefill_causal_attn_f16(
    const float* q_rot_f32, const uint16_t* k_cache_f16, const uint16_t* v_cache_f16,
    uint16_t* out_f16, const PrefillAttnParams& p
) {
    const uint32_t hd = p.head_dim;
    const uint32_t gqa_ratio = p.n_heads / p.n_kv_heads;
    std::vector<float> q_scaled(hd);
    std::vector<float> sg_acc(4u * hd);

    for (uint32_t t = 0; t < p.chunk_len; ++t) {
        const uint32_t causal_len = p.pos0 + t + 1u;
        for (uint32_t h = 0; h < p.n_heads; ++h) {
            const uint32_t kv_h = h / gqa_ratio;
            const size_t q_slot = static_cast<size_t>(t) * p.n_heads + h;
            const float* qh = q_rot_f32 + q_slot * hd;
            for (uint32_t d = 0; d < hd; ++d) q_scaled[d] = qh[d] * p.scale;

            const size_t kv_head_base = static_cast<size_t>(kv_h) * p.max_seq_len * hd;
            float sg_m[4] = {
                -std::numeric_limits<float>::infinity(),
                -std::numeric_limits<float>::infinity(),
                -std::numeric_limits<float>::infinity(),
                -std::numeric_limits<float>::infinity()
            };
            float sg_l[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            std::fill(sg_acc.begin(), sg_acc.end(), 0.0f);

            for (uint32_t sg = 0; sg < 4u; ++sg) {
                for (uint32_t pos = sg; pos < causal_len; pos += 4u) {
                    const uint16_t* kt = k_cache_f16 + kv_head_base + static_cast<size_t>(pos) * hd;
                    const uint16_t* vt = v_cache_f16 + kv_head_base + static_cast<size_t>(pos) * hd;
                    float dot = 0.0f;
                    for (uint32_t d = 0; d < hd; ++d) dot = std::fma(q_scaled[d], f16_to_f32(kt[d]), dot);
                    const float new_m = std::max(sg_m[sg], dot);
                    const float alpha = std::isinf(sg_m[sg]) ? 0.0f : std::exp(sg_m[sg] - new_m);
                    const float pr = std::exp(dot - new_m);
                    sg_l[sg] = std::fma(sg_l[sg], alpha, pr);
                    sg_m[sg] = new_m;
                    for (uint32_t d = 0; d < hd; ++d) {
                        float& a = sg_acc[sg * hd + d];
                        a = std::fma(pr, f16_to_f32(vt[d]), a * alpha);
                    }
                }
            }

            float m_all = std::max(std::max(sg_m[0], sg_m[1]), std::max(sg_m[2], sg_m[3]));
            float w[4], l_all = 0.0f;
            for (uint32_t s = 0; s < 4u; ++s) {
                w[s] = (sg_l[s] > 0.0f) ? std::exp(sg_m[s] - m_all) : 0.0f;
                l_all += sg_l[s] * w[s];
            }
            const float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
            uint16_t* oh = out_f16 + q_slot * hd;
            for (uint32_t d = 0; d < hd; ++d) {
                const float merged =
                    w[0] * sg_acc[0u * hd + d] +
                    w[1] * sg_acc[1u * hd + d] +
                    w[2] * sg_acc[2u * hd + d] +
                    w[3] * sg_acc[3u * hd + d];
                oh[d] = f32_to_f16(merged * inv_l);
            }
        }
    }
}

inline void sim_swiglu_batch_f16(
    const uint16_t* gate, const uint16_t* up, uint16_t* out, uint32_t n
) {
    sim_silu_mul_f16(gate, up, out, n);
}

inline void sim_residual_add_batch_f16(
    uint16_t* x, const uint16_t* addend, uint32_t n
) {
    for (uint32_t i = 0; i < n; ++i) {
        x[i] = f32_to_f16(f16_to_f32(x[i]) + f16_to_f32(addend[i]));
    }
}

} // namespace a7

#include "mla_ternary_ops.hpp"

#endif // APPLE7_CPU_REF_OPS_HPP
