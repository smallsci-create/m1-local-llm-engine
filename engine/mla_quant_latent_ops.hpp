#ifndef APPLE7_MLA_QUANT_LATENT_OPS_HPP
#define APPLE7_MLA_QUANT_LATENT_OPS_HPP

// =============================================================================
// mla_quant_latent_ops.hpp — Candidate #11 Split-Precision Quantized Latent
//   MLA KV Cache CPU Reference & Kernel-Faithful Simulator
// =============================================================================
// Matches mla_quant_latent_apple7.metal:
//   - c_KV (512-dim): quantized to Q4_G64 (288 B), MXFP4_G32 (272 B), or Q8_G64 (544 B)
//   - k_pe (64-dim):  STRICTLY FP16 (128 B) — NEVER quantized (guarded)
//   - Total B/layer/tok: 416 B (Q4_G64), 400 B (MXFP4_G32), 672 B (Q8_G64) vs 1152 B (FP16)
//   - Preserves 16-head-shared c_KV dequant -> FP16 buffer + FP16 inner accum
//     + FP32 scalar online-softmax + Split-K reduction.
// =============================================================================

#include "cpu_ref_ops.hpp"
#include "cycle1_guards.hpp"
#include "mxfp4_ops.hpp"
#include "q4_types.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace a7 {

static constexpr uint32_t C11_NUM_HEADS       = 16u;
static constexpr uint32_t C11_DC              = 512u;
static constexpr uint32_t C11_DR              = 64u;
static constexpr uint32_t C11_Q4_GROUPS       = 8u;   // 512 / 64
static constexpr uint32_t C11_MXFP4_GROUPS    = 16u;  // 512 / 32
static constexpr uint32_t C11_Q8_GROUPS       = 8u;   // 512 / 64
static constexpr uint32_t C11_KPE_BYTES_FP16  = C11_DR * 2u; // 128 B strictly FP16

enum class MlaLatentQuantFormat {
    FP16_REF,   // #9 baseline: 1,024 + 128 = 1,152 B/layer/tok
    Q4_G64,     // Primary:       288 + 128 =   416 B/layer/tok
    MXFP4_G32,  // Secondary:     272 + 128 =   400 B/layer/tok
    Q8_G64      // Fallback:      544 + 128 =   672 B/layer/tok
};

inline uint64_t mla_latent_kv_bytes_per_layer_tok(
    MlaLatentQuantFormat fmt,
    MlaKpePrecision kpe_prec = MlaKpePrecision::STRICT_FP16)
{
    std::string reason;
    if (!validate_mla_kpe_precision(kpe_prec, &reason)) {
        throw std::invalid_argument(reason);
    }
    switch (fmt) {
        case MlaLatentQuantFormat::FP16_REF:  return C11_DC * 2ull + C11_KPE_BYTES_FP16;                   // 1152
        case MlaLatentQuantFormat::Q4_G64:    return C11_Q4_GROUPS * sizeof(Q4G64Block) + C11_KPE_BYTES_FP16; // 416
        case MlaLatentQuantFormat::MXFP4_G32: return C11_MXFP4_GROUPS * sizeof(Mxfp4Block32) + C11_KPE_BYTES_FP16; // 400
        case MlaLatentQuantFormat::Q8_G64:    return C11_Q8_GROUPS * sizeof(Q8G64Block) + C11_KPE_BYTES_FP16; // 672
    }
    return 1152ull;
}

// Quantize 512-dim c_KV token into 8 x Q8G64Block (asymmetric affine per 64)
inline void quantize_c_kv_q8_g64(const float* c_kv_512, Q8G64Block* out_8_blocks) {
    for (uint32_t g = 0; g < C11_Q8_GROUPS; ++g) {
        const float* src = c_kv_512 + g * A7_Q8G64_GROUP_SIZE;
        float mn = src[0], mx = src[0];
        for (uint32_t i = 1; i < A7_Q8G64_GROUP_SIZE; ++i) {
            if (src[i] < mn) mn = src[i];
            if (src[i] > mx) mx = src[i];
        }
        const float range = mx - mn;
        const float scale = (range > 1e-8f) ? (range / 255.0f) : 0.0f;
        Q8G64Block& blk = out_8_blocks[g];
        blk.scale = f32_to_f16(scale);
        blk.bias  = f32_to_f16(mn);
        const float s_q = f16_to_f32(blk.scale);
        const float b_q = f16_to_f32(blk.bias);
        const float inv = (s_q > 0.0f) ? (1.0f / s_q) : 0.0f;
        for (uint32_t i = 0; i < A7_Q8G64_GROUP_SIZE; ++i) {
            const float qf = std::rint((src[i] - b_q) * inv);
            const int qi = std::max(0, std::min(255, static_cast<int>(qf)));
            blk.qs[i] = static_cast<uint8_t>(qi);
        }
    }
}

// Quantize 512-dim c_KV token into 8 x Q4G64Block (asymmetric affine per 64)
inline void quantize_c_kv_q4_g64(const float* c_kv_512, Q4G64Block* out_8_blocks) {
    quantize_q4_g64(c_kv_512, C11_DC, out_8_blocks);
}

// Quantize 512-dim c_KV token into 16 x Mxfp4Block32 (OCP E2M1 + E8M0 per 32)
inline void quantize_c_kv_mxfp4_g32(const float* c_kv_512, Mxfp4Block32* out_16_blocks) {
    quantize_mxfp4_g32(c_kv_512, C11_DC, out_16_blocks);
}

// Dequantize one cached token's 512-dim c_KV into FP16 shared threadgroup buffer
// (matching the 16-head-shared cooperative dequant in mla_quant_latent_apple7.metal)
inline void dequant_c_kv_to_f16(
    MlaLatentQuantFormat fmt,
    const void* c_kv_cache_base,
    uint32_t token_slot,
    uint16_t* s_c_kv_512_f16)
{
    if (fmt == MlaLatentQuantFormat::FP16_REF) {
        const uint16_t* src = static_cast<const uint16_t*>(c_kv_cache_base) + static_cast<size_t>(token_slot) * C11_DC;
        for (uint32_t d = 0; d < C11_DC; ++d) s_c_kv_512_f16[d] = src[d];
    } else if (fmt == MlaLatentQuantFormat::Q4_G64) {
        const Q4G64Block* blks = static_cast<const Q4G64Block*>(c_kv_cache_base) + static_cast<size_t>(token_slot) * C11_Q4_GROUPS;
        for (uint32_t g = 0; g < C11_Q4_GROUPS; ++g) {
            const float s = f16_to_f32(blks[g].scale);
            const float b = f16_to_f32(blks[g].bias);
            for (uint32_t j = 0; j < 32u; ++j) {
                const uint8_t p = blks[g].qs[j];
                s_c_kv_512_f16[g * 64u + 2u * j]      = f32_to_f16(std::fma(static_cast<float>(p & 0x0Fu), s, b));
                s_c_kv_512_f16[g * 64u + 2u * j + 1u] = f32_to_f16(std::fma(static_cast<float>(p >> 4u),   s, b));
            }
        }
    } else if (fmt == MlaLatentQuantFormat::MXFP4_G32) {
        const Mxfp4Block32* blks = static_cast<const Mxfp4Block32*>(c_kv_cache_base) + static_cast<size_t>(token_slot) * C11_MXFP4_GROUPS;
        for (uint32_t g = 0; g < C11_MXFP4_GROUPS; ++g) {
            const float sc = mxfp4_e8m0_to_f32(blks[g].e8m0);
            for (uint32_t j = 0; j < 16u; ++j) {
                const uint8_t p = blks[g].qs[j];
                s_c_kv_512_f16[g * 32u + 2u * j]      = f32_to_f16(kMxfp4E2M1Lut[p & 0x0Fu] * sc);
                s_c_kv_512_f16[g * 32u + 2u * j + 1u] = f32_to_f16(kMxfp4E2M1Lut[p >> 4u]   * sc);
            }
        }
    } else { // Q8_G64
        const Q8G64Block* blks = static_cast<const Q8G64Block*>(c_kv_cache_base) + static_cast<size_t>(token_slot) * C11_Q8_GROUPS;
        for (uint32_t g = 0; g < C11_Q8_GROUPS; ++g) {
            const float s = f16_to_f32(blks[g].scale);
            const float b = f16_to_f32(blks[g].bias);
            for (uint32_t i = 0; i < 64u; ++i) {
                s_c_kv_512_f16[g * 64u + i] = f32_to_f16(std::fma(static_cast<float>(blks[g].qs[i]), s, b));
            }
        }
    }
}

// Kernel-faithful simulator for mla_latent_decode_{q4g64,mxfp4g32,q8g64}_apple7
// + mla_latent_split_reduce_apple7:
//   - Cooperative 16-head-shared c_KV -> FP16 dequant once per token
//   - Strict FP16 k_pe read (never quantized)
//   - FP16 inner dot-product & FP16 latent value accumulation per head/lane
//   - FP32 scalar online-softmax + Split-K merge -> FP16 o_lat[16, 512]
inline void sim_mla_latent_decode_quant(
    MlaLatentQuantFormat fmt,
    const uint16_t* q_abs_f16,    // [16, 512]
    const uint16_t* q_pe_f16,     // [16, 64]
    const void*     c_kv_cache,   // [T, fmt]
    const uint16_t* k_pe_cache,   // [T, 64] strictly FP16
    const MLALatentQuantParams& p,
    uint16_t*       o_lat_f16,    // [16, 512]
    MlaKpePrecision kpe_prec = MlaKpePrecision::STRICT_FP16)
{
    std::string reason;
    if (!validate_mla_kpe_precision(kpe_prec, &reason)) {
        throw std::invalid_argument(reason);
    }
    const uint32_t S = std::max(1u, std::min(p.num_splits, static_cast<uint32_t>(A7_ATTN_MAX_SPLITS)));
    const uint32_t T = p.seq_len;
    const uint32_t chunk = (T + S - 1u) / S;

    std::vector<float> partial_m(static_cast<size_t>(S) * C11_NUM_HEADS, -std::numeric_limits<float>::infinity());
    std::vector<float> partial_l(static_cast<size_t>(S) * C11_NUM_HEADS, 0.0f);
    std::vector<float> partial_o(static_cast<size_t>(S) * C11_NUM_HEADS * C11_DC, 0.0f);

    uint16_t s_c_kv[C11_DC];

    for (uint32_t s = 0; s < S; ++s) {
        const uint32_t t0 = s * chunk;
        const uint32_t t1 = std::min(t0 + chunk, T);
        if (t0 >= t1) continue;

        std::vector<float> m_h(C11_NUM_HEADS, -std::numeric_limits<float>::infinity());
        std::vector<float> l_h(C11_NUM_HEADS, 0.0f);
        std::vector<uint16_t> o_h(C11_NUM_HEADS * C11_DC, f32_to_f16(0.0f));

        for (uint32_t t = t0; t < t1; ++t) {
            // 16-head-shared cooperative c_KV dequant into FP16 TG buffer
            dequant_c_kv_to_f16(fmt, c_kv_cache, t, s_c_kv);
            const uint16_t* s_k_pe = k_pe_cache + static_cast<size_t>(t) * C11_DR;

            for (uint32_t h = 0; h < C11_NUM_HEADS; ++h) {
                const uint16_t* qa = q_abs_f16 + static_cast<size_t>(h) * C11_DC;
                const uint16_t* qp = q_pe_f16  + static_cast<size_t>(h) * C11_DR;

                // Simulate 32-lane FP16 inner accumulation + FP32 simd_sum
                float score_sum = 0.0f;
                for (uint32_t lane = 0; lane < 32u; ++lane) {
                    uint16_t dot_h = f32_to_f16(0.0f);
                    for (uint32_t i = 0; i < 16u; ++i) {
                        const uint32_t d = lane + i * 32u;
                        dot_h = f32_to_f16(std::fma(f16_to_f32(qa[d]), f16_to_f32(s_c_kv[d]), f16_to_f32(dot_h)));
                    }
                    dot_h = f32_to_f16(std::fma(f16_to_f32(qp[lane]),        f16_to_f32(s_k_pe[lane]),        f16_to_f32(dot_h)));
                    dot_h = f32_to_f16(std::fma(f16_to_f32(qp[lane + 32u]),  f16_to_f32(s_k_pe[lane + 32u]),  f16_to_f32(dot_h)));
                    score_sum += f16_to_f32(dot_h);
                }

                // FP32 scalar online softmax
                const float score = score_sum * p.scale;
                const float m_new = std::max(m_h[h], score);
                const float alpha = (l_h[h] > 0.0f) ? std::exp(m_h[h] - m_new) : 0.0f;
                const float pw    = std::exp(score - m_new);
                l_h[h] = l_h[h] * alpha + pw;
                m_h[h] = m_new;

                // FP16 inner latent value accumulation
                const float alpha_h = f16_to_f32(f32_to_f16(alpha));
                const float pw_h    = f16_to_f32(f32_to_f16(pw));
                uint16_t* oh = o_h.data() + static_cast<size_t>(h) * C11_DC;
                for (uint32_t d = 0; d < C11_DC; ++d) {
                    const float prev = f16_to_f32(oh[d]) * alpha_h;
                    oh[d] = f32_to_f16(std::fma(pw_h, f16_to_f32(s_c_kv[d]), prev));
                }
            }
        }

        for (uint32_t h = 0; h < C11_NUM_HEADS; ++h) {
            partial_m[static_cast<size_t>(s) * C11_NUM_HEADS + h] = m_h[h];
            partial_l[static_cast<size_t>(s) * C11_NUM_HEADS + h] = l_h[h];
            float* dst = partial_o.data() + (static_cast<size_t>(s) * C11_NUM_HEADS + h) * C11_DC;
            const uint16_t* src = o_h.data() + static_cast<size_t>(h) * C11_DC;
            for (uint32_t d = 0; d < C11_DC; ++d) dst[d] = f16_to_f32(src[d]);
        }
    }

    // Split-K FP32 online-softmax merge -> FP16 o_lat[16, 512]
    for (uint32_t h = 0; h < C11_NUM_HEADS; ++h) {
        float m_glob = -std::numeric_limits<float>::infinity();
        for (uint32_t s = 0; s < S; ++s) {
            const float ls = partial_l[static_cast<size_t>(s) * C11_NUM_HEADS + h];
            if (ls > 0.0f) {
                m_glob = std::max(m_glob, partial_m[static_cast<size_t>(s) * C11_NUM_HEADS + h]);
            }
        }
        float l_glob = 0.0f;
        std::vector<float> acc(C11_DC, 0.0f);
        for (uint32_t s = 0; s < S; ++s) {
            const float ls = partial_l[static_cast<size_t>(s) * C11_NUM_HEADS + h];
            if (ls <= 0.0f) continue;
            const float w = std::exp(partial_m[static_cast<size_t>(s) * C11_NUM_HEADS + h] - m_glob);
            l_glob += ls * w;
            const float* src = partial_o.data() + (static_cast<size_t>(s) * C11_NUM_HEADS + h) * C11_DC;
            for (uint32_t d = 0; d < C11_DC; ++d) acc[d] += src[d] * w;
        }
        const float inv_l = (l_glob > 0.0f) ? (1.0f / l_glob) : 0.0f;
        uint16_t* dst = o_lat_f16 + static_cast<size_t>(h) * C11_DC;
        for (uint32_t d = 0; d < C11_DC; ++d) dst[d] = f32_to_f16(acc[d] * inv_l);
    }
}

} // namespace a7

#endif // APPLE7_MLA_QUANT_LATENT_OPS_HPP
