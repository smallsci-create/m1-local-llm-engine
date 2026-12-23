#ifndef APPLE7_MXFP4_OPS_HPP
#define APPLE7_MXFP4_OPS_HPP

// =============================================================================
// mxfp4_ops.hpp — OCP MXFP4 (E2M1 elements + shared E8M0 scale per 32) CPU ref
// =============================================================================
// Packed Mxfp4Block32: 1 B E8M0 + 16 B nibbles = 17 B / 32 weights = 4.25 bpw.
//
// Quantizer (quantize_mxfp4_g32), per 32-element block:
//   amax  = max |w_i|
//   e     = ceil(log2(amax / 6.0))           (smallest integer e with amax <= 6 * 2^e)
//   E     = clamp(e + 127, 0, 254)           (E = 0xFF reserved, never emitted)
//   scale = 2^(E - 127)  =>  amax / scale <= 6  (no clipping of the block outlier,
//           except when the clamped E hits the E8M0 range limits)
//   q_i   = nearest E2M1 code of w_i / scale  (ties -> even code, i.e. round-to-
//           nearest-even on the E2M1 lattice)
//   The ceil() is evaluated exactly from the FP32 exponent/mantissa bits (no
//   log2 rounding error at power-of-two boundaries).
//   Note: the OCP "recommended" scale uses floor(log2(amax)) - emax_elem, which
//   may clip the largest element to 6; the ceil rule requested here never clips.
// =============================================================================

#include "q4_types.h"
#include "cpu_ref_ops.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace a7 {

// Exact OCP MXFP4 E2M1 values indexed by 4-bit code.
static constexpr float kMxfp4E2M1Lut[16] = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

// E8M0 -> FP32 (bit-exact mirror of a7_mxfp4_e8m0_to_f32 in the Metal kernel).
inline float mxfp4_e8m0_to_f32(uint8_t e) {
    uint32_t bits;
    if (e == 0u) {
        bits = 0x00400000u;          // 2^-127
    } else if (e == 0xFFu) {
        bits = 0x7FC00000u;          // NaN
    } else {
        bits = static_cast<uint32_t>(e) << 23;
    }
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

inline float mxfp4_e8m0_to_f32_shift(uint8_t e) { // pure shift path (1..254)
    const uint32_t bits = static_cast<uint32_t>(e) << 23;
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

// Smallest integer e such that amax <= 6 * 2^e, for finite amax > 0.
inline int mxfp4_ceil_log2_div6(float amax) {
    uint32_t bits;
    std::memcpy(&bits, &amax, sizeof(bits));
    const int be = static_cast<int>((bits >> 23) & 0xFFu);
    const uint32_t mant = bits & 0x7FFFFFu;
    // amax = m * 2^ex, m in [1, 2)  (subnormals normalized below)
    double m;
    int ex;
    if (be == 0) {
        // subnormal: mant * 2^-149
        m = static_cast<double>(mant) * std::ldexp(1.0, -149);
        ex = 0;
        int k = 0;
        while (m < 1.0) { m *= 2.0; ++k; }
        ex = -k;
    } else {
        m = 1.0 + static_cast<double>(mant) / 8388608.0;
        ex = be - 127;
    }
    // log2(amax / 6) = ex + log2(m / 6); m/6 in [1/6, 1/3) -> log2 in [-2.585, -1.585)
    // so floor(log2(amax/6)) = ex - 2 if m < 3, else ex - 3? compute directly:
    const double r = m / 6.0;              // exact (6 = 2*3; division correctly rounded? use compare instead)
    (void)r;
    // Exact comparison approach: ceil(log2(amax/6)) = smallest e with m * 2^ex <= 6 * 2^e
    // i.e. m <= 6 * 2^(e - ex). Start from candidate e = ex - 2.
    int e = ex - 2;
    // ensure amax <= 6 * 2^e : compare m * 2^ex <= 6 * 2^e <=> m <= 6 * 2^(e-ex)
    while (m > 6.0 * std::ldexp(1.0, e - ex)) ++e;
    while (m <= 6.0 * std::ldexp(1.0, (e - 1) - ex)) --e;
    return e;
}

inline uint8_t mxfp4_e8m0_from_amax(float amax) {
    if (!(amax > 0.0f)) return 0u;                 // zero block (or NaN -> treated as zero)
    if (!std::isfinite(amax)) return 254u;
    int biased = mxfp4_ceil_log2_div6(amax) + 127;
    if (biased < 0) biased = 0;
    if (biased > 254) biased = 254;
    return static_cast<uint8_t>(biased);
}

// Nearest E2M1 code (ties to even code). Preserves sign of zero.
inline uint8_t mxfp4_nearest_e2m1(float v) {
    const float a = std::fabs(v);
    uint8_t code;
    if      (a <= 0.25f) code = 0u;
    else if (a <  0.75f) code = 1u;
    else if (a <= 1.25f) code = 2u;
    else if (a <  1.75f) code = 3u;
    else if (a <= 2.5f)  code = 4u;
    else if (a <  3.5f)  code = 5u;
    else if (a <= 5.0f)  code = 6u;
    else                 code = 7u;
    if (std::signbit(v)) code |= 0x8u;
    return code;
}

// Quantizes n_elems (multiple of 32) FP32 values into packed MXFP4 blocks.
inline void quantize_mxfp4_g32(const float* src, size_t n_elems, Mxfp4Block32* dst) {
    const size_t n_blocks = n_elems / A7_MXFP4_GROUP_SIZE;
    for (size_t b = 0; b < n_blocks; ++b) {
        const float* g = src + b * A7_MXFP4_GROUP_SIZE;
        float amax = 0.0f;
        for (uint32_t i = 0; i < A7_MXFP4_GROUP_SIZE; ++i) {
            const float a = std::fabs(g[i]);
            if (a > amax) amax = a;   // NaNs ignored
        }
        Mxfp4Block32& blk = dst[b];
        blk.e8m0 = mxfp4_e8m0_from_amax(amax);
        const float scale = mxfp4_e8m0_to_f32(blk.e8m0);
        for (uint32_t j = 0; j < 16; ++j) {
            uint8_t q0 = 0u, q1 = 0u;
            if (amax > 0.0f) {
                q0 = mxfp4_nearest_e2m1(g[2 * j] / scale);
                q1 = mxfp4_nearest_e2m1(g[2 * j + 1] / scale);
            } else {
                if (std::signbit(g[2 * j])) q0 = 0x8u;
                if (std::signbit(g[2 * j + 1])) q1 = 0x8u;
            }
            blk.qs[j] = static_cast<uint8_t>((q0 & 0x0Fu) | ((q1 & 0x0Fu) << 4));
        }
    }
}

inline void dequantize_mxfp4_g32(const Mxfp4Block32* src, size_t n_blocks, float* dst) {
    for (size_t b = 0; b < n_blocks; ++b) {
        const float scale = mxfp4_e8m0_to_f32(src[b].e8m0);
        float* out = dst + b * A7_MXFP4_GROUP_SIZE;
        for (uint32_t j = 0; j < 16; ++j) {
            const uint8_t p = src[b].qs[j];
            out[2 * j]     = kMxfp4E2M1Lut[p & 0x0Fu] * scale;
            out[2 * j + 1] = kMxfp4E2M1Lut[p >> 4u]   * scale;
        }
    }
}

// Raw-byte accessors (the layout the Metal kernel sees).
inline const uint8_t* mxfp4_bytes(const Mxfp4Block32* p) {
    return reinterpret_cast<const uint8_t*>(p);
}

// Naive FP64-accumulated dequant GEMV reference. K multiple of 32.
inline void ref_mxfp4_g32_gemv_naive(
    const Mxfp4Block32* W, const uint16_t* x_f16, float* y_out, uint32_t M, uint32_t K)
{
    const uint32_t nb = K / A7_MXFP4_GROUP_SIZE;
    const uint8_t* Wb = mxfp4_bytes(W);
    for (uint32_t r = 0; r < M; ++r) {
        double acc = 0.0;
        for (uint32_t b = 0; b < nb; ++b) {
            const uint8_t* blk = Wb + (static_cast<size_t>(r) * nb + b) * A7_MXFP4_BLOCK_BYTES;
            const double scale = static_cast<double>(mxfp4_e8m0_to_f32(blk[0]));
            for (uint32_t j = 0; j < 16; ++j) {
                const uint8_t p = blk[1 + j];
                const double w0 = static_cast<double>(kMxfp4E2M1Lut[p & 0x0Fu]) * scale;
                const double w1 = static_cast<double>(kMxfp4E2M1Lut[p >> 4u])   * scale;
                const uint32_t k0 = b * A7_MXFP4_GROUP_SIZE + 2 * j;
                acc += w0 * static_cast<double>(f16_to_f32(x_f16[k0]));
                acc += w1 * static_cast<double>(f16_to_f32(x_f16[k0 + 1]));
            }
        }
        y_out[r] = static_cast<float>(acc);
    }
}

// Kernel-faithful simulation of a7_mxfp4_rows (byte loads, LUT, per-lane block
// ownership: lanes 0..15 -> even block, lanes 16..31 -> odd block, simd_sum).
inline void sim_mxfp4_rows(
    const uint8_t* W_bytes, size_t row0, uint32_t valid_rows,
    const uint16_t* x_f16, uint32_t nb, float out_rows[4])
{
    const uint8_t* row_ptr[4];
    for (uint32_t r = 0; r < 4; ++r) {
        const size_t row_idx = row0 + std::min(r, valid_rows - 1u);
        row_ptr[r] = W_bytes + row_idx * static_cast<size_t>(nb) * A7_MXFP4_BLOCK_BYTES;
    }
    float acc[4][32] = {};
    for (uint32_t b0 = 0; b0 < nb; b0 += 2u) {
        for (uint32_t lane = 0; lane < 32; ++lane) {
            const uint32_t half_id = lane >> 4u;
            const uint32_t j = lane & 15u;
            const bool active = (half_id == 0u) || ((b0 + 1u) < nb);
            if (!active) continue;
            const uint32_t k = b0 * A7_MXFP4_GROUP_SIZE + 2u * lane;
            const float x0 = f16_to_f32(x_f16[k]);
            const float x1 = f16_to_f32(x_f16[k + 1u]);
            const uint32_t b = b0 + half_id;
            for (uint32_t r = 0; r < 4; ++r) {
                const uint8_t* blk = row_ptr[r] + static_cast<size_t>(b) * A7_MXFP4_BLOCK_BYTES;
                const uint8_t packed = blk[1u + j];
                const float q0 = kMxfp4E2M1Lut[packed & 0x0Fu];
                const float q1 = kMxfp4E2M1Lut[packed >> 4u];
                const float dot_m = std::fma(q0, x0, q1 * x1);
                acc[r][lane] = std::fma(mxfp4_e8m0_to_f32(blk[0]), dot_m, acc[r][lane]);
            }
        }
    }
    for (uint32_t r = 0; r < 4; ++r) {
        float s = 0.0f;
        for (uint32_t lane = 0; lane < 32; ++lane) s += acc[r][lane];
        out_rows[r] = s;
    }
}

inline void sim_mxfp4_g32_gemv_f16(
    const Mxfp4Block32* W, const uint16_t* x_f16, uint16_t* y_f16, const Mxfp4GemvParams& p)
{
    const uint8_t* Wb = mxfp4_bytes(W);
    for (uint32_t base = 0; base < p.M; base += 4u) {
        const uint32_t valid = std::min(4u, p.M - base);
        float sums[4];
        sim_mxfp4_rows(Wb, base, valid, x_f16, p.num_blocks_per_row, sums);
        for (uint32_t r = 0; r < valid; ++r) y_f16[base + r] = f32_to_f16(sums[r]);
    }
}

// Kernel-faithful MXFP4 MUL_MAT_ID with GPU-side variable-K (active_k_ptr).
inline void sim_mxfp4_g32_moe_gemv_id_f16(
    const Mxfp4Block32* W_experts, const uint16_t* x_f16,
    const uint32_t* expert_ids, const float* expert_weights,
    uint16_t* y_f16, const Mxfp4MoeGemvParams& p, uint32_t active_k_value)
{
    const uint32_t ak = std::min(active_k_value, p.max_k);
    const uint8_t* Wb = mxfp4_bytes(W_experts);
    const size_t expert_rows = static_cast<size_t>(p.N); // sim_mxfp4_rows indexes ROWS (it multiplies by nb * 17 B)
    for (uint32_t k_slot = 0; k_slot < ak; ++k_slot) {
        const uint16_t* x_slot = p.x_is_per_expert ? (x_f16 + static_cast<size_t>(k_slot) * p.K) : x_f16;
        const size_t row_base = static_cast<size_t>(expert_ids[k_slot]) * expert_rows;
        for (uint32_t base = 0; base < p.N; base += 4u) {
            const uint32_t valid = std::min(4u, p.N - base);
            float sums[4];
            sim_mxfp4_rows(Wb, row_base + base, valid, x_slot, p.num_blocks_per_row, sums);
            const float w = p.apply_weights ? expert_weights[k_slot] : 1.0f;
            for (uint32_t r = 0; r < valid; ++r) {
                y_f16[static_cast<size_t>(k_slot) * p.N + base + r] = f32_to_f16(sums[r] * w);
            }
        }
    }
}

// -----------------------------------------------------------------------------
// Symmetric Q4_0 with group size 64 (4.50 bpw, stored in Q4G64Block with bias=0):
//   scale = amax / 7 (maps to symmetric codes -7..7), q = clamp(round(w/scale), -7, 7)
//   stored nibble = q + 8; dequant w = (nibble - 8) * scale.
// -----------------------------------------------------------------------------
inline void quantize_q4_0_g64(const float* src, size_t n_elems, Q4G64Block* dst) {
    const size_t n_blocks = n_elems / A7_Q4_GROUP_SIZE;
    for (size_t b = 0; b < n_blocks; ++b) {
        const float* g = src + b * A7_Q4_GROUP_SIZE;
        float amax = 0.0f;
        for (uint32_t i = 0; i < A7_Q4_GROUP_SIZE; ++i) amax = std::max(amax, std::fabs(g[i]));
        const uint16_t scale_h = f32_to_f16(amax / 7.0f);
        const float scale = f16_to_f32(scale_h);
        const float inv = (scale > 0.0f) ? 1.0f / scale : 0.0f;
        dst[b].scale = scale_h;
        dst[b].bias = f32_to_f16(0.0f);
        for (uint32_t j = 0; j < 32; ++j) {
            int q0 = static_cast<int>(std::nearbyint(g[2 * j] * inv));
            int q1 = static_cast<int>(std::nearbyint(g[2 * j + 1] * inv));
            q0 = std::max(-7, std::min(7, q0));
            q1 = std::max(-7, std::min(7, q1));
            dst[b].qs[j] = static_cast<uint8_t>(((q0 + 8) & 0x0F) | (((q1 + 8) & 0x0F) << 4));
        }
    }
}

inline void dequantize_q4_0_g64(const Q4G64Block* src, size_t n_blocks, float* dst) {
    for (size_t b = 0; b < n_blocks; ++b) {
        const float scale = f16_to_f32(src[b].scale);
        float* out = dst + b * A7_Q4_GROUP_SIZE;
        for (uint32_t j = 0; j < 32; ++j) {
            const uint8_t p = src[b].qs[j];
            out[2 * j]     = (static_cast<float>(p & 0x0Fu) - 8.0f) * scale;
            out[2 * j + 1] = (static_cast<float>(p >> 4u)   - 8.0f) * scale;
        }
    }
}

} // namespace a7

#endif // APPLE7_MXFP4_OPS_HPP
