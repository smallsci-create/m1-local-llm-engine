// ternary_lut_gemm.h
// Custom Multi-Token (M >= 3) Packed-Ternary Symmetric Split-(3+2) LUT GEMM
// Target: Apple7 M1 (<= 32 KB threadgroup memory, Metal 2.4, zero M3+/M5 features)
// Provenance: origin = CUSTOM | mechanism_novel = YES
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace tlut {

// Weight format constants (matches bounds.md 1.70 bpw stored / <=1.74 DS / <=1.72 Qwen)
static constexpr uint32_t GROUP_SIZE = 160;             // 160 trits per scale group
static constexpr uint32_t PAYLOAD_BYTES_PER_GROUP = 32; // 5 trits/byte base-3 (3^5 = 243 <= 255)
static constexpr uint32_t SCALE_BYTES_PER_GROUP = 2;    // 1x FP16 scale per 160 weights
static constexpr uint32_t TOTAL_BYTES_PER_GROUP = PAYLOAD_BYTES_PER_GROUP + SCALE_BYTES_PER_GROUP; // 34 B

// Multi-token LUT tile constants (Apple7 M1 <= 32 KB TG memory; <= 16 KB for 2x occupancy)
static constexpr uint32_t BK_SUB = 80;                  // 2 sub-tiles per 160-weight group
static constexpr uint32_t CHUNKS_PER_SUB = 16;          // 16 x 5-trit chunks = 80 weights
static constexpr uint32_t LUT3_ENTRIES = 14;            // sign-symmetric 3-trit LUT (0..13; >13 negated)
static constexpr uint32_t LUT2_ENTRIES = 5;             // sign-symmetric 2-trit LUT (0..4; >4 negated)
static constexpr uint32_t CHUNK_HALF_STRIDE = 22;       // 14 + 5 + 3 pad = 22 halfs = 44 B (11 banks, gcd(11,32)=1)
static constexpr uint32_t BYTES_PER_TOKEN = CHUNKS_PER_SUB * CHUNK_HALF_STRIDE * 2; // 704 B / token
static constexpr uint32_t BN_ROWS_PER_TG = 16;          // 8 simdgroups x 2 rows/simdgroup (16 lanes/row)
static constexpr uint32_t SG_PER_TG = 8;
static constexpr uint32_t THREADS_PER_TG = 256;
static constexpr uint32_t APPLE7_MAX_TG_BYTES = 32768;
static constexpr uint32_t APPLE7_2X_OCC_TG_BYTES = 16384;

// Shared Metal / Host parameter block (exact 24-byte layout)
struct TernaryGemmParams {
    uint32_t M;          // number of tokens
    uint32_t N;          // output features (rows of W)
    uint32_t K;          // input features (unpadded cols of W)
    uint32_t K_pad;      // ceil(K / 160) * 160
    uint32_t num_groups; // K_pad / 160
    uint32_t reserved;   // 0 (for 8-byte alignment)
};

static inline uint32_t pad_k(uint32_t K) {
    return ((K + GROUP_SIZE - 1) / GROUP_SIZE) * GROUP_SIZE;
}

static inline uint64_t weight_bytes(uint32_t N, uint32_t K) {
    uint32_t kp = pad_k(K);
    return static_cast<uint64_t>(N) * (kp / GROUP_SIZE) * TOTAL_BYTES_PER_GROUP;
}

static inline double compute_bpw(uint32_t N, uint32_t K) {
    return (static_cast<double>(weight_bytes(N, K)) * 8.0) /
           (static_cast<double>(N) * static_cast<double>(K));
}

// Kernel specialization selection and exact static TG bytes on Apple7 M1
static inline uint32_t select_bm_cap(uint32_t M) {
    if (M <= 2) return 0;  // Path A: register-only GEMV (0 B TG)
    if (M <= 4) return 4;  // Path B: ternary_lut_gemm_m4
    if (M <= 8) return 8;  // Path B: ternary_lut_gemm_m8
    return 16;             // Path B: ternary_lut_gemm_m16 (tiled in slabs of 16 for M > 16)
}

static inline uint32_t static_tg_bytes_for_m(uint32_t M) {
    return select_bm_cap(M) * BYTES_PER_TOKEN;
}

// Portable IEEE-754 binary16 <-> binary32 conversion (no host F16C requirement)
static inline uint16_t f32_to_f16(float f) {
    uint32_t x;
    std::memcpy(&x, &f, sizeof(x));
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x007FFFFFu;

    if (((x >> 23) & 0xFFu) == 0xFFu) {
        // Inf or NaN
        return static_cast<uint16_t>(sign | 0x7C00u | (mant ? 0x0200u : 0u));
    }
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant |= 0x00800000u;
        uint32_t shift = static_cast<uint32_t>(14 - exp);
        uint32_t half_mant = mant >> shift;
        uint32_t rem = mant & ((1u << shift) - 1u);
        uint32_t half_bit = 1u << (shift - 1u);
        if (rem > half_bit || (rem == half_bit && (half_mant & 1u))) {
            half_mant++;
        }
        return static_cast<uint16_t>(sign | half_mant);
    }
    if (exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    // Round to nearest even
    uint32_t round_bit = 0x00001000u;
    uint32_t rem = mant & 0x00001FFFu;
    uint32_t h_mant = mant >> 13;
    if (rem > round_bit || (rem == round_bit && (h_mant & 1u))) {
        h_mant++;
        if (h_mant == 0x0400u) {
            h_mant = 0;
            exp++;
            if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
        }
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | h_mant);
}

static inline float f16_to_f32(uint16_t h) {
    uint32_t sign = (static_cast<uint32_t>(h & 0x8000u)) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t out = 0;
    if (exp == 0) {
        if (mant == 0) {
            out = sign;
        } else {
            // Subnormal
            exp = 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x03FFu;
            out = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &out, sizeof(f));
    return f;
}

static inline float round_f16(float x) {
    return f16_to_f32(f32_to_f16(x));
}

// Division-free base-3 Split-(3+2): exact for all b in [0, 242]
// b = d0 + 3*d1 + 9*(d2 + 3*d3 + 9*d4), d_i = t_i + 1 in {0, 1, 2}
static inline void split_base3_byte(uint8_t b, uint32_t& b_hi, uint32_t& b_lo) {
    b_hi = (static_cast<uint32_t>(b) * 57u) >> 9; // exact floor(b / 9) for b <= 242
    b_lo = static_cast<uint32_t>(b) - b_hi * 9u;  // exact b % 9
}

// Pack one row of K trits in {-1, 0, +1} into K_pad / 5 bytes (tail padded with 0 trits)
static inline void pack_ternary_row(const int8_t* trits, uint32_t K, uint32_t K_pad, uint8_t* out_packed) {
    uint32_t nbytes = K_pad / 5;
    for (uint32_t c = 0; c < nbytes; ++c) {
        uint32_t base = c * 5;
        uint32_t v = 0;
        uint32_t mult = 1;
        for (uint32_t i = 0; i < 5; ++i) {
            int8_t t = (base + i < K) ? trits[base + i] : 0;
            uint32_t d = static_cast<uint32_t>(t + 1); // 0, 1, 2
            v += d * mult;
            mult *= 3;
        }
        out_packed[c] = static_cast<uint8_t>(v);
    }
}

// Unpack one row of K_pad / 5 bytes back into K trits in {-1, 0, +1}
static inline void unpack_ternary_row(const uint8_t* packed, uint32_t K, uint32_t K_pad, int8_t* out_trits) {
    uint32_t nbytes = K_pad / 5;
    for (uint32_t c = 0; c < nbytes; ++c) {
        uint32_t v = packed[c];
        uint32_t base = c * 5;
        for (uint32_t i = 0; i < 5; ++i) {
            uint32_t q = (v * 171u) >> 9; // exact floor(v / 3) for v <= 242
            uint32_t d = v - q * 3u;
            v = q;
            if (base + i < K) {
                out_trits[base + i] = static_cast<int8_t>(static_cast<int32_t>(d) - 1);
            }
        }
    }
}

// BitNet b1.58 absmean group-160 ternary quantization for one row
static inline void quantize_row_absmean(
    const float* w_row, uint32_t K, uint32_t K_pad,
    uint8_t* out_packed, uint16_t* out_scales_f16)
{
    uint32_t num_groups = K_pad / GROUP_SIZE;
    std::vector<int8_t> trits(K, 0);
    for (uint32_t g = 0; g < num_groups; ++g) {
        uint32_t k0 = g * GROUP_SIZE;
        uint32_t k1 = std::min(k0 + GROUP_SIZE, K);
        double sum_abs = 0.0;
        for (uint32_t k = k0; k < k1; ++k) sum_abs += std::fabs(w_row[k]);
        float mean_abs = (k1 > k0) ? static_cast<float>(sum_abs / (k1 - k0)) : 0.0f;
        uint16_t s16 = f32_to_f16(mean_abs);
        out_scales_f16[g] = s16;
        float s = f16_to_f32(s16);
        float inv_s = (s > 1e-8f) ? (1.0f / s) : 0.0f;
        for (uint32_t k = k0; k < k1; ++k) {
            float q = std::round(w_row[k] * inv_s);
            if (q > 1.0f) q = 1.0f;
            if (q < -1.0f) q = -1.0f;
            trits[k] = static_cast<int8_t>(q);
        }
    }
    pack_ternary_row(trits.data(), K, K_pad, out_packed);
}

// Naive FP32 reference: Y[m, n] = sum_k (scale[n, k/160] * trit[n, k]) * X_f16[m, k]
static inline void cpu_gemm_naive_f32(
    const uint16_t* X_f16,       // [M, K] row-major FP16
    const uint8_t* W_packed,     // [N, num_groups * 32]
    const uint16_t* W_scales,    // [N, num_groups] FP16
    float* Y_out,                // [M, N] row-major FP32
    uint32_t M, uint32_t N, uint32_t K)
{
    uint32_t kp = pad_k(K);
    uint32_t ng = kp / GROUP_SIZE;
    std::vector<int8_t> trits(K);
    for (uint32_t n = 0; n < N; ++n) {
        unpack_ternary_row(W_packed + static_cast<size_t>(n) * ng * 32, K, kp, trits.data());
        for (uint32_t m = 0; m < M; ++m) {
            const uint16_t* xm = X_f16 + static_cast<size_t>(m) * K;
            float acc = 0.0f;
            for (uint32_t g = 0; g < ng; ++g) {
                float s = f16_to_f32(W_scales[static_cast<size_t>(n) * ng + g]);
                uint32_t k0 = g * GROUP_SIZE;
                uint32_t k1 = std::min(k0 + GROUP_SIZE, K);
                float gacc = 0.0f;
                for (uint32_t k = k0; k < k1; ++k) {
                    int8_t t = trits[k];
                    if (t != 0) {
                        gacc += (t > 0 ? f16_to_f32(xm[k]) : -f16_to_f32(xm[k]));
                    }
                }
                acc += gacc * s;
            }
            Y_out[static_cast<size_t>(m) * N + n] = acc;
        }
    }
}

// Build sign-symmetric Split-(3+2) LUT for one 5-element activation chunk (x0..x4)
// lut3[0..13] holds 3-trit combinations for (x2,x3,x4); idx > 13 => -lut3[26 - idx]
// lut2[0..4]  holds 2-trit combinations for (x0,x1);    idx > 4  => -lut2[8 - idx]
static inline void build_split_sym_lut(
    float x0, float x1, float x2, float x3, float x4,
    float* lut3, float* lut2, bool simulate_fp16_lut)
{
    auto q = [simulate_fp16_lut](float v) -> float {
        return simulate_fp16_lut ? round_f16(v) : v;
    };
    // 2-trit symmetric LUT: idx2 = (t0+1) + 3*(t1+1) in 0..4
    // 0: (-1,-1), 1: (0,-1), 2: (+1,-1), 3: (-1,0), 4: (0,0)
    lut2[0] = q(-x0 - x1);
    lut2[1] = q(-x1);
    lut2[2] = q( x0 - x1);
    lut2[3] = q(-x0);
    lut2[4] = 0.0f;

    // 3-trit symmetric LUT: idx3 = (t2+1) + 3*(t3+1) + 9*(t4+1) in 0..13
    float m2_m3 = -x2 - x3;
    float p2_m3 =  x2 - x3;
    float m2_p3 = -x2 + x3;
    float p2_p3 =  x2 + x3;

    // t4 = -1 (indices 0..8)
    lut3[0]  = q(m2_m3 - x4); // (-1,-1,-1)
    lut3[1]  = q(-x3   - x4); // ( 0,-1,-1)
    lut3[2]  = q(p2_m3 - x4); // (+1,-1,-1)
    lut3[3]  = q(-x2   - x4); // (-1, 0,-1)
    lut3[4]  = q(      - x4); // ( 0, 0,-1)
    lut3[5]  = q( x2   - x4); // (+1, 0,-1)
    lut3[6]  = q(m2_p3 - x4); // (-1,+1,-1)
    lut3[7]  = q( x3   - x4); // ( 0,+1,-1)
    lut3[8]  = q(p2_p3 - x4); // (+1,+1,-1)
    // t4 = 0, t3 = -1 (indices 9..11)
    lut3[9]  = q(m2_m3);      // (-1,-1, 0)
    lut3[10] = q(-x3);        // ( 0,-1, 0)
    lut3[11] = q(p2_m3);      // (+1,-1, 0)
    // t4 = 0, t3 = 0 (indices 12..13)
    lut3[12] = q(-x2);        // (-1, 0, 0)
    lut3[13] = 0.0f;          // ( 0, 0, 0)
}

// Exact algorithmic CPU mirror of the Metal TLUT-M3+ kernel
static inline void cpu_gemm_tlut_sim(
    const uint16_t* X_f16,       // [M, K] row-major FP16
    const uint8_t* W_packed,     // [N, num_groups * 32]
    const uint16_t* W_scales,    // [N, num_groups] FP16
    float* Y_out,                // [M, N] row-major FP32
    uint32_t M, uint32_t N, uint32_t K,
    bool simulate_fp16_lut = true)
{
    uint32_t kp = pad_k(K);
    uint32_t ng = kp / GROUP_SIZE;
    std::fill(Y_out, Y_out + static_cast<size_t>(M) * N, 0.0f);

    // Tile M in slabs of up to 16 tokens (exact match to BM_CAP = 16)
    for (uint32_t m_slab = 0; m_slab < M; m_slab += 16) {
        uint32_t bm = std::min(16u, M - m_slab);
        // Threadgroup LUT buffer: [bm][16][22]
        std::vector<float> tg_lut(static_cast<size_t>(bm) * CHUNKS_PER_SUB * CHUNK_HALF_STRIDE, 0.0f);

        for (uint32_t g = 0; g < ng; ++g) {
            std::vector<float> grp_acc(static_cast<size_t>(bm) * N, 0.0f);

            for (uint32_t sub = 0; sub < 2; ++sub) {
                // Phase 1: Build symmetric Split-(3+2) LUT for all bm tokens x 16 chunks
                for (uint32_t m = 0; m < bm; ++m) {
                    const uint16_t* xm = X_f16 + static_cast<size_t>(m_slab + m) * K;
                    for (uint32_t c = 0; c < CHUNKS_PER_SUB; ++c) {
                        uint32_t k_base = g * GROUP_SIZE + sub * BK_SUB + c * 5;
                        float x0 = (k_base + 0 < K) ? f16_to_f32(xm[k_base + 0]) : 0.0f;
                        float x1 = (k_base + 1 < K) ? f16_to_f32(xm[k_base + 1]) : 0.0f;
                        float x2 = (k_base + 2 < K) ? f16_to_f32(xm[k_base + 2]) : 0.0f;
                        float x3 = (k_base + 3 < K) ? f16_to_f32(xm[k_base + 3]) : 0.0f;
                        float x4 = (k_base + 4 < K) ? f16_to_f32(xm[k_base + 4]) : 0.0f;
                        float* dst = tg_lut.data() +
                            (static_cast<size_t>(m) * CHUNKS_PER_SUB + c) * CHUNK_HALF_STRIDE;
                        build_split_sym_lut(x0, x1, x2, x3, x4, dst, dst + LUT3_ENTRIES, simulate_fp16_lut);
                    }
                }

                // Phase 2: Weight-once, multi-token LUT accumulation
                for (uint32_t n = 0; n < N; ++n) {
                    const uint8_t* w_sub = W_packed + (static_cast<size_t>(n) * ng + g) * 32 + sub * 16;
                    for (uint32_t c = 0; c < CHUNKS_PER_SUB; ++c) {
                        uint32_t b_hi, b_lo;
                        split_base3_byte(w_sub[c], b_hi, b_lo);
                        float s3 = (b_hi > 13u) ? -1.0f : 1.0f;
                        uint32_t u3 = (b_hi > 13u) ? (26u - b_hi) : b_hi;
                        float s2 = (b_lo > 4u) ? -1.0f : 1.0f;
                        uint32_t u2 = (b_lo > 4u) ? (8u - b_lo) : b_lo;

                        for (uint32_t m = 0; m < bm; ++m) {
                            const float* src = tg_lut.data() +
                                (static_cast<size_t>(m) * CHUNKS_PER_SUB + c) * CHUNK_HALF_STRIDE;
                            float v = s3 * src[u3] + s2 * src[LUT3_ENTRIES + u2];
                            grp_acc[static_cast<size_t>(m) * N + n] += v;
                        }
                    }
                }
            }

            // Scale once per 160-weight group
            for (uint32_t n = 0; n < N; ++n) {
                float s = f16_to_f32(W_scales[static_cast<size_t>(n) * ng + g]);
                for (uint32_t m = 0; m < bm; ++m) {
                    Y_out[static_cast<size_t>(m_slab + m) * N + n] +=
                        grp_acc[static_cast<size_t>(m) * N + n] * s;
                }
            }
        }
    }
}

} // namespace tlut
