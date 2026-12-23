// two_stage_lm_head.h -- Candidate #10 (Two-Stage Coarse-to-Fine LM Head)
// Wave 5 Cycle 1, Arithmetic Inventor (AL-2)
// Provenance:
//   origin: CUSTOM
//   mechanism_novel: YES
//   hardware_timings: PENDING_M1
//
// Implements exact CPU reference & byte accounting for DeepSeek-V2-Lite
// (V = 102,400, D = 2,048, M = 2,048 Stage-2 shortlist):
//   - Variant 10a (Primary): r = 256 SVD factored coarse head (U, V in Q4_G64)
//       + Stage-2 exact Q4_G64 re-scoring on top-M rows (17,399,808 B/tok).
//   - Variant 10b (Full-rank fallback): EXP-010 5-trit/byte group-160 ternary
//       coarse head (K padded to 2,080, 1.7265625 bpw) + Stage-2 exact Q4_G64
//       re-scoring on top-M rows (47,620,096 B/tok).

#ifndef TWO_STAGE_LM_HEAD_H
#define TWO_STAGE_LM_HEAD_H

#include "q4_types.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <utility>
#include <vector>

namespace lmhead {

static constexpr uint32_t kDSVocab      = 102400u;
static constexpr uint32_t kDSHidden     = 2048u;
static constexpr uint32_t kDSRank10a    = 256u;
static constexpr uint32_t kDSShortlistM = 2048u;
static constexpr uint32_t kQ4Group      = A7_Q4_GROUP_SIZE;       // 64
static constexpr uint32_t kTernaryGroup = A7_TERNARY_GROUP_SIZE;  // 160
static constexpr uint32_t kTritsPerByte = 5u;
static constexpr uint32_t kBytesPerTernaryGroup = kTernaryGroup / kTritsPerByte; // 32

static_assert(sizeof(Q4G64Block) == 36, "Q4G64Block must be 36 bytes");

// -----------------------------------------------------------------------------
// IEEE-754 binary16 <-> binary32 software conversion (exact round-to-nearest-even)
// -----------------------------------------------------------------------------
inline uint16_t float_to_f16(float f) {
    uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(bits));
    const uint32_t sign = (bits >> 16) & 0x8000u;
    const int32_t  exp  = static_cast<int32_t>((bits >> 23) & 0xFFu) - 127;
    uint32_t       mant = bits & 0x007FFFFFu;

    if (exp == 128) { // Inf or NaN
        return static_cast<uint16_t>(sign | 0x7C00u | (mant ? 0x0200u : 0u));
    }
    if (exp > 15) { // Overflow to max finite f16 (65504) or inf
        return static_cast<uint16_t>(sign | 0x7BFFu);
    }
    if (exp < -14) { // Subnormal or underflow
        if (exp < -24) return static_cast<uint16_t>(sign);
        mant |= 0x00800000u;
        const uint32_t shift = static_cast<uint32_t>(-14 - exp + 13);
        const uint32_t half_lsb = 1u << (shift - 1u);
        const uint32_t rounded = (mant + half_lsb + ((mant >> shift) & 1u)) >> shift;
        return static_cast<uint16_t>(sign | rounded);
    }
    const uint32_t round_bit = 0x00001000u;
    const uint32_t lsb = (mant >> 13) & 1u;
    mant += (round_bit - 1u) + lsb;
    int32_t h_exp = exp + 15;
    if (mant & 0x00800000u) {
        mant = 0;
        ++h_exp;
        if (h_exp >= 31) return static_cast<uint16_t>(sign | 0x7BFFu);
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(h_exp) << 10) | (mant >> 13));
}

inline float f16_to_float(uint16_t h) {
    const uint32_t sign = (static_cast<uint32_t>(h & 0x8000u)) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            uint32_t m = mant;
            int32_t e = -14;
            while ((m & 0x0400u) == 0) {
                m <<= 1;
                --e;
            }
            m &= 0x03FFu;
            bits = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

// -----------------------------------------------------------------------------
// Exact byte accounting matching /workspace/custom-algo-lab/bounds.md §C1.2
// -----------------------------------------------------------------------------
struct ByteAccounting {
    uint64_t full_q4_bytes;
    uint64_t stage2_q4_bytes;
    uint64_t v10a_u_bytes;
    uint64_t v10a_v_bytes;
    uint64_t v10a_coarse_bytes;
    uint64_t v10a_total_bytes;
    uint64_t v10a_saved_bytes;
    double   v10a_coarse_bpw;
    double   v10a_reduction_pct;

    uint32_t v10b_k_pad;
    uint32_t v10b_groups_per_row;
    uint64_t v10b_row_bytes;
    uint64_t v10b_coarse_bytes;
    uint64_t v10b_total_bytes;
    uint64_t v10b_saved_bytes;
    double   v10b_coarse_bpw;
    double   v10b_reduction_pct;
};

inline uint32_t pad_k_ternary(uint32_t K) {
    return ((K + kTernaryGroup - 1u) / kTernaryGroup) * kTernaryGroup;
}

inline ByteAccounting compute_byte_accounting(uint32_t V, uint32_t D, uint32_t M, uint32_t r) {
    ByteAccounting b{};
    const uint64_t blocks_d = (D + kQ4Group - 1u) / kQ4Group;
    const uint64_t blocks_r = (r + kQ4Group - 1u) / kQ4Group;
    const uint64_t row_q4_bytes = blocks_d * sizeof(Q4G64Block);

    b.full_q4_bytes   = static_cast<uint64_t>(V) * row_q4_bytes;
    b.stage2_q4_bytes = static_cast<uint64_t>(M) * row_q4_bytes;

    // 10a: U_T is r x D, V_mat is V x r, both Q4_G64
    b.v10a_u_bytes      = static_cast<uint64_t>(r) * blocks_d * sizeof(Q4G64Block);
    b.v10a_v_bytes      = static_cast<uint64_t>(V) * blocks_r * sizeof(Q4G64Block);
    b.v10a_coarse_bytes = b.v10a_u_bytes + b.v10a_v_bytes;
    b.v10a_total_bytes  = b.v10a_coarse_bytes + b.stage2_q4_bytes;
    b.v10a_saved_bytes  = (b.full_q4_bytes > b.v10a_total_bytes) ? (b.full_q4_bytes - b.v10a_total_bytes) : 0;
    b.v10a_coarse_bpw   = static_cast<double>(b.v10a_coarse_bytes) * 8.0 /
                          (static_cast<double>(V) * static_cast<double>(D));
    b.v10a_reduction_pct = 100.0 * static_cast<double>(b.v10a_saved_bytes) /
                           static_cast<double>(b.full_q4_bytes);

    // 10b: EXP-010 5 trits/byte + FP16 scale per 160 weights (split-scale SoA, 34 B/group)
    b.v10b_k_pad          = pad_k_ternary(D);
    b.v10b_groups_per_row = b.v10b_k_pad / kTernaryGroup;
    b.v10b_row_bytes      = static_cast<uint64_t>(b.v10b_groups_per_row) * (kBytesPerTernaryGroup + sizeof(uint16_t));
    b.v10b_coarse_bytes   = static_cast<uint64_t>(V) * b.v10b_row_bytes;
    b.v10b_total_bytes    = b.v10b_coarse_bytes + b.stage2_q4_bytes;
    b.v10b_saved_bytes    = (b.full_q4_bytes > b.v10b_total_bytes) ? (b.full_q4_bytes - b.v10b_total_bytes) : 0;
    b.v10b_coarse_bpw     = static_cast<double>(b.v10b_coarse_bytes) * 8.0 /
                            (static_cast<double>(V) * static_cast<double>(D));
    b.v10b_reduction_pct  = 100.0 * static_cast<double>(b.v10b_saved_bytes) /
                            static_cast<double>(b.full_q4_bytes);
    return b;
}

// -----------------------------------------------------------------------------
// Q4_G64 affine packing, dequantization, and exact GEMV (matching q4_types.h)
//   w[i] = float(q[i]) * float(scale) + float(bias), q[i] in [0..15]
//   low nibble  (qs[j] & 0x0F) = element 2*j
//   high nibble (qs[j] >> 4)   = element 2*j + 1
// -----------------------------------------------------------------------------
struct Q4Matrix {
    uint32_t rows = 0;
    uint32_t cols = 0;
    uint32_t blocks_per_row = 0;
    std::vector<Q4G64Block> blocks;
};

inline Q4Matrix quantize_q4_g64(const float* W, uint32_t rows, uint32_t cols) {
    Q4Matrix M;
    M.rows = rows;
    M.cols = cols;
    M.blocks_per_row = (cols + kQ4Group - 1u) / kQ4Group;
    M.blocks.resize(static_cast<size_t>(rows) * M.blocks_per_row);

    for (uint32_t r = 0; r < rows; ++r) {
        const float* row = W + static_cast<size_t>(r) * cols;
        for (uint32_t b = 0; b < M.blocks_per_row; ++b) {
            const uint32_t c0 = b * kQ4Group;
            float vmin = std::numeric_limits<float>::infinity();
            float vmax = -std::numeric_limits<float>::infinity();
            for (uint32_t i = 0; i < kQ4Group; ++i) {
                const float v = (c0 + i < cols) ? row[c0 + i] : 0.0f;
                if (v < vmin) vmin = v;
                if (v > vmax) vmax = v;
            }
            const float range = vmax - vmin;
            const float scale_f = (range > 1e-12f) ? (range / 15.0f) : 0.0f;
            Q4G64Block blk{};
            blk.scale = float_to_f16(scale_f);
            blk.bias  = float_to_f16(vmin);
            const float s = f16_to_float(blk.scale);
            const float bi = f16_to_float(blk.bias);
            const float inv_s = (s > 0.0f) ? (1.0f / s) : 0.0f;

            for (uint32_t j = 0; j < 32u; ++j) {
                const uint32_t idx0 = c0 + 2u * j;
                const uint32_t idx1 = idx0 + 1u;
                const float v0 = (idx0 < cols) ? row[idx0] : 0.0f;
                const float v1 = (idx1 < cols) ? row[idx1] : 0.0f;
                int q0 = (inv_s > 0.0f) ? static_cast<int>(std::lrint((v0 - bi) * inv_s)) : 0;
                int q1 = (inv_s > 0.0f) ? static_cast<int>(std::lrint((v1 - bi) * inv_s)) : 0;
                q0 = std::max(0, std::min(15, q0));
                q1 = std::max(0, std::min(15, q1));
                blk.qs[j] = static_cast<uint8_t>((q0 & 0x0F) | ((q1 & 0x0F) << 4));
            }
            M.blocks[static_cast<size_t>(r) * M.blocks_per_row + b] = blk;
        }
    }
    return M;
}

inline std::vector<float> dequantize_q4_g64(const Q4Matrix& M) {
    std::vector<float> out(static_cast<size_t>(M.rows) * M.cols, 0.0f);
    for (uint32_t r = 0; r < M.rows; ++r) {
        float* row = out.data() + static_cast<size_t>(r) * M.cols;
        for (uint32_t b = 0; b < M.blocks_per_row; ++b) {
            const Q4G64Block& blk = M.blocks[static_cast<size_t>(r) * M.blocks_per_row + b];
            const float s  = f16_to_float(blk.scale);
            const float bi = f16_to_float(blk.bias);
            const uint32_t c0 = b * kQ4Group;
            for (uint32_t j = 0; j < 32u; ++j) {
                const uint8_t packed = blk.qs[j];
                const uint32_t idx0 = c0 + 2u * j;
                const uint32_t idx1 = idx0 + 1u;
                if (idx0 < M.cols) row[idx0] = static_cast<float>(packed & 0x0Fu) * s + bi;
                if (idx1 < M.cols) row[idx1] = static_cast<float>(packed >> 4) * s + bi;
            }
        }
    }
    return out;
}

inline float q4_g64_row_dot(const Q4Matrix& M, uint32_t row, const float* x) {
    const Q4G64Block* rblks = M.blocks.data() + static_cast<size_t>(row) * M.blocks_per_row;
    float total = 0.0f;
    for (uint32_t b = 0; b < M.blocks_per_row; ++b) {
        const Q4G64Block& blk = rblks[b];
        const float s  = f16_to_float(blk.scale);
        const float bi = f16_to_float(blk.bias);
        const uint32_t c0 = b * kQ4Group;
        float q_dot = 0.0f;
        float x_sum = 0.0f;
        for (uint32_t j = 0; j < 32u; ++j) {
            const uint8_t packed = blk.qs[j];
            const uint32_t idx0 = c0 + 2u * j;
            const uint32_t idx1 = idx0 + 1u;
            const float x0 = (idx0 < M.cols) ? x[idx0] : 0.0f;
            const float x1 = (idx1 < M.cols) ? x[idx1] : 0.0f;
            q_dot += static_cast<float>(packed & 0x0Fu) * x0 + static_cast<float>(packed >> 4) * x1;
            x_sum += x0 + x1;
        }
        total += s * q_dot + bi * x_sum;
    }
    return total;
}

inline std::vector<float> q4_g64_gemv(const Q4Matrix& M, const float* x) {
    std::vector<float> y(M.rows, 0.0f);
    for (uint32_t r = 0; r < M.rows; ++r) {
        y[r] = q4_g64_row_dot(M, r, x);
    }
    return y;
}

// -----------------------------------------------------------------------------
// EXP-010 Ternary Matrix (5 trits/byte, base-3, split-scale SoA per 160 weights)
//   K_pad = ceil(cols / 160) * 160
//   For K = 2048 -> K_pad = 2080 -> 13 groups -> 416 B trits + 26 B scales = 442 B/row
// -----------------------------------------------------------------------------
struct TernaryExp010Matrix {
    uint32_t rows = 0;
    uint32_t cols = 0;
    uint32_t k_pad = 0;
    uint32_t groups_per_row = 0;
    std::vector<uint8_t>  qs;     // rows * groups_per_row * 32 bytes
    std::vector<uint16_t> scales; // rows * groups_per_row FP16 scales
};

inline uint8_t pack_5_trits(int8_t t0, int8_t t1, int8_t t2, int8_t t3, int8_t t4) {
    const uint32_t d0 = static_cast<uint32_t>(t0 + 1);
    const uint32_t d1 = static_cast<uint32_t>(t1 + 1);
    const uint32_t d2 = static_cast<uint32_t>(t2 + 1);
    const uint32_t d3 = static_cast<uint32_t>(t3 + 1);
    const uint32_t d4 = static_cast<uint32_t>(t4 + 1);
    return static_cast<uint8_t>(d0 + 3u * d1 + 9u * d2 + 27u * d3 + 81u * d4);
}

inline void unpack_5_trits(uint8_t b, int8_t out[5]) {
    uint32_t v = b;
    for (int i = 0; i < 5; ++i) {
        out[i] = static_cast<int8_t>(v % 3u) - 1;
        v /= 3u;
    }
}

inline TernaryExp010Matrix quantize_ternary_exp010(const float* W, uint32_t rows, uint32_t cols) {
    TernaryExp010Matrix T;
    T.rows = rows;
    T.cols = cols;
    T.k_pad = pad_k_ternary(cols);
    T.groups_per_row = T.k_pad / kTernaryGroup;
    T.qs.assign(static_cast<size_t>(rows) * T.groups_per_row * kBytesPerTernaryGroup, 121u); // all zeros
    T.scales.assign(static_cast<size_t>(rows) * T.groups_per_row, 0u);

    for (uint32_t r = 0; r < rows; ++r) {
        const float* row = W + static_cast<size_t>(r) * cols;
        for (uint32_t g = 0; g < T.groups_per_row; ++g) {
            const uint32_t c0 = g * kTernaryGroup;
            // Absmean scaling (BitNet / EXP-010 standard): threshold = 0.5 * mean(|w|)
            // then optimal least-squares scale = sum(t_i * w_i) / sum(t_i^2)
            float abs_sum = 0.0f;
            uint32_t valid = 0;
            for (uint32_t i = 0; i < kTernaryGroup; ++i) {
                if (c0 + i < cols) {
                    abs_sum += std::fabs(row[c0 + i]);
                    ++valid;
                }
            }
            const float thresh = (valid > 0) ? (0.5f * abs_sum / static_cast<float>(valid)) : 0.0f;

            int8_t trits[kTernaryGroup];
            float num = 0.0f;
            float den = 0.0f;
            for (uint32_t i = 0; i < kTernaryGroup; ++i) {
                if (c0 + i < cols) {
                    const float w = row[c0 + i];
                    int8_t t = 0;
                    if (w > thresh) t = 1;
                    else if (w < -thresh) t = -1;
                    trits[i] = t;
                    num += static_cast<float>(t) * w;
                    den += static_cast<float>(t * t);
                } else {
                    trits[i] = 0;
                }
            }
            const float scale_f = (den > 0.0f) ? (num / den) : 0.0f;
            const size_t g_idx = static_cast<size_t>(r) * T.groups_per_row + g;
            T.scales[g_idx] = float_to_f16(scale_f);
            uint8_t* dst = T.qs.data() + g_idx * kBytesPerTernaryGroup;
            for (uint32_t b = 0; b < kBytesPerTernaryGroup; ++b) {
                dst[b] = pack_5_trits(
                    trits[5u * b + 0u], trits[5u * b + 1u], trits[5u * b + 2u],
                    trits[5u * b + 3u], trits[5u * b + 4u]);
            }
        }
    }
    return T;
}

inline std::vector<float> dequantize_ternary_exp010(const TernaryExp010Matrix& T) {
    std::vector<float> out(static_cast<size_t>(T.rows) * T.cols, 0.0f);
    for (uint32_t r = 0; r < T.rows; ++r) {
        float* row = out.data() + static_cast<size_t>(r) * T.cols;
        for (uint32_t g = 0; g < T.groups_per_row; ++g) {
            const size_t g_idx = static_cast<size_t>(r) * T.groups_per_row + g;
            const float s = f16_to_float(T.scales[g_idx]);
            const uint8_t* src = T.qs.data() + g_idx * kBytesPerTernaryGroup;
            const uint32_t c0 = g * kTernaryGroup;
            for (uint32_t b = 0; b < kBytesPerTernaryGroup; ++b) {
                int8_t trits[5];
                unpack_5_trits(src[b], trits);
                for (uint32_t k = 0; k < 5u; ++k) {
                    const uint32_t col = c0 + 5u * b + k;
                    if (col < T.cols) row[col] = static_cast<float>(trits[k]) * s;
                }
            }
        }
    }
    return out;
}

inline std::vector<float> ternary_exp010_gemv(const TernaryExp010Matrix& T, const float* x) {
    std::vector<float> y(T.rows, 0.0f);
    for (uint32_t r = 0; r < T.rows; ++r) {
        float acc = 0.0f;
        for (uint32_t g = 0; g < T.groups_per_row; ++g) {
            const size_t g_idx = static_cast<size_t>(r) * T.groups_per_row + g;
            const float s = f16_to_float(T.scales[g_idx]);
            const uint8_t* src = T.qs.data() + g_idx * kBytesPerTernaryGroup;
            const uint32_t c0 = g * kTernaryGroup;
            float gdot = 0.0f;
            for (uint32_t b = 0; b < kBytesPerTernaryGroup; ++b) {
                int8_t trits[5];
                unpack_5_trits(src[b], trits);
                for (uint32_t k = 0; k < 5u; ++k) {
                    const uint32_t col = c0 + 5u * b + k;
                    if (col < T.cols && trits[k] != 0) {
                        gdot += (trits[k] > 0) ? x[col] : -x[col];
                    }
                }
            }
            acc += s * gdot;
        }
        y[r] = acc;
    }
    return y;
}

// -----------------------------------------------------------------------------
// Deterministic Top-M selection (descending by score, ascending by row_id tie-break)
// -----------------------------------------------------------------------------
inline std::vector<uint32_t> select_top_m_indices(const std::vector<float>& scores, uint32_t M) {
    const uint32_t V = static_cast<uint32_t>(scores.size());
    const uint32_t k = std::min(M, V);
    std::vector<uint32_t> idx(V);
    std::iota(idx.begin(), idx.end(), 0u);

    auto cmp = [&](uint32_t a, uint32_t b) {
        if (scores[a] != scores[b]) return scores[a] > scores[b];
        return a < b;
    };
    if (k < V) {
        std::nth_element(idx.begin(), idx.begin() + k, idx.end(), cmp);
        idx.resize(k);
    }
    std::sort(idx.begin(), idx.end(), cmp);
    return idx;
}

// -----------------------------------------------------------------------------
// Two-Stage LM Head Execution (Variants 10a and 10b)
// -----------------------------------------------------------------------------
struct TwoStageResult {
    std::vector<float>    coarse_logits;    // length V
    std::vector<uint32_t> shortlist_ids;    // length min(M, V), sorted by coarse score desc
    std::vector<float>    shortlist_logits; // length min(M, V), exact Q4_G64 Stage-2 logits
    std::vector<float>    full_masked;      // length V, Stage-2 logits on shortlist, -inf elsewhere
    uint32_t              argmax_id = 0;
    float                 argmax_logit = -std::numeric_limits<float>::infinity();
};

inline void run_stage2_indexed(
    const Q4Matrix& W_full_q4,
    const float* x,
    const std::vector<uint32_t>& shortlist_ids,
    TwoStageResult& res)
{
    const uint32_t V = W_full_q4.rows;
    const size_t M = shortlist_ids.size();
    res.shortlist_ids = shortlist_ids;
    res.shortlist_logits.resize(M);
    res.full_masked.assign(V, -std::numeric_limits<float>::infinity());

    uint32_t best_id = 0;
    float best_val = -std::numeric_limits<float>::infinity();
    for (size_t i = 0; i < M; ++i) {
        const uint32_t row = shortlist_ids[i];
        const float val = q4_g64_row_dot(W_full_q4, row, x);
        res.shortlist_logits[i] = val;
        res.full_masked[row] = val;
        if (val > best_val || (val == best_val && row < best_id)) {
            best_val = val;
            best_id = row;
        }
    }
    res.argmax_id = best_id;
    res.argmax_logit = best_val;
}

// Variant 10a: U_T (r x D, Q4_G64) + V_mat (V x r, Q4_G64) -> top-M -> Stage-2 exact Q4_G64
inline TwoStageResult run_variant_10a(
    const Q4Matrix& U_T_q4,
    const Q4Matrix& V_mat_q4,
    const Q4Matrix& W_full_q4,
    const float* x,
    uint32_t M)
{
    TwoStageResult res;
    std::vector<float> h_proj = q4_g64_gemv(U_T_q4, x);
    res.coarse_logits = q4_g64_gemv(V_mat_q4, h_proj.data());
    std::vector<uint32_t> shortlist = select_top_m_indices(res.coarse_logits, M);
    run_stage2_indexed(W_full_q4, x, shortlist, res);
    return res;
}

// Variant 10b: T_coarse (V x K_pad, EXP-010 ternary) -> top-M -> Stage-2 exact Q4_G64
inline TwoStageResult run_variant_10b(
    const TernaryExp010Matrix& T_coarse,
    const Q4Matrix& W_full_q4,
    const float* x,
    uint32_t M)
{
    TwoStageResult res;
    res.coarse_logits = ternary_exp010_gemv(T_coarse, x);
    std::vector<uint32_t> shortlist = select_top_m_indices(res.coarse_logits, M);
    run_stage2_indexed(W_full_q4, x, shortlist, res);
    return res;
}

} // namespace lmhead

#endif // TWO_STAGE_LM_HEAD_H
