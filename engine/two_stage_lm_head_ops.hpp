#ifndef APPLE7_TWO_STAGE_LM_HEAD_OPS_HPP
#define APPLE7_TWO_STAGE_LM_HEAD_OPS_HPP

// =============================================================================
// two_stage_lm_head_ops.hpp — Candidate #10 Two-Stage LM Head CPU Reference
// =============================================================================
// Matches two_stage_lm_head_apple7.metal & AL-2's verified specification:
//   - 10a (Primary, gated on M1 real lm_head.weight SVD energy >= 85%):
//       r=256 Q4_G64 SVD coarse (U_T[r,D] + V[V,r]) + Q4_G64 top-2048 Stage-2
//       -> 17,399,808 B/tok (17.40 MB/tok, -85.25% vs dense Q4_G64 117.96 MB)
//   - 10b (Unconditional CPU pass fallback):
//       EXP-010 5-trit/byte + FP16 scale/160 (SoA, 34 B/group, K_pad=2080)
//       + Q4_G64 top-2048 Stage-2 -> 47,620,096 B/tok (47.62 MB/tok, -59.63%)
//   - Hybrid logits: keep z_coarse[0..V-1] for non-shortlist tokens and
//     overwrite shortlist[0..M-1] with exact Stage-2 Q4_G64 logits (0 extra DRAM B).
// =============================================================================

#include "cpu_ref_ops.hpp"
#include "cycle1_guards.hpp"
#include "q4_types.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace a7 {

static constexpr uint32_t C10_DS_VOCAB       = 102400u;
static constexpr uint32_t C10_DS_HIDDEN      = 2048u;
static constexpr uint32_t C10_DS_RANK_10A    = 256u;
static constexpr uint32_t C10_DS_SHORTLIST_M = 2048u;
static constexpr uint32_t C10_TERNARY_GROUP  = A7_TERNARY_GROUP_SIZE; // 160
static constexpr uint32_t C10_BYTES_PER_TGRP = C10_TERNARY_GROUP / 5u; // 32

enum class LmHeadVariant {
    DENSE_Q4_G64,
    TWO_STAGE_10A_SVD_Q4,
    TWO_STAGE_10B_TERNARY_EXP010
};

struct LmHeadByteSummary {
    uint64_t full_q4_bytes;
    uint64_t stage2_q4_bytes;
    uint64_t v10a_u_bytes;
    uint64_t v10a_v_bytes;
    uint64_t v10a_total_bytes;
    double   v10a_reduction_pct;
    uint32_t v10b_k_pad;
    uint32_t v10b_groups_per_row;
    uint64_t v10b_coarse_bytes;
    uint64_t v10b_total_bytes;
    double   v10b_reduction_pct;
};

inline uint32_t c10_pad_k_ternary(uint32_t K) {
    return ((K + C10_TERNARY_GROUP - 1u) / C10_TERNARY_GROUP) * C10_TERNARY_GROUP;
}

inline LmHeadByteSummary compute_lm_head_byte_summary(
    uint32_t V = C10_DS_VOCAB,
    uint32_t D = C10_DS_HIDDEN,
    uint32_t M = C10_DS_SHORTLIST_M,
    uint32_t r = C10_DS_RANK_10A)
{
    LmHeadByteSummary s{};
    const uint64_t blocks_d     = (static_cast<uint64_t>(D) + A7_Q4_GROUP_SIZE - 1ull) / A7_Q4_GROUP_SIZE;
    const uint64_t blocks_r     = (static_cast<uint64_t>(r) + A7_Q4_GROUP_SIZE - 1ull) / A7_Q4_GROUP_SIZE;
    const uint64_t row_q4_bytes = blocks_d * sizeof(Q4G64Block);

    s.full_q4_bytes   = static_cast<uint64_t>(V) * row_q4_bytes;
    s.stage2_q4_bytes = static_cast<uint64_t>(M) * row_q4_bytes;

    s.v10a_u_bytes      = static_cast<uint64_t>(r) * blocks_d * sizeof(Q4G64Block);
    s.v10a_v_bytes      = static_cast<uint64_t>(V) * blocks_r * sizeof(Q4G64Block);
    s.v10a_total_bytes  = s.v10a_u_bytes + s.v10a_v_bytes + s.stage2_q4_bytes;
    s.v10a_reduction_pct = 100.0 * (1.0 - static_cast<double>(s.v10a_total_bytes) / static_cast<double>(s.full_q4_bytes));

    s.v10b_k_pad          = c10_pad_k_ternary(D);
    s.v10b_groups_per_row = s.v10b_k_pad / C10_TERNARY_GROUP;
    const uint64_t row_t_bytes = static_cast<uint64_t>(s.v10b_groups_per_row) * (C10_BYTES_PER_TGRP + sizeof(uint16_t));
    s.v10b_coarse_bytes   = static_cast<uint64_t>(V) * row_t_bytes;
    s.v10b_total_bytes    = s.v10b_coarse_bytes + s.stage2_q4_bytes;
    s.v10b_reduction_pct  = 100.0 * (1.0 - static_cast<double>(s.v10b_total_bytes) / static_cast<double>(s.full_q4_bytes));
    return s;
}

// Gate selector: returns 10a ONLY if real lm_head.weight SVD top-r energy >= 85%,
// otherwise returns 10b (EXP-010 ternary fallback).
inline LmHeadVariant select_lm_head_variant_by_svd_gate(double svd_top_r_energy_ratio) {
    return check_c10a_svd_energy_gate(svd_top_r_energy_ratio)
               ? LmHeadVariant::TWO_STAGE_10A_SVD_Q4
               : LmHeadVariant::TWO_STAGE_10B_TERNARY_EXP010;
}

// -----------------------------------------------------------------------------
// EXP-010 5-trit/byte SoA matrix (32 B packed trits + 2 B FP16 scale / 160 w)
// Matches lm_head_10b_stage1_ternary_exp010 in two_stage_lm_head_apple7.metal.
// -----------------------------------------------------------------------------
struct Exp010TernaryMatrix {
    uint32_t rows           = 0;
    uint32_t cols           = 0;
    uint32_t k_pad          = 0;
    uint32_t groups_per_row = 0;
    std::vector<uint8_t>  packed_trits; // [rows * groups_per_row * 32]
    std::vector<uint16_t> scales;       // [rows * groups_per_row]
};

inline Exp010TernaryMatrix quantize_exp010_ternary(const float* W, uint32_t rows, uint32_t cols) {
    Exp010TernaryMatrix m{};
    m.rows           = rows;
    m.cols           = cols;
    m.k_pad          = c10_pad_k_ternary(cols);
    m.groups_per_row = m.k_pad / C10_TERNARY_GROUP;
    m.packed_trits.assign(static_cast<size_t>(rows) * m.groups_per_row * C10_BYTES_PER_TGRP, 0u);
    m.scales.assign(static_cast<size_t>(rows) * m.groups_per_row, 0u);

    static constexpr uint8_t pow3[5] = {1u, 3u, 9u, 27u, 81u};
    for (uint32_t r = 0; r < rows; ++r) {
        const float* wrow = W + static_cast<size_t>(r) * cols;
        for (uint32_t g = 0; g < m.groups_per_row; ++g) {
            const uint32_t base = g * C10_TERNARY_GROUP;
            double abs_sum = 0.0;
            uint32_t valid = 0u;
            for (uint32_t i = 0; i < C10_TERNARY_GROUP; ++i) {
                if (base + i < cols) {
                    abs_sum += std::fabs(static_cast<double>(wrow[base + i]));
                    ++valid;
                }
            }
            const float scale = (valid > 0u) ? static_cast<float>(abs_sum / static_cast<double>(valid)) : 0.0f;
            const uint16_t scale_h = f32_to_f16(scale);
            const float scale_q = f16_to_f32(scale_h);
            const float thresh  = 0.5f * scale_q;
            const size_t g_idx  = static_cast<size_t>(r) * m.groups_per_row + g;
            m.scales[g_idx] = scale_h;

            uint8_t* dst = m.packed_trits.data() + g_idx * C10_BYTES_PER_TGRP;
            for (uint32_t b = 0; b < C10_BYTES_PER_TGRP; ++b) {
                uint8_t byte_val = 0u;
                for (uint32_t t = 0; t < 5u; ++t) {
                    const uint32_t col = base + b * 5u + t;
                    int trit = 0;
                    if (col < cols && scale_q > 0.0f) {
                        const float v = wrow[col];
                        if (v > thresh)       trit = 1;
                        else if (v < -thresh) trit = -1;
                    }
                    byte_val = static_cast<uint8_t>(byte_val + static_cast<uint8_t>(trit + 1) * pow3[t]);
                }
                dst[b] = byte_val;
            }
        }
    }
    return m;
}

// Kernel-faithful simulator for lm_head_10b_stage1_ternary_exp010
inline void sim_lm_head_10b_stage1_ternary(
    const Exp010TernaryMatrix& T,
    const float* x,
    float* z_coarse)
{
    for (uint32_t r = 0; r < T.rows; ++r) {
        float acc = 0.0f;
        for (uint32_t g = 0; g < T.groups_per_row; ++g) {
            const size_t g_idx = static_cast<size_t>(r) * T.groups_per_row + g;
            const float scale  = f16_to_f32(T.scales[g_idx]);
            const uint8_t* grp = T.packed_trits.data() + g_idx * C10_BYTES_PER_TGRP;
            float gsum = 0.0f;
            for (uint32_t b = 0; b < C10_BYTES_PER_TGRP; ++b) {
                uint32_t code = grp[b];
                const uint32_t base = g * C10_TERNARY_GROUP + b * 5u;
                for (uint32_t t = 0; t < 5u; ++t) {
                    const uint32_t q = code / 3u;
                    const int trit = static_cast<int>(code - q * 3u) - 1;
                    code = q;
                    if (base + t < T.cols && trit != 0) {
                        gsum += (trit > 0) ? x[base + t] : -x[base + t];
                    }
                }
            }
            acc = std::fma(scale, gsum, acc);
        }
        z_coarse[r] = acc;
    }
}

// Kernel-faithful simulator for Q4_G64 row dot (matches q4g64_simd_row_dot in two_stage_lm_head_apple7.metal)
inline float sim_c10_q4g64_row_dot(
    const Q4G64Block* row_blocks,
    uint32_t blocks_per_row,
    uint32_t cols,
    const float* x)
{
    float acc = 0.0f;
    for (uint32_t b = 0; b < blocks_per_row; ++b) {
        const Q4G64Block& blk = row_blocks[b];
        const float s  = f16_to_f32(blk.scale);
        const float bi = f16_to_f32(blk.bias);
        float q_dot = 0.0f;
        float x_sum = 0.0f;
        for (uint32_t lane = 0; lane < 32u; ++lane) {
            const uint8_t packed = blk.qs[lane];
            const float q0 = static_cast<float>(packed & 0x0Fu);
            const float q1 = static_cast<float>(packed >> 4u);
            const uint32_t c0 = b * A7_Q4_GROUP_SIZE + 2u * lane;
            const float x0 = (c0 < cols) ? x[c0] : 0.0f;
            const float x1 = (c0 + 1u < cols) ? x[c0 + 1u] : 0.0f;
            q_dot = std::fma(q0, x0, std::fma(q1, x1, q_dot));
            x_sum += x0 + x1;
        }
        acc = std::fma(s, q_dot, std::fma(bi, x_sum, acc));
    }
    return acc;
}

// Kernel-faithful simulator for 10a Stage-1 (U_T[r,D] * x -> h_proj[r], V[V,r] * h_proj -> z_coarse[V])
inline void sim_lm_head_10a_stage1_svd(
    const Q4G64Block* U_T_q4, uint32_t r, uint32_t D,
    const Q4G64Block* V_q4,   uint32_t V,
    const float* x,
    float* z_coarse)
{
    const uint32_t b_d = (D + A7_Q4_GROUP_SIZE - 1u) / A7_Q4_GROUP_SIZE;
    const uint32_t b_r = (r + A7_Q4_GROUP_SIZE - 1u) / A7_Q4_GROUP_SIZE;
    std::vector<float> h_proj(r, 0.0f);
    for (uint32_t i = 0; i < r; ++i) {
        h_proj[i] = sim_c10_q4g64_row_dot(U_T_q4 + static_cast<size_t>(i) * b_d, b_d, D, x);
    }
    for (uint32_t v = 0; v < V; ++v) {
        z_coarse[v] = sim_c10_q4g64_row_dot(V_q4 + static_cast<size_t>(v) * b_r, b_r, r, h_proj.data());
    }
}

// Exact deterministic top-M shortlist selection (descending value, ascending index tie-break)
inline void select_top_m_shortlist(
    const float* z_coarse,
    uint32_t V,
    uint32_t M,
    uint32_t* shortlist_ids)
{
    const uint32_t m_eff = std::min(M, V);
    std::vector<uint32_t> idx(V);
    std::iota(idx.begin(), idx.end(), 0u);
    std::partial_sort(idx.begin(), idx.begin() + m_eff, idx.end(),
                      [&](uint32_t a, uint32_t b) {
                          if (z_coarse[a] != z_coarse[b]) return z_coarse[a] > z_coarse[b];
                          return a < b;
                      });
    for (uint32_t i = 0; i < m_eff; ++i) shortlist_ids[i] = idx[i];
}

// Kernel-faithful Stage-2 indexed Q4_G64 re-scoring + zero-extra-byte hybrid logit merge
inline void sim_lm_head_stage2_and_hybrid_merge(
    const Q4G64Block* W_q4,
    uint32_t V,
    uint32_t D,
    const float* x,
    const float* z_coarse,
    const uint32_t* shortlist_ids,
    uint32_t M,
    float* out_hybrid_logits,
    float* out_stage2_scores = nullptr)
{
    const uint32_t b_d   = (D + A7_Q4_GROUP_SIZE - 1u) / A7_Q4_GROUP_SIZE;
    const uint32_t m_eff = std::min(M, V);
    // Start from coarse logits (0 extra DRAM weight bytes)
    for (uint32_t v = 0; v < V; ++v) out_hybrid_logits[v] = z_coarse[v];
    // Overwrite shortlist entries with exact Q4_G64 scores
    for (uint32_t i = 0; i < m_eff; ++i) {
        const uint32_t row = shortlist_ids[i];
        const float exact = sim_c10_q4g64_row_dot(W_q4 + static_cast<size_t>(row) * b_d, b_d, D, x);
        out_hybrid_logits[row] = exact;
        if (out_stage2_scores) out_stage2_scores[i] = exact;
    }
}

} // namespace a7

#endif // APPLE7_TWO_STAGE_LM_HEAD_OPS_HPP
