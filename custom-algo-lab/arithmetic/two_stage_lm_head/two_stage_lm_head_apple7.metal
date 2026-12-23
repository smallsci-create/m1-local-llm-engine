// two_stage_lm_head_apple7.metal -- Apple7 (M1) Metal 2.4/3.0 Kernels for Candidate #10
// Wave 5 Cycle 1, Arithmetic Inventor (AL-2)
// Provenance:
//   origin: CUSTOM
//   mechanism_novel: YES
//   syntax_check: CPU_VERIFIED (against /workspace/engine/metal_syntax_stub.h)
//   hardware_timings: PENDING_M1
//
// Constraints strictly honored:
//   - Apple7 M1 family only (zero M3+/M5 features: no simdgroup_matrix, no bfloat, no mesh/tensor).
//   - Threadgroup memory <= 8,320 B per kernel (<= 32,768 B Apple7 limit).
//   - Uses Q4G64Block from /workspace/engine/q4_types.h (36 B / 64 weights, 4.50 bpw).
//
// Kernels:
//   1. lm_head_10a_stage1_u_q4g64       : h_proj[r] = U_T[r, D] * x[D]   (Q4_G64, TG = 8,192 B)
//   2. lm_head_10a_stage1_v_q4g64       : z_coarse[V] = V_mat[V, r] * h  (Q4_G64, TG = 1,024 B)
//   3. lm_head_10b_stage1_ternary_exp010: z_coarse[V] = T[V, K_pad] * x  (EXP-010 5-trit/B, TG = 8,320 B)
//   4. lm_head_stage2_q4g64_indexed     : out[m] = W_q4[shortlist[m], :] * x (exact Q4_G64, TG = 8,192 B)
//   5. lm_head_coarse_tile_topk_pass1   : on-chip tile top-K candidate filter (TG = 8,256 B)

#ifndef A7_METAL_SYNTAX_CHECK
#include <metal_stdlib>
#endif
#include "q4_types.h"

using namespace metal;

constant constexpr uint LM10_MAX_D         = 2048u;
constant constexpr uint LM10_MAX_R         = 256u;
constant constexpr uint LM10_MAX_KPAD      = 2080u;
constant constexpr uint LM10_TILE_V        = 1024u;
constant constexpr uint LM10_TG_SIMDS      = 4u;
constant constexpr uint LM10_TG_THREADS    = LM10_TG_SIMDS * A7_SIMD_WIDTH; // 128

// All parameter structs are explicitly 4-byte aligned with zero implicit padding.
struct LmHeadQ4Params {
    uint rows;
    uint cols;
    uint blocks_per_row;
    uint pad0;
};

struct LmHeadTernaryParams {
    uint rows;
    uint cols;
    uint k_pad;
    uint groups_per_row;
};

struct LmHeadStage2Params {
    uint shortlist_m;
    uint cols;
    uint blocks_per_row;
    uint pad0;
};

struct LmHeadTopKTileParams {
    uint vocab_size;
    uint tile_k;
    uint num_tiles;
    uint pad0;
};

// -----------------------------------------------------------------------------
// Helper: exact Q4_G64 row dot product by one simdgroup (32 lanes).
// Each lane processes 2 elements (1 byte = 2 nibbles) per 64-element block:
//   32 lanes * 2 elements = 64 elements/block -> coalesced, zero bank conflicts.
// Uses factored FMA: scale * sum(q * x) + bias * sum(x).
// -----------------------------------------------------------------------------
inline float q4g64_simd_row_dot(
    const device Q4G64Block* row_blocks,
    uint blocks_per_row,
    uint cols,
    const threadgroup float* x_tg,
    uint lane)
{
    float acc = 0.0f;
    for (uint b = 0u; b < blocks_per_row; ++b) {
        const device Q4G64Block& blk = row_blocks[b];
        const float s  = float(blk.scale);
        const float bi = float(blk.bias);
        const uchar packed = blk.qs[lane];
        const float q0 = float(packed & 0x0Fu);
        const float q1 = float(packed >> 4u);
        const uint c0 = b * A7_Q4_GROUP_SIZE + 2u * lane;
        const float x0 = (c0 < cols) ? x_tg[c0] : 0.0f;
        const float x1 = (c0 + 1u < cols) ? x_tg[c0 + 1u] : 0.0f;
        const float q_dot = fma(q0, x0, q1 * x1);
        const float x_sum = x0 + x1;
        acc = fma(s, q_dot, fma(bi, x_sum, acc));
    }
    return simd_sum(acc);
}

// -----------------------------------------------------------------------------
// Kernel 1: Variant 10a Stage 1a -- h_proj[r] = U_T[r, D] * x[D] (Q4_G64)
// Launch: threadsPerThreadgroup = 128 (4 simdgroups), threadgroups = ceil(r / 4)
// Threadgroup memory: 2048 * 4 = 8,192 B (<= 32,768 B Apple7 limit)
// -----------------------------------------------------------------------------
kernel void lm_head_10a_stage1_u_q4g64(
    const device Q4G64Block* U_T_blocks [[buffer(0)]],
    const device float*      x          [[buffer(1)]],
    device float*            h_proj     [[buffer(2)]],
    constant LmHeadQ4Params& p          [[buffer(3)]],
    uint tid_in_tg                      [[thread_index_in_threadgroup]],
    uint simd_id                        [[simdgroup_index_in_threadgroup]],
    uint lane_id                        [[thread_index_in_simdgroup]],
    uint tg_id                          [[threadgroup_position_in_grid]])
{
    threadgroup float x_tg[LM10_MAX_D];
    const uint d_lim = min(p.cols, LM10_MAX_D);
    for (uint i = tid_in_tg; i < d_lim; i += LM10_TG_THREADS) {
        x_tg[i] = x[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint row = tg_id * LM10_TG_SIMDS + simd_id;
    if (row < p.rows) {
        const device Q4G64Block* rblks = U_T_blocks + ulong(row) * ulong(p.blocks_per_row);
        const float val = q4g64_simd_row_dot(rblks, p.blocks_per_row, d_lim, x_tg, lane_id);
        if (lane_id == 0u) {
            h_proj[row] = val;
        }
    }
}

// -----------------------------------------------------------------------------
// Kernel 2: Variant 10a Stage 1b -- z_coarse[V] = V_mat[V, r] * h_proj[r] (Q4_G64)
// Launch: threadsPerThreadgroup = 128 (4 simdgroups), threadgroups = ceil(V / 4)
// Threadgroup memory: 256 * 4 = 1,024 B (<= 32,768 B Apple7 limit)
// -----------------------------------------------------------------------------
kernel void lm_head_10a_stage1_v_q4g64(
    const device Q4G64Block* V_blocks   [[buffer(0)]],
    const device float*      h_proj     [[buffer(1)]],
    device float*            z_coarse   [[buffer(2)]],
    constant LmHeadQ4Params& p          [[buffer(3)]],
    uint tid_in_tg                      [[thread_index_in_threadgroup]],
    uint simd_id                        [[simdgroup_index_in_threadgroup]],
    uint lane_id                        [[thread_index_in_simdgroup]],
    uint tg_id                          [[threadgroup_position_in_grid]])
{
    threadgroup float h_tg[LM10_MAX_R];
    const uint r_lim = min(p.cols, LM10_MAX_R);
    for (uint i = tid_in_tg; i < r_lim; i += LM10_TG_THREADS) {
        h_tg[i] = h_proj[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint row = tg_id * LM10_TG_SIMDS + simd_id;
    if (row < p.rows) {
        const device Q4G64Block* rblks = V_blocks + ulong(row) * ulong(p.blocks_per_row);
        const float val = q4g64_simd_row_dot(rblks, p.blocks_per_row, r_lim, h_tg, lane_id);
        if (lane_id == 0u) {
            z_coarse[row] = val;
        }
    }
}

// -----------------------------------------------------------------------------
// Kernel 3: Variant 10b Stage 1 -- EXP-010 Full-Rank Ternary Coarse GEMV
//   Split-scale SoA layout:
//     qs     : V * groups_per_row * 32 bytes (5 trits/byte, base-3, 160 weights/group)
//     scales : V * groups_per_row halfs (2 B/group)
//   For K = 2048 -> K_pad = 2080 -> 13 groups/row -> 442 B/row -> 45,260,800 B total.
//   Each of the 32 simd lanes reads 1 packed byte (= 5 trits) per 160-weight group!
// Launch: threadsPerThreadgroup = 128 (4 simdgroups), threadgroups = ceil(V / 4)
// Threadgroup memory: 2080 * 4 = 8,320 B (<= 32,768 B Apple7 limit)
// -----------------------------------------------------------------------------
kernel void lm_head_10b_stage1_ternary_exp010(
    const device uchar*          qs         [[buffer(0)]],
    const device half*           scales     [[buffer(1)]],
    const device float*          x          [[buffer(2)]],
    device float*                z_coarse   [[buffer(3)]],
    constant LmHeadTernaryParams& p         [[buffer(4)]],
    uint tid_in_tg                          [[thread_index_in_threadgroup]],
    uint simd_id                            [[simdgroup_index_in_threadgroup]],
    uint lane_id                            [[thread_index_in_simdgroup]],
    uint tg_id                              [[threadgroup_position_in_grid]])
{
    threadgroup float x_tg[LM10_MAX_KPAD];
    const uint k_lim = min(p.k_pad, LM10_MAX_KPAD);
    for (uint i = tid_in_tg; i < k_lim; i += LM10_TG_THREADS) {
        x_tg[i] = (i < p.cols) ? x[i] : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint row = tg_id * LM10_TG_SIMDS + simd_id;
    if (row < p.rows) {
        const ulong row_g_base = ulong(row) * ulong(p.groups_per_row);
        float acc = 0.0f;
        for (uint g = 0u; g < p.groups_per_row; ++g) {
            const ulong g_idx = row_g_base + ulong(g);
            const float s = float(scales[g_idx]);
            uint code = uint(qs[g_idx * 32ul + ulong(lane_id)]);
            const uint base_k = g * A7_TERNARY_GROUP_SIZE + lane_id * 5u;

            // Unpack 5 base-3 trits d_i in {0,1,2} -> t_i = float(d_i) - 1.0f in {-1,0,+1}
            const uint d0 = code % 3u; code /= 3u;
            const uint d1 = code % 3u; code /= 3u;
            const uint d2 = code % 3u; code /= 3u;
            const uint d3 = code % 3u; code /= 3u;
            const uint d4 = code;

            float gdot = (float(d0) - 1.0f) * x_tg[base_k + 0u];
            gdot = fma(float(d1) - 1.0f, x_tg[base_k + 1u], gdot);
            gdot = fma(float(d2) - 1.0f, x_tg[base_k + 2u], gdot);
            gdot = fma(float(d3) - 1.0f, x_tg[base_k + 3u], gdot);
            gdot = fma(float(d4) - 1.0f, x_tg[base_k + 4u], gdot);

            acc = fma(s, gdot, acc);
        }
        const float total = simd_sum(acc);
        if (lane_id == 0u) {
            z_coarse[row] = total;
        }
    }
}

// -----------------------------------------------------------------------------
// Kernel 4: Stage-2 Exact Q4_G64 Indexed Re-Scoring (shared by 10a and 10b)
//   Reads ONLY shortlist_m (= 2,048) rows of W_full_q4 -> 2,359,296 B DRAM traffic.
// Launch: threadsPerThreadgroup = 128 (4 simdgroups), threadgroups = ceil(M / 4)
// Threadgroup memory: 2048 * 4 = 8,192 B (<= 32,768 B Apple7 limit)
// -----------------------------------------------------------------------------
kernel void lm_head_stage2_q4g64_indexed(
    const device Q4G64Block*   W_full_blocks [[buffer(0)]],
    const device float*        x             [[buffer(1)]],
    const device uint*         shortlist_ids [[buffer(2)]],
    device float*              out_logits    [[buffer(3)]],
    constant LmHeadStage2Params& p           [[buffer(4)]],
    uint tid_in_tg                           [[thread_index_in_threadgroup]],
    uint simd_id                             [[simdgroup_index_in_threadgroup]],
    uint lane_id                             [[thread_index_in_simdgroup]],
    uint tg_id                               [[threadgroup_position_in_grid]])
{
    threadgroup float x_tg[LM10_MAX_D];
    const uint d_lim = min(p.cols, LM10_MAX_D);
    for (uint i = tid_in_tg; i < d_lim; i += LM10_TG_THREADS) {
        x_tg[i] = x[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint m_idx = tg_id * LM10_TG_SIMDS + simd_id;
    if (m_idx < p.shortlist_m) {
        const uint vocab_row = shortlist_ids[m_idx];
        const device Q4G64Block* rblks = W_full_blocks + ulong(vocab_row) * ulong(p.blocks_per_row);
        const float val = q4g64_simd_row_dot(rblks, p.blocks_per_row, d_lim, x_tg, lane_id);
        if (lane_id == 0u) {
            out_logits[m_idx] = val;
        }
    }
}

// -----------------------------------------------------------------------------
// Kernel 5: On-Chip Tile Top-K Candidate Filter (Pass 1 of two-pass Top-2048)
//   Each threadgroup loads LM10_TILE_V (= 1,024) coarse logits into TG memory
//   and iteratively extracts tile_k (e.g., 32) top candidates using simd_max.
//   For V = 102,400 -> 100 tiles * 32 = 3,200 candidates -> tiny Pass 2 to M = 2,048.
// Launch: threadsPerThreadgroup = 128 (4 simdgroups), threadgroups = ceil(V / 1024)
// Threadgroup memory: 1024*4 + 1024*4 + 4*4 + 4*4 = 8,224 B (<= 32,768 B Apple7 limit)
// -----------------------------------------------------------------------------
kernel void lm_head_coarse_tile_topk_pass1(
    const device float*          z_coarse   [[buffer(0)]],
    device float*                cand_vals  [[buffer(1)]],
    device uint*                 cand_ids   [[buffer(2)]],
    constant LmHeadTopKTileParams& p        [[buffer(3)]],
    uint tid_in_tg                          [[thread_index_in_threadgroup]],
    uint simd_id                            [[simdgroup_index_in_threadgroup]],
    uint tg_id                              [[threadgroup_position_in_grid]])
{
    threadgroup float tile_vals[LM10_TILE_V];
    threadgroup uint  tile_ids[LM10_TILE_V];
    threadgroup float sg_max_val[LM10_TG_SIMDS];
    threadgroup uint  sg_max_pos[LM10_TG_SIMDS];

    const uint tile_base = tg_id * LM10_TILE_V;
    const float neg_inf = -3.402823466e+38f;

    for (uint i = tid_in_tg; i < LM10_TILE_V; i += LM10_TG_THREADS) {
        const uint gid = tile_base + i;
        tile_vals[i] = (gid < p.vocab_size) ? z_coarse[gid] : neg_inf;
        tile_ids[i]  = gid;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k = 0u; k < p.tile_k; ++k) {
        float best_v = neg_inf;
        uint  best_p = 0u;
        for (uint i = tid_in_tg; i < LM10_TILE_V; i += LM10_TG_THREADS) {
            const float v = tile_vals[i];
            if (v > best_v) {
                best_v = v;
                best_p = i;
            }
        }
        const float smax = simd_max(best_v);
        if (best_v == smax) {
            sg_max_val[simd_id] = best_v;
            sg_max_pos[simd_id] = best_p;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid_in_tg == 0u) {
            float g_val = sg_max_val[0];
            uint  g_pos = sg_max_pos[0];
            for (uint s = 1u; s < LM10_TG_SIMDS; ++s) {
                if (sg_max_val[s] > g_val || (sg_max_val[s] == g_val && sg_max_pos[s] < g_pos)) {
                    g_val = sg_max_val[s];
                    g_pos = sg_max_pos[s];
                }
            }
            const uint out_idx = tg_id * p.tile_k + k;
            cand_vals[out_idx] = g_val;
            cand_ids[out_idx]  = tile_ids[g_pos];
            tile_vals[g_pos]   = neg_inf;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
