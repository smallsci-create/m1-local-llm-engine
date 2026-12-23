// =============================================================================
// mxfp4_gemv_apple7.metal — Apple7 (M1) OCP MXFP4 (E2M1 + E8M0/32) Decode GEMV
// =============================================================================
// Format: packed AoS Mxfp4Block32 = 1 B E8M0 scale + 16 B E2M1 nibbles
//         = 17 B / 32 weights = 4.25 bpw, no affine bias.  w = e2m1(q) * 2^(E-127)
//
// Target: attention projections (q_proj, kv_a_proj, kv_b_proj, o_proj) and dense GEMV.
//
// Apple7 design:
//   - Threadgroup (32, 4, 1) = 128 threads = 4 simdgroups; ROWS_PER_SG = 4
//     -> 16 output rows per threadgroup.
//   - Threadgroup memory: 0 bytes.
//   - Register budget: 4 accumulators + x0/x1 + q0/q1/dot + scale + pointers
//     + a couple of index temps  -> well under 24 regs/thread, zero spills.
//     The 16-entry E2M1 LUT lives in the constant address space (not registers).
//   - Two consecutive 32-weight blocks per iteration (64 weights): lanes 0..15
//     own block 2t (byte lane), lanes 16..31 own block 2t+1 (byte lane-16).
//     Lane l reads x[64t + 2l, 64t + 2l + 1] -> one coalesced half2 load per lane,
//     shared by all 4 rows of the simdgroup.
//   - Packed 17-byte blocks are 1-byte aligned: weights are bound as
//     device const uchar* and every field is read with a scalar BYTE load
//     (no unaligned 32-bit struct loads).
//   - Per block: dot_m = sum(e2m1_lut[q] * x) over the lane's 2 weights,
//     then acc = fma(e8m0_to_f32(E), dot_m, acc). One simd_sum per row at the end.
//
// Kernels:
//   1. mxfp4_g32_gemv_f16         — dense MXFP4 GEMV
//   2. mxfp4_g32_moe_gemv_id_f16  — MUL_MAT_ID MXFP4 MoE + GPU-side active_k_ptr
// =============================================================================

#include <metal_stdlib>
#include "q4_types.h"

using namespace metal;

constant constexpr uint MX_ROWS_PER_SG = 4u;
constant constexpr uint MX_SG_PER_TG   = 4u;
constant constexpr uint MX_ROWS_PER_TG = MX_ROWS_PER_SG * MX_SG_PER_TG; // 16

// Exact OCP MXFP4 E2M1 decode table (constant address space).
constant float kA7Mxfp4E2M1[16] = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

// E8M0 -> FP32 power-of-two scale. Single shift for 1 <= E <= 254.
inline float a7_mxfp4_e8m0_to_f32(uint e) {
    if (e == 0u) {
        return as_type<float>(0x00400000u);   // 2^-127 (FP32 subnormal)
    }
    if (e == 255u) {
        return as_type<float>(0x7FC00000u);   // reserved -> NaN
    }
    return as_type<float>(e << 23);           // 2^(E - 127)
}

// Computes MX_ROWS_PER_SG row dot-products for one simdgroup.
//   W_bytes: packed AoS MXFP4 matrix, row r starts at byte r * nb * 17.
inline void a7_mxfp4_rows(
    device const uchar* W_bytes,
    ulong               row0,
    uint                valid_rows,
    device const half*  x_row,
    uint                nb,
    uint                lane,
    thread float*       out_rows)
{
    device const uchar* row_ptr[MX_ROWS_PER_SG];
    #pragma unroll
    for (uint r = 0u; r < MX_ROWS_PER_SG; ++r) {
        const ulong row_idx = row0 + ulong(min(r, valid_rows - 1u));
        row_ptr[r] = W_bytes + row_idx * ulong(nb) * ulong(A7_MXFP4_BLOCK_BYTES);
    }

    float acc[MX_ROWS_PER_SG] = { 0.0f, 0.0f, 0.0f, 0.0f };

    const uint half_id = lane >> 4u;    // 0: block 2t, 1: block 2t+1
    const uint j       = lane & 15u;    // byte index inside the 16-byte payload

    for (uint b0 = 0u; b0 < nb; b0 += 2u) {
        const bool active = (half_id == 0u) || ((b0 + 1u) < nb);

        float x0 = 0.0f;
        float x1 = 0.0f;
        if (active) {
            // lane l -> elements 64t + 2l, +1 (covers both blocks of the pair)
            const uint k = b0 * A7_MXFP4_GROUP_SIZE + 2u * lane;
            x0 = float(x_row[k]);
            x1 = float(x_row[k + 1u]);
        }
        const uint b = b0 + half_id;

        #pragma unroll
        for (uint r = 0u; r < MX_ROWS_PER_SG; ++r) {
            if (active) {
                device const uchar* blk = row_ptr[r] + ulong(b) * ulong(A7_MXFP4_BLOCK_BYTES);
                const uint  e      = uint(blk[0]);          // byte load: E8M0
                const uint  packed = uint(blk[1u + j]);     // byte load: 2 E2M1 nibbles
                const float q0 = kA7Mxfp4E2M1[packed & 0x0Fu];
                const float q1 = kA7Mxfp4E2M1[packed >> 4u];
                const float dot_m = fma(q0, x0, q1 * x1);
                acc[r] = fma(a7_mxfp4_e8m0_to_f32(e), dot_m, acc[r]);
            }
        }
    }

    #pragma unroll
    for (uint r = 0u; r < MX_ROWS_PER_SG; ++r) {
        out_rows[r] = simd_sum(acc[r]);
    }
}

// -----------------------------------------------------------------------------
// 1. mxfp4_g32_gemv_f16
//    y[M] = W_mxfp4[M, K/32] * x[K]
//    W bound as raw bytes (M * (K/32) * 17 bytes).
//    Grid: (ceil(M / 16), 1, 1), TG: (32, 4, 1), TG memory: 0 bytes
// -----------------------------------------------------------------------------
kernel void mxfp4_g32_gemv_f16(
    device const uchar*        W      [[buffer(0)]],
    device const half*         x      [[buffer(1)]],
    device half*               y      [[buffer(2)]],
    constant Mxfp4GemvParams&  p      [[buffer(3)]],
    uint3 tg_id                       [[threadgroup_position_in_grid]],
    uint  sg_id                       [[simdgroup_index_in_threadgroup]],
    uint  lane                        [[thread_index_in_simdgroup]])
{
    const uint base_row = tg_id.x * MX_ROWS_PER_TG + sg_id * MX_ROWS_PER_SG;
    if (base_row >= p.M) {
        return;
    }
    const uint valid_rows = min(MX_ROWS_PER_SG, p.M - base_row);

    float sums[MX_ROWS_PER_SG];
    a7_mxfp4_rows(W, ulong(base_row), valid_rows, x, p.num_blocks_per_row, lane, sums);

    #pragma unroll
    for (uint r = 0u; r < MX_ROWS_PER_SG; ++r) {
        if (lane == 0u && r < valid_rows) {
            y[base_row + r] = half(sums[r]);
        }
    }
}

// -----------------------------------------------------------------------------
// 2. mxfp4_g32_moe_gemv_id_f16 (MUL_MAT_ID style, variable-K)
//    W_experts: [E, N, K/32] packed MXFP4 bytes
//    y[k_slot, row] = (W[expert_ids[k_slot], row] . x) [* expert_weights[k_slot]]
//    Variable-K: active_k = min(active_k_ptr[0], max_k); slots >= active_k return
//    before any expert / weight / x loads (zero CPU sync).
//    Grid: (ceil(N / 16), max_k, 1), TG: (32, 4, 1), TG memory: 0 bytes
// -----------------------------------------------------------------------------
kernel void mxfp4_g32_moe_gemv_id_f16(
    device const uchar*          W_experts      [[buffer(0)]],
    device const half*           x              [[buffer(1)]],
    device const uint*           expert_ids     [[buffer(2)]],
    device const float*          expert_weights [[buffer(3)]],
    device half*                 y              [[buffer(4)]],
    constant Mxfp4MoeGemvParams& p              [[buffer(5)]],
    device const uint*           active_k_ptr   [[buffer(6)]],
    uint3 tg_id                                 [[threadgroup_position_in_grid]],
    uint  sg_id                                 [[simdgroup_index_in_threadgroup]],
    uint  lane                                  [[thread_index_in_simdgroup]])
{
    const uint k_slot = tg_id.y;
    const uint active_k = min(active_k_ptr[0], p.max_k);
    if (k_slot >= active_k) {
        return;
    }
    const uint base_row = tg_id.x * MX_ROWS_PER_TG + sg_id * MX_ROWS_PER_SG;
    if (base_row >= p.N) {
        return;
    }
    const uint valid_rows = min(MX_ROWS_PER_SG, p.N - base_row);

    // a7_mxfp4_rows indexes ROWS (multiplies by nb * 17 B internally).
    const ulong row0 = ulong(expert_ids[k_slot]) * ulong(p.N) + ulong(base_row);
    device const half* x_slot = (p.x_is_per_expert != 0u) ? (x + k_slot * p.K) : x;

    float sums[MX_ROWS_PER_SG];
    a7_mxfp4_rows(W_experts, row0, valid_rows, x_slot, p.num_blocks_per_row, lane, sums);

    const float w = (p.apply_weights != 0u) ? expert_weights[k_slot] : 1.0f;
    #pragma unroll
    for (uint r = 0u; r < MX_ROWS_PER_SG; ++r) {
        if (lane == 0u && r < valid_rows) {
            y[k_slot * p.N + base_row + r] = half(sums[r] * w);
        }
    }
}
