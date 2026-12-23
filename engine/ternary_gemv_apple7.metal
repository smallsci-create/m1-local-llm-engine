// =============================================================================
// ternary_gemv_apple7.metal — Apple7 (M1) 1.58-bit Ternary Metal GEMV & MoE
// =============================================================================
// Packing format: TernaryBlock160 (36 B / 160 weights = 1.80 bpw, 4-B aligned)
//   Matches AL-2 (ternary_lut_gemm.h) base-3 packing:
//     5 trits/byte in [0..242], d_i = t_i + 1 in {0, 1, 2},
//     byte = d0 + 3*d1 + 9*d2 + 27*d3 + 81*d4.
//   Division-free exact unpack for v <= 242:
//     q = (v * 171u) >> 9; d = v - q * 3u; v = q;
//   32 lanes x 1 byte (5 trits) = 160 weights per simdgroup iteration!
//   Multiply-free inner loop (add/sub only), 1 FMA per 160-weight block,
//   0 bytes threadgroup memory, zero register spills on Apple7 M1.
//
// Kernels:
//   1. ternary_160_gemv_f16              — dense ternary GEMV
//   2. ternary_160_moe_gemv_id_f16       — MUL_MAT_ID variable-K MoE (active_k_ptr)
//   3. ternary_160_moe_gate_up_silu_f16  — fused ternary MoE gate+up+SiLU (active_k_ptr)
// =============================================================================

#include <metal_stdlib>
#include "q4_types.h"

using namespace metal;

inline float a7_ternary_dot_row(
    device const TernaryBlock160* row_blocks,
    device const half*            x_row,
    uint                          K,
    uint                          num_blocks,
    uint                          lane)
{
    float row_acc = 0.0f;
    for (uint b = 0u; b < num_blocks; ++b) {
        device const TernaryBlock160& blk = row_blocks[b];
        uint v = uint(blk.qs[lane]);
        const uint k0 = b * A7_TERNARY_GROUP_SIZE + lane * 5u;

        float g_acc = 0.0f;
        #pragma unroll
        for (uint i = 0u; i < 5u; ++i) {
            uint q = (v * 171u) >> 9;
            uint d = v - q * 3u;
            v = q;
            const uint idx = k0 + i;
            if (idx < K) {
                float xv = float(x_row[idx]);
                if (d == 2u) {
                    g_acc += xv;
                } else if (d == 0u) {
                    g_acc -= xv;
                }
            }
        }
        row_acc = fma(g_acc, float(blk.scale), row_acc);
    }
    return simd_sum(row_acc);
}

// -----------------------------------------------------------------------------
// 1. ternary_160_gemv_f16
//    y[m] = W_t[m, :] * x[:]
//    Grid: (ceil(M / 4), 1, 1), TG: (128, 1, 1) [4 simdgroups, 0 B TG]
// -----------------------------------------------------------------------------
kernel void ternary_160_gemv_f16(
    device const TernaryBlock160* W [[buffer(0)]],
    device const half*            x [[buffer(1)]],
    device half*                  y [[buffer(2)]],
    constant TernaryGemvParams&   p [[buffer(3)]],
    uint3                         tgid  [[threadgroup_position_in_grid]],
    uint                          sgitg [[simdgroup_index_in_threadgroup]],
    uint                          lane  [[thread_index_in_simdgroup]])
{
    const uint row = tgid.x * 4u + sgitg;
    if (row >= p.M) return;

    device const TernaryBlock160* row_blocks = W + row * p.num_blocks_per_row;
    float sum = a7_ternary_dot_row(row_blocks, x, p.K, p.num_blocks_per_row, lane);
    if (lane == 0u) {
        y[row] = half(sum);
    }
}

// -----------------------------------------------------------------------------
// 2. ternary_160_moe_gemv_id_f16
//    Single-dispatch MUL_MAT_ID ternary MoE GEMV with GPU-side variable-K.
//    Grid: (ceil(N / 4), max_k, 1), TG: (128, 1, 1) [4 simdgroups, 0 B TG]
// -----------------------------------------------------------------------------
kernel void ternary_160_moe_gemv_id_f16(
    device const TernaryBlock160* W_experts      [[buffer(0)]],
    device const half*            x              [[buffer(1)]],
    device const uint*            expert_ids     [[buffer(2)]],
    device const float*           expert_weights [[buffer(3)]],
    device half*                  y              [[buffer(4)]],
    constant TernaryMoeGemvParams& p             [[buffer(5)]],
    device const uint*            active_k_ptr   [[buffer(6)]],
    uint3                         tgid           [[threadgroup_position_in_grid]],
    uint                          sgitg          [[simdgroup_index_in_threadgroup]],
    uint                          lane           [[thread_index_in_simdgroup]])
{
    const uint k_slot = tgid.y;
    const uint ak = min(active_k_ptr[0], p.max_k);
    if (k_slot >= ak) return;

    const uint row = tgid.x * 4u + sgitg;
    if (row >= p.N) return;

    const uint eid = expert_ids[k_slot];
    const ulong expert_stride = ulong(p.N) * ulong(p.num_blocks_per_row);
    device const TernaryBlock160* row_blocks =
        W_experts + ulong(eid) * expert_stride + ulong(row) * ulong(p.num_blocks_per_row);

    device const half* x_row = (p.x_is_per_expert != 0u) ? (x + k_slot * p.K) : x;
    float sum = a7_ternary_dot_row(row_blocks, x_row, p.K, p.num_blocks_per_row, lane);
    if (p.apply_weights != 0u) {
        sum *= expert_weights[k_slot];
    }
    if (lane == 0u) {
        y[k_slot * p.N + row] = half(sum);
    }
}

// -----------------------------------------------------------------------------
// 3. ternary_160_moe_gate_up_silu_f16
//    Fused ternary MoE Gate + Up + SiLU-Mul with GPU-side variable-K.
//    y[k_slot, row] = silu(W_gate[e, row] . x) * (W_up[e, row] . x)
//    Grid: (ceil(N / 4), max_k, 1), TG: (128, 1, 1) [4 simdgroups, 0 B TG]
// -----------------------------------------------------------------------------
kernel void ternary_160_moe_gate_up_silu_f16(
    device const TernaryBlock160* W_gate       [[buffer(0)]],
    device const TernaryBlock160* W_up         [[buffer(1)]],
    device const half*            x            [[buffer(2)]],
    device const uint*            expert_ids   [[buffer(3)]],
    device half*                  y            [[buffer(4)]],
    constant TernaryMoeGemvParams& p           [[buffer(5)]],
    device const uint*            active_k_ptr [[buffer(6)]],
    uint3                         tgid         [[threadgroup_position_in_grid]],
    uint                          sgitg        [[simdgroup_index_in_threadgroup]],
    uint                          lane         [[thread_index_in_simdgroup]])
{
    const uint k_slot = tgid.y;
    const uint ak = min(active_k_ptr[0], p.max_k);
    if (k_slot >= ak) return;

    const uint row = tgid.x * 4u + sgitg;
    if (row >= p.N) return;

    const uint eid = expert_ids[k_slot];
    const ulong expert_stride = ulong(p.N) * ulong(p.num_blocks_per_row);
    const ulong row_off = ulong(eid) * expert_stride + ulong(row) * ulong(p.num_blocks_per_row);

    device const TernaryBlock160* gate_blocks = W_gate + row_off;
    device const TernaryBlock160* up_blocks   = W_up   + row_off;

    float g_sum = a7_ternary_dot_row(gate_blocks, x, p.K, p.num_blocks_per_row, lane);
    float u_sum = a7_ternary_dot_row(up_blocks,   x, p.K, p.num_blocks_per_row, lane);

    if (lane == 0u) {
        float silu_g = g_sum / (1.0f + exp(-g_sum));
        y[k_slot * p.N + row] = half(silu_g * u_sum);
    }
}
