// =============================================================================
// q4_gemv_apple7.metal
// Apple7 (M1, 8-core GPU, 16 GB Unified RAM) Quantized Q4 Group-64 Decode GEMV
// & Fused MoE Dispatch Kernels (MSL 2.4+ / 3.0)
// =============================================================================
//
// Target Architecture Constraints:
//   - SIMD width: 32 threads/simdgroup
//   - Threadgroup size: (32, 4, 1) = 128 threads = 4 simdgroups
//   - Output tiling: ROWS_PER_SG = 4 -> 16 output rows per threadgroup
//   - Threadgroup memory: 0 bytes (strictly <= 32 KB; maximizes occupancy)
//   - Register budget:
//       * q4_g64_gemv_f16 / q4_g64_moe_gemv_id_f16:
//           4 float accumulators + 3 float x-cache + ~10 scalar/ptr regs (< 24 regs/thread)
//       * q4_g64_moe_gate_up_silu_f16:
//           8 float accumulators (4 gate + 4 up) + 3 float x-cache + ~12 regs (< 32 regs/thread)
//     -> Zero register spills on Apple7.
//
// Factored Dequant-in-Register Math:
//   For each 64-element Q4G64Block:
//     sum_{i=0..63} (q_i * scale + bias) * x_i
//       = scale * sum_{i=0..63} (q_i * x_i) + bias * sum_{i=0..63} x_i
//   Across 32 lanes, lane l handles byte qs[l] (elements 2*l and 2*l+1):
//     - Coalesced 32-byte L1 load for qs[0..31]
//     - Coalesced 128-byte load for x[0..63] (half2 per lane), reused across all 4 rows
//     - sum_x = x0 + x1 computed ONCE per block for all 4 rows (8 rows in fused gate+up)
//     - Zero simd_sum inside the K loop; single simd_sum per row at epilogue.
// =============================================================================

#include <metal_stdlib>
#include "q4_types.h"

using namespace metal;

constant constexpr uint ROWS_PER_SG = 4u;
constant constexpr uint SG_PER_TG   = 4u;
constant constexpr uint ROWS_PER_TG = ROWS_PER_SG * SG_PER_TG; // 16

// -----------------------------------------------------------------------------
// Kernel 1: q4_g64_gemv_f16
//   y[M] = W_q4[M, K/64] * x[K]
//   Grid: threadgroups = (ceil(M / 16), 1, 1), threads_per_tg = (32, 4, 1)
//   TG memory: 0 bytes
// -----------------------------------------------------------------------------
kernel void q4_g64_gemv_f16(
    device const Q4G64Block* W       [[buffer(0)]],
    device const half*       x       [[buffer(1)]],
    device       half*       y       [[buffer(2)]],
    constant     GemvParams& params  [[buffer(3)]],
    uint3 tg_id                      [[threadgroup_position_in_grid]],
    uint  sg_id                      [[simdgroup_index_in_threadgroup]],
    uint  lane                       [[thread_index_in_simdgroup]]
) {
    const uint base_row = tg_id.x * ROWS_PER_TG + sg_id * ROWS_PER_SG;
    if (base_row >= params.M) {
        return;
    }

    const uint nb = params.num_blocks_per_row;
    const uint valid_rows = min(ROWS_PER_SG, params.M - base_row);

    // Precompute row base pointers (clamped for tail rows so inner loop is branchless)
    device const Q4G64Block* row_ptr[ROWS_PER_SG];
    #pragma unroll
    for (uint r = 0; r < ROWS_PER_SG; ++r) {
        const uint row_idx = base_row + min(r, valid_rows - 1u);
        row_ptr[r] = W + (ulong)row_idx * (ulong)nb;
    }

    float acc[ROWS_PER_SG] = { 0.0f, 0.0f, 0.0f, 0.0f };

    device const half2* x2 = reinterpret_cast<device const half2*>(x);

    for (uint b = 0; b < nb; ++b) {
        // Coalesced half2 load: lane l reads x[64*b + 2*l .. 64*b + 2*l + 1]
        const half2 xv = x2[b * A7_SIMD_WIDTH + lane];
        const float x0 = float(xv.x);
        const float x1 = float(xv.y);
        const float sum_x = x0 + x1;

        #pragma unroll
        for (uint r = 0; r < ROWS_PER_SG; ++r) {
            device const Q4G64Block& blk = row_ptr[r][b];
            const uchar packed = blk.qs[lane];
            const float q0 = float(packed & 0x0Fu);
            const float q1 = float(packed >> 4u);
            const float dot_q = fma(q0, x0, q1 * x1);
            acc[r] = fma(float(blk.scale), dot_q, fma(float(blk.bias), sum_x, acc[r]));
        }
    }

    #pragma unroll
    for (uint r = 0; r < ROWS_PER_SG; ++r) {
        const float sum = simd_sum(acc[r]);
        if (lane == 0u && r < valid_rows) {
            y[base_row + r] = half(sum);
        }
    }
}

// -----------------------------------------------------------------------------
// Kernel 2: q4_g64_moe_gemv_id_f16 (MUL_MAT_ID style)
//   Dispatches all top_k active experts in ONE Metal grid without CPU sync.
//   W_experts: [E, N, K/64]
//   expert_ids: [top_k] (uint32)
//   expert_weights: [top_k] (float32, used iff params.apply_weights != 0)
//   x: [K] if x_is_per_expert == 0, else [top_k, K]
//   y: [top_k, N]
//   Grid: threadgroups = (ceil(N / 16), max_k, 1), threads_per_tg = (32, 4, 1)
//   Variable-K: active_k = min(active_k_ptr[0], max_k); tg_y >= active_k returns
//   immediately (0 DRAM weight reads) -> zero-CPU-sync GPU-driven Adaptive Top-K.
//   TG memory: 0 bytes
// -----------------------------------------------------------------------------
kernel void q4_g64_moe_gemv_id_f16(
    device const Q4G64Block*    W_experts      [[buffer(0)]],
    device const half*          x              [[buffer(1)]],
    device const uint*          expert_ids     [[buffer(2)]],
    device const float*         expert_weights [[buffer(3)]],
    device       half*          y              [[buffer(4)]],
    constant     MoeGemvParams& params         [[buffer(5)]],
    device const uint*          active_k_ptr   [[buffer(6)]],
    uint3 tg_id                                [[threadgroup_position_in_grid]],
    uint  sg_id                                [[simdgroup_index_in_threadgroup]],
    uint  lane                                 [[thread_index_in_simdgroup]]
) {
    // Variable-K early exit BEFORE any expert_ids / weight / x loads.
    const uint k_slot = tg_id.y;
    const uint active_k = min(active_k_ptr[0], params.max_k);
    if (k_slot >= active_k) {
        return;
    }
    const uint base_row = tg_id.x * ROWS_PER_TG + sg_id * ROWS_PER_SG;
    if (base_row >= params.N) {
        return;
    }

    const uint expert_id = expert_ids[k_slot];
    const uint nb = params.num_blocks_per_row;
    const uint valid_rows = min(ROWS_PER_SG, params.N - base_row);

    const ulong expert_stride = (ulong)params.N * (ulong)nb;
    device const Q4G64Block* W_e = W_experts + (ulong)expert_id * expert_stride;

    device const Q4G64Block* row_ptr[ROWS_PER_SG];
    #pragma unroll
    for (uint r = 0; r < ROWS_PER_SG; ++r) {
        const uint row_idx = base_row + min(r, valid_rows - 1u);
        row_ptr[r] = W_e + (ulong)row_idx * (ulong)nb;
    }

    device const half* x_slot = x + (params.x_is_per_expert ? ((ulong)k_slot * (ulong)params.K) : 0ul);
    device const half2* x2 = reinterpret_cast<device const half2*>(x_slot);

    float acc[ROWS_PER_SG] = { 0.0f, 0.0f, 0.0f, 0.0f };

    for (uint b = 0; b < nb; ++b) {
        const half2 xv = x2[b * A7_SIMD_WIDTH + lane];
        const float x0 = float(xv.x);
        const float x1 = float(xv.y);
        const float sum_x = x0 + x1;

        #pragma unroll
        for (uint r = 0; r < ROWS_PER_SG; ++r) {
            device const Q4G64Block& blk = row_ptr[r][b];
            const uchar packed = blk.qs[lane];
            const float q0 = float(packed & 0x0Fu);
            const float q1 = float(packed >> 4u);
            const float dot_q = fma(q0, x0, q1 * x1);
            acc[r] = fma(float(blk.scale), dot_q, fma(float(blk.bias), sum_x, acc[r]));
        }
    }

    const float w_scale = (params.apply_weights != 0u) ? expert_weights[k_slot] : 1.0f;
    device half* y_slot = y + (ulong)k_slot * (ulong)params.N;

    #pragma unroll
    for (uint r = 0; r < ROWS_PER_SG; ++r) {
        const float sum = simd_sum(acc[r]);
        if (lane == 0u && r < valid_rows) {
            y_slot[base_row + r] = half(sum * w_scale);
        }
    }
}

// -----------------------------------------------------------------------------
// Kernel 3: q4_g64_moe_gate_up_silu_f16
//   Fused MoE Gate + Up + SiLU-Mul in ONE dispatch:
//     out[k, row] = silu(W_gate[e_k, row] . x) * (W_up[e_k, row] . x)
//   Halves x vector loads and eliminates intermediate gate/up global writes.
//   Grid: threadgroups = (ceil(N_inter / 16), max_k, 1), threads_per_tg = (32, 4, 1)
//   Variable-K: active_k = min(active_k_ptr[0], max_k); tg_y >= active_k returns
//   immediately (0 DRAM weight reads).
//   TG memory: 0 bytes
// -----------------------------------------------------------------------------
kernel void q4_g64_moe_gate_up_silu_f16(
    device const Q4G64Block*    W_gate     [[buffer(0)]],
    device const Q4G64Block*    W_up       [[buffer(1)]],
    device const half*          x          [[buffer(2)]],
    device const uint*          expert_ids [[buffer(3)]],
    device       half*          out        [[buffer(4)]],
    constant     MoeGemvParams& params     [[buffer(5)]],
    device const uint*          active_k_ptr [[buffer(6)]],
    uint3 tg_id                            [[threadgroup_position_in_grid]],
    uint  sg_id                            [[simdgroup_index_in_threadgroup]],
    uint  lane                             [[thread_index_in_simdgroup]]
) {
    // Variable-K early exit BEFORE any expert_ids / weight / x loads.
    const uint k_slot = tg_id.y;
    const uint active_k = min(active_k_ptr[0], params.max_k);
    if (k_slot >= active_k) {
        return;
    }
    const uint base_row = tg_id.x * ROWS_PER_TG + sg_id * ROWS_PER_SG;
    if (base_row >= params.N) {
        return;
    }

    const uint expert_id = expert_ids[k_slot];
    const uint nb = params.num_blocks_per_row;
    const uint valid_rows = min(ROWS_PER_SG, params.N - base_row);

    const ulong expert_stride = (ulong)params.N * (ulong)nb;
    device const Q4G64Block* Wg_e = W_gate + (ulong)expert_id * expert_stride;
    device const Q4G64Block* Wu_e = W_up   + (ulong)expert_id * expert_stride;

    device const Q4G64Block* gate_ptr[ROWS_PER_SG];
    device const Q4G64Block* up_ptr[ROWS_PER_SG];
    #pragma unroll
    for (uint r = 0; r < ROWS_PER_SG; ++r) {
        const uint row_idx = base_row + min(r, valid_rows - 1u);
        gate_ptr[r] = Wg_e + (ulong)row_idx * (ulong)nb;
        up_ptr[r]   = Wu_e + (ulong)row_idx * (ulong)nb;
    }

    device const half* x_slot = x + (params.x_is_per_expert ? ((ulong)k_slot * (ulong)params.K) : 0ul);
    device const half2* x2 = reinterpret_cast<device const half2*>(x_slot);

    float acc_g[ROWS_PER_SG] = { 0.0f, 0.0f, 0.0f, 0.0f };
    float acc_u[ROWS_PER_SG] = { 0.0f, 0.0f, 0.0f, 0.0f };

    for (uint b = 0; b < nb; ++b) {
        const half2 xv = x2[b * A7_SIMD_WIDTH + lane];
        const float x0 = float(xv.x);
        const float x1 = float(xv.y);
        const float sum_x = x0 + x1;

        #pragma unroll
        for (uint r = 0; r < ROWS_PER_SG; ++r) {
            // Gate block
            device const Q4G64Block& bg = gate_ptr[r][b];
            const uchar pg = bg.qs[lane];
            const float dg = fma(float(pg & 0x0Fu), x0, float(pg >> 4u) * x1);
            acc_g[r] = fma(float(bg.scale), dg, fma(float(bg.bias), sum_x, acc_g[r]));

            // Up block
            device const Q4G64Block& bu = up_ptr[r][b];
            const uchar pu = bu.qs[lane];
            const float du = fma(float(pu & 0x0Fu), x0, float(pu >> 4u) * x1);
            acc_u[r] = fma(float(bu.scale), du, fma(float(bu.bias), sum_x, acc_u[r]));
        }
    }

    device half* out_slot = out + (ulong)k_slot * (ulong)params.N;

    #pragma unroll
    for (uint r = 0; r < ROWS_PER_SG; ++r) {
        const float g = simd_sum(acc_g[r]);
        const float u = simd_sum(acc_u[r]);
        if (lane == 0u && r < valid_rows) {
            const float silu_g = g / (1.0f + exp(-g));
            out_slot[base_row + r] = half(silu_g * u);
        }
    }
}

// -----------------------------------------------------------------------------
// Kernel 4: q4_g64_gemv_bias_f16
//   y[M] = half(W_q4[M, K/64] * x[K] + bias[M])
//   Used for Qwen2 / Qwen2.5 Q/K/V projections with additive F16 bias.
//   Grid: threadgroups = (ceil(M / 16), 1, 1), threads_per_tg = (32, 4, 1)
//   TG memory: 0 bytes
// -----------------------------------------------------------------------------
kernel void q4_g64_gemv_bias_f16(
    device const Q4G64Block* W       [[buffer(0)]],
    device const half*       x       [[buffer(1)]],
    device       half*       y       [[buffer(2)]],
    constant     GemvParams& params  [[buffer(3)]],
    device const half*       bias    [[buffer(4)]],
    uint3 tg_id                      [[threadgroup_position_in_grid]],
    uint  sg_id                      [[simdgroup_index_in_threadgroup]],
    uint  lane                       [[thread_index_in_simdgroup]]
) {
    const uint base_row = tg_id.x * ROWS_PER_TG + sg_id * ROWS_PER_SG;
    if (base_row >= params.M) {
        return;
    }

    const uint nb = params.num_blocks_per_row;
    const uint valid_rows = min(ROWS_PER_SG, params.M - base_row);

    device const Q4G64Block* row_ptr[ROWS_PER_SG];
    #pragma unroll
    for (uint r = 0; r < ROWS_PER_SG; ++r) {
        const uint row_idx = base_row + min(r, valid_rows - 1u);
        row_ptr[r] = W + (ulong)row_idx * (ulong)nb;
    }

    float acc[ROWS_PER_SG] = { 0.0f, 0.0f, 0.0f, 0.0f };
    device const half2* x2 = reinterpret_cast<device const half2*>(x);

    for (uint b = 0; b < nb; ++b) {
        const half2 xv = x2[b * A7_SIMD_WIDTH + lane];
        const float x0 = float(xv.x);
        const float x1 = float(xv.y);
        const float sum_x = x0 + x1;

        #pragma unroll
        for (uint r = 0; r < ROWS_PER_SG; ++r) {
            device const Q4G64Block& blk = row_ptr[r][b];
            const uchar packed = blk.qs[lane];
            const float q0 = float(packed & 0x0Fu);
            const float q1 = float(packed >> 4u);
            const float dot_q = fma(q0, x0, q1 * x1);
            acc[r] = fma(float(blk.scale), dot_q, fma(float(blk.bias), sum_x, acc[r]));
        }
    }

    #pragma unroll
    for (uint r = 0; r < ROWS_PER_SG; ++r) {
        const float sum = simd_sum(acc[r]);
        if (lane == 0u && r < valid_rows) {
            y[base_row + r] = half(sum + float(bias[base_row + r]));
        }
    }
}

// -----------------------------------------------------------------------------
// Kernel 5: q4_g64_gemv_f32
//   y_f32[M] = float(W_q4[M, K/64] * x[K])
//   Used for full-vocab LM head logits in FP32 (avoids FP16 logit truncation).
//   Grid: threadgroups = (ceil(M / 16), 1, 1), threads_per_tg = (32, 4, 1)
//   TG memory: 0 bytes
// -----------------------------------------------------------------------------
kernel void q4_g64_gemv_f32(
    device const Q4G64Block* W       [[buffer(0)]],
    device const half*       x       [[buffer(1)]],
    device       float*      y       [[buffer(2)]],
    constant     GemvParams& params  [[buffer(3)]],
    uint3 tg_id                      [[threadgroup_position_in_grid]],
    uint  sg_id                      [[simdgroup_index_in_threadgroup]],
    uint  lane                       [[thread_index_in_simdgroup]]
) {
    const uint base_row = tg_id.x * ROWS_PER_TG + sg_id * ROWS_PER_SG;
    if (base_row >= params.M) {
        return;
    }

    const uint nb = params.num_blocks_per_row;
    const uint valid_rows = min(ROWS_PER_SG, params.M - base_row);

    device const Q4G64Block* row_ptr[ROWS_PER_SG];
    #pragma unroll
    for (uint r = 0; r < ROWS_PER_SG; ++r) {
        const uint row_idx = base_row + min(r, valid_rows - 1u);
        row_ptr[r] = W + (ulong)row_idx * (ulong)nb;
    }

    float acc[ROWS_PER_SG] = { 0.0f, 0.0f, 0.0f, 0.0f };
    device const half2* x2 = reinterpret_cast<device const half2*>(x);

    for (uint b = 0; b < nb; ++b) {
        const half2 xv = x2[b * A7_SIMD_WIDTH + lane];
        const float x0 = float(xv.x);
        const float x1 = float(xv.y);
        const float sum_x = x0 + x1;

        #pragma unroll
        for (uint r = 0; r < ROWS_PER_SG; ++r) {
            device const Q4G64Block& blk = row_ptr[r][b];
            const uchar packed = blk.qs[lane];
            const float q0 = float(packed & 0x0Fu);
            const float q1 = float(packed >> 4u);
            const float dot_q = fma(q0, x0, q1 * x1);
            acc[r] = fma(float(blk.scale), dot_q, fma(float(blk.bias), sum_x, acc[r]));
        }
    }

    #pragma unroll
    for (uint r = 0; r < ROWS_PER_SG; ++r) {
        const float sum = simd_sum(acc[r]);
        if (lane == 0u && r < valid_rows) {
            y[base_row + r] = sum;
        }
    }
}
