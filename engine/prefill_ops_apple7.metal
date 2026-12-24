// =============================================================================
// prefill_ops_apple7.metal
// Apple7 (M1, 8-core GPU, 16 GB Unified RAM) Chunked Batched Prefill Kernels
// (MSL 2.4+ / 3.0)
// =============================================================================
//
// Kernels & Threadgroup Memory Budgets (all strictly <= 32 KB; 0 scalar TG):
//   1. q4_g64_gemm_f16            : 12,544 B TG (X_tg[32][66] half + W_tg[32][65] float)
//                                   Tile BM=32, BN=32, BK=64; TG=(16,8,1)=128 threads
//   2. q4_g64_gemm_f32            : 12,544 B TG (same tile, FP32 output)
//   3. embed_gather_batch_q4_f16  : 0 B TG; Grid=(D/64, C, 1), TG=(32, 1, 1)
//   4. embed_gather_batch_f16     : 0 B TG; Grid=(ceil(D/256), C, 1), TG=(256, 1, 1)
//   5. rmsnorm_batch_f16_f32      : 36 B TG (sg_sums[8] + shared_inv_rms[1]);
//                                   Grid=(C, 1, 1), TG=(128, 1, 1)
//   6. qk_norm_batch_f16          : 0 B TG; Grid=(n_heads, C, 1), TG=(32, 1, 1)
//   7. rope_kv_append_batch_f32   : 0 B TG; Grid=(n_heads + n_kv_heads, C, 1), TG=(128, 1, 1)
//   8. rope_kv_append_batch_f16   : 0 B TG; Grid=(n_heads + n_kv_heads, C, 1), TG=(128, 1, 1)
//   9. prefill_causal_attn_f32    : 27,840 B TG (FlashAttention 2D KV-tiled, BQ=16, BK=16, simdgroup_float8x8)
//                                   Grid=(ceil(C/16), n_heads, 1), TG=(128, 1, 1)
//  10. prefill_causal_attn_f16    : 24,768 B TG (FlashAttention 2D KV-tiled, BQ=16, BK=32, simdgroup_half8x8->f32)
//                                   Grid=(ceil(C/16), n_heads, 1), TG=(128, 1, 1)
//  11. swiglu_batch_f16           : 0 B TG; Grid=(ceil(n/256), 1, 1), TG=(256, 1, 1)
//  12. residual_add_batch_f16     : 0 B TG; Grid=(ceil(n/256), 1, 1), TG=(256, 1, 1)
//
// All accumulations use FP32; zero C x L score materialization in attention;
// feeds directly into the existing FP32/FP16 KV cache + Split-KV decode path.
// =============================================================================

#include <metal_stdlib>
#ifndef A7_METAL_SYNTAX_CHECK
#include <metal_simdgroup_matrix>
#endif
#include "q4_types.h"

using namespace metal;

constant constexpr uint PF_BM = 32u;
constant constexpr uint PF_BN = 32u;
constant constexpr uint PF_BK = 64u;

// -----------------------------------------------------------------------------
// Kernel 1: q4_g64_gemm_f16
//   Y_f16[M, N] = half(X_f16[M, K] @ dequant(W[N, K/64])^T (+ bias_f16[N]))
//   Grid: threadgroups = (ceil(N/32), ceil(M/32), 1), threads_per_tg = (16, 8, 1)
//   TG memory: 32*66*2 + 32*65*4 = 4,224 + 8,320 = 12,544 bytes (<= 16 KB)
// -----------------------------------------------------------------------------
kernel void q4_g64_gemm_f16(
    device const Q4G64Block*   W      [[buffer(0)]],
    device const half*         X      [[buffer(1)]],
    device       half*         Y      [[buffer(2)]],
    constant     Q4GemmParams& params [[buffer(3)]],
    device const half*         bias   [[buffer(4)]],
    uint3 tg_id                       [[threadgroup_position_in_grid]],
    uint3 tid_3d                      [[thread_position_in_threadgroup]]
) {
    const uint n_tile = tg_id.x * PF_BN;
    const uint m_tile = tg_id.y * PF_BM;
    if (n_tile >= params.N || m_tile >= params.M) {
        return;
    }

    const uint tx  = tid_3d.x;          // 0..15 (2 output cols per thread)
    const uint ty  = tid_3d.y;          // 0..7  (4 output rows per thread)
    const uint tid = ty * 16u + tx;     // 0..127

    // Bank-conflict-padded TG tiles: 12,544 B total
    threadgroup half  X_tg[PF_BM][PF_BK + 2u];
    threadgroup float W_tg[PF_BN][PF_BK + 1u];

    float acc[4][2];
    #pragma unroll
    for (uint r = 0; r < 4u; ++r) {
        acc[r][0] = 0.0f;
        acc[r][1] = 0.0f;
    }

    const uint nb = params.num_blocks_per_row;
    const uint K  = params.K;
    const uint N  = params.N;
    const uint M  = params.M;

    // Cooperative load indexing: 128 threads -> 4 threads per 64-elem row
    const uint load_row = tid >> 2u;    // 0..31
    const uint load_sub = tid & 3u;     // 0..3 (each loads 16 elems = 8 packed bytes)
    const uint m_global = m_tile + load_row;
    const uint n_global = n_tile + load_row;

    for (uint b = 0u; b < nb; ++b) {
        const uint k_base = b * PF_BK + load_sub * 16u;

        // 1. Load X tile [32, 64] (half -> TG half)
        if (m_global < M) {
            device const half* x_ptr = X + (ulong)m_global * (ulong)K + (ulong)k_base;
            #pragma unroll
            for (uint i = 0u; i < 16u; ++i) {
                X_tg[load_row][load_sub * 16u + i] = x_ptr[i];
            }
        } else {
            #pragma unroll
            for (uint i = 0u; i < 16u; ++i) {
                X_tg[load_row][load_sub * 16u + i] = half(0.0f);
            }
        }

        // 2. Dequantize W tile [32, 64] (Q4G64Block -> TG float)
        if (n_global < N) {
            device const Q4G64Block& blk = W[(ulong)n_global * (ulong)nb + (ulong)b];
            const float sc = float(blk.scale);
            const float bs = float(blk.bias);
            const uint byte_base = load_sub * 8u;
            const uint elem_base = load_sub * 16u;
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) {
                const uchar packed = blk.qs[byte_base + j];
                const float q0 = float(packed & 0x0Fu);
                const float q1 = float(packed >> 4u);
                W_tg[load_row][elem_base + 2u * j]      = fma(q0, sc, bs);
                W_tg[load_row][elem_base + 2u * j + 1u] = fma(q1, sc, bs);
            }
        } else {
            const uint elem_base = load_sub * 16u;
            #pragma unroll
            for (uint i = 0u; i < 16u; ++i) {
                W_tg[load_row][elem_base + i] = 0.0f;
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Outer-product FMA over BK = 64 (4x2 outputs/thread)
        const uint m0 = ty * 4u;
        const uint n0 = tx * 2u;
        for (uint k = 0u; k < PF_BK; ++k) {
            const float w0 = W_tg[n0][k];
            const float w1 = W_tg[n0 + 1u][k];
            #pragma unroll
            for (uint r = 0u; r < 4u; ++r) {
                const float xv = float(X_tg[m0 + r][k]);
                acc[r][0] = fma(xv, w0, acc[r][0]);
                acc[r][1] = fma(xv, w1, acc[r][1]);
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 4. Epilogue: optional bias + bounds-checked store
    const uint m_out_base = m_tile + ty * 4u;
    const uint n_out0     = n_tile + tx * 2u;
    const uint n_out1     = n_out0 + 1u;
    const float b0 = (params.has_bias != 0u && n_out0 < N) ? float(bias[n_out0]) : 0.0f;
    const float b1 = (params.has_bias != 0u && n_out1 < N) ? float(bias[n_out1]) : 0.0f;

    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
        const uint mr = m_out_base + r;
        if (mr < M) {
            const ulong row_off = (ulong)mr * (ulong)N;
            if (n_out0 < N) {
                Y[row_off + n_out0] = half(acc[r][0] + b0);
            }
            if (n_out1 < N) {
                Y[row_off + n_out1] = half(acc[r][1] + b1);
            }
        }
    }
}

// -----------------------------------------------------------------------------
// Kernel 2: q4_g64_gemm_f32
//   Y_f32[M, N] = X_f16[M, K] @ dequant(W[N, K/64])^T (+ bias_f16[N])
//   Grid: threadgroups = (ceil(N/32), ceil(M/32), 1), threads_per_tg = (16, 8, 1)
//   TG memory: 12,544 bytes (<= 16 KB)
// -----------------------------------------------------------------------------
kernel void q4_g64_gemm_f32(
    device const Q4G64Block*   W      [[buffer(0)]],
    device const half*         X      [[buffer(1)]],
    device       float*        Y      [[buffer(2)]],
    constant     Q4GemmParams& params [[buffer(3)]],
    device const half*         bias   [[buffer(4)]],
    uint3 tg_id                       [[threadgroup_position_in_grid]],
    uint3 tid_3d                      [[thread_position_in_threadgroup]]
) {
    const uint n_tile = tg_id.x * PF_BN;
    const uint m_tile = tg_id.y * PF_BM;
    if (n_tile >= params.N || m_tile >= params.M) {
        return;
    }

    const uint tx  = tid_3d.x;
    const uint ty  = tid_3d.y;
    const uint tid = ty * 16u + tx;

    threadgroup half  X_tg[PF_BM][PF_BK + 2u];
    threadgroup float W_tg[PF_BN][PF_BK + 1u];

    float acc[4][2];
    #pragma unroll
    for (uint r = 0; r < 4u; ++r) {
        acc[r][0] = 0.0f;
        acc[r][1] = 0.0f;
    }

    const uint nb = params.num_blocks_per_row;
    const uint K  = params.K;
    const uint N  = params.N;
    const uint M  = params.M;

    const uint load_row = tid >> 2u;
    const uint load_sub = tid & 3u;
    const uint m_global = m_tile + load_row;
    const uint n_global = n_tile + load_row;

    for (uint b = 0u; b < nb; ++b) {
        const uint k_base = b * PF_BK + load_sub * 16u;

        if (m_global < M) {
            device const half* x_ptr = X + (ulong)m_global * (ulong)K + (ulong)k_base;
            #pragma unroll
            for (uint i = 0u; i < 16u; ++i) {
                X_tg[load_row][load_sub * 16u + i] = x_ptr[i];
            }
        } else {
            #pragma unroll
            for (uint i = 0u; i < 16u; ++i) {
                X_tg[load_row][load_sub * 16u + i] = half(0.0f);
            }
        }

        if (n_global < N) {
            device const Q4G64Block& blk = W[(ulong)n_global * (ulong)nb + (ulong)b];
            const float sc = float(blk.scale);
            const float bs = float(blk.bias);
            const uint byte_base = load_sub * 8u;
            const uint elem_base = load_sub * 16u;
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) {
                const uchar packed = blk.qs[byte_base + j];
                const float q0 = float(packed & 0x0Fu);
                const float q1 = float(packed >> 4u);
                W_tg[load_row][elem_base + 2u * j]      = fma(q0, sc, bs);
                W_tg[load_row][elem_base + 2u * j + 1u] = fma(q1, sc, bs);
            }
        } else {
            const uint elem_base = load_sub * 16u;
            #pragma unroll
            for (uint i = 0u; i < 16u; ++i) {
                W_tg[load_row][elem_base + i] = 0.0f;
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint m0 = ty * 4u;
        const uint n0 = tx * 2u;
        for (uint k = 0u; k < PF_BK; ++k) {
            const float w0 = W_tg[n0][k];
            const float w1 = W_tg[n0 + 1u][k];
            #pragma unroll
            for (uint r = 0u; r < 4u; ++r) {
                const float xv = float(X_tg[m0 + r][k]);
                acc[r][0] = fma(xv, w0, acc[r][0]);
                acc[r][1] = fma(xv, w1, acc[r][1]);
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint m_out_base = m_tile + ty * 4u;
    const uint n_out0     = n_tile + tx * 2u;
    const uint n_out1     = n_out0 + 1u;
    const float b0 = (params.has_bias != 0u && n_out0 < N) ? float(bias[n_out0]) : 0.0f;
    const float b1 = (params.has_bias != 0u && n_out1 < N) ? float(bias[n_out1]) : 0.0f;

    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
        const uint mr = m_out_base + r;
        if (mr < M) {
            const ulong row_off = (ulong)mr * (ulong)N;
            if (n_out0 < N) {
                Y[row_off + n_out0] = acc[r][0] + b0;
            }
            if (n_out1 < N) {
                Y[row_off + n_out1] = acc[r][1] + b1;
            }
        }
    }
}

// -----------------------------------------------------------------------------
// Kernel 3: embed_gather_batch_q4_f16
//   Gathers & dequantizes C Q4G64 embedding rows into out_f16[C, hidden_size].
//   Grid: threadgroups = (D/64, C, 1), threads_per_tg = (32, 1, 1)
//   TG memory: 0 bytes
// -----------------------------------------------------------------------------
kernel void embed_gather_batch_q4_f16(
    device const Q4G64Block*         embed_q4 [[buffer(0)]],
    device const uint*               tok_ids  [[buffer(1)]],
    device       half*               out_f16  [[buffer(2)]],
    constant     PrefillEmbedParams& params   [[buffer(3)]],
    uint3 tg_id                               [[threadgroup_position_in_grid]],
    uint  lane                                [[thread_index_in_simdgroup]]
) {
    const uint b = tg_id.x;
    const uint t = tg_id.y;
    if (b >= params.num_blocks_per_row || t >= params.chunk_len) {
        return;
    }
    const uint tok = tok_ids[t];
    if (tok >= params.vocab_size) {
        return;
    }
    device const Q4G64Block& blk = embed_q4[(ulong)tok * (ulong)params.num_blocks_per_row + (ulong)b];
    const float sc = float(blk.scale);
    const float bs = float(blk.bias);
    const uchar packed = blk.qs[lane];
    const float q0 = float(packed & 0x0Fu);
    const float q1 = float(packed >> 4u);
    const ulong dst = (ulong)t * (ulong)params.hidden_size + (ulong)b * 64ul + (ulong)(2u * lane);
    out_f16[dst]      = half(fma(q0, sc, bs));
    out_f16[dst + 1u] = half(fma(q1, sc, bs));
}

// -----------------------------------------------------------------------------
// Kernel 4: embed_gather_batch_f16
//   Gathers C FP16 embedding rows into out_f16[C, hidden_size].
//   Grid: threadgroups = (ceil(D/256), C, 1), threads_per_tg = (256, 1, 1)
//   TG memory: 0 bytes
// -----------------------------------------------------------------------------
kernel void embed_gather_batch_f16(
    device const half*               embed_f16 [[buffer(0)]],
    device const uint*               tok_ids   [[buffer(1)]],
    device       half*               out_f16   [[buffer(2)]],
    constant     PrefillEmbedParams& params    [[buffer(3)]],
    uint3 tg_id                                [[threadgroup_position_in_grid]],
    uint  tid                                  [[thread_index_in_threadgroup]]
) {
    const uint d = tg_id.x * 256u + tid;
    const uint t = tg_id.y;
    if (d >= params.hidden_size || t >= params.chunk_len) {
        return;
    }
    const uint tok = tok_ids[t];
    if (tok >= params.vocab_size) {
        return;
    }
    out_f16[(ulong)t * (ulong)params.hidden_size + (ulong)d] =
        embed_f16[(ulong)tok * (ulong)params.hidden_size + (ulong)d];
}

// -----------------------------------------------------------------------------
// Kernel 5: rmsnorm_batch_f16_f32
//   Batched single-pass fused RMSNorm over [C, dim] with optional residual add:
//     if (has_residual) x[t, i] = half(float(x[t, i]) + float(residual[t, i]))
//     out[t, i] = half(float(x[t, i]) * rsqrt(mean(x[t]^2) + eps) * float(weight[i]))
//   Grid: threadgroups = (C, 1, 1), threads_per_tg = (128, 1, 1)
//   TG memory: 36 bytes (sg_sums[8] + shared_inv_rms[1])
// -----------------------------------------------------------------------------
kernel void rmsnorm_batch_f16_f32(
    device       half*                 x        [[buffer(0)]],
    device const half*                 residual [[buffer(1)]],
    device const half*                 weight   [[buffer(2)]],
    device       half*                 out      [[buffer(3)]],
    constant     PrefillRmsNormParams& params   [[buffer(4)]],
    uint3 tg_id                                 [[threadgroup_position_in_grid]],
    uint  tid                                   [[thread_index_in_threadgroup]],
    uint3 tg_size3                              [[threads_per_threadgroup]],
    uint  sg_id                                 [[simdgroup_index_in_threadgroup]],
    uint  lane                                  [[thread_index_in_simdgroup]]
) {
    const uint t = tg_id.x;
    const uint tg_size = tg_size3.x;
    if (t >= params.chunk_len) {
        return;
    }

    threadgroup float sg_sums[8];
    threadgroup float shared_inv_rms[1];

    const ulong row_off = (ulong)t * (ulong)params.dim;
    device       half* x_row   = x + row_off;
    device const half* res_row = residual + row_off;
    device       half* out_row = out + row_off;

    float v_reg[16];
    float local_sq = 0.0f;
    uint reg_idx = 0u;
    if (params.has_residual != 0u) {
        for (uint i = tid; i < params.dim; i += tg_size, ++reg_idx) {
            const float v = float(x_row[i]) + float(res_row[i]);
            x_row[i] = half(v);
            if (reg_idx < 16u) v_reg[reg_idx] = v;
            local_sq = fma(v, v, local_sq);
        }
    } else {
        for (uint i = tid; i < params.dim; i += tg_size, ++reg_idx) {
            const float v = float(x_row[i]);
            if (reg_idx < 16u) v_reg[reg_idx] = v;
            local_sq = fma(v, v, local_sq);
        }
    }

    const float sg_sq = simd_sum(local_sq);
    if (lane == 0u) {
        sg_sums[sg_id] = sg_sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        const uint num_sgs = (tg_size + A7_SIMD_WIDTH - 1u) / A7_SIMD_WIDTH;
        float total_sq = 0.0f;
        for (uint s = 0u; s < num_sgs; ++s) {
            total_sq += sg_sums[s];
        }
        shared_inv_rms[0] = rsqrt(total_sq / float(params.dim) + params.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inv_rms = shared_inv_rms[0];
    reg_idx = 0u;
    for (uint i = tid; i < params.dim; i += tg_size, ++reg_idx) {
        const float xv = (reg_idx < 16u) ? v_reg[reg_idx] : float(x_row[i]);
        out_row[i] = half(xv * inv_rms * float(weight[i]));
    }
}

// -----------------------------------------------------------------------------
// Kernel 6: qk_norm_batch_f16
//   Per-head in-place RMSNorm over [C, n_heads, head_dim] (Qwen3 QK-norm).
//   Grid: threadgroups = (n_heads, C, 1), threads_per_tg = (32, 1, 1)
//   TG memory: 0 bytes
// -----------------------------------------------------------------------------
kernel void qk_norm_batch_f16(
    device       half*                x      [[buffer(0)]],
    device const half*                weight [[buffer(1)]],
    constant     PrefillQkNormParams& params [[buffer(2)]],
    uint3 tg_id                              [[threadgroup_position_in_grid]],
    uint  lane                               [[thread_index_in_simdgroup]]
) {
    const uint h = tg_id.x;
    const uint t = tg_id.y;
    if (h >= params.n_heads || t >= params.chunk_len) {
        return;
    }
    const uint hd = params.head_dim;
    device half* row = x + ((ulong)t * (ulong)params.n_heads + (ulong)h) * (ulong)hd;

    float v_reg[8];
    float local_sq = 0.0f;
    uint reg_idx = 0u;
    for (uint i = lane; i < hd; i += A7_SIMD_WIDTH, ++reg_idx) {
        const float v = float(row[i]);
        if (reg_idx < 8u) v_reg[reg_idx] = v;
        local_sq = fma(v, v, local_sq);
    }
    const float inv_rms = rsqrt(simd_sum(local_sq) / float(hd) + params.eps);

    reg_idx = 0u;
    for (uint i = lane; i < hd; i += A7_SIMD_WIDTH, ++reg_idx) {
        const float v = (reg_idx < 8u) ? v_reg[reg_idx] : float(row[i]);
        row[i] = half(v * inv_rms * float(weight[i]));
    }
}

// -----------------------------------------------------------------------------
// Kernel 7: rope_kv_append_batch_f32
//   Applies NeoX RoPE at pos = pos0 + t for t = 0..C-1 and writes K/V directly
//   into the FP32 KV cache [n_kv_heads, max_seq_len, head_dim].
//   Grid: threadgroups = (n_heads + n_kv_heads, C, 1), threads_per_tg = (128, 1, 1)
//   TG memory: 0 bytes
// -----------------------------------------------------------------------------
kernel void rope_kv_append_batch_f32(
    device const half*                q_in        [[buffer(0)]],
    device const half*                k_in        [[buffer(1)]],
    device const half*                v_in        [[buffer(2)]],
    device       float*               q_rot_f32   [[buffer(3)]],
    device       float*               k_cache_f32 [[buffer(4)]],
    device       float*               v_cache_f32 [[buffer(5)]],
    constant     PrefillRopeKvParams& params      [[buffer(6)]],
    uint3 tg_id                                   [[threadgroup_position_in_grid]],
    uint  tid                                     [[thread_index_in_threadgroup]]
) {
    const uint head_dim = params.head_dim;
    const uint half_d   = head_dim >> 1u;
    const uint t        = tg_id.y;
    if (tid >= half_d || t >= params.chunk_len) {
        return;
    }

    const uint pos   = params.pos0 + t;
    const float freq = 1.0f / pow(params.rope_theta, float(2u * tid) / float(head_dim));
    const float ang  = float(pos) * params.rope_scale * freq;
    const float c    = cos(ang);
    const float s    = sin(ang);

    if (tg_id.x < params.n_heads) {
        const ulong base = ((ulong)t * (ulong)params.n_heads + (ulong)tg_id.x) * (ulong)head_dim;
        const float x0 = float(q_in[base + tid]);
        const float x1 = float(q_in[base + tid + half_d]);
        q_rot_f32[base + tid]          = fma(x0, c, -x1 * s);
        q_rot_f32[base + tid + half_d] = fma(x0, s,  x1 * c);
    } else {
        const uint kv_h = tg_id.x - params.n_heads;
        if (kv_h >= params.n_kv_heads) {
            return;
        }
        const ulong in_base    = ((ulong)t * (ulong)params.n_kv_heads + (ulong)kv_h) * (ulong)head_dim;
        const ulong cache_base = ((ulong)kv_h * (ulong)params.max_seq_len + (ulong)pos) * (ulong)head_dim;

        const float k0 = float(k_in[in_base + tid]);
        const float k1 = float(k_in[in_base + tid + half_d]);
        k_cache_f32[cache_base + tid]          = fma(k0, c, -k1 * s);
        k_cache_f32[cache_base + tid + half_d] = fma(k0, s,  k1 * c);

        v_cache_f32[cache_base + tid]          = float(v_in[in_base + tid]);
        v_cache_f32[cache_base + tid + half_d] = float(v_in[in_base + tid + half_d]);
    }
}

// -----------------------------------------------------------------------------
// Kernel 8: rope_kv_append_batch_f16
//   Applies NeoX RoPE at pos = pos0 + t for t = 0..C-1 and writes K/V directly
//   into the FP16 KV cache [n_kv_heads, max_seq_len, head_dim].
//   Grid: threadgroups = (n_heads + n_kv_heads, C, 1), threads_per_tg = (128, 1, 1)
//   TG memory: 0 bytes
// -----------------------------------------------------------------------------
kernel void rope_kv_append_batch_f16(
    device const half*                q_in        [[buffer(0)]],
    device const half*                k_in        [[buffer(1)]],
    device const half*                v_in        [[buffer(2)]],
    device       float*               q_rot_f32   [[buffer(3)]],
    device       half*                k_cache_f16 [[buffer(4)]],
    device       half*                v_cache_f16 [[buffer(5)]],
    constant     PrefillRopeKvParams& params      [[buffer(6)]],
    uint3 tg_id                                   [[threadgroup_position_in_grid]],
    uint  tid                                     [[thread_index_in_threadgroup]]
) {
    const uint head_dim = params.head_dim;
    const uint half_d   = head_dim >> 1u;
    const uint t        = tg_id.y;
    if (tid >= half_d || t >= params.chunk_len) {
        return;
    }

    const uint pos   = params.pos0 + t;
    const float freq = 1.0f / pow(params.rope_theta, float(2u * tid) / float(head_dim));
    const float ang  = float(pos) * params.rope_scale * freq;
    const float c    = cos(ang);
    const float s    = sin(ang);

    if (tg_id.x < params.n_heads) {
        const ulong base = ((ulong)t * (ulong)params.n_heads + (ulong)tg_id.x) * (ulong)head_dim;
        const float x0 = float(q_in[base + tid]);
        const float x1 = float(q_in[base + tid + half_d]);
        q_rot_f32[base + tid]          = fma(x0, c, -x1 * s);
        q_rot_f32[base + tid + half_d] = fma(x0, s,  x1 * c);
    } else {
        const uint kv_h = tg_id.x - params.n_heads;
        if (kv_h >= params.n_kv_heads) {
            return;
        }
        const ulong in_base    = ((ulong)t * (ulong)params.n_kv_heads + (ulong)kv_h) * (ulong)head_dim;
        const ulong cache_base = ((ulong)kv_h * (ulong)params.max_seq_len + (ulong)pos) * (ulong)head_dim;

        const float k0 = float(k_in[in_base + tid]);
        const float k1 = float(k_in[in_base + tid + half_d]);
        k_cache_f16[cache_base + tid]          = half(fma(k0, c, -k1 * s));
        k_cache_f16[cache_base + tid + half_d] = half(fma(k0, s,  k1 * c));

        v_cache_f16[cache_base + tid]          = v_in[in_base + tid];
        v_cache_f16[cache_base + tid + half_d] = v_in[in_base + tid + half_d];
    }
}

constant constexpr uint FA_BQ     = 16u;
constant constexpr uint FA_BK_F32 = 16u;
constant constexpr uint FA_BK_F16 = 32u;
constant constexpr uint FA_MAX_D  = 128u;

// -----------------------------------------------------------------------------
// Kernel 9: prefill_causal_attn_f32
//   FlashAttention-style 2D KV-tiled causal GQA prefill attention (FP32 KV).
//   BQ=16 query rows per TG, BK=16 KV positions per tile, simdgroup_float8x8.
//   Supports arbitrary pos0 >= 0, GQA (n_heads != n_kv_heads), non-tile-multiple
//   chunk_len, upper-triangular block skipping, and NaN-safe FP32 online softmax.
//   Grid: threadgroups = (ceil(C / 16), n_heads, 1), threads_per_tg = (128, 1, 1)
//   TG memory: Q_tg[16*128] f32 (8,192 B) + KV_tg[128*16] f32 (8,192 B)
//            + O_tg[16*128] f32 (8,192 B) + S_tg[16*16] f32 (1,024 B)
//            + P_tg[16*16] f32 (1,024 B)  + PV_tg[4*8*8] f32 (1,024 B)
//            + row_m/row_l/row_alpha[16] f32 (192 B) = 27,840 bytes (<= 32 KB).
// -----------------------------------------------------------------------------
kernel void prefill_causal_attn_f32(
    device const float*             q_rot_f32   [[buffer(0)]],
    device const float*             k_cache_f32 [[buffer(1)]],
    device const float*             v_cache_f32 [[buffer(2)]],
    device       half*              out_f16     [[buffer(3)]],
    constant     PrefillAttnParams& params      [[buffer(4)]],
    uint3 tg_id                                 [[threadgroup_position_in_grid]],
    uint  tid                                   [[thread_index_in_threadgroup]],
    uint  sg_id                                 [[simdgroup_index_in_threadgroup]],
    uint  lane                                  [[thread_index_in_simdgroup]]
) {
    const uint q_block_start = tg_id.x * FA_BQ;
    const uint head          = tg_id.y;
    const uint head_dim      = params.head_dim;
    if (q_block_start >= params.chunk_len || head >= params.n_heads || head_dim > FA_MAX_D) {
        return;
    }

    const uint kv_head      = head / (params.n_heads / params.n_kv_heads);
    const uint q_block_end  = min(q_block_start + FA_BQ - 1u, params.chunk_len - 1u);
    const uint max_k_valid  = min(params.pos0 + q_block_end + 1u, params.max_seq_len);
    const ulong kv_head_base = (ulong)kv_head * (ulong)params.max_seq_len * (ulong)head_dim;

    threadgroup float Q_tg[FA_BQ * FA_MAX_D];
    threadgroup float KV_tg[FA_MAX_D * FA_BK_F32];
    threadgroup float O_tg[FA_BQ * FA_MAX_D];
    threadgroup float S_tg[FA_BQ * FA_BK_F32];
    threadgroup float P_tg[FA_BQ * FA_BK_F32];
    threadgroup float PV_tg[4u * 8u * 8u];
    threadgroup float row_m[FA_BQ];
    threadgroup float row_l[FA_BQ];
    threadgroup float row_alpha[FA_BQ];

    // Load scaled Q tile [BQ, head_dim] into Q_tg and zero-init O_tg.
    const uint q_elems = FA_BQ * head_dim;
    for (uint idx = tid; idx < q_elems; idx += 128u) {
        const uint lr    = idx / head_dim;
        const uint d     = idx % head_dim;
        const uint q_row = q_block_start + lr;
        if (q_row < params.chunk_len) {
            const ulong q_slot = (ulong)q_row * (ulong)params.n_heads + (ulong)head;
            Q_tg[idx] = q_rot_f32[q_slot * (ulong)head_dim + d] * params.scale;
        } else {
            Q_tg[idx] = 0.0f;
        }
        O_tg[idx] = 0.0f;
    }
    if (tid < FA_BQ) {
        row_m[tid]     = -INFINITY;
        row_l[tid]     = 0.0f;
        row_alpha[tid] = 1.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint kv_elems = FA_BK_F32 * head_dim;
    const uint qr_s     = (sg_id >> 1u) * 8u;   // 0 or 8
    const uint kc_s     = (sg_id & 1u) * 8u;    // 0 or 8

    for (uint k_start = 0u; k_start < max_k_valid; k_start += FA_BK_F32) {
        // Stage A: Coalesced load of K tile transposed into KV_tg[d][lk].
        for (uint idx = tid; idx < kv_elems; idx += 128u) {
            const uint lk    = idx / head_dim;
            const uint d     = idx % head_dim;
            const uint k_pos = k_start + lk;
            const float val  = (k_pos < max_k_valid)
                                   ? k_cache_f32[kv_head_base + (ulong)k_pos * (ulong)head_dim + d]
                                   : 0.0f;
            KV_tg[d * FA_BK_F32 + lk] = val;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Stage B: S_tg[16][16] = Q_tg[16][D] @ K_T[D][16] (4 SGs -> 2x2 8x8 tiles).
        simdgroup_float8x8 s_acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint d = 0u; d < head_dim; d += 8u) {
            simdgroup_float8x8 q_mat, kt_mat;
            simdgroup_load(q_mat,  Q_tg  + qr_s * head_dim + d,    ulong(head_dim));
            simdgroup_load(kt_mat, KV_tg + d * FA_BK_F32 + kc_s,   ulong(FA_BK_F32));
            simdgroup_multiply_accumulate(s_acc, q_mat, kt_mat, s_acc);
        }
        simdgroup_store(s_acc, S_tg + qr_s * FA_BK_F32 + kc_s, ulong(FA_BK_F32));
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Stage C: Causal masking + FP32 online softmax (4 rows per SG, 16 active lanes).
        for (uint r = 0u; r < 4u; ++r) {
            const uint lr    = sg_id * 4u + r;
            const uint q_row = q_block_start + lr;
            const uint q_abs = params.pos0 + q_row;
            const bool in_bk = (lane < FA_BK_F32);
            const uint k_pos = k_start + lane;
            const bool valid = in_bk && (q_row < params.chunk_len) && (k_pos < max_k_valid) && (k_pos <= q_abs);
            const float s_val = valid ? S_tg[lr * FA_BK_F32 + lane] : -INFINITY;

            const float tile_max = simd_max(s_val);
            if (!isfinite(tile_max)) {
                if (in_bk) {
                    P_tg[lr * FA_BK_F32 + lane] = 0.0f;
                }
                if (lane == 0u) {
                    row_alpha[lr] = 1.0f;
                }
            } else {
                const float m_old = row_m[lr];
                const float m_new = max(m_old, tile_max);
                const float alpha = (m_old == -INFINITY) ? 0.0f : exp(m_old - m_new);
                const float p_val = valid ? exp(s_val - m_new) : 0.0f;
                const float tile_sum = simd_sum(p_val);

                if (in_bk) {
                    P_tg[lr * FA_BK_F32 + lane] = p_val;
                }
                if (lane == 0u) {
                    row_m[lr]     = m_new;
                    row_l[lr]     = fma(row_l[lr], alpha, tile_sum);
                    row_alpha[lr] = alpha;
                }
            }
        }

        // Stage D: Coalesced load of V tile into KV_tg[lk][d] (reusing KV_tg after Stage B barrier).
        for (uint idx = tid; idx < kv_elems; idx += 128u) {
            const uint lk    = idx / head_dim;
            const uint d     = idx % head_dim;
            const uint k_pos = k_start + lk;
            KV_tg[idx] = (k_pos < max_k_valid)
                             ? v_cache_f32[kv_head_base + (ulong)k_pos * (ulong)head_dim + d]
                             : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Stage E: O_tg = diag(row_alpha) * O_tg + P_tg[16][16] @ V_tg[16][D].
        for (uint dc = sg_id * 8u; dc < head_dim; dc += 32u) {
            simdgroup_float8x8 pv0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_float8x8 pv1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            for (uint kk = 0u; kk < FA_BK_F32; kk += 8u) {
                simdgroup_float8x8 p0, p1, vm;
                simdgroup_load(p0, P_tg  + 0u * FA_BK_F32 + kk, ulong(FA_BK_F32));
                simdgroup_load(p1, P_tg  + 8u * FA_BK_F32 + kk, ulong(FA_BK_F32));
                simdgroup_load(vm, KV_tg + kk * head_dim + dc,  ulong(head_dim));
                simdgroup_multiply_accumulate(pv0, p0, vm, pv0);
                simdgroup_multiply_accumulate(pv1, p1, vm, pv1);
            }

            simdgroup_store(pv0, PV_tg + sg_id * 64u, 8ul);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint e = lane; e < 64u; e += 32u) {
                const uint r = e >> 3u;
                const uint c = e & 7u;
                const uint o_idx = r * head_dim + dc + c;
                O_tg[o_idx] = fma(O_tg[o_idx], row_alpha[r], PV_tg[sg_id * 64u + e]);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);

            simdgroup_store(pv1, PV_tg + sg_id * 64u, 8ul);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint e = lane; e < 64u; e += 32u) {
                const uint r = e >> 3u;
                const uint c = e & 7u;
                const uint o_idx = (8u + r) * head_dim + dc + c;
                O_tg[o_idx] = fma(O_tg[o_idx], row_alpha[8u + r], PV_tg[sg_id * 64u + e]);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Normalize O_tg by row_l and write half output [C, n_heads, head_dim].
    for (uint idx = tid; idx < q_elems; idx += 128u) {
        const uint lr    = idx / head_dim;
        const uint d     = idx % head_dim;
        const uint q_row = q_block_start + lr;
        if (q_row < params.chunk_len) {
            const float l_val = row_l[lr];
            const float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
            const ulong out_slot = (ulong)q_row * (ulong)params.n_heads + (ulong)head;
            out_f16[out_slot * (ulong)head_dim + d] = half(O_tg[idx] * inv_l);
        }
    }
}

// -----------------------------------------------------------------------------
// Kernel 10: prefill_causal_attn_f16
//   FlashAttention-style 2D KV-tiled causal GQA prefill attention (FP16 KV).
//   BQ=16 query rows per TG, BK=32 KV positions per tile, simdgroup_half8x8 -> f32.
//   Supports arbitrary pos0 >= 0, GQA (n_heads != n_kv_heads), non-tile-multiple
//   chunk_len, upper-triangular block skipping, and NaN-safe FP32 online softmax.
//   Grid: threadgroups = (ceil(C / 16), n_heads, 1), threads_per_tg = (128, 1, 1)
//   TG memory: Q_tg[16*128] f16 (4,096 B) + KV_tg[128*32] f16 (8,192 B)
//            + O_tg[16*128] f32 (8,192 B) + S_tg[16*32] f32 (2,048 B)
//            + P_tg[16*32] f16 (1,024 B)  + PV_tg[4*8*8] f32 (1,024 B)
//            + row_m/row_l/row_alpha[16] f32 (192 B) = 24,768 bytes (<= 32 KB).
// -----------------------------------------------------------------------------
kernel void prefill_causal_attn_f16(
    device const float*             q_rot_f32   [[buffer(0)]],
    device const half*              k_cache_f16 [[buffer(1)]],
    device const half*              v_cache_f16 [[buffer(2)]],
    device       half*              out_f16     [[buffer(3)]],
    constant     PrefillAttnParams& params      [[buffer(4)]],
    uint3 tg_id                                 [[threadgroup_position_in_grid]],
    uint  tid                                   [[thread_index_in_threadgroup]],
    uint  sg_id                                 [[simdgroup_index_in_threadgroup]],
    uint  lane                                  [[thread_index_in_simdgroup]]
) {
    const uint q_block_start = tg_id.x * FA_BQ;
    const uint head          = tg_id.y;
    const uint head_dim      = params.head_dim;
    if (q_block_start >= params.chunk_len || head >= params.n_heads || head_dim > FA_MAX_D) {
        return;
    }

    const uint kv_head       = head / (params.n_heads / params.n_kv_heads);
    const uint q_block_end   = min(q_block_start + FA_BQ - 1u, params.chunk_len - 1u);
    const uint max_k_valid   = min(params.pos0 + q_block_end + 1u, params.max_seq_len);
    const ulong kv_head_base = (ulong)kv_head * (ulong)params.max_seq_len * (ulong)head_dim;

    threadgroup half  Q_tg[FA_BQ * FA_MAX_D];
    threadgroup half  KV_tg[FA_MAX_D * FA_BK_F16];
    threadgroup float O_tg[FA_BQ * FA_MAX_D];
    threadgroup float S_tg[FA_BQ * FA_BK_F16];
    threadgroup half  P_tg[FA_BQ * FA_BK_F16];
    threadgroup float PV_tg[4u * 8u * 8u];
    threadgroup float row_m[FA_BQ];
    threadgroup float row_l[FA_BQ];
    threadgroup float row_alpha[FA_BQ];

    // Load scaled Q tile [BQ, head_dim] as half into Q_tg and zero-init O_tg.
    const uint q_elems = FA_BQ * head_dim;
    for (uint idx = tid; idx < q_elems; idx += 128u) {
        const uint lr    = idx / head_dim;
        const uint d     = idx % head_dim;
        const uint q_row = q_block_start + lr;
        if (q_row < params.chunk_len) {
            const ulong q_slot = (ulong)q_row * (ulong)params.n_heads + (ulong)head;
            Q_tg[idx] = half(q_rot_f32[q_slot * (ulong)head_dim + d] * params.scale);
        } else {
            Q_tg[idx] = half(0.0f);
        }
        O_tg[idx] = 0.0f;
    }
    if (tid < FA_BQ) {
        row_m[tid]     = -INFINITY;
        row_l[tid]     = 0.0f;
        row_alpha[tid] = 1.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint kv_elems = FA_BK_F16 * head_dim;
    const uint kc_s     = sg_id * 8u;   // 0, 8, 16, 24

    for (uint k_start = 0u; k_start < max_k_valid; k_start += FA_BK_F16) {
        // Stage A: Coalesced load of K tile transposed into KV_tg[d][lk].
        for (uint idx = tid; idx < kv_elems; idx += 128u) {
            const uint lk    = idx / head_dim;
            const uint d     = idx % head_dim;
            const uint k_pos = k_start + lk;
            const half val   = (k_pos < max_k_valid)
                                   ? k_cache_f16[kv_head_base + (ulong)k_pos * (ulong)head_dim + d]
                                   : half(0.0f);
            KV_tg[d * FA_BK_F16 + lk] = val;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Stage B: S_tg[16][32] = Q_tg[16][D] @ K_T[D][32] (4 SGs x 2 row blocks -> 8 8x8 tiles).
        simdgroup_float8x8 s_acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 s_acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint d = 0u; d < head_dim; d += 8u) {
            simdgroup_half8x8 q0, q1, kt;
            simdgroup_load(q0, Q_tg  + 0u * head_dim + d,       ulong(head_dim));
            simdgroup_load(q1, Q_tg  + 8u * head_dim + d,       ulong(head_dim));
            simdgroup_load(kt, KV_tg + d * FA_BK_F16 + kc_s,    ulong(FA_BK_F16));
            simdgroup_multiply_accumulate(s_acc0, q0, kt, s_acc0);
            simdgroup_multiply_accumulate(s_acc1, q1, kt, s_acc1);
        }
        simdgroup_store(s_acc0, S_tg + 0u * FA_BK_F16 + kc_s, ulong(FA_BK_F16));
        simdgroup_store(s_acc1, S_tg + 8u * FA_BK_F16 + kc_s, ulong(FA_BK_F16));
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Stage C: Causal masking + FP32 online softmax (4 rows per SG, all 32 lanes = BK).
        for (uint r = 0u; r < 4u; ++r) {
            const uint lr    = sg_id * 4u + r;
            const uint q_row = q_block_start + lr;
            const uint q_abs = params.pos0 + q_row;
            const uint k_pos = k_start + lane;
            const bool valid = (q_row < params.chunk_len) && (k_pos < max_k_valid) && (k_pos <= q_abs);
            const float s_val = valid ? S_tg[lr * FA_BK_F16 + lane] : -INFINITY;

            const float tile_max = simd_max(s_val);
            if (!isfinite(tile_max)) {
                P_tg[lr * FA_BK_F16 + lane] = half(0.0f);
                if (lane == 0u) {
                    row_alpha[lr] = 1.0f;
                }
            } else {
                const float m_old = row_m[lr];
                const float m_new = max(m_old, tile_max);
                const float alpha = (m_old == -INFINITY) ? 0.0f : exp(m_old - m_new);
                const float p_val = valid ? exp(s_val - m_new) : 0.0f;
                const float tile_sum = simd_sum(p_val);

                P_tg[lr * FA_BK_F16 + lane] = half(p_val);
                if (lane == 0u) {
                    row_m[lr]     = m_new;
                    row_l[lr]     = fma(row_l[lr], alpha, tile_sum);
                    row_alpha[lr] = alpha;
                }
            }
        }

        // Stage D: Coalesced load of V tile into KV_tg[lk][d] (reusing KV_tg after Stage B barrier).
        for (uint idx = tid; idx < kv_elems; idx += 128u) {
            const uint lk    = idx / head_dim;
            const uint d     = idx % head_dim;
            const uint k_pos = k_start + lk;
            KV_tg[idx] = (k_pos < max_k_valid)
                             ? v_cache_f16[kv_head_base + (ulong)k_pos * (ulong)head_dim + d]
                             : half(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Stage E: O_tg = diag(row_alpha) * O_tg + P_tg[16][32] @ V_tg[32][D].
        for (uint dc = sg_id * 8u; dc < head_dim; dc += 32u) {
            simdgroup_float8x8 pv0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_float8x8 pv1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            for (uint kk = 0u; kk < FA_BK_F16; kk += 8u) {
                simdgroup_half8x8 p0, p1, vm;
                simdgroup_load(p0, P_tg  + 0u * FA_BK_F16 + kk, ulong(FA_BK_F16));
                simdgroup_load(p1, P_tg  + 8u * FA_BK_F16 + kk, ulong(FA_BK_F16));
                simdgroup_load(vm, KV_tg + kk * head_dim + dc,  ulong(head_dim));
                simdgroup_multiply_accumulate(pv0, p0, vm, pv0);
                simdgroup_multiply_accumulate(pv1, p1, vm, pv1);
            }

            simdgroup_store(pv0, PV_tg + sg_id * 64u, 8ul);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint e = lane; e < 64u; e += 32u) {
                const uint r = e >> 3u;
                const uint c = e & 7u;
                const uint o_idx = r * head_dim + dc + c;
                O_tg[o_idx] = fma(O_tg[o_idx], row_alpha[r], PV_tg[sg_id * 64u + e]);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);

            simdgroup_store(pv1, PV_tg + sg_id * 64u, 8ul);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint e = lane; e < 64u; e += 32u) {
                const uint r = e >> 3u;
                const uint c = e & 7u;
                const uint o_idx = (8u + r) * head_dim + dc + c;
                O_tg[o_idx] = fma(O_tg[o_idx], row_alpha[8u + r], PV_tg[sg_id * 64u + e]);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Normalize O_tg by row_l and write half output [C, n_heads, head_dim].
    for (uint idx = tid; idx < q_elems; idx += 128u) {
        const uint lr    = idx / head_dim;
        const uint d     = idx % head_dim;
        const uint q_row = q_block_start + lr;
        if (q_row < params.chunk_len) {
            const float l_val = row_l[lr];
            const float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
            const ulong out_slot = (ulong)q_row * (ulong)params.n_heads + (ulong)head;
            out_f16[out_slot * (ulong)head_dim + d] = half(O_tg[idx] * inv_l);
        }
    }
}

// -----------------------------------------------------------------------------
// Kernel 11: swiglu_batch_f16
//   Elementwise SiLU(gate) * up over n = C * inter elements.
//   Grid: threadgroups = (ceil(n/256), 1, 1), threads_per_tg = (256, 1, 1)
//   TG memory: 0 bytes
// -----------------------------------------------------------------------------
kernel void swiglu_batch_f16(
    device const half*          gate   [[buffer(0)]],
    device const half*          up     [[buffer(1)]],
    device       half*          out    [[buffer(2)]],
    constant     SiluMulParams& params [[buffer(3)]],
    uint gid                           [[thread_position_in_grid]]
) {
    if (gid >= params.n) {
        return;
    }
    const float g = float(gate[gid]);
    const float u = float(up[gid]);
    const float sig = 1.0f / (1.0f + exp(-g));
    out[gid] = half(g * sig * u);
}

// -----------------------------------------------------------------------------
// Kernel 12: residual_add_batch_f16
//   In-place x[i] = half(float(x[i]) + float(addend[i])) over n = C * D.
//   Grid: threadgroups = (ceil(n/256), 1, 1), threads_per_tg = (256, 1, 1)
//   TG memory: 0 bytes
// -----------------------------------------------------------------------------
kernel void residual_add_batch_f16(
    device       half*          x      [[buffer(0)]],
    device const half*          addend [[buffer(1)]],
    constant     SiluMulParams& params [[buffer(2)]],
    uint gid                           [[thread_position_in_grid]]
) {
    if (gid >= params.n) {
        return;
    }
    x[gid] = half(float(x[gid]) + float(addend[gid]));
}
