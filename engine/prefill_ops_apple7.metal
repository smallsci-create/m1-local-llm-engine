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
//   9. prefill_causal_attn_f32    : 5,152 B TG (q_tg[256] + sg_m[4] + sg_l[4] + sg_acc[4*256])
//                                   Grid=(n_heads, C, 1), TG=(128, 1, 1)
//  10. prefill_causal_attn_f16    : 5,152 B TG; Grid=(n_heads, C, 1), TG=(128, 1, 1)
//  11. swiglu_batch_f16           : 0 B TG; Grid=(ceil(n/256), 1, 1), TG=(256, 1, 1)
//  12. residual_add_batch_f16     : 0 B TG; Grid=(ceil(n/256), 1, 1), TG=(256, 1, 1)
//
// All accumulations use FP32; zero C x L score materialization in attention;
// feeds directly into the existing FP32/FP16 KV cache + Split-KV decode path.
// =============================================================================

#include <metal_stdlib>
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

// -----------------------------------------------------------------------------
// Kernel 9: prefill_causal_attn_f32
//   Causal GQA attention for chunk token t attending over 0 .. pos0 + t (FP32 KV).
//   Zero C x L score materialization; 4 SIMDgroups stripe over KV positions with
//   FP32 online softmax + TG merge.
//   Grid: threadgroups = (n_heads, C, 1), threads_per_tg = (128, 1, 1)
//   TG memory: 5,152 bytes (q_tg[256] + sg_m[4] + sg_l[4] + sg_acc[4*256])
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
    const uint head = tg_id.x;
    const uint t    = tg_id.y;
    if (head >= params.n_heads || t >= params.chunk_len) {
        return;
    }

    const uint head_dim   = params.head_dim;
    const uint chunks     = head_dim / A7_SIMD_WIDTH;
    const uint kv_head    = head / (params.n_heads / params.n_kv_heads);
    const uint causal_len = params.pos0 + t + 1u;

    threadgroup float q_tg[A7_MAX_HEAD_DIM];
    threadgroup float sg_m[4];
    threadgroup float sg_l[4];
    threadgroup float sg_acc[4 * A7_MAX_HEAD_DIM];

    const ulong q_slot = (ulong)t * (ulong)params.n_heads + (ulong)head;
    device const float* q_h = q_rot_f32 + q_slot * (ulong)head_dim;
    for (uint d = tid; d < head_dim; d += 128u) {
        q_tg[d] = q_h[d] * params.scale;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float q_reg[8];
    float acc[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    for (uint j = 0u; j < chunks; ++j) {
        q_reg[j] = q_tg[j * A7_SIMD_WIDTH + lane];
    }

    float m_sg = -INFINITY;
    float l_sg = 0.0f;
    const ulong kv_head_base = (ulong)kv_head * (ulong)params.max_seq_len * (ulong)head_dim;

    for (uint pos = sg_id; pos < causal_len; pos += 4u) {
        const ulong tok_base = kv_head_base + (ulong)pos * (ulong)head_dim;
        float dot = 0.0f;
        for (uint j = 0u; j < chunks; ++j) {
            dot = fma(q_reg[j], k_cache_f32[tok_base + j * A7_SIMD_WIDTH + lane], dot);
        }
        const float score = simd_sum(dot);
        const float new_m = max(m_sg, score);
        const float alpha = (m_sg == -INFINITY) ? 0.0f : exp(m_sg - new_m);
        const float p     = exp(score - new_m);
        l_sg = fma(l_sg, alpha, p);
        m_sg = new_m;

        for (uint j = 0u; j < chunks; ++j) {
            acc[j] = fma(p, v_cache_f32[tok_base + j * A7_SIMD_WIDTH + lane], acc[j] * alpha);
        }
    }

    if (lane == 0u) {
        sg_m[sg_id] = m_sg;
        sg_l[sg_id] = l_sg;
    }
    for (uint j = 0u; j < chunks; ++j) {
        sg_acc[sg_id * A7_MAX_HEAD_DIM + j * A7_SIMD_WIDTH + lane] = acc[j];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Merge 4 SIMDgroups directly into out_f16[t, head, d]
    float m_all = max(max(sg_m[0], sg_m[1]), max(sg_m[2], sg_m[3]));
    float w0 = (sg_l[0] > 0.0f) ? exp(sg_m[0] - m_all) : 0.0f;
    float w1 = (sg_l[1] > 0.0f) ? exp(sg_m[1] - m_all) : 0.0f;
    float w2 = (sg_l[2] > 0.0f) ? exp(sg_m[2] - m_all) : 0.0f;
    float w3 = (sg_l[3] > 0.0f) ? exp(sg_m[3] - m_all) : 0.0f;
    const float l_all = sg_l[0] * w0 + sg_l[1] * w1 + sg_l[2] * w2 + sg_l[3] * w3;
    const float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;

    device half* o_h = out_f16 + q_slot * (ulong)head_dim;
    for (uint d = tid; d < head_dim; d += 128u) {
        const float merged =
            w0 * sg_acc[0u * A7_MAX_HEAD_DIM + d] +
            w1 * sg_acc[1u * A7_MAX_HEAD_DIM + d] +
            w2 * sg_acc[2u * A7_MAX_HEAD_DIM + d] +
            w3 * sg_acc[3u * A7_MAX_HEAD_DIM + d];
        o_h[d] = half(merged * inv_l);
    }
}

// -----------------------------------------------------------------------------
// Kernel 10: prefill_causal_attn_f16
//   Causal GQA attention for chunk token t attending over 0 .. pos0 + t (FP16 KV).
//   Grid: threadgroups = (n_heads, C, 1), threads_per_tg = (128, 1, 1)
//   TG memory: 5,152 bytes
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
    const uint head = tg_id.x;
    const uint t    = tg_id.y;
    if (head >= params.n_heads || t >= params.chunk_len) {
        return;
    }

    const uint head_dim   = params.head_dim;
    const uint chunks     = head_dim / A7_SIMD_WIDTH;
    const uint kv_head    = head / (params.n_heads / params.n_kv_heads);
    const uint causal_len = params.pos0 + t + 1u;

    threadgroup float q_tg[A7_MAX_HEAD_DIM];
    threadgroup float sg_m[4];
    threadgroup float sg_l[4];
    threadgroup float sg_acc[4 * A7_MAX_HEAD_DIM];

    const ulong q_slot = (ulong)t * (ulong)params.n_heads + (ulong)head;
    device const float* q_h = q_rot_f32 + q_slot * (ulong)head_dim;
    for (uint d = tid; d < head_dim; d += 128u) {
        q_tg[d] = q_h[d] * params.scale;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float q_reg[8];
    float acc[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    for (uint j = 0u; j < chunks; ++j) {
        q_reg[j] = q_tg[j * A7_SIMD_WIDTH + lane];
    }

    float m_sg = -INFINITY;
    float l_sg = 0.0f;
    const ulong kv_head_base = (ulong)kv_head * (ulong)params.max_seq_len * (ulong)head_dim;

    for (uint pos = sg_id; pos < causal_len; pos += 4u) {
        const ulong tok_base = kv_head_base + (ulong)pos * (ulong)head_dim;
        float dot = 0.0f;
        for (uint j = 0u; j < chunks; ++j) {
            dot = fma(q_reg[j], float(k_cache_f16[tok_base + j * A7_SIMD_WIDTH + lane]), dot);
        }
        const float score = simd_sum(dot);
        const float new_m = max(m_sg, score);
        const float alpha = (m_sg == -INFINITY) ? 0.0f : exp(m_sg - new_m);
        const float p     = exp(score - new_m);
        l_sg = fma(l_sg, alpha, p);
        m_sg = new_m;

        for (uint j = 0u; j < chunks; ++j) {
            acc[j] = fma(p, float(v_cache_f16[tok_base + j * A7_SIMD_WIDTH + lane]), acc[j] * alpha);
        }
    }

    if (lane == 0u) {
        sg_m[sg_id] = m_sg;
        sg_l[sg_id] = l_sg;
    }
    for (uint j = 0u; j < chunks; ++j) {
        sg_acc[sg_id * A7_MAX_HEAD_DIM + j * A7_SIMD_WIDTH + lane] = acc[j];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float m_all = max(max(sg_m[0], sg_m[1]), max(sg_m[2], sg_m[3]));
    float w0 = (sg_l[0] > 0.0f) ? exp(sg_m[0] - m_all) : 0.0f;
    float w1 = (sg_l[1] > 0.0f) ? exp(sg_m[1] - m_all) : 0.0f;
    float w2 = (sg_l[2] > 0.0f) ? exp(sg_m[2] - m_all) : 0.0f;
    float w3 = (sg_l[3] > 0.0f) ? exp(sg_m[3] - m_all) : 0.0f;
    const float l_all = sg_l[0] * w0 + sg_l[1] * w1 + sg_l[2] * w2 + sg_l[3] * w3;
    const float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;

    device half* o_h = out_f16 + q_slot * (ulong)head_dim;
    for (uint d = tid; d < head_dim; d += 128u) {
        const float merged =
            w0 * sg_acc[0u * A7_MAX_HEAD_DIM + d] +
            w1 * sg_acc[1u * A7_MAX_HEAD_DIM + d] +
            w2 * sg_acc[2u * A7_MAX_HEAD_DIM + d] +
            w3 * sg_acc[3u * A7_MAX_HEAD_DIM + d];
        o_h[d] = half(merged * inv_l);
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
