// =============================================================================
// decode_ops_apple7.metal
// Apple7 (M1, 8-core GPU) Fused Decode-Step Micro-Kernels (MSL 2.4+ / 3.0)
// =============================================================================
//
// Kernels & Threadgroup Memory Budgets (all strictly <= 32 KB, <= 16 KB):
//   1. rmsnorm_f16_f32            : 36 bytes TG memory (256 threads / 8 SGs)
//   2. silu_mul_f16               : 0 bytes TG memory
//   3. moe_weighted_reduce_f16    : 0 bytes TG memory
//   4. rope_kv_quant_append_q8    : 1024 bytes TG memory (256 floats max head_dim)
//   5. decode_attn_q8_split       : 5152 bytes TG memory (q_tg[256] + sg_m/l[4] + sg_acc[4*256])
//   6. decode_attn_reduce         : 0 bytes TG memory
//
// All reductions use FP32 accumulators and Apple7 SIMDgroup intrinsics
// (simd_sum, simd_max) with zero register spills.
// =============================================================================

#include <metal_stdlib>
#include "q4_types.h"

using namespace metal;

// -----------------------------------------------------------------------------
// Kernel 1: rmsnorm_f16_f32
//   Single-pass fused RMSNorm with optional in-place residual add:
//     if (has_residual) x[i] = half(float(x[i]) + float(residual[i]))
//     out[i] = half(float(x[i]) * rsqrt(mean(x^2) + eps) * float(weight[i]))
//   Grid: threadgroups = (1, 1, 1), threads_per_tg = (256, 1, 1)
//   TG memory: 36 bytes (sg_sums[8] + inv_rms)
// -----------------------------------------------------------------------------
kernel void rmsnorm_f16_f32(
    device       half*          x        [[buffer(0)]],
    device const half*          residual [[buffer(1)]],
    device const half*          weight   [[buffer(2)]],
    device       half*          out      [[buffer(3)]],
    constant     RmsNormParams& params   [[buffer(4)]],
    uint tid                             [[thread_index_in_threadgroup]],
    uint tg_size                         [[threads_per_threadgroup]],
    uint sg_id                           [[simdgroup_index_in_threadgroup]],
    uint lane                            [[thread_index_in_simdgroup]]
) {
    threadgroup float sg_sums[8];
    threadgroup float shared_inv_rms[1];

    // Register cache for dim <= 4096 (16 elems/thread at tg_size=256):
    // eliminates 2nd global load of x and avoids double FP16 rounding on residual add.
    float v_reg[16];
    float local_sq = 0.0f;
    uint reg_idx = 0u;
    if (params.has_residual != 0u) {
        for (uint i = tid; i < params.dim; i += tg_size, ++reg_idx) {
            const float v = float(x[i]) + float(residual[i]);
            x[i] = half(v);
            if (reg_idx < 16u) v_reg[reg_idx] = v;
            local_sq = fma(v, v, local_sq);
        }
    } else {
        for (uint i = tid; i < params.dim; i += tg_size, ++reg_idx) {
            const float v = float(x[i]);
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
        for (uint s = 0; s < num_sgs; ++s) {
            total_sq += sg_sums[s];
        }
        shared_inv_rms[0] = rsqrt(total_sq / float(params.dim) + params.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inv_rms = shared_inv_rms[0];
    reg_idx = 0u;
    for (uint i = tid; i < params.dim; i += tg_size, ++reg_idx) {
        const float xv = (reg_idx < 16u) ? v_reg[reg_idx] : float(x[i]);
        out[i] = half(xv * inv_rms * float(weight[i]));
    }
}

// -----------------------------------------------------------------------------
// Kernel 2: silu_mul_f16 (Dense 8B FFN)
//   out[i] = half(silu(float(gate[i])) * float(up[i]))
//   Grid: threadgroups = (ceil(n / 256), 1, 1), threads_per_tg = (256, 1, 1)
//   TG memory: 0 bytes
// -----------------------------------------------------------------------------
kernel void silu_mul_f16(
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
    const float silu_g = g / (1.0f + exp(-g));
    out[gid] = half(silu_g * u);
}

// -----------------------------------------------------------------------------
// Kernel 3: moe_weighted_reduce_f16 (DeepSeek-V2-Lite top-k + shared expert)
//   out[i] = half(sum_{k=0..top_k-1}(expert_weights[k] * expert_out[k, i])
//                 + (has_shared ? shared_out[i] : 0))
//   Variable-K: sums k = 0 .. min(active_k_ptr[0], max_k) - 1 only.
//   Grid: threadgroups = (ceil(dim / 256), 1, 1), threads_per_tg = (256, 1, 1)
//   TG memory: 0 bytes
// -----------------------------------------------------------------------------
kernel void moe_weighted_reduce_f16(
    device const half*            expert_out     [[buffer(0)]],
    device const float*           expert_weights [[buffer(1)]],
    device const half*            shared_out     [[buffer(2)]],
    device       half*            out            [[buffer(3)]],
    constant     MoeReduceParams& params         [[buffer(4)]],
    device const uint*            active_k_ptr   [[buffer(5)]],
    uint gid                                     [[thread_position_in_grid]]
) {
    if (gid >= params.dim) {
        return;
    }
    // Variable-K: only slots [0, active_k) are read; inactive slots (possibly
    // stale / NaN) are never touched.
    const uint active_k = min(active_k_ptr[0], params.max_k);
    float acc = (params.has_shared != 0u) ? float(shared_out[gid]) : 0.0f;
    for (uint k = 0; k < active_k; ++k) {
        acc = fma(expert_weights[k], float(expert_out[(ulong)k * (ulong)params.dim + gid]), acc);
    }
    out[gid] = half(acc);
}

// -----------------------------------------------------------------------------
// Kernel 4: rope_kv_quant_append_q8
//   Fused NeoX-style RoPE on Q (in-place) & K + per-32 symmetric Q8G32Block
//   quantization of K and V appended directly to K_cache[kv_head, pos] and
//   V_cache[kv_head, pos].
//   Grid: threadgroups = (n_heads + n_kv_heads, 1, 1)
//   Threads per TG: (head_dim, 1, 1)  [head_dim multiple of 32, <= 256]
//   TG memory: 1024 bytes (float scratch[A7_MAX_HEAD_DIM])
// -----------------------------------------------------------------------------
kernel void rope_kv_quant_append_q8(
    device       half*         q_inout [[buffer(0)]],
    device const half*         k_in    [[buffer(1)]],
    device const half*         v_in    [[buffer(2)]],
    device       Q8G32Block*   k_cache [[buffer(3)]],
    device       Q8G32Block*   v_cache [[buffer(4)]],
    constant     RopeKvParams& params  [[buffer(5)]],
    uint3 tg_id                        [[threadgroup_position_in_grid]],
    uint  tid                          [[thread_index_in_threadgroup]],
    uint  sg_id                        [[simdgroup_index_in_threadgroup]],
    uint  lane                         [[thread_index_in_simdgroup]]
) {
    const uint head_dim = params.head_dim;
    if (tid >= head_dim) {
        return;
    }

    threadgroup float scratch[A7_MAX_HEAD_DIM];

    const uint half_d = head_dim >> 1u;
    const uint pair_idx = (tid < half_d) ? tid : (tid - half_d);
    const float inv_freq = 1.0f / pow(params.rope_theta, float(2u * pair_idx) / float(head_dim));
    const float angle = (float(params.pos) * params.rope_scale) * inv_freq;
    const float c = cos(angle);
    const float s = sin(angle);

    if (tg_id.x < params.n_heads) {
        // Apply NeoX RoPE in-place to Q head
        const uint h = tg_id.x;
        device half* q_h = q_inout + (ulong)h * (ulong)head_dim;
        scratch[tid] = float(q_h[tid]);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float x0 = scratch[pair_idx];
        const float x1 = scratch[pair_idx + half_d];
        const float q_rot = (tid < half_d) ? (x0 * c - x1 * s) : (x0 * s + x1 * c);
        q_h[tid] = half(q_rot);
    } else {
        // Apply NeoX RoPE to K head, then quantize K & V to Q8G32Block and append
        const uint kv_h = tg_id.x - params.n_heads;
        if (kv_h >= params.n_kv_heads) {
            return;
        }

        device const half* k_h = k_in + (ulong)kv_h * (ulong)head_dim;
        device const half* v_h = v_in + (ulong)kv_h * (ulong)head_dim;

        scratch[tid] = float(k_h[tid]);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float x0 = scratch[pair_idx];
        const float x1 = scratch[pair_idx + half_d];
        const float k_rot = (tid < half_d) ? (x0 * c - x1 * s) : (x0 * s + x1 * c);
        const float v_val = float(v_h[tid]);

        // Each simdgroup (32 lanes) owns exactly one Q8G32Block
        const uint blocks_per_head = head_dim / A7_Q8_GROUP_SIZE;
        const ulong cache_slot = ((ulong)kv_h * (ulong)params.max_seq_len + (ulong)params.pos)
                                 * (ulong)blocks_per_head + (ulong)sg_id;

        // Quantize K
        const float k_max = simd_max(fabs(k_rot));
        const float k_scale = (k_max > 0.0f) ? (k_max / 127.0f) : 0.0f;
        const float k_inv = (k_max > 0.0f) ? (127.0f / k_max) : 0.0f;
        const int k_q = clamp(int(rint(k_rot * k_inv)), -127, 127);

        if (lane == 0u) {
            k_cache[cache_slot].scale = half(k_scale);
            k_cache[cache_slot].pad = 0u;
        }
        k_cache[cache_slot].qs[lane] = char(k_q);

        // Quantize V
        const float v_max = simd_max(fabs(v_val));
        const float v_scale = (v_max > 0.0f) ? (v_max / 127.0f) : 0.0f;
        const float v_inv = (v_max > 0.0f) ? (127.0f / v_max) : 0.0f;
        const int v_q = clamp(int(rint(v_val * v_inv)), -127, 127);

        if (lane == 0u) {
            v_cache[cache_slot].scale = half(v_scale);
            v_cache[cache_slot].pad = 0u;
        }
        v_cache[cache_slot].qs[lane] = char(v_q);
    }
}

// -----------------------------------------------------------------------------
// Kernel 5: decode_attn_q8_split (Stage 1 of 2-stage Flash-Decoding Split-KV)
//   Saturates all 8 Apple7 M1 GPU cores at 4K context by launching
//   (n_heads * num_splits) threadgroups (e.g., 16*16=256 or 32*16=512 TGs).
//   Supports GQA (n_heads / n_kv_heads) and standard MHA.
//   Grid: threadgroups = (n_heads, num_splits, 1)
//   Threads per TG: (128, 1, 1) = 4 simdgroups of 32
//   TG memory: 5152 bytes (q_tg[256] + sg_m[4] + sg_l[4] + sg_acc[4*256]) <= 16 KB
// -----------------------------------------------------------------------------
kernel void decode_attn_q8_split(
    device const half*             q           [[buffer(0)]],
    device const Q8G32Block*       k_cache     [[buffer(1)]],
    device const Q8G32Block*       v_cache     [[buffer(2)]],
    device       float*            partial_m   [[buffer(3)]],
    device       float*            partial_l   [[buffer(4)]],
    device       float*            partial_out [[buffer(5)]],
    constant     DecodeAttnParams& params      [[buffer(6)]],
    uint3 tg_id                                [[threadgroup_position_in_grid]],
    uint  tid                                  [[thread_index_in_threadgroup]],
    uint  sg_id                                [[simdgroup_index_in_threadgroup]],
    uint  lane                                 [[thread_index_in_simdgroup]]
) {
    const uint head = tg_id.x;
    const uint split = tg_id.y;
    if (head >= params.n_heads || split >= params.num_splits) {
        return;
    }

    const uint head_dim = params.head_dim;
    const uint num_blocks = head_dim / A7_Q8_GROUP_SIZE; // <= 8
    const uint kv_head = head / (params.n_heads / params.n_kv_heads);

    // Partition [0, seq_len) across num_splits
    const uint chunk = (params.seq_len + params.num_splits - 1u) / params.num_splits;
    const uint pos_start = split * chunk;
    const uint pos_end = min(pos_start + chunk, params.seq_len);

    const ulong partial_slot = (ulong)head * (ulong)params.num_splits + (ulong)split;
    device float* p_out = partial_out + partial_slot * (ulong)head_dim;

    // Empty split guard (e.g., seq_len < num_splits)
    if (pos_start >= pos_end) {
        if (tid == 0u) {
            partial_m[partial_slot] = -INFINITY;
            partial_l[partial_slot] = 0.0f;
        }
        for (uint d = tid; d < head_dim; d += 128u) {
            p_out[d] = 0.0f;
        }
        return;
    }

    // TG memory: 1024 + 16 + 16 + 4096 = 5152 bytes
    threadgroup float q_tg[A7_MAX_HEAD_DIM];
    threadgroup float sg_m[4];
    threadgroup float sg_l[4];
    threadgroup float sg_acc[4 * A7_MAX_HEAD_DIM];

    // Load scaled query into TG memory once
    device const half* q_h = q + (ulong)head * (ulong)head_dim;
    for (uint d = tid; d < head_dim; d += 128u) {
        q_tg[d] = float(q_h[d]) * params.scale;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Each simdgroup strides over KV positions by 4
    float m_sg = -INFINITY;
    float l_sg = 0.0f;
    float acc[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };

    const ulong kv_head_base = (ulong)kv_head * (ulong)params.max_seq_len * (ulong)num_blocks;

    for (uint pos = pos_start + sg_id; pos < pos_end; pos += 4u) {
        const ulong blk_base = kv_head_base + (ulong)pos * (ulong)num_blocks;

        // 1. Dequantize K in registers and compute Q.K dot product
        float dot = 0.0f;
        for (uint g = 0; g < num_blocks; ++g) {
            device const Q8G32Block& kb = k_cache[blk_base + g];
            const float k_val = float(kb.qs[lane]) * float(kb.scale);
            dot = fma(q_tg[g * A7_SIMD_WIDTH + lane], k_val, dot);
        }
        const float score = simd_sum(dot);

        // 2. Numerically stable online softmax update
        const float new_m = max(m_sg, score);
        const float alpha = (m_sg == -INFINITY) ? 0.0f : exp(m_sg - new_m);
        const float p = exp(score - new_m);
        l_sg = fma(l_sg, alpha, p);
        m_sg = new_m;

        // 3. Dequantize V in registers and accumulate p * V
        for (uint g = 0; g < num_blocks; ++g) {
            device const Q8G32Block& vb = v_cache[blk_base + g];
            const float v_val = float(vb.qs[lane]) * float(vb.scale);
            acc[g] = fma(p, v_val, acc[g] * alpha);
        }
    }

    // Spill per-simdgroup partials to TG memory for 4-way merge
    if (lane == 0u) {
        sg_m[sg_id] = m_sg;
        sg_l[sg_id] = l_sg;
    }
    for (uint g = 0; g < num_blocks; ++g) {
        sg_acc[sg_id * A7_MAX_HEAD_DIM + g * A7_SIMD_WIDTH + lane] = acc[g];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Merge across the 4 simdgroups
    float m_split = -INFINITY;
    for (uint s = 0; s < 4u; ++s) {
        m_split = max(m_split, sg_m[s]);
    }

    float w_s[4];
    float l_split = 0.0f;
    for (uint s = 0; s < 4u; ++s) {
        w_s[s] = (sg_l[s] > 0.0f) ? exp(sg_m[s] - m_split) : 0.0f;
        l_split += sg_l[s] * w_s[s];
    }

    if (tid == 0u) {
        partial_m[partial_slot] = m_split;
        partial_l[partial_slot] = l_split;
    }

    for (uint d = tid; d < head_dim; d += 128u) {
        float merged = 0.0f;
        for (uint s = 0; s < 4u; ++s) {
            merged = fma(w_s[s], sg_acc[s * A7_MAX_HEAD_DIM + d], merged);
        }
        p_out[d] = merged;
    }
}

// -----------------------------------------------------------------------------
// Kernel 6: decode_attn_reduce (Stage 2 of 2-stage Flash-Decoding Split-KV)
//   Merges partial (m_s, l_s, out_s) across num_splits with log-sum-exp stability.
//   Grid: threadgroups = (n_heads, 1, 1), threads_per_tg = (head_dim, 1, 1)
//   TG memory: 0 bytes
// -----------------------------------------------------------------------------
kernel void decode_attn_reduce(
    device const float*            partial_m   [[buffer(0)]],
    device const float*            partial_l   [[buffer(1)]],
    device const float*            partial_out [[buffer(2)]],
    device       half*             out         [[buffer(3)]],
    constant     DecodeAttnParams& params      [[buffer(4)]],
    uint3 tg_id                                [[threadgroup_position_in_grid]],
    uint  tid                                  [[thread_index_in_threadgroup]]
) {
    const uint head = tg_id.x;
    if (head >= params.n_heads || tid >= params.head_dim) {
        return;
    }

    const uint num_splits = params.num_splits;
    const ulong base_slot = (ulong)head * (ulong)num_splits;

    float m_global = -INFINITY;
    for (uint s = 0; s < num_splits; ++s) {
        m_global = max(m_global, partial_m[base_slot + s]);
    }

    float l_global = 0.0f;
    float acc = 0.0f;
    for (uint s = 0; s < num_splits; ++s) {
        const float l_s = partial_l[base_slot + s];
        if (l_s > 0.0f) {
            const float w = exp(partial_m[base_slot + s] - m_global);
            l_global = fma(l_s, w, l_global);
            const ulong out_idx = (base_slot + s) * (ulong)params.head_dim + tid;
            acc = fma(w, partial_out[out_idx], acc);
        }
    }

    const float val = (l_global > 0.0f) ? (acc / l_global) : 0.0f;
    out[(ulong)head * (ulong)params.head_dim + tid] = half(val);
}

// -----------------------------------------------------------------------------
// Kernel 7: add_residual_f16
//   x[i] = half(float(x[i]) + float(residual[i]))
//   Grid: threadgroups = (ceil(dim / 256), 1, 1), threads_per_tg = (256, 1, 1)
//   TG memory: 0 bytes
// -----------------------------------------------------------------------------
kernel void add_residual_f16(
    device       half*          x        [[buffer(0)]],
    device const half*          residual [[buffer(1)]],
    constant     SiluMulParams& params   [[buffer(2)]],
    uint gid                             [[thread_position_in_grid]]
) {
    if (gid < params.n) {
        x[gid] = half(float(x[gid]) + float(residual[gid]));
    }
}

// -----------------------------------------------------------------------------
// Kernel 8: rope_kv_append_f32
//   FP32-KV baseline for real-weight E2E decode (avoids Q8 K-bias outlier error).
//   Applies NeoX split-half RoPE to Q -> q_rot_f32[n_heads, head_dim] and
//   K -> k_cache_f32[n_kv_heads, max_seq_len, head_dim], and appends V into
//   v_cache_f32[n_kv_heads, max_seq_len, head_dim] at position params.pos.
//   Grid: threadgroups = (n_heads + n_kv_heads, 1, 1), threads_per_tg = (128, 1, 1)
//   TG memory: 0 bytes
// -----------------------------------------------------------------------------
kernel void rope_kv_append_f32(
    device const half*         q_in        [[buffer(0)]],
    device const half*         k_in        [[buffer(1)]],
    device const half*         v_in        [[buffer(2)]],
    device       float*        q_rot_f32   [[buffer(3)]],
    device       float*        k_cache_f32 [[buffer(4)]],
    device       float*        v_cache_f32 [[buffer(5)]],
    constant     RopeKvParams& params      [[buffer(6)]],
    uint3 tg_id                            [[threadgroup_position_in_grid]],
    uint  tid                              [[thread_index_in_threadgroup]]
) {
    const uint head_dim = params.head_dim;
    const uint half_d = head_dim >> 1u;
    if (tid >= half_d) {
        return;
    }

    const float freq = 1.0f / pow(params.rope_theta, float(2u * tid) / float(head_dim));
    const float ang  = float(params.pos) * params.rope_scale * freq;
    const float c    = cos(ang);
    const float s    = sin(ang);

    if (tg_id.x < params.n_heads) {
        const ulong base = (ulong)tg_id.x * (ulong)head_dim;
        const float x0 = float(q_in[base + tid]);
        const float x1 = float(q_in[base + tid + half_d]);
        q_rot_f32[base + tid]          = fma(x0, c, -x1 * s);
        q_rot_f32[base + tid + half_d] = fma(x0, s,  x1 * c);
    } else {
        const uint kv_h = tg_id.x - params.n_heads;
        if (kv_h >= params.n_kv_heads) {
            return;
        }
        const ulong in_base = (ulong)kv_h * (ulong)head_dim;
        const ulong cache_base = ((ulong)kv_h * (ulong)params.max_seq_len + (ulong)params.pos) * (ulong)head_dim;

        const float k0 = float(k_in[in_base + tid]);
        const float k1 = float(k_in[in_base + tid + half_d]);
        k_cache_f32[cache_base + tid]          = fma(k0, c, -k1 * s);
        k_cache_f32[cache_base + tid + half_d] = fma(k0, s,  k1 * c);

        v_cache_f32[cache_base + tid]          = float(v_in[in_base + tid]);
        v_cache_f32[cache_base + tid + half_d] = float(v_in[in_base + tid + half_d]);
    }
}

// -----------------------------------------------------------------------------
// Kernel 9: decode_attn_f32
//   Exact FP32 online-softmax GQA decode attention over FP32 KV cache.
//   1 simdgroup (32 lanes) per Q head; supports head_dim multiple of 32 <= 256.
//   Grid: threadgroups = (n_heads, 1, 1), threads_per_tg = (32, 1, 1)
//   TG memory: 0 bytes
// -----------------------------------------------------------------------------
kernel void decode_attn_f32(
    device const float*            q_rot_f32   [[buffer(0)]],
    device const float*            k_cache_f32 [[buffer(1)]],
    device const float*            v_cache_f32 [[buffer(2)]],
    device       half*             out_f16     [[buffer(3)]],
    constant     DecodeAttnParams& params      [[buffer(4)]],
    uint3 tg_id                                [[threadgroup_position_in_grid]],
    uint  lane                                 [[thread_index_in_simdgroup]]
) {
    const uint h = tg_id.x;
    if (h >= params.n_heads) {
        return;
    }
    const uint head_dim = params.head_dim;
    const uint chunks = head_dim / A7_SIMD_WIDTH; // 2 for hd=64, 4 for hd=128, up to 8 for hd=256
    const uint gqa_ratio = params.n_heads / params.n_kv_heads;
    const uint kv_h = h / gqa_ratio;

    float q_reg[8];
    float acc_reg[8];
    for (uint j = 0; j < chunks; ++j) {
        q_reg[j] = q_rot_f32[(ulong)h * (ulong)head_dim + j * A7_SIMD_WIDTH + lane];
        acc_reg[j] = 0.0f;
    }

    const ulong kv_head_base = (ulong)kv_h * (ulong)params.max_seq_len * (ulong)head_dim;
    float m = -3.402823466e+38f;
    float l_sum = 0.0f;

    for (uint t = 0; t < params.seq_len; ++t) {
        const ulong tok_base = kv_head_base + (ulong)t * (ulong)head_dim;
        float dot = 0.0f;
        for (uint j = 0; j < chunks; ++j) {
            dot = fma(q_reg[j], k_cache_f32[tok_base + j * A7_SIMD_WIDTH + lane], dot);
        }
        const float score = simd_sum(dot) * params.scale;
        const float m_new = max(m, score);
        const float alpha = exp(m - m_new);
        const float p = exp(score - m_new);
        l_sum = l_sum * alpha + p;
        for (uint j = 0; j < chunks; ++j) {
            acc_reg[j] = fma(p, v_cache_f32[tok_base + j * A7_SIMD_WIDTH + lane], acc_reg[j] * alpha);
        }
        m = m_new;
    }

    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    for (uint j = 0; j < chunks; ++j) {
        out_f16[(ulong)h * (ulong)head_dim + j * A7_SIMD_WIDTH + lane] = half(acc_reg[j] * inv_l);
    }
}

// -----------------------------------------------------------------------------
// Kernel 10: qk_rmsnorm_f16
//   Per-head RMSNorm for Qwen3 QK-norm (applied in-place to Q or K before RoPE).
//   1 simdgroup (32 lanes) per head; supports head_dim multiple of 32 <= 256.
//   params.dim = head_dim, params.eps = eps, params.has_residual = n_heads.
//   Grid: threadgroups = (n_heads, 1, 1), threads_per_tg = (32, 1, 1)
//   TG memory: 0 bytes
// -----------------------------------------------------------------------------
kernel void qk_rmsnorm_f16(
    device       half*          x       [[buffer(0)]],
    device const half*          weight  [[buffer(1)]],
    constant     RmsNormParams& params  [[buffer(2)]],
    uint3 tg_id                         [[threadgroup_position_in_grid]],
    uint  lane                          [[thread_index_in_simdgroup]]
) {
    const uint h = tg_id.x;
    if (h >= params.has_residual) {
        return;
    }
    const uint head_dim = params.dim;
    const uint chunks = head_dim / A7_SIMD_WIDTH;
    const ulong base = (ulong)h * (ulong)head_dim;

    float v[8];
    float local_sq = 0.0f;
    for (uint j = 0; j < chunks; ++j) {
        const float val = float(x[base + j * A7_SIMD_WIDTH + lane]);
        v[j] = val;
        local_sq = fma(val, val, local_sq);
    }
    const float total_sq = simd_sum(local_sq);
    const float inv_rms = rsqrt(total_sq / float(head_dim) + params.eps);
    for (uint j = 0; j < chunks; ++j) {
        const uint idx = j * A7_SIMD_WIDTH + lane;
        x[base + idx] = half(v[j] * inv_rms * float(weight[idx]));
    }
}

// -----------------------------------------------------------------------------
// Kernel 11: rope_kv_append_f16
//   Plain IEEE-754 FP16 KV cache baseline (2x bandwidth savings vs FP32 KV,
//   zero quantization). Applies NeoX split-half RoPE in FP32 to Q -> q_rot_f32
//   and K -> k_cache_f16[n_kv_heads, max_seq_len, head_dim], and appends V into
//   v_cache_f16[n_kv_heads, max_seq_len, head_dim] at position params.pos.
//   Grid: threadgroups = (n_heads + n_kv_heads, 1, 1), threads_per_tg = (128, 1, 1)
//   TG memory: 0 bytes
// -----------------------------------------------------------------------------
kernel void rope_kv_append_f16(
    device const half*         q_in        [[buffer(0)]],
    device const half*         k_in        [[buffer(1)]],
    device const half*         v_in        [[buffer(2)]],
    device       float*        q_rot_f32   [[buffer(3)]],
    device       half*         k_cache_f16 [[buffer(4)]],
    device       half*         v_cache_f16 [[buffer(5)]],
    constant     RopeKvParams& params      [[buffer(6)]],
    uint3 tg_id                            [[threadgroup_position_in_grid]],
    uint  tid                              [[thread_index_in_threadgroup]]
) {
    const uint head_dim = params.head_dim;
    const uint half_d = head_dim >> 1u;
    if (tid >= half_d) {
        return;
    }

    const float freq = 1.0f / pow(params.rope_theta, float(2u * tid) / float(head_dim));
    const float ang  = float(params.pos) * params.rope_scale * freq;
    const float c    = cos(ang);
    const float s    = sin(ang);

    if (tg_id.x < params.n_heads) {
        const ulong base = (ulong)tg_id.x * (ulong)head_dim;
        const float x0 = float(q_in[base + tid]);
        const float x1 = float(q_in[base + tid + half_d]);
        q_rot_f32[base + tid]          = fma(x0, c, -x1 * s);
        q_rot_f32[base + tid + half_d] = fma(x0, s,  x1 * c);
    } else {
        const uint kv_h = tg_id.x - params.n_heads;
        if (kv_h >= params.n_kv_heads) {
            return;
        }
        const ulong in_base = (ulong)kv_h * (ulong)head_dim;
        const ulong cache_base = ((ulong)kv_h * (ulong)params.max_seq_len + (ulong)params.pos) * (ulong)head_dim;

        const float k0 = float(k_in[in_base + tid]);
        const float k1 = float(k_in[in_base + tid + half_d]);
        k_cache_f16[cache_base + tid]          = half(fma(k0, c, -k1 * s));
        k_cache_f16[cache_base + tid + half_d] = half(fma(k0, s,  k1 * c));

        v_cache_f16[cache_base + tid]          = v_in[in_base + tid];
        v_cache_f16[cache_base + tid + half_d] = v_in[in_base + tid + half_d];
    }
}

// -----------------------------------------------------------------------------
// Kernel 12: decode_attn_f16
//   Serial FP32 online-softmax GQA decode attention over plain FP16 KV cache.
//   1 simdgroup (32 lanes) per Q head; supports head_dim multiple of 32 <= 256.
//   Grid: threadgroups = (n_heads, 1, 1), threads_per_tg = (32, 1, 1)
//   TG memory: 0 bytes
// -----------------------------------------------------------------------------
kernel void decode_attn_f16(
    device const float*            q_rot_f32   [[buffer(0)]],
    device const half*             k_cache_f16 [[buffer(1)]],
    device const half*             v_cache_f16 [[buffer(2)]],
    device       half*             out_f16     [[buffer(3)]],
    constant     DecodeAttnParams& params      [[buffer(4)]],
    uint3 tg_id                                [[threadgroup_position_in_grid]],
    uint  lane                                 [[thread_index_in_simdgroup]]
) {
    const uint h = tg_id.x;
    if (h >= params.n_heads) {
        return;
    }
    const uint head_dim = params.head_dim;
    const uint chunks = head_dim / A7_SIMD_WIDTH;
    const uint gqa_ratio = params.n_heads / params.n_kv_heads;
    const uint kv_h = h / gqa_ratio;

    float q_reg[8];
    float acc_reg[8];
    for (uint j = 0; j < chunks; ++j) {
        q_reg[j] = q_rot_f32[(ulong)h * (ulong)head_dim + j * A7_SIMD_WIDTH + lane];
        acc_reg[j] = 0.0f;
    }

    const ulong kv_head_base = (ulong)kv_h * (ulong)params.max_seq_len * (ulong)head_dim;
    float m = -3.402823466e+38f;
    float l_sum = 0.0f;

    for (uint t = 0; t < params.seq_len; ++t) {
        const ulong tok_base = kv_head_base + (ulong)t * (ulong)head_dim;
        float dot = 0.0f;
        for (uint j = 0; j < chunks; ++j) {
            dot = fma(q_reg[j], float(k_cache_f16[tok_base + j * A7_SIMD_WIDTH + lane]), dot);
        }
        const float score = simd_sum(dot) * params.scale;
        const float m_new = max(m, score);
        const float alpha = exp(m - m_new);
        const float p = exp(score - m_new);
        l_sum = l_sum * alpha + p;
        for (uint j = 0; j < chunks; ++j) {
            acc_reg[j] = fma(p, float(v_cache_f16[tok_base + j * A7_SIMD_WIDTH + lane]), acc_reg[j] * alpha);
        }
        m = m_new;
    }

    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    for (uint j = 0; j < chunks; ++j) {
        out_f16[(ulong)h * (ulong)head_dim + j * A7_SIMD_WIDTH + lane] = half(acc_reg[j] * inv_l);
    }
}

// -----------------------------------------------------------------------------
// Kernel 13: decode_attn_f32_split (Stage 1 of 2-stage Flash-Decoding Split-KV)
//   Saturates all 8 Apple7 M1 GPU cores at 2K/4K context over FP32 KV cache.
//   Feeds directly into decode_attn_reduce (Stage 2).
//   Grid: threadgroups = (n_heads, num_splits, 1)
//   Threads per TG: (128, 1, 1) = 4 simdgroups of 32
//   TG memory: 5152 bytes (q_tg[256] + sg_m[4] + sg_l[4] + sg_acc[4*256]) <= 16 KB
// -----------------------------------------------------------------------------
kernel void decode_attn_f32_split(
    device const float*            q_rot_f32   [[buffer(0)]],
    device const float*            k_cache_f32 [[buffer(1)]],
    device const float*            v_cache_f32 [[buffer(2)]],
    device       float*            partial_m   [[buffer(3)]],
    device       float*            partial_l   [[buffer(4)]],
    device       float*            partial_out [[buffer(5)]],
    constant     DecodeAttnParams& params      [[buffer(6)]],
    uint3 tg_id                                [[threadgroup_position_in_grid]],
    uint  tid                                  [[thread_index_in_threadgroup]],
    uint  sg_id                                [[simdgroup_index_in_threadgroup]],
    uint  lane                                 [[thread_index_in_simdgroup]]
) {
    const uint head = tg_id.x;
    const uint split = tg_id.y;
    if (head >= params.n_heads || split >= params.num_splits) {
        return;
    }

    const uint head_dim = params.head_dim;
    const uint chunks = head_dim / A7_SIMD_WIDTH;
    const uint kv_head = head / (params.n_heads / params.n_kv_heads);

    const uint chunk = (params.seq_len + params.num_splits - 1u) / params.num_splits;
    const uint pos_start = split * chunk;
    const uint pos_end = min(pos_start + chunk, params.seq_len);

    const ulong partial_slot = (ulong)head * (ulong)params.num_splits + (ulong)split;
    device float* p_out = partial_out + partial_slot * (ulong)head_dim;

    if (pos_start >= pos_end) {
        if (tid == 0u) {
            partial_m[partial_slot] = -INFINITY;
            partial_l[partial_slot] = 0.0f;
        }
        for (uint d = tid; d < head_dim; d += 128u) {
            p_out[d] = 0.0f;
        }
        return;
    }

    // TG memory: 1024 + 16 + 16 + 4096 = 5152 bytes (all array declarations, no scalar TG)
    threadgroup float q_tg[A7_MAX_HEAD_DIM];
    threadgroup float sg_m[4];
    threadgroup float sg_l[4];
    threadgroup float sg_acc[4 * A7_MAX_HEAD_DIM];

    device const float* q_h = q_rot_f32 + (ulong)head * (ulong)head_dim;
    for (uint d = tid; d < head_dim; d += 128u) {
        q_tg[d] = q_h[d] * params.scale;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float q_reg[8];
    float acc[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    for (uint j = 0; j < chunks; ++j) {
        q_reg[j] = q_tg[j * A7_SIMD_WIDTH + lane];
    }

    float m_sg = -INFINITY;
    float l_sg = 0.0f;
    const ulong kv_head_base = (ulong)kv_head * (ulong)params.max_seq_len * (ulong)head_dim;

    for (uint pos = pos_start + sg_id; pos < pos_end; pos += 4u) {
        const ulong tok_base = kv_head_base + (ulong)pos * (ulong)head_dim;
        float dot = 0.0f;
        for (uint j = 0; j < chunks; ++j) {
            dot = fma(q_reg[j], k_cache_f32[tok_base + j * A7_SIMD_WIDTH + lane], dot);
        }
        const float score = simd_sum(dot);
        const float new_m = max(m_sg, score);
        const float alpha = (m_sg == -INFINITY) ? 0.0f : exp(m_sg - new_m);
        const float p = exp(score - new_m);
        l_sg = fma(l_sg, alpha, p);
        m_sg = new_m;

        for (uint j = 0; j < chunks; ++j) {
            acc[j] = fma(p, v_cache_f32[tok_base + j * A7_SIMD_WIDTH + lane], acc[j] * alpha);
        }
    }

    if (lane == 0u) {
        sg_m[sg_id] = m_sg;
        sg_l[sg_id] = l_sg;
    }
    for (uint j = 0; j < chunks; ++j) {
        sg_acc[sg_id * A7_MAX_HEAD_DIM + j * A7_SIMD_WIDTH + lane] = acc[j];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float m_split = -INFINITY;
    for (uint s = 0; s < 4u; ++s) {
        m_split = max(m_split, sg_m[s]);
    }
    float w_s[4];
    float l_split = 0.0f;
    for (uint s = 0; s < 4u; ++s) {
        w_s[s] = (sg_l[s] > 0.0f) ? exp(sg_m[s] - m_split) : 0.0f;
        l_split += sg_l[s] * w_s[s];
    }

    if (tid == 0u) {
        partial_m[partial_slot] = m_split;
        partial_l[partial_slot] = l_split;
    }
    for (uint d = tid; d < head_dim; d += 128u) {
        float merged = 0.0f;
        for (uint s = 0; s < 4u; ++s) {
            merged = fma(w_s[s], sg_acc[s * A7_MAX_HEAD_DIM + d], merged);
        }
        p_out[d] = merged;
    }
}

// -----------------------------------------------------------------------------
// Kernel 14: decode_attn_f16_split (Stage 1 of 2-stage Flash-Decoding Split-KV)
//   Saturates all 8 Apple7 M1 GPU cores at 2K/4K context over plain FP16 KV cache
//   (2x KV bandwidth savings vs FP32 KV, FP32 online-softmax & accumulation).
//   Feeds directly into decode_attn_reduce (Stage 2).
//   Grid: threadgroups = (n_heads, num_splits, 1)
//   Threads per TG: (128, 1, 1) = 4 simdgroups of 32
//   TG memory: 5152 bytes (q_tg[256] + sg_m[4] + sg_l[4] + sg_acc[4*256]) <= 16 KB
// -----------------------------------------------------------------------------
kernel void decode_attn_f16_split(
    device const float*            q_rot_f32   [[buffer(0)]],
    device const half*             k_cache_f16 [[buffer(1)]],
    device const half*             v_cache_f16 [[buffer(2)]],
    device       float*            partial_m   [[buffer(3)]],
    device       float*            partial_l   [[buffer(4)]],
    device       float*            partial_out [[buffer(5)]],
    constant     DecodeAttnParams& params      [[buffer(6)]],
    uint3 tg_id                                [[threadgroup_position_in_grid]],
    uint  tid                                  [[thread_index_in_threadgroup]],
    uint  sg_id                                [[simdgroup_index_in_threadgroup]],
    uint  lane                                 [[thread_index_in_simdgroup]]
) {
    const uint head = tg_id.x;
    const uint split = tg_id.y;
    if (head >= params.n_heads || split >= params.num_splits) {
        return;
    }

    const uint head_dim = params.head_dim;
    const uint chunks = head_dim / A7_SIMD_WIDTH;
    const uint kv_head = head / (params.n_heads / params.n_kv_heads);

    const uint chunk = (params.seq_len + params.num_splits - 1u) / params.num_splits;
    const uint pos_start = split * chunk;
    const uint pos_end = min(pos_start + chunk, params.seq_len);

    const ulong partial_slot = (ulong)head * (ulong)params.num_splits + (ulong)split;
    device float* p_out = partial_out + partial_slot * (ulong)head_dim;

    if (pos_start >= pos_end) {
        if (tid == 0u) {
            partial_m[partial_slot] = -INFINITY;
            partial_l[partial_slot] = 0.0f;
        }
        for (uint d = tid; d < head_dim; d += 128u) {
            p_out[d] = 0.0f;
        }
        return;
    }

    // TG memory: 1024 + 16 + 16 + 4096 = 5152 bytes (all array declarations, no scalar TG)
    threadgroup float q_tg[A7_MAX_HEAD_DIM];
    threadgroup float sg_m[4];
    threadgroup float sg_l[4];
    threadgroup float sg_acc[4 * A7_MAX_HEAD_DIM];

    device const float* q_h = q_rot_f32 + (ulong)head * (ulong)head_dim;
    for (uint d = tid; d < head_dim; d += 128u) {
        q_tg[d] = q_h[d] * params.scale;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float q_reg[8];
    float acc[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    for (uint j = 0; j < chunks; ++j) {
        q_reg[j] = q_tg[j * A7_SIMD_WIDTH + lane];
    }

    float m_sg = -INFINITY;
    float l_sg = 0.0f;
    const ulong kv_head_base = (ulong)kv_head * (ulong)params.max_seq_len * (ulong)head_dim;

    for (uint pos = pos_start + sg_id; pos < pos_end; pos += 4u) {
        const ulong tok_base = kv_head_base + (ulong)pos * (ulong)head_dim;
        float dot = 0.0f;
        for (uint j = 0; j < chunks; ++j) {
            dot = fma(q_reg[j], float(k_cache_f16[tok_base + j * A7_SIMD_WIDTH + lane]), dot);
        }
        const float score = simd_sum(dot);
        const float new_m = max(m_sg, score);
        const float alpha = (m_sg == -INFINITY) ? 0.0f : exp(m_sg - new_m);
        const float p = exp(score - new_m);
        l_sg = fma(l_sg, alpha, p);
        m_sg = new_m;

        for (uint j = 0; j < chunks; ++j) {
            acc[j] = fma(p, float(v_cache_f16[tok_base + j * A7_SIMD_WIDTH + lane]), acc[j] * alpha);
        }
    }

    if (lane == 0u) {
        sg_m[sg_id] = m_sg;
        sg_l[sg_id] = l_sg;
    }
    for (uint j = 0; j < chunks; ++j) {
        sg_acc[sg_id * A7_MAX_HEAD_DIM + j * A7_SIMD_WIDTH + lane] = acc[j];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float m_split = -INFINITY;
    for (uint s = 0; s < 4u; ++s) {
        m_split = max(m_split, sg_m[s]);
    }
    float w_s[4];
    float l_split = 0.0f;
    for (uint s = 0; s < 4u; ++s) {
        w_s[s] = (sg_l[s] > 0.0f) ? exp(sg_m[s] - m_split) : 0.0f;
        l_split += sg_l[s] * w_s[s];
    }

    if (tid == 0u) {
        partial_m[partial_slot] = m_split;
        partial_l[partial_slot] = l_split;
    }
    for (uint d = tid; d < head_dim; d += 128u) {
        float merged = 0.0f;
        for (uint s = 0; s < 4u; ++s) {
            merged = fma(w_s[s], sg_acc[s * A7_MAX_HEAD_DIM + d], merged);
        }
        p_out[d] = merged;
    }
}
