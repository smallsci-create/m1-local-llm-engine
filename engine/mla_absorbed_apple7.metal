// =============================================================================
// mla_absorbed_apple7.metal — Apple7 (M1) Absorbed Latent MLA KV Attention
// =============================================================================
// Implements Wave 5 Candidate #9 (matching AL-3 absorbed_mla.py):
//   Target DeepSeek-V2-Lite dimensions:
//     n_heads = 16, d_c = 512 (c_KV latent), d_r = 64 (decoupled RoPE k_R),
//     d_nope = 128, d_v = 128 -> 576 elements/token/layer in KV cache
//     (7.11x smaller than 16x128x2=4096 FP16 KV; 8.89x smaller than 5120
//      decompressed DeepSeek MLA KV).
//
// Pipeline (4 dispatches, all FP32 accumulation, TG memory <= 2.3 KB):
//   1. mla_absorb_q_f16:            q_abs[h, d_c] = W_UK[h]^T * q_nope[h, d_nope]
//   2. mla_latent_attn_split_f16:   Split-KV online-softmax over (c_KV[t, d_c], k_R[t, d_r])
//   3. mla_latent_attn_reduce_f16:  Log-sum-exp combine across splits -> o_latent[h, d_c]
//   4. mla_project_v_f16:           out[h, d_v] = W_UV[h] * o_latent[h, d_c]
// =============================================================================

#include <metal_stdlib>
#include "q4_types.h"

using namespace metal;

// -----------------------------------------------------------------------------
// 1. mla_absorb_q_f16
//    q_abs[h, r] = sum_{d=0}^{d_nope-1} W_UK[h, d, r] * q_nope[h, d]
//    Grid: (ceil(d_c / 4), n_heads, 1), TG: (128, 1, 1) [4 simdgroups, 0 B TG]
// -----------------------------------------------------------------------------
kernel void mla_absorb_q_f16(
    device const half*  q_nope  [[buffer(0)]], // [n_heads, d_nope]
    device const half*  W_UK    [[buffer(1)]], // [n_heads, d_nope, d_c]
    device half*        q_abs   [[buffer(2)]], // [n_heads, d_c]
    constant MlaParams& p       [[buffer(3)]],
    uint3               tgid    [[threadgroup_position_in_grid]],
    uint                sgitg   [[simdgroup_index_in_threadgroup]],
    uint                lane    [[thread_index_in_simdgroup]])
{
    const uint h = tgid.y;
    const uint r = tgid.x * 4u + sgitg;
    if (h >= p.n_heads || r >= p.d_c) return;

    device const half* q_h   = q_nope + h * p.d_nope;
    device const half* wuk_h = W_UK   + h * (p.d_nope * p.d_c);

    float acc = 0.0f;
    for (uint d = lane; d < p.d_nope; d += A7_SIMD_WIDTH) {
        acc = fma(float(wuk_h[d * p.d_c + r]), float(q_h[d]), acc);
    }
    acc = simd_sum(acc);
    if (lane == 0u) {
        q_abs[h * p.d_c + r] = half(acc);
    }
}

// -----------------------------------------------------------------------------
// 2. mla_latent_attn_split_f16
//    2-stage Flash-Decoding Split-KV in 576-dim compressed latent space.
//    Grid: (n_heads, num_splits, 1), TG: (128, 1, 1) [4 simdgroups]
//    TG memory: (512 + 64 + 4) * 4 B = 2,320 B (2.27 KB << 16 KB Apple7 cap).
//    Each thread holds up to 4 elements of o_acc in registers (512 / 128 = 4).
// -----------------------------------------------------------------------------
kernel void mla_latent_attn_split_f16(
    device const half*  q_abs      [[buffer(0)]], // [n_heads, d_c]
    device const half*  q_rope     [[buffer(1)]], // [n_heads, d_r]
    device const half*  c_kv_cache [[buffer(2)]], // [max_seq_len, d_c]
    device const half*  k_r_cache  [[buffer(3)]], // [max_seq_len, d_r]
    device float*       partial_m  [[buffer(4)]], // [n_heads, num_splits]
    device float*       partial_l  [[buffer(5)]], // [n_heads, num_splits]
    device float*       partial_o  [[buffer(6)]], // [n_heads, num_splits, d_c]
    constant MlaParams& p          [[buffer(7)]],
    uint3               tgid       [[threadgroup_position_in_grid]],
    uint                tid        [[thread_index_in_threadgroup]],
    uint                sgitg      [[simdgroup_index_in_threadgroup]],
    uint                lane       [[thread_index_in_simdgroup]])
{
    const uint h = tgid.x;
    const uint s = tgid.y;
    if (h >= p.n_heads || s >= p.num_splits) return;

    const uint d_c = p.d_c;
    const uint d_r = p.d_r;
    const uint chunk   = (p.seq_len + p.num_splits - 1u) / p.num_splits;
    const uint t_start = s * chunk;
    const uint t_end   = min(t_start + chunk, p.seq_len);

    const uint out_slot = h * p.num_splits + s;
    device float* po_row = partial_o + out_slot * d_c;

    if (t_start >= t_end) {
        if (tid == 0u) {
            partial_m[out_slot] = -INFINITY;
            partial_l[out_slot] = 0.0f;
        }
        for (uint d = tid; d < d_c; d += 128u) {
            po_row[d] = 0.0f;
        }
        return;
    }

    threadgroup float s_q_abs[A7_MLA_MAX_DC];
    threadgroup float s_q_rope[A7_MLA_MAX_DR];
    threadgroup float s_sg_dot[4];

    device const half* qa_h = q_abs  + h * d_c;
    device const half* qr_h = q_rope + h * d_r;

    for (uint d = tid; d < d_c; d += 128u) {
        s_q_abs[d] = float(qa_h[d]);
    }
    if (tid < d_r) {
        s_q_rope[tid] = float(qr_h[tid]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Register-resident output accumulator (4 floats per thread covers d_c <= 512)
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    const uint d0 = tid;
    const uint d1 = tid + 128u;
    const uint d2 = tid + 256u;
    const uint d3 = tid + 384u;

    float m_i = -INFINITY;
    float l_i = 0.0f;

    for (uint t = t_start; t < t_end; ++t) {
        device const half* c_row = c_kv_cache + t * d_c;
        device const half* k_row = k_r_cache  + t * d_r;

        float c0 = (d0 < d_c) ? float(c_row[d0]) : 0.0f;
        float c1 = (d1 < d_c) ? float(c_row[d1]) : 0.0f;
        float c2 = (d2 < d_c) ? float(c_row[d2]) : 0.0f;
        float c3 = (d3 < d_c) ? float(c_row[d3]) : 0.0f;

        float dot = 0.0f;
        if (d0 < d_c) dot = fma(s_q_abs[d0], c0, dot);
        if (d1 < d_c) dot = fma(s_q_abs[d1], c1, dot);
        if (d2 < d_c) dot = fma(s_q_abs[d2], c2, dot);
        if (d3 < d_c) dot = fma(s_q_abs[d3], c3, dot);
        if (tid < d_r) {
            dot = fma(s_q_rope[tid], float(k_row[tid]), dot);
        }

        float sg_sum = simd_sum(dot);
        if (lane == 0u) {
            s_sg_dot[sgitg] = sg_sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float score = (s_sg_dot[0] + s_sg_dot[1] + s_sg_dot[2] + s_sg_dot[3]) * p.scale;

        float m_new = max(m_i, score);
        float alpha = (m_i == -INFINITY) ? 0.0f : exp(m_i - m_new);
        float p_w   = exp(score - m_new);
        l_i = l_i * alpha + p_w;
        m_i = m_new;

        o0 = fma(o0, alpha, p_w * c0);
        o1 = fma(o1, alpha, p_w * c1);
        o2 = fma(o2, alpha, p_w * c2);
        o3 = fma(o3, alpha, p_w * c3);
    }

    if (tid == 0u) {
        partial_m[out_slot] = m_i;
        partial_l[out_slot] = l_i;
    }
    if (d0 < d_c) po_row[d0] = o0;
    if (d1 < d_c) po_row[d1] = o1;
    if (d2 < d_c) po_row[d2] = o2;
    if (d3 < d_c) po_row[d3] = o3;
}

// -----------------------------------------------------------------------------
// 3. mla_latent_attn_reduce_f16
//    Combines num_splits partial (m, l, o) -> o_latent[h, d_c] (FP16).
//    Grid: (n_heads, 1, 1), TG: (128, 1, 1), TG memory: 128 B.
// -----------------------------------------------------------------------------
kernel void mla_latent_attn_reduce_f16(
    device const float* partial_m [[buffer(0)]], // [n_heads, num_splits]
    device const float* partial_l [[buffer(1)]], // [n_heads, num_splits]
    device const float* partial_o [[buffer(2)]], // [n_heads, num_splits, d_c]
    device half*        o_latent  [[buffer(3)]], // [n_heads, d_c]
    constant MlaParams& p         [[buffer(4)]],
    uint3               tgid      [[threadgroup_position_in_grid]],
    uint                tid       [[thread_index_in_threadgroup]])
{
    const uint h = tgid.x;
    if (h >= p.n_heads) return;

    const uint nsplits = p.num_splits;
    const uint d_c     = p.d_c;

    threadgroup float s_m[A7_ATTN_MAX_SPLITS];
    threadgroup float s_l[A7_ATTN_MAX_SPLITS];

    if (tid < nsplits) {
        s_m[tid] = partial_m[h * nsplits + tid];
        s_l[tid] = partial_l[h * nsplits + tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float m_global = -INFINITY;
    for (uint s = 0u; s < nsplits; ++s) {
        m_global = max(m_global, s_m[s]);
    }

    float l_global = 0.0f;
    for (uint s = 0u; s < nsplits; ++s) {
        if (s_l[s] > 0.0f) {
            l_global += s_l[s] * exp(s_m[s] - m_global);
        }
    }
    const float inv_l = (l_global > 0.0f) ? (1.0f / l_global) : 0.0f;

    for (uint d = tid; d < d_c; d += 128u) {
        float acc = 0.0f;
        for (uint s = 0u; s < nsplits; ++s) {
            if (s_l[s] > 0.0f) {
                float w = exp(s_m[s] - m_global);
                acc = fma(w, partial_o[(h * nsplits + s) * d_c + d], acc);
            }
        }
        o_latent[h * d_c + d] = half(acc * inv_l);
    }
}

// -----------------------------------------------------------------------------
// 4. mla_project_v_f16
//    out[h, v] = sum_{r=0}^{d_c-1} W_UV[h, v, r] * o_latent[h, r]
//    Grid: (ceil(d_v / 4), n_heads, 1), TG: (128, 1, 1) [4 simdgroups, 0 B TG]
// -----------------------------------------------------------------------------
kernel void mla_project_v_f16(
    device const half*  o_latent [[buffer(0)]], // [n_heads, d_c]
    device const half*  W_UV     [[buffer(1)]], // [n_heads, d_v, d_c]
    device half*        out      [[buffer(2)]], // [n_heads, d_v]
    constant MlaParams& p        [[buffer(3)]],
    uint3               tgid     [[threadgroup_position_in_grid]],
    uint                sgitg    [[simdgroup_index_in_threadgroup]],
    uint                lane     [[thread_index_in_simdgroup]])
{
    const uint h = tgid.y;
    const uint v = tgid.x * 4u + sgitg;
    if (h >= p.n_heads || v >= p.d_v) return;

    device const half* ol_h  = o_latent + h * p.d_c;
    device const half* wuv_r = W_UV     + (h * p.d_v + v) * p.d_c;

    float acc = 0.0f;
    for (uint r = lane; r < p.d_c; r += A7_SIMD_WIDTH) {
        acc = fma(float(wuv_r[r]), float(ol_h[r]), acc);
    }
    acc = simd_sum(acc);
    if (lane == 0u) {
        out[h * p.d_v + v] = half(acc);
    }
}
