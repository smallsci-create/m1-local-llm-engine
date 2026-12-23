// =============================================================================
// mla_quant_latent_apple7.metal — Candidate #11: Split-Precision Quantized
//   Absorbed Latent MLA KV Cache Kernels for Apple7 (M1, MSL 3.0)
// =============================================================================
// Provenance:
//   origin           : CUSTOM
//   mechanism_novel  : YES (split-precision c_KV-quantized / FP16-k_pe absorbed
//                      MLA KV with 16-head-shared threadgroup dequant + FP16
//                      inner accumulation for Apple7 roofline)
//   hardware_timings : PENDING_M1
//   metal_syntax     : CPU_VERIFIED (via /workspace/engine/metal_syntax_stub.h)
//
// Mandatory Roofline Architecture (bounds.md §C1):
//   Quantizing 512-dim c_KV pushes KV-loop arithmetic intensity to:
//     - Q4_G64    (416 B/layer/tok): 83.6923 FLOPs/byte (> 76.19 Apple7 FP16 ridge)
//     - MXFP4_G32 (400 B/layer/tok): 87.0400 FLOPs/byte (> 76.19 Apple7 FP16 ridge)
//     - Q8_G64    (672 B/layer/tok): 51.8095 FLOPs/byte (quality fallback)
//   Naive FP32 accumulation + per-head dequant collapses 4K gain to 1.85% (KILLED).
//   This kernel enforces BOTH mandatory roofline invariants:
//     1. 16-head-shared c_KV dequantization:
//        512 threads = 16 simdgroups x 32 lanes (1 simdgroup per absorbed head
//        h in 0..15). All 512 threads cooperatively dequantize ONE cached token's
//        512-dim c_KV (1 element per thread -> 1,536 ALU ops total, NOT 24,576)
//        into threadgroup half s_c_kv[512] (plus s_k_pe[64] in strict FP16),
//        followed by threadgroup_barrier(mem_flags::mem_threadgroup). All 16
//        heads then reuse s_c_kv for BOTH score dot-product and value accum.
//     2. FP16 inner accumulation + FP32 scalar online-softmax boundary:
//        - Per-lane score dot product over 16 c_KV + 2 k_pe elements runs in
//          native Apple7 half FMA (half dot_h).
//        - Per-lane latent value accumulation (16 halfs/lane = 512 dims/head)
//          runs in native Apple7 half FMA (o_reg[i] = fma(pw_h, s_c_kv[d], o_reg[i] * alpha_h)).
//        - FP32 is used ONLY at the scalar online-softmax boundary (simd_sum,
//          running max m_i, running denom l_i, exp(), rescale alpha, p_w).
//   Threadgroup memory footprint: 1,152 bytes total (s_c_kv[512] + s_k_pe[64]),
//   leaving >30 KB free for maximum Apple7 occupancy.
//
// Kernels provided:
//   1. mla_latent_decode_q4g64_apple7       — Q4_G64 c_KV (288B) + FP16 k_pe (128B) = 416B
//   2. mla_latent_decode_mxfp4g32_apple7    — MXFP4_G32 c_KV (272B) + FP16 k_pe (128B) = 400B
//   3. mla_latent_decode_q8g64_apple7       — Q8_G64 c_KV (544B) + FP16 k_pe (128B) = 672B
//   4. mla_latent_split_reduce_apple7       — Split-K FP32 online-softmax merge -> FP16 o_lat
//   5. mla_latent_kv_append_q4g64_apple7    — Quantize & append 1 token c_KV (Q4_G64) + FP16 k_pe
//   6. mla_latent_kv_append_mxfp4g32_apple7 — Quantize & append 1 token c_KV (MXFP4_G32) + FP16 k_pe
//   7. mla_latent_kv_append_q8g64_apple7    — Quantize & append 1 token c_KV (Q8_G64) + FP16 k_pe
// =============================================================================

#include <metal_stdlib>
#include "q4_types.h"

using namespace metal;

// -----------------------------------------------------------------------------
// Candidate #11 constants & POD structs (DeepSeek-V2-Lite: H=16, d_c=512, d_r=64)
// -----------------------------------------------------------------------------
constant constexpr uint C11_NUM_HEADS        = 16u;
constant constexpr uint C11_DC               = 512u;
constant constexpr uint C11_DR               = 64u;
constant constexpr uint C11_TG_THREADS       = 512u; // 16 simdgroups x 32 lanes
static_assert(C11_TG_THREADS == C11_DC, "1 thread per c_KV dim");
static_assert(C11_NUM_HEADS * A7_SIMD_WIDTH == C11_TG_THREADS, "16 simdgroups = 16 heads");
constant constexpr uint C11_ELEMS_PER_LANE   = 16u;  // 512 / 32
constant constexpr uint C11_Q4_GROUPS        = 8u;   // 512 / 64
constant constexpr uint C11_MXFP4_GROUPS     = 16u;  // 512 / 32
constant constexpr uint C11_Q8_GROUPS        = 8u;   // 512 / 64
constant constexpr uint C11_MXFP4_ROW_BYTES  = 272u; // 16 * 17 B

// Q8G64Block: 68 bytes, 4-byte aligned, asymmetric affine per-64-element Q8.
//   v[i] = half(qs[i]) * scale + bias,  qs[i] in [0..255].
//   8 blocks x 68 B = 544 B + 128 B FP16 k_pe = 672 B/layer/tok.
struct Q8G64Block {
    A7_F16   scale;
    A7_F16   bias;
    A7_UINT8 qs[64];
};

// Kernel dispatch parameters for split-K quantized absorbed MLA decode.
struct MLALatentQuantParams {
    uint  seq_len;      // current valid cache length T
    uint  num_splits;   // split-K partitions across T (1..A7_ATTN_MAX_SPLITS)
    float scale;        // attention softmax scale (1 / sqrt(d_nope + d_rope), or YaRN mscale)
    uint  write_slot;   // target cache slot index for kv_append kernels (absolute slot)
};

// Exact OCP MXFP4 E2M1 decode LUT (constant address space).
constant half kC11Mxfp4E2M1Half[16] = {
    half( 0.0f), half( 0.5f), half( 1.0f), half( 1.5f),
    half( 2.0f), half( 3.0f), half( 4.0f), half( 6.0f),
    half(-0.0f), half(-0.5f), half(-1.0f), half(-1.5f),
    half(-2.0f), half(-3.0f), half(-4.0f), half(-6.0f)
};

// Native Apple7 FP16 arithmetic helpers (native half FMA on M1; stub-clean on Linux).
#ifdef A7_METAL_SYNTAX_CHECK
inline half c11_hfma(half a, half b, half c) { return half(fma(float(a), float(b), float(c))); }
inline half c11_hmul(half a, half b)         { return half(float(a) * float(b)); }
inline half c11_hadd(half a, half b)         { return half(float(a) + float(b)); }
#else
inline half c11_hfma(half a, half b, half c) { return fma(a, b, c); }
inline half c11_hmul(half a, half b)         { return a * b; }
inline half c11_hadd(half a, half b)         { return a + b; }
#endif

// E8M0 -> FP32 power-of-two scale (bit-exact mirror of mxfp4_ops.hpp).
inline float c11_mxfp4_e8m0_to_f32(uint e) {
    if (e == 0u) {
        return as_type<float>(0x00400000u); // 2^-127
    }
    if (e == 255u) {
        return as_type<float>(0x7FC00000u); // reserved NaN
    }
    return as_type<float>(e << 23);         // 2^(E - 127)
}

// Nearest OCP E2M1 4-bit code (ties-to-even, mirrors mxfp4_ops.hpp).
inline uchar c11_nearest_e2m1(float v) {
    const float a = fabs(v);
    uchar code;
    if      (a <= 0.25f) code = 0u;
    else if (a <  0.75f) code = 1u;
    else if (a <= 1.25f) code = 2u;
    else if (a <  1.75f) code = 3u;
    else if (a <= 2.5f)  code = 4u;
    else if (a <  3.5f)  code = 5u;
    else if (a <= 5.0f)  code = 6u;
    else                 code = 7u;
    if (v < 0.0f) code = uchar(code | 0x8u);
    return code;
}

// Compute biased E8M0 exponent E = clamp(ceil(log2(amax / 6.0)) + 127, 0, 254).
inline uchar c11_e8m0_from_amax(float amax) {
    if (!(amax > 0.0f)) return 0u;
    const uint bits = as_type<uint>(amax);
    const int  be   = int((bits >> 23) & 0xFFu);
    const uint mant = bits & 0x7FFFFFu;
    int ex = (be == 0) ? -126 : (be - 127);
    float m = (be == 0) ? (float(mant) / 8388608.0f) : (1.0f + float(mant) / 8388608.0f);
    // Start at e = ex - 2 and adjust so m * 2^ex <= 6 * 2^e <=> m <= 6 * 2^(e - ex).
    int e = ex - 2;
    while (m > 6.0f * pow(2.0f, float(e - ex))) ++e;
    while (m <= 6.0f * pow(2.0f, float((e - 1) - ex))) --e;
    int biased = e + 127;
    if (biased < 0)   biased = 0;
    if (biased > 254) biased = 254;
    return uchar(biased);
}

// -----------------------------------------------------------------------------
// Shared per-head FP16 inner step + FP32 scalar online-softmax update.
// Called by all 3 decode kernels after s_c_kv[512] and s_k_pe[64] are populated.
// -----------------------------------------------------------------------------
inline void c11_fp16_inner_step(
    threadgroup const half* s_c_kv,
    threadgroup const half* s_k_pe,
    thread const half*      q_abs_reg,   // [16]
    thread const half*      q_pe_reg,    // [2]
    uint                    lane,
    float                   scale,
    thread half*            o_reg,       // [16]
    thread float&           m_i,
    thread float&           l_i)
{
    // 1. FP16 inner score dot-product (16 c_KV elems + 2 k_pe elems per lane)
    half dot_h = half(0.0f);
    #pragma unroll
    for (uint i = 0u; i < C11_ELEMS_PER_LANE; ++i) {
        dot_h = c11_hfma(q_abs_reg[i], s_c_kv[lane + i * 32u], dot_h);
    }
    dot_h = c11_hfma(q_pe_reg[0], s_k_pe[lane],       dot_h);
    dot_h = c11_hfma(q_pe_reg[1], s_k_pe[lane + 32u], dot_h);

    // 2. FP32 scalar online-softmax boundary (1 simd_sum per head, 0 extra barriers)
    const float score = simd_sum(float(dot_h)) * scale;
    const float m_new = max(m_i, score);
    const float alpha = (m_i == -INFINITY) ? 0.0f : exp(m_i - m_new);
    const float p_w   = exp(score - m_new);
    l_i = l_i * alpha + p_w;
    m_i = m_new;

    // 3. FP16 inner weighted latent value accumulation
    const half alpha_h = half(alpha);
    const half pw_h    = half(p_w);
    #pragma unroll
    for (uint i = 0u; i < C11_ELEMS_PER_LANE; ++i) {
        o_reg[i] = c11_hfma(pw_h, s_c_kv[lane + i * 32u], c11_hmul(o_reg[i], alpha_h));
    }
}

// Helper: load one head's absorbed query (512 halfs) + RoPE query (64 halfs) into registers.
inline void c11_load_head_query(
    device const half* q_abs,
    device const half* q_pe,
    uint               head,
    uint               lane,
    thread half*       q_abs_reg,
    thread half*       q_pe_reg)
{
    device const half* qa_h = q_abs + head * C11_DC;
    device const half* qp_h = q_pe  + head * C11_DR;
    #pragma unroll
    for (uint i = 0u; i < C11_ELEMS_PER_LANE; ++i) {
        q_abs_reg[i] = qa_h[lane + i * 32u];
    }
    q_pe_reg[0] = qp_h[lane];
    q_pe_reg[1] = qp_h[lane + 32u];
}

// Helper: write one head's split partial (m, l, o[512]) to device memory.
inline void c11_store_split_partial(
    uint         split_idx,
    uint         num_splits,
    uint         head,
    uint         lane,
    float        m_i,
    float        l_i,
    thread const half* o_reg,
    device float* partial_m,
    device float* partial_l,
    device float* partial_o)
{
    const uint slot = head * num_splits + split_idx;
    if (lane == 0u) {
        partial_m[slot] = m_i;
        partial_l[slot] = l_i;
    }
    device float* po_row = partial_o + ulong(slot) * ulong(C11_DC);
    #pragma unroll
    for (uint i = 0u; i < C11_ELEMS_PER_LANE; ++i) {
        po_row[lane + i * 32u] = float(o_reg[i]);
    }
}

// =============================================================================
// Kernel 1: mla_latent_decode_q4g64_apple7
//   Q4_G64 c_KV (8 x Q4G64Block = 288 B/tok) + FP16 k_pe (128 B/tok) = 416 B/tok.
//   Grid: (num_splits, 1, 1), Threadgroup: (512, 1, 1) [16 simdgroups = 16 heads].
// =============================================================================
kernel void mla_latent_decode_q4g64_apple7(
    device const half*          q_abs       [[buffer(0)]], // [16, 512]
    device const half*          q_pe        [[buffer(1)]], // [16, 64]
    device const Q4G64Block*    c_kv_cache  [[buffer(2)]], // [T, 8]
    device const half*          k_pe_cache  [[buffer(3)]], // [T, 64]
    device float*               partial_m   [[buffer(4)]], // [16, num_splits]
    device float*               partial_l   [[buffer(5)]], // [16, num_splits]
    device float*               partial_o   [[buffer(6)]], // [16, num_splits, 512]
    constant MLALatentQuantParams& p        [[buffer(7)]],
    uint  tgid                              [[threadgroup_position_in_grid]],
    uint  tid                               [[thread_index_in_threadgroup]],
    uint  sgitg                             [[simdgroup_index_in_threadgroup]],
    uint  lane                              [[thread_index_in_simdgroup]])
{
    const uint split_idx = tgid;
    const uint head      = sgitg; // 0..15
    const uint chunk     = (p.seq_len + p.num_splits - 1u) / p.num_splits;
    const uint t_start   = split_idx * chunk;
    const uint t_end     = min(t_start + chunk, p.seq_len);

    half q_abs_reg[C11_ELEMS_PER_LANE];
    half q_pe_reg[2];
    half o_reg[C11_ELEMS_PER_LANE];
    #pragma unroll
    for (uint i = 0u; i < C11_ELEMS_PER_LANE; ++i) o_reg[i] = half(0.0f);

    float m_i = -INFINITY;
    float l_i = 0.0f;

    if (t_start >= t_end) {
        c11_store_split_partial(split_idx, p.num_splits, head, lane, m_i, l_i,
                                o_reg, partial_m, partial_l, partial_o);
        return;
    }

    c11_load_head_query(q_abs, q_pe, head, lane, q_abs_reg, q_pe_reg);

    // 1,152 B total threadgroup memory: shared across all 16 heads!
    threadgroup half s_c_kv[C11_DC];
    threadgroup half s_k_pe[C11_DR];

    const uint g_idx   = tid >> 6u;          // 0..7
    const uint in_grp  = tid & 63u;          // 0..63
    const uint byte_id = in_grp >> 1u;       // 0..31
    const uint hi_nib  = in_grp & 1u;        // 0 or 1

    for (uint t = t_start; t < t_end; ++t) {
        // 16-head-shared cooperative Q4_G64 dequantization (1 elem/thread)
        device const Q4G64Block& blk = c_kv_cache[ulong(t) * ulong(C11_Q4_GROUPS) + ulong(g_idx)];
        const uchar packed = blk.qs[byte_id];
        const uchar q_nib  = hi_nib ? uchar(packed >> 4u) : uchar(packed & 0x0Fu);
        s_c_kv[tid] = c11_hfma(half(float(q_nib)), blk.scale, blk.bias);

        if (tid < C11_DR) {
            s_k_pe[tid] = k_pe_cache[ulong(t) * ulong(C11_DR) + ulong(tid)];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        c11_fp16_inner_step(s_c_kv, s_k_pe, q_abs_reg, q_pe_reg,
                            lane, p.scale, o_reg, m_i, l_i);

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    c11_store_split_partial(split_idx, p.num_splits, head, lane, m_i, l_i,
                            o_reg, partial_m, partial_l, partial_o);
}

// =============================================================================
// Kernel 2: mla_latent_decode_mxfp4g32_apple7
//   MXFP4_G32 c_KV (16 x 17 B = 272 B/tok) + FP16 k_pe (128 B/tok) = 400 B/tok.
//   Bound as device const uchar* for 100% safe byte loads on odd 17-B stride.
//   Grid: (num_splits, 1, 1), Threadgroup: (512, 1, 1) [16 simdgroups = 16 heads].
// =============================================================================
kernel void mla_latent_decode_mxfp4g32_apple7(
    device const half*          q_abs         [[buffer(0)]], // [16, 512]
    device const half*          q_pe          [[buffer(1)]], // [16, 64]
    device const uchar*         c_kv_mx_bytes [[buffer(2)]], // [T, 272]
    device const half*          k_pe_cache    [[buffer(3)]], // [T, 64]
    device float*               partial_m     [[buffer(4)]], // [16, num_splits]
    device float*               partial_l     [[buffer(5)]], // [16, num_splits]
    device float*               partial_o     [[buffer(6)]], // [16, num_splits, 512]
    constant MLALatentQuantParams& p          [[buffer(7)]],
    uint  tgid                                [[threadgroup_position_in_grid]],
    uint  tid                                 [[thread_index_in_threadgroup]],
    uint  sgitg                               [[simdgroup_index_in_threadgroup]],
    uint  lane                                [[thread_index_in_simdgroup]])
{
    const uint split_idx = tgid;
    const uint head      = sgitg;
    const uint chunk     = (p.seq_len + p.num_splits - 1u) / p.num_splits;
    const uint t_start   = split_idx * chunk;
    const uint t_end     = min(t_start + chunk, p.seq_len);

    half q_abs_reg[C11_ELEMS_PER_LANE];
    half q_pe_reg[2];
    half o_reg[C11_ELEMS_PER_LANE];
    #pragma unroll
    for (uint i = 0u; i < C11_ELEMS_PER_LANE; ++i) o_reg[i] = half(0.0f);

    float m_i = -INFINITY;
    float l_i = 0.0f;

    if (t_start >= t_end) {
        c11_store_split_partial(split_idx, p.num_splits, head, lane, m_i, l_i,
                                o_reg, partial_m, partial_l, partial_o);
        return;
    }

    c11_load_head_query(q_abs, q_pe, head, lane, q_abs_reg, q_pe_reg);

    threadgroup half s_c_kv[C11_DC];
    threadgroup half s_k_pe[C11_DR];

    const uint g_idx   = tid >> 5u;          // 0..15
    const uint in_grp  = tid & 31u;          // 0..31
    const uint byte_id = in_grp >> 1u;       // 0..15
    const uint hi_nib  = in_grp & 1u;        // 0 or 1

    for (uint t = t_start; t < t_end; ++t) {
        // 16-head-shared cooperative MXFP4_G32 dequantization (scalar byte loads)
        const ulong blk_off = ulong(t) * ulong(C11_MXFP4_ROW_BYTES) + ulong(g_idx) * ulong(A7_MXFP4_BLOCK_BYTES);
        const uint  e8m0    = uint(c_kv_mx_bytes[blk_off]);
        const uchar packed  = c_kv_mx_bytes[blk_off + 1ul + ulong(byte_id)];
        const uchar q_code  = hi_nib ? uchar(packed >> 4u) : uchar(packed & 0x0Fu);
        const float sc      = c11_mxfp4_e8m0_to_f32(e8m0);
        s_c_kv[tid] = c11_hmul(kC11Mxfp4E2M1Half[q_code], half(sc));

        if (tid < C11_DR) {
            s_k_pe[tid] = k_pe_cache[ulong(t) * ulong(C11_DR) + ulong(tid)];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        c11_fp16_inner_step(s_c_kv, s_k_pe, q_abs_reg, q_pe_reg,
                            lane, p.scale, o_reg, m_i, l_i);

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    c11_store_split_partial(split_idx, p.num_splits, head, lane, m_i, l_i,
                            o_reg, partial_m, partial_l, partial_o);
}

// =============================================================================
// Kernel 3: mla_latent_decode_q8g64_apple7 (Quality-Fallback Toggle)
//   Q8_G64 c_KV (8 x Q8G64Block = 544 B/tok) + FP16 k_pe (128 B/tok) = 672 B/tok.
//   Grid: (num_splits, 1, 1), Threadgroup: (512, 1, 1) [16 simdgroups = 16 heads].
// =============================================================================
kernel void mla_latent_decode_q8g64_apple7(
    device const half*          q_abs       [[buffer(0)]], // [16, 512]
    device const half*          q_pe        [[buffer(1)]], // [16, 64]
    device const Q8G64Block*    c_kv_cache  [[buffer(2)]], // [T, 8]
    device const half*          k_pe_cache  [[buffer(3)]], // [T, 64]
    device float*               partial_m   [[buffer(4)]], // [16, num_splits]
    device float*               partial_l   [[buffer(5)]], // [16, num_splits]
    device float*               partial_o   [[buffer(6)]], // [16, num_splits, 512]
    constant MLALatentQuantParams& p        [[buffer(7)]],
    uint  tgid                              [[threadgroup_position_in_grid]],
    uint  tid                               [[thread_index_in_threadgroup]],
    uint  sgitg                             [[simdgroup_index_in_threadgroup]],
    uint  lane                              [[thread_index_in_simdgroup]])
{
    const uint split_idx = tgid;
    const uint head      = sgitg;
    const uint chunk     = (p.seq_len + p.num_splits - 1u) / p.num_splits;
    const uint t_start   = split_idx * chunk;
    const uint t_end     = min(t_start + chunk, p.seq_len);

    half q_abs_reg[C11_ELEMS_PER_LANE];
    half q_pe_reg[2];
    half o_reg[C11_ELEMS_PER_LANE];
    #pragma unroll
    for (uint i = 0u; i < C11_ELEMS_PER_LANE; ++i) o_reg[i] = half(0.0f);

    float m_i = -INFINITY;
    float l_i = 0.0f;

    if (t_start >= t_end) {
        c11_store_split_partial(split_idx, p.num_splits, head, lane, m_i, l_i,
                                o_reg, partial_m, partial_l, partial_o);
        return;
    }

    c11_load_head_query(q_abs, q_pe, head, lane, q_abs_reg, q_pe_reg);

    threadgroup half s_c_kv[C11_DC];
    threadgroup half s_k_pe[C11_DR];

    const uint g_idx  = tid >> 6u; // 0..7
    const uint in_grp = tid & 63u; // 0..63

    for (uint t = t_start; t < t_end; ++t) {
        device const Q8G64Block& blk = c_kv_cache[ulong(t) * ulong(C11_Q8_GROUPS) + ulong(g_idx)];
        s_c_kv[tid] = c11_hfma(half(float(blk.qs[in_grp])), blk.scale, blk.bias);

        if (tid < C11_DR) {
            s_k_pe[tid] = k_pe_cache[ulong(t) * ulong(C11_DR) + ulong(tid)];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        c11_fp16_inner_step(s_c_kv, s_k_pe, q_abs_reg, q_pe_reg,
                            lane, p.scale, o_reg, m_i, l_i);

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    c11_store_split_partial(split_idx, p.num_splits, head, lane, m_i, l_i,
                            o_reg, partial_m, partial_l, partial_o);
}

// =============================================================================
// Kernel 4: mla_latent_split_reduce_apple7
//   Merges num_splits partial (m, l, o) per head in FP32 -> FP16 o_lat [16, 512].
//   Grid: (16, 1, 1), Threadgroup: (128, 1, 1).
// =============================================================================
kernel void mla_latent_split_reduce_apple7(
    device const float* partial_m   [[buffer(0)]], // [16, num_splits]
    device const float* partial_l   [[buffer(1)]], // [16, num_splits]
    device const float* partial_o   [[buffer(2)]], // [16, num_splits, 512]
    device half*        o_lat_out   [[buffer(3)]], // [16, 512]
    constant MLALatentQuantParams& p [[buffer(4)]],
    uint  head                      [[threadgroup_position_in_grid]],
    uint  tid                       [[thread_index_in_threadgroup]])
{
    float m_global = -INFINITY;
    for (uint s = 0u; s < p.num_splits; ++s) {
        m_global = max(m_global, partial_m[head * p.num_splits + s]);
    }

    float l_global = 0.0f;
    float w_split[A7_ATTN_MAX_SPLITS];
    for (uint s = 0u; s < p.num_splits; ++s) {
        const float ms = partial_m[head * p.num_splits + s];
        const float ls = partial_l[head * p.num_splits + s];
        const float w  = (ms == -INFINITY) ? 0.0f : exp(ms - m_global);
        w_split[s] = w;
        l_global += ls * w;
    }

    const float inv_l = (l_global > 0.0f) ? (1.0f / l_global) : 0.0f;
    device half* out_row = o_lat_out + ulong(head) * ulong(C11_DC);

    for (uint d = tid; d < C11_DC; d += 128u) {
        float acc = 0.0f;
        for (uint s = 0u; s < p.num_splits; ++s) {
            const ulong slot = ulong(head * p.num_splits + s);
            acc = fma(w_split[s], partial_o[slot * ulong(C11_DC) + ulong(d)], acc);
        }
        out_row[d] = half(acc * inv_l);
    }
}

// =============================================================================
// Kernel 5: mla_latent_kv_append_q4g64_apple7
//   Quantizes 1 token's 512-dim c_KV -> 8 Q4G64Blocks & copies 64-dim FP16 k_pe.
//   Grid: (1, 1, 1), Threadgroup: (256, 1, 1) [8 groups x 32 threads].
// =============================================================================
kernel void mla_latent_kv_append_q4g64_apple7(
    device const half*  c_kv_in     [[buffer(0)]], // [512]
    device const half*  k_pe_in     [[buffer(1)]], // [64]
    device Q4G64Block*  c_kv_cache  [[buffer(2)]], // [max_T, 8]
    device half*        k_pe_cache  [[buffer(3)]], // [max_T, 64]
    constant MLALatentQuantParams& p [[buffer(4)]],
    uint  tid                       [[thread_index_in_threadgroup]],
    uint  sgitg                     [[simdgroup_index_in_threadgroup]],
    uint  lane                      [[thread_index_in_simdgroup]])
{
    // Copy strict FP16 k_pe verbatim (0 extra quantization error)
    if (tid < C11_DR) {
        k_pe_cache[ulong(p.write_slot) * ulong(C11_DR) + ulong(tid)] = k_pe_in[tid];
    }

    // 1 simdgroup (32 lanes) per Q4_G64 group (64 elements = 2 elems/lane)
    if (sgitg < C11_Q4_GROUPS) {
        const uint base = sgitg * 64u;
        const float v0 = float(c_kv_in[base + lane * 2u]);
        const float v1 = float(c_kv_in[base + lane * 2u + 1u]);

        const float g_max = simd_max(max(v0, v1));
        const float g_min = -simd_max(max(-v0, -v1));
        const float span  = g_max - g_min;
        const float sc    = (span > 0.0f) ? (span / 15.0f) : 0.0f;
        const float inv_s = (sc > 0.0f) ? (1.0f / sc) : 0.0f;

        const uchar q0 = uchar(clamp(rint((v0 - g_min) * inv_s), 0.0f, 15.0f));
        const uchar q1 = uchar(clamp(rint((v1 - g_min) * inv_s), 0.0f, 15.0f));

        device Q4G64Block& dst = c_kv_cache[ulong(p.write_slot) * ulong(C11_Q4_GROUPS) + ulong(sgitg)];
        if (lane == 0u) {
            dst.scale = half(sc);
            dst.bias  = half(g_min);
        }
        dst.qs[lane] = uchar(q0 | (q1 << 4u));
    }
}

// =============================================================================
// Kernel 6: mla_latent_kv_append_mxfp4g32_apple7
//   Quantizes 1 token's 512-dim c_KV -> 16 x 17B MXFP4 blocks & copies FP16 k_pe.
//   Grid: (1, 1, 1), Threadgroup: (512, 1, 1) [16 groups x 32 threads].
// =============================================================================
kernel void mla_latent_kv_append_mxfp4g32_apple7(
    device const half*  c_kv_in       [[buffer(0)]], // [512]
    device const half*  k_pe_in       [[buffer(1)]], // [64]
    device uchar*       c_kv_mx_bytes [[buffer(2)]], // [max_T, 272]
    device half*        k_pe_cache    [[buffer(3)]], // [max_T, 64]
    constant MLALatentQuantParams& p  [[buffer(4)]],
    uint  tid                         [[thread_index_in_threadgroup]],
    uint  sgitg                       [[simdgroup_index_in_threadgroup]],
    uint  lane                        [[thread_index_in_simdgroup]])
{
    if (tid < C11_DR) {
        k_pe_cache[ulong(p.write_slot) * ulong(C11_DR) + ulong(tid)] = k_pe_in[tid];
    }

    threadgroup uchar s_codes[C11_DC];

    // 1 simdgroup (32 lanes) per MXFP4_G32 group (32 elements = 1 elem/lane)
    if (sgitg < C11_MXFP4_GROUPS) {
        const uint base  = sgitg * 32u;
        const float v    = float(c_kv_in[base + lane]);
        const float amax = simd_max(fabs(v));
        const uchar e8m0 = c11_e8m0_from_amax(amax);
        const float sc   = c11_mxfp4_e8m0_to_f32(uint(e8m0));
        const float inv  = (amax > 0.0f) ? (1.0f / sc) : 0.0f;

        // Pack pairs (2*j, 2*j+1) via threadgroup scratch
        s_codes[base + lane] = (amax > 0.0f) ? c11_nearest_e2m1(v * inv) : uchar(0u);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const ulong blk_off = ulong(p.write_slot) * ulong(C11_MXFP4_ROW_BYTES)
                            + ulong(sgitg) * ulong(A7_MXFP4_BLOCK_BYTES);
        if (lane == 0u) {
            c_kv_mx_bytes[blk_off] = e8m0;
        }
        if (lane < 16u) {
            const uchar lo = s_codes[base + lane * 2u];
            const uchar hi = s_codes[base + lane * 2u + 1u];
            c_kv_mx_bytes[blk_off + 1ul + ulong(lane)] = uchar(lo | (hi << 4u));
        }
    }
}

// =============================================================================
// Kernel 7: mla_latent_kv_append_q8g64_apple7
//   Quantizes 1 token's 512-dim c_KV -> 8 Q8G64Blocks & copies 64-dim FP16 k_pe.
//   Grid: (1, 1, 1), Threadgroup: (256, 1, 1) [8 groups x 32 threads].
// =============================================================================
kernel void mla_latent_kv_append_q8g64_apple7(
    device const half*  c_kv_in     [[buffer(0)]], // [512]
    device const half*  k_pe_in     [[buffer(1)]], // [64]
    device Q8G64Block*  c_kv_cache  [[buffer(2)]], // [max_T, 8]
    device half*        k_pe_cache  [[buffer(3)]], // [max_T, 64]
    constant MLALatentQuantParams& p [[buffer(4)]],
    uint  tid                       [[thread_index_in_threadgroup]],
    uint  sgitg                     [[simdgroup_index_in_threadgroup]],
    uint  lane                      [[thread_index_in_simdgroup]])
{
    if (tid < C11_DR) {
        k_pe_cache[ulong(p.write_slot) * ulong(C11_DR) + ulong(tid)] = k_pe_in[tid];
    }

    if (sgitg < C11_Q8_GROUPS) {
        const uint base = sgitg * 64u;
        const float v0 = float(c_kv_in[base + lane * 2u]);
        const float v1 = float(c_kv_in[base + lane * 2u + 1u]);

        const float g_max = simd_max(max(v0, v1));
        const float g_min = -simd_max(max(-v0, -v1));
        const float span  = g_max - g_min;
        const float sc    = (span > 0.0f) ? (span / 255.0f) : 0.0f;
        const float inv_s = (sc > 0.0f) ? (1.0f / sc) : 0.0f;

        const uchar q0 = uchar(clamp(rint((v0 - g_min) * inv_s), 0.0f, 255.0f));
        const uchar q1 = uchar(clamp(rint((v1 - g_min) * inv_s), 0.0f, 255.0f));

        device Q8G64Block& dst = c_kv_cache[ulong(p.write_slot) * ulong(C11_Q8_GROUPS) + ulong(sgitg)];
        if (lane == 0u) {
            dst.scale = half(sc);
            dst.bias  = half(g_min);
        }
        dst.qs[lane * 2u]      = q0;
        dst.qs[lane * 2u + 1u] = q1;
    }
}
