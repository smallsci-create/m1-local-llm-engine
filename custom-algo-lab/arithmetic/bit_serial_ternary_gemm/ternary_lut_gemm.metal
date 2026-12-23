// ternary_lut_gemm.metal
// =============================================================================
// Custom Multi-Token (M >= 3) Packed-Ternary Symmetric Split-(3+2) LUT GEMM
// Target: Apple7 M1 (Metal 2.4, <= 32 KB threadgroup memory, <= 16 KB for 2x occ)
// Strictly NO M3+/M5 features (no FP8/BF16, no Metal 3.1+ dynamic caching,
// no simdgroup_matrix padding waste).
// Provenance: origin = CUSTOM | mechanism_novel = YES
// =============================================================================
// Solves MLX #3852 2-bit/ternary M >= 3 cliff:
//   - Path A (M = 1, 2): register-only branchless GEMV, 0 B TG memory.
//   - Path B (M >= 3):   Split-(3+2) sign-symmetric LUT in TG memory:
//       * Weight format: 5 trits/byte base-3, group_size = 160, 1 FP16 scale
//         -> 34 B / 160 weights = 1.70 bpw stored (<= 1.74 DS, <= 1.72 Qwen).
//       * Division-free split: b_hi = (b * 57u) >> 9 (exact floor(b/9) for 0..242),
//         b_lo = b - b_hi * 9u.
//       * Sign-symmetry cuts 27+9=36 entries to 14+5=19 halfs (+3 pad = 22 halfs
//         = 44 B = 11 banks per chunk; gcd(11, 32) = 1 -> zero stride bank conflicts).
//       * Sub-tile BK_SUB = 80 (16 chunks; 2 sub-tiles per 160-weight group):
//         TG memory = BM_CAP * 16 * 44 B = BM_CAP * 704 B:
//           M=3..4  (BM_CAP=4):   2,816 B ( 2.75 KB)
//           M=5..8  (BM_CAP=8):   5,632 B ( 5.50 KB)
//           M=9..16 (BM_CAP=16): 11,264 B (11.00 KB) << 32,768 B Apple7 limit!
//       * Each weight byte is read & decoded ONCE per K-tile and reused across
//         all BM tokens in the tile; BN = 16 rows per TG (8 simdgroups x 2 rows).
// =============================================================================

#include <metal_stdlib>
using namespace metal;

struct TernaryGemmParams {
    uint M;          // number of tokens
    uint N;          // output features (rows of W)
    uint K;          // input features (unpadded cols of W)
    uint K_pad;      // ceil(K / 160) * 160
    uint num_groups; // K_pad / 160
    uint reserved;   // 0
};

constexpr constant uint TLUT_GROUP_SIZE = 160u;
constexpr constant uint TLUT_BK_SUB = 80u;
constexpr constant uint TLUT_CHUNKS_PER_SUB = 16u;
constexpr constant uint TLUT_LUT3_ENTRIES = 14u;
constexpr constant uint TLUT_CHUNK_HALF_STRIDE = 22u; // 14 + 5 + 3 pad = 44 B (11 banks)

// -----------------------------------------------------------------------------
// Path A: M = 1, 2 Register-Only Branchless Ternary GEMV (0 B TG memory)
// Grid:  (ceil(N / 8), 1, 1)
// Block: (256, 1, 1) = 8 simdgroups x 32 lanes (1 simdgroup per output row)
// -----------------------------------------------------------------------------
kernel void ternary_gemv_m1m2(
    device const half*              X        [[buffer(0)]],
    device const uchar*             W_packed [[buffer(1)]],
    device const half*              W_scales [[buffer(2)]],
    device float*                   Y        [[buffer(3)]],
    constant TernaryGemmParams&     p        [[buffer(4)]],
    uint                            tgid     [[threadgroup_position_in_grid]],
    uint                            sg       [[simdgroup_index_in_threadgroup]],
    uint                            lane     [[thread_index_in_simdgroup]])
{
    uint row = tgid * 8u + sg;
    if (row >= p.N) return;

    uint ng = p.num_groups;
    device const uchar* w_row = W_packed + (ulong)row * (ulong)ng * 32ul;
    device const half*  s_row = W_scales + (ulong)row * (ulong)ng;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    bool has_m1 = (p.M >= 2u);

    for (uint g = 0u; g < ng; ++g) {
        uint v = (uint)w_row[g * 32u + lane];
        float scale = float(s_row[g]);

        // Division-free base-3 decode: (v * 171u) >> 9 == v / 3 for v in 0..242
        uint q0 = (v * 171u) >> 9; int t0 = (int)(v - q0 * 3u) - 1; v = q0;
        uint q1 = (v * 171u) >> 9; int t1 = (int)(v - q1 * 3u) - 1; v = q1;
        uint q2 = (v * 171u) >> 9; int t2 = (int)(v - q2 * 3u) - 1; v = q2;
        uint q3 = (v * 171u) >> 9; int t3 = (int)(v - q3 * 3u) - 1; v = q3;
        int  t4 = (int)v - 1;

        uint k0 = g * TLUT_GROUP_SIZE + lane * 5u;

        // Token 0
        float g0 = 0.0f;
        if (k0 + 4u < p.K) {
            g0 = float(t0) * float(X[k0 + 0u])
               + float(t1) * float(X[k0 + 1u])
               + float(t2) * float(X[k0 + 2u])
               + float(t3) * float(X[k0 + 3u])
               + float(t4) * float(X[k0 + 4u]);
        } else {
            if (k0 + 0u < p.K) g0 += float(t0) * float(X[k0 + 0u]);
            if (k0 + 1u < p.K) g0 += float(t1) * float(X[k0 + 1u]);
            if (k0 + 2u < p.K) g0 += float(t2) * float(X[k0 + 2u]);
            if (k0 + 3u < p.K) g0 += float(t3) * float(X[k0 + 3u]);
        }
        acc0 = fma(g0, scale, acc0);

        // Token 1 (reuses decoded trits t0..t4 and scale!)
        if (has_m1) {
            device const half* X1 = X + (ulong)p.K;
            float g1 = 0.0f;
            if (k0 + 4u < p.K) {
                g1 = float(t0) * float(X1[k0 + 0u])
                   + float(t1) * float(X1[k0 + 1u])
                   + float(t2) * float(X1[k0 + 2u])
                   + float(t3) * float(X1[k0 + 3u])
                   + float(t4) * float(X1[k0 + 4u]);
            } else {
                if (k0 + 0u < p.K) g1 += float(t0) * float(X1[k0 + 0u]);
                if (k0 + 1u < p.K) g1 += float(t1) * float(X1[k0 + 1u]);
                if (k0 + 2u < p.K) g1 += float(t2) * float(X1[k0 + 2u]);
                if (k0 + 3u < p.K) g1 += float(t3) * float(X1[k0 + 3u]);
            }
            acc1 = fma(g1, scale, acc1);
        }
    }

    acc0 = simd_sum(acc0);
    if (has_m1) acc1 = simd_sum(acc1);

    if (lane == 0u) {
        Y[row] = acc0;
        if (has_m1) Y[(ulong)p.N + (ulong)row] = acc1;
    }
}

// -----------------------------------------------------------------------------
// Helper: Cooperative build of one (token, chunk) symmetric Split-(3+2) LUT
// -----------------------------------------------------------------------------
inline void tlut_build_entry(
    threadgroup half* dst,
    device const half* x_tok,
    uint k_base,
    uint K)
{
    float x0 = (k_base + 0u < K) ? float(x_tok[k_base + 0u]) : 0.0f;
    float x1 = (k_base + 1u < K) ? float(x_tok[k_base + 1u]) : 0.0f;
    float x2 = (k_base + 2u < K) ? float(x_tok[k_base + 2u]) : 0.0f;
    float x3 = (k_base + 3u < K) ? float(x_tok[k_base + 3u]) : 0.0f;
    float x4 = (k_base + 4u < K) ? float(x_tok[k_base + 4u]) : 0.0f;

    // 3-trit symmetric LUT (0..13) for (x2, x3, x4)
    float m2_m3 = -x2 - x3;
    float p2_m3 =  x2 - x3;
    float m2_p3 = -x2 + x3;
    float p2_p3 =  x2 + x3;

    dst[0]  = half(m2_m3 - x4);
    dst[1]  = half(-x3   - x4);
    dst[2]  = half(p2_m3 - x4);
    dst[3]  = half(-x2   - x4);
    dst[4]  = half(      - x4);
    dst[5]  = half( x2   - x4);
    dst[6]  = half(m2_p3 - x4);
    dst[7]  = half( x3   - x4);
    dst[8]  = half(p2_p3 - x4);
    dst[9]  = half(m2_m3);
    dst[10] = half(-x3);
    dst[11] = half(p2_m3);
    dst[12] = half(-x2);
    dst[13] = half(0.0f);

    // 2-trit symmetric LUT (0..4) for (x0, x1) at offset 14
    dst[14] = half(-x0 - x1);
    dst[15] = half(-x1);
    dst[16] = half( x0 - x1);
    dst[17] = half(-x0);
    dst[18] = half(0.0f);
}

// 16-lane half-simdgroup reduction (strictly stays within lanes 0..15 or 16..31)
inline float half_simd_sum(float v) {
    v += simd_shuffle_xor(v, 8u);
    v += simd_shuffle_xor(v, 4u);
    v += simd_shuffle_xor(v, 2u);
    v += simd_shuffle_xor(v, 1u);
    return v;
}

// -----------------------------------------------------------------------------
// Path B Core Macro/Template: Multi-Token Symmetric Split-(3+2) LUT GEMM
// Grid:  (ceil(N / 16), ceil(M / BM_CAP), 1)
// Block: (256, 1, 1) = 8 simdgroups x 32 lanes (2 rows/simdgroup, 16 lanes/row)
// -----------------------------------------------------------------------------
template <uint BM_CAP>
inline void tlut_gemm_impl(
    device const half*              X,
    device const uchar*             W_packed,
    device const half*              W_scales,
    device float*                   Y,
    constant TernaryGemmParams&     p,
    threadgroup half*               tg_lut,
    uint2                           tgid,
    uint                            tid,
    uint                            sg,
    uint                            lane)
{
    uint m_slab = tgid.y * BM_CAP;
    if (m_slab >= p.M) return;
    uint bm = min(BM_CAP, p.M - m_slab);

    uint half_sg = lane >> 4;   // 0 or 1
    uint chunk   = lane & 15u;  // 0..15 (maps 1:1 to 16 chunks of 5 trits = 80 weights)
    uint row     = tgid.x * 16u + sg * 2u + half_sg;
    bool row_ok  = (row < p.N);

    uint ng = p.num_groups;
    device const uchar* w_row = row_ok ? (W_packed + (ulong)row * (ulong)ng * 32ul) : W_packed;
    device const half*  s_row = row_ok ? (W_scales + (ulong)row * (ulong)ng) : W_scales;

    float tot_acc[BM_CAP];
    for (uint m = 0u; m < BM_CAP; ++m) tot_acc[m] = 0.0f;

    uint total_lut_tasks = bm * TLUT_CHUNKS_PER_SUB; // <= 16 * 16 = 256 threads!

    for (uint g = 0u; g < ng; ++g) {
        float grp_acc[BM_CAP];
        for (uint m = 0u; m < BM_CAP; ++m) grp_acc[m] = 0.0f;

        // 2 sub-tiles of 80 weights per 160-weight group
        for (uint sub = 0u; sub < 2u; ++sub) {
            // Phase 1: Cooperative LUT build (each of 256 threads builds <= 1 entry set)
            if (tid < total_lut_tasks) {
                uint m_idx = tid >> 4;
                uint c_idx = tid & 15u;
                uint k_base = g * TLUT_GROUP_SIZE + sub * TLUT_BK_SUB + c_idx * 5u;
                device const half* x_tok = X + (ulong)(m_slab + m_idx) * (ulong)p.K;
                threadgroup half* dst = tg_lut + (m_idx * TLUT_CHUNKS_PER_SUB + c_idx) * TLUT_CHUNK_HALF_STRIDE;
                tlut_build_entry(dst, x_tok, k_base, p.K);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Phase 2: Load & decode weight byte ONCE, reuse across all bm tokens!
            if (row_ok) {
                uint b = (uint)w_row[g * 32u + sub * 16u + chunk];
                uint b_hi = (b * 57u) >> 9; // exact floor(b / 9) for b in 0..242
                uint b_lo = b - b_hi * 9u;

                float s3 = (b_hi > 13u) ? -1.0f : 1.0f;
                uint  u3 = (b_hi > 13u) ? (26u - b_hi) : b_hi;
                float s2 = (b_lo > 4u)  ? -1.0f : 1.0f;
                uint  u2 = (b_lo > 4u)  ? (8u  - b_lo) : b_lo;

                uint chunk_off = chunk * TLUT_CHUNK_HALF_STRIDE;
                for (uint m = 0u; m < bm; ++m) {
                    threadgroup const half* src = tg_lut + m * (TLUT_CHUNKS_PER_SUB * TLUT_CHUNK_HALF_STRIDE) + chunk_off;
                    float v = s3 * float(src[u3]) + s2 * float(src[TLUT_LUT3_ENTRIES + u2]);
                    grp_acc[m] += v;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // Scale ONCE per 160-weight group
        if (row_ok) {
            float scale = float(s_row[g]);
            for (uint m = 0u; m < bm; ++m) {
                tot_acc[m] = fma(grp_acc[m], scale, tot_acc[m]);
            }
        }
    }

    // Half-simdgroup reduction across 16 chunks
    if (row_ok) {
        for (uint m = 0u; m < bm; ++m) {
            float sum = half_simd_sum(tot_acc[m]);
            if (chunk == 0u) {
                Y[(ulong)(m_slab + m) * (ulong)p.N + (ulong)row] = sum;
            }
        }
    }
}

// Specialization 1: M = 3..4 (static TG = 2,816 B = 2.75 KB)
kernel void ternary_lut_gemm_m4(
    device const half*              X        [[buffer(0)]],
    device const uchar*             W_packed [[buffer(1)]],
    device const half*              W_scales [[buffer(2)]],
    device float*                   Y        [[buffer(3)]],
    constant TernaryGemmParams&     p        [[buffer(4)]],
    uint2                           tgid     [[threadgroup_position_in_grid]],
    uint                            tid      [[thread_index_in_threadgroup]],
    uint                            sg       [[simdgroup_index_in_threadgroup]],
    uint                            lane     [[thread_index_in_simdgroup]])
{
    threadgroup half tg_lut[4u * TLUT_CHUNKS_PER_SUB * TLUT_CHUNK_HALF_STRIDE];
    tlut_gemm_impl<4u>(X, W_packed, W_scales, Y, p, tg_lut, tgid, tid, sg, lane);
}

// Specialization 2: M = 5..8 (static TG = 5,632 B = 5.50 KB)
kernel void ternary_lut_gemm_m8(
    device const half*              X        [[buffer(0)]],
    device const uchar*             W_packed [[buffer(1)]],
    device const half*              W_scales [[buffer(2)]],
    device float*                   Y        [[buffer(3)]],
    constant TernaryGemmParams&     p        [[buffer(4)]],
    uint2                           tgid     [[threadgroup_position_in_grid]],
    uint                            tid      [[thread_index_in_threadgroup]],
    uint                            sg       [[simdgroup_index_in_threadgroup]],
    uint                            lane     [[thread_index_in_simdgroup]])
{
    threadgroup half tg_lut[8u * TLUT_CHUNKS_PER_SUB * TLUT_CHUNK_HALF_STRIDE];
    tlut_gemm_impl<8u>(X, W_packed, W_scales, Y, p, tg_lut, tgid, tid, sg, lane);
}

// Specialization 3: M >= 9, tiled in M-slabs of 16 (static TG = 11,264 B = 11.00 KB)
kernel void ternary_lut_gemm_m16(
    device const half*              X        [[buffer(0)]],
    device const uchar*             W_packed [[buffer(1)]],
    device const half*              W_scales [[buffer(2)]],
    device float*                   Y        [[buffer(3)]],
    constant TernaryGemmParams&     p        [[buffer(4)]],
    uint2                           tgid     [[threadgroup_position_in_grid]],
    uint                            tid      [[thread_index_in_threadgroup]],
    uint                            sg       [[simdgroup_index_in_threadgroup]],
    uint                            lane     [[thread_index_in_simdgroup]])
{
    threadgroup half tg_lut[16u * TLUT_CHUNKS_PER_SUB * TLUT_CHUNK_HALF_STRIDE];
    tlut_gemm_impl<16u>(X, W_packed, W_scales, Y, p, tg_lut, tgid, tid, sg, lane);
}
