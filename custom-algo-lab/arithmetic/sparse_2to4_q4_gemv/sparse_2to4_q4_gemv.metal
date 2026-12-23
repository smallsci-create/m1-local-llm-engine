// =============================================================================
// sparse_2to4_q4_gemv.metal -- Custom 2:4 Structured Sparse Q4G64 GEMV, Apple7 (M1)
// Wave 5 Module A2, AL-2 Priority #2.   origin = CUSTOM ; mechanism_novel = YES
// Target: metal2.4 / Apple7 M1 only (no simdgroup matrix, no M3+/M5 features).
//
// WHY IT CAN BE FASTER: M1 has no hardware 2:4 sparse tensor cores, so the only
// lever is memory traffic. Decode GEMV is bandwidth-bound; the 28-byte block
// stores 3.50 bits per ORIGINAL weight vs 4.50 for dense MLX Q4G64 (36 B),
// i.e. 22.22% fewer weight bytes per decoder linear.
//
// BLOCK (28 B, see sparse_2to4_q4.h): [half scale][half bias][idx 8 B][qs 16 B]
//   * idx: 16 groups-of-4 x 4 bits; nibble = idx0 | (idx1 << 2), idx0 < idx1.
//   * qs[g] = both kept Q4 values of group g (low nibble = value at idx0).
//
// FACTORED FMA (per 64-weight group, MLX affine w = scale*q + bias on KEPT only):
//   sum_kept (scale*q + bias) * x = scale * sum_kept(q*x) + bias * sum_kept(x)
//   -> accumulate acc_q, acc_x over 16 groups, then ONE fma pair per group.
//
// GATHER: branchless. idx0 = meta & 3, idx1 = (meta >> 2) & 3; the 4 activations
//   of the group are read as one float4 from threadgroup memory and the kept two
//   are picked with a 2-level select tree (no data-dependent branch/divergence).
//
// THREADGROUP MEMORY BUDGET (Apple7 limit 32 KB):
//   M=1 kernel : S24_TILE_FLOATS = 4096 floats = 16384 B (one x tile of 64 blocks)
//   Mb<=4 kernel: 4 x 4096 floats = 65536 B would exceed 32 KB, so the tile is
//   S24_TILE_FLOATS_MB = 1024 floats per batch row x 4 rows = 16384 B.
//   Both are 16 KB <= 32 KB (2 threadgroups/core possible on TG-mem alone).
//
// LAUNCH: threadgroup (32, 4, 1) = 4 simdgroups, 1 output row per simdgroup,
//   4 rows per threadgroup. grid = (ceil(M/4), 1, Mb).
// =============================================================================

#include <metal_stdlib>
using namespace metal;

constant constexpr uint S24_SG_PER_TG      = 4u;
constant constexpr uint S24_TG_THREADS     = 128u;
constant constexpr uint S24_TILE_BLOCKS    = 64u;    // 64 blocks * 64 weights = 4096 floats
constant constexpr uint S24_TILE_FLOATS    = 4096u;  // 16384 B
constant constexpr uint S24_TILE_BLOCKS_MB = 16u;    // 16 blocks * 64 = 1024 floats per row
constant constexpr uint S24_TILE_FLOATS_MB = 1024u;  // x 4 rows = 16384 B
constant constexpr uint S24_MAX_MB         = 4u;

struct Sparse2to4Q4G64Block {
    half  scale;
    half  bias;
    uchar idx[8];
    uchar qs[16];
};
static_assert(sizeof(Sparse2to4Q4G64Block) == 28, "28-byte block");

struct Sparse2to4GemvParams {
    uint M;    // output rows
    uint K;    // logical input dim (informational)
    uint Kp;   // padded input dim, multiple of 64 (x is zero padded to Kp)
    uint nb;   // Kp / 64 blocks per row
    uint Mb;   // batch rows 1..4
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

// Branchless pick of x[i], i in 0..3, from a 4-float tile.
inline float s24_sel4(float4 v, uint i) {
    const float lo = select(v.x, v.y, (i & 1u) != 0u);
    const float hi = select(v.z, v.w, (i & 1u) != 0u);
    return select(lo, hi, (i & 2u) != 0u);
}

// One 64-weight block contribution for one row, factored form.
// xs points at the 64 activations of this block inside threadgroup memory.
inline float s24_block_dot(device const Sparse2to4Q4G64Block& blk, threadgroup const float* xs) {
    float acc_q = 0.0f;
    float acc_x = 0.0f;
    #pragma unroll 4
    for (uint g = 0u; g < 16u; ++g) {
        const uint meta = (uint(blk.idx[g >> 1]) >> ((g & 1u) * 4u)) & 0x0Fu;
        const uint i0 = meta & 3u;
        const uint i1 = (meta >> 2) & 3u;
        const float4 xv = float4(xs[g * 4u], xs[g * 4u + 1u], xs[g * 4u + 2u], xs[g * 4u + 3u]);
        const float xa = s24_sel4(xv, i0);
        const float xb = s24_sel4(xv, i1);
        const uint qb = uint(blk.qs[g]);
        acc_q = fma(float(qb & 0x0Fu), xa, acc_q);
        acc_q = fma(float(qb >> 4), xb, acc_q);
        acc_x += xa + xb;
    }
    const float s = float(blk.scale);
    const float z = float(blk.bias);
    return fma(s, acc_q, z * acc_x);
}

// ----------------------------------------------------------------------------- 
// Kernel 1 (primary decode, M = 1): y[M] = W_sparse[M, K] * x[K]
//   buffers: 0 W (Sparse2to4Q4G64Block[M*nb]), 1 x (half[Kp]), 2 y (float[M]), 3 params
// -----------------------------------------------------------------------------
kernel void sparse_2to4_q4_gemv_f16(
    device const Sparse2to4Q4G64Block* W      [[buffer(0)]],
    device const half*                 x      [[buffer(1)]],
    device       float*                y      [[buffer(2)]],
    constant     Sparse2to4GemvParams& p      [[buffer(3)]],
    uint tg_id  [[threadgroup_position_in_grid]],
    uint sg_id  [[simdgroup_index_in_threadgroup]],
    uint lane   [[thread_index_in_simdgroup]],
    uint tid    [[thread_index_in_threadgroup]]
) {
    threadgroup float xs[S24_TILE_FLOATS];   // 16384 B

    const uint row = tg_id * S24_SG_PER_TG + sg_id;
    const bool row_valid = row < p.M;
    // clamp tail rows onto row 0 so loads stay in bounds and control flow stays uniform
    device const Sparse2to4Q4G64Block* row_ptr = W + (ulong)(row_valid ? row : 0u) * (ulong)p.nb;

    float acc = 0.0f;
    for (uint b0 = 0u; b0 < p.nb; b0 += S24_TILE_BLOCKS) {
        const uint nblk = min(S24_TILE_BLOCKS, p.nb - b0);
        const uint nflt = nblk * 64u;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < nflt; i += S24_TG_THREADS) {
            xs[i] = float(x[b0 * 64u + i]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // lane l owns blocks b0 + l, b0 + l + 32 : adjacent lanes -> adjacent 28-B blocks
        for (uint j = lane; j < nblk; j += 32u) {
            acc += s24_block_dot(row_ptr[b0 + j], xs + j * 64u);
        }
    }
    acc = simd_sum(acc);
    if (row_valid && lane == 0u) {
        y[row] = acc;
    }
}

// ----------------------------------------------------------------------------- 
// Kernel 2 (optional small batch Mb = 1..4): Y[Mb, M] = X[Mb, K] * W^T
//   buffers: 0 W, 1 X (half[Mb*Kp]), 2 Y (float[Mb*M]), 3 params
//   grid.z selects the batch row. Weights are re-read per batch row (no weight
//   reuse across rows in this prototype); correctness path, not a tuned GEMM.
// -----------------------------------------------------------------------------
kernel void sparse_2to4_q4_gemm_mb4_f16(
    device const Sparse2to4Q4G64Block* W      [[buffer(0)]],
    device const half*                 X      [[buffer(1)]],
    device       float*                Y      [[buffer(2)]],
    constant     Sparse2to4GemvParams& p      [[buffer(3)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint sg_id  [[simdgroup_index_in_threadgroup]],
    uint lane   [[thread_index_in_simdgroup]]
) {
    threadgroup float xs[S24_MAX_MB * S24_TILE_FLOATS_MB];   // 4 * 1024 floats = 16384 B

    const uint mb = tg_id.z;
    if (mb >= p.Mb) return;   // uniform per threadgroup; before any barrier
    device const half* x = X + (ulong)mb * (ulong)p.Kp;

    const uint row = tg_id.x * S24_SG_PER_TG + sg_id;
    const bool row_valid = row < p.M;
    device const Sparse2to4Q4G64Block* row_ptr = W + (ulong)(row_valid ? row : 0u) * (ulong)p.nb;
    // Each simdgroup keeps its tile row in its own 1024-float slice (same data, no cross-SG reuse needed).
    threadgroup float* my_xs = xs + sg_id * S24_TILE_FLOATS_MB;

    float acc = 0.0f;
    for (uint b0 = 0u; b0 < p.nb; b0 += S24_TILE_BLOCKS_MB) {
        const uint nblk = min(S24_TILE_BLOCKS_MB, p.nb - b0);
        const uint nflt = nblk * 64u;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // every thread fills its own simdgroup's slice
        for (uint i = lane; i < nflt; i += 32u) {
            my_xs[i] = float(x[b0 * 64u + i]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint j = lane; j < nblk; j += 32u) {
            acc += s24_block_dot(row_ptr[b0 + j], my_xs + j * 64u);
        }
    }
    acc = simd_sum(acc);
    if (row_valid && lane == 0u) {
        Y[(ulong)mb * (ulong)p.M + (ulong)row] = acc;
    }
}
