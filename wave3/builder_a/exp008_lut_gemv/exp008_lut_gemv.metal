// exp008_lut_gemv.metal
// =============================================================================
// PRE-REGISTRATION HEADER (Wave 3 "Sideways Search", Builder A - Algebraic)
// -----------------------------------------------------------------------------
// EXP-008 | family: lookup/LUT | bottleneck: decode
// Hypothesis (queue.tsv, verbatim):
//   "Serve 2-bit (and optionally ternary) Qwen3-8B weights with a table-lookup
//    GEMV whose bit-pattern tables sit in the 32 KB threadgroup memory (LUT-GEMM
//    / T-MAC style), so dequantization is replaced by lookups and the kernel
//    stays DRAM-bound at low bit-width; the decode win comes from fewer bytes,
//    not fewer FLOPs"
// Predicted: +5 tok/s decode (modeled 2-bit byte reduction gives +6.3, minus
//   ~1 tok/s for LUT lookup overhead and table traffic)
// Kill criteria (queue.tsv, verbatim):
//   "kill if < +2 tok/s decode at 4K, or if the LUT kernel's effective DRAM
//    bandwidth is < 80% of the MLX 4-bit GEMV bandwidth"
// Budget: 45min build / 10min run | source: arXiv 2206.09557, arXiv 2407.00088
//
// This kernel: T-MAC / LUT-GEMM 2-bit bitplane lookup GEMV.
//   q in {0,1,2,3}; w = scale * q + zero  (asymmetric, FP16 scale + FP16 zero
//   per 128 weights along K). Symmetric mode is the special case
//   zero = -2 * scale (w = scale * (q - 2)); a symmetric-only layout could drop
//   the zero -> 34 B / 128 = 2.125 bpw.
//   Bitplanes: b0 = q & 1 (LSB), b1 = (q >> 1) & 1 (MSB); q = b0 + 2*b1.
//   Packing per (row, 128-weight group): 16 B b0 + 16 B b1 = 32 B payload,
//   stored as nibbles: byte j holds nibble 2j in its low 4 bits and nibble
//   2j+1 in its high 4 bits; nibble n covers weights 4n..4n+3 of the group,
//   bit i of the nibble = bitplane bit of weight 4n+i.
//   32 B + 2 B scale + 2 B zero = 36 B / 128 weights = 2.25 bpw.
//   K is padded to a multiple of 128 with q = 0 (only DeepSeek-V2-Lite dense
//   down_proj K=10944 needs it -> 11008).
//   Activation LUT: for every 4 consecutive inputs, 16 entries
//     lut[g][e] = sum_{i=0..3} ((e >> i) & 1) * x[4g+i]   (half)
//   tile K_TILE = 1024 inputs = 256 nibble groups -> threadgroup half
//   lut[256][16] = 8192 bytes static threadgroup memory (+ 8 floats of group
//   sums = 32 B -> 8224 B total), <= 9.2 KB Apple7 3-threadgroups/core regime
//   and <= 32 KB Apple7 threadgroup memory.
//   Dot: sum_i q_i x_i = lut[g][nib_b0] + 2 * lut[g][nib_b1]
//   y_row = sum_groups scale_g * (sum q x) + zero_g * (sum x)_g
//   M_TILE = 8 rows per threadgroup = 8 simdgroups = 256 threads; each
//   simdgroup owns one row, lane l handles nibble l of every 128-weight group
//   (32 nibbles = 128 weights), simd_sum reduces the 32 lanes.
//
// Exact bytes/token (4K ctx, FP16 KV, embeddings + lm_head kept at 4.5 bpw):
//   Qwen3-8B: linears 6,945,767,424 * 2.25 / 8 = 1,953,497,088 B
//     + emb/lm_head 700,121,088 B + KV@4K 603,979,776 B = 3.2576 GB/token
//     vs MLX 4-bit ruler 5.211 GB/token. (symmetric 2.125 bpw: 3.1881 GB)
//   DeepSeek-V2-Lite 16B-A2.4B (active weights; router kept FP16; dense
//     down_proj K=10944 padded to 11008): linear bytes 636,342,272 (2.2710 bpw)
//     + emb/lm_head 235,929,600 B + MLA KV@4K 127,401,984 B = 0.9997 GB/token
//     vs 1.6242 GB at MLX 4-bit. Symmetric 2.125 bpw: 0.9647 GB/token.
// M1 tok/s: PENDING_M1 (no Apple M1 measurement has been made on this box).
// Status: PROTOTYPE_BUILT | CPU_REF_VERIFIED (Linux) | M1_RUN: PENDING_M1
// Target: Apple7 M1, 8-core GPU, 32 KB threadgroup memory, simdgroup width 32.
// =============================================================================
#include <metal_stdlib>
using namespace metal;

constant constexpr uint L008_K_TILE   = 1024u;
constant constexpr uint L008_GROUPS   = 256u;   // 4-input nibble groups per tile
constant constexpr uint L008_SG_PER_TG = 8u;
constant constexpr uint L008_THREADS  = 256u;   // 8 * 32

kernel void lut_gemv_2bit_tmac(device const uchar* b0     [[buffer(0)]],
                               device const uchar* b1     [[buffer(1)]],
                               device const half*  scales [[buffer(2)]],
                               device const half*  zeros  [[buffer(3)]],
                               device const half*  x      [[buffer(4)]],
                               device float*       y      [[buffer(5)]],
                               constant uint&      M      [[buffer(6)]],
                               constant uint&      K      [[buffer(7)]],
                               constant uint&      K_pad  [[buffer(8)]],
                               uint tg_id [[threadgroup_position_in_grid]],
                               uint lid   [[thread_index_in_threadgroup]],
                               uint sg_id [[simdgroup_index_in_threadgroup]],
                               uint lane  [[thread_index_in_simdgroup]]) {
    const uint row   = tg_id * L008_SG_PER_TG + sg_id;
    const uint nqg   = K_pad / 128u;               // 128-weight groups per row
    const uint ntiles = (K + L008_K_TILE - 1u) / L008_K_TILE;
    float acc = 0.0f;
    // Static threadgroup allocations: 256*16*2 = 8192 B + 8*4 = 32 B = 8224 B.
    threadgroup half  lut[L008_GROUPS * 16u];   // lut[g*16 + e]
    threadgroup float gsum[8];

    for (uint t = 0u; t < ntiles; ++t) {
        const uint k_base = t * L008_K_TILE;
        const uint k_len  = min(L008_K_TILE, K - k_base);   // valid inputs in tile
        const uint ng     = k_len / 4u;                    // valid nibble groups
        const uint nq_t   = k_len / 128u;                  // valid 128-weight groups

        // ---- cooperative LUT build: 256 * 16 = 4096 entries, 256 threads ----
        for (uint idx = lid; idx < L008_GROUPS * 16u; idx += L008_THREADS) {
            const uint g = idx >> 4;
            const uint e = idx & 15u;
            half s = 0.0h;
            if (g < ng) {
                const uint kb = k_base + g * 4u;
                s += half(e & 1u)        * x[kb + 0u];
                s += half((e >> 1) & 1u) * x[kb + 1u];
                s += half((e >> 2) & 1u) * x[kb + 2u];
                s += half((e >> 3) & 1u) * x[kb + 3u];
            }
            lut[idx] = s;
        }
        // ---- group sums of activations (for the zero point) ----
        if (lid < 8u) {
            float gs = 0.0f;
            if (lid < nq_t) {
                const uint kb = k_base + lid * 128u;
                for (uint i = 0u; i < 128u; ++i) gs += float(x[kb + i]);
            }
            gsum[lid] = gs;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // ---- row work: lane l -> nibble l of each 128-weight group ----
        if (row < M) {
            for (uint q = 0u; q < nq_t; ++q) {
                const uint gq  = t * 8u + q;                  // global 128-group index
                const ulong gi = (ulong)row * (ulong)nqg + (ulong)gq;
                const uint byte = lane >> 1;
                const uint sh   = (lane & 1u) * 4u;
                const uint n0 = (uint(b0[gi * 16ul + (ulong)byte]) >> sh) & 15u;
                const uint n1 = (uint(b1[gi * 16ul + (ulong)byte]) >> sh) & 15u;
                const uint lg = q * 32u + lane;               // nibble group in tile
                float p = float(lut[lg * 16u + n0]) + 2.0f * float(lut[lg * 16u + n1]);
                p = simd_sum(p);
                if (lane == 0u) {
                    acc += float(scales[gi]) * p + float(zeros[gi]) * gsum[q];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);  // before LUT overwrite
    }
    if (row < M && lane == 0u) y[row] = acc;
}

// FP16 GEMV baseline with the same launch geometry, for the in-run effective
// DRAM bandwidth comparison required by the EXP-008 kill criterion.
kernel void gemv_f16_baseline(device const half* W [[buffer(0)]],
                              device const half* x [[buffer(1)]],
                              device float*      y [[buffer(2)]],
                              constant uint&     M [[buffer(3)]],
                              constant uint&     K [[buffer(4)]],
                              uint tg_id [[threadgroup_position_in_grid]],
                              uint sg_id [[simdgroup_index_in_threadgroup]],
                              uint lane  [[thread_index_in_simdgroup]]) {
    const uint row = tg_id * L008_SG_PER_TG + sg_id;
    if (row >= M) return;
    device const half* wrow = W + (ulong)row * (ulong)K;
    float acc = 0.0f;
    for (uint k = lane; k < K; k += 32u) acc += float(wrow[k]) * float(x[k]);
    acc = simd_sum(acc);
    if (lane == 0u) y[row] = acc;
}
