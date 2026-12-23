// exp010_ternary_gemv.metal
// =============================================================================
// PRE-REGISTRATION HEADER (Wave 3 "Sideways Search", Builder A - Algebraic)
// -----------------------------------------------------------------------------
// EXP-010 | family: bit-level | bottleneck: decode
// Hypothesis (queue.tsv, verbatim):
//   "Bit-plane / ternary packing: store Qwen3-8B linear weights as 1.58-bit
//    ternary bitplanes (BitNet b1.58 layout, ~1.75 bpw effective) decoded
//    in-register; embeddings/lm_head stay 4-bit. Bytes/token ~2.82 GB.
//    Post-training ternarization of a non-ternary model is the main quality risk"
// Predicted: +8.9 tok/s decode if quality holds (modeled 19.5 vs 10.6 tok/s);
//   expected to be quality-killed unless a ternary-trained checkpoint is used.
// Kill criteria (queue.tsv, verbatim):
//   "kill if < +3 tok/s decode at 4K, or if dPPL > +3% vs 4-bit baseline
//    (quality kill takes precedence)"
// Budget: 45min build / 10min run | source: arXiv 2502.11880, microsoft/BitNet
//
// This kernel: y = W x, W ternary {-1,0,+1} with one FP16 absmean scale per
// group of 160 weights along K. Encoding: 5 trits per byte, base-3,
//   byte = d0 + 3 d1 + 9 d2 + 27 d3 + 81 d4,  d_i = t_i + 1 in {0,1,2},
//   byte in 0..242.  160 weights = 32 bytes = 8 uint32 per group.
// Group layout (separate arrays, both 32-byte aligned per group):
//   packed[row][g*32 + b]  : byte b of group g (b = 0..31)
//   scales[row][g]        : FP16 scale of group g
//   K is padded to K_pad = ceil(K/160)*160 with zero trits (and x padded with 0).
// Decode is branchless: trit = (int)(digit) - 1, digit extracted by /3 and -3*q.
// Each simdgroup (32 lanes) owns one output row; lane l reads byte l of every
// group (coalesced 32-byte group reads), decodes 5 trits, dots with 5 x values,
// scales, accumulates in FP32; simd_sum reduces across the 32 lanes.
// Threadgroup memory: none (0 bytes static TG memory).
//
// Bytes per 160 weights: 32 (payload) + 2 (FP16 scale) = 34 B -> 1.700 bpw.
// Exact bytes/token (4K ctx, FP16 KV, embeddings + lm_head kept at 4.5 bpw,
// linear weights stored with K padded to a multiple of 160):
//   Qwen3-8B: linears 6,945,767,424 weights; padded stored 7,030,702,080 weights
//     ternary linear bytes = 7,030,702,080 * 34 / 160 = 1,494,024,192 B
//     emb+lm_head 1,244,659,712 * 4.5/8 = 700,121,088 B ; KV@4K = 603,979,776 B
//     total = 2.7981 GB/token  (queue estimate at flat 1.75 bpw: 2.823 GB)
//     vs MLX 4-bit ruler 5.211 GB/token.
//   DeepSeek-V2-Lite 16B-A2.4B (active weights, 6 of 64 routed experts + 2 shared):
//     active linear weights read 2,241,593,344 (router kept FP16); linear bytes
//     493,554,304 (1.7614 bpw on read weights) + emb/lm_head 235,929,600 B
//     + MLA KV@4K 127,401,984 B = 0.8569 GB/token vs 1.6242 GB at MLX 4-bit.
// M1 tok/s: PENDING_M1 (no Apple M1 measurement has been made on this box).
// Status: PROTOTYPE_BUILT | CPU_REF_VERIFIED (Linux) | M1_RUN: PENDING_M1
// Target: Apple7 M1, 8-core GPU, 32 KB threadgroup memory, simdgroup width 32,
//   68.25 GB/s spec unified-memory bandwidth.
// =============================================================================
#include <metal_stdlib>
using namespace metal;

#define T010_SG_PER_TG 8u

// Branchless base-3 decode of one packed byte into 5 trits in {-1, 0, +1}.
inline void t010_decode5(uint b, thread int* t) {
    uint q;
    q = b / 3u; t[0] = int(b - 3u * q) - 1; b = q;
    q = b / 3u; t[1] = int(b - 3u * q) - 1; b = q;
    q = b / 3u; t[2] = int(b - 3u * q) - 1; b = q;
    q = b / 3u; t[3] = int(b - 3u * q) - 1; b = q;
    t[4] = int(b) - 1;
}

kernel void ternary_gemv_q1_58(device const uchar*  packed [[buffer(0)]],
                               device const half*   scales [[buffer(1)]],
                               device const half*   x      [[buffer(2)]],
                               device float*        y      [[buffer(3)]],
                               constant uint&       M      [[buffer(4)]],
                               constant uint&       K_pad  [[buffer(5)]],
                               uint tg_id   [[threadgroup_position_in_grid]],
                               uint sg_id   [[simdgroup_index_in_threadgroup]],
                               uint lane    [[thread_index_in_simdgroup]]) {
    const uint row = tg_id * T010_SG_PER_TG + sg_id;
    if (row >= M) return;  // uniform across the simdgroup (row depends on sg_id)

    const uint groups    = K_pad / 160u;
    const uint row_bytes = K_pad / 5u;          // 32 * groups
    device const uchar* prow = packed + (ulong)row * (ulong)row_bytes;
    device const half*  srow = scales + (ulong)row * (ulong)groups;

    float acc = 0.0f;
    for (uint g = 0u; g < groups; ++g) {
        const uint b = uint(prow[g * 32u + lane]);   // lane l -> byte l of the group
        int t[5];
        t010_decode5(b, t);
        const uint k0 = g * 160u + lane * 5u;
        float p = 0.0f;
        p += float(t[0]) * float(x[k0 + 0u]);
        p += float(t[1]) * float(x[k0 + 1u]);
        p += float(t[2]) * float(x[k0 + 2u]);
        p += float(t[3]) * float(x[k0 + 3u]);
        p += float(t[4]) * float(x[k0 + 4u]);
        acc += p * float(srow[g]);
    }
    acc = simd_sum(acc);
    if (lane == 0u) y[row] = acc;
}

// Reference-style FP16 GEMV baseline (same launch geometry) for an in-run
// bandwidth-efficiency comparison on the M1 (bytes = 2 * M * K).
kernel void gemv_f16_baseline(device const half*  W [[buffer(0)]],
                              device const half*  x [[buffer(1)]],
                              device float*       y [[buffer(2)]],
                              constant uint&      M [[buffer(3)]],
                              constant uint&      K [[buffer(4)]],
                              uint tg_id [[threadgroup_position_in_grid]],
                              uint sg_id [[simdgroup_index_in_threadgroup]],
                              uint lane  [[thread_index_in_simdgroup]]) {
    const uint row = tg_id * T010_SG_PER_TG + sg_id;
    if (row >= M) return;
    device const half* wrow = W + (ulong)row * (ulong)K;
    float acc = 0.0f;
    for (uint k = lane; k < K; k += 32u) acc += float(wrow[k]) * float(x[k]);
    acc = simd_sum(acc);
    if (lane == 0u) y[row] = acc;
}
