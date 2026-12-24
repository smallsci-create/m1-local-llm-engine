#ifndef APPLE7_Q4_TYPES_H
#define APPLE7_Q4_TYPES_H

// Shared C++17 (Host) & Metal Shading Language (MSL 2.4+/3.0, Apple7 M1) POD types.
// All structs are explicitly aligned to 4-byte boundaries with zero implicit padding.

#ifdef __METAL_VERSION__
#ifndef A7_METAL_SYNTAX_CHECK
#include <metal_stdlib>
#endif
using namespace metal;
#define A7_UINT32 uint
#define A7_UINT16 ushort
#define A7_UINT8  uchar
#define A7_INT8   char
#define A7_F16    half
#else
#include <cstdint>
#include <cstddef>
#define A7_UINT32 uint32_t
#define A7_UINT16 uint16_t
#define A7_UINT8  uint8_t
#define A7_INT8   int8_t
#define A7_F16    uint16_t
#endif

// Architectural & quantization constants for Apple7 (M1)
#define A7_SIMD_WIDTH          32u
#define A7_Q4_GROUP_SIZE       64u
#define A7_Q8_GROUP_SIZE       32u
#define A7_TERNARY_GROUP_SIZE  160u
#define A7_ATTN_MAX_SPLITS     32u
#define A7_MAX_HEAD_DIM        256u
#define A7_MLA_MAX_DC          512u
#define A7_MLA_MAX_DR          64u

// -----------------------------------------------------------------------------
// Q4G64Block: 36 bytes, 4-byte aligned, MLX-compatible group-64 affine Q4 format.
//   w[i] = float(q[i]) * float(scale) + float(bias),  q[i] in [0..15]
//   Symmetric Q4_0 is represented directly via bias = -8.0 * scale.
//   Nibble packing: low nibble (qs[j] & 0x0F) = element 2*j,
//                   high nibble (qs[j] >> 4)  = element 2*j + 1.
//   Effective bitrate: 36 * 8 / 64 = 4.50 bits/weight.
// -----------------------------------------------------------------------------
struct Q4G64Block {
    A7_F16   scale;
    A7_F16   bias;
    A7_UINT8 qs[32];
};

// -----------------------------------------------------------------------------
// Q8G32Block: 36 bytes, 4-byte aligned, symmetric per-32-element Q8 KV format.
//   v[i] = float(qs[i]) * float(scale),  qs[i] in [-127..127]
//   Explicit 2-byte pad ensures natural 4-byte alignment on Apple7 GPU so
//   device loads never cross unaligned 4-byte boundaries.
//   Memory footprint: 36 bytes / 32 elems = 1.125 B/elem (1.78x smaller than FP16).
// -----------------------------------------------------------------------------
struct Q8G32Block {
    A7_F16    scale;
    A7_UINT16 pad;
    A7_INT8   qs[32];
};

// -----------------------------------------------------------------------------
// TernaryBlock160: 36 bytes, 4-byte aligned, 1.58-bit packed ternary format.
//   Matches AL-2 (ternary_lut_gemm.h) base-3 packing: 5 trits/byte (0..242),
//   d_i = t_i + 1 in {0, 1, 2}, byte = d0 + 3*d1 + 9*d2 + 27*d3 + 81*d4.
//   160 weights = 32 B payload + 2 B FP16 scale + 2 B alignment pad = 36 B.
//   Effective bitrate: 36 * 8 / 160 = 1.80 bits/weight (2.5x smaller than Q4G64;
//   split-scale SoA layout is 34 B/group = 1.70 bits/weight).
// -----------------------------------------------------------------------------
struct TernaryBlock160 {
    A7_F16    scale;
    A7_UINT16 pad;
    A7_UINT8  qs[32];
};

// -----------------------------------------------------------------------------
// Mxfp4Block32: 17 bytes, 1-byte aligned (PACKED), OCP MXFP4 microscaling format.
//   OCP Microscaling Formats (MX) v1.0: block size 32, element format FP4 E2M1,
//   shared scale format E8M0. No affine bias / zero-point.
//     e8m0 : biased unsigned power-of-two exponent E.
//            scale = 2^(E - 127) for 1 <= E <= 254,
//            E == 0    -> scale = 2^-127 (FP32 subnormal 0x00400000),
//            E == 0xFF -> reserved / NaN (never emitted by the quantizer).
//     qs[16]: 32 packed E2M1 nibbles. low nibble (qs[i] & 0x0F) = element 2*i,
//                                    high nibble (qs[i] >> 4)  = element 2*i + 1.
//   E2M1 codes: 0x0 +0  0x1 +0.5  0x2 +1  0x3 +1.5  0x4 +2  0x5 +3  0x6 +4  0x7 +6
//               0x8 -0  0x9 -0.5  0xA -1  0xB -1.5  0xC -2  0xD -3  0xE -4  0xF -6
//   w[i] = e2m1(q[i]) * scale.   Zero block: e8m0 = 0, all nibbles 0.
//   Effective bitrate: 17 * 8 / 32 = 4.25 bits/weight (-5.56% vs Q4G64 4.50 bpw).
//
//   ALIGNMENT / Apple7 LOAD STRATEGY:
//   17 is odd, so block b starts at byte offset 17*b and row r starts at
//   17 * (K/32) * r, which is unaligned (odd address) whenever that product is
//   odd. Apple GPUs tolerate unaligned byte/short loads, but wide (32-bit+)
//   loads through a 1-byte-aligned struct pointer are not guaranteed and split
//   into extra transactions. Therefore the Metal kernels NEVER form a
//   "device const Mxfp4Block32*" pointer: weights are bound as
//   "device const uchar*" and e8m0 plus every qs[i] are read with scalar BYTE
//   loads at byte offset MXFP4_BLOCK_BYTE_OFFSET(block_idx).
//   Split-SoA option (optional, future bandwidth tuning): keep all E8M0 scales
//   in one byte array scales[n_blocks] and all packed nibbles in a second array
//   qs_soa[n_blocks * 16]. Each 16-byte nibble block is then 16-B aligned when
//   the base is, so it can be fetched with one aligned uchar16/uint4 load per
//   block (the scale is a separate byte load). Footprint stays exactly
//   17 B / 32 weights. The packed AoS layout below is the canonical format
//   used by this engine (byte-load strategy).
// -----------------------------------------------------------------------------
#pragma pack(push, 1)
struct Mxfp4Block32 {
    A7_UINT8 e8m0;
    A7_UINT8 qs[16];
};
#pragma pack(pop)

#define A7_MXFP4_GROUP_SIZE   32u
#define A7_MXFP4_BLOCK_BYTES  17u
// Byte offset of MXFP4 block block_idx (linear index over the packed AoS matrix).
#define MXFP4_BLOCK_BYTE_OFFSET(block_idx) ((block_idx) * 17u)

// -----------------------------------------------------------------------------
// Kernel Constant Parameter Structs
// -----------------------------------------------------------------------------
//
// Variable-K (Adaptive Top-K, Wave 5 Candidate #5):
//   The MoE kernels take a device buffer `device const uint* active_k_ptr`.
//   active_k = min(active_k_ptr[0], max_k) is evaluated on the GPU, so a GPU
//   router can write *active_k_ptr and the host can dispatch a fixed
//   grid_y = max_k with zero CPU sync. Slots k_slot >= active_k exit before any
//   expert_ids / weight / x loads. (A dynamic host grid grid_y = active_k is
//   equally valid: bind active_k_ptr = &max_k or any value >= grid_y.)
// -----------------------------------------------------------------------------

struct GemvParams {
    A7_UINT32 M;                  // Output rows (N_out)
    A7_UINT32 K;                  // Input dim (multiple of 64)
    A7_UINT32 num_blocks_per_row; // K / 64
    A7_UINT32 _pad;
};

struct MoeGemvParams {
    A7_UINT32 N;                  // Output rows per expert
    A7_UINT32 K;                  // Input dim (multiple of 64)
    A7_UINT32 num_blocks_per_row; // K / 64
    A7_UINT32 max_k;              // Dispatch ceiling: grid_y = max_k; 1 <= active_k <= max_k
    A7_UINT32 x_is_per_expert;    // 0: broadcast x[K]; 1: per-expert x[max_k, K]
    A7_UINT32 apply_weights;      // 0: raw output; 1: multiply by expert_weights[k]
    A7_UINT32 _pad0;
    A7_UINT32 _pad1;
};

struct TernaryGemvParams {
    A7_UINT32 M;                  // Output rows (N_out)
    A7_UINT32 K;                  // Input dim (unpadded; tail padded with 0 trits to K_pad)
    A7_UINT32 K_pad;              // ceil(K / 160) * 160
    A7_UINT32 num_blocks_per_row; // K_pad / 160
};

struct TernaryMoeGemvParams {
    A7_UINT32 N;                  // Output rows per expert
    A7_UINT32 K;                  // Input dim (unpadded; tail padded with 0 trits to K_pad)
    A7_UINT32 K_pad;              // ceil(K / 160) * 160
    A7_UINT32 num_blocks_per_row; // K_pad / 160
    A7_UINT32 max_k;              // Dispatch ceiling: grid_y = max_k; 1 <= active_k <= max_k
    A7_UINT32 x_is_per_expert;    // 0: broadcast x[K]; 1: per-expert x[max_k, K]
    A7_UINT32 apply_weights;      // 0: raw output; 1: multiply by expert_weights[k]
    A7_UINT32 _pad;
};

struct Mxfp4GemvParams {
    A7_UINT32 M;                  // Output rows (N_out)
    A7_UINT32 K;                  // Input dim (multiple of 32)
    A7_UINT32 num_blocks_per_row; // K / 32
    A7_UINT32 _pad;
};

struct Mxfp4MoeGemvParams {
    A7_UINT32 N;                  // Output rows per expert
    A7_UINT32 K;                  // Input dim (multiple of 32)
    A7_UINT32 num_blocks_per_row; // K / 32
    A7_UINT32 max_k;              // Dispatch ceiling: grid_y = max_k; 1 <= active_k <= max_k
    A7_UINT32 x_is_per_expert;    // 0: broadcast x[K]; 1: per-expert x[max_k, K]
    A7_UINT32 apply_weights;      // 0: raw output; 1: multiply by expert_weights[k]
    A7_UINT32 _pad0;
    A7_UINT32 _pad1;
};

struct RmsNormParams {
    A7_UINT32 dim;
    float     eps;
    A7_UINT32 has_residual;       // 1: x[i] += residual[i] before norm
    A7_UINT32 _pad;
};

struct SiluMulParams {
    A7_UINT32 n;
    A7_UINT32 _pad0;
    A7_UINT32 _pad1;
    A7_UINT32 _pad2;
};

struct MoeReduceParams {
    A7_UINT32 dim;
    A7_UINT32 max_k;              // Slot ceiling; active_k = min(*active_k_ptr, max_k)
    A7_UINT32 has_shared;         // 1: add shared_out[i]
    A7_UINT32 _pad;
};

struct RopeKvParams {
    A7_UINT32 n_heads;
    A7_UINT32 n_kv_heads;
    A7_UINT32 head_dim;           // Multiple of 32, <= 256
    A7_UINT32 pos;                // Current decode token position [0, max_seq_len)
    A7_UINT32 max_seq_len;        // KV cache stride in positions
    float     rope_theta;         // e.g. 10000.0f or 1000000.0f
    float     rope_scale;         // Position scale (1.0f for standard RoPE)
    A7_UINT32 _pad;
};

struct DecodeAttnParams {
    A7_UINT32 n_heads;
    A7_UINT32 n_kv_heads;
    A7_UINT32 head_dim;           // Multiple of 32, <= 256
    A7_UINT32 seq_len;            // Valid KV positions [0, seq_len)
    A7_UINT32 max_seq_len;        // KV cache stride in positions
    A7_UINT32 num_splits;         // Split-KV partitions (1..A7_ATTN_MAX_SPLITS)
    float     scale;              // 1.0f / sqrt(float(head_dim))
    A7_UINT32 _pad;
};

// -----------------------------------------------------------------------------
// MlaParams: Absorbed Latent MLA KV Attention (DeepSeek-V2-Lite, Wave 5 #9)
//   Compressed KV cache per token per layer = d_c (512) + d_r (64) = 576 elems.
//   W_UK layout: [n_heads, d_nope, d_c] row-major FP16
//   W_UV layout: [n_heads, d_v,    d_c] row-major FP16
// -----------------------------------------------------------------------------
struct MlaParams {
    A7_UINT32 n_heads;            // e.g. 16 (DeepSeek-V2-Lite)
    A7_UINT32 d_c;                // Compressed KV latent dim (multiple of 32, <= 512)
    A7_UINT32 d_r;                // Decoupled RoPE key dim (multiple of 32, <= 64)
    A7_UINT32 d_nope;             // Per-head non-RoPE dim (e.g. 128)
    A7_UINT32 d_v;                // Per-head V dim (e.g. 128)
    A7_UINT32 seq_len;            // Valid KV positions [0, seq_len)
    A7_UINT32 max_seq_len;        // KV cache stride in positions
    A7_UINT32 num_splits;         // Split-KV partitions (1..A7_ATTN_MAX_SPLITS)
    float     scale;              // Softmax scale, e.g. 1 / sqrt(d_nope + d_r)
    A7_UINT32 _pad0;
    A7_UINT32 _pad1;
    A7_UINT32 _pad2;
};


// -----------------------------------------------------------------------------
// Candidate #11: Q8G64Block (68 bytes, 4-byte aligned) & MLALatentQuantParams
//   Asymmetric affine per-64-element Q8 for 512-dim c_KV quality fallback.
//   v[i] = float(qs[i]) * float(scale) + float(bias), qs[i] in [0..255].
//   8 blocks x 68 B = 544 B + 128 B strict-FP16 k_pe = 672 B/layer/tok.
// -----------------------------------------------------------------------------
#define A7_Q8G64_GROUP_SIZE 64u

struct Q8G64Block {
    A7_F16   scale;
    A7_F16   bias;
    A7_UINT8 qs[64];
};

struct MLALatentQuantParams {
    A7_UINT32 seq_len;     // current valid cache length T
    A7_UINT32 num_splits;  // split-K partitions across T (1..A7_ATTN_MAX_SPLITS)
    float     scale;       // attention softmax scale (1/sqrt(d_nope+d_rope) or YaRN)
    A7_UINT32 write_slot;  // absolute target cache slot index for kv_append
};

// -----------------------------------------------------------------------------
// Candidate #10: Two-Stage LM Head (10a SVD Q4 + 10b EXP-010 Ternary) Params
//   All parameter structs are 16 bytes, 4-byte aligned, zero implicit padding.
// -----------------------------------------------------------------------------
struct LmHeadQ4Params {
    A7_UINT32 rows;
    A7_UINT32 cols;
    A7_UINT32 blocks_per_row;
    A7_UINT32 pad0;
};

struct LmHeadTernaryParams {
    A7_UINT32 rows;
    A7_UINT32 cols;
    A7_UINT32 k_pad;
    A7_UINT32 groups_per_row;
};

struct LmHeadStage2Params {
    A7_UINT32 shortlist_m;
    A7_UINT32 cols;
    A7_UINT32 blocks_per_row;
    A7_UINT32 pad0;
};

struct LmHeadTopKTileParams {
    A7_UINT32 vocab_size;
    A7_UINT32 tile_k;
    A7_UINT32 num_tiles;
    A7_UINT32 pad0;
};

// -----------------------------------------------------------------------------
// Batched Chunked Prefill Parameter Structs (16/32 bytes, 4-byte aligned)
// -----------------------------------------------------------------------------
struct Q4GemmParams {
    A7_UINT32 M;                  // chunk/batch rows (C)
    A7_UINT32 N;                  // output features (rows of W)
    A7_UINT32 K;                  // input features (multiple of 64)
    A7_UINT32 num_blocks_per_row; // K / 64
    A7_UINT32 has_bias;           // 0 or 1 (optional half bias[N])
    A7_UINT32 pad0;
    A7_UINT32 pad1;
    A7_UINT32 pad2;
};

struct PrefillEmbedParams {
    A7_UINT32 chunk_len;          // C
    A7_UINT32 hidden_size;        // D
    A7_UINT32 num_blocks_per_row; // D / 64 (used for Q4 embed)
    A7_UINT32 vocab_size;
};

struct PrefillRmsNormParams {
    A7_UINT32 dim;
    float     eps;
    A7_UINT32 has_residual;       // 0 or 1 (fused in-place x += residual)
    A7_UINT32 chunk_len;          // C
};

struct PrefillQkNormParams {
    A7_UINT32 head_dim;
    float     eps;
    A7_UINT32 n_heads;
    A7_UINT32 chunk_len;          // C
};

struct PrefillRopeKvParams {
    A7_UINT32 n_heads;
    A7_UINT32 n_kv_heads;
    A7_UINT32 head_dim;
    A7_UINT32 pos0;               // starting KV position for this chunk
    A7_UINT32 max_seq_len;
    A7_UINT32 chunk_len;          // C
    float     rope_theta;
    float     rope_scale;
};

struct PrefillAttnParams {
    A7_UINT32 n_heads;
    A7_UINT32 n_kv_heads;
    A7_UINT32 head_dim;
    A7_UINT32 pos0;               // starting KV position for this chunk
    A7_UINT32 chunk_len;          // C
    A7_UINT32 max_seq_len;
    float     scale;              // 1 / sqrt(head_dim)
    A7_UINT32 pad0;
};

#ifndef __METAL_VERSION__
static_assert(sizeof(Q4G64Block) == 36, "Q4G64Block must be exactly 36 bytes");
static_assert(alignof(Q4G64Block) <= 4, "Q4G64Block alignment must be <= 4");
static_assert(sizeof(Q8G32Block) == 36, "Q8G32Block must be exactly 36 bytes");
static_assert(alignof(Q8G32Block) <= 4, "Q8G32Block alignment must be <= 4");
static_assert(sizeof(TernaryBlock160) == 36, "TernaryBlock160 must be exactly 36 bytes");
static_assert(alignof(TernaryBlock160) <= 4, "TernaryBlock160 alignment must be <= 4");
#if !defined(__METAL_VERSION__)
static_assert(sizeof(Mxfp4Block32) == 17, "Mxfp4Block32 must be exactly 17 bytes (packed)");
static_assert(alignof(Mxfp4Block32) == 1, "Mxfp4Block32 must be 1-byte aligned (packed)");
static_assert(offsetof(Mxfp4Block32, qs) == 1, "Mxfp4Block32 qs must start at byte 1");
#endif
static_assert(sizeof(Mxfp4GemvParams) == 16, "Mxfp4GemvParams must be 16 bytes");
static_assert(alignof(Mxfp4GemvParams) == 4, "Mxfp4GemvParams must be 4-byte aligned");
static_assert(sizeof(Mxfp4MoeGemvParams) == 32, "Mxfp4MoeGemvParams must be 32 bytes");
static_assert(alignof(Mxfp4MoeGemvParams) == 4, "Mxfp4MoeGemvParams must be 4-byte aligned");
static_assert(sizeof(GemvParams) == 16, "GemvParams must be 16 bytes");
static_assert(sizeof(MoeGemvParams) == 32, "MoeGemvParams must be 32 bytes");
static_assert(sizeof(TernaryGemvParams) == 16, "TernaryGemvParams must be 16 bytes");
static_assert(sizeof(TernaryMoeGemvParams) == 32, "TernaryMoeGemvParams must be 32 bytes");
static_assert(sizeof(RmsNormParams) == 16, "RmsNormParams must be 16 bytes");
static_assert(sizeof(SiluMulParams) == 16, "SiluMulParams must be 16 bytes");
static_assert(sizeof(MoeReduceParams) == 16, "MoeReduceParams must be 16 bytes");
static_assert(sizeof(RopeKvParams) == 32, "RopeKvParams must be 32 bytes");
static_assert(sizeof(DecodeAttnParams) == 32, "DecodeAttnParams must be 32 bytes");
static_assert(sizeof(MlaParams) == 48, "MlaParams must be 48 bytes");
static_assert(sizeof(Q8G64Block) == 68, "Q8G64Block must be exactly 68 bytes");
static_assert(alignof(Q8G64Block) <= 4, "Q8G64Block alignment must be <= 4");
static_assert(sizeof(MLALatentQuantParams) == 16, "MLALatentQuantParams must be 16 bytes");
static_assert(sizeof(LmHeadQ4Params) == 16, "LmHeadQ4Params must be 16 bytes");
static_assert(sizeof(LmHeadTernaryParams) == 16, "LmHeadTernaryParams must be 16 bytes");
static_assert(sizeof(LmHeadStage2Params) == 16, "LmHeadStage2Params must be 16 bytes");
static_assert(sizeof(LmHeadTopKTileParams) == 16, "LmHeadTopKTileParams must be 16 bytes");
static_assert(sizeof(Q4GemmParams) == 32, "Q4GemmParams must be 32 bytes");
static_assert(alignof(Q4GemmParams) == 4, "Q4GemmParams must be 4-byte aligned");
static_assert(sizeof(PrefillEmbedParams) == 16, "PrefillEmbedParams must be 16 bytes");
static_assert(sizeof(PrefillRmsNormParams) == 16, "PrefillRmsNormParams must be 16 bytes");
static_assert(sizeof(PrefillQkNormParams) == 16, "PrefillQkNormParams must be 16 bytes");
static_assert(sizeof(PrefillRopeKvParams) == 32, "PrefillRopeKvParams must be 32 bytes");
static_assert(sizeof(PrefillAttnParams) == 32, "PrefillAttnParams must be 32 bytes");
#endif

#endif // APPLE7_Q4_TYPES_H
