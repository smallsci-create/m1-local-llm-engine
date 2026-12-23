// fused_kv_quant_decode.metal - EXP-014 (Wave 3 Sideways Search, Builder B, data-movement, decode)
//
// Split-K FlashDecoding decode attention with IN-REGISTER Q8 / Q4 KV dequantization and
// online softmax, plus the split-K log-sum-exp reduction. Target: Apple7 M1 (8-core GPU,
// SIMD width 32, 32 KB threadgroup memory, 68.25 GB/s spec bandwidth).
//
// Kill criteria (queue.tsv EXP-014): kill if < +0.3 tok/s decode at 4K, or if quantized-KV
// dequant overhead makes it slower than FP16 KV, or top-1 agreement < 92%.
// M1 timings: PENDING_M1.
//
// ---------------------------------------------------------------------------------------
// Packed KV layout (identical to kv_quant_attn.py: quantize_kv_q8 / quantize_kv_q4)
//   Per (kv_head h, position t) row of head_dim D:
//     Q8 codes : uint8 [Hkv, S, D]      element d -> byte d
//     Q4 codes : uint8 [Hkv, S, D/2]    element 2j -> byte j & 0x0F (low nibble)
//                                       element 2j+1 -> byte j >> 4  (high nibble)
//     scales   : half  [Hkv, S, D/32]   one FP16 scale per group of 32 consecutive elements
//     biases   : half  [Hkv, S, D/32]   one FP16 bias  per group of 32 consecutive elements
//     dequant(d) = code(d) * float(scale[d/32]) + float(bias[d/32])   (mx.quantize affine)
//   K and V are separate packed tensors. No FP16 K/V is ever written to DRAM.
//
// Parallelism
//   grid (threadgroups) : (n_kv_heads, num_splits, 1)
//   threadgroup         : (32, NSG, 1)  -> NSG simdgroups of 32 lanes; NSG passed as template
//   one threadgroup     = one KV head h over one split-K chunk of KV positions; it serves the
//                         G = Hq/Hkv query heads that share KV head h (GQA).
//   lane l              = elements [l*EPK, l*EPK + EPK) of K (EPK = DK/32) and
//                         [l*EPV, l*EPV + EPV) of V / O (EPV = DV/32).
//   simdgroup s walks positions t = k0 + s, k0 + s + NSG, ... inside its chunk and, for each
//   position, dequantizes the K/V row once in registers and updates the online-softmax state
//   of every one of the G = Hq/Hkv query heads (GQA reuse). Afterwards the NSG simdgroup
//   partials of every query head are merged inside the threadgroup.
//   Requires Hq/Hkv <= NSG (true for Qwen3-8B GQA 4:1 with NSG=4 and DeepSeek-V2-Lite 1:1).
//
// Threadgroup memory (exact, float = 4 B), allocated for GMAX = NSG query heads:
//   tg_o [NSG][NSG][DV] : NSG*NSG*DV*4 B
//   tg_m [NSG][NSG]     : NSG*NSG*4 B
//   tg_l [NSG][NSG]     : NSG*NSG*4 B
//   NSG=4, DV=128 : 4*4*128*4 = 8192 ; m 64 ; l 64  -> 8320 B  (< 32768 B)
//   NSG=8, DV=128 : 8*8*128*4 = 32768 ; m 256; l 256 -> 33280 B (> 32768 B, NOT allowed)
//   NSG=4, DV=256 : 4*4*256*4 = 16384 ; m 64 ; l 64  -> 16512 B (< 32768 B)
//   => use NSG = 4 on the M1.
//
// Partial outputs of kernels 1/2 (consumed by kernel 3):
//   part_o [Hq, num_splits, DV] float32 : normalized partial attention output of the split
//   part_m [Hq, num_splits]    float32 : max score in the split (-3.0e38 if split is empty)
//   part_l [Hq, num_splits]    float32 : sum of exp(score - max) in the split (0 if empty)
// ---------------------------------------------------------------------------------------

#if !defined(EXP014_MSL_SYNTAX_CHECK)
#include <metal_stdlib>
#endif
using namespace metal;

#define EXP014_NEG_MAX (-3.0e38f)

inline float exp014_rescale(float m_old, float m_new) {
  // exp(m_old - m_new), safe when both are the empty sentinel.
  return (m_old <= EXP014_NEG_MAX) ? 0.0f : metal::exp(m_old - m_new);
}

// ---------------------------------------------------------------------------------------
// Shared split-K body. BITS = 8 or 4 selects the unpacking.
// ---------------------------------------------------------------------------------------
template <int BITS, int DK, int DV, int NSG>
inline void exp014_splitk_body(
    const device half* q,
    const device uint8_t* k_codes,
    const device half* k_scales,
    const device half* k_biases,
    const device uint8_t* v_codes,
    const device half* v_scales,
    const device half* v_biases,
    const device int* params,
    const device float* params_f,
    device float* part_o,
    device float* part_m,
    device float* part_l,
    uint3 tg_pos,
    uint3 tid_in_tg,
    uint simd_gid,
    uint simd_lid) {
  constexpr int EPK = DK / 32;
  constexpr int EPV = DV / 32;
  constexpr int GS = 32;                 // quantization group size
  constexpr int KPACK = (BITS == 4) ? (DK / 2) : DK;
  constexpr int VPACK = (BITS == 4) ? (DV / 2) : DV;

  const int seq_len = params[0];
  const int num_splits = params[1];
  const int n_kv_heads = params[2];
  const int n_q_heads = params[3];
  const float scale = params_f[0];

  const int h = int(tg_pos.x);           // KV head
  const int split = int(tg_pos.y);       // split-K partition
  const int gqa = n_q_heads / n_kv_heads;
  const int s = int(simd_gid);           // simdgroup index: position stride within the chunk
  const int lane = int(simd_lid);

  const int chunk = (seq_len + num_splits - 1) / num_splits;
  const int k0 = split * chunk;
  const int k1 = metal::min(seq_len, k0 + chunk);

  // Query fragments of all gqa query heads of this KV head (pre-multiplied by the scale).
  float qreg[NSG][EPK];
  for (int j = 0; j < NSG; ++j) {
    const int qh = h * gqa + j;
    for (int i = 0; i < EPK; ++i) {
      const int d = lane * EPK + i;
      qreg[j][i] = (j < gqa) ? float(q[qh * DK + d]) * scale : 0.0f;
    }
  }

  float m[NSG];
  float l[NSG];
  float o[NSG][EPV];
  for (int j = 0; j < NSG; ++j) {
    m[j] = EXP014_NEG_MAX;
    l[j] = 0.0f;
    for (int i = 0; i < EPV; ++i) o[j][i] = 0.0f;
  }

  const int64_t kv_row0 = int64_t(h) * int64_t(seq_len);

  // simdgroup s visits positions k0 + s, k0 + s + NSG, ... and serves all gqa query heads,
  // so each packed K/V row is dequantized once per simdgroup and reused across the group.
  for (int t = k0 + s; t < k1; t += NSG) {
    const int64_t row = kv_row0 + int64_t(t);

    // ---- K: in-register dequant of this lane's EPK elements ----
    float kreg[EPK];
    {
      const device uint8_t* kc = k_codes + row * KPACK;
      const device half* ks = k_scales + row * (DK / GS);
      const device half* kb = k_biases + row * (DK / GS);
      for (int i = 0; i < EPK; ++i) {
        const int d = lane * EPK + i;
        uint code;
        if (BITS == 4) {
          const uint8_t byte = kc[d >> 1];
          code = (d & 1) ? uint(byte >> 4) : uint(byte & 0x0F);
        } else {
          code = uint(kc[d]);
        }
        const int grp = d / GS;
        kreg[i] = float(code) * float(ks[grp]) + float(kb[grp]);
      }
    }

    // ---- V: in-register dequant of this lane's EPV elements ----
    float vreg[EPV];
    {
      const device uint8_t* vc = v_codes + row * VPACK;
      const device half* vs = v_scales + row * (DV / GS);
      const device half* vb = v_biases + row * (DV / GS);
      for (int i = 0; i < EPV; ++i) {
        const int d = lane * EPV + i;
        uint code;
        if (BITS == 4) {
          const uint8_t byte = vc[d >> 1];
          code = (d & 1) ? uint(byte >> 4) : uint(byte & 0x0F);
        } else {
          code = uint(vc[d]);
        }
        const int grp = d / GS;
        vreg[i] = float(code) * float(vs[grp]) + float(vb[grp]);
      }
    }

    // ---- online softmax update for each query head of the GQA group ----
    for (int j = 0; j < NSG; ++j) {
      if (j < gqa) {
        float score = 0.0f;
        for (int i = 0; i < EPK; ++i) score += qreg[j][i] * kreg[i];
        score = simd_sum(score);
        const float new_m = metal::max(m[j], score);
        const float alpha = exp014_rescale(m[j], new_m);
        const float pw = metal::exp(score - new_m);
        l[j] = l[j] * alpha + pw;
        for (int i = 0; i < EPV; ++i) o[j][i] = o[j][i] * alpha + pw * vreg[i];
        m[j] = new_m;
      }
    }
  }

  // ---- merge the NSG simdgroup partials of every query head ----
  threadgroup float tg_o[NSG][NSG][DV];
  threadgroup float tg_m[NSG][NSG];
  threadgroup float tg_l[NSG][NSG];

  // tg_*[s][j]: simdgroup s's partial for query head j of this KV head.
  for (int j = 0; j < NSG; ++j) {
    for (int i = 0; i < EPV; ++i) tg_o[s][j][lane * EPV + i] = o[j][i];
    if (lane == 0) {
      tg_m[s][j] = m[j];
      tg_l[s][j] = l[j];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // simdgroup s now merges query head j = s across the NSG simdgroups (only j < gqa).
  if (s < gqa) {
    const int j = s;
    float gm = EXP014_NEG_MAX;
    for (int ss = 0; ss < NSG; ++ss) gm = metal::max(gm, tg_m[ss][j]);
    float denom = 0.0f;
    float acc[EPV];
    for (int i = 0; i < EPV; ++i) acc[i] = 0.0f;
    for (int ss = 0; ss < NSG; ++ss) {
      const float w = exp014_rescale(tg_m[ss][j], gm);
      denom += w * tg_l[ss][j];
      for (int i = 0; i < EPV; ++i) acc[i] += w * tg_o[ss][j][lane * EPV + i];
    }
    const float inv = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
    const int qh = h * gqa + j;
    const int64_t pidx = int64_t(qh) * int64_t(num_splits) + int64_t(split);
    for (int i = 0; i < EPV; ++i) part_o[pidx * DV + lane * EPV + i] = acc[i] * inv;
    if (lane == 0) {
      part_m[pidx] = gm;
      part_l[pidx] = denom;
    }
  }
  (void)tid_in_tg;
}

// ---------------------------------------------------------------------------------------
// Kernel 1: fused Q8 KV decode attention, split-K partials
// ---------------------------------------------------------------------------------------
template <int DK, int DV, int NSG>
[[kernel]] void fused_kv_q8_decode_splitk(
    const device half* q [[buffer(0)]],
    const device uint8_t* k_codes [[buffer(1)]],
    const device half* k_scales [[buffer(2)]],
    const device half* k_biases [[buffer(3)]],
    const device uint8_t* v_codes [[buffer(4)]],
    const device half* v_scales [[buffer(5)]],
    const device half* v_biases [[buffer(6)]],
    const device int* params [[buffer(7)]],
    const device float* params_f [[buffer(8)]],
    device float* part_o [[buffer(9)]],
    device float* part_m [[buffer(10)]],
    device float* part_l [[buffer(11)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint3 tid_in_tg [[thread_position_in_threadgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  exp014_splitk_body<8, DK, DV, NSG>(q, k_codes, k_scales, k_biases, v_codes, v_scales, v_biases,
                                    params, params_f, part_o, part_m, part_l,
                                    tg_pos, tid_in_tg, simd_gid, simd_lid);
}

// ---------------------------------------------------------------------------------------
// Kernel 2: fused Q4 KV decode attention, split-K partials (nibble unpack in registers)
// ---------------------------------------------------------------------------------------
template <int DK, int DV, int NSG>
[[kernel]] void fused_kv_q4_decode_splitk(
    const device half* q [[buffer(0)]],
    const device uint8_t* k_codes [[buffer(1)]],
    const device half* k_scales [[buffer(2)]],
    const device half* k_biases [[buffer(3)]],
    const device uint8_t* v_codes [[buffer(4)]],
    const device half* v_scales [[buffer(5)]],
    const device half* v_biases [[buffer(6)]],
    const device int* params [[buffer(7)]],
    const device float* params_f [[buffer(8)]],
    device float* part_o [[buffer(9)]],
    device float* part_m [[buffer(10)]],
    device float* part_l [[buffer(11)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint3 tid_in_tg [[thread_position_in_threadgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  exp014_splitk_body<4, DK, DV, NSG>(q, k_codes, k_scales, k_biases, v_codes, v_scales, v_biases,
                                    params, params_f, part_o, part_m, part_l,
                                    tg_pos, tid_in_tg, simd_gid, simd_lid);
}

// ---------------------------------------------------------------------------------------
// Kernel 3: split-K reduction (stable log-sum-exp merge across partitions)
//   grid        : (n_q_heads, 1, 1)     one threadgroup per query head
//   threadgroup : (32, 1, 1)            one simdgroup; lane l owns elements l*EPV .. of DV
//   out         : [Hq, DV] half
//   threadgroup memory: red_m[splits] + red_w[splits] = 2 * splits * 4 B
//                       (splits <= 64 -> 512 B < 32768 B)
// ---------------------------------------------------------------------------------------
template <int DV>
[[kernel]] void flash_decode_reduce(
    const device float* part_o [[buffer(0)]],
    const device float* part_m [[buffer(1)]],
    const device float* part_l [[buffer(2)]],
    const device int* params [[buffer(3)]],
    device half* out [[buffer(4)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  constexpr int EPV = DV / 32;
  constexpr int MAX_SPLITS = 64;
  const int num_splits = params[1];
  const int qh = int(tg_pos.x);
  const int lane = int(simd_lid);
  const int64_t base = int64_t(qh) * int64_t(num_splits);

  threadgroup float red_m[MAX_SPLITS];
  threadgroup float red_w[MAX_SPLITS];

  float gm = EXP014_NEG_MAX;
  for (int s = lane; s < num_splits; s += 32) gm = metal::max(gm, part_m[base + s]);
  gm = simd_max(gm);

  for (int s = lane; s < num_splits; s += 32) {
    red_m[s] = part_m[base + s];
    red_w[s] = exp014_rescale(part_m[base + s], gm) * part_l[base + s];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float denom = 0.0f;
  for (int s = 0; s < num_splits; ++s) denom += red_w[s];
  const float inv = (denom > 0.0f) ? (1.0f / denom) : 0.0f;

  float acc[EPV];
  for (int i = 0; i < EPV; ++i) acc[i] = 0.0f;
  for (int s = 0; s < num_splits; ++s) {
    const float w = red_w[s] * inv;
    for (int i = 0; i < EPV; ++i) acc[i] += w * part_o[(base + s) * DV + lane * EPV + i];
  }
  for (int i = 0; i < EPV; ++i) out[int64_t(qh) * DV + lane * EPV + i] = half(acc[i]);
}

// Explicit instantiations for the standalone syntax check / offline compilation:
//   Qwen3-8B          : DK=128, DV=128, GQA 4 -> NSG=4
//   DeepSeek-V2-Lite  : DK=192, DV=128, MHA 1:1 (mlx-lm decompressed cache) -> NSG=4
// Explicit instantiations for the standalone syntax check / offline compilation:
//   Qwen3-8B          : DK=128, DV=128, GQA 4 -> NSG=4
//   DeepSeek-V2-Lite  : DK=192, DV=128, MHA 1:1 (mlx-lm decompressed cache) -> NSG=4
// Metal explicit instantiation with host_name is not valid host C++, so the Linux stub
// check instantiates with the plain C++ form instead.
#if defined(EXP014_MSL_SYNTAX_CHECK)
template void exp014_splitk_body<8, 128, 128, 4>(
    const device half*, const device uint8_t*, const device half*, const device half*,
    const device uint8_t*, const device half*, const device half*, const device int*,
    const device float*, device float*, device float*, device float*, uint3, uint3, uint, uint);
template void exp014_splitk_body<8, 192, 128, 4>(
    const device half*, const device uint8_t*, const device half*, const device half*,
    const device uint8_t*, const device half*, const device half*, const device int*,
    const device float*, device float*, device float*, device float*, uint3, uint3, uint, uint);
template void exp014_splitk_body<4, 128, 128, 4>(
    const device half*, const device uint8_t*, const device half*, const device half*,
    const device uint8_t*, const device half*, const device half*, const device int*,
    const device float*, device float*, device float*, device float*, uint3, uint3, uint, uint);
template void exp014_splitk_body<4, 192, 128, 4>(
    const device half*, const device uint8_t*, const device half*, const device half*,
    const device uint8_t*, const device half*, const device half*, const device int*,
    const device float*, device float*, device float*, device float*, uint3, uint3, uint, uint);
#else
template [[host_name("fused_kv_q8_decode_splitk_qwen3")]] [[kernel]]
    decltype(fused_kv_q8_decode_splitk<128, 128, 4>) fused_kv_q8_decode_splitk<128, 128, 4>;
template [[host_name("fused_kv_q8_decode_splitk_dsv2lite")]] [[kernel]]
    decltype(fused_kv_q8_decode_splitk<192, 128, 4>) fused_kv_q8_decode_splitk<192, 128, 4>;
template [[host_name("fused_kv_q4_decode_splitk_qwen3")]] [[kernel]]
    decltype(fused_kv_q4_decode_splitk<128, 128, 4>) fused_kv_q4_decode_splitk<128, 128, 4>;
template [[host_name("fused_kv_q4_decode_splitk_dsv2lite")]] [[kernel]]
    decltype(fused_kv_q4_decode_splitk<192, 128, 4>) fused_kv_q4_decode_splitk<192, 128, 4>;
template [[host_name("flash_decode_reduce_128")]] [[kernel]]
    decltype(flash_decode_reduce<128>) flash_decode_reduce<128>;
#endif
