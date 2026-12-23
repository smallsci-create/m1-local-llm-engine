# Candidate #11 — Split-Precision Quantized Absorbed Latent MLA KV Cache

## Provenance & Verification Status
- **origin:** `CUSTOM`
- **mechanism_novel:** `YES` — Split-precision absorbed latent MLA KV cache (quantizing only the 512-dim `c_KV` latent while keeping the 64-dim RoPE `k_pe` strictly FP16) paired with a 16-head-shared threadgroup dequantization + FP16-inner / FP32-scalar-online-softmax Apple7 (M1) Metal kernel architecture designed specifically to stay above the Apple7 FP16 roofline ridge.
- **hardware_timings:** `PENDING_M1` (zero fabricated M1 tok/s or latency numbers)
- **metal_syntax:** `CPU_VERIFIED` (`mla_quant_latent_apple7.metal` compiles with `clang++ -x c++ -std=c++17 -fsyntax-only -Wall -Wextra -Werror` against `/workspace/engine/metal_syntax_stub.h`, exit code 0)
- **contamination_check:** Zero access to `/workspace/custom-algo-lab/heldout/` and `/workspace/queue.tsv`.

---

## 1. Split-Precision Memory Layouts (`DeepSeek-V2-Lite-Chat-4bit-mlx`)

`k_pe` (64 dims/layer/tok) is **never quantized** (kept strictly FP16 = `128 B/layer/tok`) to protect RoPE phase accuracy and prevent long-context positional drift. Only the 512-dim compressed latent `c_KV` (post `kv_a_layernorm`) is quantized:

| Layout | Role | `c_KV` Format | `c_KV` B | `k_pe` B | Total B/layer/tok | Reduction vs #9 FP16 |
|---|---|---|---:|---:|---:|---:|
| `fp16` (#9 ref) | Baseline | 512 × FP16 | 1,024 | 128 | **1,152** | 1.00× |
| `q4_g64` | **Primary** | 8 × `Q4G64Block` (36 B: FP16 scale + FP16 bias + 32 B nibbles) | 288 | 128 | **416** | **2.77×** (-63.89%) |
| `mxfp4_g32` | Secondary | 16 × `Mxfp4Block32` (17 B: E8M0 exp + 16 B OCP E2M1 nibbles) | 272 | 128 | **400** | **2.88×** (-65.28%) |
| `q8_g64` | Quality fallback | 8 × `Q8G64Block` (68 B: FP16 scale + FP16 bias + 64 B uint8) | 544 | 128 | **672** | **1.71×** (-41.67%) |

---

## 2. Exact Byte-Bound & Roofline Accounting (`bounds.md` §C1, 20 Active Layers)

Safe-stack baselines (20 active layers under #8 Dynamic Layer Skipping):
- 2K: `436,292,082 B/tok` | 4K: `483,478,002 B/tok` | 8K: `577,849,842 B/tok`
- Apple7 (M1) FP16 compute ridge: **`76.19 FLOPs/byte`** | KV-loop FLOPs/layer/tok: `2 × 16 × (576 + 512) = 34,816`

| Mode | B/L/tok | KV-Loop AI | AI (16h-shared dequant, 1,536 ops) | AI (per-head dequant, 24,576 ops) | Safe 2K Saved B / Cap | Safe 4K Saved B / Cap | Safe 8K Cap | Hardware Timings |
|---|---:|---:|---:|---:|---|---|---:|---|
| `fp16` (#9) | 1,152 | 30.2222 | 30.2222 | 30.2222 | 0 B / `0.0000%` | 0 B / `0.0000%` | `0.0000%` | `PENDING_M1` |
| **`q4_g64`** | **416** | **83.6923** (>76.19) | **87.3846** | 142.7692 (KILLED) | `30,146,560 B` / **`+7.4226%`** | `60,293,120 B` / **`+14.2475%`** (`423.18 MB`) | **`+26.3713%`** | `PENDING_M1` |
| **`mxfp4_g32`** | **400** | **87.0400** (>76.19) | **90.8800** | 148.4800 (KILLED) | `30,801,920 B` / **`+7.5962%`** | `61,603,840 B` / **`+14.6024%`** (`421.87 MB`) | **`+27.0999%`** | `PENDING_M1` |
| `q8_g64` | 672 | 51.8095 (<76.19) | 54.0952 | 88.3810 | `19,660,800 B` / `+4.7190%` | `39,321,600 B` / `+8.8531%` (`444.16 MB`) | `+15.7536%` | `PENDING_M1` |

### Mandatory Apple7 Metal Kernel Design (`mla_quant_latent_apple7.metal`)
To prevent the `Q4_G64` / `MXFP4_G32` KV-loop from stalling behind the `76.19` FP16 ridge (which collapses 4K gain to `1.85%` under naive FP32 + per-head dequant):
1. **16-head-shared `c_KV` dequantization:** Dispatch `512 threads = 16 simdgroups × 32 lanes` (1 simdgroup per absorbed head `h ∈ 0..15`). All 512 threads cooperatively dequantize 1 element/thread of the current token's `c_KV` into `threadgroup half s_c_kv[512]` (+ `s_k_pe[64]`, **1,152 B total threadgroup memory**) followed by `threadgroup_barrier(mem_flags::mem_threadgroup)`. All 16 heads reuse `s_c_kv` for both score dot-product and value accumulation (`1,536` ALU ops/layer/tok instead of `24,576`).
2. **FP16 inner accumulation + FP32 scalar online-softmax:** Each simdgroup keeps its own `q_abs` (16 `half`s/lane), `q_pe` (2 `half`s/lane), and `o_reg` (16 `half`s/lane) strictly in registers, executing the inner score FMA and weighted value FMA in native Apple7 `half` FMA (`c11_hfma`). FP32 is used **only** at the scalar online-softmax boundary (`simd_sum`, `m_i`, `l_i`, `exp()`, `alpha`, `p_w`), requiring zero extra barriers for score reduction.
3. **Byte-safe MXFP4 loads:** `mla_latent_decode_mxfp4g32_apple7` binds `c_KV` as `device const uchar*` and reads `e8m0` + `qs` via scalar byte loads, preventing unaligned 32-bit transaction splits on the odd 17-byte `Mxfp4Block32` stride.

---

## 3. CPU Accuracy Evaluation vs `#9` FP16 Absorbed MLA Reference

Evaluated over 32-token prefill + 16-step incremental decode (`DeepSeek-V2-Lite` full dimensions `H=16, d_model=2048, d_c=512, d_r=64`, downstream 1,024-vocab LM-head proxy, seed=42):

### (a) Gaussian `c_KV` (normal post-RMSNorm scale)
| Config (`mode__accum`) | MaxAbsErr | RelL2Err | Cosine Sim | Logit `D_KL` | Top-1* | Within `1e-2` |
|---|---:|---:|---:|---:|---:|---:|
| `fp16__fp32` (#9 ref) | `0.00000` | `0.00000` | `1.000000` | `0.00e+00` | `100.0%` | `100.00%` |
| `fp16__fp16_inner` | `0.00163` | `0.00121` | `0.999999` | `5.82e-08` | `100.0%` | `100.00%` |
| **`q4_g64__fp32`** | `0.19535` | `0.12676` | `0.992051` | `6.47e-04` | `68.8%` | `26.90%` |
| **`q4_g64__fp16_inner`** | `0.19521` | `0.12682` | **`0.992043`** | **`6.48e-04`** | `68.8%` | `26.90%` |
| `mxfp4_g32__fp32` | `0.28453` | `0.18047` | `0.983639` | `1.29e-03` | `62.5%` | `19.89%` |
| `mxfp4_g32__fp16_inner` | `0.28619` | `0.18063` | `0.983611` | `1.29e-03` | `62.5%` | `19.91%` |
| `q8_g64__fp32` | `0.01208` | `0.00821` | `0.999967` | `2.69e-06` | `93.8%` | `99.99%` |
| `q8_g64__fp16_inner` | `0.01245` | `0.00814` | **`0.999967`** | **`2.64e-06`** | `100.0%` | `100.00%` |

### (b) Heavy-Tailed `c_KV` (2% channels with 10× activation outliers)
| Config (`mode__accum`) | MaxAbsErr | RelL2Err | Cosine Sim | Logit `D_KL` | Top-1* | Within `1e-2` |
|---|---:|---:|---:|---:|---:|---:|
| `fp16__fp32` (#9 ref) | `0.00000` | `0.00000` | `1.000000` | `0.00e+00` | `100.0%` | `100.00%` |
| `fp16__fp16_inner` | `0.00288` | `0.00132` | `0.999999` | `2.19e-07` | `100.0%` | `100.00%` |
| **`q4_g64__fp32`** | `0.28140` | `0.12329` | `0.992487` | `1.84e-03` | `68.8%` | `18.07%` |
| **`q4_g64__fp16_inner`** | `0.28181` | `0.12326` | **`0.992491`** | **`1.84e-03`** | `68.8%` | `18.08%` |
| `mxfp4_g32__fp32` | `0.40565` | `0.16784` | `0.985815` | `3.34e-03` | `62.5%` | `13.05%` |
| `mxfp4_g32__fp16_inner` | `0.40579` | `0.16783` | `0.985816` | `3.34e-03` | `62.5%` | `13.03%` |
| `q8_g64__fp32` | `0.01902` | `0.00794` | `0.999968` | `7.65e-06` | `100.0%` | `99.69%` |
| `q8_g64__fp16_inner` | `0.01983` | `0.00815` | **`0.999967`** | **`8.09e-06`** | `100.0%` | `99.63%` |

*Note on synthetic Top-1:* With isotropic random `w_lm` weights (`std ≈ 1/√2048`), top-1 vs top-2 margins across 1,024 classes are ~0.02, making synthetic Top-1 hypersensitive to tiny perturbations even at `D_KL < 1e-3`. Real checkpoint perplexity & task accuracy are deferred to AL-4's sealed held-out verification.

---

## 4. What We Learned
1. **FP16 inner accumulation + FP32 scalar online-softmax is numerically lossless:** Across both Gaussian and heavy-tailed `c_KV`, switching from FP32 to `fp16_inner` shifts `RelL2Err` by `< 2.1e-4` and `D_KL` by `< 5e-7` (and on FP16 KV gives `0.999999` cosine sim, `D_KL = 5.82e-8`, `100%` Top-1). There is **no numerical penalty** for adopting the mandatory Apple7 FP16 roofline path.
2. **`Q4_G64` strictly dominates `MXFP4_G32` on quality-per-byte:** For only `+16 B/layer/tok` (`+0.35%` 4K cap difference: `+14.25%` vs `+14.60%`), `Q4_G64` cuts `D_KL` by **1.8–2.0×** (`6.48e-4` vs `1.29e-3` Gaussian; `1.84e-3` vs `3.34e-3` heavy-tailed) and lifts cosine similarity from `0.984` to `0.992`. Asymmetric continuous FP16 `scale + bias` avoids `MXFP4_G32`'s power-of-two E8M0 scale quantization waste. **Recommendation: `Q4_G64` primary, `Q8_G64` quality fallback (`0.999967` cosine, `D_KL ~ 3e-6`), `MXFP4_G32` secondary.**
3. **Strict FP16 `k_pe` + explicit absolute RoPE preserves `#8 kv_lightweight_proj` compatibility:** Keeping `k_pe` bit-identical to FP16 and tracking explicit `positions` yields **`0.0` RoPE slot-offset drift** and `> 0.85` needle attention retention when 25% of tokens (including the needle) are written via `#8`'s `kv_lightweight_proj`.

---

## 5. AL-4 Sealed Held-Out Verification Readiness Checklist
- [x] Exact bit-level packers/unpackers (`Q4_G64`, `MXFP4_G32`, `Q8_G64`) matching `/workspace/engine/q4_types.h` & `mxfp4_ops.hpp`.
- [x] `SplitPrecisionLatentMLACache` + `QuantizedAbsorbedMLAAttention` (`fp32` and Apple7 `fp16_inner` modes) with `#8 kv_lightweight_proj` hook.
- [x] `mla_quant_latent_apple7.metal` (7 kernels) implementing 16-head-shared `c_KV` dequant + FP16 inner accumulation + FP32 scalar online-softmax, syntax-verified (`CPU_VERIFIED`, exit 0).
- [x] All 11 CPU unit tests passing in ~14 s (`python3 test_quantized_latent_mla.py`).
- [x] Zero `heldout/` access, zero `queue.tsv` edits, all hardware timings marked `PENDING_M1`.
- **Ready for AL-4 sealed held-out quality verification** on `Q4_G64` (primary), `MXFP4_G32` (secondary), and `Q8_G64` (quality fallback).
