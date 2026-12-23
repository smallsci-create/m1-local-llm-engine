# Apple7 (M1) Metal + CPU-Parity Decode Engine

From-scratch Metal Shading Language (MSL 2.4+ / 3.0) decode kernels, C++17 CPU-parity execution engine, auditable per-token byte ledger, and Objective-C++ macOS host runner targeting **Apple M1 (Apple7, 8-core GPU, 16 GB Unified RAM, 68.25 GB/s peak bandwidth)**.

All hardware-measured Apple M1 timings are strictly marked `PENDING_M1` until executed on physical M1 hardware (`make m1 && ./engine_host`).

## Target Models
1. **DeepSeek-V2-Lite 16B-A2.4B (MoE + MLA):** 27 layers (L0 dense `inter=10944`, L1–26 MoE `E=64, shared=2, inter=1408, max_k=6`), `d_model = 2048`, MLA `n_heads = 16, d_c = 512, d_r = 64, d_nope = 128, d_v = 128` (**576-dim compressed KV cache**), `seq_len = 1024 / 4096`.
2. **Dense 8B (Qwen3-8B / Llama-3-8B):** `d_model = 4096`, `ffn_hidden = 12288 / 14336`, `n_heads = 32, n_kv_heads = 8` (GQA 4:1), `head_dim = 128`, `seq_len = 4096`.

## Apple7 GPU Kernels (18 Kernels across 5 Shaders, All `TG <= 5.15 KB`)

| Kernel | File | Grid / TG | TG Memory | Design Highlight |
|---|---|---|---|---|
| `q4_g64_gemv_f16` | `q4_gemv_apple7.metal` | `(ceil(M/16), 1, 1)` / `(32, 4, 1)` | **0 B** | Factored FMA Q4G64 (4.50 bpw), 4 rows/SG sharing `half2` `x` loads |
| `q4_g64_moe_gemv_id_f16` | `q4_gemv_apple7.metal` | `(ceil(N/16), max_k, 1)` / `(32, 4, 1)` | **0 B** | `MUL_MAT_ID` single-dispatch MoE + GPU-side `active_k_ptr` early-exit |
| `q4_g64_moe_gate_up_silu_f16` | `q4_gemv_apple7.metal` | `(ceil(N/16), max_k, 1)` / `(32, 4, 1)` | **0 B** | Fused MoE gate+up+SiLU-mul + `active_k_ptr` early-exit |
| `rmsnorm_f16_f32` | `decode_ops_apple7.metal` | `(1, 1, 1)` / `(256, 1, 1)` | **36 B** | Single-pass FP32 accumulation + optional fused residual add |
| `silu_mul_f16` | `decode_ops_apple7.metal` | `(ceil(n/256), 1, 1)` / `(256, 1, 1)` | **0 B** | Fused dense FFN gating |
| `moe_weighted_reduce_f16` | `decode_ops_apple7.metal` | `(ceil(dim/256), 1, 1)` / `(256, 1, 1)` | **0 B** | Fused variable-K weighted reduction + shared expert add |
| `rope_kv_quant_append_q8` | `decode_ops_apple7.metal` | `(nh+nkv, 1, 1)` / `(hd, 1, 1)` | **1,024 B** | Fused NeoX RoPE + per-32 `Q8G32Block` quantize-append |
| `decode_attn_q8_split` / `reduce` | `decode_ops_apple7.metal` | `(nh, 16, 1)` / `(128, 1, 1)` | **5,152 B** | 2-stage Flash-Decoding Split-KV over Q8 KV cache |
| `mla_absorb_q_f16` | `mla_absorbed_apple7.metal` | `(ceil(d_c/4), nh, 1)` / `(128, 1, 1)` | **0 B** | Wave 5 #9: `q_abs[h] = W_UK[h]^T * q_nope[h]` |
| `mla_latent_attn_split_f16` | `mla_absorbed_apple7.metal` | `(nh, 16, 1)` / `(128, 1, 1)` | **2,320 B** | Split-KV online softmax directly in 576-dim compressed latent cache |
| `mla_latent_attn_reduce_f16` | `mla_absorbed_apple7.metal` | `(nh, 1, 1)` / `(128, 1, 1)` | **128 B** | Log-sum-exp combine -> `o_latent[h, 512]` |
| `mla_project_v_f16` | `mla_absorbed_apple7.metal` | `(ceil(d_v/4), nh, 1)` / `(128, 1, 1)` | **0 B** | `out[h] = W_UV[h] * o_latent[h]` (FP32 `max_abs_err <= 1e-5` vs unabsorbed) |
| `ternary_160_gemv_f16` | `ternary_gemv_apple7.metal` | `(ceil(M/4), 1, 1)` / `(128, 1, 1)` | **0 B** | 1.58-bit base-3 (5 trits/B, AL-2 compatible), multiply-free inner loop |
| `ternary_160_moe_gemv_id_f16` | `ternary_gemv_apple7.metal` | `(ceil(N/4), max_k, 1)` / `(128, 1, 1)` | **0 B** | `MUL_MAT_ID` ternary MoE + GPU-side `active_k_ptr` early-exit |
| `ternary_160_moe_gate_up_silu_f16` | `ternary_gemv_apple7.metal` | `(ceil(N/4), max_k, 1)` / `(128, 1, 1)` | **0 B** | Fused ternary MoE gate+up+SiLU-mul + `active_k_ptr` early-exit |
| `mxfp4_g32_gemv_f16` | `mxfp4_gemv_apple7.metal` | `(ceil(M/16), 1, 1)` / `(32, 4, 1)` | **0 B** | OCP MXFP4 (E2M1 LUT + E8M0 shift, 4.25 bpw), packed 17-B blocks read via byte loads, 4 rows/SG |
| `mxfp4_g32_moe_gemv_id_f16` | `mxfp4_gemv_apple7.metal` | `(ceil(N/16), max_k, 1)` / `(32, 4, 1)` | **0 B** | `MUL_MAT_ID` MXFP4 MoE + GPU-side `active_k_ptr` early-exit |

## Quantization Formats (`q4_types.h`)
- **`Q4G64Block` (36 B, 4-byte aligned):** Group-64 affine Q4 (`4.50 bits/weight`).
- **`Q8G32Block` (36 B, 4-byte aligned):** Symmetric per-32 Q8 KV cache (`1.125 B/elem`).
- **`TernaryBlock160` (36 B, 4-byte aligned):** 5 trits/byte base-3 (`0..242`) + FP16 scale per 160 weights + 2 B alignment pad (`1.80 bits/weight` AoS; `1.70 bpw` in 34 B SoA). Matches AL-2 (`ternary_lut_gemm.h`) division-free unpack `q = (v * 171) >> 9`.
- **`Mxfp4Block32` (17 B, packed, 1-byte aligned):** OCP MXFP4 = 1 B E8M0 shared power-of-two scale (`2^(E-127)`, `E=0xFF` reserved/NaN, `E=0` -> `2^-127`) + 16 B packed E2M1 nibbles per 32 weights (`4.25 bits/weight`, `-5.56%` vs Q4G64). No affine bias. Because 17 is odd, blocks/rows can start at odd byte offsets, so the Metal kernels bind weights as `device const uchar*` and use scalar **byte loads** (never unaligned 32-bit struct loads). Optional Split-SoA (separate `scales[n]` byte array + `qs[n][16]` array) would allow aligned 16-B `uchar16` nibble loads at the same 17 B / 32 weights. CPU reference: `mxfp4_ops.hpp` (`quantize_mxfp4_g32` uses `e = ceil(log2(amax/6))`, no outlier clipping; nearest E2M1 with ties-to-even).

## Build & Run

```bash
cd /workspace/engine
make test         # Full FP32 & kernel-faithful CPU correctness suite
make run          # Runnable 4-layer autoregressive decode loop + DeepSeek-V2-Lite byte ledger
make check-metal  # Static syntax/type check on all 5 .metal shaders
make check-host   # Linux-only ObjC++ syntax check of engine_host.mm (GNUstep + Metal stub)
make m1           # Native macOS Apple M1 Metal runner (produces real M1 timings)
```

## MXFP4 notes
- `model_runner` Mode 3 prints the MXFP4 vs Q4_G64 byte ledger (standalone attention/`kv_b`/shared subsets at exactly -5.56%, full-model and MLA-576 + Adaptive Top-K combinations). LM head, router and norms stay Q4_G64/FP16, so full-model weight savings are about -4.9% to -5.1%.
- `cpu_ref_test` prints a heavy-tailed outlier comparison (MXFP4 vs MLX Q4_G64 affine vs symmetric Q4_0 g64). On that synthetic distribution MXFP4 beats Q4_0 but has ~15-29% higher MSE than MLX affine Q4_G64; it is a byte-saving option, not an accuracy win over affine Q4.
- M1 hardware timings remain `PENDING_M1`.
