# Apple7 (M1) Metal + CPU-Parity Decode Engine (`/workspace/engine/`)

From-scratch Apple7 (M1, 8-core GPU, SIMDgroup width 32, <= 32 KB threadgroup memory, 68.25 GB/s peak bandwidth) Metal decode engine with full Linux CPU parity, auditable per-token byte ledger, AL-4 Cycle 1 hard-ban guards, and M1 CI A/B benchmark hooks.

> **Label Honesty:** All Linux CPU tests and syntax checks are `CPU_VERIFIED`. All M1 hardware timings remain `PENDING_M1` until executed on a physical base Apple M1 (16 GB).

## Files

### Metal Shaders (7 Apple7 MSL 3.0 files, all <= 32 KB TG memory)
- `q4_gemv_apple7.metal` — Factored-FMA Q4_G64 GEMV, single-dispatch `MUL_MAT_ID` variable-K MoE GEMV (`active_k_ptr`), fused MoE gate+up+SiLU.
- `decode_ops_apple7.metal` — Fused RMSNorm + residual, SiLU-mul, variable-K MoE weighted reduce, NeoX RoPE + Q8 KV append, 2-stage Flash-Decoding Split-KV attention.
- `mla_absorbed_apple7.metal` — Wave 5 `#9` Absorbed Latent MLA KV attention (576-dim `c_KV + k_R`, explicit `W_UK`/`W_UV` absorption).
- `ternary_gemv_apple7.metal` — Wave 5 `#1` 1.58-bit Ternary GEMV (`TernaryBlock160`, 5 trits/byte + FP16 scale/160, variable-K `MUL_MAT_ID`).
- `mxfp4_gemv_apple7.metal` — OCP MXFP4 (`Mxfp4Block32`, E2M1 LUT + E8M0 shift, 4.25 bpw) dense & variable-K MoE GEMV.
- `two_stage_lm_head_apple7.metal` — Cycle 1 `#10a` (`r=256` Q4 SVD, `17.40 MB/tok`, gated on real SVD energy `>= 85%`) & `#10b` (EXP-010 Ternary, `47.62 MB/tok`, unconditional) + indexed Q4 Stage-2 + tile top-K (TG <= 8,320 B).
- `mla_quant_latent_apple7.metal` — Cycle 1 `#11` Split-Precision Quantized Latent MLA KV (`q4_g64` 416 B / `mxfp4_g32` 400 B / `q8_g64` 672 B per layer/tok; strictly FP16 `k_pe`; **16-head-shared `c_KV` TG dequant + FP16 inner accumulation**, TG = 1,152 B).

### Shared Types, Guards, CPU Parity Ops & Runners
- `q4_types.h` — Shared C++17/MSL POD blocks (`Q4G64Block`, `Q8G32Block`, `Q8G64Block`, `TernaryBlock160`, `Mxfp4Block32`) and parameter structs.
- `cycle1_guards.hpp` — Enforces all AL-4 `GATE A5-C1 (CPU) | PASS` hard bans:
  - `#8`: `kv_omit` & `kv_stale_copy` **HARD BANNED** (`FAIL_KV_COHERENCE`); `kv_lightweight_proj` + explicit absolute-position RoPE ONLY.
  - `#1/#9`: `kv_b` (`W_UK/W_UV`) **NEVER ternarized** (strictly `Q4_G64` or `MXFP4_G32`).
  - `#5`: Unclamped `EMAThresholdController` **BANNED**; fixed calibrated `p_thresh=0.6656` or clamped `p_min` floor + EXP-005 `C=9` when speculating.
  - `#11`: `k_pe` (64-dim) **strictly FP16**.
  - `#10a`: Hard M1 gate `SVD energy >= 85%` (else fall back to `#10b`).
- `cpu_ref_ops.hpp`, `mla_ternary_ops.hpp`, `mxfp4_ops.hpp`, `two_stage_lm_head_ops.hpp`, `mla_quant_latent_ops.hpp` — FP32 reference & kernel-faithful CPU simulators.
- `safetensors_loader.hpp` — Zero-dependency C++17 `.safetensors` (single & sharded `model.safetensors.index.json`) + `config.json` inspector + MLX `Q4_G64` -> `Q4G64Block` weight-slice converter.
- `byte_ledger.hpp`, `model_runner.cpp` — End-to-end decode loop + auditable byte ledger (Modes 1–4) + `--load-safetensors <dir_or_file> [--layer-prefix <p>]` CPU parity inspector.
- `cpu_ref_test.cpp` — 59-test CPU parity, AL-4 hard-ban, safetensors/MLX loader, and JSON schema verification suite (normal + ASan/UBSan).
- `engine_host.mm` — Zero-Xcode macOS M1 Objective-C++ Metal verifier, single-command-buffer fused 1-layer decode harness (`--bench-layer`), `--load-safetensors` GPU parity runner, and mandatory M1 CI A/B hooks (with `--json`).

## Build & Run

### On Linux (CPU verification + static MSL/ObjC++ checks)
```bash
cd /workspace/engine
make CXX=clang++ check-metal   # Static syntax check all 7 .metal shaders
make CXX=clang++ check-host    # Static ObjC++ syntax check engine_host.mm
make CXX=clang++ test          # Run 59/59 CPU reference, Cycle 1 guard & safetensors tests
make CXX=clang++ test-asan     # Run 59/59 tests under ASan + UBSan
make CXX=clang++ run           # Run Modes 1/2/3/4 E2E decode + byte ledger
```

### On macOS Apple M1 (native Metal execution + M1 CI A/B hooks)
```bash
cd /workspace/engine
make m1 && ./engine_host                 # Full GPU-vs-CPU parity & microbench
make m1-ci-ab                            # Run all mandatory Cycle 1 M1 CI A/B hooks
./engine_host --ab-ternary-vs-q4         # #1 Ternary vs Q4_G64 vs MXFP4_G32
./engine_host --ab-mla-kv                # #11 q4_g64 vs mxfp4_g32 vs q8_g64 vs #9 FP16
./engine_host --ab-lm-head-gate          # #10a SVD (>=85% gate) vs #10b Ternary + Q4 Stage-2
./engine_host --m1-ci-ab --json          # All A/B hooks as one JSON object
make m1-bench-layer                      # Single-CB fused 1-layer decode + LM head bench (--json)
./engine_host --bench-layer --ctx 4096 --kv-fmt q4 --lm-mode 10a --active-k 3 --iters 20 --warmup 5 --json
./engine_host --load-safetensors /path/to/mlx-model --json
./model_runner --load-safetensors /path/to/mlx-model [--layer-prefix <prefix>]
```
