# 4-Stage 2-Minute (120.00 s) End-to-End Budget Allocator — Base Apple M1 (16 GB)

> **HARDWARE STATUS: `PROJECTED / PENDING_M1`**
> No physical Apple M1 machine was measured. Every latency, throughput, and wall-clock figure below is an exact deterministic projection produced by `/workspace/architecture/budget_2min.py` (zero ranges). Real M1 measurements plug directly into `budget_2min.py` via CLI flags (`--ssd-seq-gbs`, `--ssd-mmap-gbs`, `--jit-sec`, `--metallib-sec`).

## 1. Hardware & Stage Model Assumptions (`PROJECTED / PENDING_M1`)

| Parameter | Exact Pinned Value | Notes |
|---|---:|---|
| Hard User Wall-Clock Budget | `120.00 s` | End-to-end from cold launch to final token |
| Apple M1 Peak Unified Memory BW | `68.2500 GB/s` | Decimal GB (1 GB = 1,000,000,000 B) |
| Bandwidth Sensitivity Band 1 (67.0%) | `45.7275 GB/s` | Optimistic achieved decode bandwidth |
| Bandwidth Sensitivity Band 2 (54.0%) | `36.8550 GB/s` | Base achieved decode bandwidth |
| Bandwidth Sensitivity Band 3 (43.6%) | `29.7570 GB/s` | Conservative achieved decode bandwidth |
| Apple M1 8-Core GPU FP16 Peak | `5.2000 TFLOPS` | Paired at 50.0% (`2.600`), 35.0% (`1.820`), 25.0% (`1.300 TFLOPS`) |
| Stage 1 — Cold Load: `mmap_warm` | `0.15 s` | Weights resident in macOS unified page cache; header bind only |
| Stage 1 — Cold Load: `stream_seq` | `Wt_GB / 2.80 GB/s` | Sequential read from M1 1 TB SSD (`--ssd-seq-gbs 2.80`) |
| Stage 1 — Cold Load: `mmap_cold` | `Wt_GB / 1.80 GB/s` | Cold-SSD demand-paging fault-in (`--ssd-mmap-gbs 1.80`) |
| Stage 2 — Cold Compile: `jit` | `6.50 s` | Runtime Metal shader JIT compilation (`--jit-sec 6.50`) |
| Stage 2 — Cold Compile: `metallib` | `0.25 s` | Precompiled `.metallib` binary load (`--metallib-sec 0.25`) |
| Stage 3 — Prefill | `Exact FLOPs / Achieved_TFLOPS` | `2 * active_body_params * N + 2 * lm_head + causal_attn_flops(N) + ssm_flops(N)` |
| Stage 4 — Decode | `Exact Integrated Bytes / Achieved_BW` | Integrates exact KV growth over `t = N_prompt .. N_prompt + N_gen - 1` |

## 2. Stage 1 (Cold Load) & Stage 2 (Cold Compile) Latency Table (`PROJECTED / PENDING_M1`)

| Model | Weight RAM (GB) | `mmap_warm` (s) | `stream_seq` (s) | `mmap_cold` (s) | Cold-Start (`mmap_cold + JIT`) | Opt-Cold (`stream_seq + .metallib`) | Warm-Steady (`mmap_warm + .metallib`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `ds_v2_lite_decomp` | 8.8351 | 0.15 | 3.16 | 4.91 | **11.41 s** | **3.41 s** | **0.40 s** |
| `ds_v2_lite_mla_fp16` | 8.8351 | 0.15 | 3.16 | 4.91 | **11.41 s** | **3.41 s** | **0.40 s** |
| `lfm2_8b_a1b` | 4.6914 | 0.15 | 1.68 | 2.61 | **9.11 s** | **1.93 s** | **0.40 s** |
| `granite_4_h_tiny` | 3.9036 | 0.15 | 1.39 | 2.17 | **8.67 s** | **1.64 s** | **0.40 s** |
| `mamba2_2.7b_fp32state` | 1.5209 | 0.15 | 0.54 | 0.84 | **7.34 s** | **0.79 s** | **0.40 s** |
| `qwen3_8b_dense` | 4.6077 | 0.15 | 1.65 | 2.56 | **9.06 s** | **1.90 s** | **0.40 s** |

## 3. Stage 3 (Prefill) Compute Time at 2K & 4K (`PROJECTED / PENDING_M1`)

| Model | 2K @ 50.0% (2.60 TF) | 2K @ 35.0% (1.82 TF) | 2K @ 25.0% (1.30 TF) | 4K @ 50.0% (2.60 TF) | 4K @ 35.0% (1.82 TF) | 4K @ 25.0% (1.30 TF) |
|---|---:|---:|---:|---:|---:|---:|
| `ds_v2_lite_decomp` | 3.75 s | 5.36 s | 7.50 s | 7.94 s | 11.35 s | 15.89 s |
| `ds_v2_lite_mla_fp16` | 3.75 s | 5.36 s | 7.50 s | 7.94 s | 11.35 s | 15.89 s |
| `lfm2_8b_a1b` | 2.28 s | 3.26 s | 4.56 s | 4.64 s | 6.63 s | 9.28 s |
| `granite_4_h_tiny` | 2.15 s | 3.07 s | 4.29 s | 4.33 s | 6.19 s | 8.66 s |
| `mamba2_2.7b_fp32state` | 4.25 s | 6.07 s | 8.50 s | 8.50 s | 12.15 s | 17.01 s |
| `qwen3_8b_dense` | 11.42 s | 16.31 s | 22.84 s | 23.79 s | 33.98 s | 47.58 s |

## 4. Exact 4-Stage Break-Even Tables — Cold-Start (`mmap_cold + JIT`), Base Tier `54.0% BW (36.8550 GB/s) / 35.0% FP16` (`PROJECTED / PENDING_M1`)

For each token budget, we report exact total wall-clock seconds, `% of 120.00 s budget`, and `Decode % of run` (remainder is `Load + Compile + Prefill`).

### Prompt = 2,048 tokens (2K)

| Model | Load (s) | Compile (s) | Prefill (s) | Startup+Prefill (s) | $N_{\text{break-even}}$ (tok) | 500 tok Total (%120s / Dec%) | 1,000 tok Total (%120s / Dec%) | 2,000 tok Total (%120s / Dec%) | 3,000 tok Total (%120s / Dec%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ds_v2_lite_decomp` | 4.91 | 6.50 | 5.36 | **16.76** | **310.7** | 44.10 s (36.7% / 62.0% Dec) | 73.30 s (61.1% / 77.1% Dec) | 137.34 s (114.5% / 87.8% Dec) **OVER** | 208.89 s (174.1% / 92.0% Dec) **OVER** |
| `ds_v2_lite_mla_fp16` | 4.91 | 6.50 | 5.36 | **16.76** | **426.3** | 36.44 s (30.4% / 54.0% Dec) | 56.34 s (46.9% / 70.2% Dec) | 96.75 s (80.6% / 82.7% Dec) | 138.01 s (115.0% / 87.9% Dec) **OVER** |
| `lfm2_8b_a1b` | 2.61 | 6.50 | 3.26 | **12.36** | **503.4** | 24.64 s (20.5% / 49.8% Dec) | 37.00 s (30.8% / 66.6% Dec) | 61.98 s (51.6% / 80.1% Dec) | 87.29 s (72.7% / 85.8% Dec) |
| `granite_4_h_tiny` | 2.17 | 6.50 | 3.07 | **11.73** | **451.4** | 24.73 s (20.6% / 52.6% Dec) | 37.79 s (31.5% / 68.9% Dec) | 64.07 s (53.4% / 81.7% Dec) | 90.56 s (75.5% / 87.0% Dec) |
| `mamba2_2.7b_fp32state` | 0.84 | 6.50 | 6.07 | **13.42** | **265.8** | 38.66 s (32.2% / 65.3% Dec) | 63.90 s (53.3% / 79.0% Dec) | 114.39 s (95.3% / 88.3% Dec) | 164.87 s (137.4% / 91.9% Dec) **OVER** |
| `qwen3_8b_dense` | 2.56 | 6.50 | 16.31 | **25.37** | **204.4** | 87.73 s (73.1% / 71.1% Dec) | 151.09 s (125.9% / 83.2% Dec) **OVER** | 280.82 s (234.0% / 91.0% Dec) **OVER** | 414.54 s (345.4% / 93.9% Dec) **OVER** |

### Prompt = 4,096 tokens (4K)

| Model | Load (s) | Compile (s) | Prefill (s) | Startup+Prefill (s) | $N_{\text{break-even}}$ (tok) | 500 tok Total (%120s / Dec%) | 1,000 tok Total (%120s / Dec%) | 2,000 tok Total (%120s / Dec%) | 3,000 tok Total (%120s / Dec%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ds_v2_lite_decomp` | 4.91 | 6.50 | 11.35 | **22.76** | **328.0** | 57.77 s (48.1% / 60.6% Dec) | 94.66 s (78.9% / 76.0% Dec) | 174.06 s (145.1% / 86.9% Dec) **OVER** | 260.97 s (217.5% / 91.3% Dec) **OVER** |
| `ds_v2_lite_mla_fp16` | 4.91 | 6.50 | 11.35 | **22.76** | **553.6** | 43.30 s (36.1% / 47.4% Dec) | 64.06 s (53.4% / 64.5% Dec) | 106.20 s (88.5% / 78.6% Dec) | 149.19 s (124.3% / 84.7% Dec) **OVER** |
| `lfm2_8b_a1b` | 2.61 | 6.50 | 6.63 | **15.73** | **622.9** | 28.35 s (23.6% / 44.5% Dec) | 41.06 s (34.2% / 61.7% Dec) | 66.71 s (55.6% / 76.4% Dec) | 92.70 s (77.3% / 83.0% Dec) |
| `granite_4_h_tiny` | 2.17 | 6.50 | 6.19 | **14.86** | **561.5** | 28.08 s (23.4% / 47.1% Dec) | 41.37 s (34.5% / 64.1% Dec) | 68.10 s (56.7% / 78.2% Dec) | 95.05 s (79.2% / 84.4% Dec) |
| `mamba2_2.7b_fp32state` | 0.84 | 6.50 | 12.15 | **19.49** | **386.1** | 44.74 s (37.3% / 56.4% Dec) | 69.98 s (58.3% / 72.1% Dec) | 120.46 s (100.4% / 83.8% Dec) **OVER** | 170.95 s (142.5% / 88.6% Dec) **OVER** |
| `qwen3_8b_dense` | 2.56 | 6.50 | 33.98 | **43.04** | **324.7** | 109.50 s (91.3% / 60.7% Dec) | 176.96 s (147.5% / 75.7% Dec) **OVER** | 314.87 s (262.4% / 86.3% Dec) **OVER** | 456.79 s (380.7% / 90.6% Dec) **OVER** |

## 5. Full Sensitivity Matrix at 4K Gate Context — `67.0% / 54.0% / 43.6%` BW (`PROJECTED / PENDING_M1`)

| Model | Sensitivity Tier | Cold 500t (s) | Cold 1Kt (s) | Cold 2Kt (s) | Cold 3Kt (s) | Cold $N_{\text{be}}$ | Warm 1Kt (s) | Warm 3Kt (s) | Warm $N_{\text{be}}$ | 3Kt Fits 120s? |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `ds_v2_lite_decomp` | `67.0% BW / 50.0% FP16` | 47.57 | 77.30 | 141.30 | 211.35 | 345.7 | 66.30 | 200.34 | 150.7 | FAIL (>120s) |
| `ds_v2_lite_decomp` | `54.0% BW / 35.0% FP16` | 57.77 | 94.66 | 174.06 | 260.97 | 328.0 | 83.65 | 249.96 | 170.8 | FAIL (>120s) |
| `ds_v2_lite_decomp` | `43.6% BW / 25.0% FP16` | 70.66 | 116.35 | 214.70 | 322.33 | 317.8 | 105.34 | 311.32 | 191.0 | FAIL (>120s) |
| `ds_v2_lite_mla_fp16` | `67.0% BW / 50.0% FP16` | 35.91 | 52.64 | 86.61 | 121.25 | 583.9 | 41.63 | 110.24 | 252.6 | PASS Warm only |
| `ds_v2_lite_mla_fp16` | `54.0% BW / 35.0% FP16` | 43.30 | 64.06 | 106.20 | 149.19 | 553.6 | 53.05 | 138.18 | 286.6 | FAIL (>120s) |
| `ds_v2_lite_mla_fp16` | `43.6% BW / 25.0% FP16` | 52.74 | 78.45 | 130.64 | 183.89 | 536.2 | 67.44 | 172.88 | 320.7 | FAIL (>120s) |
| `lfm2_8b_a1b` | `67.0% BW / 50.0% FP16` | 23.92 | 34.16 | 54.83 | 75.78 | 674.9 | 25.45 | 67.08 | 248.1 | PASS (Cold & Warm) |
| `lfm2_8b_a1b` | `54.0% BW / 35.0% FP16` | 28.35 | 41.06 | 66.71 | 92.70 | 622.9 | 32.35 | 84.00 | 278.8 | PASS (Cold & Warm) |
| `lfm2_8b_a1b` | `43.6% BW / 25.0% FP16` | 34.02 | 49.75 | 81.53 | 113.72 | 587.8 | 41.04 | 105.01 | 310.0 | PASS (Cold & Warm) |
| `granite_4_h_tiny` | `67.0% BW / 50.0% FP16` | 23.66 | 34.37 | 55.91 | 77.64 | 609.5 | 26.10 | 69.37 | 222.2 | PASS (Cold & Warm) |
| `granite_4_h_tiny` | `54.0% BW / 35.0% FP16` | 28.08 | 41.37 | 68.10 | 95.05 | 561.5 | 33.10 | 86.78 | 249.3 | PASS (Cold & Warm) |
| `granite_4_h_tiny` | `43.6% BW / 25.0% FP16` | 33.71 | 50.17 | 83.27 | 116.66 | 528.9 | 41.90 | 108.39 | 276.9 | PASS (Cold & Warm) |
| `mamba2_2.7b_fp32state` | `67.0% BW / 50.0% FP16` | 36.19 | 56.54 | 97.23 | 137.92 | 389.5 | 49.59 | 130.97 | 218.8 | FAIL (>120s) |
| `mamba2_2.7b_fp32state` | `54.0% BW / 35.0% FP16` | 44.74 | 69.98 | 120.46 | 170.95 | 386.1 | 63.03 | 164.00 | 248.6 | FAIL (>120s) |
| `mamba2_2.7b_fp32state` | `43.6% BW / 25.0% FP16` | 55.62 | 86.88 | 149.41 | 211.94 | 389.5 | 79.94 | 204.99 | 278.4 | FAIL (>120s) |
| `qwen3_8b_dense` | `67.0% BW / 50.0% FP16` | 86.41 | 140.78 | 251.94 | 366.32 | 307.5 | 132.12 | 357.66 | 226.7 | FAIL (>120s) |
| `qwen3_8b_dense` | `54.0% BW / 35.0% FP16` | 109.50 | 176.96 | 314.87 | 456.79 | 324.7 | 168.30 | 448.13 | 259.6 | FAIL (>120s) |
| `qwen3_8b_dense` | `43.6% BW / 25.0% FP16` | 138.95 | 222.49 | 393.31 | 569.08 | 344.8 | 213.83 | 560.42 | 292.3 | FAIL (>120s) |

## 6. Marginal Wall-Clock Analysis: Startup Optimization vs. +10% / +25% Decode Speedup (4K Prompt, 54.0% BW) (`PROJECTED / PENDING_M1`)

- **Opt A (`Cold-Start -> Opt-Cold`):** Replace cold `mmap` fault-in + Metal JIT with sequential SSD read + precompiled `.metallib`.
- **Opt B (`Cold-Start -> Warm-Steady`):** Keep weights resident in unified page cache (`mmap_warm`) + precompiled `.metallib`.
- **Decode +10% / +25%:** Exact seconds saved by raising decode tok/s by +10% (`T_dec * (1 - 1/1.10)`) or +25% (`T_dec * 0.20`).

| Model | Save Opt A (s) | Save Opt B (s) | +10% @ 500t | +25% @ 500t | +10% @ 1Kt | +25% @ 1Kt | +10% @ 2Kt | +25% @ 2Kt | +10% @ 3Kt | +25% @ 3Kt | Opt A Beats +10% Up To |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `ds_v2_lite_decomp` | **8.00** | **11.01** | 3.18 | 7.00 | 6.54 | 14.38 | 13.76 | 30.26 | 21.66 | 47.64 | **>1,000 tok** |
| `ds_v2_lite_mla_fp16` | **8.00** | **11.01** | 1.87 | 4.11 | 3.75 | 8.26 | 7.59 | 16.69 | 11.49 | 25.29 | **>2,000 tok** |
| `lfm2_8b_a1b` | **7.18** | **8.71** | 1.15 | 2.52 | 2.30 | 5.06 | 4.63 | 10.20 | 7.00 | 15.39 | **>3,000 tok** |
| `granite_4_h_tiny` | **7.02** | **8.27** | 1.20 | 2.65 | 2.41 | 5.30 | 4.84 | 10.65 | 7.29 | 16.04 | **>2,000 tok** |
| `mamba2_2.7b_fp32state` | **6.55** | **6.94** | 2.29 | 5.05 | 4.59 | 10.10 | 9.18 | 20.19 | 13.77 | 30.29 | **>1,000 tok** |
| `qwen3_8b_dense` | **7.16** | **8.66** | 6.04 | 13.29 | 12.17 | 26.78 | 24.71 | 54.37 | 37.61 | 82.75 | **>500 tok** |

### Strategic Takeaways
1. **For fast hybrids (`LFM2-8B-A1B`, `Granite-4.0-H-Tiny`), startup + prefill dominates short/medium turns:** At 4K prompt Cold-Start (54.0% BW), $N_{\text{break-even}} = 622.9$ tokens (`LFM2-8B-A1B`) and $561.5$ tokens (`Granite-4.0-H-Tiny`). For a 500-token response, startup + prefill is **55.5%** of `LFM2`'s wall-clock time (`15.73 s` of `28.35 s`).
2. **Precompiled `.metallib` + sequential SSD load (Opt A) beats +10% decode optimization all the way past 3,000 tokens on `LFM2-8B-A1B`** (`7.18 s` vs `7.00 s`), and beats **+25% decode optimization** through 1,000+ generated tokens (`7.18 s` vs `5.06 s`).
3. **Warm residency turns a 120s budget FAIL into a PASS for `DeepSeek-V2-Lite #9 Latent MLA`:** At 4K prompt, 3,000 generated tokens, 67.0% BW, Cold-Start takes `121.25 s` (**FAIL**), while Warm-Steady (`mmap_warm + .metallib`, `-11.01 s`) takes `110.24 s` (**PASS**).
4. **Only `LFM2-8B-A1B` and `Granite-4.0-H-Tiny` clear the 120.00 s budget for 4K prefill + 3,000 generated tokens across all three bandwidth sensitivity bands** (`75.78 s / 92.70 s / 113.72 s` for `LFM2-8B-A1B` Cold-Start).
5. **Calibration Hook (`EXP-030`):** Once M1 hardware is available, measure the 4 stages directly and pass `--ssd-seq-gbs`, `--ssd-mmap-gbs`, `--jit-sec`, and `--metallib-sec` to `python3 /workspace/architecture/budget_2min.py`.
