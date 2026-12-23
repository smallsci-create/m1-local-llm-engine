# Wave 5 Custom Algorithm Lab — Portfolio & Gate Ledger (`portfolio.md`)

**Owner:** Algorithm Chief (AL-0)  
**Project:** Apple M1 16 GB Local LLM (68.25 GB/s theoretical bandwidth; target 60–100 tok/s, 4K operating context)  
**Last updated:** 2026-12-23 04:59 PM EST (America/Detroit)  
**Primary target:** DeepSeek-V2-Lite-Chat-4bit-mlx (`DS`)  
**Secondary dense reference:** Qwen3-8B-4bit (`Qwen`)

---

## Gate Verdicts

```text
GATE A1 | PASS | evidence: /workspace/custom-algo-lab/bounds.md (+ Addendum 1 & 2, 3-tier efficiency bands, #9 exact 4K saving 40.0169%) | survivors: AL-2 [#1, #2], AL-3 [#9, #8 lw, #5, #6 Qwen-only] | killed: #4, #7, #6 DS@2K, #3 (quality)

GATE A1-C1 | PASS | evidence: /workspace/custom-algo-lab/bounds.md (§C1, zero code, single-number 2K/4K caps & roofline AI checks) | survivors: AL-2 [#10a/10b Two-Stage LM Head], AL-3 [#11 Split-Precision Quantized Latent MLA KV, FP16 accum + 16-head-shared dequant] | killed: #11 naive FP32+per-head dequant (roofline)

GATE A5-C1 (CPU) | PASS (CONDITIONAL, PENDING_M1) | evidence: /workspace/custom-algo-lab/heldout_report.md (seal INTACT 8/8 pre/post-A5, MANIFEST 91dd3a86...) | cleared for /workspace/engine/ wiring & M1 CI prep: #1 Ternary (kv_b Q4/MXFP4), #2 2:4 (fallback), #9 Absorbed MLA, #5 Adaptive Top-K (fixed/clamped p_thresh + C=9), #8 kv_lightweight_proj, A4 Safe Stack (483.48 MB/tok), #10b Ternary LM Head (unconditional CPU pass), #10a r=256 SVD LM Head (gated on real lm_head SVD energy >=85%), #11 Quantized Latent MLA KV (q8_g64 unconditional; q4_g64/mxfp4_g32 22/22 needle PASS, M4 dPPL vs q8_g64 on M1) | KILLED_BY_ADVERSARIAL: #8 kv_omit (FAIL_KV_COHERENCE), #8 kv_stale_copy (FAIL_KV_COHERENCE), #5 unclamped EMAThresholdController (collapses on MR-005 phase-shift) | next: handed to Metal Kernel Engineer, Skeptic, and Integrator; zero candidates promoted to MEASURED_M1 / CI_MEASURED_M1 / PROMOTE-CANDIDATE
```

---

## 1. Wave 5 Portfolio Table (All Seeds + Cycle 1)

All Linux CPU verifications are strictly labeled `CPU_VERIFIED`; all M1 timings, 20-run 2-day CoV `< 5%`, and real-checkpoint M4 `dPPL <= +3%` remain `PENDING_M1`.

| # | Mechanism | Owner | Cap (2K / 4K) | AL-4 A5 CPU Verdict | Ruling & Engine / M1 Constraints |
|---|---|---|---|---|---|
| 1 | LUT / bit-serial 1.58-bit GEMV | AL-2 | 65.8% / 44.4% (vs base) | **`CPU_VERIFIED` PASS** (96/96 shapes, 2.55% shrink) | **HAND TO ENGINE.** Keep `kv_b` Q4/MXFP4. M1 CI A/B vs Q4/MXFP4 (RegLUT risk). |
| 2 | 2:4 structured sparsity (3.50 bpw) | AL-2 | 16.8% / 12.5% (vs base) | **`CPU_VERIFIED` PASS** (96/96 shapes, 15.65% shrink) | **FALLBACK TO #1.** Mutually exclusive with #1. |
| 3 | Low-rank binary factorization | AL-2 | 104.8% / 65.7% (byte) | — | **KILL ON QUALITY** (pre-check). |
| 4 | Tropical (min-plus) attention | — | 0.0% / 0.0% | — | **KILL** (FLOPs-only). |
| 5 | Adaptive top-K MoE (`K_avg=3`) | AL-3 | 24.2% / 17.8% (vs base) | **`CPU_VERIFIED` CONDITIONAL PASS** (36 worst-case traces, 37.07% shrink) | **HAND TO ENGINE.** **BAN** unclamped `EMAThresholdController` (collapses on `MR-005`). Use fixed calibrated `p_thresh` (or clamped `p_min`) + EXP-005 `C=9` if speculating. |
| 6 | Retrieval-augmented skip | AL-3 | 0.0% / 7.3% (Qwen: 87.5%) | — | **KILL on DS @ 2K**; PARKED on DS @ 4K; SURVIVE on Qwen dense only. |
| 7 | Cross-request KV cache reuse | — | 0.0% / 0.0% | — | **KILL (for decode)** (prefill-only). |
| 8 | Dynamic layer skip (25%: 7/27 DS) | AL-3 | 32.2% / 32.8% (vs base) | **`kv_lightweight_proj`: `CPU_VERIFIED` PASS** (22/22 probes, 27/27 slots, 1.7% shrink); **`kv_omit` & `kv_stale_copy`: `KILLED_BY_ADVERSARIAL`** | **HAND TO ENGINE (`kv_lightweight_proj` ONLY + absolute RoPE).** NEVER wire `kv_omit` or `kv_stale_copy`. Real 2K/4K text needle `>=95%` `PENDING_M1`. |
| 9 | Absorbed Latent MLA KV (`576` FP16) | AL-3 | 34.8% / **66.7%** (vs base) | **`CPU_VERIFIED` PASS** (76/76 seq_lens `1..4097`, 0.00% shrink) | **IN ENGINE.** Mandatory 4K KV lever; lossless algebra. |
| **10a (C1)** | Two-Stage LM Head (`r=256` Q4 SVD + Q4 top-2048, `17.40 MB/tok`) | AL-2 | **+23.05% / +20.80%** (on safe stack) | **`CPU_VERIFIED` CONDITIONAL PASS** (8/8 shapes `0.0`; passes power-law `D_KL=0.00974`, collapses on flat MP) | **HAND TO ENGINE (GATED).** Gate on real `lm_head.weight` SVD top-256 energy `>= 85%` on M1; else **KILL** & ship `10b`. Use zero-cost hybrid logits. |
| **10b (C1)** | Two-Stage LM Head (EXP-010 Ternary + Q4 top-2048, `47.62 MB/tok`) | AL-2 | **+16.12% / +14.55%** (on safe stack) | **`CPU_VERIFIED` PASS** (8/8 shapes `0.0`; passes power-law, moderate, AND flat MP `D_KL=0.03044`) | **HAND TO ENGINE (ROBUST FALLBACK).** Spectrum-invariant; ship if `10a` misses SVD energy gate. |
| **11 (C1)** | Split-Precision Quantized Latent MLA KV (`Q4_G64`/`MXFP4_G32`/`Q8_G64` `c_KV` + `FP16 k_pe`) | AL-3 | **+7.42% / +14.25%** (`Q4_G64` on safe stack) | **`q8_g64`: UNCONDITIONAL PASS** (76/76 + 22/22 needle); **`q4_g64`/`mxfp4_g32`: PASS** (22/22 needle 100%, 4-bit noise flagged for M4 dPPL) | **HAND TO ENGINE.** Mandatory **16-head-shared `c_KV` TG dequant + FP16 inner accum**. M1 CI A/B: `q4_g64` vs `mxfp4_g32` vs `q8_g64` vs `#9 FP16`. |

---

## 2. Combined Stack Roofline Trajectory (4K Operating Context, `PENDING_M1`)

| Configuration | 4K B/tok | 100% Spec (68.25 GB/s) | 67.0% Baseline (45.73 GB/s) | 54.0% Band (`PENDING_M1`) | 43.6% Band (`PENDING_M1`) |
|---|---|---|---|---|---|
| DS baseline (decompressed KV) | 2,511.59 MB | 27.17 tok/s | 18.21 tok/s | 14.67 tok/s | 11.85 tok/s |
| Safe stack (`#9 + #1(kv_b Q4) + #5 + #8 lw`) | 483.48 MB | 141.16 tok/s | 94.58 tok/s | 76.23 tok/s | 61.55 tok/s |
| **Safe stack + #10a + #11 (`q4_g64`)** | **322.62 MB** | **211.55 tok/s** | **141.74 tok/s** | **114.24 tok/s** | **92.24 tok/s** |
| **Safe stack + #10b + #11 (`q4_g64`)** | **352.84 MB** | **193.43 tok/s** | **129.60 tok/s** | **104.45 tok/s** | **84.34 tok/s** |
| Fallback stack (Q4 shared experts) | 638.68 MB | 106.86 tok/s | 71.60 tok/s | 57.70 tok/s | 46.59 tok/s |
| **Fallback + #10a + #11 (`q4_g64`)** | **477.83 MB** | **142.83 tok/s** | **95.70 tok/s** | **77.13 tok/s** | **62.28 tok/s** |

---

## 3. M1 Hardware Risk Register & Cycle 2 Seed

1. **Ternary Unpack / ALU Risk (`RegLUT` arXiv:2612.08817 & `llama.cpp` PR #35093):** Mandatory M1 CI A/B benchmark of `#1` Ternary vs `Q4_G64` / `MXFP4_G32`. **Cycle 2 Seed (#12, next for AL-1):** Non-LUT power-of-2 shift-mask 2-bit / 3-bit GEMV (zero base-3 div/mod, zero LUT bank conflicts) as an ALU-efficient hedge.
2. **Base-M1 `q4_0` MLA KV Regression Risk:** Mandatory M1 CI A/B benchmark of `#11 q4_g64` (16-head-shared TG dequant + FP16 inner) vs `q8_g64` (`AI=51.81`) vs `#9 FP16`.
3. **100% Unified-Memory Residency Rule:** Stay strictly `< 11.5 GB` GPU-wireable RAM (avoid community-survey 39.7 → 7.9 tok/s expert-spill cliff; `PENDING_M1`).
