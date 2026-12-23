# Wave 5 Custom Algorithm Lab — Sealed Held-Out Adversarial Evaluation Report (`heldout_report.md`)

**Owner:** Adversarial Evaluator (AL-4)  
**Project:** Apple M1 16 GB Local LLM (base M1, 68.25 GB/s theoretical bandwidth; 4K operating context)  
**Updated:** 2026-12-23 04:55 PM EST (America/Detroit)  
**Phase:** Cycle 1 CPU-Side A5 Sealed Held-Out Verification (`#1`, `#2`, `#5`, `#8`, `#9`, A4 Composed Stack, `#10a/#10b`, `#11`)  
**Raw artifacts:** `/workspace/custom-algo-lab/a5_results/` (outside `heldout/`)

---

## 1. Seal Integrity & Provenance Governance

- **Pre-A5 seal check:** `status=INTACT | files=8` (`MANIFEST.sha256`: `91dd3a8689a59f98f2727676e41c84c0cec5dfbf261d2ae3871d32a839afea28`, sealed `2026-12-23 02:35:02 PM EST`)
- **Post-A5 seal check:** Verified `status=INTACT | files=8` (zero modifications to `/workspace/custom-algo-lab/heldout/` or any inventor code).
- **Strict Label Honesty:**
  - All runs in this report executed on **Linux x86_64 CPU** (GCC C++17 `-O3` and NumPy `2.5.5`) against the actual prototype implementations on disk.
  - Passing CPU checks are labeled **`CPU_VERIFIED`** (never `MEASURED_M1`, `CI_MEASURED_M1`, or `PROMOTE-CANDIDATE`).
  - Failed modes are labeled **`KILLED_BY_ADVERSARIAL`** / **`FAIL_KV_COHERENCE`** / **`FAIL_SPECTRUM`**.
  - Base Apple M1 (68.25 GB/s) hardware timing, `N >= 256` × 20-run × 2-Detroit-calendar-day `CoV < 5%` stability, real-checkpoint M4 `dPPL <= +3%`, real-checkpoint 2K/4K text-generation needle exact-match (`>= 95%`), and real DeepSeek-V2-Lite `lm_head.weight` SVD energy remain explicitly **`PENDING_M1`**.

---

## 2. Cycle 1 CPU-Side A5 Verdicts Summary

| Cand | Mechanism | Held-Out Shapes / Correctness (`atol/rtol <= 1e-2`) | Worst-Case Proxy Shrinkage (Kill > 50%) | KV-Coherence / Adversarial Stress | CPU A5 Verdict | M1 Hardware / M4 Status |
|---|---|---|---|---|---|---|
| **#1** | Bit-Serial / LUT 1.58-bit Ternary GEMM (`ternary_lut_gemm.h`) | **96/96 unique shapes PASS** (199 held-out + 12 ref, `M=1..8`); `worst_abs=5.22e-4`, `tg_fail=0`; 8/8 std edge cases PASS | **2.55%** (`K>=512`, max `1.7714 bpw` at `HS-013 K=3071`) | `HN-06b` caveat: FP16 LUT overflows if `|x| >= 21,835` (`25k` -> Inf; safe for post-RMSNorm) | **`CPU_VERIFIED` (PASS)** — keep `kv_b` Q4/MXFP4 | `PENDING_M1` |
| **#2** | 2:4 Structured Sparse Q4G64 GEMV (`sparse_2to4_q4.h`) | **96/96 unique shapes PASS**; `inv_fail=0`, `worst_abs=1.72e-6`, `worst_comb=6.54e-5`; 8/8 edge cases PASS | **15.65%** (`K>=512`, max `3.6565 bpw` at `HS-006 K=1409`) | Clean on negative scales/bias, zero rows, 50× outliers, `M=1..8` | **`CPU_VERIFIED` (PASS — fallback to #1)** | `PENDING_M1` |
| **#9** | Absorbed Latent MLA KV (`absorbed_mla.py`) | **76/76 PASS** (19 seq_lens `1..4097` × `M=1,2,4,8`, explicit+fused, `worst_abs=2.98e-8`); non-pow2 PASS; DS FP16 2K/4K edges **4/4 PASS** (`<=4.27e-4`) | **0.00%** at 4K+1 (`4097` cap `+66.7%`) | Needle `kv_b` Q4 `min_cos=0.9949` vs ternary `0.8671` (confirms `kv_b` MUST NOT be ternarized) | **`CPU_VERIFIED` (PASS — mandatory 4K lever)** | `PENDING_M1` |
| **#5** | Adaptive Top-K MoE (`adaptive_topk_moe.py`) | Tested on **all 36 deterministic 512-step traces** (`moe_routing_worstcase.json`) | **37.07%** on DS flat saturation (`MR-001/003/004/006`: `K_fix=4.0`, 4K cap `11.20%` vs `17.80%`) | **Flags:** EMA controller collapses on `MR-005` phase-shift (`p=0.15`, `K=1.0`); `M=4/8` disjoint unions hit `23.5–48.0` experts (EXP-005 `C=9` required if speculating) | **`CPU_VERIFIED` (CONDITIONAL PASS — fixed `p_thresh` + `p_min` floor)** | `PENDING_M1` |
| **#8** | Dynamic Layer Skip — **`kv_omit`** & **`kv_stale_copy`** | `kv_omit` drops decode KV slots (`9/27`); `kv_stale_copy` overwrites with stale KV | — | **22/22 probe FAIL:** `kv_omit` `sk_K_cos=0.0000`, breaks 2K/4K alignment; `kv_stale_copy` `sk_K_cos=0.2909` | **`KILLED_BY_ADVERSARIAL` (`FAIL_KV_COHERENCE`)** | **KILLED** |
| **#8** | Dynamic Layer Skip — **`kv_lightweight_proj`** | **22/22 probes + full 2K/4K slot alignment PASS** (`27/27` slots, `2048->2052`, `4096->4100`) | **1.7%–3.6%** vs `kv_omit` (DS lat 4K `30.90%` vs `31.43%`) | Skipped-layer K/V cos `0.8861/0.8934`; no boilerplate exploit (`skip_tech=0.260`, `skip_boil=0.261`); 10 non-cacheable traps audited | **`CPU_VERIFIED` (PASS structural KV coherence)** | `PENDING_M1` (real 2K/4K text needle `>=95%`) |
| **A4** | Composed Safe Stack (`#9+#1(kv_b Q4)+#5+#8 lw`) | `ledger_check()` exact; 4K `483.48 MB/tok` (`+419.48%`) | **8.53%** at worst-case MoE `K=4.0` (`519.22 MB/tok`, `+383.72%`); **22.48%** even at full `K=6.0` (`590.71 MB/tok`) | Survives worst-case MoE + 4K+1 (`4097`) well under 50% shrinkage kill rule | **`CPU_VERIFIED` (PASS)** | `PENDING_M1` |
| **#11** | Quantized Latent MLA KV — **`q8_g64`** (`672 B/L/tok`) + `#8 lw` | **76/76 PASS** (`1..4097` × `M=1..8`, odd `hidden=131`, `worst_abs=3.29e-3`, `min_cos=0.99995`); **4/4 heavy-tailed PASS**; unaligned `dc=513` cleanly rejected | **0.00%** byte footprint drift (exact `672 B/L/tok`) | **22/22 KV-coherence needle + `#8 kv_lightweight_proj` PASS: 100.0% exact match**, `min_cos=0.99994`, `worst_abs=2.03e-4` | **`CPU_VERIFIED` (UNCONDITIONAL PASS)** | `PENDING_M1` |
| **#11** | Quantized Latent MLA KV — **`q4_g64`** (`416 B`) & **`mxfp4_g32`** (`400 B`) + `#8 lw` | Exact bytes (`416/400 B/L/tok`), zero NaN/Inf, `min_cos=0.9951/0.9899`; 4-bit quant noise exceeds strict `1e-2` on 11/76 (`q4`) & 14/76 (`mxfp4`) short-ctx + 50× outlier (`max_abs=0.030/0.069`) | **0.00%** byte footprint drift | **22/22 KV-coherence needle + `#8 kv_lightweight_proj` PASS: 100.0% exact match (zero degradation)**, `min_cos=0.9957/0.9927`, `worst_abs=2.10e-3/2.59e-3` | **`CPU_VERIFIED` (PASS needle/bytes; 4-bit noise flagged for M4 dPPL arbitration vs `q8_g64`)** | `PENDING_M1` |
| **#10b** | Two-Stage LM Head — **EXP-010 Ternary Coarse + Q4 Stage-2** (`47.62 MB/tok`, `-59.63%`) | **8/8 odd/prime/boundary shapes × `M=1..8` PASS (`worst_abs=0.0`)**; 3/3 edge cases PASS (`0.0`); exact `47,620,096 B` | **0.00%** Stage-2 error | **Hybrid logits PASS power-law, moderate, AND flat high-entropy MP spectra** (flat MP: `recall 100.0%`, `top1 100.0%`, `D_KL 0.03044 <= 0.035`). Caveat: 50× outlier tail `D_KL=0.734` | **`CPU_VERIFIED` (PASS — robust full-rank fallback)** | `PENDING_M1` |
| **#10a** | Two-Stage LM Head — **`r=256` SVD Q4 Coarse + Q4 Stage-2** (`17.40 MB/tok`, `-85.25%`) | **8/8 held-out shapes PASS (`worst_abs=0.0`)**; exact `17,399,808 B` | **0.00%** Stage-2 error | **PASSES power-law LLM spectrum** (`r`-energy `93.6%`: `top1 100.0%`, `D_KL 0.00974`); **COLLAPSES on moderate (`54.5%` -> `top1 80.5%`, `D_KL 0.0559`) & flat MP (`12.5%` -> `top1 24.2%`, `D_KL 0.1084`)** | **`CPU_VERIFIED` (CONDITIONAL — gated on real `lm_head.weight` SVD energy `>=85%` on M1; else KILL & ship `10b`)** | `PENDING_M1` |

---

## 3. Detailed Adversarial Findings

### 3.1 Immediate KILLs Issued in Cycle 1 A5
1. **Candidate #8 — `kv_omit` mode (`KILLED_BY_ADVERSARIAL | FAIL_KV_COHERENCE`):** Across the 22 sealed KV-coherence needle probes, skipping layers without writing KV drops decode-time needle KV slots to as few as **9/27 layers** (`sk_K_cos = 0.0000`, `sk_V_cos = 0.0000`) and breaks 2K/4K cache slot alignment (`2048 != 2052` at 2K, `4096 != 4100` at 4K). Must NEVER be wired into `/workspace/engine/`.
2. **Candidate #8 — `kv_stale_copy` mode (`KILLED_BY_ADVERSARIAL | FAIL_KV_COHERENCE`):** Overwrites skipped-layer KV slots with stale prior entries, degrading skipped-layer needle K/V cosine to **`0.2909 / 0.2981`**. Must NEVER be wired into `/workspace/engine/`.

### 3.2 Conditional / Guarded Passes (Actionable Constraints for Metal Kernel Engineer, Skeptic, Integrator)
1. **Candidate #10a (`r=256` SVD LM Head):** Verified on CPU that hybrid logits achieve **100.0% top-1 / `D_KL = 0.00974`** when `r=256` captures `>= 90%` spectral energy, but **collapse to 24.2% top-1 / `D_KL = 0.1084`** on flat/high-entropy spectra (whereas **#10b EXP-010 ternary** holds **100.0% top-1 / `D_KL = 0.03044`** even on flat spectra). **Hard M1 Gate:** Measure real DeepSeek-V2-Lite `lm_head.weight` top-256 SVD energy first on M1; if `< 85%` (or real M4 `dPPL > +3%`), immediately **KILL 10a** and promote **10b**.
2. **Candidate #11 (`q4_g64` & `mxfp4_g32` vs `q8_g64`):** All three formats pass **22/22 (100.0%, zero degradation)** on the `#11 + #8 kv_lightweight_proj` 2K/4K KV-coherence needle probe with exact byte footprints (`416 / 400 / 672 B/L/tok`) and zero NaN/Inf. However, 4-bit quantization noise on `q4_g64` (`max_abs = 0.039`) and `mxfp4_g32` (`max_abs = 0.069`) exceeds strict `1e-2` on 50× outlier channels and very short contexts (`L <= 7`), whereas `q8_g64` passes **76/76** and **4/4 heavy-tailed** within `3.29e-3`. **Hard M1 Gate:** Wire `q4_g64` primary with `q8_g64` fallback ready if real-checkpoint M4 `dPPL > +3%`.
3. **Candidate #5 (Adaptive Top-K MoE):** Fixed calibrated `p_thresh = 0.6656` survives worst-case flat saturation (`MR-001/003/004/006`) at **37.07% shrinkage** (`< 50%` kill rule, 4K cap `11.20%`). However, `EMAThresholdController` collapses to `K=1.0` (`p_thresh = 0.1498`) under `MR-005` phase-shift bursts, and `M=4/8` disjoint speculative unions hit `23.5–48.0` distinct experts. **Constraint:** Clamp `p_thresh >= p_min` (or use fixed calibrated `p_thresh`) and enforce EXP-005 `C=9` if speculating.
4. **Candidate #1 (Ternary LUT GEMM):** Keep `kv_b` at Q4/MXFP4 (confirmed independently by `#9` needle test: Q4 `min_cos = 0.9949` vs ternary `0.8671`). Document FP16 LUT activation range `|x| < 21,834` (`HN-06b` overflow check at `25,000`).

---

## 4. Mandatory `PENDING_M1` Gates (Before Any `PROMOTE-CANDIDATE` Ruling)

No candidate in this report is promoted to `MEASURED_M1`, `CI_MEASURED_M1`, or `PROMOTE-CANDIDATE`. On the **base Apple M1 (68.25 GB/s, rejecting M1 Pro/Max and M2–M5)**, every cleared candidate must pass:
1. **Hardware timing & stability:** `N >= 256` tokens × **20 runs** spanning **2 America/Detroit calendar days**, `CoV < 5%`, held-out delta `>= 5%` and `<= 50%` shrinkage vs in-distribution, 95% CI lower bound `> 0%`.
2. **Real-checkpoint M4 quality:** `dPPL <= +3%` on real DeepSeek-V2-Lite-Chat-4bit-mlx (including `#1` ternary shared-expert check, `#11 q4_g64` vs `q8_g64`, `#5` real router entropy, and `#10a` real `lm_head.weight` SVD energy check).
3. **Real-checkpoint 2K & 4K KV-coherence needle exact-match:** `>= 95%` exact match and zero degradation vs unskipped baseline across all 22 prompts in `/workspace/custom-algo-lab/heldout/kv_coherence_needle_probe.jsonl` for `#8 kv_lightweight_proj` and `#11 + #8 kv_lightweight_proj`.
4. **MLX #3852 `M >= 3` cliff verification:** Direct base-M1 timing comparison across `M = 1, 2, 3, 4, 5, 7, 8` for `#1` vs 4-bit baseline.

---

## 5. Verification Artifacts

- `/workspace/custom-algo-lab/a5_results/a5_cpp_output.txt` — C++ A5 results for `#1` & `#2` (96 unique shapes + edge cases)
- `/workspace/custom-algo-lab/a5_results/a5_python_results.json` & `a5_python_output.txt` — Python A5 results for `#9`, `#5` (36 MoE traces), `#8` (22 KV-coherence probes × 3 modes + full 2K/4K alignment), and A4 Composed Stack
- `/workspace/custom-algo-lab/a5_results/a5_cand10_cpp_output.txt` — C++ A5 results for `#10` byte accounting, odd/boundary shapes, and edge cases
- `/workspace/custom-algo-lab/a5_results/a5_cand10_11_results.json` & `a5_cand10_11_output.txt` — Python A5 results for `#11` (all 3 formats × 76 shapes + heavy-tailed + 22-probe `#11 + #8 kv_lightweight_proj`) and `#10a/#10b` hybrid-logit adversarial spectra
