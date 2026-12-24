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
2. **Candidate #11 (`q4_g64` & `mxfp4_g32` vs `q8_g64`):** All three formats pass **22/22 (100.0%, zero degradation)** on the `#11 + #8 kv_lightweight_proj` 2K/4K KV-coherence needle probe with exact byte footprints (`416 / 400 / 672 B/L/tok`) and zero NaN/Inf. However, 4-bit quantization noise on `q4_g64` (`max_abs = 0.039`) and `mxfp4_g32` (`max_abs = 0.069`) exceeds strict `1e-2` on 50× outlier channels and very short contexts (`L <= 7`), whereas `q8_g64` passes **76/76** and **4/4 heavy-tailed** within `3.29e-3`. **Hard M1 Gate (`PENDING_M1`):** Wire `q4_g64` primary with `q8_g64` fallback ready if real-checkpoint M4 `dPPL > +3%`.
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


---

## Cycle 2 — GATE A5-C2 CPU-Side Sealed Held-Out Adversarial Verification (`#13+#14`, `#18`, `#15`, `#16`)

**Appended:** 2026-12-24 ~00:02 UTC = 2026-12-23 ~07:02 PM EST (America/Detroit) · **Owner:** Adversarial Evaluator (AL-4)  
**Status:** **PARTIAL — wrapped up early under the owner freeze (7:00 PM EST).** Sub-checks not finished are listed in §C2-A5.7 and are **not** counted as passes.  
**Raw artifacts:** `/workspace/custom-algo-lab/a5_c2_results/` (outside `heldout/`)  
**Labels:** Linux CPU results are `CPU_VERIFIED` / `KILLED_BY_ADVERSARIAL`; all M1 timing, 20-run 2-day CoV < 5%, real-checkpoint quality and the LP-013 `r(4)` gate stay `PENDING_M1`. Nothing is promoted to `MEASURED_M1`, `CI_MEASURED_M1` or `PROMOTE-CANDIDATE`.

### C2-A5.1 Seal & integrity
- Pre-run: `seal_heldout.py --verify` → `status=INTACT | files=8`, `MANIFEST.sha256` `91dd3a8689a59f98f2727676e41c84c0cec5dfbf261d2ae3871d32a839afea28`.
- Post-run (wrap-up): `status=INTACT | files=8`, same manifest hash.
- Several background runs were killed by the box OOM killer (other workloads on the shared box), which is why some sweeps are incomplete.
- Files under `arithmetic/`, `structure/`, `bounds.md`, `portfolio.md` changed during the session (new `#20`/`#21` prototype files, `spectral_recon_results.json`, `cand16` metal, `bounds.md`, `portfolio.md`). AL-4 did not write to any of them; all AL-4 writes are under `a5_c2_results/` plus this appended section.

### C2-A5.2 `#13 + #14` Register-Resident Ternary GEMV + Multiply-Shift Decode — **PARTIAL: no failure found, held-out shape sweep UNFINISHED**

| Check | Result | Label |
|---|---|---|
| `(b*171)>>9`, `(b*57)>>9`, `(b*19)>>9`, `(b*203)>>14` vs `floor(b/3,9,27,81)`, all `b` in `0..255` | 0 / 0 / 0 / 0 mismatches | `CPU_VERIFIED` |
| 5-trit decode vs div/mod reference and round-trip, `b` in `0..242`; sequential vs direct, `0..255` | 0 mismatches | `CPU_VERIFIED` |
| Negative controls `(b*86)>>8`, `(b*43)>>7` | each fails 43/256 (matches `bounds.md`) | `CPU_VERIFIED` |
| Corrupted bytes `243..255` | all 13 decode with `t4 = +2` (outside `{-1,0,+1}`); integer-only, **no NaN/UB, no clamp**. Valid packing never emits these bytes. Injecting 15,274 corrupt bytes into packed weights gave 0 non-finite outputs. NaN/Inf scales propagate (1 NaN output), no crash. | `CPU_VERIFIED` (note: unclamped) |
| Numeric edge cases, `K=2053`, `N=257`, `M=1,4,8`: zero-scale groups, zero row, outlier x50, FP16-subnormal scales, `\|x\|~25000`, `\|x\|~60000`, alternating signs, negative weights, all-zero x, injected negative scales | all finite; worst combined error ratio 0.0359 (`M=8`, `\|x\|~25000`) ≤ 1.0, i.e. within `atol=rtol=1e-2` | `CPU_VERIFIED` |
| FP16 LUT overflow (`#1`) vs `#13+#14`, `K=2048`, `N=256`, `M=1,4,8` | `#1` FP16-LUT sim: all outputs non-finite at `\|x\| ≥ 25000` (256/1024/2048 outputs); `#13+#14`: 0 non-finite, rel L2 ≈ 1.2e-7 at 25000/30000/60000. **`#13+#14` removes the FP16 LUT overflow.** | `CPU_VERIFIED` |
| Folded Hadamard RMSNorm sign vs explicit-sign unfused reference, `D ∈ {2,4,16,32,64,128,256,512,1024,2048,4096,8192}` × 6 distributions (normal, Student-t3, outlier x50, ×2000, all-zero, sparse zeros) | **72/72 bit-exact** (0 differing FP16 outputs), 0 non-finite; dot-product invariance abs diff ≤ 4.9e-06 | `CPU_VERIFIED` |
| Non-power-of-2 `D` (1408, 2053, 3072) | `fwht_inplace_f32` has **no power-of-two guard**: ASan reports **heap-buffer-overflow** (read past end) at `reg_ternary_gemv.h:364`. Documented as power-of-two only; the Metal FWHT kernel caps `D` at 2048. Defect only if called with non-pow2 `D`. | defect flagged (CPU helper) |
| Byte accounting | packed+scales = `N * ceil(K/160) * 34 B` exactly for 5 shapes; `extra_bytes_vs_exp010 = 0` | `CPU_VERIFIED` |
| Static Metal audit (`reg_ternary_gemv_apple7.metal`) | `reg_ternary_gemv_m1` and `_mb4`: **zero `threadgroup` declarations (0 B)**; only TG arrays are in the optional FWHT kernel (`half s_buf[2048]` + `float s_sg[8]` = 4,128 B). No LUT/constant table arrays. No `simdgroup_matrix`, `bfloat`, mesh or tensor ops. `simd_sum` used once per output row. Register footprint (~29–34 regs claimed) and spill behavior **cannot be verified on Linux** → `PENDING_M1`. | static `CPU_VERIFIED`; spills `PENDING_M1` |
| **All 211 shapes (199 held-out + 12 reference), 5 distributions, CPU prototype + Metal-faithful FP16-activation simulation** | **UNFINISHED** — runs were too slow, then killed by OOM; output files empty. **No held-out shape verdict.** | UNFINISHED (freeze) |
| `M = 5, 7, 8` | `mb4` holds `lane_acc[4][32]` and the Metal kernel clamps `M` to 4, so `M>4` needs host chunking into ≤4-row slabs (re-reads weights). Not yet exercised on held-out shapes. | UNFINISHED |

**Verdict `#13+#14`:** No kill-level failure found in the completed checks. **Not cleared**: the held-out shape/multi-token sweep is unfinished. Provisional state: `CPU_VERIFIED (partial)`, held-out shapes `UNFINISHED`, M1 `PENDING_M1`.

### C2-A5.3 `#18` Sub-MoE Shared-Subspace Routed Experts (`r=256`, no residual)

**Byte accounting (independent):** `U_s` Q4_G64 = 19 × 4,864 × 4 × 36 = **13,307,904 B**; `C_e` per expert = 256 × (2×13 + 9) × 34 = **304,640 B** (uniform across all 64 experts); ×3 experts ×19 layers = **17,364,480 B**; total **30,672,384 B = 30.67 MB** at `K=3` (48.04 MB at `K=6`). `residual_bytes() = 0`; instantiated full-size DS layer measured the same totals. `sizeof(Q4G64Block)=36`. No hidden residual tensor found. Resident storage of all 64 experts = 383.75 MB.

**Fused down-basis collapse vs unfused per-expert reference (actual prototype code):** 18 shape configs (DS full 2048/1408/256; odd 2053/1409, 2047/1407/255, 1409/2053/257; `r` = 63, 64, 65, 71, 129, 255, 257, 320; `K` 1–8; `M` 1,2,3,4,5,7,8) × 4 input regimes = 72 cases: **70/72 PASS**. The 2 failures are `DS full K6 M8` and `dm=4097 K6 M5`, both in the heavy-tailed-weights + `x*30` regime: combined ratio 1.58 and 1.12 (element-wise `atol+rtol` exceedance on near-zero outputs) while rel L2 stayed ≤ 2.7e-06. `x*20000` edge: comb 1.30, rel L2 6.35e-07. Zero-x, zero router weights, negative router weights and duplicate expert ids all pass. Assessment: FP32 rounding at extreme magnitudes, not an algebra error.

**Spectral / SwiGLU reconstruction (independent, DS aspect E=64, d_model=2048, d_ff=1408, r=256, prototype quantizers via ctypes bridge; synthetic experts):**

| Regime | joint `E(r=256)` | rel Frob #18 | rel Frob ternary | Frob ratio | MoE-out cos #18 | MoE-out cos ternary | MoE-out rel L2 #18 / ternary |
|---|---:|---:|---:|---:|---:|---:|---:|
| high_sharing | 0.9499 | 0.4855 | 0.4356 | 1.114× | 0.6623 | 0.7270 | 0.7498 / 0.6868 |
| moderate | 0.8870 | 0.5351 | 0.4356 | 1.228× | 0.5680 | 0.7219 | 0.8187 / 0.6908 |
| weak | 0.5382 | 0.7525 | 0.4355 | 1.728× | 0.2942 | 0.7332 | 0.9558 / 0.6802 |
| independent_flat | 0.1918 | 0.9191 | 0.4355 | 2.110× | 0.0530 | 0.7232 | 0.9986 / 0.6909 |
| moderate, heavy-tailed weights | 0.8884 | 0.6938 | 0.5217 | 1.330× | 0.3519 | 0.5724 | 0.9483 / 0.8214 |
| high_sharing, heavy-tailed weights | 0.9499 | 0.6056 | 0.4746 | 1.276× | 0.5053 | 0.6804 | 0.8641 / 0.7332 |

Proxy top-1 agreement (random 512-way head) for #18: 0.125 / 0.083 / 0.021 / 0.000 across the four regimes vs ≈0.19 for ternary.

**Unfinished:** outlier-expert regime, the energy sweep (0.50–0.99) and the worst-case routing-trace runs did not complete (OOM).

**Verdict `#18`: `KILLED_BY_ADVERSARIAL` for training-free PTQ with no residual.** Even in the best regime (`high_sharing`, `E(r)=0.9499`) #18 is worse than plain per-expert EXP-010 ternary on every reconstruction metric (MoE-output cosine 0.662 vs 0.727), and it collapses as sharing weakens (cosine 0.053 on independent_flat), the same quality failure mode as killed `#3`. Real DeepSeek-V2-Lite routed-expert shared-subspace energy is unmeasured (`PENDING_M1`); revival would require a real-checkpoint `E(r=256)` above ~0.95 **plus** evidence that the resulting error is below the ternary baseline, or post-factorization healing. Bytes/algebra are correct; the kill is on quality.

### C2-A5.4 `#15` Expert-Capped Lookup Speculation

**KV physics guard:** `fp16_latent` accepted; `q4_g64`, `q4_latent`, `mxfp4_g32`, `q8_g64`, `q4_0`, `int4` rejected with `ValueError` (also `fp16`/`FP16_latent`, which is a strict-name issue, not a safety issue). `CPU_VERIFIED`.

**Routing under the union cap on the 18 DS (`E=64`) worst-case traces** (router probabilities synthesized so each row's top-6 equals the recorded trace set; 0 reproduction failures; `p_thresh=1.0` static top-6):

Pooled over DS traces, `R=4`, normal router temperature:

| Policy | mean unconstrained union | capped union | Row-0 exact | Row-0 mass kept | draft mass kept | Row-0 cos | draft cos | draft rel L2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `row0_protected` U=6 | 19.22 | 6.00 | **1.000** | **1.000** | 0.218 | **1.0000** | 0.9125 | 0.377 |
| `prob_sum` U=6 | 19.22 | 6.00 | 0.041 | 0.632 | 0.623 | 0.9776 | 0.9759 | 0.194 |
| `row0_protected` U=9 | 19.22 | 8.73 | 1.000 | 1.000 | 0.567 | 1.0000 | 0.9693 | 0.207 |
| `prob_sum` U=9 | 19.22 | 8.73 | 0.250 | 0.773 | 0.772 | 0.9902 | 0.9897 | 0.119 |

`R=8` windows, `row0_protected` U=6: Row-0 exact 1.000, draft mass kept 0.223, draft cos 0.9127. `prob_sum` U=6: Row-0 exact 0.037, Row-0 mass 0.467, Row-0 cos 0.9502.

By trace kind (`R=4`, normal, `row0_protected` U=6) draft mass kept: hotspot_collapse 0.783, phase_shift_burst 0.397, uniform_reference 0.096, saturation_100pct 0.018, spec_union_disjoint 0.016, **anti_lru_cyclic 0.000**. Row 0 exact = 1.000 in every kind. Draft cosines 0.8895–0.9732.

- **`row0_protected` confirmed as primary policy:** 0.0 Row-0 distortion in all 36 traces, both window widths, both temperatures.
- **`prob_sum` rejected:** it distorts the guaranteed Row 0 (exact on only 3.7–4.1% of capped batches at U=6; Row-0 expert mass kept ≈ 47–63%).
- Draft rows lose most of their expert mass on disjoint/saturated/anti-LRU unions (draft rel L2 ≈ 0.44). Draft rows are only committed when accepted, so this lowers acceptance rather than corrupting committed output, but it directly threatens `T_commit = 2.0`.

**Lookup acceptance on held-out prompts** (drafter = prototype `NgramLookupDrafter`, L=3; target = actual continuation; word-level and byte-level token proxies, no real tokenizer):

| Category | word-proxy `T_commit` | byte-proxy `T_commit` |
|---|---:|---:|
| long_context (6) | 2.155 | 3.119 |
| kv_noncacheable (10) | 2.192 | 3.082 |
| adversarial (4–6) | 2.044 | 2.104 |
| dense_technical (5) | 1.347 | 1.506 |
| moe_routing (34) | 1.119 | 1.340 |
| multilingual (9) | 1.032 | 1.537 |
| **all** | **1.428 (median 1.000, n=68)** | **1.844 (median 1.269, n=70)** |

AL-3 in-distribution synthetic `T_commit`: code_repetitive 3.288, rag_copy 2.308, structured_json 2.069, open_chat_high_entropy 1.000. Word-proxy held-out mean 1.428 vs in-distribution mean of the three structured workloads (2.555): committed-token gain above 1 shrinks from 1.555 to 0.428 = **72.5% shrinkage (> 50%)**. Against rag_copy alone (gain 1.308) the shrinkage is 67%. Byte-proxy gain 0.844 vs 1.555 = 45.7% shrinkage. Multilingual, dense technical (except JSON) and explicit-trace MoE prompts sit at `T_commit ≈ 1.0–1.35`. Caveat: token proxies and prompt-continuation targets are not real model generation.

**CPU parity of R-row FP16 latent-MLA verification vs sequential `#9` decode** (DS dims, held-out sequence lengths, R = 2, 4, 8, `fp16_inner` and `fp32`): **54/54 PASS** for seq_len ∈ {1, 7, 13, 31, 33, 63, 65, 255, 257}; worst combined ratio 0.0846; Row-0 causal isolation held in all. **Seq lengths ≥ 1023 (including 2K/4K) UNFINISHED** (killed by OOM / freeze). Metal-vs-CPU parity: `PENDING_M1`.

**LP-013 (`HF:2610.34440`) Metal dedup-bandwidth gate `r(4) = BW_dedup(4)/BW_single`: `PENDING_M1`** for M1 CI.

**Verdict `#15`: CONDITIONAL, not cleared.** `row0_protected` + FP16 KV guard verified. Held-out lookup acceptance shrinks > 50% versus AL-3's structured in-distribution workloads on the word proxy, so #15 cannot claim `T_commit = 2.0` on held-out traffic; it needs a workload gate (disable speculation when rolling acceptance is low) and real-tokenizer / real-model `T_commit` on M1 (`PENDING_M1`). Draft-row routing loss on worst-case unions is severe. Long-sequence parity unfinished.

### C2-A5.5 `#16` Cross-Token Routed-Expert Output-Vector Reuse

**Cache footprint (measured allocations, 19 layers × 64 experts = 1,216 entries):** `y_prev` output vectors = **4,980,736 B (4.98 MB)**; `x_prev` input keys = **4,980,736 B (4.98 MB)**; `norm_prev` 4,864 B; `last_step` 4,864 B; `valid` 1,216 B; **total allocated = 9,972,416 B (9.97 MB)**. `footprint_bytes()` returns 9,961,472 B (vectors only). **Weights cached = 0 B.** So "4.98 MB" is output vectors alone and "9.97 MB" is the real allocated cache including the input keys needed by the cosine gate.

**Byte / rho math (independent):** routed 107,235,370.598 B/tok; safe 4K stack 322,619,890.4832 B.

| rho | gross cap 4K | net cap 4K (8,192 B hit read) | conservative net cap 4K |
|---:|---:|---:|---:|
| 0.1433 | 5.0014% | **4.9785%** | 4.7739% |
| 0.3000 | 11.0762% | **11.0226%** | 10.8356% |

Break-even rho for a 5% safe-4K cap: gross 0.14326, net 0.14389, conservative 0.14947. Matches AL-3's `+4.98%` at `rho=0.1433` and `+11.0%` at `rho=0.30`.

**Quality vs rho (prototype re-run, 96 tokens × 4 layers; strict gates `D_KL ≤ 0.035` and `Top-1 ≥ 88%`; `raw`, `max_age=1`):**

| Stream | max rho meeting both quality gates | at rho ≥ 0.1433 | rho ≈ 0.30 point |
|---|---:|---|---|
| high_locality | **0.2465** (tau 0.97, KL 0.0030, Top-1 0.9245) | passes only at tau ≥ 0.97 | tau 0.96: rho 0.3229, KL 0.0053, **Top-1 0.8672 FAIL** |
| moderate_ar1 | **0.0981** (tau 0.85) < 0.1433 | 0 of 3 configs pass | tau 0.70: rho 0.3090, **KL 0.0484, Top-1 0.6406 FAIL** |
| phase_shift | **0.0564** (tau 0.85) < 0.1433 | 0 of 3 configs pass | tau 0.70: rho 0.2986, KL 0.0451, Top-1 0.6536 FAIL |
| low_locality | 0.0000 | never reuses | — |

`norm_scaled` gives identical results on these RMSNormed inputs.

**Unfinished:** held-out prompt-derived streams + sealed routing-trace streams (`a5c2_cand16_heldout.py`, output empty, killed by OOM) and the 22 KV-coherence needle probes, including the low-entropy boilerplate false-reuse question (`a5c2_cand16_needle.py`, never run). Needle integrity is therefore **not assessed**.

**Verdict `#16`: `KILLED_BY_ADVERSARIAL` under the strict quality gates.** Under `D_KL ≤ 0.035` and `Top-1 ≥ 88%`, rho ≥ 0.1433 is reachable only on the high-locality stream (max 0.2465), and the pinned `rho = 0.30` fails Top-1 even there (0.867 < 0.88). On moderate AR(1) and phase-shift streams the largest quality-compliant rho (0.098 / 0.056) is below the 0.1433 break-even, so the net cap falls under the 5% gate. The loose `tau ≈ 0.70` setting that reaches rho ≈ 0.30 on moderate AR(1) has KL ≈ 0.048 and Top-1 ≈ 64%, failing both gates. Held-out and needle checks remain unfinished, so this kill rests on the synthetic-stream evidence.

### C2-A5.6 Summary of Cycle 2 verdicts

| Candidate | Verdict | Basis |
|---|---|---|
| `#13+#14` | **PARTIAL — no failure found; NOT cleared** | decode, edge cases, LUT overflow, Hadamard, bytes, static audit done; **held-out 211-shape sweep unfinished**; non-pow2 FWHT OOB defect flagged |
| `#18` | **`KILLED_BY_ADVERSARIAL`** (PTQ, no residual) | worse than ternary even at `E(r)=0.9499`; real-checkpoint energy `PENDING_M1` |
| `#15` | **CONDITIONAL / not cleared** | `row0_protected` OK, `prob_sum` rejected; held-out acceptance shrinkage > 50% (word proxy); long-seq parity unfinished; LP-013 `r(4)` `PENDING_M1` |
| `#16` | **`KILLED_BY_ADVERSARIAL`** | cannot meet rho ≥ 0.1433 within `D_KL ≤ 0.035` / `Top-1 ≥ 88%` except partially on high-locality; rho 0.30 fails Top-1; held-out + needle unfinished |

### C2-A5.7 Unfinished sub-checks (freeze)
1. `#13+#14`: all 211 held-out/reference shapes × {normal, outlier x50, `|x|~25000`, alternating, Student-t3}, CPU prototype and Metal-faithful simulation, including `M=5,7,8` chunking.
2. `#18`: outlier-expert regime, energy sweep 0.50–0.99, worst-case routing traces.
3. `#15`: parity for held-out seq lengths ≥ 1023 (2K/4K).
4. `#16`: held-out prompt streams, sealed routing traces, 22 KV-coherence needle probes (boilerplate false-reuse).
5. All M1 items: timing, CoV, real-checkpoint quality, LP-013 `r(4)` — `PENDING_M1`.

### C2-A5.8 Cycle 3 requests (`#20a`, `#21`)
Not evaluated by AL-4 in this wrap-up: the owner freeze halts new Cycle 2/3 evaluation cycles until one real model produces verified text end-to-end through `/workspace/engine/`. Directories `a5_c3_results/` and `a5_c3b_results/` exist on disk from other activity; AL-4 issues no verdict on `#20a` or `#21`.

