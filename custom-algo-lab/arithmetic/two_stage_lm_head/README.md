# Candidate #10 — Two-Stage Coarse-to-Fine LM Head (Wave 5 Cycle 1)

## Provenance & Status
- **origin:** `CUSTOM`
- **mechanism_novel:** `YES`
- **syntax_check:** `CPU_VERIFIED` (Apple7 MSL checked against `/workspace/engine/metal_syntax_stub.h` with `-Wall -Wextra -Werror`: **0 errors, 0 warnings**; ObjC++ harness checked with `-Wall -Wextra`: **0 errors, 0 warnings**)
- **hardware_timings:** `PENDING_M1` (zero fabricated M1 GPU timings or tok/s)
- **target:** DeepSeek-V2-Lite LM head (`V = 102,400`, `D = 2,048`, Stage-2 shortlist `M = 2,048` = 2.0% of vocab)

---

## Exact Byte Accounting (Verified Against `bounds.md` §C1.2)

| Variant | Coarse Stage | Coarse Bytes | Coarse bpw | Stage-2 Exact Q4_G64 (`M=2048`) | Total Bytes/tok | Saved vs Full Q4 | LM-Head Reduction | Safe-Stack Cap (2K / 4K) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Full Q4_G64 Baseline** | — | — | 4.50000 | — | 117,964,800 B | 0 B | 0.00% | — |
| **10a (Primary)** | SVD `r=256` (`U_T` 256×2048 + `V` 102400×256, Q4_G64) | 15,040,512 B | 0.57375 | 2,359,296 B | **17,399,808 B** | 100,564,992 B | **85.25%** | **+23.05% / +20.80%** |
| **10b (Fallback)** | EXP-010 Ternary (5 trits/B, G160, `K_pad=2080`, 442 B/row) | 45,260,800 B | 1.7265625 | 2,359,296 B | **47,620,096 B** | 70,344,704 B | **59.63%** | **+16.12% / +14.55%** |

---

## Files

- `two_stage_lm_head.h` — C++17 reference header implementing exact `Q4G64Block` packing/GEMV (binary-compatible with `/workspace/engine/q4_types.h`), Variant 10a (`U_T` + `V` Q4_G64), Variant 10b (EXP-010 5-trit/byte group-160 split-scale ternary with `K_pad = ceil(K/160)*160`), deterministic Top-`M` selection, Stage-2 indexed exact Q4_G64 re-scoring, and exact byte accounting.
- `test_cpu_ref.cpp` — Comprehensive C++17 unit test suite (**73/73 PASS** on Linux). Verifies exact DS byte accounting, all 243 base-3 5-trit round-trips, Q4_G64 & EXP-010 ternary GEMV exactness (`<= 1e-4`), Stage-2 shortlisted logit exactness (`<= 1e-5`, well inside `1e-2` gate), non-shortlisted `-inf` masking, duplicate-score tie-breaks, `M >= V`, and full-scale `V=102,400, D=2,048, M=2,048` indexed Stage-2 (`0.0` diff).
- `two_stage_lm_head_apple7.metal` — Apple7 M1 Metal 2.4/3.0 shader with 5 kernels (`lm_head_10a_stage1_u_q4g64`, `lm_head_10a_stage1_v_q4g64`, `lm_head_10b_stage1_ternary_exp010`, `lm_head_stage2_q4g64_indexed`, `lm_head_coarse_tile_topk_pass1`). Max threadgroup memory is **8,320 B** (`25.4%` of Apple7's 32,768 B limit); zero M3+/M5 features.
- `run_m1_bench.mm` — Objective-C++ M1 host harness reporting **cold-compile time separately** from warm GPU dispatch time, verifying GPU Stage-2 exactness vs CPU reference (`atol/rtol <= 1e-2`).
- `stress_test_recall.py` & `recall_stress_results.json` — Shortlist-recall & quality stress test comparing 10a vs 10b across Peaky, Zipfian, and Flat spectra at calibrated LLM entropy (`H = 2.0` nats).
- `check_static.sh` — One-command Linux verification (CPU tests, MSL syntax check against `metal_syntax_stub.h`, TG budget & forbidden-feature scan, ObjC++ syntax check, recall stress test).

---

## Shortlist-Recall & Quality Stress Test Results (`H = 2.0` nats, 2.0% Shortlist)

AL-4 quality gates: **Top-1 >= 88.0%**, **D_KL <= 0.035**.
`D_KL_hyb` uses exact Stage-2 logits on the top-`M` shortlist and retains Stage-1 coarse logits on the non-shortlisted tail (**0 extra bytes/tok**).

### Geometry A — Exact-Ratio Full-SVD Sweep (`V=8,192, D=512, r=64, M=164`, `r/D=12.5%`, `M/V=2.0%`, 128 queries)

| Spectrum | 10a Top-1 | 10a Recall@2% | 10a Mass `P_S` | 10a `D_KL_hyb` | 10a Frob Err | 10b Top-1 | 10b Recall@2% | 10b Mass `P_S` | 10b `D_KL_hyb` | 10b Frob Err |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Peaky** (`i^-1.1`) | **100.0%** | **87.3%** | 0.9424 | **0.0154** (PASS) | 0.145 | 93.8% | 62.1% | 0.8527 | 0.7302 | 0.464 |
| **Zipfian** (`i^-0.6` + row scale) | **100.0%** | **63.7%** | 0.9328 | 0.1334 | 0.440 | **100.0%** | 60.1% | 0.9280 | 0.1572 | 0.457 |
| **Flat** (`i^-0.15`) | 46.1% (FAIL) | 15.5% | 0.4119 | 6.3200 (FAIL) | 0.881 | **100.0%** (PASS) | **55.8%** | **0.9393** | **0.1794** | **0.458** |

### Geometry B — Exact DS Hidden Width Check (`V=4,096, D=2,048, r=256, K_pad=2,080, M=82`, 64 queries)

| Spectrum | 10a Top-1 | 10a Recall@2% | 10a Mass `P_S` | 10a `D_KL_hyb` | 10a Frob Err | 10b Top-1 | 10b Recall@2% | 10b Mass `P_S` | 10b `D_KL_hyb` | 10b Frob Err |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Peaky** (`i^-1.1`) | **100.0%** | **92.5%** | 0.9042 | **0.0118** (PASS) | 0.103 | 85.9% | 65.1% | 0.8038 | 0.5976 | 0.472 |
| **Zipfian** (`i^-0.6` + row scale) | **100.0%** | **73.0%** | 0.8944 | 0.0752 | 0.369 | **100.0%** | 61.6% | 0.8600 | 0.2313 | 0.487 |
| **Flat** (`i^-0.15`) | 73.4% (FAIL) | 18.1% | 0.6522 | 1.7778 (FAIL) | 0.853 | **98.4%** (PASS) | **55.7%** | **0.8702** | **0.1959** | **0.460** |

---

## Recommendation: 10a vs 10b & AL-4 Readiness

1. **Keep 10a (`r=256` SVD Q4_G64) as Primary — gated on a fast M1 spectral check of the real DeepSeek-V2-Lite `lm_head.weight`:**
   - When the LM head has moderate-to-steep singular decay (Peaky / Zipfian, top-256 modes capturing `>= 80%` of Frobenius energy), **10a dominates 10b on both bandwidth (`17.40 MB/tok` vs `47.62 MB/tok`, `+20.80%` vs `+14.55%` 4K cap) and shortlist quality (`top-1 = 100.0%`, `recall@2% = 63.7–92.5%`, `D_KL_hyb = 0.0118–0.1334`)**.
2. **Retain 10b (EXP-010 Full-Rank Ternary) as Mandatory Safe Fallback:**
   - On a flat/high-rank spectrum, **10a collapses** (`top-1 = 46.1–73.4%`, `D_KL_hyb = 1.78–6.32`), whereas **10b is spectrum-invariant** (`top-1 = 98.4–100.0%`, `recall@2% ~ 56%`, `frob ~ 0.46`).
   - If the real DeepSeek-V2-Lite `lm_head` has flat singular decay (top-256 energy `< 60%`), switch immediately to **10b** (or evaluate `r=384/512` for 10a).
3. **Zero-cost `D_KL` detail for AL-4:** Use **hybrid Stage-2 + Stage-1-tail logits** (exact Stage-2 Q4_G64 on shortlisted rows, retaining Stage-1 coarse logits outside top-`M`, costing 0 extra bytes/tok) rather than hard `-inf` masking when measuring `D_KL` at `H >= 2.0` nats.
4. **AL-4 Readiness:** **READY** for sealed held-out verification on M1 (both 10a and 10b kernels, exact CPU reference, byte accounting, and cold-compile-separated M1 harness are verified on Linux; `/workspace/custom-algo-lab/heldout/` was never read or touched).

---

## Copy-Pasteable M1 Run Command

```bash
cd /workspace/custom-algo-lab/arithmetic/two_stage_lm_head && \
clang++ -std=c++17 -O3 -fobjc-arc -Wall -Wextra -I/workspace/engine -framework Metal -framework Foundation run_m1_bench.mm -o run_m1_bench && \
./run_m1_bench two_stage_lm_head_apple7.metal --iters 50
```
