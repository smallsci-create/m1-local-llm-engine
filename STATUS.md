# STATUS.md — Apple M1 16 GB Local LLM Project: Single Source of Truth (Waves 1–5)

**Maintained by:** Integrator & Scribe
**Snapshot taken:** 2026-12-23, about 3:28 PM ET (America/Detroit). `/workspace/engine/` was being changed by the Metal Kernel Engineer throughout this audit (MXFP4 files appeared at 3:22–3:28 PM ET), so the engine section describes the engine as of about 3:28 PM ET.
**Cycle 1 update:** 2026-12-23, about 5:10 PM ET (America/Detroit), after `GATE A5-C1 (CPU) | PASS` (see §2.2, §3.5 and §6).
**Post-wiring lock:** 2026-12-23, about 5:20 PM ET (America/Detroit). Metal Kernel Engineer (`MKE-5`) finished the Cycle 1 wiring in `/workspace/engine/`. The Integrator independently re-ran every engine check and replaced the provisional §4.1 with the verified results. The Integrator did not modify any file under `/workspace/engine/` and pushed nothing to any git remote.
**Rule:** This file records only facts found in files under `/workspace/`. No hardware timing in this document was measured on Apple hardware.

---

## 0. Verification & Provenance Legend (mandatory labels)

| Label | Meaning |
|---|---|
| `CPU_VERIFIED` | Built and verified on the Linux x86_64/ARM **CPU reference** implementation. Covers numerical correctness and byte accounting only; no Metal GPU timing. A Linux host-clang syntax check of `.metal` sources against stub headers also counts as `CPU_VERIFIED` (syntax only, not a Metal compile). |
| `CI_MEASURED_M1` | Built and measured on the GitHub Actions `macos-14` **virtualized** Apple M1 runner. Subject to virtualization variance; not a bare-metal baseline. |
| `MEASURED_M1` | Built and measured on **bare-metal** Apple M1 hardware. |
| `PENDING_M1` | Metal shader / GPU path written and syntax-checked, awaiting execution on Apple Silicon hardware. |

**Current hardware evidence:** no `CI_MEASURED_M1` and no `MEASURED_M1` result exists anywhere under `/workspace/`. Every GPU, throughput and timing figure below is either `PENDING_M1` or an **analytical / roofline (byte-bound) projection** whose hardware status is `PENDING_M1`. `m1_instrumentation/protocol.md` §14 says: "No instrument has been executed on an Apple M1 yet."

---

## 1. Project Target & Constraints

| Item | Value | Source |
|---|---|---|
| Hardware | Base Apple M1 (8-core GPU, Apple7), 16 GB unified RAM, 1 TB SSD, stock macOS | `m1_instrumentation/protocol.md` §1 |
| Peak unified-memory bandwidth | **68.25 GB/s** (decimal GB = 10^9 B), an upper-bound reference | protocol.md §1; `byte_ledger.hpp` |
| Bandwidth tiers used for projections | 67.0% = 45.7275 GB/s; 54.0% = 36.8550 GB/s; 43.6% = 29.7570 GB/s | `byte_ledger.hpp`, `architecture/*.md` |
| Sustained bandwidth assumptions elsewhere | 50 / 55 GB/s sustained (model values); survey ~45.96 GB/s (67.3%) | `m1-moe-arch/verify_math.py`, `bounds.md`, `portfolio.md` |
| Measured usable bandwidth | **PENDING_M1** (gate number 1, `m1_bandwidth_probe`) | protocol.md §2 |
| GPU-wireable memory | **PENDING_M1** (gate number 2). Usable RAM ceiling used in ledgers: 11.5000 GB, with a fixed 0.5000 GB runtime buffer | protocol.md §2; `architecture/ssm_vs_moe.md` §3 |
| Operating context | **4K = 4096 tokens**, fixed (the MoE baseline is also measured at 1K) | protocol.md §1; `wave3/survivors.md` |
| Target throughput | 50–100 tok/s (`portfolio.md`); 60–100 tok/s (`heldout/README.md`). These two targets differ. | as cited |
| Model class | 8B–20B total params | `heldout/README.md` |
| Primary target | DeepSeek-V2-Lite-Chat-4bit-mlx (15,706,489,408 total params; 2.4B active; 27 layers; 64 routed experts top-6 + 2 shared; MLA kv_lora_rank 512 + rope 64 = 576-dim latent) | protocol.md §3; `ssm_vs_moe.md` §1 |
| Dense ruler | mlx-community/Qwen3-8B-4bit (8,190,735,360 params) | protocol.md §3 |
| End-to-end budget | 120.00 s wall clock from cold launch to final token | `architecture/budget_2min.md` |

---

## 2. Locked Gates & Governance

### 2.1 Locked M4 Quality Floor

```
metric = dPPL (relative perplexity increase, %) of the candidate vs its reference | threshold = dPPL <= +3.0% (kill if dPPL > +3%) | eval = WikiText-2 at 4K | seed = 20261223 | context = 4K (4096 tokens)
```

Where the fields come from:
- **metric / threshold:** `queue.tsv` EXP-001: "4K-context quality misses the pre-declared M4 floor (dPPL > +3% vs own Q8 reference)". `architecture/ssm_vs_moe.md` EXP-026: "M4 quality floor holds (`dPPL <= +3.0%`)". Also used as the AL-4 quality floor (`heldout/README.md`, `eval_heldout.py` `MAX_PPL_DELTA_PCT = 3.0`).
- **eval:** `queue.tsv` EXP-006: "dPPL > +3% vs the 4-bit baseline on WikiText-2 at 4K". `ssm_vs_moe.md` EXP-026: "WikiText-2 4K dPPL vs. FP16 latent KV".
- **context:** 4K, the fixed operating context.
- **Reference model:** the specs disagree. EXP-001 says "vs own Q8 reference", EXP-006 and EXP-010 say "vs 4-bit baseline", and EXP-026 says "vs FP16 latent KV".

> **NEEDS USER SIGN-OFF:** `seed` is not pinned for the M4 floor anywhere in the workspace, so 20261223 was filled in. It is the held-out suite's freeze-date seed (`heldout/generate_adversarial_traces.py`). The **reference model** also needs a choice (own Q8 reference, 4-bit baseline, or FP16 latent KV).

Companion correctness gates that apply alongside the floor (`wave3/harness/harness.md` §3, `heldout/README.md`): kernel atol = rtol = 1e-2 (may only be tightened); model D_KL <= 0.035; top-1 >= 88%; 0 degenerate loops; needle checks pass. For #8 / layer-skip survivors there is also the KV-coherence needle probe: >= 95% exact match at 2K and at 4K, with zero degradation versus the dense baseline. Promotion also requires base M1 16 GB hardware, N >= 256 tokens, and CoV < 5% over 20 runs spanning 2 calendar days.

Note: in this project "M4" is a milestone/gate name. It does not mean the Apple M4 chip, except where hardware is named explicitly.

### 2.2 Prototype Freeze (user-approved efficiency pivot) — LIFTED for the 24/7 loop

- **Governance update (Cycle 1):** the Prototype Freeze has been **lifted for the 24/7 loop**, so new prototypes (Cycle 2 seeds such as #12, see §6.4) may be built again. The **Weekly Batched Gate Review** (§2.3) and the strict provenance labels (§0) stay in force. No candidate is promoted without the `PENDING_M1` gates in §6.3.
- Original freeze rule, kept for the record: **No new prototypes** until real Apple Silicon Metal execution and ruler measurements land.
- The Metal Kernel Engineer's **in-flight MXFP4 kernel in `/workspace/engine/`** is the final pre-freeze piece.
- After MXFP4 finishes, the **Integrator wires the full combined stack `#9 + #1(Q4/MXFP4 kv_b) + #5 + #8`**.
- This pass did not modify anything under `/workspace/engine/` (read and run only).

### 2.3 Weekly Batched Gate Review

Gate decisions are batched and reviewed **weekly**, rather than per artifact. Pending items for the next review: the five M1 gate numbers (§3.1), Wave 3 Referee gates (§5), Listening Post Gate G-LP1 (§6), and Wave 5 A5 held-out evaluation (§7). No review date or day is recorded in the workspace files.

### 2.4 Apple Silicon Validation Paths (both owned by Integrator)

| Path | Label | Purpose | State at snapshot |
|---|---|---|---|
| `/workspace/.github/workflows/m1-ci.yml` | `CI_MEASURED_M1` | GitHub Actions `macos-14` virtualized M1 runner: CPU tests, `xcrun metal`/`metallib` shader compile, `engine_host.mm` correctness/NaN checks, `m1_bandwidth_probe.mm`, optional Qwen3-8B-4bit and TQ1_0 jobs; uploads a `CI_MEASURED_M1` artifact | **Present** (written 3:26 PM ET). `yaml.safe_load` parses it (jobs: engine-ci, qwen3-8b-4bit, tq1-0-floor, moe-16b, moe-16b-skipped). It has **never run on GitHub**, so no `CI_MEASURED_M1` result exists. |
| `/workspace/run_local_metal_check.sh` | `MEASURED_M1` (timing only on base M1) | Local M1/M2/M3/M4 shader compile (`-Wall -Werror`) and correctness. Shader correctness is valid on M1/M2/M3/M4; the **M1 timing baseline is valid only on base M1** | **Present** (written 3:27 PM ET, executable). `bash -n` passes. It has **never run on Apple Silicon**, so no `MEASURED_M1` result exists. |

(The original brief also named `/workspace/engine/verify_metal_macos.sh`. That file does not exist; the local path specified by Pip is `/workspace/run_local_metal_check.sh`.)

---

## 3. Wave-by-Wave Status

### 3.1 Wave 1 — Architecture & Hardware Instrumentation

| Artifact | Content | Status |
|---|---|---|
| `m1-moe-arch/verify_math.py` | Bandwidth/bytes-per-token ceiling math (68.25 theoretical; 50/55 sustained) | `CPU_VERIFIED` (analysis) |
| `m1_instrumentation/` | Five-number M1 gate kit: (1) sustained streaming-read bandwidth, (2) GPU-wireable memory, (3) Qwen3-8B-4bit dense ruler at 4K, (4) DeepSeek-V2-Lite MoE baseline at 1K and 4K, (5) TQ1_0 ternary floor (llama.cpp b13542, Llama3-8B-1.58 TQ1_0, tg128 @ d4096). Pinned mlx 0.33.0 / mlx-lm 0.32.2. Runner: `run_m1_gate.sh` | Syntax/`bash -n`/`py_compile` pass (`CPU_VERIFIED`); **all five numbers PENDING_M1** |
| `architecture/ssm_vs_moe.md` (+ ledger) | SSM/hybrid vs MoE byte ledger at 2K/4K/8K/16K; RAM residency; crossover analysis; specs EXP-025..EXP-030 (not added to `queue.tsv`) | Projections only (`PENDING_M1`) |
| `architecture/budget_2min.md` (+ .py) | 4-stage 120 s budget (load, compile, prefill, decode) | Projections only (`PENDING_M1`) |

Key architecture findings (analytical):
- DeepSeek-V2-Lite with the default mlx-lm 0.32.2 **decompressed** FP16 KV (276,480 B/tok) uses 1.1325 GB/tok of KV at 4K. Its 16K RAM would be 13.8649 GB, over the 11.5 GB ceiling (OOM/swap). **#9 latent MLA FP16** KV is 31,104 B/tok (8.8889x smaller) and brings 16K RAM to 9.8447 GB.
- Projected 4K decode tok/s at 67/54/43.6% (roofline, `PENDING_M1`): DS decompressed 18.20 / 14.67 / 11.85; DS #9 latent FP16 30.35 / 24.46 / 19.75; LFM2-8B-A1B 49.32 / 39.75 / 32.09; Granite-4.0-H-Tiny 47.00 / 37.88 / 30.59; Qwen3-8B dense 9.41 / 7.58 / 6.12.
- 120 s budget: only LFM2-8B-A1B and Granite-4.0-H-Tiny clear 4K prefill + 3,000 generated tokens across all three bands (projected).

### 3.2 Wave 2 — Kernel Research & Metal Engineering

- Wave 2's M1 gate instrumentation is the kit in `m1_instrumentation/` (above). All gate numbers are `PENDING_M1`.
- The Metal kernel engineering lives in `/workspace/engine/`: Apple7 MSL decode kernels, the CPU-parity engine and the macOS host runner (§4).
- Reference survey figures (PROJECTED, PENDING_M1 — not measurements): MoE 27.5 tok/s at 1K and 18.3 tok/s at 4K (protocol.md §2). The modeled 10.6 tok/s Qwen baseline in `queue.tsv` is never used as the baseline.

### 3.3 Wave 3 — Sideways Search

| Artifact | Status |
|---|---|
| `/workspace/queue.tsv` | Pre-registration queue **EXP-001 … EXP-024** (24 rows). The file has no status column. |
| `wave3/survivors.md` | "Experiment Cap: 0 / 60 used"; "**Harness Status:** HOLD"; "No `GATE S<n>` lines written yet"; Survivors: "(None yet.)" |
| `wave3/experiments.tsv` | Header only; **no ledger rows**, so no Referee verdicts, winners or kills have been recorded |
| `wave3/harness/` | Referee harness built and dry-run verified on Linux (`CPU_VERIFIED`). **Wave 3 remains on HOLD** until the harness reproduces the Wave 2 M1 baseline tok/s. |

**Frozen prototype queue (EXP-001 … EXP-024)** — family / builder / bottleneck / predicted 4K delta (modeled):

| ID | Family | B | Bottleneck | Predicted (modeled) | Prototype on disk |
|---|---|---|---|---|---|
| EXP-001 | conditional/routing (Ling-mini-2.0 MoE swap) | B | decode | +52 tok/s | — |
| EXP-002 | non-matrix (LFM2.5-8B-A1B hybrid) | B | decode | +50 tok/s | — |
| EXP-003 | non-matrix (granite-4.0-h-tiny) | B | decode | +79 tok/s | — |
| EXP-004 | conditional/routing (EAGLE-3 on dense) | B | decode | +9 tok/s | — |
| EXP-005 | conditional/routing (MoE-Spec expert budgeting) | B | decode | +22 tok/s incremental | `wave3/builder_b/exp005_moe_spec/` — `CPU_VERIFIED`, M1 `PENDING_M1` |
| EXP-006 | bit-level (2-bit trellis) | A | decode | +6.3 tok/s | — |
| EXP-007 | sparsity (2:4) | B | decode | +5.3 tok/s | — |
| EXP-008 | lookup/LUT (2-bit LUT GEMV) | A | decode | +5 tok/s | `wave3/builder_a/exp008_lut_gemv/` — `CPU_VERIFIED`, `PENDING_M1` |
| EXP-009 | retrieval (prompt-lookup spec) | B | decode | +2.4 tok/s | — |
| EXP-010 | bit-level (ternary bitplanes) | A | decode | +8.9 tok/s | `wave3/builder_a/exp010_ternary_bitplane/` — `CPU_VERIFIED`, `PENDING_M1` |
| EXP-011 | sparsity (activation, TEAL) | B | decode | +2.3 tok/s | — |
| EXP-012 | retrieval (REST) | B | decode | +2 tok/s | — |
| EXP-013 | low-rank (SVD-LLM) | A | decode | +1.5 tok/s | — |
| EXP-014 | data-movement (Q8/Q4 KV) | B | decode | +0.6 / +1.0 tok/s | `wave3/builder_b/exp014_kv_quant_attn/` — `CPU_VERIFIED`, `PENDING_M1` |
| EXP-015 | data-movement (SnapKV) | B | context | +1.0 tok/s | — |
| EXP-016 | approximate (sketch attention) | A | context | +1.0 tok/s | — |
| EXP-017 | conditional/routing (LayerSkip self-spec) | B | decode | +2 tok/s | — |
| EXP-018 | tensor-network (MPO) | A | decode | +1.9 tok/s | — |
| EXP-019 | data-movement (kernel fusion) | B | decode | +0.3 tok/s | — |
| EXP-020 | sparsity (Butterfly/Monarch) | A | decode | +0.5 tok/s | — |
| EXP-021 | algebraic (Strassen-Winograd) | A | prefill | +0 decode (routes to Wave 2 M2) | — |
| EXP-022 | transform-domain (Hadamard rotation) | A | prefill | +0 standalone | — |
| EXP-023 | tropical (min-plus) | A | prefill | +0 decode | — |
| EXP-024 | wildcard (Prompt Cache) | B | context | +0 decode (TTFT) | — |

**Winners / kills:** none. Every row is unrun on M1 and has no Referee verdict. Four prototypes were built (EXP-005, EXP-008, EXP-010, EXP-014) and are CPU-verified only. The architecture specs EXP-025 … EXP-030 are reserved but not registered in `queue.tsv`.

### 3.4 Wave 4 — Listening Post (`/workspace/listening-post/`)

Ledger `ledger.tsv`: 10 cards, all updated by the **Skeptic** at 2026-12-23 13:34 ET. Every card is "FULL-SPEC (bounded mode; pending Gate G-LP1)". **No Liaison promotion or rejection record exists in the workspace.**

| Card | Title (short) | Claim | Skeptic verdict | WIP |
|---|---|---|---|---|
| LP-001 | Dispatch/barrier fusion pays only where dispatch count binds (PR #35317) | MEASURED-BY-OWNER (M5 Max only) | **PROMOTED** (conditional; M1 measurement required) | open |
| LP-002 | Per-quant-type few-row MMA thresholds (PR #29869) | MEASURED-BY-OWNER (M3 Ultra) | **PROMOTED** (re-sweep on M1; multi-row only) | open |
| LP-003 | Prefill accelerators unavailable on M1 (BaseRT) | ASSERTED-ONLY | **KILLED** (seed receipt not found; prefill-only) | closed |
| LP-004 | Fuse bias/residual ADD into mat-vec store | MEASURED-BY-OWNER | **KILLED** (duplicate of LP-001) | closed |
| LP-005 | Apple7 32 KB TG occupancy threshold | ASSERTED-ONLY | **KILLED** (unverified source; revivable) | closed |
| LP-006 | Occupancy beyond threshold buys nothing | NEGATIVE-RESULT | **KILLED** (unverified; revivable) | closed |
| LP-007 | Spill elimination beats occupancy work | ASSERTED-ONLY | **KILLED** (unverified; revivable) | closed |
| LP-008 | Print staticThreadgroupMemoryLength | ASSERTED-ONLY | **KILLED** (tooling note; folded into LP-005) | closed |
| LP-009 | Byte-share ceiling of a format (metalSPARSE Eq. 1) | MEASURED-BY-OWNER (M2/M4 paper) | **PROMOTED** (pre-screen for format cards) | open |
| LP-010 | KV byte share vs context | ASSERTED-ONLY (model arithmetic) | **PROMOTED** (conditional on 4K vs 2K) | open |

Totals: **4 PROMOTED** (LP-001, LP-002, LP-009, LP-010), **6 KILLED**. `/workspace/listening-post-src/` holds 11 cloned upstream repos used as sources (llama.cpp, mlx, BaseRT, turboquant-mlx, LittleBit variants, and others).

### 3.5 Wave 5 — Custom Algorithm Lab (`/workspace/custom-algo-lab/`)

| Module | Artifact | Status |
|---|---|---|
| AL-0 | `portfolio.md` | `GATE A1 \| PASS`. Survivors: AL-2 #1 Ternary, #2 2:4, #3 Low-Rank Binary (conditional); AL-3 #8 Layer Skip, #5 Adaptive top-K, #6 Retrieval Skip (Qwen only). Killed: #4 Tropical Attention, #7 Cross-Request KV Reuse, #6 on DS@2K. #9 Absorbed MLA recommended and added. |
| AL-1 | `bounds.md` (+ #9 addendum, 3-tier projection rule) | Byte-bound caps (`CPU_VERIFIED` analysis) |
| AL-2 | `arithmetic/bit_serial_ternary_gemm/` (#1) | CPU ref 94 pass / 0 fail; MSL syntax PASS (`CPU_VERIFIED`); `PENDING_M1` |
| AL-2 | `arithmetic/sparse_2to4_q4_gemv/` (#2) | CPU ref 86 pass / 0 fail; static PASS (`CPU_VERIFIED`); `PENDING_M1`; fallback to #1 |
| AL-2 | `arithmetic/low_rank_binary_precheck/` (#3) | **KILL ON QUALITY** (proxy; even the Q4 baseline fails the proxy gates, so the proxy is uncalibrated) |
| AL-3 | `structure/cand09_absorbed_mla/` (#9) | 15/15 tests pass (`CPU_VERIFIED`); lossless algebra; `PENDING_M1` |
| AL-3 | `structure/cand05_adaptive_topk_moe/` (#5) | Built (`CPU_VERIFIED`); real-model quality `PENDING_M1` |
| AL-3 | `structure/cand08_dynamic_layer_skip/` (#8) | Built (`CPU_VERIFIED`); surrogate at 25% skip fails D_KL / top-1; real quality `PENDING_M1` |
| AL-3 | `composition/composition_matrix.md` (A4) | 4 pairs analyzed; 21/21 CPU tests OK; recommends the safe stack (§4) |
| AL-4 | `heldout/`, `heldout_report.md`, `a5_results/` | Held-out suite sealed pre-A2 at 2:00:51 PM ET (7/7 OK); re-sealed at 2:35:02 PM ET with the KV-coherence probe for #8 (8/8 OK). **Cycle 1 CPU-side A5 sealed held-out verification done: `GATE A5-C1 (CPU) \| PASS`** (seal `INTACT 8/8` pre/post-A5). See §6. |
| AL-2 (C1) | `arithmetic/two_stage_lm_head/` (#10a/#10b) | CPU tests 73/73 PASS; MSL syntax PASS (`CPU_VERIFIED`); `PENDING_M1` |
| AL-3 (C1) | `structure/cand11_quantized_latent_mla_kv/` (#11) | 11 CPU unit tests PASS; MSL syntax PASS (`CPU_VERIFIED`); `PENDING_M1` |

---

## 4. Combined Runnable Stack (`/workspace/engine/`)

**Target stack:** `#9 Absorbed MLA + #1 Ternary with Q4/MXFP4 kv_b + #5 Adaptive Top-K + #8 kv_lightweight_proj`.

| Component | In `/workspace/engine/` at snapshot | Evidence | Status |
|---|---|---|---|
| #9 Absorbed MLA | **Present** | `mla_absorbed_apple7.metal` (4 kernels); CPU tests "MLA Absorbed vs Unabsorbed" PASS (FP32 max_abs <= 1e-5) | `CPU_VERIFIED`; GPU `PENDING_M1` |
| #1 Ternary (TernaryBlock160, 1.80 bpw AoS) | **Present** | `ternary_gemv_apple7.metal` (3 kernels); 243-code pack/unpack PASS | `CPU_VERIFIED`; GPU `PENDING_M1` |
| Q4/MXFP4 kv_b | **In flight / landing** | Added 3:22–3:28 PM ET: `mxfp4_gemv_apple7.metal` (dense + MUL_MAT_ID MoE kernels), `mxfp4_ops.hpp`, `Mxfp4Block32` in `q4_types.h` (17 B / 32 = 4.25 bpw, −5.56% vs Q4G64), `MXFP4_G32_4P25BPW` in `byte_ledger.hpp`, a Mode 3 comparison in `model_runner.cpp`, and MXFP4 tests. `engine_host.mm` was still being edited at 3:28 PM ET. In Mode 2, the C3 "Full-Tern160" regime still ternarizes kv_b | `CPU_VERIFIED` (44/44); GPU `PENDING_M1` |
| #5 Adaptive Top-K | **Partially present** | GPU-side `active_k_ptr` early-exit in MoE kernels; live cumulative-mass router (tau 0.78) in the tiny 4-layer decode loop. The DS ledger sweep uses fixed K=6 / K_avg=3.0 | `CPU_VERIFIED` (loop); GPU `PENDING_M1` |
| #8 kv_lightweight_proj | **Not present** | No layer-skip / lightweight-KV code found in engine sources | Not integrated |

**Snapshot verification (Linux box, this pass):**
- `cpu_ref_test`: **44 / 44 tests PASSED**, exit 0. This was a fresh build in `/tmp` from the sources at about 3:28 PM ET, including 12 MXFP4 tests (LUT/E8M0 round-trip, edge blocks, kv_b GEMV shapes, variable-K MoE, outlier compare). An intermediate build at about 3:26 PM ET showed 40 / 44, with the 4 MXFP4 Variable-K MoE tests failing (`max_abs=inf`). That was during active MXFP4 edits, and the failures were gone after the 3:26 PM ET rebuild.
- `model_runner`: "All Mode 1 live decode checks & Mode 2 byte-ledger accounting PASSED. M1_TIMING=PENDING_M1", exit 0. It now also prints a Mode 3 MXFP4-vs-Q4_G64 ledger.
- Linux stub syntax check (same flags as the `check-metal` target in `engine/Makefile`) passed on all 5 shaders: `decode_ops`, `mla_absorbed`, `mxfp4_gemv`, `q4_gemv`, `ternary_gemv`.
- Label: `CPU_VERIFIED`. `engine/README.md` is stale: it still says "16 Kernels across 4 Shaders" and does not mention MXFP4.

### Byte ledger (DeepSeek-V2-Lite, from `./model_runner` Mode 2; analytical bytes, roofline tok/s at 67 / 54 / 43.6% of 68.25 GB/s; all `PENDING_M1`)

| Regime | L | K_t | Weights MB | KV MB | Total MB | disp | tok/s @67% / 54% / 43.6% |
|---|---|---|---|---|---|---|---|
| A1: Q4G64 K=6 + Decomp FP16 KV (5120) | 1024 | 6.00 | 1384.02 | 283.39 | 1669.95 | 431 | 27.4 / 22.1 / 17.8 |
| B1: Q4G64 K=6 + MLA-576 FP16 KV | 1024 | 6.00 | 1384.02 | 31.88 | 1418.44 | 458 | 32.2 / 26.0 / 21.0 |
| C3: Full-Tern160 K=3.0 + MLA-576 KV | 1024 | 3.00 | 485.86 | 31.88 | 519.52 | 458 | 88.0 / 70.9 / 57.3 |
| A1: Q4G64 K=6 + Decomp FP16 KV (5120) | 4096 | 6.00 | 1384.02 | 1132.74 | 2519.30 | 431 | 18.2 / 14.6 / 11.8 |
| A2: Q4G64 K=6 + Std16x128 FP16 (4096) | 4096 | 6.00 | 1384.02 | 906.19 | 2292.75 | 431 | 19.9 / 16.1 / 13.0 |
| B1: Q4G64 K=6 + MLA-576 FP16 KV | 4096 | 6.00 | 1384.02 | 127.43 | 1513.99 | 458 | 30.2 / 24.3 / 19.7 |
| B2: Q4G64 K=3.0 + MLA-576 FP16 KV | 4096 | 3.00 | 1004.47 | 127.43 | 1133.68 | 458 | 40.3 / 32.5 / 26.2 |
| C1: Tern160 MoE K=6 + MLA-576 KV | 4096 | 6.00 | 934.02 | 127.43 | 1063.99 | 458 | 43.0 / 34.6 / 28.0 |
| C2: Tern160 MoE K=3.0 + MLA-576 KV | 4096 | 3.00 | 779.47 | 127.43 | 908.68 | 458 | 50.3 / 40.6 / 32.7 |
| C3: Full-Tern160 K=3.0 + MLA-576 KV | 4096 | 3.00 | 485.86 | 127.43 | 615.07 | 458 | 74.3 / 59.9 / 48.4 |

The Mode 2 engine ledger has **no row yet for the recommended stack with Q4/MXFP4 kv_b, and none with #8**.

### Mode 3 — MXFP4 ledger (from `model_runner`, rebuilt in `/tmp`; analytical bytes, roofline tok/s; `PENDING_M1`)

| Regime (MLA-576 FP16 KV) | L | W MB | Tot MB | dW vs Q4 (same K) | tok/s @67% / 54% / 43.6% |
|---|---|---|---|---|---|
| MXFP4 attn/shared/dense/kv_b, MoE Q4G64, K=6 | 4096 | 1356.25 | 1486.22 | −2.01% | 30.8 / 24.8 / 20.0 |
| MXFP4 full (all weights), K=6 | 4096 | 1314.07 | 1444.05 | −5.05% | 31.7 / 25.5 / 20.6 |
| MXFP4 attn/shared + MoE Q4G64 + AdaptiveK K=3.0 | 4096 | 976.69 | 1105.91 | −2.76% | 41.3 / 33.3 / 26.9 |
| MXFP4 full + MLA-576 + AdaptiveK K=3.0 | 4096 | 955.61 | 1084.82 | −4.86% | 42.2 / 34.0 / 27.4 |
| **MXFP4 attn/shared + Tern160 MoE + AdaptiveK K=3.0** | 4096 | 751.69 | 880.91 | −25.16% | 51.9 / 41.8 / 33.8 |

Attention including kv_b drops from 209.02 to 197.41 MB (−5.56%) with MXFP4. There is still **no ledger row for the full recommended stack that includes #8**.

### Wave 5 A4 recommended safe stack (`composition/composition_matrix.md`; byte-bound caps vs the DS decompressed-KV baseline; not measured)

**#9 absorbed latent MLA KV + #1 ternary on all decoder linears except kv_b (kv_b kept Q4; MXFP4 is the in-flight alternative) + #5 adaptive top-K (K_avg ≈ 3) + #8 dynamic layer skip with kv_lightweight_proj and absolute-position RoPE.**

| Stack | 2K B/tok | 4K B/tok | 4K cap vs baseline |
|---|---|---|---|
| baseline decompressed | 1,945,356,544 | 2,511,587,584 | +0.00% |
| #9 | 1,442,826,496 | 1,506,527,488 | +66.71% |
| #9+#1 (kv_b Q4) | 690,132,940 | 753,833,932 | +233.18% |
| #9+#1 (kv_b Q4)+#5 | 543,389,801 | 607,090,793 | +313.71% |
| #9+#1 (kv_b Q4)+#8 lightweight | 543,527,453 | 590,713,373 | +325.18% |
| **#9+#1 (kv_b Q4)+#5+#8 lightweight (recommended)** | **436,292,082** | **483,478,002** | **+419.48%** |
| #9+#1 (kv_b ternary)+#5+#8 lightweight (quality-unsafe on surrogate) | 421,820,685 | 469,006,605 | +435.51% |

Composition rules: do **not** ternarize kv_b (W_UK/W_UV), because it interferes. Use kv_lightweight_proj rather than kv_omit with dynamic #8. #5 and #1 multiply on routed-expert bytes. If speculation is used, keep EXP-005 at fixed C = 9. Fallback if ternary misses quality: shared experts at Q4, or #2 (2:4). The dominant open risk is ternary quality on the real checkpoint (`PENDING_M1`).

---

### 4.1 Cycle 1 engine wiring status — post-wiring, independently verified (locked)

`MKE-5` wired the Cycle 1 combined stack into `/workspace/engine/`: `#8 kv_lightweight_proj`, `#10` (10a/10b two-stage LM head), `#11` quantized latent MLA KV, `Q4/MXFP4 kv_b`, `#5` clamped `p_thresh`, the Cycle 1 guards (`cycle1_guards.hpp`), and the `engine_host` M1 CI A/B hooks. The Integrator re-ran every check below on the Linux box at about 5:13–5:19 PM ET.

| Check (in `/workspace/engine/`) | Independently verified result | Label |
|---|---|---|
| `make test` (`cpu_ref_test`) | exit 0, **54 / 54 tests PASSED**, 0 `[FAIL]` lines | `CPU_VERIFIED` |
| `make test-asan` (ASan + UBSan) | exit 0, **54 / 54 tests PASSED**; 0 sanitizer errors, 0 leaks (no `AddressSanitizer` / `LeakSanitizer` / `runtime error` reports) | `CPU_VERIFIED` |
| `make check-metal` | **7 / 7 `.metal` shaders PASS** (`q4_gemv`, `decode_ops`, `mla_absorbed`, `ternary_gemv`, `mxfp4_gemv`, `two_stage_lm_head`, `mla_quant_latent`), but **only with `CXX=clang++`**. Plain `make check-metal` exits 2 (see discrepancy D1) | `CPU_VERIFIED` (syntax only) |
| `make check-host` (`engine_host.mm`) | **PASS** ("engine_host.mm ObjC++ static syntax check PASSED."), but **only with `CXX=clang++`**. Plain `make check-host` exits 2 (D1) | `CPU_VERIFIED` (syntax only) |
| `make run` (`model_runner`) | exit 0; "All Mode 1 live decode checks & Modes 2/3/4 byte-ledger accounting PASSED. M1_TIMING=PENDING_M1". Modes 1, 2, 3 and 4 all present and PASS | `CPU_VERIFIED` |
| `engine_host.mm` A/B CLI | `--ab-ternary-vs-q4` (line 374), `--ab-mla-kv` (375), `--ab-lm-head-gate` (376), `--m1-ci-ab` (377) are present in `main()`. `M1_CI_AB|` output lines are printed at lines 197, 257, 287, 364 and 366. The A/B path returns 0 without running the default correctness suite | source confirmed |

**Discrepancy D1 (compiler selection):** `engine/Makefile` sets `CXX ?= clang++`, but GNU make's built-in default `CXX = g++` counts as already defined, so plain `make` uses **g++**. g++ rejects `#pragma unroll` in the shaders under `-Werror` and does not accept `-fblocks`, so `make check-metal` and `make check-host` fail as written. With `CXX=clang++` both pass 7/7 and PASS. MKE-5's reported 7/7 and host PASS match the `CXX=clang++` runs. `make test`, `make test-asan` and `make run` pass under g++. `run_local_metal_check.sh` picks clang++ itself, so it is not affected. Suggested one-line fix for MKE-5 (not applied, because engine sources are frozen for this pass): `CXX ?= clang++` -> `override CXX := clang++`, or pass `CXX=clang++` explicitly.

#### Mode 4 Cycle 1 byte ledger at 4K (from `./model_runner`, independently captured)

Analytical bytes; all tok/s columns are roofline projections at 67 / 54 / 43.6% of 68.25 GB/s, **`PENDING_M1`**.

| Mode 4 row (L=4096, K_t=3.00) | W MB | KV MB | LM MB | **Total MB/tok** | disp | tok/s @67% / 54% / 43.6% (`PENDING_M1`) |
|---|---|---|---|---|---|---|
| C1-Safe: #9+#1(kv_b=Q4)+#5+#8lw (FP16 KV, Q4 LM) | 405.54 | 94.40 | 117.97 | **501.30** | 360 | 91.2 / 73.5 / 59.4 |
| **C1-Safe + #11(Q4 416B) + #10a(SVD 17.4MB)** | 304.97 | 34.09 | 17.41 | **340.42** | 362 | 134.3 / 108.3 / 87.4 |
| C1-Safe + #11(MXFP4 400B) + #10a(SVD 17.4MB) | 304.97 | 32.78 | 17.41 | **339.11** | 362 | 134.8 / 108.7 / 87.7 |
| C1-Safe + #11(Q8 672B fb) + #10a(SVD 17.4MB) | 304.97 | 55.07 | 17.41 | **361.40** | 362 | 126.5 / 102.0 / 82.3 |
| C1-Safe + #11(Q4 416B) + #10b(Tern 47.6MB) | 335.19 | 34.09 | 47.63 | **370.64** | 362 | 123.4 / 99.4 / 80.3 |
| C1-Safe(kv_b=MXFP4) + #11(Q4) + #10a(SVD) | 303.66 | 34.09 | 17.41 | **339.11** | 362 | 134.8 / 108.7 / 87.7 |
| C1-Safe(kv_b=MXFP4) + #11(Q4) + #10b(Tern) | 333.88 | 34.09 | 47.63 | **369.33** | 362 | 123.8 / 99.8 / 80.6 |
| C1-Fallback(sh=Q4,kv_b=Q4) + #11(Q4) + #10a | 437.08 | 34.09 | 17.41 | **472.53** | 362 | 96.8 / 78.0 / 63.0 |
| C1-Fallback(sh=Q4,kv_b=Q4) + #11(Q4) + #10b | 467.30 | 34.09 | 47.63 | **502.75** | 362 | 91.0 / 73.3 / 59.2 |

At L=1024 the same rows are 430.52 / 314.86 / 314.54 / 320.11 / 345.08 / 313.55 / 343.77 / 446.97 / 477.19 MB/tok. Mode 2 C3 now reads `Full-Tern160(kv_b=Q4)`: 630.99 MB/tok at 4K (72.5 / 58.4 / 47.2 tok/s roofline, `PENDING_M1`), so kv_b is no longer ternarized there.

**Discrepancy D2 (engine ledger vs `portfolio.md` §2 estimates, §6.3):**

| Configuration | `portfolio.md` 4K MB/tok | `model_runner` Mode 4 4K MB/tok | Difference |
|---|---|---|---|
| Safe stack (C1-Safe) | 483.48 | 501.30 | +17.82 (+3.7%) |
| Safe + #10a + #11 (`q4_g64`) | 322.62 | 340.42 | +17.80 (+5.5%) |
| Safe + #10b + #11 (`q4_g64`) | 352.84 | 370.64 | +17.80 (+5.0%) |
| Fallback (sh=Q4) + #10a + #11 (`q4_g64`) | 477.83 | 472.53 | −5.30 (−1.1%) |

The engine ledger is the runnable reference from here on. The `portfolio.md` figures stay as AL-0's analytical estimates. The cause of the gap has not been reconciled. Every roofline tok/s figure is `PENDING_M1`.

#### M1 CI A/B CLI flags, wired into both validation paths

| Flag | Hook | Expected `M1_CI_AB` variants |
|---|---|---|
| `./engine_host --ab-ternary-vs-q4` | #1 TernaryBlock160 vs Q4_G64 vs MXFP4_G32 GEMV (1408x2048) | `hook=ternary_vs_q4`: `q4_g64`, `mxfp4_g32`, `ternary_g160` |
| `./engine_host --ab-mla-kv` | #11 vs #9 FP16 MLA KV at 4K | `hook=mla_kv_4k`: `c11_q4_g64`, `c11_mxfp4_g32`, `c11_q8_g64`, `c9_fp16_ref` |
| `./engine_host --ab-lm-head-gate` | #10a SVD (svd_gate_min=0.85) vs #10b EXP-010 ternary | `hook=lm_head_gate`: `c10a_svd_q4`, `c10b_ternary_exp010` |
| `./engine_host --m1-ci-ab` / `make m1-ci-ab` | all three hooks | all 9 lines |

- `.github/workflows/m1-ci.yml`: the `engine-ci` A/B step now runs the three individual flags and then `--m1-ci-ab`, each from `engine/`. A hook is `RAN_PASS` only if it exits 0, prints every expected variant and has no `[FAIL]`/NaN/Inf lines. Otherwise it is `RAN_FAIL` and the step fails. A flag missing from `engine_host.mm` is reported as `NOT_WIRED` and also fails the step. The per-hook status and all `M1_CI_AB|...` lines go into the `CI_MEASURED_M1` summary JSON (`m1_ci_ab_lines`) and `ci_artifact/M1_CI_AB_lines.txt`. Still `workflow_dispatch` only; every job has `timeout-minutes: 60`; every model download has `timeout-minutes: 15` and `HF_TOKEN: ${{ secrets.HF_TOKEN }}`; `tools/audit_claims.py` and `tools/lm_head_svd_gate.py` are kept. `yaml.safe_load` OK; `bash -n` OK on all 22 `run:` blocks. The A/B step logic was exercised on Linux only with a mock `engine_host` (positive case: all `RAN_PASS`, 18 lines; negative case: missing variants give `RAN_FAIL`, exit 1). No `CI_MEASURED_M1` result exists.
- `run_local_metal_check.sh`: on macOS it builds `engine_host` into the scratch dir (`BUILD_DIR`) and runs `$BUILD_DIR/engine_host` with the three individual flags and `--m1-ci-ab`. The report lists each hook's status and every captured `M1_CI_AB` line, tagged with the host provenance. Shader correctness is valid on M1/M2/M3/M4; the timing baseline is valid only on bare-metal base M1. On Linux it confirms the four flags are present in `engine_host.mm` and reports the A/B results as `PENDING_M1`. `--check-svd MODEL_DIR` still works (`SKIP_NO_MODEL` for a missing dir; exit 2 if MODEL_DIR is omitted). `bash -n` OK. Linux run: exit 0, `cpu_ref_test` 54/54, `model_runner` PASS, 7/7 shaders syntax PASS, A/B `PENDING_M1`, OVERALL PASS. A mocked-macOS run (fake `uname`/`xcrun`/`clang++` host, **not** real Metal) exercised the Darwin branch: positive case PASS, negative case exit 1.

GPU execution of the A/B hooks, and all A/B `us`/`gbs` values, are `PENDING_M1`.

---

## 5. Open Blockers

1. **No Apple Silicon execution yet.** All five Wave 2 M1 gate numbers, the Wave 3 baseline, and every engine GPU path are `PENDING_M1`.
2. **Wave 3 on HOLD** until the harness reproduces the Wave 2 M1 baseline. No Referee verdicts exist.
3. **Cycle 1 engine wiring: landed and locked (`CPU_VERIFIED`).** See §4.1. Remaining engine item: plain `make check-metal` / `make check-host` use g++ and fail (discrepancy D1); use `CXX=clang++`.
4. **#8 kv_lightweight_proj integration**: included in the landed MKE-5 Cycle 1 wiring (Mode 4 C1-Safe rows, §4.1). GPU execution `PENDING_M1`.
5. **Validation scripts present but never executed on Apple hardware:** `.github/workflows/m1-ci.yml` (YAML parses) and `run_local_metal_check.sh` (`bash -n` passes).
6. **Quality gates on the real checkpoint** (ternary #1, layer skip #8, kv_b format, `#11 q4_g64` vs `q8_g64`, `#10a` real `lm_head.weight` SVD energy) are unrun (`PENDING_M1`). The CPU-side Wave 5 A5 Cycle 1 evaluation is done (§6); real-checkpoint M4 `dPPL` is not.
7. **M4 floor sign-off needed:** seed and reference model (§2.1). The throughput target also differs between documents (50–100 vs 60–100 tok/s).

---

## 6. Cycle 1 — `GATE A5-C1 (CPU) | PASS`

**Verdict source:** `custom-algo-lab/portfolio.md` (AL-0, updated 4:59 PM ET): `GATE A5-C1 (CPU) | PASS (CONDITIONAL, PENDING_M1)`. Evidence: `custom-algo-lab/heldout_report.md` (AL-4, updated 4:55 PM ET) and raw artifacts in `custom-algo-lab/a5_results/`.

- **Seal:** pre-A5 and post-A5 both `status=INTACT | files=8` (`MANIFEST.sha256` `91dd3a86…fea28`). The Integrator re-ran `sha256sum -c MANIFEST.sha256` in `custom-algo-lab/heldout/`: 8/8 OK.
- **Where it ran:** Linux x86_64 CPU only (GCC C++17 `-O3`, NumPy 2.5.5). Every pass below is `CPU_VERIFIED`. **Zero candidates are promoted** to `MEASURED_M1`, `CI_MEASURED_M1` or `PROMOTE-CANDIDATE`.

### 6.1 Cleared safe combined stack

`#9 Absorbed MLA` + `#1 Ternary` (with `Q4_G64`/`MXFP4_G32` `kv_b`) + `#5 Adaptive Top-K` (fixed/clamped `p_thresh`) + `#8 kv_lightweight_proj` + explicit absolute-position RoPE **only**.

| Rule | Evidence |
|---|---|
| **HARD BAN: do not ternarize `kv_b`** (keep Q4/MXFP4) | #9 needle `kv_b` Q4 `min_cos=0.9949` vs ternary `0.8671` (heldout_report §2, §3.2.4) |
| **HARD BAN: unclamped `EMAThresholdController`** for #5 (killed: collapses on `MR-005` phase-shift, `p=0.15`, `K=1.0`) | Use fixed calibrated `p_thresh = 0.6656` or clamp `p_thresh >= p_min`; EXP-005 `C=9` if speculating (`M=4/8` disjoint unions hit 23.5–48.0 experts) |
| **HARD BAN: `#8 kv_omit` and `#8 kv_stale_copy`** (`KILLED_BY_ADVERSARIAL`, `FAIL_KV_COHERENCE`) | 22/22 probes FAIL; `kv_omit` `sk_K_cos=0.0000`, slot alignment broken; `kv_stale_copy` `sk_K_cos=0.2909` |
| #8 allowed mode: `kv_lightweight_proj` only, with absolute RoPE | 22/22 probes + 27/27 slots PASS, 2K `2048->2052`, 4K `4096->4100` |
| #1 caveat | FP16 LUT overflows if `abs(x) >= 21,835` (`HN-06b`; safe for post-RMSNorm) |

Safe stack 4K: **483.48 MB/tok** (`+419.48%` cap vs DS decompressed baseline). Worst-case MoE `K=4.0`: 519.22 MB/tok, 8.53% shrinkage; full `K=6.0`: 590.71 MB/tok, 22.48% shrinkage (both under the 50% kill rule). `CPU_VERIFIED`.

### 6.2 Cycle 1 survivors

| Cand | Mechanism | Bytes/tok | AL-4 CPU A5 verdict | Constraint |
|---|---|---|---|---|
| **#10a** | Two-Stage LM Head: `r=256` Q4 SVD coarse + Q4 top-2048 Stage-2, hybrid logits (0 extra DRAM bytes) | **17.40 MB/tok** (17,399,808 B; −85.25% vs full Q4 LM head 117,964,800 B) | `CPU_VERIFIED` **CONDITIONAL**: 8/8 shapes `worst_abs=0.0`; power-law spectrum (`r`-energy 93.6%) top-1 100.0%, `D_KL=0.00974`; collapses on moderate (54.5%: top-1 80.5%, `D_KL=0.0559`) and flat MP (12.5%: top-1 24.2%, `D_KL=0.1084`) | **Gated on real `lm_head.weight` top-256 SVD energy `>= 85%` on M1**; if < 85% (or real M4 `dPPL > +3%`) KILL 10a and ship 10b. Real SVD energy `PENDING_M1`. |
| **#10b** | Two-Stage LM Head: EXP-010 ternary coarse + Q4 top-2048 Stage-2, hybrid logits | **47.62 MB/tok** (47,620,096 B; −59.63%) | `CPU_VERIFIED` **PASS (unconditional on CPU)**: 8/8 shapes `worst_abs=0.0`; flat MP recall 100.0%, top-1 100.0%, `D_KL=0.03044 <= 0.035`. Caveat: 50× outlier tail `D_KL=0.734` | Robust fallback |
| **#11** | Split-Precision Quantized Latent MLA KV: `q4_g64` primary (416 B/L/tok), `mxfp4_g32` secondary (400 B), `q8_g64` quality fallback (672 B); `k_pe` strictly FP16 | #9 FP16 = 1,152 B/L/tok | `q8_g64`: `CPU_VERIFIED` **UNCONDITIONAL PASS** (76/76, worst_abs 3.29e-3; 4/4 heavy-tailed). `q4_g64`/`mxfp4_g32`: **PASS** on bytes and needle (22/22 + #8 lw, 100.0% exact), but 4-bit noise exceeds `1e-2` on 11/76 (`q4`) and 14/76 (`mxfp4`) shapes | Mandatory **16-head-shared `c_KV` TG dequant + FP16 inner accumulation**. Wire `q4_g64` primary with `q8_g64` fallback ready if real M4 `dPPL > +3%` |

### 6.3 Combined stack byte ledger (analytical byte accounting, `CPU_VERIFIED`; roofline tok/s, GPU `PENDING_M1`)

From `portfolio.md` §2 (4K operating context):

| Configuration | 4K MB/tok | 100% (68.25 GB/s) | 67.0% (45.73 GB/s) | 54.0% | 43.6% |
|---|---|---|---|---|---|
| DS baseline (decompressed KV) | 2,511.59 | 27.17 | 18.21 | 14.67 | 11.85 |
| Safe stack (`#9 + #1(kv_b Q4) + #5 + #8 lw`) | 483.48 | 141.16 | 94.58 | 76.23 | 61.55 |
| **Safe stack + #10a + #11 (`q4_g64`)** | **322.62** | 211.55 | 141.74 | 114.24 | 92.24 |
| Safe stack + #10b + #11 (`q4_g64`) | 352.84 | 193.43 | 129.60 | 104.45 | 84.34 |
| Fallback stack (Q4 shared experts) | 638.68 | 106.86 | 71.60 | 57.70 | 46.59 |
| **Fallback + #10a + #11 (`q4_g64`)** | **477.83** | 142.83 | 95.70 | 77.13 | 62.28 |

All tok/s columns are roofline projections from byte counts, not measurements. These stacks are now in the engine's `model_runner` Mode 4 ledger, with different byte totals (see §4.1, discrepancy D2).

### 6.4 Kills & bans (AL-4 / AL-0)

| Item | Ruling |
|---|---|
| #8 `kv_omit` | `KILLED_BY_ADVERSARIAL` (`FAIL_KV_COHERENCE`); never wire |
| #8 `kv_stale_copy` | `KILLED_BY_ADVERSARIAL` (`FAIL_KV_COHERENCE`); never wire |
| #5 unclamped `EMAThresholdController` | `KILLED_BY_ADVERSARIAL` (collapses on `MR-005` phase-shift) |
| Ternarized `kv_b` | BAN (keep Q4/MXFP4) |
| #11 naive FP32 + per-head dequant | KILLED at `GATE A1-C1` (roofline) |
| #3 Low-rank binary | KILL ON QUALITY (pre-check) |
| #4 Tropical attention | KILL (FLOPs-only) |
| #6 Retrieval skip | KILL on DS @ 2K; parked on DS @ 4K; survives on Qwen dense only |
| #7 Cross-request KV reuse | KILL for decode (prefill-only) |
| #10a | Not killed; conditional on the SVD energy gate (else KILL and ship 10b) |

Fallback to #1 if ternary misses quality: #2 2:4 (`CPU_VERIFIED` PASS, mutually exclusive with #1).

**Mandatory `PENDING_M1` gates before any promotion** (heldout_report §4): base M1 `N >= 256` tokens × 20 runs over 2 Detroit calendar days with `CoV < 5%`; real-checkpoint M4 `dPPL <= +3%`; real 2K/4K KV-coherence needle `>= 95%` exact match; MLX #3852 `M >= 3` cliff check.

**M1 hardware risk register** (portfolio §3): (1) ternary unpack/ALU risk, so a mandatory M1 CI A/B of #1 Ternary vs `Q4_G64`/`MXFP4_G32`; Cycle 2 seed #12 = non-LUT shift-mask 2/3-bit GEMV. (2) base-M1 q4 MLA KV regression risk, so a mandatory M1 CI A/B of `#11 q4_g64` vs `q8_g64` (`AI=51.81`) vs `#9 FP16`. (3) stay `< 11.5 GB` GPU-wireable RAM.

### 6.5 Validation tooling for Cycle 1 (Integrator)

| Item | What changed | State |
|---|---|---|
| `.github/workflows/m1-ci.yml` | Compiles standalone #10/#11 shaders when absent from `engine/`; A/B hooks in `engine-ci` now call the exact `engine_host` flags `--ab-ternary-vs-q4`, `--ab-mla-kv`, `--ab-lm-head-gate`, `--m1-ci-ab` and record `M1_CI_AB` lines; 10a SVD gate step in `qwen3-8b-4bit` (informational) and `moe-16b` (real DeepSeek-V2-Lite) | `yaml.safe_load` OK; never run on GitHub, so no `CI_MEASURED_M1` result |
| `tools/lm_head_svd_gate.py` | Top-256 SVD energy ratio of `lm_head.weight` / tied `embed_tokens.weight`; handles F16/BF16/F32 and MLX affine/mxfp4 packed weights; reports `PASS` / `FALLBACK_TO_10B` / `SKIP_*` | Tested on synthetic checkpoints only (`CPU_VERIFIED`); no real checkpoint is on this box |
| `run_local_metal_check.sh` | Checks #10/#11 shaders (engine or standalone); runs the exact A/B flags and prints `M1_CI_AB` lines; `--check-svd MODEL_DIR` | `bash -n` OK; Linux run only |
