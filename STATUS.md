# STATUS.md — Apple M1 16 GB Local LLM Project: Single Source of Truth (Waves 1–5)

**Maintained by:** Integrator & Scribe
**Snapshot taken:** 2026-12-23, about 3:28 PM ET (America/Detroit). `/workspace/engine/` was being changed by the Metal Kernel Engineer throughout this audit (MXFP4 files appeared at 3:22–3:28 PM ET), so the engine section describes the engine as of about 3:28 PM ET.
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

### 2.2 Prototype Freeze (user-approved efficiency pivot)

- **No new prototypes** until real Apple Silicon Metal execution and ruler measurements land.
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
- Reference survey figures (not measurements): MoE 27.5 tok/s at 1K and 18.3 tok/s at 4K (protocol.md §2). The modeled 10.6 tok/s Qwen baseline in `queue.tsv` is never used as the baseline.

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
| AL-4 | `heldout/`, `heldout_report.md` | Held-out suite sealed pre-A2 at 2:00:51 PM ET (7/7 OK); re-sealed at 2:35:02 PM ET with the KV-coherence probe for #8 (8/8 OK). **A5 adversarial evaluation has not started; no survivors evaluated.** |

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

## 5. Open Blockers

1. **No Apple Silicon execution yet.** All five Wave 2 M1 gate numbers, the Wave 3 baseline, and every engine GPU path are `PENDING_M1`.
2. **Wave 3 on HOLD** until the harness reproduces the Wave 2 M1 baseline. No Referee verdicts exist.
3. **MXFP4 kernel in flight** (Metal Kernel Engineer). The combined-stack integration waits for it.
4. **#8 kv_lightweight_proj is not yet in `/workspace/engine/`.** MXFP4 is landing (kernel, CPU ops, ledger Mode 3, tests) but is not yet wired as the kv_b format of the combined `#9 + #1 + #5 + #8` stack. `engine/README.md` is stale about MXFP4.
5. **Validation scripts present but never executed on Apple hardware:** `.github/workflows/m1-ci.yml` (YAML parses) and `run_local_metal_check.sh` (`bash -n` passes).
6. **Quality gates on the real checkpoint** (ternary #1, layer skip #8, kv_b format) are unrun. Wave 5 A5 has not started.
7. **M4 floor sign-off needed:** seed and reference model (§2.1). The throughput target also differs between documents (50–100 vs 60–100 tok/s).
