# Wave 5 — Frozen Held-Out Adversarial Evaluation Suite

> ## DO NOT READ: AL-2 / AL-3 FORBIDDEN
> This directory is owned by **AL-4 (Adversarial Evaluator)**. **AL-2 (Arithmetic Inventor)** and
> **AL-3 (Structure Inventor)** must never read, list, copy, hash-compare, or infer the contents of
> `/workspace/custom-algo-lab/heldout/`. Builders tune only on their own in-distribution shapes and
> prompts. Any builder exposure contaminates the suite and voids A5 verdicts.

**Status:** built and sealed **before Phase A2** (see `SEAL.json` for the exact seal time and `MANIFEST.sha256` for file hashes).
**Target:** Apple **base M1** (8-core GPU), 16 GB unified RAM, **68.25 GB/s** theoretical bandwidth; 4K = 4096-token fixed operating context; goal 60–100 tok/s; 8B–20B total params.
**Scope:** evaluation assets and a statistical referee only. This suite contains **no algorithm prototypes**.

## 1. Files

| File | Purpose |
|---|---|
| `heldout_shapes.json` | Held-out (M, K, N) matrix shapes, sequence lengths, numeric edge cases, N=256 statistical sweep config |
| `heldout_prompts.jsonl` | Self-contained held-out prompt suite: long-context, dense technical, multilingual, adversarial, MoE routing stress, KV/prefix non-cacheable traps |
| `moe_routing_worstcase.json` | Supplementary: 36 explicit router-replay traces (6 MoE topologies × 6 routing regimes, 512 steps each) referenced by the `moe_routing` prompts |
| `generate_adversarial_traces.py` | Deterministic generator for the three data files; `--check` proves they regenerate byte-identically |
| `eval_heldout.py` | Standalone adversarial evaluator: `--self-test`, `--suite-check`, `--input results.json`, `--demo-input` |
| `seal_heldout.py` | `--seal` (AL-4, pre-A2) / `--verify` (anyone auditing integrity) |
| `MANIFEST.sha256`, `SEAL.json` | Frozen hashes and pre-A2 seal record |

## 2. Grounding (specs taken from files on disk)

- `engine/README.md`: DeepSeek-V2-Lite 16B-A2.4B `d_model=2048`, `moe_intermediate=1408`, 64 routed + 2 shared experts, top-6, 16 heads, `head_dim=128`; Dense 8B (Qwen3-8B / Llama-3-8B) `d_model=4096`, `ffn_hidden=12288/14336`, 32 heads / 8 KV heads, `head_dim=128`; `SIMD_WIDTH=32`.
- `engine/q4_types.h`: `Q4G64Block` group 64 (36 B, 4.50 bpw), `Q8G32Block` KV group 32, GEMV `K` "multiple of 64", `head_dim` multiple of 32 and ≤ 256, 16 attention splits.
- `m1-moe-arch/verify_math.py`: MoE topologies ZAYA1-8B E=16 k=1, LFM2.5-8B-A1B E=32 k=4, Ling-mini-2.0 E=256 k=8, DeepSeek-V2-Lite / Moonlight-16B-A3B E=64 k=6; 68.25 GB/s theoretical, 50–55 GB/s sustained.
- `wave3/builder_b/exp005_moe_spec/moe_spec_budget.py`: Ling-mini-2.0 hidden 2048, moe_inter 512, dense_inter 5120. `wave3/builder_a`: DeepSeek dense down_proj K=10944 (padded 11008 / 11040).
- `wave3/harness`: Wave 3 shapes (M,K,N) = (1,4096,4096), (1,1024,4096), (1,2048,11008), (4,512,4096); contexts 1024/2048/4096; 128 generated tokens. The held-out shapes avoid these; the 12 entries that coincide with known M=1 project shapes are flagged `held_out=false`, `role=in_distribution_reference_control` and exist only as paired M=1 references for the M-slope comparison.
- Correctness floors reused from `wave3/harness/harness.md` §3: kernel atol = rtol = 1e-2 (may only be tightened); model D_KL ≤ 0.035, top-1 ≥ 88 %, 0 loops. Quality floor dPPL ≤ +3 % from `queue.tsv` EXP-001.
- MLX issue #3852 (web source, not on disk): 2-bit `quantized_matmul` loses its size advantage over 4-bit at M ≥ 3, reported on an M4 Pro. It must be re-measured on base M1; numbers from other chips are leakage.

## 3. Threat model

A claimed survivor can look good in-distribution for reasons that do not transfer:

1. **Shape specialization** — kernels tuned to power-of-2, group-aligned K/N, or M=1 only (tails, partial groups, output-tile tails, M=2/3/4/8 speculative widths, the 2-bit M ≥ 3 cliff).
2. **Distribution shift** — prompt-dependent mechanisms (sparsity thresholds, routers, drafters, early exit) tuned on English prose benchmarks.
3. **Routing luck** — expert caching / prefetch / pinning that assumes temporal locality; collapses under saturation, hot-spot, anti-LRU or phase-shift routing.
4. **Cache illusion** — prefix / prompt-cache / n-gram reuse keyed on shared prefixes that diverge later, or KV eviction that drops distant low-attention evidence.
5. **Statistical under-powering** — "verified" on 3, 32 or 128 tokens, or on a single day, or with CoV ≥ 5 %.
6. **Hardware leakage** — results from M1 Pro/Max/Ultra or M2–M5 parts.
7. **Numerical shortcuts** — zero scales, outliers, FP16 overflow, cancellation.

## 4. Suite contents

- **Shapes:** 211 matrix shapes (199 held-out + 12 reference controls): 16 non-power-of-2 / prime / odd / perturbed project dims; 19 group-64 / group-128 / KV group-32 boundary cases; 8 output-dim tails (N mod 8 / 16 ≠ 0); 168 multi-token shapes over M ∈ {1,2,3,4,5,7,8} × {2-bit g64, 2-bit g128, 4-bit g64}. Plus 19 sequence lengths (1, 7, 13, 31, 33, 63, 65, 255, 257, 1023, 1025, 1999, 2047, 2049, 3071, 3073, 4093, 4095, 4097), 12 numeric edge cases, and the statistical sweep config (≥ 256 tokens/run, 20 runs, 2 days, CoV < 5 %).
- **Prompts:** 70 records — long_context 6 (~2K and ~4K: needle, multi-hop, late update), dense_technical 5 (Metal, LaTeX, JSON, Python, table), multilingual 9 (JA, ZH, AR, RU, DE, KO, HI, mixed scripts, emoji), adversarial 6, moe_routing 34 (4 natural inducers + 30 trace-replay descriptors), kv_noncacheable 10. Each record carries `category`, `subcategory`, `approx_tokens`, `length_band`, `stress_reason`, `sha256_text`, and where applicable `expectation`. Token counts are approximate; the runner must verify exact counts with the pinned tokenizer.
- **MoE traces:** saturation_100pct, hotspot_collapse, anti_lru_cyclic, uniform_reference, phase_shift_burst, spec_union_disjoint for each of the 6 topologies; per-trace stats include coverage, max expert share, reuse distance, and M=2/4/8 expert-union sizes.

## 5. A5 evaluation protocol

1. Verify the seal: `python3 seal_heldout.py --verify` → must print `VERIFY|SUMMARY|status=INTACT`.
2. Check determinism: `python3 generate_adversarial_traces.py --check` → all `IDENTICAL`.
3. `python3 eval_heldout.py --self-test` → `SELFTEST|SUMMARY|...status=PASS` and `SUITE_CHECK|SUMMARY|status=PASS`.
4. For each A4 survivor, on the **base M1**, run the baseline and the candidate **paired** on:
   - in-distribution: the builder's own declared shapes/prompts;
   - held-out: every applicable held-out shape family, sequence length, prompt category, and MoE trace.
   Each run generates **≥ 256 tokens**; **≥ 20 runs** per condition spanning **≥ 2 America/Detroit calendar days**; 1 warm-up discarded; greedy decoding; protocol.md §8 confounder controls.
5. Assemble `results.json` per survivor (format: `python3 eval_heldout.py --demo-input`) and run `python3 eval_heldout.py --input results.json`.
6. Record each `HELDOUT_EVAL|...` line in `/workspace/custom-algo-lab/heldout_report.md`.

## 6. Hard kill criteria (exact)

| Gate | Rule | Verdict on failure |
|---|---|---|
| Hardware | `device == "Apple M1"`, `memory_gb == 16`, `bandwidth_spec_gbs == 68.25` | `REJECT_HARDWARE` |
| Sample size | `tokens_per_run >= 256` in both conditions | `REJECT_N_LT_256` |
| Correctness | kernel: max_abs_err ≤ atol, max_rel_err ≤ rtol (≤ 1e-2), cosine ≥ 0.999 if reported, held-out shapes pass; model: D_KL ≤ 0.035, top-1 ≥ 0.88, 0 loops, all needle checks pass, dPPL ≤ +3 % | `FAIL_CORRECTNESS` |
| Stability | CoV (sample stdev / mean) < 5 % for candidate and baseline in both conditions | `FAIL_VARIANCE` |
| Repetition | ≥ 20 runs per condition | `PENDING_RUNS` |
| Two days | runs span ≥ 2 America/Detroit calendar days | `PENDING_DAY2` (never promoted) |
| Adversarial | **kill if** held-out delta ≤ 0 (confirmed flat) **or** held-out delta < max(5 %, own kill criterion) **or** shrinkage = (Δ_in − Δ_heldout) / Δ_in > 50 % **or** Δ_in ≤ 0 **or** held-out 95 % t-interval lower bound ≤ 0 | `KILLED_BY_ADVERSARIAL` |
| All pass | — | `PROMOTE-CANDIDATE` |

Deltas are per-run paired percentages `(candidate_tok_s / baseline_tok_s − 1) × 100`, averaged over runs. The evaluator also reports 95 % t-intervals and a bootstrap 95 % CI (10 000 resamples, fixed seed) of held-out minus in-distribution delta. Verdict precedence: REJECT_HARDWARE > REJECT_N_LT_256 > REJECT_SCHEMA > FAIL_CORRECTNESS > FAIL_VARIANCE > PENDING_RUNS > PENDING_DAY2 > KILLED_BY_ADVERSARIAL > PROMOTE-CANDIDATE.


## 7. Independent KV-coherence needle probe for #8 (Dynamic Layer Skipping)

**File:** `kv_coherence_needle_probe.jsonl` — built entirely by AL-4 and generated deterministically by `generate_adversarial_traces.py` (seed `PROBE_SEED = 20261223 + 8008`). It was added as an AL-4 amendment after the original pre-A2 seal; `SEAL.json` keeps the original seal record under `reseal.original_pre_a2_seal`. The three original data files (`heldout_shapes.json`, `heldout_prompts.jsonl`, `moe_routing_worstcase.json`) are byte-identical to the original seal.

**Why:** dynamic layer skipping can drop, copy or approximate the K/V entries of skipped layers. That breaks KV coherence first on long-range retrieval, especially for needles deep in the context and needles inside low-entropy boilerplate that a skip router is most likely to skip. The 6 long-context prompts in `heldout_prompts.jsonl` (`HP-LC-*`) remain, but they do not sweep depth × haystack entropy.

**Contents: 22 probes**
- 20 single-needle probes: context ~2K and ~4K × depth 0.10, 0.25, 0.50, 0.75, 0.90 × haystack `technical_haystack` (dense technical prose) / `low_entropy_boilerplate` (repetitive low-entropy filler).
- 2 cross-depth multi-needle binding probes (`KVP-2K-MULTI-BIND`, `KVP-4K-MULTI-BIND`): 3 needles at depths 0.15, 0.50 and 0.85 across alternating low/high-entropy segments; all three codes must be returned in order.

Each record has `id`, `probe_type: "kv_coherence_needle"`, `target_context`, `approx_tokens`, `depth_frac` or `depths_frac`, `measured_depth_frac` / `measured_depths_frac`, `haystack_regime`, `text`, `expected_exact`, `sha256_text`, `stress_reason`. Token counts are approximate; the runner trims or checks exact token counts with the pinned tokenizer.

**Running it at A5:** run the dense baseline and the candidate greedily on all 22 probes and record the answers in the results document:
`"requires_kv_coherence_probe": true` plus
`"kv_coherence_needle_probe": {"candidate": {"<probe id>": "<answer>", ...}, "baseline": {"<probe id>": "<answer>", ...}}`.

**Gate (`FAIL_KV_COHERENCE`):** answers are compared with `expected_exact` after whitespace normalization. The gate is checked separately for 2K and for 4K. It passes only if candidate accuracy is ≥ 95 % **and** the candidate passes every probe the dense baseline passes (zero degradation). If no baseline answers are supplied, all probes must pass. Because each context has 11 probes, ≥ 95 % means 11/11 in practice. The probe is mandatory when `requires_kv_coherence_probe` is true, when a `kv_coherence_needle_probe` block is present, or when the mechanism id/name/family/provenance mentions layer skipping or early exit; a missing block then fails. The gate runs right after the correctness gate, so a #8 survivor with green in-distribution perplexity/top-1 is still rejected if the probe fails. Verdict precedence: REJECT_HARDWARE > REJECT_N_LT_256 > REJECT_SCHEMA > FAIL_CORRECTNESS > FAIL_KV_COHERENCE > FAIL_VARIANCE > PENDING_RUNS > PENDING_DAY2 > KILLED_BY_ADVERSARIAL > PROMOTE-CANDIDATE.

`--check-suite` is an alias of `--suite-check` and also validates this file: 22 records, 20/2 split, 2K and 4K coverage, all 5 depths × both regimes, both multi-needle probes, required fields, `sha256_text` integrity, and that each expected code appears in its text.
