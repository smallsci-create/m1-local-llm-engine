# Candidate #5 — Adaptive Top-K MoE (per-token cumulative-probability-mass routing)

Structure Inventor (AL-3), Wave 5 Custom Algorithm Lab, Module A3. Written 2026-12-23 (America/Detroit).
Target: `DeepSeek-V2-Lite-Chat-4bit-mlx` on Apple M1 16 GB, batch-1 single-token decode. MoE only.

## Provenance

| Field | Value |
|---|---|
| `origin` | `CUSTOM`. I wrote the nucleus/top-p router, the EMA threshold controller, the simulation suite and the MLX batch-1 dynamic-K patch from scratch. No external repo was copied. |
| Relation to prior work | Adaptive-K MoE routing already exists in the literature. Examples are AdaMoE (token-adaptive routing with null experts) and DynMoE (per-token expert count via top-any gating). The cumulative-mass / nucleus rule used here is the standard top-p idea applied to router probabilities. |
| `mechanism_novel` | `NO`. This is standard cumulative-mass adaptive top-K routing, adapted for M1 batch-1 decode so that unselected expert weights are not read from DRAM, and composed with Candidate #9 absorbed latent MLA KV. |
| `hardware_timings` | `PENDING_M1`. Nothing in this directory is a measured M1 tok/s. |
| Scope vs Builder B | This is single-token decode with a per-token K_t. It is not EXP-005 (MoE-Spec verification-time expert budgeting over speculative draft tokens) and not EXP-014 (KV quantization). No EXP was registered and `queue.tsv` was not touched. `heldout/` was not read. |

## Mechanism

For each token and each MoE layer, the router computes the softmax over 64 experts and takes the static top-6, sorted by probability p(1) ≥ … ≥ p(6). K_t is the smallest K in [k_min=1, k_max=6] for which the cumulative mass reaches `p_thresh`:

- `mass_mode="topk"` (default): the cumulative mass is measured over the top-6-normalized distribution, c_j = Σ_{i≤j} p(i) / Σ_{i≤6} p(i).
- `mass_mode="full"`: the cumulative mass is measured over the full 64-expert softmax, c_j = Σ_{i≤j} p(i).

Only the K_t kept experts are dispatched. With `p_thresh ≥ 1`, the result is exactly static top-6: indices and weights are identical.

**Kept-expert weights: a correction to the brief.** The brief describes DeepSeek-V2-Lite as using "softmax + top-6 renormalization". The mlx-lm 0.32.2 source (`/tmp/mlxlm_src/mlx_lm/models/deepseek_v2.py`, `MoEGate.__call__`) does **not** renormalize. It returns `take_along_axis(softmax(gates)) * routed_scaling_factor`, and Builder B's EXP-005 README also records `norm_topk_prob=false` for V2-Lite. So the static weights are the raw probabilities, and they sum to less than 1. The prototype therefore defaults to `renorm="none"`: kept experts keep their original static weights. The brief's `renorm="preserve_norm"` option, which rescales the kept weights so they sum to the static top-6 sum, is still implemented. In the CPU simulation it produced **more** drift, not less (see the table below). The reason is structural: rescaling multiplies the kept experts by S_top6 / S_kept > 1, which moves the routed branch's magnitude away from what the model was trained with. This finding comes from random-weight simulation and needs confirmation on the real model on M1.

An optional online EMA controller adjusts `p_thresh` after every decode token, using the mean K over the 26 MoE layers: `thr += lr · (target − ema(K))`. This holds K_avg near 3.0 when prompt entropy changes.

## CPU simulation results (Linux box, measured; synthetic router regimes)

Command: `python3 adaptive_topk_moe.py --json sim_results.json`. Setup: 1024 tokens per regime, a random-weight SwiGLU MoE layer (hidden 256, intermediate 176, 64 routed + 2 shared experts), and synthetic router distributions. **These quality numbers are proxies. They are not AL-4 held-out measurements and say nothing about real-model D_KL, top-1 or dPPL.**

Calibration on the mixed regime: `p_thresh = 0.6561` gives K_avg = 3.0000 on the calibration set. On the mixed evaluation set, K_avg = **2.9219**.

Default configuration: topk mass, `renorm="none"`, fixed threshold 0.6561.

| Regime (mean router entropy) | K_avg | P(K=1..6) | Retained top-6 mass | MoE out rel-L2 | Cosine mean / min | Logit KL proxy | Top-1 proxy | Routed bytes saved/tok |
|---|---|---|---|---|---|---|---|---|
| peaked / confident (2.12 nats) | 1.655 | .491 / .393 / .086 / .030 / 0 / 0 | 0.804 | 0.0762 | 0.9960 / 0.9406 | 0.00179 | 0.9150 | 549.68 MB |
| mixed / realistic (3.15 nats) | 2.922 | .121 / .215 / .285 / .379 / 0 / 0 | 0.739 | 0.0728 | 0.9969 / 0.9751 | 0.00119 | 0.9199 | 389.44 MB |
| flat / uncertain (4.10 nats) | 3.999 | 0 / 0 / .001 / .999 / 0 / 0 | 0.706 | 0.0348 | 0.9994 / 0.9980 | 0.00021 | 0.9668 | 253.16 MB |

Ablations at the same K distribution:

| Variant | mixed rel-L2 | mixed cosine | mixed KL proxy | mixed top-1 proxy | flat K_avg | peaked K_avg |
|---|---|---|---|---|---|---|
| topk mass, `none` (default) | 0.0728 | 0.9969 | 0.00119 | 0.9199 | 3.999 | 1.655 |
| topk mass, `preserve_norm` | 0.1126 | 0.9934 | 0.00311 | 0.8926 | 3.999 | 1.655 |
| full mass, `none` | 0.0884 | 0.9933 | 0.00263 | 0.9014 | **6.000** | 1.210 |
| full mass, `preserve_norm` | 0.1635 | 0.9811 | 0.00970 | 0.8428 | 6.000 | 1.210 |

EMA controller, topk mass: on a regime-shifting stream (peaked → mixed → flat → mixed, 1200 steps), K_avg overall = **3.0008** and second half = 2.9900. On stationary streams, K_avg over the last 1000 steps was peaked 2.996, mixed 3.006 and flat 3.000. With full mass, the shifting stream gave 3.0492.

Threshold sweep, mixed regime, default weights: p = 0.5 gives K_avg 2.13 and top-1 0.897. p = 0.7 gives K_avg 3.16 and top-1 0.927. p = 0.9 gives K_avg 4.99 and top-1 0.972. p = 1.0 gives K_avg 6 and an exact match to static.

Shared-expert cushion (default): looking at the routed branch alone, mixed rel-L2 is 0.337 and cosine is 0.932. With the 2 shared experts added back, rel-L2 drops to 0.073 and cosine rises to 0.997.

## Quality / Memory / Throughput deltas

Memory figures are exact analytical bytes per token at 4.5 bpw. Throughput figures are **byte-bound caps** (B_base / B_new − 1 at unchanged achieved bandwidth), not measured speedups.

| Configuration | Bytes/token baseline → adaptive | Routed bytes saved | Incremental cap | Gain vs decompressed-KV baseline | Quality | M1 tok/s |
|---|---|---|---|---|---|---|
| DS 2K, decompressed KV, #5 alone | 1.945357 GB → 1.565805 GB | 379.55 MB | +24.24% | **+24.24%** | PENDING_M1 (real model) | **PENDING_M1** |
| DS 4K, decompressed KV, #5 alone | 2.511588 GB → 2.132036 GB | 379.55 MB | +17.80% | **+17.80%** | PENDING_M1 | **PENDING_M1** |
| DS 2K, #9 latent MLA KV + #5 | 1.442826 GB → 1.063275 GB | 379.55 MB | +35.70% | +82.96% | PENDING_M1 | **PENDING_M1** |
| DS 4K, #9 latent MLA KV + #5 | 1.506527 GB → 1.126976 GB | 379.55 MB | **+33.68%** | +122.86% | PENDING_M1 | **PENDING_M1** |

At the measured mixed-regime K_avg of 2.9219, the caps are slightly higher: +25.03% at 2K and +18.35% at 4K. These figures are for reference only; the pinned target remains K_avg = 3.

Quality kill thresholds for the real model (AL-4): D_KL ≤ 0.035, top-1 ≥ 88%, dPPL ≤ +3%. The simulation proxies are below these bars, but they cannot stand in for the real gate. `bench_m1_mlx.py` computes real D_KL, top-1 agreement and dPPL against the stock model on M1.

Overhead that the caps ignore: the patch reads K_t back to the host once per MoE layer (26 syncs per decode token), and it adds a sort of the top-6. Both cost time, so the realized gain will be below the cap. The M1 run has to measure this; `--buckets` offers a middle ground.

## What we learned

1. **Batch-1 decode on M1 suits per-token dynamic K_t.** With one token per step, the expert set that gets read is exactly that token's K_t experts. There is no batch dimension over which expert choices would be unioned or padded, so every dropped expert is a dropped DRAM read: 4,866,048 B per expert per layer, or 126.5 MB per token across 26 layers. In batched GPU inference, a token with K_t = 2 shares its expert batch with tokens that need K = 6, so the savings mostly show up as FLOPs, not bytes. Decode on M1 is bandwidth-bound (AI ≈ 3.56 FLOPs/byte against a 76 FLOPs/byte ridge), which is why skipping reads is the lever that matters here.
2. **V2-Lite does not renormalize its top-6, and keeping the original weights beat rescaling.** The brief assumed renormalized top-6 weights, but mlx-lm 0.32.2 uses the raw probabilities. Rescaling the kept weights up to the static top-6 sum (`preserve_norm`) increased drift in every regime of the simulation: mixed rel-L2 went from 0.073 to 0.113, and the KL proxy from 0.0012 to 0.0031. The two shared experts are always evaluated and do not depend on routing, so they dilute the routed-branch error. On mixed tokens, routed-only rel-L2 of 0.337 falls to 0.073 once the shared experts are included. Both findings come from random weights and need checking on the real model.
3. **Dynamic-K dispatch must not pad to a static shape of 6.** `SwitchGLU` passes its index tensor to `mx.gather_qmm(rhs_indices=...)`, which reads the experts named in that tensor. A (1,1,6) tensor padded with repeated or zero-weight slots would still read 6 experts' worth of indices and save nothing. The patch therefore sorts the static top-6 by score and passes `inds_s[..., :K_t]`. The price is one host sync per MoE layer to learn K_t. The bucketed option `--buckets 1 2 3 4 6` rounds K_t up to the next bucket and dispatches the next-best static experts, trading some bytes for fewer distinct shapes. Dispatching only K_t experts is correct by construction in the NumPy reference: sliced dispatch and padded dispatch give identical outputs (tested). That gather_qmm reads only the indexed experts on Metal is assumed from the API and still has to be confirmed on M1, for example with a byte or bandwidth counter.
4. **Normalized vs full mass changes where the savings come from.** Top-6-normalized mass gives a smoother K distribution, but at the threshold calibrated for K_avg = 3, high-entropy tokens plateau at K = 4 and never reach K = 5–6. Full-softmax mass does fall back to K = 6 on flat tokens. The cost is that it pushes confident tokens down to K ≈ 1.2, and the mixed-regime drift is larger (rel-L2 0.088 vs 0.073). The default is topk mass. Which mode is better depends on the real router's entropy distribution, which `--dump-router` records on M1.
5. **Composition.** #5 reduces routed-expert bytes and #9 reduces KV bytes, so the savings add in bytes. Under latent KV at 4K, routed experts are 50.39% of traffic, and #5 adds +33.68% on top of #9 alone (+122.86% combined against the decompressed baseline). AL-2 weight formats (#1/#2/#3) shrink the bits per weight of whatever experts remain, so they multiply with #5 on the routed part: routed bytes become (K_avg/6) × (bpw_new/4.5). #8 layer skip removes whole MoE layers, so #5 acts only on the layers that remain. The EMA controller matters for composition because a fixed threshold calibrated on one prompt mix drifts when the workload changes. The controller held K_avg within ±0.01 of 3.0 on every stationary synthetic regime.

## Files

- `adaptive_topk_moe.py`: routers, EMA controller, MoE layer simulator, byte accounting, regime sweep. `--renorm`, `--mass-mode` and `--json` are supported.
- `test_adaptive_topk_moe.py`: 30 CPU tests (unittest; pytest is not installed on this box).
- `bench_m1_mlx.py`: M1 MLX runner with the dynamic-K patch. It falls back to a dry run on Linux and reports `status: "PENDING_M1"`.
- `sim_results.json`, `sim_results_preserve_norm.json`, `sim_results_full_mass.json`: sweep outputs.

## Open items for M1

- Measure decode tok/s for stock vs adaptive at 2K and 4K with N ≥ 256 tokens and ≥ 20 runs. All timings are PENDING_M1.
- Run the real-model quality gate (D_KL, top-1, dPPL) and recalibrate `p_thresh` on real router dumps.
- Run `--check-equivalence`: with p_thresh = 1.0, greedy output must be identical to stock.
- Compare `renorm` none vs preserve_norm, and mass mode topk vs full, on the real model.

## Review Flags Addressed (Zero-Retraining, Provenance, and Variable-K Metal Engine Interface)

### 1. Zero-Retraining Heuristic Confirmation
- **Confirmed: 100% zero-retraining inference-only heuristic.** Candidate #5 operates directly on the frozen base `DeepSeek-V2-Lite-Chat-4bit-mlx` softmax router weights (`2048 -> 64`, `norm_topk_prob=false`) using a cumulative probability mass threshold `p_thresh` (calibrated offline on sample router logs or tracked online via the 1-parameter EMA controller) with `k_min = 1, k_max = 6`. Zero router fine-tuning, zero auxiliary losses, and zero checkpoint weight modifications are required.

### 2. Explicit Provenance & Delta vs Published Literature
- `origin = CUSTOM` (custom nucleus/top-p router, EMA threshold controller, simulation suite, and MLX/Metal dynamic-K dispatch patch; no external repo copied).
- `mechanism_novel = NO` (standard cumulative-mass / nucleus adaptive-K routing, related to AdaMoE and DynMoE).
- **What differs from published adaptive-K literature (AdaMoE, DynMoE):**
  - AdaMoE inserts trained "null experts" and DynMoE trains per-expert thresholds/gates; both require retraining. Candidate #5 is strictly **zero-retraining** on the frozen base checkpoint.
  - Preserves DeepSeek-V2-Lite's native `norm_topk_prob=false` un-renormalized raw softmax weights (`renorm="none"`), which outperformed top-K rescaling in CPU simulation.
  - Explicitly targets **batch-1 Apple M1 DRAM-read skipping** (where every dropped expert saves `4,866,048 B/layer`, avoiding static-shape `k=6` padding) rather than batched GPU FLOP reduction.
- **Custom runtime/Metal piece:** `bench_m1_mlx.py` (dynamic `inds_s[..., :K_t]` slicing + `--buckets` fallback for MLX `SwitchGLU`) plus the zero-host-sync variable-K Metal kernel interface below for `/workspace/engine/q4_gemv_apple7.metal`.

### 3. Variable-K Engine Interface for `/workspace/engine/q4_gemv_apple7.metal` & `decode_ops_apple7.metal`
Matches the existing `MoeGemvParams` / `MoeReduceParams` POD structs in `/workspace/engine/q4_types.h`:

| Buffer / Param | Type | Shape / Alignment | Semantics |
|---|---|---|---|
| `active_k` | `device const uint*` | `[1]` (4-byte aligned, GPU-resident) | Per-token active expert count `K_t ∈ [1, k_max]` (`k_max = params.top_k = 6`), written directly by the GPU router kernel to eliminate 26 CPU host syncs/token. |
| `expert_ids` | `device const uint*` (`[[buffer(2)]]` in `moe_q4_gemv`, `[[buffer(3)]]` in fused gate/up) | `[k_max]` (`uint32`) | Expert indices in `[0, 63]`, sorted descending by router probability. Slots `[0 .. active_k - 1]` are valid; slots `[active_k .. k_max - 1]` are ignored (optional sentinel `0xFFFFFFFFu`). |
| `expert_weights` | `device const float*` (`[[buffer(3)]]` in `moe_q4_gemv`, `[[buffer(1)]]` in `moe_reduce`) | `[k_max]` (`float32`) | Raw softmax weights `p(i) * routed_scaling_factor` (`renorm="none"` default) for slots `[0 .. active_k - 1]`; `0.0f` for slots `[active_k .. k_max - 1]`. |
| `params.top_k` | `A7_UINT32` in `MoeGemvParams` / `MoeReduceParams` | scalar (`= k_max = 6`) | Static upper bound used to size the Metal dispatch grid `(ceil(N / 16), k_max, 1)` without CPU readback. |

**Exact kernel guard change (zero CPU sync, zero wasted DRAM reads):**
- In `/workspace/engine/q4_gemv_apple7.metal` (both `moe_q4_gemv` and fused gate/up):
  ```metal
  const uint k_eff = min(*active_k, params.top_k);
  if (k_slot >= k_eff || base_row >= params.N) { return; }
  ```
  Threadgroups for `k_slot >= k_eff` exit immediately before issuing any `Q4G64Block` weight loads from DRAM.
- In `/workspace/engine/decode_ops_apple7.metal` (`moe_reduce`):
  ```metal
  const uint k_eff = min(*active_k, params.top_k);
  for (uint k = 0; k < k_eff; ++k) {
      acc = fma(expert_weights[k], float(expert_out[(ulong)k * (ulong)params.dim + gid]), acc);
  }
  ```
