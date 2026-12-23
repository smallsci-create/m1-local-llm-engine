# Candidate #8 — Dynamic Layer Skipping (true skipping, zero retraining)

- origin = CUSTOM (custom zero-retraining gate, KV-coherence handler, and instrumentation)
- mechanism_novel = YES (novel combination of zero-retraining cosine / residual-norm gating with kv_omit vs latent-kv_a-only coherence accounting for M1 MLA/MoE decode)
- hardware_timings = PENDING_M1
- Owner: Structure Inventor (AL-3), Wave 5 Module A3, Priority #2
- Targets: DeepSeek-V2-Lite-Chat-4bit-mlx (primary; 27 layers, layer 0 dense, 1..26 MoE, hidden 2048), Qwen3-8B-4bit (secondary dense reference; 36 layers, hidden 4096)
- Not a duplicate of Builder B EXP-005 (MoE-Spec) or EXP-014 (KV quant). Unlike LayerSkip-style self-speculation (queue EXP-017), a skipped layer here is never run later to verify, so its weights and KV are really not read.

## Files

| File | Purpose |
|---|---|
| dynamic_layer_skip.py | Byte model (LayerSkipInstrumentation), gates (DynamicLayerSkipGate), KV caches, NumPy surrogate decoder stack, runtime, metrics |
| test_dynamic_layer_skip.py | CPU test suite (13 tests); writes test_results.json and test_output.txt |
| bench_m1_mlx.py | MLX/Metal M1 benchmark; dry-run / auto-fallback on Linux prints analytical bytes and PENDING_M1 |
| dry_run_output.txt, dry_run_auto_output.txt | Output of bench_m1_mlx.py --dry-run and with no flags on this Linux box |
| test_results.json, test_output.txt | Measured CPU results |

## What was built

**True skipping.** When the gate skips layer l for token t, neither attention nor FFN/MoE runs and h_out = h_in. The layer's weights are not read.

**Gates (zero retraining, per token, decided on entry to the layer from already-computed hidden states).**
- residual_norm: per-layer EMA of ||h_l - h_{l-1}|| / ||h_{l-1}||, modulated per token by the incoming residual change relative to its own EMA. Skip if score < tau.
- cosine (ShortGPT / angular style): per-layer EMA of cos(h_l, h_{l-1}), modulated per token by the incoming angular change. Skip if score > tau.
- Layer statistics are updated only when the layer executes.
- Controller: the prompt (prefill, full stack) calibrates the initial threshold by quantile; during decode a PI controller moves tau toward target_skip_rate x n_layers skipped layers per token.
- Protected: layer 0 and the final layer are never skipped (configurable protect_last).

**KV-coherence modes.**
- kv_omit: a skipped (token, layer) writes no KV and owns no slot. The per-layer cache is compacted, so later queries in that layer never see position t and the layer's KV length shrinks.
- kv_lightweight_proj: a skipped (token, layer) still computes its KV entry from the layer input (DS latent cache: kv_a + RoPE key only; DS decompressed cache: kv_a + kv_b; Qwen: k_proj + v_proj) and skips attention and FFN/MoE. Full KV coverage is kept.
- kv_stale_copy: a skipped (token, layer) appends a copy of the latest stored entry of that layer.

**Surrogate.** Quality is measured on a NumPy random-weight pre-norm stack (d=128, 4 heads; DS-like variant with layer 0 dense and MoE top-2 of 8 afterwards) whose residual branches are scaled to give heavy early layers and flatter middle/late layers, on a synthetic order-2 Markov token stream. 6 sequences, 48-token prompt, 64 decode tokens (384 decode tokens per configuration). **This is not a real model.** It tests the mechanism, the accounting and the gate; it does not predict DeepSeek or Qwen quality.

## CPU test result

Command: python3 test_dynamic_layer_skip.py (pytest is not installed on this box; the file is also pytest-collectable).
Result: **13 passed, 0 failed, 13 total** (about 450 s on this Linux CPU).

## Quality / Memory / Throughput deltas

Byte-bound caps are ceilings at unchanged bandwidth (baseline bytes / new bytes - 1). They are not measured speedups. "static" = bounds.md convention: a fixed set of layers skipped for every token (7 MoE layers on DS, 9 on Qwen). "dynamic" = the per-layer skip frequencies actually produced by the cosine gate on the surrogate (skip rate 0.2506 on 27 layers, 0.2501 on 36 layers).

| Model / KV | Ctx | Baseline B/tok | Static kv_omit: bytes saved, share, cap | Static kv_lightweight_proj cap | Dynamic kv_omit cap | Dynamic kv_lightweight_proj cap | Dynamic kv_stale_copy cap | M1 tok/s |
|---|---|---|---|---|---|---|---|---|
| DS decompressed KV | 2K | 1,945,356,544 | 474,005,504; 24.37%; **+32.22%** | +31.07% | +38.73% | +29.72% | +30.80% | PENDING_M1 |
| DS decompressed KV | 4K | 2,511,587,584 | 620,806,144; 24.72%; **+32.83%** | +31.93% | +44.20% | +30.54% | +31.39% | PENDING_M1 |
| DS latent KV (#9) | 2K | 1,442,826,496 | 343,719,936; 23.82%; +31.27% (vs latent baseline) | +30.72% | +31.04% | +29.39% | +29.91% | PENDING_M1 |
| DS latent KV (#9) | 4K | 1,506,527,488 | 360,235,008; 23.91%; +31.43% (vs latent baseline) | +30.90% | +32.24% | +29.56% | +30.06% | PENDING_M1 |
| Qwen3-8B | 2K | 4,559,663,360 | 1,052,246,016; 23.08%; **+30.00%** | +28.45% | +31.76% | +28.46% | +30.01% | PENDING_M1 |
| Qwen3-8B | 4K | 4,861,653,248 | 1,127,743,488; 23.20%; **+30.20%** | +28.74% | +33.54% | +28.75% | +30.21% | PENDING_M1 |

Composition with Candidate #9, gain versus the DS decompressed-KV baseline (bounds.md A9.3): #9 + #8 = 1,099,106,560 B/tok at 2K (+76.99%) and 1,146,292,480 B/tok at 4K (+119.11%).

Lightweight-write weight cost per skipped layer: DS decompressed 1,843,200 B (kv_a + kv_b), DS latent 663,552 B (kv_a only), Qwen 4,718,592 B (k_proj + v_proj).

Memory: kv_omit also shrinks KV storage in skipped layers. In the slot test (27 layers, 48 prompt + 64 decode), total slots were 2,588 with kv_omit versus 3,024 with the other modes, the difference being exactly the 436 decode skips.

### Surrogate quality at target skip rate 0.25 (cosine / residual_norm gates)

| Stack | Gate | KV mode | Skip rate | D_KL | top-1 | dPPL | cos(final hidden) |
|---|---|---|---|---|---|---|---|
| 27 layers | cosine | kv_omit | 0.2506 | 0.1372 | 47.9% | +0.07% | 0.860 |
| 27 layers | cosine | kv_lightweight_proj | 0.2499 | 0.1380 | 48.2% | +0.79% | 0.859 |
| 27 layers | cosine | kv_stale_copy | 0.2478 | 0.1404 | 46.9% | -1.68% | 0.857 |
| 27 layers | residual_norm | kv_omit | 0.2491 | 0.1403 | 52.9% | -2.04% | 0.857 |
| 27 layers | residual_norm | kv_lightweight_proj | 0.2508 | 0.1406 | 48.4% | -3.39% | 0.857 |
| 27 layers | residual_norm | kv_stale_copy | 0.2496 | 0.1426 | 47.9% | -4.53% | 0.855 |
| 36 layers | cosine | kv_omit | 0.2501 | 0.1419 | 58.3% | -1.95% | 0.852 |
| 36 layers | cosine | kv_lightweight_proj | 0.2499 | 0.1424 | 54.4% | -0.95% | 0.851 |
| 36 layers | cosine | kv_stale_copy | 0.2491 | 0.1402 | 56.5% | -2.38% | 0.854 |
| 36 layers | residual_norm | kv_omit | 0.2496 | 0.1430 | 56.8% | -3.74% | 0.852 |
| 36 layers | residual_norm | kv_lightweight_proj | 0.2506 | 0.1453 | 54.7% | -3.13% | 0.850 |
| 36 layers | residual_norm | kv_stale_copy | 0.2507 | 0.1443 | 55.7% | -3.25% | 0.851 |

AL-4 kill thresholds: D_KL <= 0.035, top-1 >= 88%, dPPL <= +3%. On the surrogate at a 25% skip rate every configuration fails D_KL and top-1. dPPL passes in most rows, but dPPL is not informative here because the surrogate is untrained.

Skip-rate sweep (cosine gate, kv_omit, surrogate):

| Target | 27 layers: skip rate, D_KL, top-1 | 36 layers: skip rate, D_KL, top-1 |
|---|---|---|
| 0.05 | 0.0508, 0.0308, 81.3% | 0.0477, 0.0274, 90.9% |
| 0.10 | 0.1003, 0.0578, 74.5% | 0.1002, 0.0583, 81.0% |
| 0.15 | 0.1496, 0.0847, 64.3% | 0.1500, 0.0875, 73.2% |
| 0.25 | 0.2506, 0.1372, 47.9% | 0.2501, 0.1419, 58.3% |

Only the 5% target keeps D_KL under 0.035, and only the 36-layer case also reaches top-1 >= 88%.

## What we learned

**(i) True skipping holds and grows its cap with context.** A skipped layer drops both its weights and its KV slice, so the saved share rises slightly from 2K to 4K (DS 24.37% -> 24.72%, Qwen 23.08% -> 23.20%), unlike weight-only levers that are diluted by growing KV. With per-token dynamic skipping plus kv_omit the gain can exceed the static bound on decompressed-KV DS (+38.7% at 2K, +44.2% at 4K, byte bound), because a layer that is skipped on some tokens stores fewer KV entries, and the tokens that do execute it read a shorter cache. That extra saving needs a compacted per-layer cache. It is small once KV is latent (#9), where the dynamic kv_omit bound is +31.0% / +32.2% against the latent baseline.

**(ii) The KV-cache coherence trap.** Skipping is decided per token and per layer, so layer l's cache is indexed by tokens, not by a fixed layer set. Three consequences:
- If a token that carries information (a needle, a name, a generated fact) skips layer l, kv_omit removes its entry from layer l for every later query, and kv_stale_copy replaces it with another token's entry. kv_lightweight_proj writes the entry the token would have written, because the KV entry depends only on the layer input.
- Needle probe on the surrogate (needle at position 10; influence = change in later final hidden states when the needle is replaced). When the needle is inside the prompt and only decode tokens skip, all three modes are identical (each keeps 91.3% of baseline influence): the prompt is prefilled by the full stack, so the coherence mode does not matter for prompt content. When the needle itself is processed with skipping (a token generated earlier in the same response) and skips layers 12..18, retained influence is 99.7% (kv_omit), 100.2% (kv_lightweight_proj) and 99.7% (kv_stale_copy). When it skips all 25 eligible layers, it is 83.0%, 101.2% and 81.3%. So the trap is real for decode-time tokens and grows with how many layers the needle token skips; lightweight writes avoid it.
- Integration hazard: mlx-lm KVCache derives the RoPE position from its own offset. Leaving holes shifts RoPE positions of later tokens in that layer unless the cache stores absolute positions. kv_lightweight_proj and kv_stale_copy keep the offsets aligned. bench_m1_mlx.py flags rope_position_hazard for kv_omit. The M1 path has not been run.
- Cost of coherence: lightweight writes cost little on DS with latent KV (663,552 B per skipped layer) but more on Qwen (4,718,592 B). Static caps with lightweight writes: DS decompressed +31.07% / +31.93%, DS latent +30.72% / +30.90%, Qwen +28.45% / +28.74%.

**(iii) Zero-retraining quality risk against the AL-4 kill thresholds.** The gate reaches its target reliably: measured skip rates are 0.2478 to 0.2508 across both stacks, both gates and all three KV modes, the controller tracks targets 0.10 / 0.15 / 0.25 (0.1003 / 0.1496 / 0.2506), and protected layers are never skipped. Quality is the problem. On the untrained surrogate, a 25% skip rate gives D_KL of about 0.137 to 0.145 and top-1 of 47% to 58%, far outside D_KL <= 0.035 and top-1 >= 88%. The KV mode barely changes this (spread of about 0.005 in D_KL), so the loss comes from dropping the layer computation itself, not from KV coherence. The surrogate has no trained redundancy, so this is a warning, not a verdict on DeepSeek or Qwen. But the bounds.md note "skipping is lossy unless trained" stands, and zero-retraining 25% skipping should be treated as quality-gated. The real-model check is bench_m1_mlx.py on M1, which reports teacher-forced top-1 agreement and D_KL against the baseline. If 25% fails there, the sweep suggests the usable zero-retraining skip rate may be nearer 5%, where the byte saving is about one fifth of the 25% figure.

**(iv) Composition with Candidate #9 (latent MLA KV).** #9 shrinks DS KV 8.89x, so the KV part of what layer skipping saves shrinks too. The static #8 cap against the latent baseline is +31.27% at 2K and +31.43% at 4K, versus +32.22% / +32.83% against decompressed KV. Combined, #9 + #8 gives +76.99% at 2K and +119.11% at 4K versus the decompressed baseline (byte bound). #9 helps the coherence fix: with a latent cache the lightweight write needs only kv_a (663,552 B per skipped layer), so kv_lightweight_proj costs little.

## Limitations

- All quality numbers are from an untrained NumPy surrogate, not from DeepSeek or Qwen.
- The MLX wrapper path in bench_m1_mlx.py has not been executed (no MLX on this Linux box). It relies on mlx-lm 0.32.x attribute names and must be validated on M1. Its kv_omit quality output is provisional because of the RoPE-offset hazard.
- Per-token kernel launch overhead of the gate (small reductions and host-side decisions) is not modeled in the byte caps.
