# Candidate #3 - Low-Rank Binary Factorization: Quality / Reconstruction Pre-Check

## VERDICT: **KILL ON QUALITY**

No Candidate #3 variant (3a SVD+sign at r=min(m,k)/2, 3b ALS-BMF at r=min(m,k)/2, 3b ALS-BMF at budget-matched rank) clears any AL-4 gate (D_KL <= 0.035, top-1 >= 88%, dPPL <= +3%) on the full-depth DS 27-layer or Qwen 36-layer proxy, in any of the 4 weight regimes (0/4 regimes pass everywhere). Per AL-0 conditional ruling, the Metal kernel investment is skipped.

| Full-depth proxy | Method | D_KL | top-1 | dPPL | logit cosine | Gates |
|---|---|---|---|---|---|---|
| DS 27-layer | Q4G64 baseline (4.50 bpw) | 0.4742 | 8.79% | +60.78% | 0.5244 | FAIL |
| DS 27-layer | Candidate #1 ternary (~1.85 bpw, 5 trits/byte + FP16 scale/64) | 0.9817 | 0.10% | +166.93% | 0.0164 | FAIL |
| DS 27-layer | Candidate #3a SVD+sign binary, r=min/2 | 0.9982 | 0.20% | +171.34% | 0.0015 | FAIL |
| DS 27-layer | Candidate #3b ALS-BMF, r=min/2 | 0.9603 | 0.10% | +161.66% | 0.0384 | FAIL |
| DS 27-layer | Candidate #3b ALS-BMF, budget-matched r | 0.9741 | 0.10% | +164.94% | 0.0232 | FAIL |
| Qwen 36-layer | Q4G64 baseline (4.50 bpw) | 0.5703 | 7.52% | +78.06% | 0.4310 | FAIL |
| Qwen 36-layer | Candidate #1 ternary (~1.85 bpw, 5 trits/byte + FP16 scale/64) | 0.9686 | 0.10% | +163.45% | 0.0362 | FAIL |
| Qwen 36-layer | Candidate #3a SVD+sign binary, r=min/2 | 1.0048 | 0.00% | +173.13% | -0.0019 | FAIL |
| Qwen 36-layer | Candidate #3b ALS-BMF, r=min/2 | 0.9893 | 0.20% | +168.97% | 0.0153 | FAIL |
| Qwen 36-layer | Candidate #3b ALS-BMF, budget-matched r | 0.9776 | 0.10% | +165.82% | 0.0242 | FAIL |

Gate thresholds: D_KL <= 0.035, top-1 >= 88%, dPPL <= +3%. dPPL = exp(mean D_KL(p_ref || p_approx)) - 1, the expected perplexity ratio under the reference distribution. Pooled over 4 regimes x 256 tokens, vocab 2048.

Single-layer reconstruction (mean over 4 scaled shapes x 4 regimes, heavy-tailed activations):

| Method | rel_frob_err | SNR (dB) | output cosine | output rel L2 |
|---|---|---|---|---|
| Q4G64 baseline (4.50 bpw) | 0.1013 | 20.03 | 0.9931 | 0.1134 |
| Candidate #1 ternary (~1.85 bpw, 5 trits/byte + FP16 scale/64) | 0.5240 | 5.81 | 0.8326 | 0.5439 |
| Candidate #3a SVD+sign binary, r=min/2 | 0.8787 | 1.13 | 0.5364 | 0.8633 |
| Candidate #3b ALS-BMF, r=min/2 | 0.6551 | 3.78 | 0.7457 | 0.6730 |
| Candidate #3b ALS-BMF, budget-matched r | 0.6709 | 3.57 | 0.7255 | 0.6901 |

The best low-rank binary variant (Candidate #3b ALS-BMF, r=min/2) has 6.5x the relative Frobenius error of Q4G64 and 1.25x that of Candidate #1 ternary. Ordering on every single-layer metric: Q4G64 < ternary < ALS-BMF < SVD+sign.

### Caveats (read before citing the gate numbers)

1. **The synthetic multi-layer proxy is not calibrated to real models.** Even the Q4G64 baseline fails the logit gates there (DS-27: D_KL 0.4742, top-1 8.79%; Qwen-36: D_KL 0.5703, top-1 7.52%), and so does ternary. The proxy uses untrained random weights, a linear-attention surrogate, and near-uniform logits (entropy ~7.12 of max 7.62 nats), so small perturbations flip argmax easily and Q4 error compounds with depth. Absolute gate pass/fail on this proxy is therefore not decisive by itself. The relative evidence is strong: at a single layer, low-rank binary error is far above Q4G64 and above PTQ ternary, and at every proxy depth low-rank binary is worse than Q4G64 and, at full depth, close to ternary (all near chance-level top-1). A definitive model-level answer needs real checkpoint weights and real tokens, which this pre-check deliberately did not load.
2. Ternary here is plain post-training ternarization (absmean + threshold search + LS scale), not GPTQ-style or trained ternarization, so its error is a PTQ figure.
3. **Runtime constraint missed:** the recorded run took 382.8 s total (single-layer 6.2 s, DS proxy 94.1 s, Qwen proxy 282.6 s) with peak RSS 737 MB, against the requested < 15 s and < 500 MB. Most time goes to SVDs of every proxy weight for the low-rank variants (7 weights x 27/36 layers x 4 regimes x 2 proxies). Not optimized further per wrap-up instruction.
4. Bug found and fixed before this report: the binary group-scale padding mask zeroed the tail of every group instead of only the last group, corrupting factors whenever the grouped axis was not a multiple of 128 (256x176 shape, budget rank 192, DS kv_a dim 72). results.json was regenerated after the fix; the verdict did not change.
5. bounds.md 4.3 says FP16 scale per 64 factor elements = 1.125 bpw; a FP16 scale per 64 is actually 1.25 bpw. 1.125 bpw needs group 128, which is what this pre-check uses (per the task).

## Provenance

~~~
origin            = CUSTOM
mechanism_novel   = YES
hardware_timings  = N/A (KILLED_BEFORE_KERNEL)   (no Metal kernel written; killed on quality per AL-0)
m1_cold_compile   = N/A (KILLED_BEFORE_KERNEL)
m1_tok_s          = N/A (KILLED_BEFORE_KERNEL)
~~~

## Run

~~~bash
cd /workspace/custom-algo-lab/arithmetic/low_rank_binary_precheck
.venv/bin/python precheck_low_rank_binary.py        # writes results.json, prints summary tables
.venv/bin/python test_precheck.py                  # or: .venv/bin/python -m unittest test_precheck -v
~~~

## Method

- Seed 42, numpy only, CPU. Synthetic weights only (no checkpoints, no held-out data).
- Shapes simulated: 256x256 (1:1), 256x176 (2048:1408 DS MoE), 256x768 (1:3 Qwen MLP), 512x512. Full DS/Qwen dims: analytical byte accounting only.
- Regimes: W = U diag(i^-alpha) V^T with random orthogonal U, V for alpha in {0.5, 0.75, 1.0}; Gaussian with 1% input channels x10.
- Activations: Gaussian with 1% channels x10.
- Q4G64: MLX affine 4-bit, group 64 (scale and bias FP16). Ternary: per-row group 64, absmean scale, threshold searched over 0.5-0.9 x absmean, LS scale FP16.
- Binary factors: sign + LS scale per 128-element group, scale stored FP16, per-component scale balancing. 3a: truncated SVD, split sqrt(S), binarize. 3b: ALS-BMF, 15 iterations, initialized from 3a, keeps best iterate.
- Multi-layer proxy: hidden 256; per layer pre-norm RMSNorm, causal linear-attention surrogate (q/k/v/o; DS uses kv_a 72 -> kv_b, Qwen 4 Q heads / 1 KV head), residual, RMSNorm, SwiGLU (DS ff 176, Qwen ff 768), residual. Final RMSNorm + unquantized LM head to 2048 logits, 4 sequences x 64 tokens. Depths 1, 6, 27 (DS) and 1, 6, 36 (Qwen). All decoder-linear weights quantized; LM head untouched.

## Byte accounting (exact, from results.json)

| Matrix | m | k | r=min/2 | bpw/factor elem | effective bpw | bytes / Q4G64 | budget r | budget eff bpw | budget bytes / Q4G64 | ternary bpw |
|---|---|---|---|---|---|---|---|---|---|---|
| DS q | 3072 | 2048 | 1024 | 1.1250 | 0.9375 | 0.2083 | 1229 | 1.1283 | 0.2507 | 1.8500 |
| DS kv_a | 576 | 2048 | 288 | 1.1341 | 0.7266 | 0.1615 | 450 | 1.1299 | 0.2511 | 1.8500 |
| DS kv_b | 4096 | 512 | 256 | 1.1250 | 0.6328 | 0.1406 | 455 | 1.1386 | 0.2530 | 1.8500 |
| DS o | 2048 | 2048 | 1024 | 1.1250 | 1.1250 | 0.2500 | 1024 | 1.1250 | 0.2500 | 1.8500 |
| DS dense/shared MLP up | 2816 | 2048 | 1024 | 1.1250 | 0.9716 | 0.2159 | 1186 | 1.1310 | 0.2513 | 1.8500 |
| DS routed expert gate/up | 1408 | 2048 | 704 | 1.1296 | 0.9531 | 0.2118 | 834 | 1.1283 | 0.2507 | 1.8500 |
| DS routed expert down | 2048 | 1408 | 704 | 1.1317 | 0.9549 | 0.2122 | 834 | 1.1300 | 0.2511 | 1.8500 |
| Qwen q/o | 4096 | 4096 | 2048 | 1.1250 | 1.1250 | 0.2500 | 2048 | 1.1250 | 0.2500 | 1.8500 |
| Qwen k/v | 1024 | 4096 | 512 | 1.1250 | 0.7031 | 0.1562 | 819 | 1.1271 | 0.2505 | 1.8500 |
| Qwen gate/up | 12288 | 4096 | 2048 | 1.1250 | 0.7500 | 0.1667 | 3072 | 1.1250 | 0.2500 | 1.8500 |
| Qwen down | 4096 | 12288 | 2048 | 1.1250 | 0.7500 | 0.1667 | 3072 | 1.1250 | 0.2500 | 1.8500 |
| square_1to1 | 256 | 256 | 128 | 1.1250 | 1.1250 | 0.2500 | 128 | 1.1250 | 0.2500 | 1.8501 |
| ds_moe_2048to1408 | 256 | 176 | 88 | 1.1818 | 0.9972 | 0.2194 | 104 | 1.1619 | 0.2556 | 1.8729 |
| qwen_mlp_1to3 | 256 | 768 | 128 | 1.1250 | 0.7500 | 0.1667 | 192 | 1.1354 | 0.2523 | 1.8500 |
| square_512 | 512 | 512 | 256 | 1.1250 | 1.1250 | 0.2500 | 256 | 1.1250 | 0.2500 | 1.8500 |

Budget-matched rank solves r*(m+k) = m*k, so the factors hold as many elements as W and cost ~25% of Q4G64 bytes.

## Single-layer per case: rel_frob_err (and output cosine)

| Shape | Regime | r (half, budget) | Q4G64 | Ternary | 3a SVD+sign | 3b ALS half | 3b ALS budget | FP SVD ceiling (half) | out cos Q4 / tern / 3a / ALS half / ALS budget |
|---|---|---|---|---|---|---|---|---|---|
| square_1to1 | powerlaw_a0.5 | 128, 128 | 0.0896 | 0.4304 | 0.8324 | 0.7093 | 0.7093 | 0.336 | 0.996 / 0.901 / 0.556 / 0.726 / 0.726 |
| square_1to1 | powerlaw_a0.75 | 128, 128 | 0.0888 | 0.4261 | 0.8656 | 0.5950 | 0.5950 | 0.144 | 0.995 / 0.887 / 0.548 / 0.819 / 0.819 |
| square_1to1 | powerlaw_a1.0 | 128, 128 | 0.0928 | 0.4393 | 0.9126 | 0.5400 | 0.5400 | 0.049 | 0.992 / 0.870 / 0.572 / 0.866 / 0.866 |
| square_1to1 | gauss_outlier1pct | 128, 128 | 0.1394 | 0.6900 | 0.9070 | 0.8073 | 0.8073 | 0.226 | 0.990 / 0.806 / 0.519 / 0.570 / 0.570 |
| ds_moe_2048to1408 | powerlaw_a0.5 | 88, 104 | 0.0882 | 0.5735 | 0.8285 | 0.6814 | 0.6963 | 0.346 | 0.995 / 0.846 / 0.571 / 0.696 / 0.684 |
| ds_moe_2048to1408 | powerlaw_a0.75 | 88, 104 | 0.0871 | 0.5675 | 0.8602 | 0.5835 | 0.5855 | 0.159 | 0.995 / 0.837 / 0.561 / 0.811 / 0.804 |
| ds_moe_2048to1408 | powerlaw_a1.0 | 88, 104 | 0.0913 | 0.5642 | 0.8981 | 0.5263 | 0.5247 | 0.059 | 0.993 / 0.673 / 0.553 / 0.867 / 0.864 |
| ds_moe_2048to1408 | gauss_outlier1pct | 88, 104 | 0.1296 | 0.7464 | 0.9156 | 0.7866 | 0.7835 | 0.276 | 0.986 / 0.638 / 0.479 / 0.590 / 0.533 |
| qwen_mlp_1to3 | powerlaw_a0.5 | 128, 192 | 0.0896 | 0.4295 | 0.8309 | 0.6618 | 0.7173 | 0.336 | 0.996 / 0.898 / 0.561 / 0.747 / 0.689 |
| qwen_mlp_1to3 | powerlaw_a0.75 | 128, 192 | 0.0897 | 0.4287 | 0.8669 | 0.5896 | 0.6713 | 0.144 | 0.995 / 0.884 / 0.560 / 0.831 / 0.766 |
| qwen_mlp_1to3 | powerlaw_a1.0 | 128, 192 | 0.0912 | 0.4306 | 0.9141 | 0.5687 | 0.6446 | 0.049 | 0.993 / 0.855 / 0.525 / 0.862 / 0.783 |
| qwen_mlp_1to3 | gauss_outlier1pct | 128, 192 | 0.1359 | 0.6857 | 0.9207 | 0.8306 | 0.8577 | 0.364 | 0.991 / 0.789 / 0.454 / 0.538 / 0.498 |
| square_512 | powerlaw_a0.5 | 256, 256 | 0.0897 | 0.4289 | 0.8262 | 0.6930 | 0.6930 | 0.319 | 0.996 / 0.898 / 0.566 / 0.723 / 0.723 |
| square_512 | powerlaw_a0.75 | 256, 256 | 0.0912 | 0.4323 | 0.8653 | 0.5751 | 0.5751 | 0.120 | 0.993 / 0.877 / 0.545 / 0.816 / 0.816 |
| square_512 | powerlaw_a1.0 | 256, 256 | 0.0907 | 0.4341 | 0.9126 | 0.5247 | 0.5247 | 0.034 | 0.994 / 0.863 / 0.508 / 0.909 / 0.909 |
| square_512 | gauss_outlier1pct | 256, 256 | 0.1363 | 0.6774 | 0.9019 | 0.8089 | 0.8089 | 0.235 | 0.990 / 0.799 / 0.503 / 0.557 / 0.557 |

## Multi-layer proxy, all depths (pooled over regimes)

| Proxy | Depth | Method | D_KL | top-1 | dPPL | logit cosine | regimes passing |
|---|---|---|---|---|---|---|---|
| DS | 1 | q4g64 | 0.0666 | 51.66% | +6.90% | 0.9332 | 0/4 |
| DS | 1 | ternary | 0.8874 | 0.88% | +143.45% | 0.1121 | 0/4 |
| DS | 1 | lrb_svd_sign | 0.9770 | 0.29% | +166.10% | 0.0267 | 0/4 |
| DS | 1 | lrb_als_half | 0.7930 | 4.49% | +123.77% | 0.2119 | 0/4 |
| DS | 1 | lrb_als_budget | 0.8116 | 3.81% | +127.72% | 0.1921 | 0/4 |
| DS | 6 | q4g64 | 0.2710 | 21.78% | +31.25% | 0.7286 | 0/4 |
| DS | 6 | ternary | 0.9461 | 0.39% | +157.69% | 0.0525 | 0/4 |
| DS | 6 | lrb_svd_sign | 0.9965 | 0.00% | +170.88% | 0.0084 | 0/4 |
| DS | 6 | lrb_als_half | 0.9348 | 1.66% | +155.55% | 0.0687 | 0/4 |
| DS | 6 | lrb_als_budget | 0.9228 | 0.59% | +152.49% | 0.0810 | 0/4 |
| DS | 27 | q4g64 | 0.4742 | 8.79% | +60.78% | 0.5244 | 0/4 |
| DS | 27 | ternary | 0.9817 | 0.10% | +166.93% | 0.0164 | 0/4 |
| DS | 27 | lrb_svd_sign | 0.9982 | 0.20% | +171.34% | 0.0015 | 0/4 |
| DS | 27 | lrb_als_half | 0.9603 | 0.10% | +161.66% | 0.0384 | 0/4 |
| DS | 27 | lrb_als_budget | 0.9741 | 0.10% | +164.94% | 0.0232 | 0/4 |
| Qwen | 1 | q4g64 | 0.1228 | 47.56% | +13.21% | 0.8771 | 0/4 |
| Qwen | 1 | ternary | 0.7404 | 4.98% | +110.53% | 0.2661 | 0/4 |
| Qwen | 1 | lrb_svd_sign | 0.9901 | 0.39% | +169.18% | 0.0144 | 0/4 |
| Qwen | 1 | lrb_als_half | 0.8881 | 3.22% | +143.61% | 0.1189 | 0/4 |
| Qwen | 1 | lrb_als_budget | 0.9309 | 3.03% | +153.79% | 0.0773 | 0/4 |
| Qwen | 6 | q4g64 | 0.3190 | 22.85% | +38.32% | 0.6821 | 0/4 |
| Qwen | 6 | ternary | 0.8889 | 0.59% | +143.58% | 0.1153 | 0/4 |
| Qwen | 6 | lrb_svd_sign | 1.0019 | 0.00% | +172.36% | 0.0023 | 0/4 |
| Qwen | 6 | lrb_als_half | 0.9563 | 0.20% | +160.42% | 0.0455 | 0/4 |
| Qwen | 6 | lrb_als_budget | 0.9328 | 0.68% | +154.51% | 0.0686 | 0/4 |
| Qwen | 36 | q4g64 | 0.5703 | 7.52% | +78.06% | 0.4310 | 0/4 |
| Qwen | 36 | ternary | 0.9686 | 0.10% | +163.45% | 0.0362 | 0/4 |
| Qwen | 36 | lrb_svd_sign | 1.0048 | 0.00% | +173.13% | -0.0019 | 0/4 |
| Qwen | 36 | lrb_als_half | 0.9893 | 0.20% | +168.97% | 0.0153 | 0/4 |
| Qwen | 36 | lrb_als_budget | 0.9776 | 0.10% | +165.82% | 0.0242 | 0/4 |

## Files

- `precheck_low_rank_binary.py`: pre-check script (writes `results.json`)
- `test_precheck.py`: 21 sanity tests (byte math, pack/unpack roundtrip incl. tail groups, metric math, determinism, Q4G64 single-layer quality, verdict consistency)
- `results.json`: exact output of the pre-check
