# Candidate #9 — Absorbed Latent MLA KV Cache (DeepSeek-V2-Lite-Chat-4bit-mlx)

| Field | Value |
|---|---|
| `origin` | `CUSTOM` — custom NumPy reference (`absorbed_mla.py`), custom CPU test suite, and custom MLX `LatentMLAKVCache` + `DeepseekV2Attention` patch (`bench_m1_mlx.py`). The MLA matrix-absorption algebra itself comes from DeepSeek-V2 (arXiv:2405.04434, §2.1.3 / Appendix C); what is custom here is applying it to mlx-lm 0.32.2's cache layout and verifying it. |
| `mechanism_novel` | `NO` — a lossless representation change (algebraic absorption) that removes mlx-lm 0.32.2's decompressed per-head KV bottleneck. |
| `hardware_timings` | `PENDING_M1` — nothing here ran on an M1; no tok/s is reported or estimated as a measurement. |
| Module | Wave 5 A3, Structure Inventor (AL-3), Priority #1 |
| Date | 2026-12-23 (America/Detroit) |
| Queue | No EXP registered; `queue.tsv` untouched. Not a duplicate of Builder B `EXP-005` (MoE-Spec) or `EXP-014` (Q8/Q4 KV quantization): #9 keeps the KV in FP16 and changes *what* is stored (latent vs decompressed). |
| Held-out | `/workspace/custom-algo-lab/heldout/` was not read, listed, or touched. |

## Files

| File | Purpose |
|---|---|
| `absorbed_mla.py` | NumPy reference: `DecompressedMLAAttention` (mlx-lm 0.32.2 layout), `AbsorbedLatentMLAAttention` (`output_mode="explicit"` = W_UV after attention, `"fused"` = `W_O_abs[h] = W_O_h @ W_UV_h`), caches (`DecompressedKVCache`, `LatentMLAKVCache`, optional FP16 storage), interleaved RoPE + YaRN mscale, and `accounting()` for bytes / FLOPs / AI at any context. |
| `test_absorbed_mla.py` | CPU test suite (built-in runner or pytest). |
| `test_output.txt` | Captured run: **15 passed, 0 failed**. |
| `bench_m1_mlx.py` | M1 MLX/Metal benchmark; `--dry-run` or no mlx → JSON `status: "PENDING_M1"`. |
| `dry_run_output.txt` | Captured `python3 bench_m1_mlx.py --dry-run` on this Linux box. |

## What the mechanism does

mlx-lm 0.32.2 `DeepseekV2Attention` expands the 512-dim latent `c_KV` through `kv_b_proj` into per-head `k_nope` (128) and `v` (128), repeats the 64-dim RoPE key `k_pe` across all 16 heads, and caches `concat(k_nope, k_pe)` + `v` = 16 × (192 + 128) = **5,120** FP16 elements per layer per token.

The absorbed cache stores only what MLA actually compresses to: `c_KV` **after `kv_a_layernorm`** (512) + `k_R` after RoPE (64, stored once, not ×16) = **576** FP16 elements per layer per token.

Decode attention is rewritten so the expansion never happens:

- **Scores:** `q_nope_h · k_nope_h,t = (W_UK_hᵀ q_nope_h) · c_t`. Absorb `W_UK` into the query: `q_nope_abs = einsum('bhld,hdr->bhlr', q_nope, W_UK)` (512-dim), then score against `c_KV`; add `q_pe · k_R`.
- **Values, explicit:** `o_lat_h = Σ_t a_t c_t` (512-dim), then `v_h = o_lat_h @ W_UV_hᵀ`, then the unchanged `o_proj`.
- **Values, fused:** `y = Σ_h o_lat_h @ W_O_abs[h]ᵀ` with `W_O_abs[h] = W_O_h @ W_UV_h` (`[hidden, 512]` per head).

Both are algebraically identical to the decompressed path in exact arithmetic.

## Quality / Memory / Throughput deltas

Quality numbers are **measured on this Linux CPU box** with seeded random weights at full DeepSeek-V2-Lite MLA dims (H=16, d_c=512, d_nope=128, d_rope=64, d_v=128, hidden 2048), 16-token prefill + 32 incremental decode steps unless noted. They test algebraic equivalence, **not** end-to-end model quality on real weights (that needs the M1 run / held-out gate). "Logit KL proxy" = KL between softmaxes of both attention outputs passed through a fixed random 2048→1024 head (stand-in for the LM head, identical for both paths).

| Metric | 2K (2048) | 4K (4096) |
|---|---|---|
| **Quality** — FP32 max abs err, absorbed explicit vs decompressed (incremental) | 2.265e-06 | same algebra (context-independent test) |
| FP32 max abs err, absorbed fused vs decompressed (incremental) | 2.027e-06 | same |
| FP32 max abs err, single-token decode (explicit / fused) | 1.550e-06 / 1.609e-06 | same |
| FP32 max abs err, causal prefill B=2 L=48 (explicit / fused) | 2.146e-06 / 2.325e-06 | same |
| FP32 cosine similarity (all equivalence cases) | ≥ 0.9999999999998 | same |
| FP32 logit KL proxy max (all equivalence cases) | ≤ 1.71e-13 | same |
| FP16 **cache** storage drift, absorbed vs FP32 reference: max abs / rel L2 / cos / KL max | 7.374e-04 / 2.543e-04 / 0.9999999677 / 2.402e-08 | same order |
| FP16 cache, absorbed vs FP16 decompressed cache: max abs / rel L2 / KL max | 1.028e-03 / 3.375e-04 / 4.360e-08 | same order |
| All-FP16 arithmetic, absorbed explicit vs FP16 decompressed: max abs / rel L2 / KL max / proxy top-1 | 3.906e-03 / 1.531e-03 / 4.890e-07 / 0.9792 | same order |
| All-FP16 arithmetic, absorbed fused vs FP16 decompressed: max abs / rel L2 / KL max / proxy top-1 | 7.813e-03 / 2.323e-03 / 1.776e-06 / 0.9792 | same order |
| A5 correctness limits (atol/rtol 1e-2, D_KL 0.035, top-1 88%) | all FP32 and FP16 results inside limits | same |
| **Memory** — KV elements/layer/token | 5,120 → 576 | 5,120 → 576 |
| KV bytes per context token (27 layers, FP16) | 276,480 → 31,104 | 276,480 → 31,104 |
| KV bytes read per decode token | 566,231,040 → 63,700,992 (saved 502,530,048) | 1,132,462,080 → 127,401,984 (saved 1,005,060,096) |
| KV bytes per decode token, GB | 0.5662 → 0.0637 | 1.1325 → 0.1274 |
| KV reduction | **8.888889×** (8.8889×, −88.75%) | **8.888889×** |
| Total bytes/token | 1,945,356,544 → 1,442,826,496 | 2,511,587,584 → 1,506,527,488 |
| KV share of baseline traffic | 29.1068% | 45.0895% |
| Latent KV share of new total | 4.4150% | 8.4567% |
| kv_b weight-byte delta (ideal, 4-bit kept) | 0 | 0 |
| **Throughput** — byte-bound decode cap vs decompressed baseline | **+34.8296%** | **+66.7137%** |
| Bandwidth ceiling @ 68.25 GB/s (analytical, not measured) | 35.0835 → 47.3030 tok/s | 27.1740 → 45.3029 tok/s |
| Actual M1 decode tok/s, baseline and absorbed | `PENDING_M1` | `PENDING_M1` |
| Actual M1 speedup, peak memory, logit parity | `PENDING_M1` | `PENDING_M1` |

Absorbed attention FLOPs per decode token (27 layers): 2,038,431,744 at 2K and 3,963,617,280 at 4K, vs decompressed KV-loop 566,231,040 and 1,132,462,080 (3.6× / 3.5×). KV-loop AI = 30.2222 FLOPs/byte; including absorption FLOPs 32.0000 (2K) / 31.1111 (4K); including kv_b weight bytes 21.3333 / 24.8889. All are below the M1 FP16 ridge (76.19) and FP32 ridge (38.10).

## What we learned

### (i) Why mlx-lm 0.32.2's decompressed KV is the 4K wall
MLA's point is that K and V of all heads are linear images of one 512-dim latent. mlx-lm 0.32.2 throws that away at cache time: it materializes 16 × 128 `k_nope` + 16 × 128 `v`, and also writes the shared 64-dim `k_pe` 16 times (once per head). That is 5,120 elements instead of 576. At 4K the decompressed KV is 1.1325 GB per decode token, **45.1%** of all per-token traffic, more than the routed experts. `portfolio.md` §2 shows the consequence: at survey-achieved bandwidth (~45.96 GB/s) the KV alone exceeds the ≤ 0.919 GB/token budget for 50 tok/s, so no pair of the 8 seed mechanisms reaches 50 tok/s at 4K. The survey 1K→4K slowdown (27.5 → 18.3 tok/s) matches the decompressed-KV byte ratio (bounds.md §1.3), which is consistent with this being the real layout in use. With the latent cache, KV drops to 0.1274 GB at 4K (8.46% of the new total).

### (ii) Absorbed-attention FLOPs and AI: still bandwidth-bound on M1
Absorption moves work: each of the 16 heads now scores a 576-dim vector (512 latent + 64 RoPE) and sums a 512-dim latent, instead of scoring 192 and summing 128. FLOPs rise ~3.5–3.6×. Because the bytes fall 8.89×, arithmetic intensity rises from ~1 FLOP/byte (decompressed KV loop) to 30.22 FLOPs/byte. That is still below the FP16 ridge (76.19) and the FP32 ridge (38.10), so the extra FLOPs are hidden behind memory time. The FP32 compute lower bound (0.784 ms at 2K, 1.524 ms at 4K) is below the latent-KV memory lower bound (0.933 ms, 1.867 ms). The FP32 margin is the narrow one (30.22 vs 38.10), so the decode kernel should keep FP16 accumulation paths where MLX allows, and avoid FP32 copies of the latent cache. There is no hidden compute wall, but kernel efficiency matters more than for the baseline: a poorly fused absorbed kernel could give back part of the byte win through launch and intermediate-traffic overhead. Only the M1 run can show that.

### (iii) Subtle implementation details
1. **Cache `c_KV` after `kv_a_layernorm`.** RMSNorm rescales each token's latent by its own RMS and the learned gain. `W_UK`/`W_UV` are applied to the normalized latent, so the cached vector must be the normalized one. `test_cached_latent_is_post_layernorm` checks the stored tensor equals `rms_norm(compressed_kv)`, and the negative control that caches the pre-norm latent is off by max abs 0.345.
2. **Cache `k_R` after RoPE, at absolute positions, once.** `k_pe` is shared by all heads (MQA-style). Storing it per head is part of the baseline waste. RoPE must use the cache offset; the test checks that a wrong offset changes the output. The interleaved (`traditional=True`) rotation and optional YaRN mscale (on q_pe/k_pe and mscale² on the softmax scale) are matched on both paths; equivalence holds with mscale (max abs 2.44e-06).
3. **Split `kv_b_proj` correctly.** mlx-lm weight is `[H·(128+128), 512]`, reshaped `[H, 256, 512]`; rows `[:128]` are `W_UK_h`, rows `[128:]` are `W_UV_h`. Getting this split wrong per head would silently mix heads.
4. **`W_UK` / `W_UV` absorption vs quantized `kv_b` in 4-bit MLX.** In the 4-bit checkpoint `kv_b_proj` and `o_proj` are `QuantizedLinear` (4.5 bpw). `bench_m1_mlx.py` dequantizes them **once at load** into FP16 absorbed weights, so decode pays no per-token dequant. But FP16 weights are larger than the 4-bit ones they replace, so the "weight-byte delta = 0" in bounds.md holds only if the absorbed weights stay 4-bit (or are dequantized in-kernel). Analytical sensitivity, all 27 layers:
   - **Explicit mode** (FP16 `W_UK` + FP16 `W_UV` replace 4-bit `kv_b`): +81,395,712 B/token. Cap falls from +34.83% to **+27.63%** at 2K and from +66.71% to **+58.17%** at 4K. Still clearly positive.
   - **Fused mode** (FP16 `W_UK` + FP16 `W_O_abs` `[16, 2048, 512]` = 33.5 MB/layer replace 4-bit `kv_b` + 4-bit `o_proj`): +867,041,280 B/token. Cap becomes **−15.78%** at 2K and **+5.81%** at 4K. **Do not use the fused form with FP16 weights on the 4-bit model.** Fused is verified for correctness only; the M1 default is `--output-mode explicit`.
   - Fix to recover the full cap: keep `kv_b` 4-bit and run the absorption as quantized matmuls on row slices of `kv_b_proj` (`mx.quantized_matmul` per head group), or write a Metal kernel that dequantizes `W_UK`/`W_UV` in registers. Not implemented yet.
5. **Prefill vs decode dispatch.** Prefill has L queries, so attention is compute-heavy (AI grows with L) and the absorbed form costs ~3.5× more FLOPs per pair with no byte saving that matters (the latent is written once either way). The patch therefore runs **standard decompressed attention during prefill (L > 1)**, expanding the cached latent through the still-4-bit `kv_b_proj`, and **absorbed latent attention during decode (L == 1)**. The persistent cache is latent in both phases. Chunked prefill works because earlier chunks are stored latent and re-expanded for the chunk's attention. Equivalence of the absorbed form on causal prefill is still tested (it is correct, just not the faster choice).
6. **Numerical drift.** FP32 differences are ~2e-06 max abs (summation order). FP16 cache storage adds ~1e-03 max abs but rel L2 ~3e-04 and KL proxy ~4e-08. Full FP16 arithmetic roughly doubles that (fused slightly more than explicit, because it folds two projections into one FP16 matmul). All are far inside the A5 kill limits, but these are random-weight, single-layer attention outputs; real-model logit parity is `PENDING_M1` (`bench_m1_mlx.py` records `max_abs_err_logits` and greedy token agreement).

### (iv) Composition synergy
- **#9 + AL-2 #1 Ternary 1.58-bit:** #9 shrinks KV bytes, #1 shrinks decoder-linear weight bytes; disjoint components, savings add in bytes. bounds.md A9.3: **projected 62.59 tok/s at 4K** (68.17 at 2K) at survey efficiency, vs 18.30 baseline at 4K. This is the 4K primary track in `portfolio.md` §3.
- **#9 + #5 Adaptive top-K MoE:** also disjoint (routed-expert bytes vs KV bytes). Projected 40.78 tok/s at 4K — helps, but does not clear 50 alone.
- **#9 + #8 Dynamic layer skipping:** partial overlap, because a skipped layer also drops its (latent) KV slice. Projected 40.10 tok/s at 4K. A skip gate must bypass the layer's latent-cache append as well, or the skipped layer's cache positions go stale.
- **#9 + #1 + #8:** projected 80.01 tok/s at 4K (86.70 at 2K).
- Caveat for all compositions: these are byte-bound projections that assume survey bandwidth efficiency carries over to the latent-KV attention kernel, and they assume the absorbed weights stay 4-bit (see iii.4). The FP16-weight explicit variant lowers #9-alone's cap to +58.17% at 4K, which would also lower every composition.
- Relation to Builder B `EXP-014`: KV quantization and latent caching are compatible in principle (quantize the 576-dim latent), but combining them is a separate experiment and is not claimed here.

## Verification log (Linux CPU box)

- `python3 test_absorbed_mla.py` → **15 passed, 0 failed, 15 total** (pytest is not installed on this box; the file is also pytest-compatible).
- `python3 bench_m1_mlx.py --dry-run` → exit 0, `status: "PENDING_M1"`. Running without `--dry-run` on this box gives the same fallback (`mlx/mlx_lm unavailable`). The MLX path itself has **not** been executed anywhere (no mlx on this box) and may need small API fixes on first M1 run.

## Open items for the M1 run
1. Run `python3 bench_m1_mlx.py --model <DeepSeek-V2-Lite-Chat-4bit-mlx> --contexts 2048 4096 --decode-tokens 256 --runs 10` (promotion needs ≥ 20 runs over ≥ 2 calendar days, CoV < 5%).
2. Check parity (`max_abs_err_logits`, greedy agreement) on real weights.
3. Measure actual KV cache bytes via `kv_cache_bytes_allocated` for both modes.
4. Implement 4-bit absorbed matmuls to recover the full byte cap (iii.4).
