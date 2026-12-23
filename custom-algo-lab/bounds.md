# Wave 5 — Module A1: Bounds Before Code (`bounds.md`)

**Author:** First-Principles Deriver (AL-1)
**Date:** 2026-12-23 (America/Detroit)
**Scope:** decode throughput bounds for the 8 seed mechanisms on Apple M1 16 GB, at **both 2K (2048) and 4K (4096)**, because the gate context (2K vs 4K) is not locked.
**Rule compliance:** no prototype code was written. Every number below was produced by inline `python3 -c` arithmetic in the shell; no script files were saved. All caps are single numbers (no ranges).

---

## 0. Summary table

Cap = maximum decode tok/s improvement over the same model's MLX 4-bit baseline at the same context, at unchanged achieved bandwidth (so cap = B_base / B_new − 1). Primary DeepSeek accounting uses the KV layout that mlx-lm 0.32.2 actually stores (decompressed per-head KV, section 1.3). "DS" = DeepSeek-V2-Lite-Chat-4bit-mlx, "Qwen" = Qwen3-8B-4bit.

| # | Mechanism | Class | Bottleneck touched | Byte-share touched, DS 2K / 4K | Byte-share touched, Qwen 2K / 4K | Cap DS 2K / 4K | Cap Qwen 2K / 4K | Verdict |
|---|---|---|---|---|---|---|---|---|
| 1 | LUT / bit-serial 1.58-bit GEMV | BOTH | bytes/token | 64.7% / 50.1% | 85.7% / 80.4% | 65.8% / 44.4% | 112.4% / 98.5% | **SURVIVE** |
| 2 | 2:4 structured sparsity on decoder linears | BOTH | bytes/token | 64.7% / 50.1% | 85.7% / 80.4% | 16.8% / 12.5% | 23.5% / 21.7% | **SURVIVE** |
| 3 | Low-rank binary factorization | BOTH | bytes/token | 64.7% / 50.1% | 85.7% / 80.4% | 104.8% / 65.7% | 235.6% / 192.8% | **SURVIVE** (byte bound only; quality risk highest) |
| 4 | Tropical (min-plus) attention | BOTH | **FLOPs-only** | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% | **KILL** |
| 5 | Adaptive top-K MoE (K_avg floor 3) | MOE-CAPABLE | bytes/token | 39.0% / 30.2% | n/a (0.0%) | 24.2% / 17.8% | 0.0% / 0.0% | **SURVIVE** (MoE only) |
| 6 | Retrieval-augmented skip (lossless verified speculation) | BOTH | bytes/token (amortized across 1.875 tokens per pass) | 100% amortized, but routed union grows 3.47x | 100% amortized | 0.0% / 7.3% | 87.5% / 87.5% | **KILL on DS at 2K** (0.0% < 5%); SURVIVE on DS at 4K and on Qwen |
| 7 | Cross-request KV cache reuse | BOTH | **prefill-only / decode-neutral** | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% | **KILL** (for decode) |
| 8 | Dynamic layer skipping / early exit (7 of 27 DS layers; 9 of 36 Qwen layers) | BOTH | bytes/token (weights and KV of skipped layers) | 24.4% / 24.7% | 23.1% / 23.2% | 32.2% / 32.8% | 30.0% / 30.2% | **SURVIVE** |
| 9 | Absorbed Latent MLA KV Cache (addendum; added after GATE A1 pass) | MOE-CAPABLE | bytes/token (KV cache reads) | 29.1% / 45.1% | n/a (0.0%) | 34.8% / 66.7% | 0.0% / 0.0% | **SURVIVE** (DS only) |

Separate attention / KV-traffic ceilings (eliminating 100% of KV-cache reads), section 3:

| Model | 2K | 4K |
|---|---|---|
| DeepSeek-V2-Lite (decompressed KV, mlx-lm) | **41.1%** | **82.1%** |
| DeepSeek-V2-Lite (absorbed MLA latent KV, hypothetical) | **4.6%** | **9.2%** |
| Qwen3-8B-4bit | **7.1%** | **14.2%** |

Verdict counts on the primary (DS) target: SURVIVE = 1, 2, 3, 5, 8 (and 6 at 4K only). KILL = 4, 7 (and 6 at 2K).

Addendum update: Candidate #9 (Absorbed Latent MLA KV Cache) also SURVIVES on DS (34.8% at 2K / 66.7% at 4K). See "A1 Addendum" at the end.

---

## 1. Ground truth used (from the workspace)

| Item | Value | Source |
|---|---|---|
| Bandwidth | 68.25 GB/s spec (decimal GB); sustained model values 50 / 55 GB/s | `m1-moe-arch/verify_math.py`, `m1_instrumentation/protocol.md` |
| Weight format | MLX 4-bit affine, group 64: 32 B payload + FP16 scale + FP16 bias = 36 B / 64 = **4.50 bpw** | `engine/q4_types.h` (`Q4G64Block`) |
| Qwen3-8B-4bit | 36 layers, hidden 4096, intermediate 12288, 32 Q heads, 8 KV heads, head_dim 128, vocab 151936, **untied** embeddings, total 8,190,427,136 params = 4.607 GB at 4.5 bpw | `hf1_forager/baseline_math.py`, `listening-post/cards/LP-009.md`, `wave3/builder_a/README.md` |
| DeepSeek-V2-Lite | 27 layers (layer 0 dense, layers 1..26 MoE), hidden 2048, dense intermediate 10944, moe_intermediate 1408, 64 routed + 2 shared experts, top-6, MLA (16 heads, kv_lora_rank 512, qk_nope 128, qk_rope 64, v 128, no q-LoRA), vocab 102400, untied, softmax router, total 15,706,357,760 params = 8.835 GB at 4.5 bpw (repo 8.84 GB) | `wave3/builder_b/exp005_moe_spec/moe_spec_budget.py`, `wave3/builder_a/exp010_ternary_bitplane/exp010_ref.py`, `engine/README.md` |
| DeepSeek KV layout | **mlx-lm 0.32.2 caches decompressed per-head KV**: concat(k_nope, k_pe) 192 + v 128 per head × 16 heads = 5120 elements/layer/token. The absorbed latent (512 + 64 = 576) is "NOT what mlx-lm 0.32.2 stores". `engine` attention kernels likewise use 16h / 16kv. | `wave3/builder_b/exp014_kv_quant_attn/kv_quant_attn.py`, `engine/README.md` |
| Ternary packing | EXP-010: 5 trits/byte base-3 (1.60 bpw payload) + FP16 scale per 160 weights = 34 B / 160 = 1.70 bpw; with K padding to multiples of 160: 1.7208 bpw on Qwen linears, 1.7398 bpw on DS active linears | `wave3/builder_a/exp010_ternary_bitplane/exp010_ref.py`, `wave3/builder_a/README.md` |
| Survey references | DS 27.5 tok/s at 1K, 18.3 tok/s at 4K (survey figures, **not measured on this M1**); no M1 timing exists yet anywhere in the workspace | `m1_instrumentation/protocol.md`, `wave3/harness/harness.md` |
| Prior 2:4 / KV notes | LP-009 (byte-share ceiling, metalSPARSE Eq. 1), LP-010 (Qwen KV 6.2% at 2K, 11.6% at 4K, counted against stored weights incl. the embedding table) | `listening-post/` |

### 1.1 Roofline
- FP16 ridge = 5200 GFLOP/s / 68.25 GB/s = **76.19 FLOPs/byte**. FP32 ridge = 2600 / 68.25 = **38.10 FLOPs/byte**.
- Batch-1 decode GEMV at 4.5 bpw: AI = 2 FLOPs / (4.5/8 B) = **3.556 FLOPs/byte**, which is 21.4x below the FP16 ridge and 10.7x below the FP32 ridge. Decode is strictly bandwidth-bound. The compute-bound crossover is at batch 76.19 × 4.5 / 16 = 21.4 tokens (FP16).
- Consequence: a mechanism helps decode only if it reduces **bytes per emitted token**. Cutting FLOPs without cutting bytes cannot raise decode tok/s.

### 1.2 Per-token byte accounting convention
- The input embedding table is **not** streamed: only one row is looked up (Qwen 2,304 B, DS 1,152 B at 4.5 bpw). The LM head **is** fully read every token.
- LP-010 / `baseline_math.py` count the full 4.607 GB stored weights (including the embedding table) as per-token traffic, giving Qwen 5.211 GB/token at 4K. The physically read traffic is 4.862 GB/token at 4K. This document uses physically read bytes; shares differ by that amount (Qwen KV share 12.42% here vs 11.6% in LP-010).
- KV cache: FP16. Norms: FP16 (Qwen also has q/k head norms). Router: 4.5 bpw (DS router share is 0.10% at 2K).
- Activations and intermediates are ignored (≪ 0.1%).

### 1.3 DeepSeek KV: decompressed vs latent
The survey tok/s ratio 27.5 / 18.3 = 1.503 equals the decompressed-KV byte ratio between 1K and 4K (1.6622 GB / 2.5116 GB gives 1.511), and implies the same achieved bandwidth at both contexts: 45.71 GB/s at 1K and 45.96 GB/s at 4K (67.0% and 67.3% of 68.25). Under latent KV the byte ratio is only 1.068, which would not explain the survey drop. **Primary accounting therefore uses decompressed KV**; latent KV is shown as a sensitivity because switching to an absorbed-MLA cache is itself a KV-byte lever (not one of the 8 seeds).

---

## 2. Exact per-token memory traffic (derivation 1)

### 2.1 Qwen3-8B-4bit component params
| Component | Params | Bytes at 4.5 bpw |
|---|---|---|
| Attention projections (q 4096×4096, k 1024×4096, v 1024×4096, o 4096×4096) × 36 | 1,509,949,440 | 849,346,560 |
| FFN (gate, up, down) × 36 | 5,435,817,984 | 3,057,647,616 |
| LM head | 622,329,856 | 350,060,544 |
| Embedding lookup (1 row) | 4,096 | 2,304 |
| Norms (FP16) | | 616,448 |
| KV per context token: 36 × 2 × 8 × 128 × 2 B | | 147,456 |

### 2.2 DeepSeek-V2-Lite component params
| Component | Params | Bytes at 4.5 bpw |
|---|---|---|
| MLA projections per layer: q 2048×3072 = 6,291,456; kv_a 2048×576 = 1,179,648; kv_b 512×4096 = 2,097,152; o 2048×2048 = 4,194,304; total 13,762,560 × 27 | 371,589,120 | 209,018,880 |
| Dense MLP layer 0 (3 × 2048 × 10944) | 67,239,936 | 37,822,464 |
| Shared experts (2 × 1408) × 26 | 449,839,104 | 253,034,496 |
| Routed experts, 6 × 26 × (3 × 2048 × 1408 = 8,650,752) | 1,349,517,312 | 759,103,488 |
| Routers 26 × 64 × 2048 | 3,407,872 | 1,916,928 |
| LM head | 209,715,200 | 117,964,800 |
| Embedding lookup (1 row) | 2,048 | 1,152 |
| Norms (FP16) | | 263,296 |
| KV per context token, decompressed: 27 × 5120 × 2 B | | 276,480 |
| KV per context token, latent: 27 × 576 × 2 B | | 31,104 |

Active read params incl. LM head = 2,451,308,544 (2.45B; the "2.4B active" label).

### 2.3 Bytes/token and information-theoretic ceilings at 68.25 GB/s

| Context | Qwen bytes/token | Qwen ceiling | DS bytes/token (decompressed KV) | DS ceiling | DS bytes/token (latent KV) | DS ceiling (latent) |
|---|---|---|---|---|---|---|
| 0K | 4.2577 GB | 16.030 tok/s | 1.3791 GB | 49.488 tok/s | 1.3791 GB | 49.488 tok/s |
| 1K | 4.4087 GB | 15.481 tok/s | 1.6622 GB | 41.059 tok/s | 1.4110 GB | 48.371 tok/s |
| 2K | 4.5597 GB | 14.968 tok/s | 1.9454 GB | 35.084 tok/s | 1.4428 GB | 47.303 tok/s |
| 4K | 4.8617 GB | 14.038 tok/s | 2.5116 GB | 27.174 tok/s | 1.5065 GB | 45.303 tok/s |

**Origin of the ~50.6 tok/s physical MoE ceiling:** 68.25 GB/s / (2.4B × 4.5 bpw / 8) = 68.25 / 1.35 GB = **50.56 tok/s**. It is the 0K, weight-only figure for a rounded 2.4B active count. With exact active bytes it is 49.49 tok/s at 0K, and with KV it falls to 41.06 (1K), 35.08 (2K) and 27.17 (4K) tok/s under the stored decompressed KV.

### 2.4 Byte-share of per-token traffic
| Component | Qwen 2K | Qwen 4K | DS 2K | DS 4K |
|---|---|---|---|---|
| Embedding lookup | 0.00005% | 0.00005% | 0.00006% | 0.00005% |
| Attention projections | 18.6274% | 17.4703% | 10.7445% | 8.3222% |
| FFN / dense layer 0 | 67.0586% | 62.8932% | 1.9442% | 1.5059% |
| Shared experts | n/a | n/a | 13.0071% | 10.0747% |
| Routed experts (top-6) | n/a | n/a | 39.0213% | 30.2241% |
| Router | n/a | n/a | 0.0985% | 0.0763% |
| LM head | 7.6773% | 7.2004% | 6.0639% | 4.6968% |
| Norms | 0.0135% | 0.0127% | 0.0135% | 0.0105% |
| KV cache (FP16) | 6.6231% | 12.4233% | 29.1068% | 45.0895% |
| KV cache if latent | n/a | n/a | 4.4150% | 8.4567% |

Untouched by every weight-format mechanism (1, 2, 3): LM head, embedding row, norms, KV, and (DS) router. That untouched part is 14.3% / 19.6% of Qwen traffic and 35.3% / 49.9% of DS traffic at 2K / 4K.

---

## 3. Separate attention O(N²) / KV-traffic ceiling (derivation 2)

**Prefill vs decode.** Prefill attention costs O(N²) FLOPs (causal: 36 × 32 × 512 × N²/2 for Qwen = 1.237 TFLOP at 2K and 4.948 TFLOP at 4K). Decode attention costs O(N) FLOPs **per emitted token**, because one query attends over N cached positions; summed over an N-token generation this integrates to O(N²). Per token, decode attention must read O(N) KV bytes, so it is a bandwidth cost, not a FLOP cost.

**Arithmetic intensity of decode attention** (FLOPs / KV bytes, independent of N):
- Qwen: 36 × 32 × (2×128 + 2×128) = 589,824 FLOPs and 147,456 B per context token, AI = **4.0 FLOPs/byte**.
- DS decompressed: 27 × 16 × (2×192 + 2×128) = 276,480 FLOPs and 276,480 B per context token, AI = **1.0 FLOP/byte**.
- Both are far below the FP16 ridge of 76.19. Attention time if compute-bound would be 0.232 ms (Qwen 2K) and 0.465 ms (Qwen 4K), versus memory lower bounds of 66.8 ms and 71.2 ms per token. So decode attention is bandwidth-bound, and only fewer KV bytes can speed it up.

**Ceiling from eliminating 100% of KV-cache reads** (weights unchanged): cap = KV / (B − KV).

| Model | KV share 2K | KV share 4K | Ceiling 2K | Ceiling 4K |
|---|---|---|---|---|
| Qwen3-8B-4bit | 6.6231% | 12.4233% | **7.0928%** | **14.1857%** |
| DS, decompressed KV | 29.1068% | 45.0895% | **41.0573%** | **82.1145%** |
| DS, latent KV | 4.4150% | 8.4567% | **4.6190%** | **9.2379%** |

Broader reading that also removes the attention projection weights (KV + Q/K/V/O or MLA projections): Qwen 33.8% at 2K and 42.6% at 4K; DS decompressed 66.3% at 2K and 114.6% at 4K. The KV-only numbers are the attention-traffic ceiling used elsewhere in this document.

Implication: on DS with the stored decompressed KV, KV traffic is the largest single component at 4K (45.1%), so any DS 4K path to high tok/s must shrink KV bytes (latent cache, KV quantization) or amortize them.

---

## 4. Mechanism bounds (derivation 3)

Notation: cap = B_base / B_new − 1. Touched = components whose bytes the mechanism changes.

### 4.1 LUT / bit-serial 1.58-bit GEMV — BOTH — bytes/token
- Format pinned to the workspace EXP-010 layout: 1.60 bpw payload (5 trits/byte) + FP16 scale per 160 = 1.70 bpw, stored with K padding: **1.7208 bpw** on Qwen linears, **1.7398 bpw** on DS active linears. Linear bytes become 1,494,024,192 (Qwen) and 486,738,560 (DS).
- LUT vs bit-serial changes only how the same ternary bytes are decoded; the bound is set by bytes.
- Untouched: LM head and embedding row at 4.5 bpw, norms, KV, DS router.
- Byte-share touched: Qwen 85.6860% at 2K, 80.3635% at 4K. DS 64.7172% at 2K, 50.1268% at 4K.
- New bytes/token: Qwen 2.1467 GB at 2K, 2.4487 GB at 4K. DS 1.1731 GB at 2K, 1.7393 GB at 4K.
- **Cap (primary, DS): at most 65.8% improvement at 2K / 44.4% at 4K because ternary storage cuts decoder-linear bytes by 61.3% but the LM head, router, norms and the decompressed KV cache (29.1% of traffic at 2K, 45.1% at 4K) are untouched.**
- **Cap (Qwen): at most 112.4% at 2K / 98.5% at 4K**, same reasoning.
- Verdict: **SURVIVE**. Quality caveat (not a byte issue): post-training ternarization of a 4-bit checkpoint is the main risk (queue EXP-010).

### 4.2 2:4 structured sparsity on decoder linears — BOTH — bytes/token
- M1 (Apple7) has no hardware 2:4 sparse support, so the only gain is fewer stored bytes.
- Exact bits per original weight, pinned layout: kept values 0.5 × 4 = 2.0 bits; 2-bit index per kept value = 1.0 bit; MLX group metadata (FP16 scale + FP16 bias) per 64 **original** weights = 0.5 bit. Total = **3.50 bpw**, ratio 3.50 / 4.50 = 0.7778, a **22.2222%** weight-byte reduction, not 50%.
- If scales were instead stored per 64 kept values, metadata halves to 0.25 bit and the rate is 3.25 bpw (27.8% reduction). The pinned 3.50 bpw keeps the MLX group-64 convention. (Queue EXP-007's 2.5 bpw assumes 4-bit kept values with 0.5 bit metadata and no scale term; it is not used here.)
- Applied to decoder linears only; LM head, embeddings, norms, KV, router untouched.
- Byte-share touched: Qwen 85.6860% / 80.3635%; DS 64.7172% / 50.1268%.
- **Cap (primary, DS): at most 16.8% improvement at 2K / 12.5% at 4K because 2:4 at 4-bit stores 3.50 bpw (22.2% fewer linear bytes) and touches only 64.7% / 50.1% of DS traffic.**
- **Cap (Qwen): at most 23.5% at 2K / 21.7% at 4K.**
- Verdict: **SURVIVE**.

### 4.3 Low-rank binary factorization — BOTH — bytes/token
- Model: W (m × k) ≈ B1 (m × r) · B2 (r × k), binary factors at 1 bit + FP16 scale per 64 factor elements = 1.125 bpw. Break-even rank r_be = 4.5·m·k / (1.125·(m + k)); for square 4096×4096, r_be = 8192, above full rank, so binary factors save bytes even at high rank.
- **Pinned quality-preserving rank floor: r = min(m, k) / 2** (half of full rank). Factored/original byte ratio = 1.125·r·(m + k) / (4.5·m·k):

| Matrix | r | Ratio |
|---|---|---|
| Qwen q, o (4096×4096) | 2048 | 0.2500 |
| Qwen k, v (1024×4096) | 512 | 0.15625 |
| Qwen gate, up, down | 2048 | 0.1667 |
| DS q (3072×2048) | 1024 | 0.2083 |
| DS kv_a (576×2048) | 288 | 0.1602 |
| DS kv_b (4096×512) | 256 | 0.1406 |
| DS o (2048×2048) | 1024 | 0.2500 |
| DS dense MLP | 1024 | 0.1484 |
| DS shared experts | 1024 | 0.2159 |
| DS routed experts (1408×2048) | 704 | 0.2109 |

- Factored linear bytes: Qwen attention 196,411,392 + FFN 509,607,936 = 706,019,328 (from 3,906,994,176). DS 43180128 + 5612544 + 54632448 + 160123392 = 263,618,512 (from 1,258,979,328).
- Applied to all decoder linears; LM head, embeddings, norms, KV, router untouched. Byte-share touched: Qwen 85.6860% / 80.3635%; DS 64.7172% / 50.1268%.
- **Cap (primary, DS): at most 104.8% improvement at 2K / 65.7% at 4K because binary factors at rank min(m,k)/2 cut decoder-linear bytes by 79.1% while LM head, router, norms and KV stay unchanged.**
- **Cap (Qwen): at most 235.6% at 2K / 192.8% at 4K.**
- Verdict: **SURVIVE** on the byte bound. This is the most quality-exposed survivor: binary factors at half rank are a strong approximation, and the dPPL gate decides. The bound scales with the rank floor; the floor is pinned here so the cap is one number.

### 4.4 Tropical (min-plus) attention — BOTH — **FLOPs-only**
- Min-plus / max-plus replaces multiply-add and softmax arithmetic with comparisons and additions. It reads the **same** KV cache bytes and the same weights. Decode attention is bandwidth-bound (AI 4.0 and 1.0 FLOPs/byte, section 3), so removing attention FLOPs does not reduce token time.
- Any pruning of KV positions would be a different mechanism (approximate attention) and is not credited here.
- Byte-share touched: 0.0% at 2K and 4K on both models.
- **Cap (DS): at most 0.0% improvement at 2K / 0.0% at 4K because it changes FLOPs only and reads identical KV and weight bytes. Cap (Qwen): at most 0.0% at 2K / 0.0% at 4K.**
- Consistent with queue EXP-023 (+0 tok/s decode) and Wave 3 rule 4 (FLOP-only wins never count as decode wins).
- Verdict: **KILL**.

### 4.5 Adaptive top-K MoE — MOE-CAPABLE — bytes/token
- Pinned floor: **K_avg = 3** routed experts per token (half of top-6). Going lower removes most of the routed capacity the model was trained with; 3 keeps the 2 shared experts plus 3 routed experts, 5 of the trained 8 expert-equivalents.
- Saves half of routed-expert bytes. Untouched: shared experts, dense layer 0, MLA projections, router, LM head, norms, KV.
- Byte-share touched (routed top-6): 39.0213% at 2K, 30.2241% at 4K.
- **Cap (DS): at most 24.2% improvement at 2K / 17.8% at 4K because halving routed experts removes 19.5% / 15.1% of per-token bytes and the growing KV share dilutes it at 4K. Cap (Qwen): at most 0.0% at 2K / 0.0% at 4K because a dense model has no experts.**
- Verdict: **SURVIVE** on DS.

### 4.6 Retrieval-augmented skip for predicted tokens — BOTH — bytes/token, amortized
- Losslessness requires verification: a retrieved continuation must be checked by the target model, otherwise output can differ from the baseline. So **verification bytes are counted**. Skipping a token with zero weight reads is not lossless and is not credited.
- Model: prompt-lookup / REST style retrieval drafts γ = 3 tokens (queue EXP-009), verified together with the current token in one target pass (4 positions). Retrieval itself costs ~0 GPU weight bytes.
- Pinned acceptance ceiling: per-drafted-token acceptance α = 0.5 (optimistic; queue models 0.2 on prose and 0.3 on repetitive text). Expected committed tokens per pass τ = (1 − α⁴)/(1 − α) = **1.875**.
- The pass reads weights once and the KV cache once (the 4 query rows share the KV read). Bytes per emitted token = pass bytes / 1.875.
- Dense (Qwen): pass bytes = baseline bytes, cap = 87.5% at both contexts (context cancels).
- MoE (DS): the pass loads the union of routed experts over 4 positions. Pinned routing assumption: independent uniform routing, U = 64 × (1 − (1 − 6/64)⁴) = **20.831** distinct experts per MoE layer instead of 6, a 3.4718x routed-byte multiplier. Pass bytes = 3.8217 GB at 2K and 4.3880 GB at 4K; per token 2.0383 GB and 2.3402 GB.
- **Cap (primary, DS): at most 0.0% improvement at 2K / 7.3% at 4K because τ = 1.875 tokens per pass is outweighed at 2K by the 3.47x routed-expert union (net −4.6%, so the cap on improvement is 0.0%), while at 4K the KV share, which is not multiplied by the union, lets τ win by 7.3%.**
- **Cap (Qwen): at most 87.5% at 2K / 87.5% at 4K.**
- Byte-share: all baseline traffic is amortized (100%), but DS routed bytes (39.0% at 2K, 30.2% at 4K) are multiplied by 3.47 per pass.
- Verdict: **KILL on DS at 2K** (below 5%); SURVIVE on DS at 4K (7.3%) and on Qwen. Expert locality would improve DS (not credited). Draft length trades τ against union size; γ = 3 is pinned.

### 4.7 Cross-request KV cache reuse — BOTH — **prefill-only / decode-neutral**
- Reusing KV for a shared prefix across requests removes prefill compute for that prefix and cuts TTFT in proportion to the cached prefix fraction (queue EXP-024: +0 tok/s decode).
- In steady-state decode, every new token still attends over all N cached positions, so the reused KV is still read from DRAM on every decode step. Bytes/token are unchanged.
- Byte-share touched in decode: 0.0% at 2K and 4K on both models.
- **Cap (DS): at most 0.0% improvement at 2K / 0.0% at 4K because reused KV is still read every decode step. Cap (Qwen): at most 0.0% at 2K / 0.0% at 4K.** TTFT benefit is real but outside the decode metric.
- Verdict: **KILL** for steady-state decode.

### 4.8 Dynamic layer skipping / early exit — BOTH — bytes/token
- Pinned skip fraction: **25% of layers**. Qwen: 9 of 36 layers = 25.0%. DS: 7 of 27 layers = 25.9%, taken from the MoE layers (layers 1..26).
- A skipped layer reads neither its weights nor its KV slice. Untouched: LM head, embedding row, norms outside skipped layers, all non-skipped layers. Early exit used as self-speculation (LayerSkip, queue EXP-017) still runs the full stack to verify and is bounded by the retrieval-style amortization instead; this bound is for true skipping.
- Skipped bytes: Qwen 1,052,246,016 at 2K and 1,127,743,488 at 4K. DS 474,005,504 at 2K and 620,806,144 at 4K (per skipped MoE layer 67,715,072 B at 2K, 88,686,592 B at 4K).
- Byte-share touched: Qwen 23.0773% / 23.1967%; DS 24.3660% / 24.7177%.
- **Cap (primary, DS): at most 32.2% improvement at 2K / 32.8% at 4K because skipping 7 of 27 layers removes those layers' weights and KV (24.4% / 24.7% of traffic) while the LM head and the other 20 layers stay. Cap (Qwen): at most 30.0% at 2K / 30.2% at 4K.**
- The cap rises slightly with context because skipped layers also drop their KV reads.
- Verdict: **SURVIVE**. Quality risk: skipping is lossy unless trained.

---

## 5. Initial composition note (A4 preview)

### 5.1 How mechanisms combine
Decode time is proportional to bytes per emitted token, so caps combine on **bytes**, not by adding percentages. If two mechanisms change disjoint byte components, savings add in bytes. If they act on the same bytes, they multiply as ratios.
- **Cannibalizing (same bytes):** 1 (ternary), 2 (2:4) and 3 (low-rank binary) all re-encode the same decoder linears. Only one format can be stored; stacking them does not add. Example: 2:4 after ternary is not credited.
- **Multiplicative on routed bytes:** 5 (adaptive K) shrinks routed-expert bytes; a format (1, 2 or 3) shrinks the bits of whatever experts remain. Savings multiply on the routed part.
- **Partly overlapping:** 8 (layer skip) removes whole layers, including their routed experts, attention and KV. A format or adaptive-K acts only on the layers that remain, so the combination is (format ratio) × (remaining layers).
- **Amortizing:** 6 (retrieval) divides all per-pass bytes by τ = 1.875 but multiplies DS routed bytes by the union factor. It composes with formats, but on DS the union penalty cancels much of τ at short context.
- **Zero contributors:** 4 and 7 add nothing to decode.

### 5.2 Bridging 27.5 to 50+ tok/s on DeepSeek
Two ceilings must be separated:
- **Byte ceiling at 68.25 GB/s:** 35.08 tok/s at 2K and 27.17 tok/s at 4K (decompressed KV).
- **Survey-implied achieved bandwidth:** 45.71 GB/s at 1K and 45.96 GB/s at 4K, about 67% of spec. Survey-implied baseline at 2K (same achieved bandwidth as 1K) = 45.71 / 1.9454 = **23.50 tok/s**; at 4K = **18.3 tok/s**.
- Reaching 50 tok/s at survey efficiency needs ≤ 0.914 GB per token at 2K and ≤ 0.919 GB at 4K. At 100% of spec it needs ≤ 1.365 GB per token.
- **At 4K with decompressed KV and survey efficiency, 50 tok/s is impossible by any byte reduction:** the KV cache alone is 1.1325 GB per token, above the 0.919 GB budget. Even at 100% of spec, KV alone (1.1325 GB) is below the 1.365 GB budget, so 50 is reachable at 4K only if weights plus other traffic fall to ≤ 0.2325 GB.
- Kernel efficiency alone cannot bridge the gap: baseline bytes at 2K / 4K would need 97.3 / 125.6 GB/s for 50 tok/s, above the 68.25 GB/s spec.

DS projections (decompressed KV unless noted). "Ceiling" = 68.25 GB/s / bytes; "proj" = ceiling × survey efficiency (0.6698 at 2K, 0.6734 at 4K).

| Configuration | 2K ceiling | 2K proj | 4K ceiling | 4K proj |
|---|---|---|---|---|
| Baseline | 35.08 | 23.50 | 27.17 | 18.30 |
| 1 ternary alone | 58.18 | 38.97 | 39.24 | 26.42 |
| 8 skip-7 alone | 46.39 | 31.07 | 36.10 | 24.31 |
| 5 K_avg=3 alone | 43.59 | 29.19 | 32.01 | 21.56 |
| 2 2:4 alone | 40.98 | 27.44 | 30.58 | 20.59 |
| 1 ternary + 8 skip-7 | **75.88** | **50.82** | **51.75** | 34.85 |
| 1 ternary + 5 K_avg=3 | 66.45 | 44.50 | 42.83 | 28.85 |
| 1 ternary + 6 retrieval | 67.54 | 45.24 | **52.00** | 35.02 |
| 5 K_avg=3 + 8 skip-7 | 57.16 | 38.28 | 42.30 | 28.49 |
| 2 2:4 + 8 skip-7 | 53.99 | 36.16 | 40.54 | 27.30 |
| 3 low-rank + 5 K_avg=3 | 78.46 | 52.55 | 47.52 | 32.00 |
| 3 low-rank + 8 skip-7 | 93.03 | 62.31 | 59.19 | 39.86 |
| Latent KV only (not a seed) | 47.30 | 31.68 | 45.30 | 30.51 |
| Latent KV + 1 ternary | 101.78 | 68.17 | 92.95 | 62.59 |

**Preview conclusion:**
- **2K:** the pair **ternary (1) + layer skip (8)** reaches a 75.88 tok/s ceiling and **50.82 tok/s at survey efficiency**, the only seed pair with non-low-rank formats that clears 50 at survey efficiency. Low-rank (3) + K_avg=3 (5) projects 52.55 but carries the largest quality risk.
- **4K:** ternary + skip-7 (ceiling 51.75) and ternary + retrieval (ceiling 52.00) clear 50 **only at 100% of spec bandwidth**. At survey efficiency they project 34.85 and 35.02 tok/s. **No pair of the 8 seeds reaches 50 tok/s at 4K at survey efficiency with the stored decompressed KV.** Reaching it needs a KV-byte lever outside the seeds (absorbed MLA latent cache: latent + ternary projects 62.59 at 4K), or higher bandwidth efficiency plus a KV lever.
- Against the 27.5 tok/s 1K survey reference, every route to 50 needs both byte reduction and retention of the ~67% bandwidth efficiency.

---

## 6. Assumptions pinned (single values)
| Mechanism | Pinned assumption |
|---|---|
| 1 | Ternary stored at EXP-010 layout incl. K padding: 1.7208 bpw (Qwen), 1.7398 bpw (DS); LM head stays 4.5 bpw |
| 2 | 2:4 at 3.50 bpw = 2.0 kept + 1.0 index + 0.5 group scale/bias per original weight |
| 3 | Binary factors at 1.125 bpw; rank floor r = min(m, k)/2; all decoder linears factorized |
| 4 | Same KV and weight bytes read |
| 5 | K_avg floor = 3 |
| 6 | γ = 3 drafts, α = 0.5, τ = 1.875, verification counted, KV read once per pass, DS uniform independent routing (union 20.831) |
| 7 | Steady-state decode; reused KV still read each step |
| 8 | 25% of layers skipped: 9/36 Qwen, 7/27 DS (MoE layers) |
| KV | DS primary = decompressed FP16 KV as stored by mlx-lm 0.32.2; latent shown as sensitivity |
| Traffic | Embedding table not streamed; LM head fully read |

---

GATE A1: BOUNDS DERIVED — bounds.md written with single-number 2K/4K caps for all 8 seeds; SURVIVE (DS primary): 1 ternary 1.58-bit, 2 2:4, 3 low-rank binary, 5 adaptive top-K, 8 layer skip; KILL: 4 tropical (FLOPs-only, 0.0%), 7 cross-request KV reuse (decode-neutral, 0.0%), 6 retrieval on DS at 2K (0.0%); no prototype code written; awaiting Algorithm Chief (AL-0) review.

---

## A1 Addendum — Candidate #9 (Absorbed Latent MLA KV Cache)

**Scope:** DeepSeek-V2-Lite-Chat-4bit-mlx only. Added after Algorithm Chief (AL-0) passed GATE A1. All 8-seed numbers above are unchanged. Every number below was verified with inline `python3 -c`; no prototype code was written. Baseline = the decompressed-KV DeepSeek accounting used above (1.945357 GB/token at 2K, 2.511588 GB/token at 4K).

### A9.1 Byte-share and decode cap

- **Class:** MOE-CAPABLE (DeepSeek MLA only). Qwen3-8B-4bit uses standard GQA and has no MLA latent, so its cap is 0.0% at 2K and 0.0% at 4K.
- **Bottleneck touched:** bytes/token (KV cache reads).
- **KV storage per layer per token (FP16):**
  - Decompressed (mlx-lm 0.32.2): 16 heads × (192 + 128) = 5,120 elements = 10,240 B; × 27 layers = **276,480 B per context token**.
  - Absorbed latent: kv_lora_rank 512 + qk_rope_head_dim 64 = 576 elements = 1,152 B; × 27 layers = **31,104 B per context token**.
  - Ratio 5,120 / 576 = **8.8889×**; KV byte reduction = 1 − 576/5,120 = **88.75%**.
- **kv_b weight check:** kv_b_proj is 512 × 16 × (128 + 128) = 2,097,152 params per layer = 1,179,648 B at 4.5 bpw; × 27 = 31,850,496 B per token, 15.2381% of D_attn (209,018,880 B). It splits into W_UK (512 × 16 × 128 = 1,048,576 params) and W_UV (512 × 16 × 128 = 1,048,576 params), the same total. In the decompressed baseline, kv_b is already read once per decode token to expand the current token's latent into per-head K and V before the cache append. In absorbed mode, the same weights are read once per token as q_nope @ W_UK^T and attn_out @ W_UV. **Weight-byte delta = 0.** Absorption only changes when and on which side kv_b is applied.
- **Bytes/token:**

| Context | Decompressed KV bytes | Latent KV bytes | KV bytes saved | Baseline bytes/token | #9 bytes/token |
|---|---|---|---|---|---|
| 2K | 566,231,040 | 63,700,992 | 502,530,048 | 1,945,356,544 | 1,442,826,496 |
| 4K | 1,132,462,080 | 127,401,984 | 1,005,060,096 | 2,511,587,584 | 1,506,527,488 |

- **Byte-share touched:** the decompressed KV component, **29.1068% at 2K / 45.0895% at 4K** of baseline traffic. The latent KV that remains is 3.2745% / 5.0726% of baseline traffic. Untouched: all weights (attention including kv_b, dense layer 0, shared and routed experts, router, LM head), embedding row, norms.
- **Cap (DS): at most 34.8% improvement at 2K / 66.7% at 4K** (exact 34.8296% / 66.7137%) **because the absorbed latent cache cuts KV bytes by 88.75% with zero extra weight bytes, and KV is 29.1% of per-token traffic at 2K and 45.1% at 4K.**
- Ceiling at 68.25 GB/s: 47.3030 tok/s at 2K and 45.3029 tok/s at 4K, versus 35.0835 and 27.1740 for the baseline.
- **Verdict: SURVIVE** (both contexts are at or above 5%). Quality note: absorbed MLA is algebraically equivalent to decompressed MLA in exact arithmetic (up to FP16 rounding order), so it is not a lossy approximation. It does need a cache layout and attention kernel that mlx-lm 0.32.2 does not use.

### A9.2 Roofline check for absorbed attention

FLOPs per decode token, all 27 layers:

| Term | Per layer | × 27, N = 2048 | × 27, N = 4096 |
|---|---|---|---|
| Query absorption: 2 × 16 × 128 × 512 | 2,097,152 | 56,623,104 | 56,623,104 |
| Scores: 2 × 16 × 576 × N | 18,874,368 × (N/1024) | 1,019,215,872 | 2,038,431,744 |
| Latent weighted sum: 2 × 16 × 512 × N | 16,777,216 × (N/1024) | 905,969,664 | 1,811,939,328 |
| Output absorption: 2 × 16 × 512 × 128 | 2,097,152 | 56,623,104 | 56,623,104 |
| **Total absorbed attention** | | **2,038,431,744** | **3,963,617,280** |
| KV-loop only (scores + weighted sum) | | 1,925,185,536 | 3,850,371,072 |

Bytes: latent KV = 31,104 × N = 63,700,992 B at 2K and 127,401,984 B at 4K. kv_b weights = 31,850,496 B.

| Quantity | N = 2048 | N = 4096 |
|---|---|---|
| KV-loop AI = 2 × 16 × (576 + 512) / (2 × 576) | **30.2222 FLOPs/byte** | **30.2222 FLOPs/byte** |
| AI including absorption FLOPs, KV bytes only | 32.0000 FLOPs/byte | 31.1111 FLOPs/byte |
| AI including absorption FLOPs and kv_b weight bytes | 21.3333 FLOPs/byte | 24.8889 FLOPs/byte |
| FP16 compute lower bound (5.2 TFLOPS) | 0.39201 ms | 0.76223 ms |
| FP32 compute lower bound (2.6 TFLOPS) | 0.78401 ms | 1.52447 ms |
| Memory lower bound, latent KV only (68.25 GB/s) | 0.93335 ms | 1.86670 ms |
| Memory lower bound, latent KV + kv_b weights | 1.40002 ms | 2.33337 ms |
| Memory lower bound, whole token (#9 bytes/token) | 21.1403 ms | 22.0737 ms |

**Result:** the KV-loop intensity is 30.2222 FLOPs/byte, below both the FP16 ridge (76.19) and the FP32 ridge (38.10). Including absorption it is 32.0000 at 2K and 31.1111 at 4K, still below both ridges. At both contexts the FP32 compute lower bound is below the latent-KV memory lower bound (0.784 < 0.933 ms at 2K; 1.524 < 1.867 ms at 4K), so **absorbed attention stays strictly memory-bound at 2K and 4K**. The margin to the FP32 ridge is the narrowest one: 30.2222 vs 38.10 FLOPs/byte, so an FP32 accumulation path would still be memory-bound but with less headroom than FP16.

Cost note: absorbed attention does about 3.6× (2K) and 3.5× (4K) more attention FLOPs than decompressed attention (566,231,040 and 1,132,462,080 FLOPs), because 16 heads each score against the 576-dim latent. Those extra FLOPs stay hidden behind memory time, while KV bytes drop 8.8889×.

### A9.3 A4 composition bounds (DeepSeek-V2-Lite-Chat-4bit-mlx)

Conventions: #1 = ternary EXP-010 layout on decoder linears (LM head, router stay 4.5 bpw); #5 = K_avg floor 3; #8 = skip 7 of 27 layers (MoE layers), which also drops the skipped layers' latent KV slices. Survey efficiency = 0.669767 at 2K (from 27.5 tok/s at 1K) and 0.673437 at 4K (from 18.3 tok/s at 4K). Projected tok/s = ceiling × survey efficiency. Gain = versus the decompressed-KV baseline at the same context (the same percentage applies to ceiling and projection because efficiency is held constant).

**2K** (baseline 1.945357 GB/token, ceiling 35.0835 tok/s, projected 23.4978 tok/s):

| Configuration | Bytes/token | 68.25 GB/s ceiling | Projected at 66.9767% efficiency | Gain vs decompressed baseline |
|---|---|---|---|---|
| #9 alone | 1.442826 GB | 47.3030 tok/s | 31.6820 tok/s | +34.8296% |
| #9 + #1 | 0.670586 GB | 101.7767 tok/s | 68.1667 tok/s | +190.0981% |
| #9 + #5 | 1.063275 GB | 64.1885 tok/s | 42.9914 tok/s | +82.9590% |
| #9 + #8 | 1.099107 GB | 62.0959 tok/s | 41.5898 tok/s | +76.9944% |
| #9 + #1 + #8 | 0.527236 GB | 129.4488 tok/s | 86.7006 tok/s | +268.9729% |

**4K** (baseline 2.511588 GB/token, ceiling 27.1740 tok/s, projected 18.3000 tok/s):

| Configuration | Bytes/token | 68.25 GB/s ceiling | Projected at 67.3437% efficiency | Gain vs decompressed baseline |
|---|---|---|---|---|
| #9 alone | 1.506527 GB | 45.3029 tok/s | 30.5086 tok/s | +66.7137% |
| #9 + #1 | 0.734287 GB | 92.9473 tok/s | 62.5941 tok/s | +242.0445% |
| #9 + #5 | 1.126976 GB | 60.5603 tok/s | 40.7835 tok/s | +122.8608% |
| #9 + #8 | 1.146292 GB | 59.5398 tok/s | 40.0963 tok/s | +119.1053% |
| #9 + #1 + #8 | 0.574422 GB | 118.8152 tok/s | 80.0145 tok/s | +337.2377% |

Composition notes:
- #9 acts on KV bytes, while #1 and #5 act on weight bytes, so they combine on disjoint components (additive in bytes saved). #8 removes skipped layers' weights and latent KV, so it overlaps partly with #9 and #1 on those layers.
- At 2K, **#9 + #1** projects **68.1667 tok/s** and **#9 + #1 + #8** projects **86.7006 tok/s** at survey efficiency; both clear 50 tok/s. #9 + #5 (42.9914) and #9 + #8 (41.5898) do not.
- At 4K, **#9 + #1** projects **62.5941 tok/s** and **#9 + #1 + #8** projects **80.0145 tok/s** at survey efficiency; both clear 50 tok/s. #9 + #5 (40.7835) and #9 + #8 (40.0963) do not. This resolves the section 5.2 finding that no seed pair reaches 50 tok/s at 4K with decompressed KV: adding #9 does.
- These are byte-bound projections that assume the survey bandwidth efficiency carries over to the new formats and the latent-KV attention kernel. Ternary quality and layer-skip quality remain separate gates.

GATE A1 ADDENDUM #9: APPENDED — Candidate #9 Absorbed Latent MLA KV Cache (MOE-CAPABLE, bytes/token): cap at most 34.8% at 2K / 66.7% at 4K, SURVIVE; absorbed attention memory-bound at 2K and 4K (KV-loop AI 30.2222 FLOPs/byte); #9 + #1 projected 68.1667 tok/s at 2K / 62.5941 tok/s at 4K, #9 + #1 + #8 projected 86.7006 tok/s at 2K / 80.0145 tok/s at 4K at survey efficiency; no prototype code written.

---

## A1 Addendum 2 — Review reconciliation and standing 3-tier projection rule

Appended after user review. All earlier sections and numbers are unchanged. Every number below was verified with inline `python3 -c`; no prototype code was written.

### R1. Reconciling +33.68% (#5 on top of #9 at 4K) with the measured 1K to 4K drop

#### R1(a). Measured 1K to 4K drop vs the full 0K to 4K decompressed KV share

DeepSeek decompressed-KV bytes/token: 1,662,241,024 at 1K and 2,511,587,584 at 4K. Non-KV bytes (weights, LM head, router, norms, embedding row) = 1,379,125,504. Decompressed KV = 276,480 B per context token.

| Step | Computation | Result |
|---|---|---|
| 1 | Per-token time at 1K = 1000 / 27.5 | 36.3636 ms |
| 2 | Per-token time at 4K = 1000 / 18.3 | 54.6448 ms |
| 3 | Share of 4K time added by the 1K to 4K increment (3,072 context tokens) = 1 − 18.3 / 27.5 = (54.6448 − 36.3636) / 54.6448 | **33.4545%** |
| 4 | Scale to the full 0K to 4K cache: 3,072 / 4,096 = 3/4, so × 4/3: (4/3) × 33.4545% | **44.6061%** |
| 5 | Analytical full 0K to 4K decompressed KV share = 1,132,462,080 / 2,511,587,584 | **45.0895%** |
| 6 | Analytical 1K to 4K byte increment share = (2,511,587,584 − 1,662,241,024) / 2,511,587,584 = 849,346,560 / 2,511,587,584 | **33.8171%** |
| 7 | Check: (4/3) × 33.8171% | 45.0895% (exact, KV bytes are linear in context) |

Why steps 4 and 5 differ by 0.4834 percentage points:
- The survey tok/s imply achieved bandwidth of 45.7116 GB/s at 1K (**66.9767%** of 68.25) and 45.9621 GB/s at 4K (**67.3437%**), a difference of 0.3669 percentage points.
- Time ratio t_1K / t_4K = 18.3 / 27.5 = 0.6654545 = (b_1K / b_4K) × (e_4K / e_1K) = 0.6618288 × 1.0054781.
- So the measured increment share (33.4545%) is 0.3626 percentage points below the byte increment share (33.8171%), because 4K ran at slightly higher efficiency than 1K.
- Scaled by 4/3, that 0.3626 becomes 0.4834 percentage points: 45.0895% − 44.6061% = 0.4834.
- Conclusion: the measured drop is consistent with the decompressed KV byte model. The 1K to 4K increment is about 33.5% of 4K time, and the full 0K to 4K KV cache is about 45.1% of 4K bytes. These are different spans of context (3,072 vs 4,096 tokens), not conflicting estimates.

Relation to #9: #9 removes 88.75% of the KV bytes, not 100%. Its byte share removed at 4K is 0.8875 × 45.0895% = 40.0169%, derived below.

#### R1(b). How s enters 1 / (1 − s), and why #5 on top of #9 at 4K is +33.68%

**Identity.** If a mechanism removes a byte-share s of the *current* total bytes per token, new bytes = B × (1 − s), and throughput scales by B / (B × (1 − s)) = **1 / (1 − s)**. The fractional gain is **s / (1 − s)**. The share s must be measured against the total the mechanism starts from; the same bytes saved give a larger s, and a larger gain, when the starting total is smaller.

| Case (DeepSeek, 4K) | Starting bytes/token | Bytes removed | s | Multiplier 1/(1−s) | Gain s/(1−s) |
|---|---|---|---|---|---|
| #5 alone on decompressed baseline | 2,511,587,584 | 379,551,744 (half of routed 759,103,488) | 0.151120 | 1.178023 | **+17.8023%** |
| #9 alone on decompressed baseline | 2,511,587,584 | 1,005,060,096 (88.75% of KV 1,132,462,080) | 0.400169 | 1.667137 | **+66.7137%** |
| #5 on top of #9 | 1,506,527,488 | 379,551,744 | 0.251938 | 1.336788 | **+33.6788%** |
| #9 + #5 vs decompressed baseline | 2,511,587,584 | 1,384,611,840 | 0.551289 | 2.228608 | **+122.8608%** |

- Routed experts are 759,103,488 / 2,511,587,584 = 30.2241% of the decompressed 4K baseline, but 759,103,488 / 1,506,527,488 = **50.3876%** of #9's bytes/token. Halving them therefore removes 15.1120% of the baseline but 25.1938% of #9's total.
- Multiplicative composition: 1.667137 × 1.336788 = **2.228608×**.
- Union form: 1 / (1 − (s_9 + s_5)) = 1 / (1 − 0.551289) = **2.228608×**, identical because #9 removes only KV bytes and #5 removes only routed-expert weight bytes, which are strictly disjoint. Here s_5 = 0.151120 is the share of the *original* baseline, not of #9's total.
- Resulting bytes/token for #9 + #5 at 4K = 1,126,975,744; 2,511,587,584 / 1,126,975,744 = 2.228608.
- So +33.68% is the gain of #5 *relative to #9 alone*, while +17.80% is the gain of #5 relative to the decompressed baseline. Both are correct; they differ because the denominator differs. Neither number is a KV share, so neither conflicts with the 33.45% measured 1K to 4K time share in R1(a); the near-equality of 33.68% and 33.45% is coincidental.

### R2. Standing Projection Rule (3 bandwidth-efficiency tiers)

**Measured baseline efficiency on the survey's M1 is about 67% at both 1K (66.9767%) and 4K (67.3437%).** The 54.0% and 43.6% columns are **custom-kernel efficiency sensitivity bands** only. They are not measured floors; they came from denominator artifacts. Custom-kernel efficiency itself is **PENDING_M1** until the M1 ruler runs. At measured baseline efficiency, **#9 + #1 + #8 projects 79.6062 tok/s at 4K** (67.0% tier).

Until the M1 ruler measurement lands, **every tok/s projection in `bounds.md`, and all future A4 composition bounds, is reported at three bandwidth-efficiency tiers of the 68.25 GB/s M1 spec, alongside the 100% spec ceiling**:

| Tier | Efficiency | Effective bandwidth |
|---|---|---|
| Spec ceiling | 100% | 68.25 GB/s |
| Measured baseline efficiency (survey M1, about 67% at both 1K and 4K) | 67.0% | 45.7275 GB/s |
| Custom-kernel efficiency sensitivity band (custom-kernel efficiency PENDING_M1) | 54.0% | 36.8550 GB/s |
| Custom-kernel efficiency sensitivity band (custom-kernel efficiency PENDING_M1) | 43.6% | 29.7570 GB/s |

Projection = effective bandwidth / bytes per token. The flat 67.0% tier differs slightly from the context-specific survey-implied efficiencies used in the #9 addendum (66.9767% at 1K/2K and 67.3437% at 4K), so 67.0%-tier numbers differ from those earlier projections by under 0.5%. Earlier sections are left unchanged.

### R3. 3-tier efficiency table

**2K (N = 2048)**

| Configuration | Bytes/token | 100% ceiling | 67.0% measured baseline efficiency (45.7275 GB/s) | 54.0% custom-kernel sensitivity band, PENDING_M1 (36.8550 GB/s) | 43.6% custom-kernel sensitivity band, PENDING_M1 (29.7570 GB/s) |
|---|---|---|---|---|---|
| DS baseline (decompressed KV) | 1.945357 GB | 35.0835 | 23.5060 | 18.9451 | 15.2964 |
| Qwen3-8B-4bit baseline | 4.559663 GB | 14.9682 | 10.0287 | 8.0828 | 6.5261 |
| #9 alone | 1.442826 GB | 47.3030 | 31.6930 | 25.5436 | 20.6241 |
| #1 + #8 (decompressed KV) | 0.899480 GB | 75.8772 | **50.8377** | 40.9737 | 33.0824 |
| #9 + #1 | 0.670586 GB | 101.7767 | **68.1904** | **54.9594** | 44.3746 |
| #9 + #5 | 1.063275 GB | 64.1885 | 43.0063 | 34.6618 | 27.9862 |
| #9 + #8 | 1.099107 GB | 62.0959 | 41.6042 | 33.5318 | 27.0738 |
| #9 + #1 + #8 | 0.527236 GB | 129.4488 | **86.7307** | **69.9023** | **56.4397** |

**4K (N = 4096)**

| Configuration | Bytes/token | 100% ceiling | 67.0% measured baseline efficiency (45.7275 GB/s) | 54.0% custom-kernel sensitivity band, PENDING_M1 (36.8550 GB/s) | 43.6% custom-kernel sensitivity band, PENDING_M1 (29.7570 GB/s) |
|---|---|---|---|---|---|
| DS baseline (decompressed KV) | 2.511588 GB | 27.1740 | 18.2066 | 14.6740 | 11.8479 |
| Qwen3-8B-4bit baseline | 4.861653 GB | 14.0384 | 9.4058 | 7.5808 | 6.1208 |
| #9 alone | 1.506527 GB | 45.3029 | 30.3529 | 24.4635 | 19.7520 |
| #1 + #8 (decompressed KV) | 1.318910 GB | 51.7473 | 34.6707 | 27.9435 | 22.5618 |
| #9 + #1 | 0.734287 GB | 92.9473 | **62.2747** | **50.1916** | 40.5250 |
| #9 + #5 | 1.126976 GB | 60.5603 | 40.5754 | 32.7026 | 26.4043 |
| #9 + #8 | 1.146292 GB | 59.5398 | 39.8917 | 32.1515 | 25.9593 |
| #9 + #1 + #8 | 0.574422 GB | 118.8152 | **79.6062** | **64.1602** | **51.8034** |

Bold marks projections at or above 50 tok/s. All rows are DeepSeek except the Qwen baseline. #9 rows apply to DeepSeek only.

**Configurations clearing 50+ tok/s:**

| Context | 67.0% measured baseline efficiency | 54.0% custom-kernel sensitivity band (PENDING_M1) | 43.6% custom-kernel sensitivity band (PENDING_M1) |
|---|---|---|---|
| 2K | #1 + #8 (50.8377); #9 + #1 (68.1904); #9 + #1 + #8 (86.7307) | #9 + #1 (54.9594); #9 + #1 + #8 (69.9023) | #9 + #1 + #8 (56.4397) |
| 4K | #9 + #1 (62.2747); #9 + #1 + #8 (79.6062) | #9 + #1 (50.1916); #9 + #1 + #8 (64.1602) | #9 + #1 + #8 (51.8034) |

- At measured baseline efficiency (67.0%), #9 + #1 + #8 projects 86.7307 tok/s at 2K and 79.6062 tok/s at 4K, and #9 + #1 projects 68.1904 tok/s at 2K and 62.2747 tok/s at 4K.
- In the 43.6% custom-kernel sensitivity band (PENDING_M1), the only configuration at or above 50 tok/s at both 2K and 4K is **#9 + #1 + #8**.
- #9 + #1 is at or above 50 at measured baseline efficiency and in the 54.0% sensitivity band at both contexts, but not in the 43.6% sensitivity band (44.3746 at 2K, 40.5250 at 4K).
- #1 + #8 without #9 is at or above 50 only at 2K and only at measured baseline efficiency (67.0%).
- #9 alone, #9 + #5 and #9 + #8 are below 50 at measured baseline efficiency and in both sensitivity bands, at both contexts.
- All projections are byte bounds. They assume the tier efficiency carries over to the new formats, the latent-KV attention kernel and skipped layers; ternary and layer-skip quality remain separate gates.

### R4. Correction note (user review): #9 byte saving 40.0169% vs 35.5%

Checked read-only: the string "35.5%" does not appear anywhere in `/workspace/custom-algo-lab/` (`bounds.md`, `portfolio.md`, `heldout_report.md`, `structure/`, `arithmetic/`) or elsewhere in `/workspace` outside vendored sources. `structure/cand09_absorbed_mla/mechanism_note.md` reports the same bytes as this document: saved 1,005,060,096 B at 4K, KV share 45.0895%, cap +66.7137%. So no workspace formula produces 35.5%, and the comparison below tests candidate explanations arithmetically.

| Accounting (DeepSeek, 4K) | Denominator | Saved bytes / denominator | Result |
|---|---|---|---|
| **Exact read-only saving, this document** | 2,511,587,584 (physically read bytes/token) | 1,005,060,096 / 2,511,587,584 | **40.0169%** |
| Rounded KV share of 40.0% × 88.75% | 2,831,155,200 (= 1,132,462,080 / 0.40) | 0.8875 × 40.0% | **35.50%** |
| Input embedding table counted as streamed | 2,629,552,384 | 1,005,060,096 / 2,629,552,384 | 38.2217% |
| kv_b weights counted twice | 2,543,438,080 | 1,005,060,096 / 2,543,438,080 | 39.5158% |
| 1K to 4K KV increment instead of full cache | 2,511,587,584 | 0.8875 × 33.8171% | 30.0127% |
| Latent without the 64-dim RoPE key (512 instead of 576) | 2,511,587,584 | 1,019,215,872 / 2,511,587,584 | 40.5805% |
| Read + write (KV append counted) | 2,511,864,064 | 1,005,274,368 / 2,511,864,064 | 40.0223% |
| 2K context, for reference | 1,945,356,544 | 502,530,048 / 1,945,356,544 | 25.8323% |

- Exact derivation: KV share = 1,132,462,080 / 2,511,587,584 = 45.0895%; reduction factor = 1 − 576 / 5,120 = 88.75%; 0.8875 × 45.0895% = **40.0169%**. Saved = 1,132,462,080 − 127,401,984 = 1,005,060,096 B.
- **35.5% is reproduced exactly by 0.8875 × 40.0% = 35.50%**: it uses a rounded 40.0% KV share, which implies a denominator of 2,831,155,200 B (about 2.831 GB), 319,567,616 B larger than the exact 2,511,587,584 B.
- Read vs read+write changes nothing material: the per-step KV write is one token, 27 × 10,240 = 276,480 B decompressed and 27 × 1,152 = 31,104 B latent, which is 1/4096 = 0.0244% of the 4K KV read. Including writes gives 40.0223%.
- None of the other alternatives gives 35.5%: embedding-table inclusion gives 38.2217%, kv_b double counting 39.5158%, the 1K to 4K increment 30.0127%, and a 512-dim latent 40.5805%.
- **Conclusion:** 40.0169% (1,005,060,096 / 2,511,587,584) is the exact 4K byte saving of #9 on physically read bytes. The corresponding throughput cap is 1 / (1 − 0.400169) − 1 = +66.7137%, not a 35.5% saving.

GATE A1 ADDENDUM 2: CORRECTED — reconciliation unchanged (+33.68% checked out); measured baseline efficiency on the survey M1 is about 67% at 1K (66.9767%) and 4K (67.3437%), so #9 + #1 + #8 projects 79.6062 tok/s at 4K; 54.0% and 43.6% relabeled as custom-kernel efficiency sensitivity bands (custom-kernel efficiency PENDING_M1), not measured floors; #9 exact 4K byte saving 40.0169% (1,005,060,096 / 2,511,587,584); 35.5% reproduced only by 0.8875 x rounded 40.0% KV share and not found in workspace files; no prototype code written.
