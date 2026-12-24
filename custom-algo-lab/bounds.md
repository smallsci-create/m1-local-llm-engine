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

| Context | Qwen bytes/token | Qwen ceiling (PROJECTED, PENDING_M1) | DS bytes/token (decompressed KV) | DS ceiling | DS bytes/token (latent KV) | DS ceiling (latent) |
|---|---|---|---|---|---|---|
| 0K | 4.2577 GB | 16.030 tok/s | 1.3791 GB | 49.488 tok/s | 1.3791 GB | 49.488 tok/s |
| 1K | 4.4087 GB | 15.481 tok/s | 1.6622 GB | 41.059 tok/s | 1.4110 GB | 48.371 tok/s |
| 2K | 4.5597 GB | 14.968 tok/s | 1.9454 GB | 35.084 tok/s | 1.4428 GB | 47.303 tok/s |
| 4K | 4.8617 GB | 14.038 tok/s | 2.5116 GB | 27.174 tok/s | 1.5065 GB | 45.303 tok/s |

**Origin of the ~50.6 tok/s physical MoE ceiling:** 68.25 GB/s / (2.4B × 4.5 bpw / 8) = 68.25 / 1.35 GB = **50.56 tok/s**. It is the 0K, weight-only figure for a rounded 2.4B active count. With exact active bytes it is 49.49 tok/s at 0K, and with KV it falls to 41.06 (1K), 35.08 (2K) and 27.17 (4K) tok/s under the stored decompressed KV. (PROJECTED, PENDING_M1)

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
- Consistent with queue EXP-023 (+0 tok/s decode) and Wave 3 rule 4 (FLOP-only wins never count as decode wins). (PROJECTED, PENDING_M1)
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
- Reusing KV for a shared prefix across requests removes prefill compute for that prefix and cuts TTFT in proportion to the cached prefix fraction (queue EXP-024: +0 tok/s decode). (PROJECTED, PENDING_M1)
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

### 5.2 Bridging 27.5 to 50+ tok/s on DeepSeek (PROJECTED, PENDING_M1)
Two ceilings must be separated:
- **Byte ceiling at 68.25 GB/s:** 35.08 tok/s at 2K and 27.17 tok/s at 4K (decompressed KV). (PROJECTED, PENDING_M1)
- **Survey-implied achieved bandwidth:** 45.71 GB/s at 1K and 45.96 GB/s at 4K, about 67% of spec. Survey-implied baseline at 2K (same achieved bandwidth as 1K) = 45.71 / 1.9454 = **23.50 tok/s**; at 4K = **18.3 tok/s**. (PROJECTED, PENDING_M1)
- Reaching 50 tok/s at survey efficiency needs ≤ 0.914 GB per token at 2K and ≤ 0.919 GB at 4K. At 100% of spec it needs ≤ 1.365 GB per token. (PROJECTED, PENDING_M1)
- **At 4K with decompressed KV and survey efficiency, 50 tok/s is impossible by any byte reduction:** the KV cache alone is 1.1325 GB per token, above the 0.919 GB budget. Even at 100% of spec, KV alone (1.1325 GB) is below the 1.365 GB budget, so 50 is reachable at 4K only if weights plus other traffic fall to ≤ 0.2325 GB. (PROJECTED, PENDING_M1)
- Kernel efficiency alone cannot bridge the gap: baseline bytes at 2K / 4K would need 97.3 / 125.6 GB/s for 50 tok/s, above the 68.25 GB/s spec. (PROJECTED, PENDING_M1)

DS projections (decompressed KV unless noted). "Ceiling" = 68.25 GB/s / bytes; "proj" = ceiling × survey efficiency (0.6698 at 2K, 0.6734 at 4K).

| Configuration | 2K ceiling (PROJECTED, PENDING_M1) | 2K proj | 4K ceiling | 4K proj |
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
- **2K:** the pair **ternary (1) + layer skip (8)** reaches a 75.88 tok/s ceiling and **50.82 tok/s at survey efficiency**, the only seed pair with non-low-rank formats that clears 50 at survey efficiency. Low-rank (3) + K_avg=3 (5) projects 52.55 but carries the largest quality risk. (PROJECTED, PENDING_M1)
- **4K:** ternary + skip-7 (ceiling 51.75) and ternary + retrieval (ceiling 52.00) clear 50 **only at 100% of spec bandwidth**. At survey efficiency they project 34.85 and 35.02 tok/s. **No pair of the 8 seeds reaches 50 tok/s at 4K at survey efficiency with the stored decompressed KV.** Reaching it needs a KV-byte lever outside the seeds (absorbed MLA latent cache: latent + ternary projects 62.59 at 4K), or higher bandwidth efficiency plus a KV lever. (PROJECTED, PENDING_M1)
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
- Ceiling at 68.25 GB/s: 47.3030 tok/s at 2K and 45.3029 tok/s at 4K, versus 35.0835 and 27.1740 for the baseline. (PROJECTED, PENDING_M1)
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
- At 2K, **#9 + #1** projects **68.1667 tok/s** and **#9 + #1 + #8** projects **86.7006 tok/s** at survey efficiency; both clear 50 tok/s. #9 + #5 (42.9914) and #9 + #8 (41.5898) do not. (PROJECTED, PENDING_M1)
- At 4K, **#9 + #1** projects **62.5941 tok/s** and **#9 + #1 + #8** projects **80.0145 tok/s** at survey efficiency; both clear 50 tok/s. #9 + #5 (40.7835) and #9 + #8 (40.0963) do not. This resolves the section 5.2 finding that no seed pair reaches 50 tok/s at 4K with decompressed KV: adding #9 does. (PROJECTED, PENDING_M1)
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

Bold marks projections at or above 50 tok/s. All rows are DeepSeek except the Qwen baseline. #9 rows apply to DeepSeek only. (PROJECTED, PENDING_M1)

**Configurations clearing 50+ tok/s:** (PROJECTED, PENDING_M1)

| Context | 67.0% measured baseline efficiency | 54.0% custom-kernel sensitivity band (PENDING_M1) | 43.6% custom-kernel sensitivity band (PENDING_M1) |
|---|---|---|---|
| 2K | #1 + #8 (50.8377); #9 + #1 (68.1904); #9 + #1 + #8 (86.7307) | #9 + #1 (54.9594); #9 + #1 + #8 (69.9023) | #9 + #1 + #8 (56.4397) |
| 4K | #9 + #1 (62.2747); #9 + #1 + #8 (79.6062) | #9 + #1 (50.1916); #9 + #1 + #8 (64.1602) | #9 + #1 + #8 (51.8034) |

- At measured baseline efficiency (67.0%), #9 + #1 + #8 projects 86.7307 tok/s at 2K and 79.6062 tok/s at 4K, and #9 + #1 projects 68.1904 tok/s at 2K and 62.2747 tok/s at 4K. (PROJECTED, PENDING_M1)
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


---

## Cycle 1 Addendum (`GATE A1-C1`) — Candidates #10 and #11

**Author:** First-Principles Deriver (AL-1) · **Date:** 2026-12-23 (America/Detroit) · **Primary target:** DeepSeek-V2-Lite-Chat-4bit-mlx (DS)
**Rule compliance:** no prototype code written; no script files saved. Every number was produced by inline `python3 -c` arithmetic. All caps and projections are single numbers. Earlier sections of this file are unchanged.
**Units:** "MB" in `portfolio.md` and `composition_matrix.md` is **decimal** (10^6 B): 483,478,002 B = 483.4780 MB = 461.0806 MiB. This addendum reports exact bytes and decimal MB.

### C1.0 Cycle 1 summary table

Cap = B_ref / B_new − 1 (byte bound at unchanged bandwidth). "Safe stack" = #9 + #1 (kv_b Q4) + #5 (K_avg 3) + #8 lightweight (7 of 27 layers skipped, 20 active). "Fallback" = safe stack with the 2 shared experts kept at Q4 (portfolio's +155.21 MB/tok cushion).

| # | Mechanism (pinned primary) | Class | Bottleneck touched | Cap vs DS decompressed baseline 2K / 4K | Cap vs safe stack 2K / 4K | Cap vs fallback stack 2K / 4K | Verdict |
|---|---|---|---|---|---|---|---|
| 10a | Two-stage LM head: rank-256 Q4_G64 SVD coarse head + exact Q4 top-2048 rows | BOTH | bytes/token (LM head GEMV) | 5.4513% / 4.1711% | **23.0499% / 20.8003%** | 17.0018% / 15.7457% | **SURVIVE** (incremental on safe stack; below 5% vs baseline at 4K) |
| 10b | Two-stage LM head: EXP-010 ternary coarse head (1.7265625 bpw) + exact Q4 top-2048 rows | BOTH | bytes/token (LM head GEMV) | 3.7517% / 2.8815% | **16.1233% / 14.5497%** | 11.8926% / 11.0140% | **SURVIVE** (incremental on safe stack; below 5% vs baseline at both contexts); second choice to 10a on bytes |
| 11 | Split-precision latent MLA KV: Q4_G64 c_KV (512) + FP16 k_pe (64) = 416 B/layer/tok | MOE-CAPABLE | bytes/token (latent KV reads) | 2.9026% / 5.7115% (marginal on #9 alone, 27 layers) | **7.4226% / 14.2475%** | 5.3704% / 10.4243% | **SURVIVE** on safe stack at both contexts, **conditional on FP16 accumulation and 16-head-shared dequant in the kernel** |

### C1.1 Reference stacks: exact component breakdown

Safe stack, reconstructed from `composition/composition_matrix.py` `stack_bytes` (ternary = EXP-010 1.7398 bpw, TR = 1.7398/4.5 = 0.38662222; static skip of layers 1..7; skipped layers read only kv_a at ternary for the kv_lightweight_proj write and their latent KV is not read, leaving 20 active layers):

| Component | Format | 2K bytes | 4K bytes | Share of 4K safe stack |
|---|---|---|---|---|
| MLA q / kv_a / o, 20 active layers | ternary | 50,738,692.096 | 50,738,692.096 | 10.4945% |
| kv_a lightweight write, 7 skipped layers | ternary | 1,795,807.642 | 1,795,807.642 | 0.3714% |
| kv_b (W_UK, W_UV), 20 active layers | Q4 | 23,592,960 | 23,592,960 | 4.8798% |
| Dense MLP layer 0 | ternary | 14,623,005.082 | 14,623,005.082 | 3.0245% |
| Shared experts, 19 active MoE layers | ternary | 71,490,247.066 | 71,490,247.066 | 14.7867% |
| Routed experts, 19 active MoE layers, K_avg 3 | ternary | 107,235,370.598 | 107,235,370.598 | 22.1800% |
| Router, 19 active MoE layers | Q4 | 1,400,832 | 1,400,832 | 0.2897% |
| **LM head (#10 target)** | Q4 | **117,964,800** | **117,964,800** | **24.3992%** |
| Embedding row | Q4 | 1,152 | 1,152 | 0.0002% |
| Norms | FP16 | 263,296 | 263,296 | 0.0545% |
| **Latent MLA KV, 20 active layers (#11 target)** | FP16 | **47,185,920** | **94,371,840** | **19.5194%** |
| **Total** | | **436,292,082.4832** | **483,478,002.4832** | 100% |

- Sums match `composition_results.json` and `portfolio.md` exactly: 436.2921 MB/tok at 2K and 483.4780 MB/tok at 4K.
- LM head + latent KV = 165,150,720 B = 34.1590% of the 2K safe stack and 212,336,640 B = 43.9185% of the 4K safe stack (portfolio's "43.9%").
- **Fallback stack:** shared-expert cushion = 253,034,496 × (1 − 0.38662222) = 155,205,736.8576 B. Fallback = 436,292,082.4832 + 155,205,736.8576 = **591,497,819.3408 B (591.4978 MB) at 2K**; 483,478,002.4832 + 155,205,736.8576 = **638,683,739.3408 B (638.6837 MB) at 4K**, matching portfolio's "~638.7 MB/tok".
- Accounting note: the +155.21 MB cushion prices all 26 MoE layers' shared experts. Only 19 MoE layers execute under #8, so a skip-consistent cushion is 19/26 × 155,205,736.8576 = 113,419,576.9344 B, giving 549,711,659.4176 B at 2K and 596,897,579.4176 B at 4K. The fallback caps below use the portfolio's 591.4978 / 638.6837 MB figures (conservative denominator); on the skip-consistent fallback every #10/#11 cap would be larger.
- DS decompressed-KV baseline: **1,945,356,544 B at 2K / 2,511,587,584 B at 4K**. #9 alone (latent, 27 layers): 1,442,826,496 B / 1,506,527,488 B.

### C1.2 Candidate #10 — Two-Stage Coarse-to-Fine LM Head

- **Target:** DS LM head 102,400 × 2,048 = 209,715,200 params = 117,964,800 B at 4.5 bpw (117.9648 MB).
- **Class:** BOTH. **Bottleneck:** bytes/token.
- **Stage 2 (all designs):** exact Q4_G64 re-score of the top M = 2048 coarse rows (2% of vocab) = 2,048 × 2,048 × 4.5/8 = **2,359,296 B**. Top-2048 selection over 102,400 coarse logits is on-chip work of order V comparisons and is not charged as DRAM traffic.

**Design bytes (exact):**

| Design | Coarse bytes | Coarse bpw | + Stage 2 | Total LM-head bytes/tok | Saved vs 117,964,800 B | LM-head reduction |
|---|---|---|---|---|---|---|
| **10a primary: SVD r = 256, Q4_G64** | (2,048 + 102,400) × 256 × 4.5/8 = 15,040,512 | 0.57375 | 2,359,296 | **17,399,808** | **100,564,992** | 85.2500% |
| 10a: SVD r = 128, Q4_G64 | 7,520,256 | 0.286875 | 2,359,296 | 9,879,552 | 108,085,248 | 91.6250% |
| 10a: SVD r = 256, FP16 | 53,477,376 | 2.04 | 2,359,296 | 55,836,672 | 62,128,128 | 52.6667% |
| 10a: SVD r = 128, FP16 | 26,738,688 | 1.02 | 2,359,296 | 29,097,984 | 88,866,816 | 75.3333% |
| **10b primary: ternary, EXP-010 packing** | 45,260,800 | 1.7265625 | 2,359,296 | **47,620,096** | **70,344,704** | 59.6319% |
| 10b: ternary at the 1.7398 bpw DS-average rate | 45,607,813.12 | 1.7398 | 2,359,296 | 47,967,109.12 | 69,997,690.88 | 59.3378% |
| 10b: 1-bit, 1.125 bpw | 29,491,200 | 1.125 | 2,359,296 | 31,850,496 | 86,114,304 | 73.0000% |

Ternary packing note: EXP-010 stores 5 trits/byte plus an FP16 scale per 160 weights and pads K to a multiple of 160. For K = 2,048 the padded K is 2,080, so the exact stored rate is (2,080/5 + 2,080/160 × 2) × 8 / 2,048 = **1.7265625 bpw**, giving 45,260,800 B, not the 1.7398 bpw DS-linear average (45,607,813 B). Both are shown; the exact packed layout is pinned as primary.

**Caps (byte bound):**

| Design | vs DS baseline 2K | vs DS baseline 4K | vs safe stack 2K | vs safe stack 4K | vs fallback 2K | vs fallback 4K |
|---|---|---|---|---|---|---|
| **10a primary (r = 256 Q4)** | 5.4513% | 4.1711% | **23.0499%** | **20.8003%** | 17.0018% | 15.7457% |
| 10a r = 128 Q4 | 5.8829% | 4.4970% | 24.7736% | 22.3588% | 18.2731% | 16.9231% |
| 10a r = 256 FP16 | 3.2990% | 2.5364% | 14.2400% | 12.8502% | 10.5035% | 9.7275% |
| 10a r = 128 FP16 | 4.7868% | 3.6681% | 20.3687% | 18.3807% | 15.0240% | 13.9141% |
| **10b primary (ternary)** | 3.7517% | 2.8815% | **16.1233%** | **14.5497%** | 11.8926% | 11.0140% |
| 10b ternary 1.7398 bpw | 3.7325% | 2.8669% | 16.0438% | 14.4779% | 11.8340% | 10.9597% |
| 10b 1-bit 1.125 bpw | 4.6317% | 3.5504% | 19.7378% | 17.8114% | 14.5587% | 13.4831% |

Byte shares saved: 10a primary saves 5.1695% / 4.0040% of baseline, 100,564,992 / 436,292,082.4832 = 23.0499% at 2K and 100,564,992 / 483,478,002.4832 = 20.8003% at 4K of the safe stack, and 17.0018% / 15.7457% of the fallback. 10b primary saves 3.6160% / 2.8008% of baseline, 16.1233% / 14.5497% of the safe stack, 11.8926% / 11.0140% of the fallback.

- **Cap 10a (primary): at most 23.0499% improvement at 2K / 20.8003% at 4K on the safe stack because the coarse r = 256 Q4 head plus 2,048 exact Q4 rows reads 17,399,808 B instead of 117,964,800 B, saving 100,564,992 B/tok, and the LM head is 27.0380% of the 2K and 24.3992% of the 4K safe stack.** Vs the DS decompressed baseline: at most 5.4513% at 2K / 4.1711% at 4K, because the LM head is only 6.0639% / 4.6968% of baseline traffic. Vs the fallback stack: at most 17.0018% at 2K / 15.7457% at 4K.
- **Cap 10b (primary): at most 16.1233% improvement at 2K / 14.5497% at 4K on the safe stack because the ternary coarse head plus 2,048 exact Q4 rows reads 47,620,096 B, saving 70,344,704 B/tok.** Vs the DS decompressed baseline: at most 3.7517% at 2K / 2.8815% at 4K. Vs the fallback stack: at most 11.8926% at 2K / 11.0140% at 4K.
- **Baseline vs stack:** on the unoptimized decompressed baseline, #10 is below the 5% kill line at 4K for every design (10a primary 4.1711%, 10b primary 2.8815%), and 10b is below 5% at 2K as well; only 10a at 2K reaches 5.4513%. On the safe stack and the fallback stack, every 10a and 10b design is at or above 5% at both contexts. The Cycle 1 gate reference is the safe stack, so both survive there.
- Portfolio target ">= 15% incremental on the 483 MB stack": 10a primary meets it at both contexts (23.0499% / 20.8003%). 10b primary meets it at 2K (16.1233%) and misses it at 4K (14.5497%); 10b 1-bit meets it at both (19.7378% / 17.8114%).

**FLOPs / AI check (#10):**

| Design | FLOPs (Stage 1 + Stage 2) | Bytes | AI (FLOPs/byte) | FP16 compute time | Memory time @ 68.25 GB/s | Memory time @ 67.0% |
|---|---|---|---|---|---|---|
| Q4 LM head (reference) | 419,430,400 | 117,964,800 | 3.5556 | 0.08066 ms | 1.72842 ms | 2.57973 ms |
| **10a primary r = 256 Q4** | 53,477,376 + 8,388,608 = 61,865,984 | 17,399,808 | **3.5556** | 0.01190 ms | 0.25494 ms | 0.38051 ms |
| 10a r = 128 Q4 | 35,127,296 | 9,879,552 | 3.5556 | 0.00676 ms | 0.14476 ms | 0.21605 ms |
| 10a r = 256 FP16 | 61,865,984 | 55,836,672 | 1.1080 | 0.01190 ms | 0.81812 ms | 1.22107 ms |
| 10a r = 128 FP16 | 35,127,296 | 29,097,984 | 1.2072 | 0.00676 ms | 0.42634 ms | 0.63633 ms |
| **10b primary ternary** | 419,430,400 + 8,388,608 = 427,819,008 | 47,620,096 | **8.9840** | 0.08227 ms | 0.69773 ms | 1.04139 ms |
| 10b 1-bit | 427,819,008 | 31,850,496 | 13.4321 | 0.08227 ms | 0.46667 ms | 0.69653 ms |

All #10 designs have AI far below the 76.19 FP16 and 38.10 FP32 ridges; the highest is 13.4321 FLOPs/byte (1-bit). Even at 100% spec bandwidth, compute time is at most 11.8% of memory time (10b ternary: 0.08227 / 0.69773). **No compute bottleneck; #10 is purely bytes/token.** Stage-2 scattered row reads (1,152 B per Q4 row) are assumed to reach the same bandwidth as contiguous reads; if scattered reads lose bandwidth, the 2,359,296 B Stage-2 term is the only exposed part (2,359,296 / 17,399,808 = 13.5597% of 10a primary LM-head bytes, 2,359,296 / 47,620,096 = 4.9544% of 10b primary bytes).

**Quality / recall risk:** the final token is exact only if the true Q4 argmax row is inside the coarse top-2048. 10a depends on how much LM-head row energy the top-256 singular directions capture; the LM head is not low-rank in general, so shortlist recall is the main risk and must be measured as recall@2048 on real hidden states. 10b keeps every row and only lowers precision, so its failure mode is rank perturbation of near-ties; ternary is the safer shortlist, 1-bit the riskier one. Both are quality-gated at AL-4 (PENDING_M1 on the real checkpoint). A recall miss is a correctness issue, not a byte issue; it does not change the byte cap but can kill the candidate.

**Verdict:** **10a SURVIVE** (primary; largest byte saving, highest recall risk). **10b SURVIVE** (lower saving, lower recall risk; 1-bit variant 17.8114% at 4K on the safe stack is a fallback if ternary recall is insufficient and 1-bit recall passes).

**Qwen3-8B-4bit completeness (LM head 151,936 × 4,096 = 350,060,544 B; Qwen bytes/token 4,559,663,360 at 2K / 4,861,653,248 at 4K; M = 2048):** LM head share 7.6773% / 7.2004%. 10a r = 256 Q4 (27,187,200 B, saves 322,873,344 B): cap 7.6207% at 2K / 7.1137% at 4K. 10b ternary padded (139,030,016 B, saves 211,030,528 B): 4.8528% / 4.5377%, below 5%. 10b 1-bit (92,233,728 B, saves 257,826,816 B): 5.9934% / 5.6003%.

### C1.3 Candidate #11 — Split-Precision Quantized Absorbed Latent MLA KV

- **Target:** absorbed latent KV, 576 elements = 512 c_KV + 64 k_pe, FP16 = 1,152 B/layer/tok. Safe stack: 20 active layers, 47,185,920 B at 2K / 94,371,840 B at 4K. #9 alone: 27 layers, 63,700,992 B / 127,401,984 B.
- **Class:** MOE-CAPABLE (DS MLA only). **Bottleneck:** bytes/token. FP16 strictly preserved on the 64-dim RoPE key (128 B/layer/tok), because RoPE rotates k_pe and position-dependent quantization error would be harder to bound.

| Layout | c_KV bytes | + FP16 k_pe | Total B/layer/tok | Reduction vs 1,152 B | Ratio |
|---|---|---|---|---|---|
| FP16 latent (#9 today) | 1,024 | 128 | 1,152 | 0% | 1.0000× |
| **11 primary: Q4_G64 (4.5 bpw)** | 512 × 4.5/8 = 288 | 128 | **416** | **63.8889%** | 2.7692× |
| 11 alternative: MXFP4_G32 (4.25 bpw) | 272 | 128 | **400** | **65.2778%** | 2.8800× |
| 11 sensitivity: Q8_G64 (8.5 bpw) | 544 | 128 | **672** | **41.6667%** | 1.7143× |

**Bytes saved and caps:**

| Layout | Saved, 20 layers 2K / 4K | Saved, 27 layers 2K / 4K | Marginal cap on #9 alone (27 L) vs #9, 2K / 4K | #9 + #11 cap vs DS baseline, 2K / 4K | Cap vs safe stack 2K / 4K | Cap vs fallback 2K / 4K |
|---|---|---|---|---|---|---|
| **Q4_G64 (primary)** | 30,146,560 / 60,293,120 | 40,697,856 / 81,395,712 | 2.9026% / 5.7115% | 38.7431% / 76.2355% | **7.4226% / 14.2475%** | 5.3704% / 10.4243% |
| MXFP4_G32 | 30,801,920 / 61,603,840 | 41,582,592 / 83,165,184 | 2.9675% / 5.8429% | 38.8307% / 76.4546% | 7.5962% / 14.6024% | 5.4935% / 10.6751% |
| Q8_G64 | 19,660,800 / 39,321,600 | 26,542,080 / 53,084,160 | 1.8741% / 3.6523% | 37.3563% / 72.8026% | 4.7190% / 8.8531% | 3.4382% / 6.5606% |

- **Cap #11 (primary Q4_G64) on the safe stack: at most 7.4226% improvement at 2K / 14.2475% at 4K because split precision cuts the latent KV from 1,152 to 416 B/layer/tok (63.8889%), saving 30,146,560 B at 2K and 60,293,120 B at 4K, and the FP16 latent KV is 10.8152% of the 2K and 19.5194% of the 4K safe stack.**
- Vs the fallback stack: at most 5.3704% at 2K / 10.4243% at 4K.
- Vs #9 alone (marginal, 27 layers): at most 2.9026% at 2K / 5.7115% at 4K, because without #1/#5/#8 the latent KV is only 4.4150% / 8.4567% of baseline traffic. Combined #9 + #11 vs the DS decompressed baseline: 38.7431% at 2K / 76.2355% at 4K, versus 34.8296% / 66.7137% for #9 alone.
- 8K (portfolio asks 8K for #11): safe stack at 8K = 483,478,002.4832 + 94,371,840 = 577,849,842.4832 B; Q4_G64 saves 120,586,240 B, cap **26.3713%**; MXFP4_G32 27.0999%; Q8_G64 15.7536%.
- Q8_G64 is below 5% on the safe stack at 2K (4.7190%) and on the fallback at 2K (3.4382%); it is a quality fallback only, not a speed lever at 2K.
- Portfolio target ">= 10% incremental on the 483 MB stack": primary Q4_G64 meets it at 4K (14.2475%) and misses it at 2K (7.4226%); both are above the 5% kill line.

**Roofline / register-dequant check inside the absorbed MLA kernel**

KV-loop FLOPs per layer per cached token = 2 × 16 × (576 + 512) = **34,816** (unchanged by KV quantization). Absorption FLOPs (q @ W_UK^T, out @ W_UV) are excluded, as in the A9.2 KV-loop AI.

| Latent KV layout | B/layer/tok | KV-loop AI | AI + shared dequant (1,536 ops) | AI + per-head dequant (24,576 ops) |
|---|---|---|---|---|
| FP16 (#9) | 1,152 | 30.2222 | n/a | n/a |
| Q8_G64 | 672 | 51.8095 | 54.0952 | 88.3810 |
| **Q4_G64** | 416 | **83.6923** | 87.3846 | 142.7692 |
| MXFP4_G32 | 400 | **87.0400** | 90.8800 | 148.4800 |

Register-dequant model (pinned): 3 ALU ops per c_KV element (unpack nibble, multiply by scale, add bias). Dequantized once and reused by all 16 heads: 512 × 3 = **1,536 ops/layer/tok**. Dequantized separately per head: 16 × 1,536 = **24,576 ops/layer/tok**. (At 2 or 4 ops/element the shared cost is 1,024 or 2,048.)

At spec bandwidth, Q4_G64 (83.6923) and MXFP4_G32 (87.0400) sit **above** the 76.19 FP16 ridge and far above the 38.10 FP32 ridge, so at 100% bandwidth the quantized KV loop is FP16-compute-bound. The ridge moves with achieved bandwidth because peak FLOPs stay fixed: effective FP16 ridge = 113.7171 at 67.0%, 141.0935 at 54.0%, 174.7488 at 43.6%; effective FP32 ridge = 56.8586, 70.5467, 87.3744.

**KV-loop time, safe stack (20 active layers), ms per token.** Roofline time = max(T_mem, T_compute).

| Layout | N | T_mem @ 100% | T_mem @ 67.0% | T_mem @ 54.0% | T_mem @ 43.6% | T_compute FP16 | T_compute FP32 |
|---|---|---|---|---|---|---|---|
| FP16 latent | 2K | 0.6914 | 1.0319 | 1.2803 | 1.5857 | 0.2742 | 0.5485 |
| FP16 latent | 4K | 1.3827 | 2.0638 | 2.5606 | 3.1714 | 0.5485 | 1.0970 |
| Q8_G64 | 2K | 0.4033 | 0.6019 | 0.7468 | 0.9250 | 0.2742 | 0.5485 |
| Q8_G64 | 4K | 0.8066 | 1.2039 | 1.4937 | 1.8500 | 0.5485 | 1.0970 |
| **Q4_G64** | 2K | 0.2497 | 0.3726 | 0.4623 | 0.5726 | 0.2742 | 0.5485 |
| **Q4_G64** | 4K | 0.4993 | 0.7453 | 0.9247 | 1.1452 | 0.5485 | 1.0970 |
| MXFP4_G32 | 2K | 0.2401 | 0.3583 | 0.4446 | 0.5506 | 0.2742 | 0.5485 |
| MXFP4_G32 | 4K | 0.4801 | 0.7166 | 0.8891 | 1.1012 | 0.5485 | 1.0970 |

Check of the brief's figures at 4K, 20 layers: 34,816 × 20 × 4,096 = 2.852127 GFLOP; / 5.2 TFLOP/s = 0.5485 ms FP16; / 2.6 TFLOP/s = 1.0970 ms FP32. 416 × 20 × 4,096 = 34,078,720 B = 0.4993 ms at 68.25 GB/s, 0.7453 / 0.9247 / 1.1452 ms at 67.0% / 54.0% / 43.6%. All confirmed.

Reading:
- **FP16 accumulation, shared dequant:** Q4_G64 is compute-bound only at 100% spec bandwidth (0.5485 > 0.4993 ms at 4K, by 9.8438%). At 67.0%, 54.0% and 43.6% memory time exceeds FP16 compute time, so the kernel is **memory-bound again** and the byte-bound cap is realizable. At 43.6% the margin is thin (1.1452 vs 0.5485 ms).
- **FP32 accumulation:** T_compute FP32 = 1.0970 ms at 4K exceeds Q4_G64 memory time at 100% (0.4993), 67.0% (0.7453) and 54.0% (0.9247), and is just below it at 43.6% (1.1452). With FP32 accumulation the quantized KV loop is compute-bound at measured baseline efficiency, and the realizable gain falls well short of the byte cap. **AL-3 must accumulate the absorbed scores and weighted sum in FP16 (or FP16 with FP32 partials only where needed) — FP32 accumulation is the trap.**
- **Per-head dequant** adds 24,576 ops, 70.5882% on top of 34,816 FLOPs, and pushes even FP16 into compute at 67.0%. Dequant must be done once per cached position and shared across the 16 heads.

**Realizable whole-token gain of #11 on the safe stack** (rest of token at the tier bandwidth; KV loop at max(T_mem, T_compute)):

| Layout / kernel | 2K @ 100% | 2K @ 67.0% | 2K @ 54.0% | 2K @ 43.6% | 4K @ 100% | 4K @ 67.0% | 4K @ 54.0% | 4K @ 43.6% |
|---|---|---|---|---|---|---|---|---|
| Q4_G64 byte bound | 7.4226% | 7.4226% | 7.4226% | 7.4226% | 14.2475% | 14.2475% | 14.2475% | 14.2475% |
| Q4_G64, FP16 accum, shared dequant | 6.7645% | 7.4226% | 7.4226% | 7.4226% | 12.9115% | 14.2475% | 14.2475% | 14.2475% |
| Q4_G64, FP16 accum, per-head dequant | 3.6236% | 6.2834% | 7.3691% | 7.4226% | 6.7364% | 11.9444% | 14.1383% | 14.2475% |
| Q4_G64, FP32 accum, shared dequant | 1.8917% | 5.0563% | 6.3576% | 7.4221% | 3.4670% | 9.5128% | 12.0930% | 14.2464% |
| Q4_G64, FP32 accum, per-head dequant | −3.6807% | 1.0190% | 2.9988% | 4.6394% | −6.4519% | 1.8543% | 5.5460% | 8.6979% |
| MXFP4_G32 byte bound | 7.5962% | 7.5962% | 7.5962% | 7.5962% | 14.6024% | 14.6024% | 14.6024% | 14.6024% |
| MXFP4_G32, FP16 accum, shared dequant | 6.7645% | 7.5962% | 7.5962% | 7.5962% | 12.9115% | 14.6024% | 14.6024% | 14.6024% |

At measured baseline efficiency (67.0%) with FP16 accumulation and shared dequant, the realizable #11 gain equals the byte bound (7.4226% at 2K / 14.2475% at 4K). With FP32 accumulation and shared dequant it drops to 5.0563% / 9.5128%; with FP32 and per-head dequant to 1.0190% / 1.8543%, which would be KILL.

**Verdict #11: SURVIVE** on the safe stack at both contexts (7.4226% / 14.2475%), conditional on FP16 accumulation and 16-head-shared register dequant. Quality risk: Q4 on c_KV perturbs attention scores and values; Q8_G64 is the precision fallback but is below 5% at 2K on the safe stack.

### C1.4 Combined #10 + #11 composition

**Disjointness:** #10 changes only LM-head bytes; #11 changes only latent-KV bytes. The two sets do not overlap, so savings add exactly: safe stack + 10a + 11 Q4 saves 100,564,992 + 60,293,120 = 160,858,112 B at 4K and 100,564,992 + 30,146,560 = 130,711,552 B at 2K. Neither touches the shared experts, so both compose with the fallback stack unchanged.

Efficiency tiers: 100% = 68.25 GB/s physical spec ceiling; 67.0% = 45.7275 GB/s measured baseline efficiency; 54.0% = 36.8550 GB/s and 43.6% = 29.7570 GB/s custom-kernel efficiency sensitivity bands (PENDING_M1, not measured floors). tok/s = tier bandwidth / bytes per token. #11 rows assume FP16 accumulation with shared dequant, so the byte bound is realizable at 67.0%, 54.0% and 43.6%.

**2K:**

| Configuration | Bytes/token | MB | 100% spec | 67.0% measured baseline | 54.0% sensitivity (PENDING_M1) | 43.6% sensitivity (PENDING_M1) | Gain vs its stack | Gain vs DS baseline |
|---|---|---|---|---|---|---|---|---|
| Safe stack | 436,292,082 | 436.2921 | 156.4319 | 104.8094 | 84.4732 | 68.2043 | 0% | 345.8840% |
| Safe + 10a | 335,727,090 | 335.7271 | 203.2901 | 136.2044 | 109.7767 | 88.6345 | 29.9544% | 479.4458% |
| Safe + 10b | 365,947,378 | 365.9474 | 186.5022 | 124.9565 | 100.7112 | 81.3150 | 19.2226% | 431.5946% |
| Safe + 10b (1-bit) | 350,177,778 | 350.1778 | 194.9010 | 130.5837 | 105.2465 | 84.9768 | 24.5916% | 455.5340% |
| Safe + 11 Q4_G64 | 406,145,522 | 406.1455 | 168.0432 | 112.5890 | 90.7433 | 73.2668 | 7.4226% | 378.9802% |
| Safe + 11 MXFP4_G32 | 405,490,162 | 405.4902 | 168.3148 | 112.7709 | 90.8900 | 73.3853 | 7.5962% | 379.7543% |
| Safe + 11 Q8_G64 | 416,631,282 | 416.6313 | 163.8139 | 109.7553 | 88.4595 | 71.4229 | 4.7190% | 366.9252% |
| Safe + 10a + 11 Q4_G64 | 305,580,530 | 305.5805 | 223.3454 | 149.6414 | 120.6065 | 97.3786 | 42.7748% | 536.6101% |
| Safe + 10b + 11 Q4_G64 | 335,800,818 | 335.8008 | 203.2455 | 136.1745 | 109.7526 | 88.6150 | 29.9259% | 479.3186% |
| Safe + 10a + 11 MXFP4_G32 | 304,925,170 | 304.9252 | 223.8254 | 149.9630 | 120.8657 | 97.5879 | 43.0817% | 537.9783% |
| Fallback stack | 591,497,819 | 591.4978 | 115.3850 | 77.3080 | 62.3079 | 50.3079 | 0% | 228.8865% |
| Fallback + 10a | 490,932,827 | 490.9328 | 139.0211 | 93.1441 | 75.0714 | 60.6132 | 20.4845% | 296.2572% |
| Fallback + 10b | 521,153,115 | 521.1531 | 130.9596 | 87.7429 | 70.7182 | 57.0984 | 13.4979% | 273.2793% |
| Fallback + 11 Q4_G64 | 561,351,259 | 561.3513 | 121.5816 | 81.4597 | 65.6541 | 53.0096 | 5.3704% | 246.5489% |
| Fallback + 10a + 11 Q4_G64 | 460,786,267 | 460.7863 | 148.1164 | 99.2380 | 79.9829 | 64.5787 | 28.3671% | 322.1820% |
| Fallback + 10b + 11 Q4_G64 | 491,006,555 | 491.0066 | 139.0002 | 93.1301 | 75.0601 | 60.6041 | 20.4664% | 296.1977% |

**4K:**

| Configuration | Bytes/token | MB | 100% spec | 67.0% measured baseline | 54.0% sensitivity (PENDING_M1) | 43.6% sensitivity (PENDING_M1) | Gain vs its stack | Gain vs DS baseline |
|---|---|---|---|---|---|---|---|---|
| Safe stack | 483,478,002 | 483.4780 | 141.1646 | 94.5803 | 76.2289 | 61.5478 | 0% | 419.4833% |
| Safe + 10a | 382,913,010 | 382.9130 | 178.2389 | 119.4201 | 96.2490 | 77.7122 | 26.2631% | 555.9160% |
| Safe + 10b | 413,133,298 | 413.1333 | 165.2009 | 110.6846 | 89.2085 | 72.0276 | 17.0271% | 507.9364% |
| Safe + 10b (1-bit) | 397,363,698 | 397.3637 | 171.7570 | 115.0772 | 92.7488 | 74.8861 | 21.6714% | 532.0627% |
| Safe + 11 Q4_G64 | 423,184,882 | 423.1849 | 161.2770 | 108.0556 | 87.0896 | 70.3168 | 14.2475% | 493.4965% |
| Safe + 11 MXFP4_G32 | 421,874,162 | 421.8742 | 161.7781 | 108.3913 | 87.3602 | 70.5353 | 14.6024% | 495.3405% |
| Safe + 11 Q8_G64 | 444,156,402 | 444.1564 | 153.6621 | 102.9536 | 82.9775 | 66.9967 | 8.8531% | 465.4737% |
| Safe + 10a + 11 Q4_G64 | 322,619,890 | 322.6199 | 211.5493 | 141.7380 | 114.2366 | 92.2355 | 49.8599% | 678.4974% |
| Safe + 10b + 11 Q4_G64 | 352,840,178 | 352.8402 | 193.4304 | 129.5983 | 104.4524 | 84.3356 | 37.0246% | 611.8202% |
| Safe + 10a + 11 MXFP4_G32 | 321,309,170 | 321.3092 | 212.4122 | 142.3162 | 114.7026 | 92.6117 | 50.4713% | 681.6732% |
| Fallback stack | 638,683,739 | 638.6837 | 106.8604 | 71.5965 | 57.7046 | 46.5911 | 0% | 293.2443% |
| Fallback + 10a | 538,118,747 | 538.1187 | 126.8307 | 84.9766 | 68.4886 | 55.2982 | 18.6883% | 366.7348% |
| Fallback + 10b | 568,339,035 | 568.3390 | 120.0868 | 80.4581 | 64.8469 | 52.3578 | 12.3772% | 341.9171% |
| Fallback + 11 Q4_G64 | 578,390,619 | 578.3906 | 117.9998 | 79.0599 | 63.7199 | 51.4479 | 10.4243% | 334.2373% |
| Fallback + 10a + 11 Q4_G64 | 477,825,627 | 477.8256 | 142.8345 | 95.6991 | 77.1306 | 62.2759 | 33.6646% | 425.6285% |
| Fallback + 10b + 11 Q4_G64 | 508,045,915 | 508.0459 | 134.3383 | 90.0066 | 72.5427 | 58.5715 | 25.7138% | 394.3623% |

Composition notes:
- Safe stack + 10a + 11 at measured baseline efficiency: **149.6414 tok/s at 2K / 141.7380 tok/s at 4K**; in the 43.6% sensitivity band 97.3786 / 92.2355 tok/s. Combined gain on the safe stack: 42.7748% at 2K / 49.8599% at 4K. (PROJECTED, PENDING_M1)
- **Quality-cushion payback:** 10a + 11 Q4 saves 160,858,112 B at 4K, more than the 155,205,736.8576 B cushion, so fallback + 10a + 11 = 477,825,627 B at 4K, **below** the 483,478,002 B safe stack (95.6991 vs 94.5803 tok/s at 67.0%; 62.2759 vs 61.5478 at 43.6%). At 2K the saving is 130,711,552 B, less than the cushion, so fallback + 10a + 11 = 460,786,267 B stays above the 436,292,082 B safe stack. The cushion is fully paid back at 4K, the portfolio's operating context, but not at 2K. (PROJECTED, PENDING_M1)
- Fallback alone in the 43.6% band is 46.5911 tok/s at 4K (portfolio's 46.6); fallback + 10a + 11 lifts it to 62.2759 tok/s. (PROJECTED, PENDING_M1)
- All projections are byte bounds. They assume each new kernel reaches the tier bandwidth; #10 recall and #11 KV-quantization quality are separate AL-4 gates (PENDING_M1).

### C1.5 Pinned assumptions (single values)
| Item | Value |
|---|---|
| 10 Stage 2 | M = 2,048 exact Q4_G64 rows = 2,359,296 B |
| 10a primary | SVD r = 256, both factors Q4_G64 |
| 10b primary | EXP-010 ternary, K padded to 2,080, 1.7265625 bpw |
| 11 primary | Q4_G64 c_KV (288 B) + FP16 k_pe (128 B) = 416 B/layer/tok |
| 11 dequant | 3 ALU ops per c_KV element, shared across 16 heads (1,536 ops) |
| Active layers | 20 in safe/fallback stacks (#8 skips 7 of 27); 27 for #9 alone |
| Fallback cushion | 155,205,736.8576 B (portfolio, all 26 MoE layers) |

GATE A1-C1: BOUNDS DERIVED — Cycle 1 addendum appended with single-number 2K/4K caps; 10a (r=256 Q4 SVD + exact Q4 top-2048) SURVIVE on safe stack 23.0499% at 2K / 20.8003% at 4K (vs DS baseline 5.4513% / 4.1711%); 10b (EXP-010 ternary coarse + exact Q4 top-2048) SURVIVE on safe stack 16.1233% / 14.5497% (vs DS baseline 3.7517% / 2.8815%); 11 (Q4_G64 c_KV + FP16 k_pe, 416 B/layer/tok) SURVIVE on safe stack 7.4226% / 14.2475%, conditional on FP16 accumulation and 16-head-shared dequant (KV-loop AI 83.6923 FLOPs/byte; FP32 accumulation cuts realizable 4K gain at 67.0% to 9.5128%); safe + 10a + 11 projects 141.7380 tok/s at 4K at 67.0% measured baseline efficiency and 92.2355 tok/s in the 43.6% sensitivity band; fallback + 10a + 11 pays back the Q4 shared-expert cushion at 4K (477.8256 MB vs 483.4780 MB); no prototype code written; awaiting Algorithm Chief (AL-0) ruling. (PROJECTED, PENDING_M1)

---

## Cycle 2 Addendum (GATE A1-C2) — Candidates #12 through #18

**Author:** First-Principles Deriver (AL-1) · **Date:** 2026-12-23 (America/Detroit) · **Primary target:** DeepSeek-V2-Lite-Chat-4bit-mlx (DS)
**Rule compliance:** no prototype code written; no script files saved. Every number was produced by inline python3 -c arithmetic. All caps, break-evens and projections are single numbers. Earlier sections of this file are unchanged.
**Sources:** discovery-log.md (ACA-1 Cycle 2 sweep, §0 and §4), bounds.md §C1, portfolio.md. Units: decimal MB (10^6 B).
**Efficiency tiers (standing rule):** 100% = 68.25 GB/s physical spec ceiling; 67.0% = 45.7275 GB/s **measured baseline efficiency**; 54.0% = 36.8550 GB/s and 43.6% = 29.7570 GB/s **custom-kernel efficiency sensitivity bands** (PENDING_M1, not measured floors).
**Cap convention:** byte cap = B_ref / B_new − 1 at unchanged bandwidth. Efficiency-lever caps are Amdahl whole-token time reductions, stated separately from byte caps.

### C2.0 Cycle 2 (GATE A1-C2) summary table

Reference stacks (verified exact bytes): **Cycle 1 safe stack** = Safe + 10a + 11 Q4_G64 = **305,580,530.4832 B (305.5805 MB) at 2K / 322,619,890.4832 B (322.6199 MB) at 4K**. **Cycle 1 fallback stack** = Fallback (Q4 shared experts) + 10a + 11 Q4_G64 = **460,786,267.3408 B (460.7863 MB) at 2K / 477,825,627.3408 B (477.8256 MB) at 4K**.

| # | Candidate (pinned primary) | Class | Bottleneck touched | Cap on Cycle 1 safe stack 2K / 4K | Cap on Cycle 1 fallback stack 2K / 4K | M1 ALU / TG / SLC / quality constraint | Verdict |
|---|---|---|---|---|---|---|---|
| 13 + 14 | Register-resident ternary GEMV + multiply-shift base-3 decode (b*171)>>9 | BOTH | **efficiency / ALU, 0.0% bytes** | Byte cap **0.0000% / 0.0000%**. Efficiency recovery 43.6% to 67.0%: **39.0868% / 36.2736%**; 54.0% to 67.0%: **18.5009% / 17.3542%** | Byte cap **0.0000% / 0.0000%**. 43.6% to 67.0%: **15.2315% / 14.6089%**; 54.0% to 67.0%: **7.9254% / 7.6212%** | 0 B TG memory on M=1 path; register pressure must not spill; (b*171)>>9 already exact and already used by the A2 Path A kernel | **SURVIVE as an efficiency / kernel-realization lever** (not a byte lever). Gain is 0 if the ternary kernel already reaches 67.0% |
| 15 | Expert-union-capped speculation, lookup drafter, L = 3, T_commit = 2.0, U = 6 | MOE-CAPABLE | bytes per emitted token | Byte cap **48.0469% / 50.1063%**; realizable with 4-row FP16 KV compute **37.0506% / 30.0624%** (at 67.0%) | Byte cap **62.2425% / 63.3422%**; realizable **53.3031% / 46.7285%** | 4-row verify lifts Q4 latent-KV AI from 83.6923 to **334.7692 FLOPs/byte** (4.3939× the 76.19 FP16 ridge): verify attention is FP16 compute-bound. Union cap distorts routing; lookup acceptance unmeasured | **SURVIVE, conditional** on lookup T_commit, U ≤ 6, FP16 KV accumulation, and AL-4 routing/quality check |
| 12 | Ternary-in-2-bit-lanes shift-mask (2.0 bpw payload, scale unchanged) | BOTH | **efficiency / ALU, negative bytes** | Byte cap **−10.7414% / −10.2321%** (+12.0340% / +11.3984% bytes) | Byte cap **−5.3570% / −5.1759%** (+5.6603% / +5.4584% bytes) | Must reach 1.120340× / 1.113984× the ternary kernel's efficiency just to break even on the safe stack, 1.176357× / 1.169684× to beat it by 5% | **KILL as a standalone lever** (negative byte cap); retain only as a hedge if #13 + #14 fail on M1 |
| 16 | Activation-gated temporal reuse of routed-expert outputs, pinned ρ = 0.3 | MOE-CAPABLE | bytes/token (lossy) | **11.7664% / 11.0762%** | **7.5057% / 7.2187%** | Weight caching is impossible: 299.94 MB (2K) / 316.98 MB (4K) streams through the 8 MiB SLC between a layer's visits on consecutive tokens (35.76× / 37.79× SLC). Only output reuse works. Lossy; ρ unmeasured | **SURVIVE on bytes, conditional** on measured ρ ≥ 0.1433 at 4K safe stack and AL-4 quality gate |
| 17 | PRO-KV latent centering to unlock 3-bit c_KV (352 B/layer/tok) | MOE-CAPABLE | bytes/token (KV) and quality enabler | **0.8653% / 1.6519%** (best 2-bit layout 1.9682% / 3.7952%) | **0.5722% / 1.1094%** | Adds one shared mean-add per element; 3-bit KV-loop AI 98.9091 FLOPs/byte (above FP16 ridge at 100%) | **KILL** on the ≥ 5% gate at both contexts and both stacks; keep as insurance for #11 Q4 quality only (0.0% standalone bytes) |
| 18 | Shared-subspace routed experts, r = 256, U_s Q4, ternary coefficients, no residual | MOE-CAPABLE | bytes/token (routed experts) | **33.3717% / 31.0617%** | **19.8949% / 19.0503%** | Residual storage erases the saving (routed 138.0096 MB vs 107.2354 MB). Quality risk like killed #3; needs training/healing | **SURVIVE on bytes, conditional** on SVD energy check, no residual, and AL-4 quality; research priority |

### C2.1 Reference stacks: exact component breakdown

| Component | Format | Bytes (2K and 4K unless noted) | Share of 4K Cycle 1 safe stack |
|---|---|---|---|
| MLA q / kv_a / o, 20 active layers | ternary | 50,738,692.096 | 15.7271% |
| kv_a lightweight write, 7 skipped layers | ternary | 1,795,807.642 | 0.5566% |
| Dense MLP layer 0 | ternary | 14,623,005.082 | 4.5326% |
| Shared experts, 19 active MoE layers | ternary (safe) / Q4 (fallback) | 71,490,247.066 (safe) | 22.1593% |
| Routed experts, 19 active MoE layers, K_avg 3 | ternary | 107,235,370.598 | 33.2389% |
| kv_b (W_UK, W_UV), 20 active layers | Q4 | 23,592,960 | 7.3130% |
| Router, 19 active MoE layers | Q4 | 1,400,832 | 0.4342% |
| LM head after #10a | Q4 | 17,399,808 | 5.3933% |
| Embedding row + norms | Q4 / FP16 | 264,448 | 0.0820% |
| Latent MLA KV after #11, 20 active layers | Q4_G64 c_KV + FP16 k_pe, 416 B/layer/tok | 17,039,360 (2K) / 34,078,720 (4K) | 10.5631% |
| **Cycle 1 safe stack total** | | **305,580,530.4832 (2K) / 322,619,890.4832 (4K)** | 100% |
| **Cycle 1 fallback stack total** (+155,205,736.8576 B portfolio cushion) | | **460,786,267.3408 (2K) / 477,825,627.3408 (4K)** | |

- Ternary-coded weights on the safe stack = **245,883,122.484 B** (1,130,627,072 params at 1.7398 bpw) = **80.4643% at 2K / 76.2145% at 4K**.
- On the fallback stack the shared experts are Q4, so ternary-coded weights = 245,883,122.484 − 71,490,247.066 = **174,392,875.418 B** = **37.8468% at 2K / 36.4972% at 4K**.
- One routed expert in one layer = 3 × 2,048 × 1,408 = 8,650,752 params = **1,881,322.2912 B** at 1.7398 bpw. Routed bytes per distinct expert across all 19 active MoE layers = **35,745,123.5327 B**.
- Non-routed part of the 4K safe stack = 322,619,890.4832 − 107,235,370.598 = **215,384,519.8852 B** (discovery-log's N = 215.38 MB).
- The fallback cushion prices all 26 MoE layers (portfolio), as in §C1.1; the skip-consistent cushion is 113,419,576.9344 B.

### C2.2 Priority 1 — #13 Register-resident ternary GEMV + #14 multiply-shift base-3 decode

**#14 arithmetic check (exhaustive, inline Python):**
- (b * 171) >> 9 == b // 3 for **all b in 0..242: 0 mismatches**, and for all b in 0..255: 0 mismatches. Magic constant 171/512 = **0.333984375**; the excess over 1/3 is 1/1536, and (1/1536) × 242 = 0.1576 < 1, so no floor error can occur.
- Sequential unpack q = (v*171) >> 9, t = v − 3q, v = q, repeated, reproduces all 5 trit positions for all 243 byte values: **0 mismatches**, and the final quotient is 0.
- Direct per-position form ⌊b/3⌋ = (b*171)>>9, ⌊b/9⌋ = (b*57)>>9, ⌊b/27⌋ = (b*19)>>9, ⌊b/81⌋ = (b*203)>>14: **0 mismatches** each over 0..242 and 0..255. (b*86)>>8 and (b*43)>>7 each fail on **43** of 256 values. This confirms discovery-log §4 #14.
- The existing A2 Path A kernel (arithmetic/bit_serial_ternary_gemm, M = 1, 2) **already** decodes with (v * 171u) >> 9 and uses 0 B threadgroup memory. So #14 adds nothing over that kernel; its value is only against a div/mod or TG-LUT ternary kernel.

**Byte effect:** #13 and #14 change no stored bytes. **Byte-bound cap = 0.0000% at 2K and 0.0000% at 4K on both stacks.** They are achieved-bandwidth / ALU / accumulation-placement levers.

**Efficiency-recovery cap (Amdahl).** Model: the whole stack starts in a sensitivity band; #13 + #14 lift only the ternary-linear kernels to the 67.0% measured baseline, and the rest stays in the band. Ternary time falls by 67.0/43.6 − 1 = **53.6697%** or by 67.0/54.0 − 1 = **24.0741%**. Whole-token gain = 1 / ((1 − f) + f × η_lo/0.67) − 1, with f = ternary byte share.

| Stack / context | Ternary share f | Gain, ternary 43.6% to 67.0% | Gain, ternary 54.0% to 67.0% | tok/s in 43.6% band → recovered | tok/s in 54.0% band → recovered | tok/s at 67.0% (ceiling of recovery, PROJECTED, PENDING_M1) |
|---|---|---|---|---|---|---|
| Safe 2K | 80.4643% | **39.0868%** | **18.5009%** | 97.3786 → 135.4407 | 120.6065 → 142.9198 | 149.6414 |
| Safe 4K | 76.2145% | **36.2736%** | **17.3542%** | 92.2355 → 125.6926 | 114.2366 → 134.0615 | 141.7380 |
| Fallback 2K | 37.8468% | **15.2315%** | **7.9254%** | 64.5787 → 74.4150 | 79.9829 → 86.3218 | 99.2380 |
| Fallback 4K | 36.4972% | **14.6089%** | **7.6212%** | 62.2759 → 71.3737 | 77.1306 → 83.0090 | 95.6991 |

If instead the non-ternary kernels already run at 67.0% and only the ternary kernels sit in the band, recovery returns the whole token to 67.0%: safe 4K from 100.5918 tok/s (ternary at 43.6%) or 119.7638 tok/s (ternary at 54.0%), equal to **+40.9041%** and **+18.3479%**; fallback 4K **+19.5879%** and **+8.7864%**. Either way the recovery cannot exceed the 67.0% measured-baseline line; anything above 67.0% would be unproven on M1. (PROJECTED, PENDING_M1)

**ALU / TG / register constraints (Apple7 M1):**
- **#14 sequential multiply-shift:** per 5-trit byte, 4 × (mul by 171, shift 9, ×3 as shift-add, subtract, −1 bias) + final −1 ≈ **21 integer ops per byte = 4.2 per weight**, with a 4-step dependency chain. Direct per-position form: same ≈ 21 ops, but the 4 multiply-shifts are independent (more ILP). Naive div/mod: 4 integer divisions plus 4 modulo per byte; integer division is not a single-cycle op on GPUs, which is the cost #14 removes.
- **#14 vs TG-LUT:** a 243 × 5 B trit table = 1,215 B, a 256 × 8 B table = 2,048 B, a 243-entry FP16 table = 486 B; the naive per-token 5-trit FP16 LUT over a 160-weight group is 32 × 243 × 2 = 15,552 B per token and 46,656 B at M = 3, above the 32 KB TG limit (A2 README). A TG lookup costs a threadgroup load per byte and risks bank conflicts when lanes hit the same entry; multiply-shift uses only registers.
- **2-bit-lane shift-mask (#12) for comparison:** per weight shift + mask + zero-point subtract ≈ 3 integer ops, ≈ 0.6× the per-weight integer work of multiply-shift, but it pays 12.0340% / 11.3984% more bytes on the safe stack (see C2.4).
- **#13 register residency:** 32-wide simdgroup; partial sums kept in registers, widened once per block. TG memory 0 B on the M = 1 path leaves the full 32 KB free; staying ≤ 16 KB TG keeps 2× occupancy available. Register pressure per thread grows with rows per thread × accumulators; spills to memory would undo the gain, so rows-per-thread must be chosen so occupancy stays ≥ 50% (PENDING_M1 check).
- **Hadamard folding (#13 option):** online transform touches only the 2,048-element activation, FWHT = 2,048 × 11 = 22,528 adds per layer, 4,096 B FP16 in TG. Only relevant for rotated checkpoints; FisherQuant warns uncompensated rotations can hurt reasoning (M4 dPPL check).

**Verdict #13 + #14: SURVIVE as an efficiency / kernel-realization lever**, not a byte-reduction lever. Byte cap 0.0%; it survives to close the custom-kernel efficiency gap from the 43.6% or 54.0% band up to the 67.0% measured baseline on the ternary linears (safe 4K up to +36.2736% from 43.6%). Kill condition: if the M1 A/B shows the ternary kernel already at 67.0% or bound by memory latency rather than unpack/accumulation, the gain is 0.

### C2.3 Priority 2 — #15 Expert-capped near-zero-cost speculation

**Pinned spec (discovery-log §4 #15):** lookup drafter D ≈ 0 B; draft length L = 3; discovery's α = 2.0 is committed tokens per verification pass, so **T_commit = 2.0** (equals per-draft acceptance p = 0.5437 under T = 1 + p + p² + p³). Pinned union **U = 6** distinct routed experts per layer; the EXP-005 rule cap is **C = 9**. Conservative acceptance case from the brief: p = 0.5 → **T_commit = 1.875**. Verification rows per pass: **L + 1 = 4** (primary, per the brief); discovery's M = 3 rows shown as a sensitivity.

**Byte model per emitted token:** (D + B_nonrouted + 19 × U × 1,881,322.2912) / T_commit, where B_nonrouted = stack − 107,235,370.598 and includes the latent KV, which is read once per pass and dotted against all verification rows.
**Break-even distinct experts per layer:** U_be = (T_commit × B − D − B_nonrouted) / (19 × 1,881,322.2912).

| Stack / context | B_nonrouted | Byte break-even U, T = 2.0 | Byte break-even U, T = 1.875 | Realizable break-even U at 67.0%, FP16 KV, 4 rows, T = 2.0 | Realizable break-even U, 4 rows, T = 1.875 |
|---|---|---|---|---|---|
| Safe 2K | 198,345,159.8852 | 11.5489 | 10.4803 | 10.6222 | 9.5536 |
| Safe 4K | 215,384,519.8852 | **12.0256** | 10.8974 | **10.1723** | 9.0441 |
| Fallback 2K | 353,550,896.7428 | 15.8909 | 14.2795 | 14.9643 | 13.3529 |
| Fallback 4K | 370,590,256.7428 | 16.3676 | 14.6966 | 14.5143 | 12.8434 |

Discovery-log's 4K break-even of 12.0 at α = 2.0 matches 12.0256. AL-4 previously saw unconstrained speculative unions of 23.5 and 48.0 experts; at U = 23.5 the 4K safe-stack byte cap is **−38.8627%**, so **the union cap is mandatory**.

**KV-loop roofline under multi-row verification** (Q4_G64 latent, 416 B/layer/tok, 34,816 FLOPs/layer/cached token per query; AI = 83.6923 × rows):

| Context | Rows | KV-loop AI | × FP16 ridge 76.19 | T_mem @ 67.0% | T_compute FP16 | T_compute FP32 | Bound at 67.0% |
|---|---|---|---|---|---|---|---|
| 2K | 1 | 83.6923 | 1.0985 | 0.3726 ms | 0.2742 ms | 0.5485 ms | memory (FP16) |
| 2K | 4 | **334.7692** | **4.3939** | 0.3726 ms | **1.0970 ms** | 2.1939 ms | **FP16 compute** |
| 4K | 1 | 83.6923 | 1.0985 | 0.7453 ms | 0.5485 ms | 1.0970 ms | memory (FP16) |
| 4K | 3 | 251.0769 | 3.2954 | 0.7453 ms | 1.6455 ms | 3.2909 ms | FP16 compute |
| 4K | 4 | **334.7692** | **4.3939** | 0.7453 ms | **2.1939 ms** | 4.3879 ms | **FP16 compute** |

Confirmed: with L + 1 = 4 verification rows the quantized absorbed-KV loop is FP16 compute-bound, and the KV part of a 4K pass takes 2.1939 ms instead of 0.7453 ms at 67.0%. Ternary weight GEMV AI goes from 9.1965 (1 row) to 36.7858 (4 rows), still below 76.19, so weights stay memory-bound; Q4 weights go to 14.2224.

**Caps (lookup drafter, U = 6 primary):**

| Stack / context | T_commit | Bytes per emitted token | **Byte cap** | Realizable @ 67.0%, 4 rows, FP16 KV | Realizable @ 67.0%, 4 rows, FP32 KV | Realizable @ 67.0%, 3 rows, FP16 KV |
|---|---|---|---|---|---|---|
| Safe 2K | 2.0 | 206,407,950.5406 | **48.0469%** | 37.0506% | 23.1931% | 41.0162% |
| Safe 2K | 1.875 | 220,168,480.5766 | 38.7939% | 28.4849% | 15.4935% | 32.2027% |
| Safe 4K | 2.0 | 214,927,630.5406 | **50.1063%** | **30.0624%** | 8.1848% | 36.9880% |
| Safe 4K | 1.875 | 229,256,139.2433 | 40.7246% | 21.9335% | 1.4233% | 28.4262% |
| Fallback 2K | 2.0 | 284,010,818.9694 | **62.2425%** | 53.3031% | 41.4961% | 56.5693% |
| Fallback 4K | 2.0 | 292,530,498.9694 | **63.3422%** | **46.7285%** | 27.1439% | 52.6051% |
| Fallback 4K | 1.875 | 312,032,532.2340 | 53.1333% | 37.5580% | 19.1974% | 43.0673% |

At the C = 9 rule cap, T = 2.0: byte cap safe 2K 17.5194% / 4K 20.1361%, fallback 2K 36.4773% / 4K 38.0408%; realizable at 67.0% with 4 rows FP16: safe 2K 10.4827% / 4K 6.9454%, fallback 2K 30.0959% / 4K 25.9854%. At C = 9 and T = 1.875, safe 4K byte cap is 12.6276% but realizable falls to **0.2614%**, below the 5% gate. So #15 needs U ≤ 6 and FP16 KV accumulation to hold its margin at 4K.

**Quality / routing-distortion constraint:** hard-capping the distinct experts across a draft batch forces draft tokens onto the union of the top-U experts, which changes token-level routing versus exact top-K (#5 adaptive, K_avg 3). Standard speculative rejection preserves the target distribution only if verification runs the exact unconstrained router; a capped verification router makes the output distribution differ from the target's. AL-4 must measure (a) lookup acceptance on the target workload (T_commit), (b) capped-union sizes, and (c) held-out quality with the cap. Lookup acceptance is workload-dependent (high on repetitive/code/RAG text, low on open chat).

**Verdict #15: SURVIVE, conditional.** Pinned byte cap on the Cycle 1 safe stack **48.0469% at 2K / 50.1063% at 4K**; realizable with 4-row FP16 verification **37.0506% / 30.0624%** at 67.0% measured baseline efficiency. Class MOE-CAPABLE; bottleneck bytes per emitted token.

### C2.4 Priority 3 — #12 revised 2-bit-lane shift-mask break-even

**Layouts (discovery-log §4 #12):** primary = ternary values stored in 2-bit lanes with unchanged scale overhead, **2.0 bpw** payload accounting (discovery's "+36.77 MB"). If the EXP-010 FP16 scale per 160 weights and padding stay in bytes while the payload grows from 1.6 to 2.0 bpw, the stored rate becomes 1.7398 + 0.4 = **2.1398 bpw**; that layout-exact case is shown too. Current ternary = 1.7398 bpw. Same ternary values means quality is identical to #1; only bytes and the kernel change.

| Layout | bpw | Safe 2K byte cap | Safe 4K byte cap | Fallback 2K byte cap | Fallback 4K byte cap | Break-even efficiency ratio vs ternary, safe 2K / 4K | Ratio to beat ternary by 5%, safe 2K / 4K |
|---|---|---|---|---|---|---|---|
| **Ternary in 2-bit lanes, scale unchanged (primary)** | 2.0 | **−10.7414%** | **−10.2321%** | **−5.3570%** | **−5.1759%** | **1.120340 / 1.113984** | **1.176357 / 1.169684** |
| Ternary in 2-bit lanes, layout-exact with EXP-010 scale | 2.1398 | −15.6116% | −14.9100% | −8.0049% | −7.7415% | 1.184997 / 1.175226 | 1.244246 / 1.233987 |
| Ternary in 2-bit lanes + FP16 scale g128 | 2.125 | −15.1213% | −14.4380% | −7.7316% | −7.4765% | 1.178152 / 1.168743 | 1.237059 / 1.227180 |
| True 2-bit + 4-bit PoT exponent g64 | 2.0625 | −12.9864% | −12.3855% | −6.5594% | −6.3403% | 1.149246 / 1.141363 | 1.206708 / 1.198432 |
| True 2-bit + FP16 scale g64 | 2.25 | −19.0914% | −18.2673% | −9.9899% | −9.6681% | 1.235963 / 1.223501 | 1.297761 / 1.284676 |
| 2-bit affine scale + bias g64 | 2.5 | −26.0128% | −24.9822% | −14.1904% | −13.7539% | 1.351586 / 1.333017 | 1.419165 / 1.399668 |
| 3-bit + FP16 scale g64 | 3.25 | −41.1229% | −39.8158% | −24.7284% | −24.0587% | 1.698455 / 1.661565 | 1.783377 / 1.744644 |

Primary 4K safe stack: +36,773,645.5 B, 322,619,890.4832 → 359,393,535.9832 B (359.3935 MB), matching discovery's 359.39 MB.

**Efficiency break-even in absolute terms (primary, safe 4K):** if the ternary kernel sits in the 43.6% band, #12 must reach **48.5697%**; from the 54.0% band, **60.1552%**; from 67.0%, **74.6370%**, which is above the measured baseline. To beat ternary by 5%: 50.9982% from 43.6%, 63.1630% from 54.0%, 78.3688% from 67.0%. Fallback 4K break-even ratio 1.054584.

**Consequence versus #13 + #14:** #12's only advantage is cheaper unpacking. #14 already decodes base-3 with multiply-shift (exact, ≈ 4.2 integer ops per weight, 0 B TG), and #13 fixes accumulation placement, the cause RegLUT identifies. If #13 + #14 bring the ternary kernel to the same efficiency #12 would reach, #12 pays its byte tax for nothing and loses by 10.2321% at 4K on the safe stack (10.7414% at 2K). #12 can win only if, after #13 + #14, the ternary kernel is still more than 1.113984× less efficient than the 2-bit-lane kernel at 4K.

**Verdict #12: KILL as a standalone lever** (negative byte-bound cap on every layout, stack and context). Retain only as a hedge, to be measured in the same M1 A/B as #13 + #14, and drop it if #13 + #14 close the gap.

### C2.5 Priority 4 — #16, #17, #18

#### #16 Activation-gated temporal reuse of routed-expert outputs
- **Pinned:** ρ = 0.3 fraction of routed-expert reads skipped (discovery's lowest listed value; ρ is unmeasured). Output reuse, not weight caching: stores 2,048 FP16 = 4,096 B per expert output; all 19 × 64 expert outputs = 4,980,736 B.
- **Class:** MOE-CAPABLE. **Bottleneck:** bytes/token, lossy.

| ρ | Saved | Safe 2K cap | Safe 4K cap | Fallback 2K cap | Fallback 4K cap |
|---|---|---|---|---|---|
| **0.3 (pinned)** | 32,170,611.1794 | **11.7664%** | **11.0762%** | **7.5057%** | **7.2187%** |
| 0.5 | 53,617,685.2990 | 21.2800% | 19.9321% | 13.1684% | 12.6395% |
| 0.7 | 75,064,759.4186 | 32.5638% | 30.3224% | 19.4609% | 18.6376% |

- **ρ needed for the 5% gate:** safe 0.1357 at 2K / **0.1433 at 4K**; fallback 0.2046 at 2K / 0.2122 at 4K.
- **SLC check:** one expert in one layer = 1,881,322.2912 B; the same expert across 19 layers = 35,745,123.5327 B; 6 experts across 19 layers = 214,470,741.1960 B, all far above the 8 MiB (8,388,608 B) SLC. Between layer l of token t and layer l of token t + 1, the rest of the token streams through the SLC: 299,936,563.6096 B at 2K / 316,975,923.6096 B at 4K on the safe stack (**35.7552× / 37.7865×** the SLC), and 455,142,300.4672 B / 472,181,660.4672 B on the fallback (54.2572× / 56.2884×). Expert **weights** from the previous token are therefore always evicted; #16 can only work by reusing the previous **output**, which is what discovery specifies.
- **Quality:** lossy; diffusion-LM locality (Jaccard 0.94 to 0.97) does not transfer to autoregressive decode. Conflicts in spirit with exact speculative verification unless reuse decisions match between draft and verify.
- **Verdict #16: SURVIVE on bytes, conditional** on a measured consecutive-token reuse fraction ρ ≥ 0.1433 at 4K on the safe stack and an AL-4 quality pass. Pinned cap **11.7664% at 2K / 11.0762% at 4K** on the safe stack.

#### #17 PRO-KV-style pre-RoPE latent centering
- **Pinned:** current #11 layout 416 B/layer/tok. Centering stores a per-request mean μ (512 FP16 = 1,024 B per layer, 20,480 B for 20 layers, negligible and read once per layer).

| Latent format | B/layer/tok | Saved 2K / 4K | Safe 2K cap | Safe 4K cap | Fallback 2K cap | Fallback 4K cap | KV-loop AI |
|---|---|---|---|---|---|---|---|
| **3-bit + FP16 scale + bias g64 (primary)** | 352 | 2,621,440 / 5,242,880 | **0.8653%** | **1.6519%** | **0.5722%** | **1.1094%** | 98.9091 |
| 3-bit + FP16 scale g64 | 336 | 3,276,800 / 6,553,600 | 1.0839% | 2.0735% | 0.7162% | 1.3906% | 103.6190 |
| 2-bit + FP16 scale + bias g64 | 288 | 5,242,880 / 10,485,760 | 1.7457% | 3.3594% | 1.1509% | 2.2437% | 120.8889 |
| 2-bit + FP16 scale g64 | 272 | 5,898,240 / 11,796,480 | 1.9682% | 3.7952% | 1.2966% | 2.5313% | 128.0000 |

- If centering only protects #11 Q4 (no lower bit-width), standalone byte cap = **0.0000%**: it is a quality enabler. Its insurance value: a fallback from Q4 to Q8_G64 (672 B) costs +10,485,760 B at 2K / +20,971,520 B at 4K, i.e. −3.3176% / −6.1036% on the safe stack and −2.2250% / −4.2044% on the fallback.
- Even the most aggressive 2-bit layout stays below 5% (3.7952% at 4K safe), because #11 already cut latent KV to 10.5631% of the 4K safe stack.
- **Verdict #17: KILL** on the ≥ 5% gate at 2K and 4K on both stacks. Keep only as a quality insurance option for #11.

#### #18 Shared-subspace routed experts
- **Pinned:** per projection, W_e ≈ U_s · C_e; gate/up 1,408 × 2,048 and down 2,048 × 1,408. Per unit rank: U_s = 2 × 1,408 + 2,048 = 4,864 params per layer; C_e = 2 × 2,048 + 1,408 = 5,504 params per expert. Decode reads U_s once per layer plus C_e for each of the K_avg = 3 selected experts. Primary: U_s Q4, C_e ternary, r = 256, no residual (discovery primary).
- **Class:** MOE-CAPABLE. **Bottleneck:** bytes/token.

| r | Coefficients | Routed bytes | Safe 2K cap | Safe 4K cap | Fallback 2K cap | Fallback 4K cap |
|---|---|---|---|---|---|---|
| 128 | ternary | 15,387,135.5904 | 42.8384% | 39.7803% | 24.8590% | 23.7734% |
| **256 (primary)** | **ternary** | **30,774,271.1808** | **33.3717%** | **31.0617%** | **19.8949%** | **19.0503%** |
| 256 | Q4 | 58,484,736 | 18.9817% | 17.8007% | 11.8317% | 11.3618% |
| 512 | ternary | 61,548,542.3616 | 17.5648% | 16.4798% | 10.9706% | 10.5381% |
| 512 | Q4 | 116,969,472 | −3.0866% | −2.9660% | −2.0578% | −1.9965% |

- **Break-even rank** (factored routed bytes = 107,235,370.598): U_s Q4 + C ternary **892.0522**; U_s Q4 + C Q4 469.3918; both ternary 1,214.0838; U_s FP16 + C ternary 423.7547. Primary r = 256 is far below its break-even.
- **Residual:** r = 256 ternary coefficients + ternary residual = 138,009,641.7788 B routed, 30,774,271.1808 B worse than today.
- **FLOPs:** factored cost per expert / direct = 0.3068 at r = 256, 0.6136 at r = 512; FLOP break-even rank 834.3704. No ALU penalty at r = 256.
- **Quality:** high risk; low-rank factorization was killed on quality as #3. Needs training/healing. Cheap joint-SVD energy check first.
- **Verdict #18: SURVIVE on bytes, conditional** on the SVD energy check, no stored residual, and AL-4 quality. Pinned cap **33.3717% at 2K / 31.0617% at 4K** on the safe stack. Research priority.

### C2.6 3-tier tok/s projections for Cycle 2 survivors composed on the Cycle 1 stack

tok/s = tier bandwidth / bytes per emitted token for byte levers. #13 + #14 do not change bytes, so their rows show recovery from a sensitivity band up to the 67.0% line. #15 realizable rows charge the 4-row FP16 KV compute (L + 1 = 4) inside each pass. All figures PROJECTED / PENDING_M1.

**2K:**

| Configuration | Bytes/emitted token (MB) | 100% spec | 67.0% measured baseline | 54.0% band (PENDING_M1) | 43.6% band (PENDING_M1) |
|---|---|---|---|---|---|
| Cycle 1 safe stack | 305.5805 | 223.3454 | 149.6414 | 120.6065 | 97.3786 |
| Safe + #13 + #14, recovering from 54.0% band | 305.5805 | n/a | 142.9198 | 120.6065 (before) | n/a |
| Safe + #13 + #14, recovering from 43.6% band | 305.5805 | n/a | 135.4407 | n/a | 97.3786 (before) |
| Safe + #15 (U = 6, T = 2.0), byte bound | 206.4080 | 330.6559 | 221.5394 | 178.5542 | 144.1660 |
| Safe + #15 (U = 6, T = 2.0), realizable FP16 | 206.4080 | 290.0276 | 205.0844 | 168.9800 | 138.9154 |
| Safe + #16 (ρ = 0.3) | 273.4099 | 249.6252 | 167.2489 | 134.7976 | 108.8366 |
| Safe + #18 (r = 256) | 229.1194 | 297.8796 | 199.5793 | 160.8550 | 129.8755 |
| Safe + #15 + #16, byte bound / realizable | 174.2373 | 391.7071 / 335.9556 | 262.4437 / 239.6638 | 211.5218 / 198.2175 | 170.7843 / 163.4650 |
| Cycle 1 fallback stack | 460.7863 | 148.1164 | 99.2380 | 79.9829 | 64.5787 |
| Fallback + #15 (U = 6, T = 2.0), byte bound / realizable | 284.0108 | 240.3077 / 218.1032 | 161.0062 / 152.1349 | 129.7662 / 124.6341 | 104.7742 / 101.9730 |

**4K:**

| Configuration | Bytes/emitted token (MB) | 100% spec | 67.0% measured baseline | 54.0% band (PENDING_M1) | 43.6% band (PENDING_M1) |
|---|---|---|---|---|---|
| Cycle 1 safe stack | 322.6199 | 211.5493 | 141.7380 | 114.2366 | 92.2355 |
| Safe + #13 + #14, recovering from 54.0% band | 322.6199 | n/a | 134.0615 | 114.2366 (before) | n/a |
| Safe + #13 + #14, recovering from 43.6% band | 322.6199 | n/a | 125.6926 | n/a | 92.2355 (before) |
| Safe + #15 (U = 6, T = 2.0), byte bound | 214.9276 | 317.5487 | 212.7577 | 171.4763 | 138.4513 |
| Safe + #15 (U = 6, T = 2.0), realizable FP16 | 214.9276 | 250.2231 | 184.3479 | 154.6469 | 129.0803 |
| Safe + #16 (ρ = 0.3) | 290.4493 | 234.9808 | 157.4371 | 126.8896 | 102.4516 |
| Safe + #18 (r = 256) | 246.1588 | 277.2601 | 185.7642 | 149.7204 | 120.8854 |
| Safe + #15 + #16, byte bound / realizable | 182.7570 | 373.4467 / 283.6824 | 250.2093 / 211.8196 | 201.6612 / 178.7806 | 162.8227 / 150.0149 |
| Cycle 1 fallback stack | 477.8256 | 142.8345 | 95.6991 | 77.1306 | 62.2759 |
| Fallback + #15 (U = 6, T = 2.0), byte bound / realizable | 292.5305 | 233.3090 / 194.7999 | 156.3170 / 140.4179 | 125.9869 / 116.6593 | 101.7227 / 96.5717 |

Composition notes:
- **#15 is the only Cycle 2 byte lever that survives without a quality-loss assumption** (exact rejection sampling, if the verification router is exact). At 4K on the safe stack it projects **212.7577 tok/s** byte bound and **184.3479 tok/s** realizable at 67.0% measured baseline efficiency; **138.4513 / 129.0803 tok/s** in the 43.6% band. (PROJECTED, PENDING_M1)
- #15 + #16 is shown for completeness only: #16 is lossy and its reuse decisions must agree between draft and verify, so it is not a recommended composition until AL-4 rules.
- #18 + #15 would project higher still, but #18 carries #3-class quality risk; not recommended before the SVD energy check.
- #13 + #14 compose with every byte lever: they only move the achieved efficiency toward 67.0%, and multi-row verification (M ≥ 3) raises ternary AI, which makes unpack/accumulation efficiency more important.

### C2.7 Pinned assumptions (single values)

| Item | Value |
|---|---|
| Cycle 1 safe stack | 305,580,530.4832 B (2K) / 322,619,890.4832 B (4K) |
| Cycle 1 fallback stack | 460,786,267.3408 B (2K) / 477,825,627.3408 B (4K) |
| Ternary rate | 1.7398 bpw |
| Routed expert per layer | 1,881,322.2912 B; × 19 layers = 35,745,123.5327 B |
| #15 | lookup D = 0 B, L = 3, T_commit = 2.0, U = 6, C = 9 rule cap, 4 verification rows, FP16 KV accumulation |
| #16 | ρ = 0.3, routed outputs only |
| #17 | 3-bit + FP16 scale + bias g64 c_KV = 352 B/layer/tok |
| #18 | r = 256, U_s Q4, C_e ternary, no residual |
| #12 | ternary in 2-bit lanes, 2.0 bpw, scale overhead unchanged |
| M1 SLC | 8 MiB = 8,388,608 B |
| Ridges | FP16 76.19, FP32 38.10 FLOPs/byte at 68.25 GB/s |

GATE A1-C2: BOUNDS DERIVED — Cycle 2 addendum appended with single-number 2K/4K caps on the Cycle 1 safe stack (305,580,530.4832 B / 322,619,890.4832 B) and fallback stack (460,786,267.3408 B / 477,825,627.3408 B); #13 + #14 SURVIVE as efficiency levers with byte cap 0.0000% / 0.0000% and recovery caps of 39.0868% / 36.2736% (43.6% to 67.0%) and 18.5009% / 17.3542% (54.0% to 67.0%) on the safe stack, with (b*171)>>9 verified exact on all 243 byte values; #15 SURVIVE conditional, byte cap 48.0469% / 50.1063% at U = 6 and T_commit = 2.0, realizable 37.0506% / 30.0624% at 67.0% because 4-row verification lifts Q4 latent-KV AI to 334.7692 FLOPs/byte, with byte break-even U = 11.5489 / 12.0256; #12 KILL as a standalone lever, byte cap −10.7414% / −10.2321%, break-even efficiency ratio 1.120340 / 1.113984; #16 SURVIVE conditional on ρ = 0.3, 11.7664% / 11.0762%, weight caching ruled out by SLC thrashing (35.7552× / 37.7865× SLC streamed between visits); #17 KILL, 0.8653% / 1.6519%; #18 SURVIVE conditional on quality and no residual, 33.3717% / 31.0617%, break-even rank 892.0522; no prototype code written; awaiting Algorithm Chief (AL-0) ruling.

---

## Cycle 3 Addendum (`GATE A1-C3`) — Candidate #19 (BITCOS Zero-Adaptive Presence-Bitmap + Compacted-Sign Ternary Layout)

**Author:** First-Principles Deriver (AL-1) · **Date:** 2026-12-23 (America/Detroit) · **Primary target:** DeepSeek-V2-Lite-Chat-4bit-mlx (DS) · **Source:** arXiv:2609.16338 (BITCOS), as logged in `discovery-log.md` Cycle 3 sweep and `portfolio.md` row 19.
**Rule compliance:** no prototype code written; no script files saved. Every number was produced by inline `python3 -c` arithmetic. All caps, break-evens and projections are single numbers. Lines 1 to 1019 of this file (everything above this addendum) are unchanged.
**Candidate class:** BOTH (any ternary-coded linear). **Bottleneck touched:** bytes/token (ternary weight traffic) plus kernel ALU; the zero-skipping part is FLOPs-only.

### C3.0 Cycle 3 summary (primary BITCOS layout, exact per-tensor EXP-010 reference)

Primary layout pinned in C3.1: 256-weight blocks, 16-bit block sign-offset index, FP16 scale per 160 weights (EXP-010 scale format), compacted sign stream padded per row to 32 bits. Byte-bound cap = B_stack / (B_stack − saved) − 1, with saved = exact per-tensor EXP-010 bytes − BITCOS bytes.

| Stack (reference) | Ternary set | z = 0.45 cap 2K / 4K | z = 0.515 cap 2K / 4K | z = 0.55 cap 2K / 4K | z = 0.60 cap 2K / 4K | Verdict |
|---|---|---|---|---|---|---|
| Cycle 1 safe, #10a variant (305,580,530.4832 / 322,619,890.4832 B) | decoder ternary linears | 0.2490% / 0.2358% | **3.3641% / 3.1807%** | 5.1232% / 4.8395% | 7.7422% / 7.3035% | **KILL at z = 0.515** (below 5% at both contexts); conditional SURVIVE only if z ≥ 0.547588 (2K) / 0.553329 (4K) |
| Cycle 1 safe, #10b variant (335,800,818.4832 / 352,840,178.4832 B) | decoder ternary linears + #10b ternary coarse LM head | 0.2652% / 0.2524% | **3.6351% / 3.4535%** | 5.5454% / 5.2635% | 8.3995% / 7.9616% | **KILL at z = 0.515**; conditional SURVIVE only if z ≥ 0.540140 (2K) / 0.544981 (4K) |
| Cycle 1 fallback, #10a Q4-shared (460,786,267.3408 / 477,825,627.3408 B) | decoder ternary linears minus shared experts | 0.1142% / 0.1101% | **1.5518% / 1.4956%** | 2.3432% / 2.2577% | 3.4952% / 3.3664% | **KILL** at every listed z (5% needs z ≥ 0.663653 / 0.671753) |

128-weight-block variant (same scale, offset and alignment rules): every listed z is below 5% on every stack; best case z = 0.60 on safe #10b is 4.9185% / 4.6699%. See C3.2.

### C3.1 Exact layout, reference bytes, sign-offset index overhead and alignment padding

**EXP-010 reference (apples-to-apples scale format).** EXP-010 stores 5 trits per byte (1.60 bpw payload) plus an **FP16 scale per 160 weights** (2 B / 160 = 0.10 bpw), and pads K to a multiple of 160 with zero trits (`wave3/builder_a/README.md`, `exp010_ref_output_linux.txt`). BITCOS below uses the same FP16 scale per 160 weights with the same per-row group count ceil(K / 160).

**Why the ledger rate 1.7398 bpw is not the exact EXP-010 reference for these stacks.** 1.7398 bpw is the exact padded EXP-010 rate over all 27-layer DS linears **including kv_b**, whose K = 512 is padded to 640 (2.125 bpw): 486,738,560 B / 2,238,185,472 params = 1.7397613 bpw. In the Cycle 1 stacks kv_b is Q4, so the ternary-coded tensors that remain have lower exact rates:

| Ternary set | Params | Rows | Exact per-tensor EXP-010 bytes | Exact bpw | Ledger bytes at 1.7398 bpw | Ledger minus exact |
|---|---|---|---|---|---|---|
| Decoder ternary linears, safe stacks (#10a) | 1,130,627,072 | 603,968 | **244,393,088** | 1.7292569 | 245,883,122.4832 | 1,490,034.4832 |
| Decoder ternary linears + #10b coarse LM head (102,400 × 2,048, K padded to 2,080) | 1,340,342,272 | 706,368 | **289,653,888** (= 244,393,088 + 45,260,800) | 1.7288481 | 291,143,922.4832 (= 245,883,122.4832 + 45,260,800) | 1,490,034.4832 |
| Decoder ternary linears, fallback (shared experts Q4) | 801,898,496 | 419,136 | **173,281,408** | 1.7287116 | 174,392,875.4176 | 1,111,467.4176 |

The stack totals themselves are unchanged (they were built with the ledger rate). **Primary caps credit #19 only with exact EXP-010 bytes minus BITCOS bytes**, so the 1,490,034.4832 B (safe) / 1,111,467.4176 B (fallback) ledger-versus-exact gap is not counted as a #19 saving. Ledger-relative caps are shown as a sensitivity in C3.2.

**Stack denominators (verified against §C1.4 and §C2.1):**
- Safe #10a variant: 305,580,530.4832 B (2K) / 322,619,890.4832 B (4K).
- Safe #10b variant (Safe + 10b + 11 Q4): 335,800,818.4832 B (2K) / 352,840,178.4832 B (4K) = safe #10a variant + (47,620,096 − 17,399,808) = + 30,220,288 B. Its ternary coarse LM head is 45,260,800 B, so BITCOS applies to it too.
- Fallback #10a Q4-shared: 460,786,267.3408 B (2K) / 477,825,627.3408 B (4K).

**BITCOS bit accounting (per row of K weights):**
- Presence bitmap: K bits (1.0000 bpw), padded to a byte; every DS row width is a multiple of 8, so bitmap padding = 0.
- Compacted sign stream: (1 − z) × K bits on expectation.
- Block sign-offset index: 16 bits per block, ceil(K / block) blocks per row. A 16-bit offset is sufficient because the largest DS row has K = 10,944 nonzeros at most, below 65,536; a 32-bit offset is not needed.
- Scale: FP16 per 160 weights, ceil(K / 160) scales per row.
- Alignment padding: each row's compacted sign stream is padded to a 32-bit word so every row starts word-aligned. Padding bits per row = (32 − M mod 32) mod 32, where M = number of nonzeros in the row ~ Binomial(K, 1 − z); the expectation is computed exactly from the binomial pmf.

**Per-row-width stored bpw (exact):**

| K | In DS stacks? | EXP-010 bpw | Index bpw, 256-blocks | Index bpw, 128-blocks | Scale bpw | Expected 32-bit sign pad bits/weight at z = 0.515 | BITCOS 256-block bpw z = 0.45 / 0.515 / 0.55 / 0.60 | BITCOS 128-block bpw z = 0.45 / 0.515 / 0.55 / 0.60 |
|---|---|---|---|---|---|---|---|---|
| 512 | no (kv_b is Q4) | 2.125000 | 0.062500 | 0.125000 | 0.125000 | 0.028588 | 1.766094 / 1.701088 / 1.669343 / 1.619050 | 1.828594 / 1.763588 / 1.731843 / 1.681550 |
| 1,408 | yes (expert down) | 1.738636 | 0.068182 | 0.125000 | 0.102273 | 0.011016 | 1.731471 / 1.666470 / 1.631455 / 1.581458 | 1.788289 / 1.723289 / 1.688273 / 1.638277 |
| 2,048 | yes (q, kv_a, o, gate/up, #10b head) | 1.726563 | 0.062500 | 0.125000 | 0.101563 | 0.007568 | 1.721631 / 1.656631 / 1.621631 / 1.571631 | 1.784131 / 1.719131 / 1.684131 / 1.634131 |
| 2,816 | no | 1.738636 | 0.062500 | 0.125000 | 0.102273 | 0.005504 | 1.720277 / 1.655277 / 1.620277 / 1.570277 | 1.782777 / 1.717777 / 1.682777 / 1.632777 |
| 10,944 | yes (dense down) | 1.714912 | 0.062865 | 0.125731 | 0.100877 | 0.001416 | 1.715159 / 1.650159 / 1.615159 / 1.565159 | 1.778024 / 1.713024 / 1.678024 / 1.628024 |

Expected 32-bit sign padding per row is 14.6370 bits (K = 512), 15.5103 bits (K = 1,408), 15.5001 bits (K = 2,048), 15.5000 bits (K = 2,816) and 15.5000 bits (K = 10,944) at z = 0.515, close to the uniform-remainder value 15.5. If rows were instead padded to 128-bit vectors, padding would be 0.020234 bpw at K = 2,048 and 0.059376 bpw at K = 1,408 (z = 0.515), so row-level 32-bit alignment is the pinned choice.

**Parameter-weighted BITCOS bpw at z = 0.515 (primary 256-block layout):**

| Ternary set | Bitmap | Signs | Sign pad | Index | Scale | Total bpw | 128-block total bpw |
|---|---|---|---|---|---|---|---|
| Safe #10a decoder | 1.000000 | 0.485000 | 0.008282 | 0.063884 | 0.101721 | **1.658887** | 1.720017 |
| Safe #10b decoder + coarse head | 1.000000 | 0.485000 | 0.008170 | 0.063667 | 0.101696 | **1.658534** | 1.719879 |
| Fallback decoder | 1.000000 | 0.485000 | 0.008103 | 0.063675 | 0.101689 | **1.658467** | 1.719812 |

Discovery-log estimate for comparison: 2 − z + 0.10 + 0.0625 = 1.6475 bpw at z = 0.515, priced against the ledger 1.7398 bpw and with no alignment padding. The exact layout adds 0.008282 bpw of sign padding and 0.001384 bpw of partial-block index overhead, and the exact EXP-010 reference is 1.7292569 bpw, which is why the exact cap is lower than discovery's +4.2137% at 4K.

### C3.2 Exact byte caps at z = 0.45, 0.515, 0.55 and 0.60

**Primary: 256-weight blocks, exact per-tensor EXP-010 reference.**

| Stack | z | BITCOS bpw | BITCOS bytes | Bytes saved vs exact EXP-010 | Cap 2K | Cap 4K | Ledger-relative saved | Ledger-relative cap 2K / 4K |
|---|---|---|---|---|---|---|---|---|
| Safe #10a | 0.45 | 1.723887 | 243,634,159.7342 | 758,928.2658 | 0.2490% | 0.2358% | 2,248,962.7490 | 0.7414% / 0.7020% |
| Safe #10a | 0.515 | 1.658887 | 234,447,764.6214 | 9,945,323.3786 | **3.3641%** | **3.1807%** | 11,435,357.8618 | 3.8877% / 3.6748% |
| Safe #10a | 0.55 | 1.623883 | 229,500,695.3191 | 14,892,392.6809 | 5.1232% | 4.8395% | 16,382,427.1641 | 5.6648% / 5.3496% |
| Safe #10a | 0.60 | 1.573884 | 222,434,425.3178 | 21,958,662.6822 | 7.7422% | 7.3035% | 23,448,697.1654 | 8.3113% / 7.8379% |
| Safe #10b | 0.45 | 1.723534 | 288,765,686.6360 | 888,201.3640 | 0.2652% | 0.2524% | 2,378,235.8472 | 0.7133% / 0.6786% |
| Safe #10b | 0.515 | 1.658534 | 277,875,349.5157 | 11,778,538.4843 | **3.6351%** | **3.4535%** | 13,268,572.9675 | 4.1139% / 3.9074% |
| Safe #10b | 0.55 | 1.623530 | 272,010,768.0613 | 17,643,119.9387 | 5.5454% | 5.2635% | 19,133,154.4219 | 6.0420% / 5.7335% |
| Safe #10b | 0.60 | 1.573531 | 263,633,781.4147 | 26,020,106.5853 | 8.3995% | 7.9616% | 27,510,141.0685 | 8.9234% / 8.4561% |
| Fallback #10a | 0.45 | 1.723467 | 172,755,712.0906 | 525,695.9094 | 0.1142% | 0.1101% | 1,637,163.3270 | 0.3566% / 0.3438% |
| Fallback #10a | 0.515 | 1.658467 | 166,240,253.4373 | 7,041,154.5627 | **1.5518%** | **1.4956%** | 8,152,621.9803 | 1.8012% / 1.7358% |
| Fallback #10a | 0.55 | 1.623463 | 162,731,597.5469 | 10,549,810.4531 | 2.3432% | 2.2577% | 11,661,277.8707 | 2.5964% / 2.5015% |
| Fallback #10a | 0.60 | 1.573464 | 157,719,823.2986 | 15,561,584.7014 | 3.4952% | 3.3664% | 16,673,052.1190 | 3.7542% / 3.6155% |

**128-weight blocks (16-bit offset), exact per-tensor EXP-010 reference.**

| Stack | z | BITCOS bpw | BITCOS bytes | Bytes saved vs exact EXP-010 | Cap 2K | Cap 4K | Ledger-relative cap 2K / 4K |
|---|---|---|---|---|---|---|---|
| Safe #10a | 0.45 | 1.785018 | 252,273,647.7342 | −7,880,559.7342 | −2.5140% | −2.3844% | −2.0484% / −1.9423% |
| Safe #10a | 0.515 | 1.720017 | 243,087,252.6214 | 1,305,835.3786 | 0.4292% | 0.4064% | 0.9234% / 0.8742% |
| Safe #10a | 0.55 | 1.685013 | 238,140,183.3191 | 6,252,904.6809 | 2.0890% | 1.9765% | 2.5997% / 2.4590% |
| Safe #10a | 0.60 | 1.635014 | 231,073,913.3178 | 13,319,174.6822 | 4.5573% | 4.3062% | 5.0931% / 4.8111% |
| Safe #10b | 0.45 | 1.784879 | 299,043,574.6360 | −9,389,686.6360 | −2.7201% | −2.5922% | −2.2984% / −2.1898% |
| Safe #10b | 0.515 | 1.719879 | 288,153,237.5157 | 1,500,650.4843 | 0.4489% | 0.4271% | 0.8986% / 0.8548% |
| Safe #10b | 0.55 | 1.684875 | 282,288,656.0613 | 7,365,231.9387 | 2.2425% | 2.1319% | 2.7085% / 2.5743% |
| Safe #10b | 0.60 | 1.634876 | 273,911,669.4147 | 15,742,218.5853 | 4.9185% | 4.6699% | 5.4093% / 5.1346% |
| Fallback #10a | 0.45 | 1.784813 | 178,904,832.0906 | −5,623,424.0906 | −1.2057% | −1.1632% | −0.9697% / −0.9354% |
| Fallback #10a | 0.515 | 1.719812 | 172,389,373.4373 | 892,034.5627 | 0.1940% | 0.1870% | 0.4367% / 0.4211% |
| Fallback #10a | 0.55 | 1.684809 | 168,880,717.5469 | 4,400,690.4531 | 0.9642% | 0.9295% | 1.2107% / 1.1671% |
| Fallback #10a | 0.60 | 1.634810 | 163,868,943.2986 | 9,412,464.7014 | 2.0853% | 2.0094% | 2.3373% / 2.2521% |

**32-bit offset sensitivity (not needed for DS rows, shown for completeness), safe #10a, exact reference:** 256-blocks at z = 0.515 gives 1.722771 bpw, cap 0.3009% / 0.2850%; at z = 0.60 gives 1.637767 bpw, cap 4.4183% / 4.1752%. 128-blocks at z = 0.515 gives 1.845032 bpw, cap −5.0824% / −4.8269%; at z = 0.60 gives 1.760029 bpw, cap −1.4032% / −1.3301%.

**Single-number caps (primary layout):**
- **Cap #19 at z = 0.515 on the safe #10a stack: at most 3.3641% improvement at 2K / 3.1807% at 4K because BITCOS stores the decoder ternary weights at 1.658887 bpw (234,447,764.6214 B) instead of the exact EXP-010 244,393,088 B, saving 9,945,323.3786 B/tok, and those weights are 79.9767% of the 2K and 75.7526% of the 4K stack.**
- **Cap #19 at z = 0.515 on the safe #10b stack: at most 3.6351% at 2K / 3.4535% at 4K because BITCOS at 1.658534 bpw saves 11,778,538.4843 B/tok of 289,653,888 B.**
- **Cap #19 at z = 0.515 on the fallback #10a stack: at most 1.5518% at 2K / 1.4956% at 4K because the ternary set is only 37.6056% / 36.2646% of the fallback stack.**
- At z = 0.60 (deadzone-tuned, quality risk): safe #10a 7.7422% / 7.3035%, safe #10b 8.3995% / 7.9616%, fallback 3.4952% / 3.3664%.

### C3.3 Break-even zero density z

Solved by bisection on the exact layout model (60 iterations). z_0 = density where BITCOS bytes equal EXP-010 bytes. z_5% = density where saved = B_stack / 21 (the saving that gives exactly a 5% cap).

| Stack | Block | z_0 vs exact EXP-010 | z_0 vs ledger | z_5% 2K, exact | z_5% 4K, exact | z_5% 2K, ledger | z_5% 4K, ledger |
|---|---|---|---|---|---|---|---|
| Safe #10a | 256 | **0.444629** | 0.434084 | **0.547588** | **0.553329** | 0.537048 | 0.542789 |
| Safe #10b | 256 | **0.444698** | 0.435802 | **0.540140** | **0.544981** | 0.531244 | 0.536089 |
| Fallback #10a | 256 | **0.444754** | 0.433665 | **0.663653** | **0.671753** | 0.652571 | 0.660660 |
| Safe #10a | 128 | **0.505756** | 0.495217 | **0.608723** | **0.614460** | 0.598175 | 0.603920 |
| Safe #10b | 128 | **0.506040** | 0.497149 | **0.601483** | **0.606328** | 0.592588 | 0.597430 |
| Fallback #10a | 128 | **0.506098** | 0.495013 | **0.725004** | **0.733090** | 0.713913 | 0.722013 |

No-padding sensitivity (sign stream not padded, primary 256-block otherwise): z_0 exact 0.436348 (safe #10a), 0.436528 (safe #10b), 0.436652 (fallback); z_5% exact safe #10a 0.539310 / 0.545051, safe #10b 0.531970 / 0.536813, fallback 0.655555 / 0.663649. Even with zero alignment padding, z = 0.515 stays below every 5% threshold.

**Gate check.** The cited measured ternary zero density is "up to 51.5%" across 29 ternary LLMs, and no DS-V2-Lite zero density has been measured in this workspace (PENDING_M1). At z = 0.515 the primary layout gives 3.3641% / 3.1807% (safe #10a), 3.6351% / 3.4535% (safe #10b) and 1.5518% / 1.4956% (fallback), all below 5%. The 5% gate is reached only at z ≥ 0.553329 (safe #10a, 4K), z ≥ 0.544981 (safe #10b, 4K) and z ≥ 0.671753 (fallback, 4K) on the primary layout. On the ledger-relative sensitivity the safe #10a 4K threshold is 0.542789, still above 0.515.

### C3.4 Apple7 M1 ALU / register / SIMDgroup comparison vs #13 + #14

**Arithmetic intensity.** GEMV does 2 FLOPs per weight. EXP-010 decoder ternary at 1.7292569 bpw has AI = 9.2525 FLOPs/byte. BITCOS 256-block AI counting all weights: 9.2814 (z = 0.45), 9.6450 (z = 0.515), 9.8529 (z = 0.55), 10.1659 (z = 0.60) FLOPs/byte; counting only executed nonzero FMAs: 5.1047, 4.6778, 4.4338, 4.0664 FLOPs/byte. All are far below the 76.19 FP16 and 38.10 FP32 ridges, so ternary GEMV stays memory-bound and **skipping the z fraction of FMAs saves no memory traffic and no time on the bandwidth roof**. Zero-skipping is a FLOPs-only effect.

**Instruction model per weight (decode GEMV, batch 1):**

| Kernel | Integer ops per weight | Memory access | SIMDgroup behaviour | TG memory |
|---|---|---|---|---|
| #13 + #14 EXP-010, (b × 171) >> 9 | ≈ 4.2 (21 ops per 5-trit byte) | one contiguous base-3 byte stream, fixed stride per row | uniform; every lane decodes 5 trits; zero SIMDgroup divergence; no indirect loads | 0 B |
| #19 BITCOS, set-bit iteration | (3 + 5 × 32 × (1 − z)) / 32 per 32-bit bitmap word: 2.8438 (z = 0.45), **2.5187 (z = 0.515)**, 2.3438 (z = 0.55), 2.0938 (z = 0.60) | dense bitmap stream (coalesced) + compacted sign stream read through a per-block sign offset (indirect, block-dependent start) + 16-bit offset index per block | lanes that own different blocks or rows iterate different popcounts, so the set-bit loop diverges unless one SIMDgroup cooperates on one row and uses a prefix popcount across lanes | 0 B if offsets stay in registers |
| #19 BITCOS, dense per-position | 2 + 4 × (1 − z): 4.2000 (z = 0.45), **3.9400 (z = 0.515)**, 3.8000 (z = 0.55), 3.6000 (z = 0.60) | same as above | uniform loop over positions, predication on bitmap bit | 0 B |

Reading:
- **ALU:** set-bit iteration can use fewer integer ops per weight than multiply-shift (2.5187 vs 4.2 at z = 0.515), and the dense form is about equal (3.9400 vs 4.2). This is a model count, not an M1 measurement (PENDING_M1). The saving is in integer decode only; the kernel is on the memory roof, so fewer integer ops help only if EXP-010 decode is what keeps the current ternary kernel below the 67.0% measured baseline efficiency.
- **Access pattern:** BITCOS adds a third stream (block offsets) and an indirect sign-stream start per block. EXP-010 and #13 + #14 read one fixed-stride stream. Indirect, variable-length sign reads are the main efficiency risk for BITCOS.
- **Registers:** BITCOS keeps bitmap word, sign word, sign offset, running nonzero count and scale live per lane, comparable to #13's register set; no TG memory is required in either kernel.
- **Efficiency-lever verdict:** #19 is **not** a better efficiency lever than #13 + #14. It can at best match #13 + #14's role of recovering custom-kernel efficiency toward the 67.0% measured baseline, with extra indirect-access risk, while #13 + #14 keeps the existing byte layout.
- **Byte-lever interaction:** as a byte lever #19 is compatible with #13-style register accumulation, but the decode path changes, so #19 replaces #14 rather than adding to it.

**Efficiency tolerance.** Speed ratio = (η_new / η_old) × B_old / B_new. The BITCOS kernel may lose at most this fraction of achieved efficiency before its byte gain is erased (1 − B_new / B_stack):

| Stack | z (256-block) | 2K max efficiency loss | 4K max efficiency loss |
|---|---|---|---|
| Safe #10a | 0.515 | 3.2546% | 3.0827% |
| Safe #10a | 0.60 | 7.1859% | 6.8064% |
| Safe #10b | 0.515 | 3.5076% | 3.3382% |
| Fallback #10a | 0.515 | 1.5281% | 1.4736% |

At z = 0.515 on safe #10a at 4K, an indirect-access penalty above 3.0827% of achieved bandwidth turns #19 into a net loss.

### C3.5 tok/s projections (PROJECTED, PENDING_M1)

tok/s = tier bandwidth / bytes per token (byte bound, assumes the #19 kernel reaches the same efficiency as the reference stack). Tiers: 100% spec ceiling 68.25 GB/s; 67.0% measured baseline efficiency 45.7275 GB/s; 54.0% (36.8550 GB/s) and 43.6% (29.7570 GB/s) custom-kernel efficiency sensitivity bands (PENDING_M1). Primary 256-block layout, exact per-tensor EXP-010 reference.

**2K projections (PROJECTED, PENDING_M1):**

| Configuration | Bytes/token | 100% spec ceiling | 67.0% measured baseline | 54.0% sensitivity band | 43.6% sensitivity band |
|---|---|---|---|---|---|
| Safe #10a reference | 305,580,530.4832 | 223.3454 | 149.6414 | 120.6065 | 97.3786 |
| Safe #10a + #19, z = 0.45 | 304,821,602.2174 | 223.9015 | 150.0140 | 120.9068 | 97.6210 |
| Safe #10a + #19, z = 0.515 | 295,635,207.1046 | 230.8588 | 154.6754 | 124.6638 | 100.6545 |
| Safe #10a + #19, z = 0.55 | 290,688,137.8023 | 234.7877 | 157.3078 | 126.7854 | 102.3674 |
| Safe #10a + #19, z = 0.60 | 283,621,867.8010 | 240.6373 | 161.2270 | 129.9441 | 104.9179 |
| Safe #10b reference | 335,800,818.4832 | 203.2455 | 136.1745 | 109.7526 | 88.6150 |
| Safe #10b + #19, z = 0.515 | 324,022,279.9989 | 210.6337 | 141.1246 | 113.7422 | 91.8363 |
| Safe #10b + #19, z = 0.60 | 309,780,711.8979 | 220.3171 | 147.6125 | 118.9713 | 96.0583 |
| Fallback #10a reference | 460,786,267.3408 | 148.1164 | 99.2380 | 79.9829 | 64.5787 |
| Fallback #10a + #19, z = 0.515 | 453,745,112.7781 | 150.4148 | 100.7779 | 81.2240 | 65.5809 |
| Fallback #10a + #19, z = 0.60 | 445,224,682.6394 | 153.2934 | 102.7066 | 82.7784 | 66.8359 |

**4K projections (PROJECTED, PENDING_M1):**

| Configuration | Bytes/token | 100% spec ceiling | 67.0% measured baseline | 54.0% sensitivity band | 43.6% sensitivity band |
|---|---|---|---|---|---|
| Safe #10a reference | 322,619,890.4832 | 211.5493 | 141.7380 | 114.2366 | 92.2355 |
| Safe #10a + #19, z = 0.45 | 321,860,962.2174 | 212.0481 | 142.0722 | 114.5060 | 92.4530 |
| Safe #10a + #19, z = 0.515 | 312,674,567.1046 | 218.2781 | 146.2463 | 117.8702 | 95.1692 |
| Safe #10a + #19, z = 0.55 | 307,727,497.8023 | 221.7871 | 148.5974 | 119.7651 | 96.6992 |
| Safe #10a + #19, z = 0.60 | 300,661,227.8010 | 226.9997 | 152.0898 | 122.5798 | 98.9719 |
| Safe #10b reference | 352,840,178.4832 | 193.4304 | 129.5983 | 104.4524 | 84.3356 |
| Safe #10b + #19, z = 0.515 | 341,061,639.9989 | 200.1105 | 134.0740 | 108.0596 | 87.2482 |
| Safe #10b + #19, z = 0.60 | 326,820,071.8979 | 208.8305 | 139.9164 | 112.7685 | 91.0501 |
| Fallback #10a reference | 477,825,627.3408 | 142.8345 | 95.6991 | 77.1306 | 62.2759 |
| Fallback #10a + #19, z = 0.515 | 470,784,472.7781 | 144.9708 | 97.1304 | 78.2842 | 63.2073 |
| Fallback #10a + #19, z = 0.60 | 462,264,042.6394 | 147.6429 | 98.9207 | 79.7272 | 64.3723 |

At z = 0.515, safe #10a + #19 projects 146.2463 tok/s at 4K at 67.0% measured baseline efficiency, versus 141.7380 tok/s for the reference, a byte-bound gain of 3.1807%. (PROJECTED, PENDING_M1)

### C3.6 Verdict and pinned assumptions

**Verdict #19 (BITCOS): KILL as a byte lever at the realistic ternary zero density z = 0.515**, on all three stacks and at both contexts (safe #10a 3.3641% / 3.1807%; safe #10b 3.6351% / 3.4535%; fallback 1.5518% / 1.4956%). **Conditional SURVIVE only if the DS checkpoint's ternary zero density is measured at or above z = 0.553329 (safe #10a, 4K) or 0.544981 (safe #10b, 4K)**; at z = 0.55 safe #10a is 5.1232% at 2K but 4.8395% at 4K, and safe #10b clears both (5.5454% / 5.2635%). At z = 0.60 safe #10a reaches 7.7422% / 7.3035% and safe #10b 8.3995% / 7.9616%, but only with deadzone tuning, which changes the ternary values and needs an AL-4 quality gate; the fallback stays below 5% even at z = 0.60. The 128-weight-block variant is KILL at every listed z. **As an efficiency lever, #19 does not displace #13 + #14**: its integer decode count is comparable or lower, but it adds indirect sign-stream access and possible SIMDgroup divergence, and zero-skipping saves FLOPs only on a memory-bound GEMV.

Quality note: at the checkpoint's native z, BITCOS is a lossless re-encoding of the same ternary values, so quality equals EXP-010. Any z raised by deadzone tuning is a quality change (PENDING_M1, AL-4).

| Item | Pinned value |
|---|---|
| Primary BITCOS layout | 256-weight blocks, 16-bit block sign offset, FP16 scale per 160 weights, row-level 32-bit sign-stream alignment, byte-aligned bitmap |
| Side-by-side variant | 128-weight blocks, 16-bit block sign offset |
| Primary EXP-010 reference | exact per-tensor stored bytes: 244,393,088 (safe decoder), 289,653,888 (safe decoder + #10b head), 173,281,408 (fallback decoder) |
| Ledger sensitivity | 1.7398 bpw: 245,883,122.4832 / 291,143,922.4832 / 174,392,875.4176 B |
| Safe #10a stack | 305,580,530.4832 B (2K) / 322,619,890.4832 B (4K) |
| Safe #10b stack | 335,800,818.4832 B (2K) / 352,840,178.4832 B (4K) |
| Fallback #10a stack | 460,786,267.3408 B (2K) / 477,825,627.3408 B (4K) |
| Survival gate | ≥ 5.0% byte-bound cap |
| Ridges | FP16 76.19, FP32 38.10 FLOPs/byte at 68.25 GB/s |

GATE A1-C3: BOUNDS DERIVED — Cycle 3 addendum appended for Candidate #19 (BITCOS) with single-number 2K/4K caps on the Cycle 1 safe #10a stack (305,580,530.4832 / 322,619,890.4832 B), safe #10b stack (335,800,818.4832 / 352,840,178.4832 B) and fallback #10a stack (460,786,267.3408 / 477,825,627.3408 B), using exact per-tensor EXP-010 reference bytes and the primary 256-weight-block layout with 16-bit sign offsets and row-level 32-bit sign padding; at z = 0.515 caps are 3.3641% / 3.1807% (safe #10a), 3.6351% / 3.4535% (safe #10b) and 1.5518% / 1.4956% (fallback), all below 5%, so #19 KILL as a byte lever at z = 0.515; conditional SURVIVE only if measured z ≥ 0.553329 (safe #10a, 4K) or 0.544981 (safe #10b, 4K); at z = 0.60 caps are 7.7422% / 7.3035%, 8.3995% / 7.9616% and 3.4952% / 3.3664%; 0.0% break-even z = 0.444629 / 0.444698 / 0.444754 (256-block) and 0.505756 / 0.506040 / 0.506098 (128-block); 128-block variant KILL at every listed z; #19 does not displace #13 + #14 as an efficiency lever (zero-skipping is FLOPs-only at AI 9.6450 FLOPs/byte vs the 76.19 FP16 ridge); no prototype code written; awaiting Algorithm Chief (AL-0) ruling.

---

## Cycle 3b Addendum (`GATE A1-C3b`) — Candidate #20 (MoE SwiGLU Activation Sparsity: #20a TEAL & #20b Prox) and Candidate #21 (XOR-Trellis 2.25 bpw Curvature-Aware Quantization)

**Author:** First-Principles Deriver (AL-1) · **Date:** 2026-12-23 (America/Detroit) · **Primary target:** DeepSeek-V2-Lite-Chat-4bit-mlx (DS) · **Secondary reference:** Qwen3-8B-4bit · **Sources:** `arXiv:2408.14690` (TEAL), `arXiv:2607.27591v1` (Prox), `arXiv:2610.00432` (XOR-Trellis, Arm Inc.), as logged in `discovery-log.md` Cycle 3 sweep and `portfolio.md` rows 20 and 21.
**Rule compliance:** no prototype code written; no script files saved. All caps, break-evens, efficiency tolerances and 3-tier projections are exact single numbers (no ranges). Lines 1 to 1,236 of this file (132,187 B above this addendum) are byte-identical and unchanged. Every tok/s projection is `PROJECTED, PENDING_M1`.

### C3b.0 Cycle 3b summary (single-number byte caps and verdicts)

Cap = B_ref / (B_ref − saved) − 1 at unchanged achieved bandwidth. Survival gate = ≥ 5.0% byte-bound cap. Reference stacks (verified in §C1.1 / §C2.1): **Cycle 1 Safe Stack** (`#9 + #1 + #5 + #8 + #10a + #11 Q4_G64`) = **305,580,530.4832 B (305.5805 MB) at 2K / 322,619,890.4832 B (322.6199 MB) at 4K**; **Cycle 1 Fallback Stack** (portfolio Q4-shared cushion) = **460,786,267.3408 B (460.7863 MB) at 2K / 477,825,627.3408 B (477.8256 MB) at 4K**; skip-consistent Fallback (19 active MoE layers) = **419,000,107.4176 B (419.0001 MB) at 2K / 436,039,467.4176 B (436.0395 MB) at 4K**; **Qwen3-8B-4bit** = **4,559,663,360 B (2K) / 4,861,653,248 B (4K)**.

| Candidate | Target & operating point | Class | Bottleneck | Byte cap 2K | Byte cap 4K | Break-even for ≥ 5% (4K) | Verdict |
|---|---|---|---|---|---|---|---|
| **#20a** TEAL dual input-channel | DS Safe, routed + shared (178.7256 MB), s = 0.40 | BOTH | bytes/token (MoE FFN) | **30.5396%** | **28.4675%** | s ≥ **0.085958** (8.5958%) | **SURVIVE** (highest-priority Cycle 3 byte lever; zero extra weights; verify M1 cache-line efficiency & ternary noise at AL-3/AL-4) |
| **#20a** TEAL dual input-channel | DS Safe, routed-only (107.2354 MB), s = 0.40 | BOTH | bytes/token (MoE FFN) | **16.3290%** | **15.3344%** | s ≥ **0.143263** (14.3263%) | **SURVIVE** (safe quality hedge if shared experts cannot be sparsified; clears 5% even at s = 0.30: 11.7664% / 11.0762%) |
| **#20a** TEAL (CL-adjusted) | DS Safe, R+S / R-only at s = 0.40 (unaligned 128 B lines) | BOTH | bytes/token (realizable CL) | **21.9742% / 12.1193%** | **20.5748% / 11.4062%** | s ≥ **0.130484 / 0.206621** | **SURVIVE** (still > 20% R+S and > 11% R-only even after exact 128 B cache-line straddling overfetch) |
| **#20a** TEAL dense reference | Qwen3-8B-4bit FFN (3,057.6476 MB), s = 0.40 | BOTH | bytes/token (dense FFN) | **36.6558%** | **33.6135%** | s ≥ **0.075714** (7.5714%) | **SURVIVE** (zero-straddle 6,912 B / 2,304 B rows; 0.0 pp loss cited at s = 0.40) |
| **#20b** Prox two-stage salience | DS Safe, R+S, self-proxy s_1 = 0.75 (reuse), s_2 = 0.50 | BOTH | bytes/token (MoE FFN) | **32.2221%** | **30.0096%** | s_2 ≥ **0.103149** (10.3149%) | **SURVIVE (secondary to #20a)**; 16.6667% × s_2 Stage 1 proxy waste makes #20b lose to #20a at matched sparsity, and [64×64] tiling adds layout complexity; justified only if #20a fails quality at s = 0.40 and #20b unlocks s_2 ≥ 0.50 |
| **#21** XOR-Trellis 2.25 bpw | Fallback (portfolio), Q4 shared experts (19 active layers) | BOTH | bytes/token (Q4 fallback) | **25.1010%** | **23.9912%** | clears 5% (recovers 81.5158% of 19-layer Q4 penalty) | **SURVIVE (Fallback Hedge)**; halves Q4_G64 shared experts (184.9098 → 92.4549 MB) with zero LUT and zero RHT; **KILL on Safe Stack** (−19.4094% / −18.5747% vs #1 ternary) |
| **#21** XOR-Trellis 2.25 bpw | Fallback (portfolio), Q4 shared + Q4 kv_b | BOTH | bytes/token (Q4 fallback) | **29.2402%** | **27.9065%** | clears 5% (+11.7965 MB from kv_b) | **SURVIVE (Fallback Hedge)**; skip-consistent Fallback cap is **33.1221% (2K) / 31.4211% (4K)** |
| **#21** XOR-Trellis 2.25 bpw | Q4 kv_b only (20 active layers, 23.5930 MB) | BOTH | bytes/token (kv_b) | **2.6273%** (Fall) / **4.0154%** (Safe) | **2.5313%** (Fall) / **3.7952%** (Safe) | < 5% standalone on both stacks | **KILL as standalone kv_b lever** (bundle with shared experts only on Fallback Stack) |

---

### C3b.1 Candidate #20 — Training-Free MoE SwiGLU Activation Sparsity (`#20a` TEAL & `#20b` Prox)

#### Exact MoE FFN byte pool and per-tensor reconciliation

Under `#8` lightweight layer skip (7 of 27 layers skipped; layer 0 dense MLP; layers 8..26 = **19 active MoE layers**) and `#5` adaptive top-K (`K_avg = 3` routed experts per MoE layer + 2 shared experts per MoE layer), each expert has `W_gate` (`[1408, 2048]`), `W_up` (`[1408, 2048]`), and `W_down` (`[2048, 1408]`) = `3 × 2,048 × 1,408 = 8,650,752` params.

- **Active expert evaluations per token:** 19 layers × 2 shared = **38 shared expert-evals** (`328,728,576` params); 19 layers × 3 routed = **57 routed expert-evals** (`493,092,864` params); total = **95 expert-evals** (`821,821,440` params).
- **Ledger pool (`1.7398 bpw`, matching §C1.1 / §C2.1 and `discovery-log.md`):**
  - Shared experts (19 active layers): **71,490,247.0656 B** (71.4902 MB) = 23.3949% (2K) / 22.1593% (4K) of Cycle 1 Safe Stack.
  - Routed experts (19 active layers, `K_avg = 3`): **107,235,370.5984 B** (107.2354 MB) = 35.0923% (2K) / 33.2389% (4K) of Cycle 1 Safe Stack.
  - Combined MoE FFN pool (routed + shared): **178,725,617.6640 B** (178.7256 MB) = **58.4872% (2K) / 55.3982% (4K)** of Cycle 1 Safe Stack.
  - Dense MLP layer 0 (`3 × 2,048 × 10,944 = 67,239,936` params): **14,623,005.0816 B** (14.6230 MB) = 4.7853% (2K) / 4.5326% (4K). Excluded from the 178.7256 MB MoE pool per `discovery-log.md`; shown below as an optional `+Dense0` sensitivity (193.3486 MB total FFN pool).
- **Exact per-tensor EXP-010 reconciliation (standard row-major vs `#20a` transposed):**
  - EXP-010 packs 5 trits/byte + 1 FP16 scale (2 B) per 160 weights = **34 B per 160-weight block**, padding each row's inner dimension `K` to `ceil(K / 160) × 160`.
  - **Standard row-major:** `W_gate` / `W_up` (`K = 2,048` → 13 blocks = **442 B/row**, 622,336 B/matrix); `W_down` (`K = 1,408` → 9 blocks = **306 B/row**, 626,688 B/matrix). One expert = `2 × 622,336 + 626,688` = **1,871,360 B** (`1.7305871 bpw`). Total across 95 expert-evals = **177,779,200 B** (106,667,520 B routed + 71,111,680 B shared).
  - **`#20a` transposed layout** (`W_gate` / `W_up` as `[2048, 1408]`, `W_down` as `[1408, 2048]`): `W_gate` / `W_up` rows have `K = 1,408` → 9 blocks = **306 B/row** (626,688 B/matrix); `W_down` rows have `K = 2,048` → 13 blocks = **442 B/row** (622,336 B/matrix). One expert = `2 × 626,688 + 622,336` = **1,875,712 B** (`1.7346117 bpw`). Total across 95 expert-evals = **178,192,640 B** (106,915,584 B routed + 71,277,056 B shared). Storing shared experts as fused `[2048, 2816]` uses `ceil(2816/160) = 18` blocks = `612 B/row` = exact `2 × 306 B`, so fusing the two shared experts changes stored bytes by 0 B.
  - **Discrepancy flagged vs `discovery-log.md`:** `discovery-log.md` quotes `282 B/row` (`2.2 × 128 B`) for `W_gate`/`W_up` and `410 B/row` (`3.2 × 128 B`) for `W_down`. Those are **payload-only** byte widths at `1.60 bpw` (`ceil(1408 × 1.6 / 8) = 282 B`, `ceil(2048 × 1.6 / 8) = 410 B`), omitting FP16 scales (18 B / 26 B per row) and 160-weight block padding (6 B / 6.4 B per row). Under exact EXP-010, contiguous rows are **306 B** (`2.3906 × 128 B`) and **442 B** (`3.4531 × 128 B`), and transposing adds **+4,352 B per expert** (**+413,440 B** routed+shared, **+248,064 B** routed-only) because two matrices move from `K = 2,048` to the higher-padding `K = 1,408` while one moves the reverse way.

#### `#20a` (TEAL dual input-channel sparsity) exact 2K/4K byte caps and 3-tier projections (`PROJECTED, PENDING_M1`)

In `#20a`, thresholding input `|x_j| >= tau_x` skips fraction `s` of transposed `W_gate` and `W_up` rows, and thresholding `|s_i| = |SiLU(g_i) * u_i| >= tau_s` skips fraction `s` of transposed `W_down` rows. Only one transposed copy of each matrix is stored (**0 B extra storage, 0 B proxy overhead**). Primary table uses the ledger MoE pool (`178,725,617.6640 B` R+S / `107,235,370.5984 B` R-only) for exact continuity with Cycle 1/2 stacks; exact per-tensor EXP-010 sensitivity (charging the `+4,352 B/expert` transpose delta) follows immediately.

| Pool & sparsity `s` | Bytes saved (B) | B_new 2K / 4K (MB) | Cap 2K | Cap 4K | Max eff. loss tol. 2K / 4K | 4K tok/s (100% / 67.0% / 54.0% / 43.6%, `PROJECTED, PENDING_M1`) | 2K tok/s (100% / 67.0% / 54.0% / 43.6%, `PROJECTED, PENDING_M1`) |
|---|---|---|---|---|---|---|---|
| DS Safe baseline (ref) | 0 | 305.5805 / 322.6199 | 0.0000% | 0.0000% | 0.0000% / 0.0000% | 211.5493 / 141.7380 / 114.2366 / 92.2355 | 223.3454 / 149.6414 / 120.6065 / 97.3786 |
| DS R+S, `s = 0.30` | 53,617,685.2992 | 251.9628 / 269.0022 | **21.2800%** | **19.9321%** | 17.5462% / 16.6195% | 253.7154 / 169.9893 / 137.0063 / 110.6199 | 270.8733 / 181.4851 / 146.2716 / 118.1007 |
| DS R+S, `s = 0.40` | 71,490,247.0656 | 234.0903 / 251.1296 | **30.5396%** | **28.4675%** | 23.3949% / 22.1593% | 271.7720 / 182.0872 / 146.7569 / 118.4926 | 291.5542 / 195.3413 / 157.4393 / 127.1176 |
| DS R+S, `s = 0.50` | 89,362,808.8320 | 216.2177 / 233.2571 | **41.3300%** | **38.3109%** | 29.2436% / 27.6991% | 292.5956 / 196.0391 / 158.0016 / 127.5717 | 315.6541 / 211.4882 / 170.4532 / 137.6252 |
| DS R-only, `s = 0.30` | 32,170,611.1795 | 273.4099 / 290.4493 | **11.7664%** | **11.0762%** | 10.5277% / 9.9717% | 234.9808 / 157.4371 / 126.8896 / 102.4516 | 249.6252 / 167.2489 / 134.7976 / 108.8366 |
| DS R-only, `s = 0.40` | 42,894,148.2394 | 262.6864 / 279.7257 | **16.3290%** | **15.3344%** | 14.0369% / 13.2956% | 243.9890 / 163.4726 / 131.7541 / 106.3792 | 259.8155 / 174.0764 / 140.3004 / 113.2796 |
| DS R-only, `s = 0.50` | 53,617,685.2992 | 251.9628 / 269.0022 | **21.2800%** | **19.9321%** | 17.5462% / 16.6195% | 253.7154 / 169.9893 / 137.0063 / 110.6199 | 270.8733 / 181.4851 / 146.2716 / 118.1007 |
| DS R+S+Dense0, `s = 0.40` | 77,339,449.0982 | 228.2411 / 245.2804 | **33.8850%** | **31.5310%** | 25.3090% / 23.9723% | 278.2529 / 186.4295 / 150.2566 / 121.3183 | 299.0259 / 200.3474 / 161.4740 / 130.3753 |
| Qwen3-8B baseline (ref) | 0 | 4,559.6634 / 4,861.6532 | 0.0000% | 0.0000% | 0.0000% / 0.0000% | 14.0384 / 9.4058 / 7.5808 / 6.1208 | 14.9682 / 10.0287 / 8.0828 / 6.5261 |
| Qwen3-8B FFN, `s = 0.30` | 917,294,284.8000 | 3,642.3691 / 3,944.3590 | **25.1840%** | **23.2559%** | 20.1176% / 18.8679% | 17.3032 / 11.5931 / 9.3437 / 7.5442 | 18.7378 / 12.5543 / 10.1184 / 8.1697 |
| Qwen3-8B FFN, `s = 0.40` | 1,223,059,046.4000 | 3,336.6043 / 3,638.5942 | **36.6558%** | **33.6135%** | 26.8235% / 25.1573% | 18.7572 / 12.5674 / 10.1289 / 8.1782 | 20.4549 / 13.7048 / 11.0457 / 8.9183 |
| Qwen3-8B FFN, `s = 0.50` | 1,528,823,808.0000 | 3,030.8396 / 3,332.8294 | **50.4423%** | **45.8716%** | 33.5293% / 31.4466% | 20.4781 / 13.7203 / 11.0582 / 8.9284 | 22.5185 / 15.0874 / 12.1600 / 9.8181 |

- **Exact per-tensor EXP-010 sensitivity (charging `+4,352 B/expert` transpose delta against exact row-major `177,779,200 B` / `106,667,520 B`):**
  - DS R+S: `s = 0.30` saves 53,044,352 B (**21.0047% / 19.6770%**); `s = 0.40` saves 70,863,616 B (**30.1911% / 28.1477%**); `s = 0.50` saves 88,682,880 B (**40.8870% / 37.9089%**).
  - DS R-only: `s = 0.30` saves 31,826,611.2 B (**11.6260% / 10.9448%**); `s = 0.40` saves 42,518,169.6 B (**16.1628% / 15.1795%**); `s = 0.50` saves 53,209,728 B (**21.0839% / 19.7505%**).
- **Exact break-even sparsity `s_5%` for the ≥ 5% survival gate (`saved = B_ref / 21`):**
  - DS Safe R+S (ledger): **0.081418 (8.1418%) at 2K / 0.085958 (8.5958%) at 4K** (exact per-tensor: 8.3982% / 8.8535%).
  - DS Safe R-only (ledger): **0.135696 (13.5696%) at 2K / 0.143263 (14.3263%) at 4K** (exact per-tensor: 13.8422% / 14.6012%).
  - DS Safe R+S+Dense0 (ledger): **0.075260 (7.5260%) at 2K / 0.079457 (7.9457%) at 4K**.
  - Qwen3-8B-4bit FFN: **0.071011 (7.1011%) at 2K / 0.075714 (7.5714%) at 4K**.
- **Single-number cap confirmation:** `discovery-log.md` estimates (+28.47% R+S at `s = 0.40`, +15.34% R-only at `s = 0.40`, +11.08% R-only at `s = 0.30`) match our exact ledger caps (**28.4675%**, **15.3344%**, **11.0762%**) to within rounding.

#### `#20b` (Prox two-stage salience) proxy-weight byte overhead and net caps (`PROJECTED, PENDING_M1`)

Unlike `#20a`, `#20b` uses Stage 1 to estimate intermediate salience `s_tilde = SiLU(W_gate x) * (W_up x)` across all `1,408` intermediate channels, then runs Stage 2 on only the surviving `(1 − s_2)` channels across `W_gate`, `W_up`, and `W_down`. This introduces unavoidable **Stage 1 proxy byte overhead**:

1. **Primary model — Self-proxy (`s_1 = 0.75` input sparsity in Stage 1) with Stage 1 partial-sum reuse:** Stage 1 reads `(1 − s_1) = 0.25` of `W_gate` and `W_up` across all `1,408` intermediate channels. Stage 2 reads the remaining `s_1 = 0.75` of `W_gate` and `W_up` only for the surviving `(1 − s_2)` channels, plus `(1 − s_2)` of `W_down`. Total fraction read for `W_gate` and `W_up` is `(1 − s_1) + s_1(1 − s_2) = 1 − s_1 s_2`; for `W_down` it is `1 − s_2`. Across all three equal-sized matrices, net byte fraction read = `[2(1 − s_1 s_2) + (1 − s_2)] / 3 = 1 − ((2 s_1 + 1) / 3) s_2`. At `s_1 = 0.75`, net saving = **(5/6) × s_2 = 0.833333 × s_2** of the FFN pool, and wasted Stage 1 proxy traffic (on the pruned `s_2` channels) = **(1/6) × s_2 = 16.6667% × s_2** of the FFN pool.
2. **Sensitivity A — Self-proxy (`s_1 = 0.75`) without partial-sum reuse** (Stage 2 re-reads surviving `(1 − s_2)` columns from scratch): wasted proxy traffic is a flat `(2/3)(1 − s_1) = 16.6667%` of the FFN pool (**29.7876 MB/tok** R+S, **17.8726 MB/tok** R-only), giving net saving `(s_2 − 1/6)` of the FFN pool.
3. **Sensitivity B — Compact low-rank Q4_G64 proxy (`r_p = 64` for `W_gate` + `W_up`):** Factorized `(U_p [2048, 64], V_p [64, 1408])` for both matrices = `2 × (2048 + 1408) × 64 = 442,368` params = **248,832 B/expert** (13.2971% of one ternary expert). Per-token proxy overhead = **23,639,040 B (23.6390 MB)** R+S / **14,183,424 B (14.1834 MB)** R-only, plus **426,995,712 B (426.9957 MB)** of extra stored RAM across all 26 layers × 66 experts.
4. **`[64×64]` tiled EXP-010 storage penalty (`#20b` layout tension):** Stage 1 needs row-wise access over `j` while Stage 2 needs column-wise access over `i`. Tiling into `[64×64]` blocks gives `ceil(64 / 5) = 13 B` payload per 64-weight tile-row (`832 B` payload = `6.5` cache lines; `1.6250 bpw`). Adding 1 FP16 scale per 128 weights yields **896 B/tile** (7.0 exact cache lines, `1.7500 bpw`, **+1.1218%** storage overhead vs exact RM); 1 FP16 scale per 64 weights yields **960 B/tile** (7.5 cache lines, `1.8750 bpw`, **+8.3447%** overhead). Worse, skipping individual coordinates `x_j` inside a 64-row tile either forces 64-channel block sparsity or forfeits `s_1` savings.

| `#20b` Pool & `s_2` (primary: self-proxy `s_1 = 0.75`, reuse) | Stage 1 proxy waste (B) | Net saved (B) | Cap 2K | Cap 4K | No-reuse cap 2K / 4K | Q4 `r_p = 64` cap 2K / 4K | 4K tok/s (100% / 67.0% / 54.0% / 43.6%, `PROJECTED, PENDING_M1`) | 2K tok/s (100% / 67.0% / 54.0% / 43.6%, `PROJECTED, PENDING_M1`) |
|---|---|---|---|---|---|---|---|---|
| DS R+S, `s_2 = 0.30` | 8,936,280.8832 | 44,681,404.4160 | **17.1259%** | **16.0760%** | 8.4579% / 7.9755% | 10.8775% / 10.2442% | 245.5579 / 164.5238 / 132.6013 / 107.0633 | 261.5954 / 175.2689 / 141.2615 / 114.0556 |
| DS R+S, `s_2 = 0.40` | 11,915,041.1776 | 59,575,205.8880 | **24.2170%** | **22.6483%** | 15.8038% / 14.8452% | 18.5665% / 17.4151% | 259.4616 / 173.8393 / 140.1093 / 113.1253 | 277.4330 / 185.8801 / 149.8138 / 120.9608 |
| DS R+S, `s_2 = 0.50` | 14,893,801.4720 | 74,469,007.3600 | **32.2221%** | **30.0096%** | 24.2170% / 22.6483% | 27.4013% / 25.5838% | 275.0343 / 184.2730 / 148.5185 / 119.9149 | 295.3120 / 197.8590 / 159.4685 / 128.7560 |
| DS R+S, `s_2 = 0.60` | 17,872,561.7664 | 89,362,808.8320 | **41.3300%** | **38.3109%** | 33.9486% / 31.5891% | 37.6587% / 34.9741% | 292.5956 / 196.0391 / 158.0016 / 127.5717 | 315.6541 / 211.4882 / 170.4532 / 137.6252 |
| DS R-only, `s_2 = 0.30` | 5,361,768.5299 | 26,808,842.6496 | **9.6168%** | **9.0628%** | 4.9087% / 4.6374% | 6.2544% / 5.9045% | 230.7216 / 154.5835 / 124.5897 / 100.5946 | 244.8240 / 164.0321 / 132.2050 / 106.7433 |
| DS R-only, `s_2 = 0.40` | 7,149,024.7066 | 35,745,123.5328 | **13.2470%** | **12.4602%** | 8.9185% / 8.4078% | 10.3698% / 9.7686% | 237.9087 / 159.3988 / 128.4707 / 103.7282 | 252.9320 / 169.4644 / 136.5833 / 110.2783 |
| DS R-only, `s_2 = 0.50` | 8,936,280.8832 | 44,681,404.4160 | **17.1259%** | **16.0760%** | 13.2470% / 12.4602% | 14.8168% / 13.9252% | 245.5579 / 164.5238 / 132.6013 / 107.0633 | 261.5954 / 175.2689 / 141.2615 / 114.0556 |
| DS R-only, `s_2 = 0.60` | 10,723,537.0598 | 53,617,685.2992 | **21.2800%** | **19.9321%** | 17.9338% / 16.8273% | 19.6372% / 18.4091% | 253.7154 / 169.9893 / 137.0063 / 110.6199 | 270.8733 / 181.4851 / 146.2716 / 118.1007 |

- **Exact `#20b` break-even `s_2` for ≥ 5% (including proxy overhead):**
  - Primary (`s_1 = 0.75` reuse): R+S **9.7701% (2K) / 10.3149% (4K)**; R-only **16.2836% (2K) / 17.1915% (4K)**.
  - No-reuse (`s_1 = 0.75`): R+S **24.8085% (2K) / 25.2624% (4K)**; R-only **30.2363% (2K) / 30.9930% (4K)** (fails 5% at `s_2 = 0.30`).
  - Low-rank Q4 `r_p = 64` proxy: R+S **21.3682% (2K) / 21.8222% (4K)**; R-only **26.7961% (2K) / 27.5527% (4K)**.
- **Head-to-head (`#20b` vs `#20a`, byte-cap, `PROJECTED`):** Because `(5/6) × 0.50 = 0.4167`, `#20b` at `s_2 = 0.50` (+30.0096% at 4K R+S) beats `#20a` at `s = 0.40` (+28.4675%) by only 1.5421 percentage points while requiring two-stage dispatch and `[64×64]` tiled layout. At matched sparsity `s = 0.40`, `#20a` beats `#20b` by 5.8192 percentage points (28.4675% vs 22.6483%). Therefore `#20a` is the clear primary path; `#20b` is justified only if AL-4 shows `#20a` loses quality at `s = 0.40` while `#20b` holds quality at `s_2 = 0.50` or `0.60`.

#### Apple7 Metal cache-line, coalescing, and TG-accumulator roofline (`#20a` & `#20b`)

- **Arithmetic intensity:** Transposed EXP-010 ternary (`1.7346117 bpw`) has `AI = 2 / (1.7346117 / 8) = 9.2240 FLOPs/byte`, which is **invariant** under row skipping (both FLOPs and ideal bytes scale by `1 − s`) and sits 8.26× below Apple7's 76.19 FP16 ridge (4.13× below the 38.10 FP32 ridge). Under 128 B cache-line overfetch at `s = 0.40`, AI falls to **8.0356 FLOPs/byte**. Both `#20a` and `#20b` remain strictly memory-bandwidth-bound.
- **Exact 128 B cache-line overfetch on unaligned `#20a` rows:**
  - `W_gate` / `W_up` transposed (`2,048 × 306 B = 626,688 B` = exactly **4,896** 128 B cache lines): **2,880** lines are strictly interior to one row and **2,016** lines straddle two adjacent rows (`2016 / 4896 = 0.411765`). Under independent Bernoulli(`1 − s`) row selection, an interior line is fetched with probability `1 − s` and a straddling line with probability `1 − s²`, so expected cache-line traffic fraction is `(1 − s)(1 + 0.411765 s)`.
  - `W_down` transposed (`1,408 × 442 B = 622,336 B` = exactly **4,862** 128 B cache lines): **3,476** interior lines and **1,386** straddling lines (`1386 / 4862 = 0.285068`), giving expected cache-line traffic fraction `(1 − s)(1 + 0.285068 s)`.
  - **Overfetch vs ideal `(1 − s)` bytes (per expert):** `+11.0919%` at `s = 0.30` (`+12.3529%` gate/up, `+8.5520%` down); **`+14.7891%`** at `s = 0.40` (`+16.4706%` gate/up, `+11.4027%` down); `+18.4864%` at `s = 0.50` (`+20.5882%` gate/up, `+14.2534%` down).
  - **Padding each row to 128 B (`384 B` gate/up, `512 B` down) is strictly worse:** it inflates expert storage from `1,871,360 B` to **2,293,760 B** (`+22.5718%`), reading `1,376,256 B` at `s = 0.40` vs only **1,291,868.16 B** on the unaligned contiguous layout. Keep contiguous 306 B / 442 B rows without 128 B row padding.
  - **Realizable cache-line-adjusted `#20a` caps (charging exact 128 B line fetches against exact RM `177.7792 / 106.6675 MB`):**
    - `s = 0.30`: R+S saves 39,208,947.20 B (**14.7196% 2K / 13.8347% 4K**); R-only saves 23,525,368.32 B (**8.3407% 2K / 7.8655% 4K**).
    - `s = 0.40`: R+S saves 55,051,724.80 B (**21.9742% 2K / 20.5748% 4K**); R-only saves 33,031,034.88 B (**12.1193% 2K / 11.4062% 4K**).
    - `s = 0.50`: R+S saves 72,212,160.00 B (**30.9434% 2K / 28.8378% 4K**); R-only saves 43,327,296.00 B (**16.5212% 2K / 15.5132% 4K**).
    - Cache-line-adjusted `s_5%` break-even: R+S **12.4198% (2K) / 13.0484% (4K)**; R-only **19.6884% (2K) / 20.6621% (4K)**.
  - **Qwen3-8B contrast:** Q4_G64 transposed rows are `6,912 B` (54 exact 128 B lines) for `W_gate`/`W_up` and `2,304 B` (18 exact 128 B lines) for `W_down` — **0.0000% cache-line overfetch**.
- **Threadgroup (TG) accumulator footprint & SIMDgroup coalescing (Apple7 32 KiB TG memory limit):**
  - Transposed outer-product GEMV (`y += x_j * W[j, :]`) updates all `d_out` outputs per active row `j`.
  - **TG-memory path:** `W_gate` + `W_up` fused FP32 accumulators = `2 × 1,408 × 4 B` = **11,264 B (11.00 KiB)** per expert (fits within 32 KiB; allows 2 TGs/core). Fused shared experts (`2 × 2,816 × 4 B` = **22,528 B = 22.00 KiB**) still fit in 32 KiB but limit residency to 1 TG/core. `W_down` (`2,048 × 4 B` = **8,192 B = 8.00 KiB**) fits at 4 TGs/core.
  - **Preferred register-resident path (0 B TG memory, zero cross-TG atomics):** Assign 1 TG of 64 threads (2 SIMDgroups) per expert: each thread owns `1,408 / 64 = 22` FP32 output accumulators (`88 B`, 22 registers) for `W_gate`/`W_up`, or `2,048 / 64 = 32` FP32 accumulators (`128 B`, 32 registers) for `W_down`. Across the 306 B (76.5 32-bit words) or 442 B (110.5 words) row, 64 threads execute coalesced 32-bit/64-bit loads over 3–4 contiguous 128 B cache lines with **0 B TG memory** and **zero cross-TG atomics**. Splitting `d_out` into 2 TGs of 704 outputs yields 10 TGs across 5 active experts (saturating M1's 8 GPU cores) while staying atomic-free.
- **Maximum tolerable achieved-bandwidth efficiency loss (`1 − B_new / B_stack`):** At `s = 0.40`, `#20a` tolerates up to **23.3949% (2K) / 22.1593% (4K)** efficiency drop on R+S (**14.0369% / 13.2956%** on R-only) before its byte gain is erased. Even after exact 128 B cache-line overfetch (`+14.7891%` on the FFN pool alone, which is `+8.20%` of total 4K traffic), `#20a` retains **+20.5748% (R+S) / +11.4062% (R-only)** net 4K headroom — making it the strongest byte lever in Wave 5.

---

### C3b.2 Candidate #21 — XOR-Trellis LUT-Free, Hadamard-Free 2.25 bpw Curvature-Aware Quantization (`arXiv:2610.00432`)

#### Bit accounting and Fallback Stack reconciliation

- **Bitrate:** Primary spec = **2.2500 bpw** (`2.00 bpw` `K = 2` bitshift trellis transitions + 1 E5M3 8-bit scale per 32 weights = `0.25 bpw`). Group-64 sensitivity = **2.1250 bpw** (`2.00 bpw` + 1 E5M3 scale per 64 weights = `0.125 bpw`). Every DS-V2-Lite dimension (`512`, `1,408`, `2,048`, `4,096`) is an exact multiple of 64 and 16, so **padding overhead = 0.0000%**.
- **Fallback Stack Q4 shared-expert reconciliation (flagging `discovery-log.md` approximation):**
  - `discovery-log.md` quotes Q4 shared experts as `~201 MB` (saving `~100.5 MB`). Physically, under `#8` lightweight skip, **19 active MoE layers** of shared experts (`328,728,576` params) at Q4_G64 (`4.50 bpw`) are exactly **184,909,824 B (184.9098 MB)**.
  - Replacing Q4_G64 (`4.50 bpw`) with XOR-Trellis (`2.25 bpw` = exact 50.0000% reduction) reduces shared experts to **92,454,912 B (92.4549 MB)**, saving exactly **92,454,912 B (92.4549 MB)** (at `2.125 bpw`: `87,318,528 B`, saving **97,591,296 B**). We do **not** credit savings on the 7 skipped layers.
  - **Recovery of the Q4-shared-expert penalty:** On the skip-consistent 19-layer penalty (`184,909,824 − 71,490,247.0656 = 113,419,576.9344 B`), `#21` at `2.25 bpw` recovers **81.5158%** of the penalty (`86.0445%` at `2.125 bpw`). Against the portfolio's 26-layer cushion (`155,205,736.8576 B`, which includes `41,786,159.9232 B` from 7 skipped layers as noted in §C1.1), the physically saved `92.4549 MB` recovers **59.5693%** (`62.8787%` at `2.125 bpw`).
  - **Q4 `kv_b` (`W_UK`, `W_UV`, 20 active layers):** `20 × 512 × 4,096 = 41,943,040` params = **23,592,960 B (23.5930 MB)** at `4.50 bpw` → **11,796,480 B** at `2.25 bpw`, saving **11,796,480 B (11.7965 MB)** (at `2.125 bpw`: saving **12,451,840 B**).

#### Exact 2K/4K byte caps and 3-tier projections (`PROJECTED, PENDING_M1`)

| Configuration (`#21` XOR-Trellis 2.25 bpw primary) | Bytes saved (B) | B_new 2K / 4K (MB) | Cap 2K | Cap 4K | `2.125 bpw` cap 2K / 4K | Max eff. loss tol. 2K / 4K | 4K tok/s (100% / 67.0% / 54.0% / 43.6%, `PROJECTED, PENDING_M1`) | 2K tok/s (100% / 67.0% / 54.0% / 43.6%, `PROJECTED, PENDING_M1`) |
|---|---|---|---|---|---|---|---|---|
| Fallback (portfolio) baseline (ref) | 0 | 460.7863 / 477.8256 | 0.0000% | 0.0000% | 0.0000% / 0.0000% | 0.0000% / 0.0000% | 142.8345 / 95.6991 / 77.1306 / 62.2759 | 148.1164 / 99.2380 / 79.9829 / 64.5787 |
| Fallback (portfolio) + Shared experts | 92,454,912 | 368.3314 / 385.3707 | **25.1010%** | **23.9912%** | 26.8702% / 25.6661% | 20.0646% / 19.3491% | 177.1022 / 118.6585 / 95.6352 / 77.2166 | 185.2951 / 124.1477 / 100.0594 / 80.7887 |
| Fallback (portfolio) + `kv_b` only | 11,796,480 | 448.9898 / 466.0291 | **2.6273%** | **2.5313%** | 2.7774% / 2.6757% | 2.5601% / 2.4688% | 146.4501 / 98.1215 / 79.0830 / 63.8522 | 152.0079 / 101.8453 / 82.0843 / 66.2754 |
| Fallback (portfolio) + Shared + `kv_b` | 104,251,392 | 356.5349 / 373.5742 | **29.2402%** | **27.9065%** | 31.3743% / 29.9207% | 22.6247% / 21.8179% | 182.6946 / 122.4054 / 98.6551 / 79.6549 | 191.4259 / 128.2553 / 103.3700 / 83.4617 |
| Fallback (skip-consistent) baseline (ref) | 0 | 419.0001 / 436.0395 | 0.0000% | 0.0000% | 0.0000% / 0.0000% | 0.0000% / 0.0000% | 156.5225 / 104.8701 / 84.5222 / 68.2438 | 162.8878 / 109.1348 / 87.9594 / 71.0191 |
| Fallback (skip-consistent) + Shared | 92,454,912 | 326.5452 / 343.5846 | **28.3131%** | **26.9089%** | 30.3636% / 28.8349% | 22.0656% / 21.2033% | 198.6411 / 133.0895 / 107.2662 / 86.6075 | 209.0063 / 140.0342 / 112.8634 / 91.1267 |
| Fallback (skip-consistent) + Shared + `kv_b` | 104,251,392 | 314.7487 / 331.7881 | **33.1221%** | **31.4211%** | 35.6176% / 33.7559% | 24.8810% / 23.9087% | 205.7036 / 137.8214 / 111.0799 / 89.6868 | 216.8396 / 145.2826 / 117.0934 / 94.5421 |
| Safe Stack + `kv_b` only | 11,796,480 | 293.7841 / 310.8234 | **4.0154%** | **3.7952%** | 4.2479% / 4.0145% | 3.8604% / 3.6565% | 219.5781 / 147.1173 / 118.5721 / 95.7360 | 232.3135 / 155.6500 / 125.4493 / 101.2887 |

- **Comparison against `#1` ternary on the Safe Stack (`305.5805 / 322.6199 MB`):**
  - Replacing all decoder ternary weights (`1,130,627,072` params; exact EXP-010 `244,393,088 B`, ledger `245,883,122.4832 B`) with `2.25 bpw` XOR-Trellis (`317,988,864 B`) incurs a byte penalty of **+73,595,776 B** exact (+72,105,741.5168 B ledger), giving a Safe Stack cap of **−19.4094% (2K) / −18.5747% (4K)** exact (−19.0914% / −18.2673% ledger). At `2.125 bpw` (`300,322,816 B`), the penalty is still **+55,929,728 B** exact (**−15.4711% / −14.7747%**).
  - Replacing shared experts only on the Safe Stack (ternary `71.4902 MB` → `92.4549 MB`) incurs **+20,964,664.9344 B** (**−6.4201% 2K / −6.1017% 4K**; at `2.125 bpw`: −4.9247% / −4.6767%).
  - On `kv_b` alone, reaching the ≥ 5% gate on the Safe Stack requires `≤ 1.7245 bpw` (2K) / `≤ 1.5698 bpw` (4K), so neither `2.25 bpw` nor `2.125 bpw` clears 5% standalone on `kv_b`.
  - **Consequence:** `#21` is strictly a **Fallback Stack hedge** (if DS ternary fails M4 `dPPL <= +3%` on shared experts or globally on decoder weights), never a replacement for passing ternary weights on the Safe Stack.

#### Apple7 ALU, register, and SIMDgroup roofline (`#21` vs Q4_G64 and `#13 + #14`)

- **Arithmetic intensity:** Batch-1 decode GEMV at `2.25 bpw` has `AI = 2 / (2.25 / 8)` = **7.1111 FLOPs/byte** (`7.5294 FLOPs/byte` at `2.125 bpw`), which is **10.71×** below Apple7's 76.19 FP16 ridge and **5.36×** below the 38.10 FP32 ridge. Strictly memory-bound.

| Kernel | bpw | AI (FLOPs/B) | Decode ops/weight | Memory access & SIMDgroup behaviour | TG memory |
|---|---|---|---|---|---|
| Q4_G64 baseline (`Q4G64Block`) | 4.5000 | 3.5556 | 2 bit ops + scale/bias FMA | Fixed-stride 36 B / 64 weights; coalesced; zero divergence | 0 B |
| `#13 + #14` EXP-010 `(b*171)>>9` | 1.7293 | 9.2525 | 4.2 int ops (21 ops / 5 trits) | Fixed-stride 34 B / 160 weights; coalesced; zero divergence | 0 B |
| `#21` XOR-Trellis (`K = 2`, 16×16 tile) | 2.2500 | 7.1111 | 5 bit/int ops (16-bit shift, OR, XOR fold, FP4 E2M1 unpack, E5M3 scale); **zero LUT, zero RHT** | Fixed-stride **72 B / 16×16 tile** (64 B transitions + 8 B scales); 32 SIMDgroup lanes process **32 independent tiles in lockstep**; coalesced; zero divergence | 0 B |

- **Serial state dependency & register pressure:** Within a single `16×16` tile (256 weights), the 16-bit trellis state (`14-bit history + 2-bit branch`) advances serially in one 16-bit register per lane. Because a `1,408 × 2,048` matrix contains `88 × 128 = 11,264` independent `16×16` tiles, assigning 1 tile per lane gives 32-way SIMDgroup lockstep parallelism with **0 B TG memory**, zero LUT bank conflicts, zero Hadamard transform overhead, and ~10 live 32-bit registers per lane — directly matching `#13 + #14`'s Apple7 register-resident sweet spot.
- **Efficiency tolerance vs Q4_G64:** On the Fallback Stack (shared experts), `#21` tolerates up to **20.0646% (2K) / 19.3491% (4K)** achieved-bandwidth loss vs Q4_G64 (**22.6247% / 21.8179%** with `kv_b`) before its byte gain is erased. Because `#21` has fixed-stride coalesced reads and 0 B TG memory, it is projected to track close to Q4_G64's 67.0% baseline efficiency (`PENDING_M1`).

---

### C3b.3 Pinned assumptions (single values)

| Parameter | Pinned value |
|---|---|
| Cycle 1 Safe Stack | 305,580,530.4832 B (2K) / 322,619,890.4832 B (4K) |
| Cycle 1 Fallback Stack (portfolio) | 460,786,267.3408 B (2K) / 477,825,627.3408 B (4K) |
| Cycle 1 Fallback Stack (skip-consistent, 19 active MoE) | 419,000,107.4176 B (2K) / 436,039,467.4176 B (4K) |
| DS MoE FFN pool (19 active layers, ledger 1.7398 bpw) | 178,725,617.6640 B total = 107,235,370.5984 B routed (`K_avg = 3`) + 71,490,247.0656 B shared (2 experts) |
| DS MoE FFN pool (exact per-tensor EXP-010) | 177,779,200 B row-major (`1,871,360 B/expert`); 178,192,640 B transposed (`1,875,712 B/expert`, `+4,352 B/expert`) |
| `#20a` transposed EXP-010 row widths | `W_gate`/`W_up`: 306 B (`2.3906 × 128 B`); `W_down`: 442 B (`3.4531 × 128 B`) |
| `#20b` primary proxy model | self-proxy `s_1 = 0.75` with Stage 1 partial-sum reuse → net saving `(5/6) s_2`, proxy waste `(1/6) s_2` |
| `#21` primary bitrate / tile | 2.2500 bpw (2-bit transitions + E5M3 scale per 32 weights; 72 B per 16×16 tile); g64 sensitivity 2.1250 bpw |
| Qwen3-8B-4bit baseline / FFN pool | 4,559,663,360 B (2K) / 4,861,653,248 B (4K); FFN 3,057,647,616 B (4.50 bpw Q4_G64) |
| Apple7 hardware constants | 68.25 GB/s, 128 B cache line, 32 KiB TG memory, 32-lane SIMDgroup, FP16 ridge 76.19 / FP32 ridge 38.10 FLOPs/B |

GATE A1-C3b: BOUNDS DERIVED — Cycle 3b addendum appended for Candidate #20 (`#20a` TEAL dual input-channel sparsity and `#20b` Prox two-stage salience) and Candidate #21 (XOR-Trellis 2.25 bpw / 2.125 bpw); `#20a` **SURVIVE** (highest-priority Cycle 3 byte lever: on DS Safe Stack at `s = 0.40`, byte caps are **30.5396% / 28.4675%** R+S and **16.3290% / 15.3344%** R-only at 2K / 4K, with `s_5%` break-even **8.5958% / 14.3263%** at 4K; Qwen3-8B FFN **36.6558% / 33.6135%**; exact EXP-010 transposed rows are 306 B / 442 B rather than payload-only 282 B / 410 B, and even after exact 128 B cache-line straddling overfetch of +14.7891%, realizable 4K caps remain **20.5748%** R+S and **11.4062%** R-only with 0 B TG memory in register-resident 64-thread outer-product GEMV); `#20b` **SURVIVE (secondary to `#20a`)** (Stage 1 `s_1 = 0.75` self-proxy with partial-sum reuse wastes `(1/6) s_2` of FFN bytes, giving **32.2221% / 30.0096%** R+S and **17.1259% / 16.0760%** R-only at `s_2 = 0.50`, `s_5%` = **10.3149% / 17.1915%** at 4K, justified only if `#20a` fails AL-4 quality at `s = 0.40`); `#21` **SURVIVE (Fallback Hedge only)** (replaces 19 active Q4 shared-expert layers from 184.9098 MB to 92.4549 MB, cap **25.1010% / 23.9912%** on portfolio Fallback and **28.3131% / 26.9089%** skip-consistent, or **29.2402% / 27.9065%** and **33.1221% / 31.4211%** bundled with Q4 `kv_b`, recovering 81.5158% of the 19-layer Q4 penalty with AI 7.1111 FLOPs/B, 0 B TG memory, zero LUT and zero RHT; **KILL on Safe Stack** at −19.4094% / −18.5747% vs `#1` ternary and **KILL as standalone `kv_b` lever** at 2.5313% / 3.7952% 4K); no prototype code written; awaiting Algorithm Chief (AL-0) ruling.
