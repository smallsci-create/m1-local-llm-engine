# Spec: Lossless Native-MTP / EAGLE Speculative Decoding for the Single-Command-Buffer Metal Loop

**Author:** Algorithm Chief (AL-0) executor
**Date:** Wednesday, Dec 23, 2026, about 9:30 PM ET (America/Detroit)
**Status:** Implementation spec only. No code was written and no file under `/workspace/engine/` was modified. General algorithm discovery stays frozen.
**Labels:** Every speed, acceptance and break-even figure in this spec is analytical (`PROJECTED, PENDING_M1`) unless it is quoted from a named CI log. Byte counts are exact arithmetic on checkpoint and ledger sizes. YouxAI numbers are external base-M1 browser measurements, not our engine.

---

## 0. Summary

1. Add exact speculative decoding to `run_e2e_q4_metal` in `/workspace/engine/engine_host.mm`: a drafter proposes `K` tokens, the target verifies `R = K + 1` rows in one batched pass, and greedy acceptance commits the longest matching prefix plus one target token.
2. Two drafter options: **(A)** a native MTP head (only for checkpoints that ship one) and **(B)** a tiny EAGLE-style drafter of about 25 to 30 MiB. Neither of our current real checkpoints (Qwen2.5-0.5B-Instruct-4bit, Qwen3-0.6B-4bit) ships an MTP head, so **(B) is the path for the models that run end-to-end today**.
3. Rollback is a pointer rewind. Tentative KV rows are written in place at `pos .. pos+K`; after acceptance the logical length becomes `pos + 1 + a`. No data is copied, and grouped quant scales cannot go stale because every KV format in the engine groups **within one token's feature vector**, never across token positions.
4. Greedy verification is bit-identical to single-token greedy **only if** the `R`-row kernels reproduce the 1-row kernels' reduction order per row. The spec makes that a hard requirement and gives a fallback (per-row dispatches that share weight loads) where it cannot be met.
5. **RETRACTED (owner review, Dec 23, 2026):** the earlier bandwidth-only dense break-even (for example Qwen3-8B-4bit, `K=3`, 4K: `alpha* = 0.0165`, about 1.7%) is withdrawn. Break-even is now defined only from measured verify times `T_verify(1)`, `T_verify(2)`, `T_verify(3)` plus an explicit drafter runtime `T_draft` (§6.0, §6.0a). No measured `T_verify` exists yet, so **no dense `alpha*` is currently valid**, and no EAGLE drafter may be trained or sourced until the §6.0a gate passes. The earlier DeepSeek-V2-Lite byte model (`PROJECTED, PENDING_M1`) is likewise not a decision basis; it suggested a high break-even unless the `R` rows route to nearly the same experts, because each extra distinct expert is read in full: with uniform independent routing at `K=3`, 4K, `alpha*` is `0.64` to `0.87` depending on KV format and dedup bandwidth.

---

## 1. Grounding

### 1.1 Current single-CB decode loop (read from `engine_host.mm`, `run_e2e_q4_metal`, lines 1402 to 1870)
- **Command buffer:** `forward_token_gpu(tok_id, pos, compute_logits, ...)` creates **one** `MTLCommandBuffer` and **one** compute encoder per token, encodes all layers plus the final RMSNorm and LM head, then `commit` and `waitUntilCompleted`. GPU time comes from `GPUEndTime - GPUStartTime`.
- **Embedding:** done on the CPU. `model.embed_lookup(tok_id, h0)` then `memcpy` into shared buffer `bH` (`D` FP16 values) **before** the command buffer is encoded. There is no GPU embedding-gather kernel today.
- **Per layer, in order:** (1) `rmsnorm_f16_f32` input norm `bH -> bNorm`; (2) Q4 GEMV `q4_g64_gemv_f16` / `q4_g64_gemv_bias_f16` for Q, K, V (Qwen2 biases optional); (2b) `qk_rmsnorm_f16` per head when Qwen3 Q/K norms exist; (3) `rope_kv_append_f32`; (4) `decode_attn_f32`; (5) output projection; (6) fused residual + post-attention RMSNorm; (7) gate/up GEMV, `silu_mul_f16`, down GEMV; (8) `add_residual_f16`.
- **Head:** (9) final `rmsnorm_f16_f32`; (10) `q4_g64_gemv_f32` tied or untied Q4 LM head into `bLogits` (`V` FP32 values).
- **Sampling:** greedy on the CPU. `argmax_f32` (`e2e_q4_model.hpp` line 471) scans in index order with a strict `>`, so ties go to the **lowest index**. The chosen token is emitted, then fed as the next `tok_id` if more tokens are requested.
- **Position counter:** host variable `pos`, passed as `RopeKvParams.pos`. Prefill forwards prompt token `i` at `pos = i`. After prefill, `pos` equals the prompt length, and `bLogits` holds the distribution of the first generated token. Each decode step emits `argmax(logits)` and then forwards it at the current `pos`, incrementing `pos`.
- **KV layout (FP32, the E2E path):** per layer, `k_cache` and `v_cache`, each `n_kv * max_seq * hd` FP32 values, indexed `((kv_h * max_seq_len) + pos) * head_dim`. `rope_kv_append_f32` applies NeoX RoPE at angle `pos * inv_freq` and writes K (rotated) and V (plain) at that slot. `decode_attn_f32` reads `seq_len = pos + 1` slots. `max_seq = prompt_len + max_new_tokens + 16`.
- **KV layout (Q8_G32, CPU reference / kernel path):** `Q8G32Block` = FP16 scale + pad + 32 int8 = 36 B, layout `[n_kv_heads, max_seq_len, head_dim/32]`. `rope_kv_quant_append_q8` gives each SIMD-group one 32-element block of **one** position, and the block scale is `max|x|` over that block only.
- **Latent MLA KV (`#11`, DS):** per layer per token `q4_g64` 416 B, `mxfp4_g32` 400 B, `q8_g64` 672 B, each = groups along the 512-dim `c_KV` of the same token + 128 B FP16 `k_pe`. Slot addressing is `token_slot * groups`.

### 1.2 External evidence
- **YouxAI WebGPU, base M1 (`community-feed.md` Entry 24):** Qwen3.5-2B 4-bit, same-session run with a 25.93 MiB EAGLE-style drafter: plain mean 47.58 tok/s, with drafter mean 80.73 tok/s (external base-M1 browser receipt, not our engine; our own M1 status `PENDING_M1`), 12/12 outputs identical to plain greedy. Native MTP head, separate busy-machine run: 44.71 to 86.35 tok/s mean. Qwen3.5-2B is about 2B parameters; this does not show 8B to 20B models at that speed. Gains were largest on JSON, math and code and small on prose.
- **AL-4 `#15` (`heldout_report.md` §C2-A5.4):** naive n-gram lookup drafting lost **72.5%** of its committed-token gain on held-out word-proxy traffic (in-distribution structured gain 1.555 fell to 0.428; held-out mean `T_commit = 1.428`). `row0_protected` expert capping kept Row 0 exact in every trace; `prob_sum` distorted Row 0 and was rejected. The LP-013 gate `r(n) = BW_dedup(n) / BW_single` is `PENDING_M1`; llama.cpp Metal on an M4 Max measured `r(2) = 0.47` (external). `#15` verdict: conditional, needs a workload gate that turns speculation off when rolling acceptance is low.
- **LP-016** (`discovery-log.md`): naive MTP speculative decoding was a net loss on Metal because of dispatch overhead (M2 Max external data). Drafting must stay inside the command buffer or add at most one extra commit per round.
- **Roofline (`bounds.md`):** FP16 ridge 76.19 FLOPs/byte at 68.25 GB/s; Q4_G64 latent-KV attention AI 83.6923 per row, 334.7692 for 4 rows (compute-bound above the ridge). Effective FP16 ridge at 67% / 54% / 43.6% bandwidth: 113.7171 / 141.0931 / 174.7488.

---

## 2. Architecture and single-CB integration

### 2.1 Notation and loop invariant
At the start of a round the engine holds:
- `pos`: the KV slot where the next input token will be written. Slots `[0, pos)` are committed.
- `x_0`: the **pending input token**, already emitted (or the last prompt token), not yet forwarded. In the current loop this is `next_tok` just before `forward_token_gpu(next_tok, pos, ...)`.
- For drafter (B): `f_prev`, the target hidden state (after final RMSNorm, before the LM head) of the position that produced `x_0`.

A round consumes `x_0`, verifies drafts `d_1 .. d_K`, and ends with a new pending token and `pos := pos + 1 + a`, where `a` is the number of accepted drafts.

### 2.2 New GPU pieces (all Apple7 MSL, storage mode shared)
| Kernel | Purpose | Notes |
|---|---|---|
| `embed_gather_rows_f16` | Gather `R` embedding rows for token ids stored in a GPU buffer `bTok[R]` into `bH_R` `[R, D]` FP16 | Removes the CPU `memcpy` from the draft-to-verify handoff. Bit-exact copy of the packed Q4 row dequantized exactly as `embed_lookup` does on the CPU; must match it bit for bit. |
| `argmax_rows_f32` | Per-row argmax over `V` FP32 logits, lowest index on ties | Must reproduce `argmax_f32` exactly, including NaN handling (treat non-finite as error flag). |
| `spec_accept_greedy` | Sequential prefix check: `a = max{i : d_j == y_{j-1} for all j <= i}`, `y_j = argmax(row j)`; writes `a`, committed tokens, next pending token `y_a`, new `pos` | Tiny: one threadgroup. Can run on CPU in the split-CB variant. |
| `rope_kv_append_rows_f32` | `R`-row version of `rope_kv_append_f32`; row `j` uses `RopeKvParams.pos = pos + j` | Same per-element arithmetic as the 1-row kernel. |
| `decode_attn_rows_f32` | `R`-row causal attention; row `j` attends to slots `[0, pos + j]` | Row `j` must use the same online-softmax order and the same split count as `decode_attn_f32` for that `seq_len`. |
| `q4_g64_gemm_rows_f16` / `_f32` | `R`-row Q4 GEMM that reads each weight once and applies it to all `R` rows | Inner accumulation per (row, output) must follow the 1-row GEMV lane order. |
| Drafter kernels | (A) MTP block or (B) EAGLE block, plus a drafter LM head | Q4_G64 weights, same GEMV family. |

Elementwise kernels (`rmsnorm`, `silu_mul`, residual add, QK-norm) become row-parallel by adding a row index to the grid; per-row math is unchanged.

### 2.3 Stage plan, single command buffer (target design)
All stages go into **one** command buffer with one serial compute encoder (default encoder dispatch type), so each dispatch completes before the next starts and buffer writes are visible without explicit barriers.

```
CB_round (one MTLCommandBuffer):
  D0  embed_gather_rows_f16: x_0 -> bH_R[0]           (x_0 already in bTok[0])
  --- Draft (K steps, autoregressive) ---
  for i = 1..K:
    A/B  drafter step i -> drafter logits (or hidden -> small head)
         argmax_rows_f32 -> d_i into bTok[i]
         embed_gather_rows_f16: d_i -> bH_R[i]        (and drafter input for step i+1)
  --- Verify (target, R = K+1 rows) ---
  for each layer l:
    rmsnorm rows; Q/K/V rows GEMM; optional QK-norm rows
    rope_kv_append_rows_f32: write rows 0..K at slots pos..pos+K
    decode_attn_rows_f32: row j attends [0, pos+j]
    o_proj rows; residual+norm rows; SwiGLU rows; residual rows
  final norm rows; LM head rows -> bLogits_R [R, V] FP32
  argmax_rows_f32 -> y_0..y_K
  spec_accept_greedy -> a, committed[0..a], next x_0 = y_a, pos_next = pos + 1 + a
  (B only) copy target final-norm hidden of row a into f_prev for the next round
commit; waitUntilCompleted; CPU reads a and committed tokens from shared buffers
```

Row contents for verification: row `j` input token = `x_0` for `j = 0`, `d_j` for `j >= 1`; row `j` is placed at position `pos + j`. Row `j` logits are the target distribution for the token after position `pos + j`.

**Dispatch count estimate (dense, L layers):** verify about `L * 13 + 3` dispatches (same order as one single-token forward, about `24 * 13 = 312` for Qwen2.5-0.5B and `28 * 13 = 364` for Qwen3-0.6B), plus about 4 to 6 drafter dispatches per draft step. Drafting therefore adds roughly `K * 5` dispatches, under 7% of the verify dispatches at `K = 3` for these models. This matters because LP-016 attributed Metal MTP slowdowns to dispatch overhead.

### 2.4 Drafter (A): native MTP head
- Applies only when the checkpoint ships MTP weights (for example a DeepSeek-V3-style next-token block, a Qwen3.5 MTP head, or a Bonsai MTP side-load). DeepSeek-V2-Lite-Chat has `num_nextn_predict_layers = None`, and both local Qwen checkpoints have no MTP tensors, so **(A) is not available for any model currently running end-to-end in `/workspace/engine/`**.
- Structure assumed: one transformer block plus a projection of `concat(RMSNorm(f_prev), RMSNorm(embed(x)))`, then the shared LM head (or its own head). Per draft step it reads the MTP block weights once and the LM head once.
- KV for the MTP block: one extra KV cache of the same format, one slot per position. Its tentative slots follow the same rewind rule (§4).
- Multi-step drafting reuses the MTP block autoregressively (`K` steps), each step conditioned on the previous MTP hidden state.

### 2.5 Drafter (B): tiny EAGLE-style drafter
- One lightweight decoder block (EAGLE-3 style) that takes the target hidden state `f` and the embedding of the next token, plus a small LM head. Reference size: YouxAI EAGL1 drafter **25.93 MiB** (Entry 24). Budget in this spec: **25 to 30 MiB** at Q4_G64.
- A drafter trained for a specific target is required. None exists in the workspace today for Qwen2.5-0.5B, Qwen3-0.6B, Qwen3-8B or DS-V2-Lite, so building or obtaining one is a prerequisite (`PENDING_M1`).
- EAGLE drafters often predict in a reduced draft vocabulary. Mapping draft ids back to target ids is a fixed table lookup and does not affect losslessness, because verification always uses the target's own logits.
- Drafter KV: its own small cache; tentative slots are rewound with the same rule.

### 2.6 Split command buffer (fallback)
Use two command buffers when the drafter cannot run on GPU inside the target CB (for example a drafter implemented elsewhere) or when debugging:
1. `CB_draft`: drafter steps, GPU argmax into `bTok[1..K]`; commit; wait.
2. CPU reads `K` draft ids (optional; only needed for logging, since the GPU gather reads `bTok` directly).
3. `CB_verify`: gather + verify + accept; commit; wait.

Cost: one extra commit/wait round trip per round (about `K` fewer if drafts were synced per step; never sync per draft step). On the small models, where a decode step takes about 10 to 15 ms GPU time in CI logs (`CI_MEASURED_M1`, virtualized runner, run 51477122270), a round trip of tens to hundreds of microseconds is small but not free; measure it.

If `embed_gather_rows_f16` is not yet written, the split variant can fill `bH_R` on the CPU exactly as today: after `CB_draft`, the CPU reads `bTok`, runs `embed_lookup` for each row and `memcpy`s into `bH_R`. This is bit-identical to the current embedding path by construction.

---

## 3. Exact memory footprint on 16 GB base M1

Budget references: macOS default GPU wired limit on 16 GB Macs is about 10.7 GB (`community-feed.md` Entry 16); ledger ceiling 11.5 GB with a 0.5 GB runtime buffer (`STATUS.md`).

Speculation adds, with `K = 4`, `R = 5`:
- drafter weights: 25.93 MiB reference (27,189,576 B), up to 30 MiB;
- extra `K` activation rows;
- `K` tentative KV slots per layer (in-place; only `K` extra slots of capacity, since `max_seq` already has 16 spare);
- verification logits `R * V * 4` B, replacing the single `V * 4` B `bLogits`;
- token-id, acceptance and drafter-KV buffers (small).

Per-row activation scratch estimate (FP16 unless noted): `bH, bNorm, bOOut, bMlpOut` (`4 D`), `bQ, bAttnCtx` (`2 q_dim`), `bQRot` (FP32, `q_dim`), `bK, bV` (`2 kv_dim`), `bGate, bUp, bSilu` (`3 inter`).

| Target | Weights | KV at 4K (+16 spare) | Drafter | Extra K=4 activation rows | Verify logits R=5 | **Total resident** | Fits < 10.7 GB? |
|---|---:|---:|---:|---:|---:|---:|---|
| Qwen2.5-0.5B-Instruct-4bit (FP32 KV) | 265.12 MiB | 96.38 MiB | 25.93 MiB | 0.161 MiB (42,240 B/row) | 2.898 MiB (3,038,720 B) | **390.6 MiB (0.410 GB)** | yes |
| Qwen3-0.6B-4bit (FP32 KV) | 319.84 MiB | 899.50 MiB | 25.93 MiB | 0.172 MiB (45,056 B/row) | 2.898 MiB | **1,249.2 MiB (1.310 GB)** | yes |
| Qwen3-8B-4bit (FP16 KV ledger) | 4,394.37 MiB (file) | 578.25 MiB | 25.93 MiB | 0.516 MiB (135,168 B/row) | 2.898 MiB | **5,002.5 MiB (5.246 GB)** | yes |
| DS-V2-Lite Q4, decompressed FP16 KV | 8,430.5 MiB (repo 8.84 GB) | 1,085.3 MiB | 25.93 MiB | small (< 1 MiB) | 1.953 MiB (2,048,000 B) | **9,543.8 MiB (10.007 GB)** | yes, tight vs 10.7 GB |
| DS-V2-Lite Q4, latent FP16 KV (`#9`) | 8,430.5 MiB | 122.1 MiB | 25.93 MiB | small | 1.953 MiB | **8,580.6 MiB (8.997 GB)** | yes |
| DS-V2-Lite Q4, latent Q4_G64 KV (`#11`) | 8,430.5 MiB | 44.1 MiB | 25.93 MiB | small | 1.953 MiB | **8,502.6 MiB (8.916 GB)** | yes |

Notes:
- Weight sizes for the small models are exact tensor bytes of the local safetensors (277,996,288 B and 335,372,288 B). Qwen3-8B uses its file size; DS uses the repo total.
- The `K` tentative KV slots add `K * kv_bytes_per_token` of capacity: at most 1.13 MB (DS decompressed FP16, `K=4`) and 0.92 MB (Qwen3-0.6B FP32 KV).
- DS with decompressed KV leaves about 0.7 GB below the 10.7 GB default wired limit. Prefer latent KV (`#9`/`#11`) for DS speculation at 4K and beyond.
- If the drafter has its own LM head over a reduced vocabulary, add its bytes (already inside the 25 to 30 MiB budget if the reference drafter includes it; verify per drafter).

---

## 4. Exact lossless rollback semantics

### 4.1 FP32 / FP16 KV
- **Write:** verification writes row `j` K/V into slot `pos + j`, `j = 0..K`, through `rope_kv_append_rows_f32` with `RopeKvParams.pos = pos + j`. Slot `pos` holds `x_0`, which is always committed.
- **Commit:** after acceptance of `a` drafts, the committed slots are `pos .. pos + a`. Set `pos := pos + 1 + a`. The next pending token is `y_a` (the target's own argmax at row `a`), which is emitted but not yet forwarded.
- **Rewind:** nothing is copied or cleared. Slots `pos + 1 + a .. pos + K` keep rejected tentative values but are **unreachable**, because every later attention row reads only `[0, seq_len)` with `seq_len = pos' + j' + 1 <= ` the new frontier. The next round overwrites them from the new `pos` onward.
- **RoPE:** each slot's K was rotated with its absolute position `pos + j`. A slot is only ever reused by a row at the same absolute position, so no re-rotation is needed.
- **Invariant to check:** after every round, slots `[0, pos)` equal what single-token decode would have written for the same committed tokens (bitwise, given §5.3).

### 4.2 Quantized KV (`Q8_G32` engine path; `Q4_G64`, `Q8_G64`, `MXFP4_G32` latent `#11`)
- All these formats store, for each `(layer, kv_head or latent, token position)`, a set of groups **along the feature dimension of that one token**: `Q8G32Block` 32 elements per block with its own scale; `Q4_G64`/`Q8_G64` 64 elements per group; `MXFP4_G32` 32 elements per group. No scale or zero-point is shared between two token positions.
- Therefore writing tentative rows at `pos+1 .. pos+K` never changes the codes or scales of committed slots `< pos + 1 + a`, and a later overwrite of a rejected slot replaces that slot's blocks completely (codes and scale together). **No stale-block or stale-scale corruption is possible** under in-place append plus rewind.
- Rule: a quantized append kernel must write **whole blocks** for a slot (scale and codes in the same dispatch). Never update codes without their scale.
- `k_pe` (DS latent, strictly FP16 per `cycle1_guards.hpp`) is per token as well; same rule.
- Guard interaction: `#15`'s KV physics guard accepted only FP16 latent KV and rejected quantized KV for its *capped-routing draft rows*. That guard is about draft-row routing distortion, not about storage. For this spec, quantized KV is allowed **only** with the whole-block rule above, and the parity tests in §7 must cover each format.

### 4.3 Drafter caches
Drafter (A) MTP KV and drafter (B) EAGLE KV also append tentative slots. After acceptance, keep drafter slots up to the last committed position and recompute the drafter state for the correction token `y_a` at the start of the next round (one drafter step). Drafter state never affects target outputs, so drafter rollback errors can only lower acceptance, not correctness. Still, keep it exact to avoid acceptance drift.

### 4.4 Stop conditions
- **EOS:** if any committed token (accepted draft or `y_a`) equals EOS and `eos_stop` is set, stop after emitting it; discard anything after it.
- **Length:** if `max_new_tokens` is reached inside a committed prefix, emit only up to the limit. Cap `K` so that `pos + K < max_seq`.
- **Context end:** if `pos + K >= max_seq`, reduce `K` or fall back to single-token decode.

---

## 5. Acceptance math and losslessness proof

### 5.1 Greedy acceptance (the mode the engine uses)
Let `y_j = argmax_v logits[j, v]` for verification row `j`, lowest index on ties.
```
a = 0
while a < K and d_{a+1} == y_a: a += 1
emit d_1..d_a and y_a          # a + 1 tokens
next pending input = y_a
pos := pos + 1 + a
```
**Proof of identity with single-token greedy.** Single-token greedy computes, for each committed prefix, the target logits at the last position and emits their argmax. In verification, row `j` has input prefix = committed prefix + `x_0` + `d_1..d_j`, and causal masking restricts it to slots `[0, pos+j]`. If `d_1..d_j` were all accepted, that prefix equals the prefix single-token greedy would have after emitting those tokens. If row `j` logits equal the single-token logits for that prefix (bitwise, §5.3), then `y_j` equals the token single-token greedy emits next. Induction on `j`: accepted drafts equal the single-token outputs, and the first rejected or bonus token `y_a` equals the single-token output at that position. So the emitted sequence is identical, including tie-breaking. ∎

### 5.2 Sampling acceptance (for future non-greedy modes)
For target distribution `p` and drafter distribution `q` at a draft position: accept `d` with probability `min(1, p(d)/q(d))`; on rejection, resample from `r(v) = norm(max(p(v) - q(v), 0))`. The standard result (Leviathan et al., Chen et al.) gives output distributed exactly as `p`. Requirements: the same temperature, top-p and top-k filters applied to `p` and `q`; a counter-based RNG keyed by `(seed, absolute position)` so results do not depend on round boundaries; residual sampling done in FP32. The current engine is greedy only, so this is specified for completeness and is not needed for the first implementation.

### 5.3 Numerical identity requirement (hard)
"Lossless" here means **identical token ids** to the engine's own single-token greedy loop. Batched `R`-row kernels can change FP32 reduction order (different SIMD-group splits, different accumulation across rows), which changes logits slightly. CI logs show near-ties exist (Qwen3-0.6B step with `.` vs `,` gap `+0.018181` on Metal). Requirements:
1. Each `R`-row kernel must compute every row with the **same per-row reduction order** as its 1-row counterpart. Row-parallel grids satisfy this naturally for elementwise kernels; GEMM must keep the GEMV lane mapping per output row; attention must keep the same split count and merge order per row.
2. Where a kernel cannot meet (1), use `R` per-row dispatches inside the same encoder for that op. Weight-read sharing is then lost for that op unless the kernel reads weights once for all rows while keeping per-row order, which is the preferred design.
3. Gate: for every verification row, the `R`-row logits must be **bitwise equal** to the 1-row logits for the same prefix. If bitwise equality proves impossible, the fallback gate is identical argmax on all rows **and** a logged minimum top1-top2 gap; any row whose gap is below the observed max logit deviation must be re-run single-row. Bitwise equality is the requirement for the first release.

---

## 6. Minimum acceptance rate `alpha`

### 6.0 RETRACTION of the bandwidth-only dense break-even, and the measured-time formula

**Retracted.** The previous revision said dense break-even acceptance is low when the `R` rows share one read of the weights and KV, quoting Qwen3-8B-4bit, `K=3`, 4K: `alpha* = 0.0165` (about 1.7%). That figure is **withdrawn**. It came from a model where time is proportional to bytes read, so a 2- or 3-row verify pass that reads the weights once costs about the same as a 1-row step. Owner review rejected it, and it must not be cited as a break-even.

**Why bandwidth-only math fails on M1:**
- Each verified row still costs GPU compute: Q4 dequantization, `R` times the multiply-accumulate work, RMSNorm, RoPE, SiLU, softmax, and the LM head over the full vocabulary for every row. Reading the weights once does not make the arithmetic free, and small row counts do not fill the GPU the way a large GEMM does.
- Activation traffic, per-row attention over the KV cache, extra dispatches for row-parallel elementwise ops, and command-buffer / encoder synchronization all grow with the number of verified rows.
- External base-M1 evidence (Bonsai 27B test cited by the owner): a 2-token verify took **1.46x** the time of a 1-token step, and drafting lost speed even at **73%** acceptance. A byte model that predicts `r_v(2)` near 1.0 cannot explain a measured 1.46x.
- On our own engine the existing Q4 kernels are 1-row only (see §9), so without a batched kernel a 2- or 3-token verify re-reads the weights once per row and `r_v(R)` is near `R`.

**Measured-time break-even formula.** `K` = number of draft tokens. One speculative round verifies `K + 1` rows in one pass: `K = 1` uses `T_verify(2)`, `K = 2` uses `T_verify(3)`.
- `T_verify(R)`: measured time of one target forward pass over `R` rows, including final norm and LM head for all `R` rows, in one command buffer.
- `T_draft(K)`: measured (or explicitly stated) time to produce the `K` draft tokens, including drafter forwards, drafter LM head, argmax, embedding gathers, and any extra command-buffer round trip.
- `T_verify(1)`: measured time of the current single-token decode step, same model, same context, same timing method.
- Ratios: `r_v(K+1) = T_verify(K+1) / T_verify(1)` and `r_d(K) = T_draft(K) / T_verify(1)`.
- Expected tokens committed per round under geometric acceptance `alpha`: `E[tok] = (1 - alpha^(K+1)) / (1 - alpha)`; that is `1 + alpha` for `K = 1` and `1 + alpha + alpha^2` for `K = 2`.
- **Break-even condition:** `E[tok] > r_v(K+1) + r_d(K)`. Speedup `S = E[tok] / (r_v(K+1) + r_d(K))`.
- **Wall-clock overhead outside GPU timestamps (clarification):** `GPUStartTime`/`GPUEndTime` cover only the GPU work in the command buffer. Real wall-clock step time also includes the acceptance compare, sampling, drafter KV recompute for committed positions, rollback, and host synchronization (commit/wait round trips, CPU reads of shared buffers). Define `T_overhead(K)` as that extra wall time per speculative round and `r_overhead(K) = T_overhead(K) / T_verify(1)`. Real wall-clock break-even requires **`E[tok] > r_v(K+1) + r_d(K) + r_overhead(K)`**. If `r_v` and `r_d` are taken from wall time of the full round instead of GPU timestamps, the overhead is already included and must not be added twice. For `K = 1` the wall-clock threshold becomes `alpha* = r_v(2) + r_d(1) + r_overhead(1) - 1`; for `K = 2` use `C = r_v(3) + r_d(2) + r_overhead(2)` in `alpha* = (-1 + sqrt(4C - 3)) / 2`.
- **Dense-only (clarification):** the `r_v(K+1) + r_d(K)` formula as written is **dense-only**. It does not include the MoE expert-union growth `U(K)` (distinct experts read across the `K + 1` verified rows) for DeepSeek-V2-Lite. For MoE targets, `r_v(K+1)` must come from a measured multi-row MoE verify that includes the expert union; no such measurement exists, and §9 covers dense Qwen models only.
- **`K = 1` (2-token verify):** `alpha* = r_v(2) + r_d(1) - 1`. At the Bonsai-like `r_v(2) = 1.46`, a drafter costing `r_d(1) = 0.27` gives `alpha* = 0.73`, which matches the reported loss at 73% acceptance; and if `r_d(1) > 0.54`, then `alpha* > 1`, so speculation cannot win at **any** `alpha <= 1`.
- **`K = 2` (3-token verify):** solve `1 + alpha + alpha^2 = r_v(3) + r_d(2)`, giving `alpha* = (-1 + sqrt(4 * (r_v(3) + r_d(2)) - 3)) / 2`. If `r_v(3) + r_d(2) > 3`, no `alpha <= 1` breaks even. If `r_v(3) + r_d(2) <= 1`, even `alpha = 0` breaks even.
- If `alpha*` computed this way is `<= 0`, speculation breaks even even with no accepted drafts (only possible if the multi-row pass plus drafting costs no more than one single-token step).
- Use the same clock for all three terms (GPU `GPUEndTime - GPUStartTime` of the command buffer, with wall time as a cross-check). Round-trip overhead outside the GPU timestamps must be added to `T_draft` or `T_verify`.

### 6.0a Sensitivity of `alpha*` to measured ratios (formula evaluation, not a measurement)

The tables evaluate the §6.0 formula on hypothetical ratios. They are **not** measured values for our engine; `r_v` and `r_d` for our kernels are `PENDING_M1` until §9 runs. `IMPOSSIBLE (>1.0)` means no acceptance rate can make speculation break even.

**`K = 1`, 2-token verify: `alpha* = r_v(2) + r_d(1) - 1`**

| r_v(2) \ r_d(1) | 0.05 | 0.10 | 0.15 | 0.20 | 0.30 |
|---:|---:|---:|---:|---:|---:|
| 1.05 | 0.10 | 0.15 | 0.20 | 0.25 | 0.35 |
| 1.15 | 0.20 | 0.25 | 0.30 | 0.35 | 0.45 |
| 1.25 | 0.30 | 0.35 | 0.40 | 0.45 | 0.55 |
| 1.35 | 0.40 | 0.45 | 0.50 | 0.55 | 0.65 |
| 1.46 | 0.51 | 0.56 | 0.61 | 0.66 | 0.76 |
| 1.60 | 0.65 | 0.70 | 0.75 | 0.80 | 0.90 |

**`K = 2`, 3-token verify: `alpha* = (-1 + sqrt(4 * (r_v(3) + r_d(2)) - 3)) / 2`**

| r_v(3) \ r_d(2) | 0.05 | 0.10 | 0.15 | 0.20 | 0.30 |
|---:|---:|---:|---:|---:|---:|
| 1.05 | 0.0916 | 0.1325 | 0.1708 | 0.2071 | 0.2746 |
| 1.15 | 0.1708 | 0.2071 | 0.2416 | 0.2746 | 0.3367 |
| 1.25 | 0.2416 | 0.2746 | 0.3062 | 0.3367 | 0.3944 |
| 1.35 | 0.3062 | 0.3367 | 0.3660 | 0.3944 | 0.4487 |
| 1.46 | 0.3718 | 0.4000 | 0.4274 | 0.4539 | 0.5050 |
| 1.60 | 0.4487 | 0.4747 | 0.5000 | 0.5247 | 0.5724 |

For `K = 1`, the impossibility line is `r_d(1) > 2 - r_v(2)`: `r_v(2) = 1.46` gives `r_d(1) > 0.54`; `r_v(2) = 1.60` gives `r_d(1) > 0.40`. For `K = 2`, impossibility starts at `r_d(2) > 3 - r_v(3)`. None of the grid cells above is impossible, but at `r_v = 1.46` to `1.60` the `K = 1` requirement is `alpha* = 0.51` to `0.90`, far above the retracted 1.7%.

**Hard gate: DO NOT train or source an EAGLE drafter (or wire an MTP head) until `T_verify(1)`, `T_verify(2)` and `T_verify(3)` are measured, first as `CI_MEASURED_M1` on the `macos-15` runner for a relative-ratio sanity check and then as bare-metal `MEASURED_M1` on the 16 GB M1, and until `r_v(K+1) + r_d(K)` leaves a realistic `alpha*` margin** for the target model, context and verify mode (sequential or batched). "Realistic margin" means the `alpha*` from §6.0, using a measured or explicitly stated upper bound on `T_draft(K)`, is at or below an acceptance rate already shown for that drafter class on similar workloads; otherwise speculation stays off.

### 6.1 Model (byte-model terms kept for reference only)

### 6.1 Model
- `alpha`: per-draft acceptance probability, assumed constant and independent across draft positions (standard approximation).
- Expected emitted tokens per round: `E[tokens] = sum_{i=0}^{K} alpha^i = (1 - alpha^{K+1}) / (1 - alpha)`.
- `T_1`: time of one single-token decode step. `C = T_round / T_1`: cost of one speculative round relative to one single-token step.
- Speedup `S = E[tokens] / C`. Break-even `alpha*` solves `E[tokens] = C`. If `C >= K + 1`, no `alpha <= 1` breaks even.
- Bandwidth-bound time model: `T` proportional to bytes read, same achieved bandwidth. Bands 67% / 54% / 43.6% of 68.25 GB/s scale all terms equally, so **`alpha*` does not depend on the bandwidth band** in the pure byte model. Bands matter only when a part becomes compute-bound (§6.4) or dispatch-bound.
- Drafter cost: `K` drafter steps, each reading the 25.93 MiB drafter once: `C_d = K * 27,189,576 / B_1`, where `B_1` is single-step bytes.

### 6.2 Dense targets (RETRACTED bandwidth-only table, kept for audit trail only)

**Every `alpha*` in the table below is RETRACTED.** It assumes verify time is proportional to bytes read and ignores per-row GPU compute, activation traffic, attention and synchronization (§6.0). Do not use these values for any decision. Replace them with §6.0 evaluated on measured `T_verify(1,2,3)` and `T_draft(K)` from §9.
Single-step bytes `B_1 = W + kv_per_token * L_ctx`.
- **Weight and KV reuse across rows** (R-row GEMM reads each weight once; row-batched attention reads KV once): verify cost `= B_1`, so `C = 1 + C_d`.
- **No KV reuse** (each row re-reads KV, weights still read once): `C_v = (W + R * kv * L_ctx) / B_1`.
- Multi-row Q4 GEMM arithmetic intensity is `3.5556 * R` FLOPs/byte, which stays below the 76.19 ridge for `R <= 21`. Verify stays bandwidth-bound.

| Target | Context | K | C (reuse) | **alpha* (reuse)** | C (no KV reuse) | alpha* (no KV reuse) |
|---|---:|---:|---:|---:|---:|---:|
| Qwen2.5-0.5B-Instruct-4bit (FP32 KV) | 512 | 2 | 1.1871 | **0.1612** | 1.2737 | 0.2237 |
| Qwen2.5-0.5B-Instruct-4bit (FP32 KV) | 512 | 3 | 1.2807 | **0.2210** | 1.4106 | 0.2966 |
| Qwen2.5-0.5B-Instruct-4bit (FP32 KV) | 512 | 4 | 1.3743 | **0.2735** | 1.5475 | 0.3576 |
| Qwen2.5-0.5B-Instruct-4bit (FP32 KV) | 4096 | 3 | 1.2154 | **0.1781** | 2.0129 | 0.5480 |
| Qwen3-0.6B-4bit (FP32 KV) | 512 | 2 | 1.1201 | **0.1084** | 1.6388 | 0.4428 |
| Qwen3-0.6B-4bit (FP32 KV) | 512 | 3 | 1.1801 | **0.1531** | 1.9582 | 0.5295 |
| Qwen3-0.6B-4bit (FP32 KV) | 512 | 4 | 1.2402 | **0.1939** | 2.2776 | 0.5932 |
| Qwen3-0.6B-4bit (FP32 KV) | 4096 | 3 | 1.0640 | **0.0601** | 3.2748 | 0.8679 |
| Qwen3-8B-4bit (FP16 KV) | 512 | 3 | 1.0188 | **0.0185** | 1.0711 | 0.0664 |
| Qwen3-8B-4bit (FP16 KV) | 4096 | 2 | 1.0112 | **0.0111** | 1.2596 | 0.2139 |
| Qwen3-8B-4bit (FP16 KV) | 4096 | 3 | 1.0168 | **0.0165** | 1.3894 | 0.2850 |
| Qwen3-8B-4bit (FP16 KV) | 4096 | 4 | 1.0224 | **0.0219** | 1.5192 | 0.3450 |

Byte bases: Qwen2.5-0.5B `W = 277,996,288`, FP32 KV `24,576 B/ctx token`; Qwen3-0.6B `W = 335,372,288`, FP32 KV `229,376 B/ctx token`; Qwen3-8B `W = 4,257,669,824`, FP16 KV `147,456 B/ctx token` (`bounds.md`).

Reading (historical; the `alpha*` values are retracted, see above):
- With reuse, `alpha*` is small, especially for large dense targets where the drafter is a tiny fraction of `B_1`. The real risk for small models is **fixed overhead** (extra dispatches, command-buffer round trips), which the byte model ignores. Small models in CI run at about 10 to 15 ms per token GPU time (`CI_MEASURED_M1`), and their weight traffic alone would take about 6 to 7 ms at 45.7 GB/s, so overhead is a real share. Add measured overhead `o` as `C = 1 + C_d + o`.
- Without KV reuse, Qwen3-0.6B at 4K is dominated by its FP32 KV (73.7% of `B_1`), and `alpha*` rises to 0.87 at `K=3`. Row-batched attention that reads KV once is therefore **required** for Qwen3-0.6B at long context.
- The Qwen3-0.6B FP32 KV size (229,376 B per context token) also makes its 4K single-step traffic 1.275 GB, which is why speculation looks cheap there only if KV is reused.

### 6.3 MoE target: DeepSeek-V2-Lite (byte-model sketch, `PROJECTED, PENDING_M1`; not a decision basis)

The same objection applies to this byte model: it omits per-row compute and overhead. Treat it only as a qualitative note that expert union raises verify cost, and replace its `alpha*` values with §6.0 once DS `T_verify(1,2,3)` is measured.
Bytes per single step: `B_1 = W_nonrouted + W_routed + kv * L_ctx`, with `W_nonrouted = 620,022,016 B`, routed experts `6 * 26 * 4,866,048 = 759,103,488 B` per token (one expert evaluation = `3 * 2048 * 1408` weights at 4.5 bpw = 4,866,048 B), total non-KV `1,379,125,504 B` (`bounds.md`).

Verification of `R` rows at a MoE layer reads the **union** of routed experts over the rows, `U(R)` distinct experts. Define `u_bar(R) = U(R) / (6 R)`.
- Dedup (grouped) expert kernel cost: `U(R) * 26 * 4,866,048 / r(R)` bytes-equivalent, where `r(R) = BW_dedup(R) / BW_single` (LP-013).
- Per-slot kernel cost: `R * 759,103,488` (each row reads its own 6 experts at single-row bandwidth).
- Engine uses the cheaper of the two: dedup wins iff `u_bar(R) < r(R)`.
- Scenarios for `U(R)`: **uniform** independent routing `U(R) = 64 (1 - (1 - 6/64)^R)` (R=3: 16.3652; R=4: 20.8310; R=5: 24.8781); **identical rows** `U = 6`; **disjoint rows** `U = 6R`.
- KV: counted once with row-batched attention (reuse) — the primary column — and `R` times without reuse.

`C = (W_nonrouted + routed_cost + kv_cost + K * 27,189,576) / B_1`.

**K = 3 (R = 4), `alpha*` (`PROJECTED, PENDING_M1`):**

| KV format | Context | Routing | r(4) | KV reuse | C | **alpha*** | Expert kernel chosen |
|---|---:|---|---:|---|---:|---:|---|
| Latent FP16 (`#9`) | 512 | identical | 1.00 | yes | 1.0585 | **0.0552** | dedup |
| Latent FP16 (`#9`) | 512 | identical | 0.47 | yes | 1.6721 | **0.4207** | dedup |
| Latent FP16 (`#9`) | 512 | uniform | 1.00 | yes | 2.4035 | **0.6656** | dedup |
| Latent FP16 (`#9`) | 512 | uniform | 0.47 | yes | 2.6909 | **0.7395** | per-slot |
| Latent FP16 (`#9`) | 4096 | identical | 1.00 | yes | 1.0541 | **0.0514** | dedup |
| Latent FP16 (`#9`) | 4096 | identical | 0.70 | yes | 1.2701 | **0.2143** | dedup |
| Latent FP16 (`#9`) | 4096 | identical | 0.47 | yes | 1.6223 | **0.3993** | dedup |
| Latent FP16 (`#9`) | 4096 | identical | 1.00 | no | 1.3078 | **0.2378** | dedup |
| Latent FP16 (`#9`) | 4096 | uniform | 1.00 | yes | 2.2996 | **0.6365** | dedup |
| Latent FP16 (`#9`) | 4096 | uniform | 0.47 | yes | 2.5658 | **0.7084** | per-slot |
| Latent FP16 (`#9`) | 4096 | uniform | 0.47 | no | 2.8195 | **0.7700** | per-slot |
| Latent Q4_G64 (`#11`) | 4096 | identical | 1.00 | yes | 1.0572 | **0.0541** | dedup |
| Latent Q4_G64 (`#11`) | 4096 | identical | 0.47 | yes | 1.6579 | **0.4147** | dedup |
| Latent Q4_G64 (`#11`) | 4096 | uniform | 1.00 | yes | 2.3739 | **0.6575** | dedup |
| Latent Q4_G64 (`#11`) | 4096 | uniform | 0.47 | yes | 2.6552 | **0.7308** | per-slot |
| Latent Q8_G64 (`#11`) | 4096 | uniform | 0.47 | yes | 2.6230 | **0.7228** | per-slot |
| Latent MXFP4_G32 (`#11`) | 4096 | uniform | 0.47 | yes | 2.6573 | **0.7313** | per-slot |
| Decompressed FP16 | 512 | identical | 1.00 | yes | 1.0536 | **0.0509** | dedup |
| Decompressed FP16 | 4096 | identical | 1.00 | yes | 1.0325 | **0.0315** | dedup |
| Decompressed FP16 | 4096 | identical | 1.00 | no | 2.3852 | **0.6606** | dedup |
| Decompressed FP16 | 4096 | uniform | 1.00 | yes | 1.7796 | **0.4641** | dedup |
| Decompressed FP16 | 4096 | uniform | 0.47 | yes | 1.9392 | **0.5229** | per-slot |
| Decompressed FP16 | 4096 | uniform | 0.47 | no | 3.2919 | **0.8713** | per-slot |

Other K, latent FP16 KV, 4K, KV reuse: K=2 identical r=1.00 `alpha* = 0.0349`; K=4 identical r=1.00 `0.0673`. K=4 uniform r=1.00 with latent Q4_G64: `C = 2.8814`, `alpha* = 0.7202`; with r=0.47: `C = 3.3361`, `alpha* = 0.7961`.

Reading:
- **Expert union dominates DS.** Routed experts are 55% of DS non-KV bytes. With uniform routing, 4 rows touch about 20.8 of 64 experts instead of 6, so verify costs more than 2.3 single steps before drafting, and `alpha*` is about 0.64 to 0.77.
- **Dedup bandwidth matters when rows share experts.** With identical routing, `U = 6`, and a low `r(4) = 0.47` raises `alpha*` from about 0.05 to about 0.40. With uniform routing, `u_bar(4) = 0.8680`, so dedup wins only if `r(4) > 0.868`; otherwise per-slot reads are cheaper.
- **KV format matters less for DS latent KV** (latent KV is 8.5% of 4K traffic for FP16 latent and 3.2% for Q4_G64), except for decompressed FP16 KV without reuse (45.1% of 4K traffic), where no-reuse raises `alpha*` sharply.
- Real `U(R)` for trained MTP/EAGLE drafts is unmeasured. Draft tokens that continue the same text plausibly route more alike than uniform, but this must be measured on the real router (`PENDING_M1`).

### 6.4 Roofline: FP16 vs quantized KV, R-row attention
| KV format | AI per row (FLOPs/byte) | R=4 AI | Bound at 4 rows |
|---|---:|---:|---|
| FP16 latent (`#9`) | about 1.89 | about 7.56 | bandwidth-bound (far below 76.19) |
| Decompressed FP16 | about 1.0 | about 4.0 | bandwidth-bound |
| Q4_G64 latent (`#11`) | 83.6923 | 334.7692 | compute-bound vs 76.19 ridge; compute/memory time ratio 2.944 at 67%, 2.373 at 54%, 1.916 at 43.6% bandwidth (`bounds.md`) |

For Q4_G64 latent KV, 4-row attention costs about 2.9x its KV-read time at 67% bandwidth, but that KV is only 3.23% of 4K DS traffic, so the added round cost is about `0.0323 * (2.944 - 1) = 0.063` of `T_1` when KV is read once. This lifts `C` slightly and is second-order compared with expert union. FP16 latent and FP32/FP16 dense KV attention stay bandwidth-bound at `R <= 5`.

### 6.5 Workload gate
Because `#15` lost 72.5% of its lookup gain on held-out traffic, speculation must be disabled when it does not pay: keep a rolling mean of `a` over the last 16 rounds; if `E[tokens] = 1 + mean(a) < C_measured * 1.05`, switch to single-token decode for the next 16 rounds, then probe again with one speculative round. `C_measured` comes from GPU timestamps of speculative and single-token rounds.

---

## 7. Physical 16 GB M1 verification plan

All items `PENDING_M1` until run on Apple hardware. Label CI runs `CI_MEASURED_M1` and bare-metal runs `MEASURED_M1`.

1. **Build:** `make m1` in `/workspace/engine/`; add flags `--spec off|eagle|mtp`, `--spec-k K`, `--spec-drafter <dir>`, `--spec-split-cb`.
2. **Correctness (lossless) gates, per model (Qwen2.5-0.5B-Instruct-4bit, Qwen3-0.6B-4bit first):**
   - Greedy token ids with speculation **identical** to `--spec off` for at least 200 generated tokens per prompt, on the same prompt set used for the mlx-lm float32 parity check (run 51485162701: logit `rel_l2 <= 0.005`, 200/200 greedy tokens). Then also identical to `mlx-lm (float32)` greedy.
   - Per-row verification logits **bitwise equal** to single-row logits on the same prefixes (§5.3). Record mismatches with row index, position and top1-top2 gap.
   - Forced-rejection tests: drafts crafted to be rejected at positions 1, 2, ..., K, and all accepted; after each round compare KV slots `[0, pos)` bitwise against the single-token path, for FP32 KV and, when wired, Q8_G32 and `#11` formats.
   - EOS and length-limit edges: EOS inside an accepted prefix; `max_new_tokens` reached mid-round; `pos + K` near `max_seq`.
3. **Acceptance metrics:** per round `a = n_accepted` drafts, histogram of `a`, mean emitted tokens per round `1 + mean(a)`, per-position acceptance `alpha_i`, split by workload (JSON, math, code, prose, multilingual), since YouxAI's gains varied strongly by workload.
4. **Cost metrics:** GPU ms per speculative round vs per single-token step (`GPUEndTime - GPUStartTime`), dispatch counts, command-buffer round trips, drafter ms per step.
5. **MoE metrics (when DS runs):** measured `U(R)` and `u_bar(R)` per verify pass; LP-013 `r(R) = BW_dedup(R) / BW_single` for `R = K+1` in {2, 3, 4, 5}; chosen expert kernel.
6. **Throughput:** net tok/s = emitted tokens / decode wall time, speculation on vs off, alternating warm-to-warm trials, at contexts 512 and 4096, `K` in {2, 3, 4}. Report speedup and compare with the analytical `S = E[tokens]/C`. Promotion needs N >= 256 tokens and CoV < 5% over 20 runs across 2 days (`STATUS.md`).
7. **Memory:** peak resident memory with drafter and speculative buffers, checked against 10.7 GB (default wired limit) and 11.5 GB (ledger ceiling).
8. **Decision rule:** ship speculation for a (model, workload) pair only if lossless gates pass and measured net tok/s is higher than single-token decode with CoV < 5%; otherwise keep the workload gate (§6.5) turning it off.

---

## 8. Open items
- No EAGLE drafter or MTP head exists in the workspace for the current checkpoints; drafter availability blocks any measurement.
- Real acceptance `alpha` for EAGLE/MTP drafts on these models is unmeasured.
- Real DS expert union `U(R)` across drafted rows and LP-013 `r(R)` on base M1 are unmeasured.
- Bitwise identity of `R`-row kernels with 1-row kernels must be proven per kernel during implementation.


---

## 9. Benchmark plan: measured `T_verify(1)`, `T_verify(2)`, `T_verify(3)`

Patch: `/workspace/custom-algo-lab/specs/verify_k123_bench.patch`. It is **not applied**. It only adds files and Makefile targets; it does not change `engine_host.mm`, any existing `.metal` shader, or `.github/workflows/m1-ci.yml`.

### 9.1 What the engine does today (read from source)
- `q4_gemv_apple7.metal` kernels `q4_g64_gemv_f16`, `q4_g64_gemv_bias_f16` and `q4_g64_gemv_f32` compute `y[M] = W[M, K] * x[K]` for **one** activation vector. Here `M` is the number of output rows (weight rows), not tokens. There is no multi-token (`R = 2, 3`) path.
- `run_e2e_q4_metal` in `engine_host.mm` encodes one token per command buffer: RMSNorm, Q/K/V Q4 GEMV (plus F16 bias on Qwen2.5), optional Qwen3 Q/K RMSNorm, `rope_kv_append_f32`, `decode_attn_f32`, O GEMV, fused residual + RMSNorm, gate/up GEMV, `silu_mul_f16`, down GEMV, residual add, final RMSNorm, and the FP32-output Q4 LM head. KV is FP32. GPU time is `GPUEndTime - GPUStartTime`.
- `rmsnorm_f16_f32` uses one threadgroup and no threadgroup-position input; `rope_kv_append_f32` and `decode_attn_f32` use `tg_id.x` for the head. So elementwise and attention kernels can be run per row on row `t` of a `[R, dim]` buffer by binding a buffer offset of `t * dim`, without new kernels. The benchmark uses exactly that.

### 9.2 Files added by the patch
| File | Content |
|---|---|
| `engine/q4_gemv_verify_k123.metal` | Benchmark-only kernels `q4_gemv_verify_k123_f16`, `q4_gemv_verify_k123_bias_f16`, `q4_gemv_verify_k123_f32`. Same tiling as the 1-row GEMV (16 output rows per threadgroup, `(32, 4)` threads, 0 B threadgroup memory). Each Q4 block is loaded once and applied to `R` in {1, 2, 3} activation rows held in registers (`R * 4` accumulators). Per (row, output) the `fma` sequence and the single `simd_sum` are copied from the 1-row kernels. |
| `engine/verify_k123_bench.mm` | Standalone harness. Flags: `--mode kernel\|model\|all`, `--model DIR` (repeatable), `--ctx 512,2048,4096`, `--iters N` (default 50), `--warmup N` (default 10), `--label CI_MEASURED_M1\|MEASURED_M1`. |
| `engine/Makefile` | Adds `m1-verify-k123` (macOS build) and `verify-k123-check` (Linux static syntax checks); adds `verify_k123_bench` to `clean`. |

### 9.3 Measurements
**(a) Kernel level** (`--mode kernel`), synthetic Q4 weights, shapes (`M_out x K_in`):
- Qwen2.5-0.5B: Q/O `896x896` (bias kernel), K/V `128x896` (bias kernel), gate/up `4864x896`, down `896x4864`, LM head `151936x896` (FP32 out).
- Qwen3-0.6B: Q `2048x1024`, K/V `1024x1024`, O `1024x2048`, gate/up `3072x1024`, down `1024x3072`, LM head `151936x1024`.
- Qwen3-8B: Q/O `4096x4096`, K/V `1024x4096`, gate/up `12288x4096`, down `4096x12288`, LM head `151936x4096`. No 8B checkpoint download is needed.
- For each shape and `R` in {1, 2, 3}: `seq` = `R` sequential dispatches of the existing 1-row kernel; `k123` = one dispatch of the batched kernel. Small shapes repeat the work several times inside one command buffer (`inner` 20, 5 or 2) and report per-repeat time.
- Correctness: `VK123_CHECK|level=kernel` compares `k123` output with `seq` output bitwise for every `R`.

**(b) Full model** (`--mode model`), real checkpoints `Qwen2.5-0.5B-Instruct-4bit` and `Qwen3-0.6B-4bit`, contexts `pos = 512` and `pos = 4096`, FP32 KV:
- One command buffer per sample encodes the full step for `R` tokens at positions `ctx .. ctx+R-1`, including RMSNorm, RoPE, attention/KV reads, FFN and LM head logits for all `R` rows.
- `seq` = the existing single-token chain encoded for each row (layer by layer, rows in causal order). This is what exists today: weights and KV are read once per row.
- `hybrid` = strict producer-before-consumer stages per layer: (1) pre-attention RMSNorm for all `R` rows; (2) batched Q, K, V over all rows; (3) per row in causal order, QK-norm, RoPE + KV append at `ctx + t`, attention over slots `[0, ctx + t]`; (4) batched O over all rows; (5) fused residual + post-attention RMSNorm per row; (6) batched gate and up; (7) SiLU-mul per row; (8) batched down; (9) residual add per row. Then final RMSNorm for all rows, then the batched LM head. Each batched projection is submitted only after all `R` rows finished its producer op. Weights are read once per projection; KV is still read once per row because no row-batched attention kernel exists yet.
- **Fix history:** the first revision dispatched each batched projection at row `t == 0` inside the per-row loop, before rows `1..R-1` had produced their inputs, so rows `1+` read stale or zero data for `R > 1`. Skeptic's audit found this; the staged schedule above replaces it.
- KV slots `[0, ctx)` are filled with deterministic pseudo-random values, and the `R` input rows are real embedding rows. Timing does not depend on token values; this avoids a 4096-step prefill.
- Correctness: `VK123_CHECK|level=model` is printed for every model, context and `R` in {1, 2, 3}. It compares `seq` and `hybrid` logits bitwise and reports max abs difference and argmax mismatches per row. Status is `PASS` only on zero bitwise mismatches, otherwise `FAIL`; any `FAIL` (kernel or model level) or load error makes the harness exit non-zero. **Mandatory gate: `VK123_CHECK|level=model` must be `PASS` for `R=2` and `R=3` on every model and context before any `VK123_MODEL` timing is used.**
- Baseline: `T_verify(1)` is the `seq` mode at `R = 1`, which is the existing single-token chain. `r_v(R) = T(mode, R) / T(seq, 1)`, reported for GPU median and wall median.

**Timing method:** warmup samples discarded; `N` samples; median and p90 of GPU ms (`GPUEndTime - GPUStartTime`) and of host wall ms (steady clock around `commit` + `waitUntilCompleted`). In the full-model run, `(mode, R)` combinations are interleaved round-robin sample by sample.

**`T_draft(K)`:** not measured by this patch, because no drafter exists. Until one does, use an explicit stated value and label it, for example a drafter-size byte estimate divided by measured achieved bandwidth **plus** measured per-step dispatch overhead; the gate in §6.0a needs an upper bound.

### 9.4 Commands
Linux check (done on the box, see §9.5):
```
cd /workspace/engine && git apply --check ../custom-algo-lab/specs/verify_k123_bench.patch
git apply ../custom-algo-lab/specs/verify_k123_bench.patch && make verify-k123-check
```

`macos-15` CI (virtualized Apple Silicon runner), after applying the patch on a branch:
```
cd engine && make m1-verify-k123
./verify_k123_bench --mode kernel --warmup 10 --iters 50 --label CI_MEASURED_M1 | tee ../ci_logs/vk123_kernel.txt
./verify_k123_bench --mode model --model ../checkpoints/Qwen2.5-0.5B-Instruct-4bit --model ../checkpoints/Qwen3-0.6B-4bit --ctx 512,2048,4096 --warmup 10 --iters 50 --label CI_MEASURED_M1 | tee ../ci_logs/vk123_model.txt
grep 'VK123_CHECK|level=model' ../ci_logs/vk123_model.txt   # every line, especially R=2 and R=3, must end in status=PASS
grep -E 'VK123_(CHECK|KERNEL|MODEL)' ../ci_logs/vk123_*.txt
```
Suggested optional CI step (not added by the patch, to avoid workflow collisions): run the three lines above and upload `ci_logs/vk123_*.txt` with the `CI_MEASURED_M1` artifact.

Bare-metal 16 GB M1: same commands with `--label MEASURED_M1`, on an idle machine, repeated on 2 days.

**Caveat:** `macos-15` GitHub runners are virtualized Apple Silicon. Their absolute ms and possibly their ratios differ from a bare-metal base M1, so `CI_MEASURED_M1` ratios are a sanity check only. The break-even decision uses bare-metal `MEASURED_M1`.

### 9.5 Status of the patch (Dec 23, 2026, revised after Skeptic audit)
- `git apply --check` against the current repo (`main @ dfc36ae`): clean.
- Linux static checks on the patched tree: `make verify-k123-check` (clang++) passed for the new shader (MSL stub, `-Wall -Wextra -Werror`) and the new host (GNUstep stub, `-Wall -Wextra -Werror`); existing `check-metal` and `check-host` still pass.
- Not compiled with the Apple Metal compiler and not run on any GPU, so the staged hybrid schedule is verified by inspection only; the `R=2,3` model checks have not been executed. All `T_verify` numbers are `PENDING_M1`.
- Limits: `hybrid` still reads KV once per row (no row-batched attention), and sequential/row-offset dispatches add per-row dispatch overhead. Both make measured `r_v` an upper bound on a fully batched verify, which is the conservative direction for the gate.
