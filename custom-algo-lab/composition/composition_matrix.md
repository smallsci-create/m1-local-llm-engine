# Wave 5 Module A4 — Composition & Hybrids: Composition-Interference Matrix

**Author:** Structure Inventor (AL-3) · **Target:** DeepSeek-V2-Lite-Chat-4bit-mlx (DS) · **Date:** 2026-12-23 (America/Detroit)

## Provenance

| Field | Value |
|---|---|
| origin | **CUSTOM** (new pairwise composition experiments; reuses read-only: #9 absorbed_mla.py, #8 dynamic_layer_skip.py incl. ds_model/LayerSkipInstrumentation, #5 adaptive_topk_moe.py routers/MoELayerSim, AL-2 #1 group-160 absmean ternary rule from ternary_lut_gemm.h as a NumPy port, Builder B EXP-005 budget_C/budget_experts/fake_quant_4bit) |
| mechanism_novel | **YES** (interference measurements and composition rules) |
| hardware_timings | **PENDING_M1** — no M1 timing or tok/s is reported. All "caps" are byte-bound ceilings B_ref / B_new − 1 at unchanged bandwidth, not measured speedups. |
| heldout | not read, listed or touched. queue.tsv not touched; no EXPs registered. |

## What was measured (and its limits)

All quality numbers come from **random-weight NumPy surrogates** on this Linux box, with fixed seeds:
- Pairs 1–2: pre-norm MLA decoder stacks using #9's exact absorbed-MLA algebra (verified equal to #9's absorbed and decompressed references) and DS MLA aspect ratios. Pair 1: 8 layers, hidden 512. Pair 2: 27 layers, hidden 256. Layer 0 is dense SwiGLU, later layers are a toy MoE. Q4 = MLX-style affine 4-bit, group 64 (Builder B fake_quant_4bit). Ternary = BitNet absmean, group 160, FP16 scale (AL-2 #1).
- Pairs 3–4: #5's MoELayerSim with E=64 routed + 2 shared SwiGLU experts (hidden 512, inter 352), raw softmax weights (norm_topk_prob=false, renorm="none"), synthetic "mixed" router regime.
- **Random Gaussian weights are the worst case for post-training ternarization.** Ternary D_KL/top-1 values here are therefore pessimistic upper bounds on error, not predictions for the trained checkpoint. The real quality gate (D_KL ≤ 0.035, top-1 ≥ 88%) must be run on the real DS checkpoint on M1 (**PENDING_M1**). Relative comparisons between configs on the same surrogate are the meaningful signal.
- Logit D_KL / top-1 use a fixed random LM-head proxy (hidden → 1024 or 2048 logits).

Reproduce: cd /workspace/custom-algo-lab/composition && python3 composition_matrix.py (writes composition_results.json) ; python3 test_composition.py

## Composition-Interference Matrix

Caps are vs the DS **decompressed-KV** baseline (2K 1,945,356,544 B/tok; 4K 2,511,587,584 B/tok) unless marked "vs #9".

| Pair | Interaction verdict | Exact numerical metrics (surrogate) | Byte savings & combined DS 2K / 4K | Key design rule / mitigation |
|---|---|---|---|---|
| **#9 Absorbed MLA × #1 Ternary** — (a) full ternary incl. kv_b (W_UK, W_UV) | **Interferes** (ternary kv_b) | (a) attn cos 0.3383, rel-L2 0.9327, D_KL 0.4566, top-1 0.0547. (a2) ternary **kv_b only**, rest Q4: attn cos 0.6913, rel-L2 0.7365, max-abs 2.42, D_KL **0.1845**, top-1 **0.2305**. kv_b weight cosine: Q4 0.9960, ternary **0.8880**, FP16 1.0000 | (a) 670,596,554 / 734,297,546 B/tok → cap +190.09% / +242.04% | Do **not** ternarize the absorbed kv_b. Its error enters both the attention scores (W_UK) and the values (W_UV). |
| **#9 × #1** — (b) kv_b Q4 + all other decoder linears ternary; (c) kv_b FP16 + rest ternary | **Additive** (b is the recommended safe composition) | (b) attn cos 0.4370, rel-L2 0.9027, D_KL 0.4481, top-1 0.0495. (c) cos 0.4345, rel-L2 0.9029, D_KL 0.4491, top-1 0.0521. (b) and (c) are nearly identical, so Q4 kv_b costs essentially nothing beyond the rest-ternary error. The remaining error is the surrogate's whole-stack ternary error. | (b) 690,132,940 / 753,833,932 B/tok → **+181.88% / +233.18%**. (c) 771,528,652 / 835,229,644 → +152.14% / +200.71%. Keeping kv_b at Q4 costs **+19,536,386 B/tok** vs (a): kv_b is 31,850,496 B at Q4 vs 12,314,110 B ternary. FP16 kv_b costs +100,932,098 B/tok. | Keep **kv_b at Q4 (4.5 bpw)**; ternarize q, kv_a, o, dense MLP and experts. FP16 kv_b buys nothing measurable over Q4 and costs 5× more bytes. |
| **#9 × #8 Layer skip (7/27)** — kv_lightweight_proj | **Synergistic** | Dynamic 7-of-27 per token: logit cos 0.7281, rel-L2 0.7384, D_KL 0.2661, top-1 0.1641 (skip error of #8 itself on the surrogate). Attention-distribution drift on executed (layer, query) pairs: rel-L2 0.5497 vs 0.6011 for kv_omit. **Decode-needle retention 1.017** (5 probe layers). RoPE slot-vs-absolute drift **0.0** (position error 0) | Static: 1,103,751,424 / 1,150,937,344 B/tok → +76.25% / +118.22% (vs #9: +30.72% / +30.90%). Lightweight write costs 663,552 B per skipped layer (kv_a only; 1,843,200 B with decompressed KV), 4,644,864 B for 7 layers | Use **kv_lightweight_proj** with #8 on top of #9. It keeps full KV coverage and slot count == position, so mlx-lm-style cache.offset RoPE stays correct. |
| **#9 × #8** — kv_omit | **Interferes** (dynamic skip) | Dynamic: cos 0.7271, rel-L2 0.7397, D_KL 0.2672, top-1 0.1641. **Needle retention 0.000**. With the cache.offset (slot) RoPE bug: position error up to 20 tokens; slot-vs-absolute attention drift rel-L2 **0.4215**, logit rel-L2 0.1678, D_KL 0.0138, top-1 agreement 0.7500. Static 7 layers: kv_omit and lightweight give identical outputs, and the slot bug is latent (position error 48, but skipped layers never execute at decode, so drift is 0) | Static kv_omit: 1,099,106,560 / 1,146,292,480 → +76.99% / +119.11%. Dynamic kv_omit: 1,087,215,708 / 1,122,510,776 → +78.93% / +123.75% | kv_omit is only safe for a **static** layer set. With per-token dynamic skipping it drops decode-time KV entries and breaks slot-based RoPE. If kv_omit is used, track absolute positions explicitly. |
| **#5 Adaptive Top-K (K_avg = 3.000) × #1 Ternary MoE** — shared ternary | **Additive** (errors do not compound; ternary dominates) | #5 alone: cos 0.9968, rel-L2 0.0808, D_KL 0.0013, top-1 0.9375. #1 alone: cos 0.6808, rel-L2 0.8384, D_KL 0.1388, top-1 0.3307. #5+#1: cos 0.6785, rel-L2 0.8396, D_KL 0.1392, top-1 0.3307. Compounding ratio rel-L2(#5+#1)/(rel-L2 #5 + rel-L2 #1) = **0.9134** (quadrature 0.9968). D_KL ratio 0.1392 / 0.1401 = **0.9936** (sub-additive) | Decompressed: 1,026,383,463 / 1,592,614,503 → +89.54% / +57.70%. With #9: 523,853,415 / 587,554,407 → +271.35% / +327.46% vs baseline | Errors are independent or sub-additive. But on this surrogate, ternary experts alone already fail the quality gate, so #1 needs its own real-checkpoint quality gate. |
| **#5 × #1** — routed ternary, **shared experts Q4** | **Additive**, with shared-expert cushion | cos 0.9686, rel-L2 0.2635, D_KL **0.0136**, top-1 0.7812. Routed-only rel-L2 0.8509 vs full-MoE 0.2635 → **shared cushion factor 3.23×**. (With shared experts ternary the cushion is only 1.01×.) | With #9: 679,059,152 / 742,760,144 B/tok → +186.48% / +238.14% | If ternary routed experts miss the gate, keep the 2 shared experts at Q4. That costs 253,034,496 × (1 − 0.38662) = 155,205,737 B/tok. |
| **#5 × EXP-005 MoE-Spec** — fixed C = 9 | **Additive** (mildly helpful) | Mean loaded experts per verification window (K=4): (a) static-6 naive **16.615**; (b) static-6 + C=9 **9.000**; (c) #5 naive union **9.182**; (d1) #5 + C=9 **8.318**. (d1) expert retention 0.937, mass retention 0.963 vs its own adaptive routing. vs static-6 target: cos 0.9963, D_KL 0.0014, top-1 0.9297, α proxy 0.8819 (c: 0.8785) | Q4 weights, τ = 1.875 pinned, bytes/token: (a) 1,753,751,689 / 2,055,741,577; (b) 1,239,951,087 / 1,541,940,975; (c) 1,252,251,375 / 1,554,241,263; (d1) **1,193,912,866 / 1,495,902,754** (decompressed KV) | #5 already shrinks the 4-token union from 16.6 to 9.2 experts, so a fixed C=9 rarely binds. Combining them is safe, with a small extra saving. |
| **#5 × EXP-005** — dynamic cap C_dyn = ceil(1.4·K̄_batch) | **Interferes** (double budgeting) | (d2) mean C_dyn 4.641, loaded 4.641. Expert retention **0.593**, mass retention 0.671. vs static-6 target: cos 0.9880, D_KL 0.0046, top-1 0.8724. α proxy **0.8281** vs 0.8819 for (d1) | τ = 1.875: 945,798,485 / 1,247,788,373 B/tok (decompressed) | Do not scale the cap down with K_avg. Keep **C = 9** (sized on k_max = 6) when #5 is active. The byte saving from C_dyn comes with lower expert retention and acceptance. |

Pair 4 acceptance proxy: drafts are the reference target's own greedy tokens, so α measures how much budgeting or adaptive routing changes greedy decisions. It is **not** a real draft-model acceptance rate (PENDING_M1).

## Byte accounting details (exact, no double counting)

- Ledger reproduces bounds.md exactly: non-KV 1,379,125,504; baseline 2K/4K 1,945,356,544 / 2,511,587,584; #9 1,442,826,496 / 1,506,527,488; #9+#5 4K 1,126,975,744; #9+#8 kv_omit 1,099,106,560 / 1,146,292,480.
- #5 and #1 both act on routed-expert bytes, so they **multiply**: routed bytes scale by (K_avg/6) × (1.7398/4.5) = 0.5 × 0.386622 = **0.193311**. Naive addition of the separate savings over-counts by ROUTED6 × (1 − 1/2) × (1 − 0.386622) = **232,808,605 B/tok**. Example, decompressed 4K: saved #5 379,551,744 + saved #1 772,229,942 = 1,151,781,686 naive, vs **918,973,081** actual.
- Ternary linear bytes: LINEAR_Q4 1,258,979,328 × 1.7398/4.5 = 486,749,386 B (bounds.md quotes 486,738,560 from an unrounded bpw; difference 10.8 KB, < 0.003%).

## Recommended safe Wave 5 stack (for M1 deployment when hardware is available)

**#9 absorbed latent MLA KV + #1 ternary on all decoder linears except kv_b (kv_b kept Q4) + #5 adaptive top-K (K_avg ≈ 3) + #8 dynamic layer skip with kv_lightweight_proj and absolute-position RoPE.** If speculation is used: EXP-005 with fixed C = 9.

| Stack | 2K B/tok | 2K cap vs baseline | 4K B/tok | 4K cap vs baseline | M1 tok/s |
|---|---|---|---|---|---|
| baseline decompressed | 1,945,356,544 | +0.00% | 2,511,587,584 | +0.00% | PENDING_M1 |
| #9 | 1,442,826,496 | +34.83% | 1,506,527,488 | +66.71% | PENDING_M1 |
| #9+#1 (kv_b Q4) | 690,132,940 | +181.88% | 753,833,932 | +233.18% | PENDING_M1 |
| #9+#1 (kv_b Q4)+#5 | 543,389,801 | +258.00% | 607,090,793 | +313.71% | PENDING_M1 |
| #9+#1 (kv_b Q4)+#8 lightweight | 543,527,453 | +257.91% | 590,713,373 | +325.18% | PENDING_M1 |
| **#9+#1 (kv_b Q4)+#5+#8 lightweight (recommended)** | **436,292,082** | **+345.88%** | **483,478,002** | **+419.48%** | **PENDING_M1** |
| #9+#1 (kv_b ternary)+#5+#8 lightweight (quality-unsafe on surrogate) | 421,820,685 | +361.18% | 469,006,605 | +435.51% | PENDING_M1 |

Stack skip accounting uses the static 7-layer bounds.md convention. These are byte-bound caps only. Quality gates on the real checkpoint, and all throughput, are **PENDING_M1**. The ternary quality risk (#1 on random-weight surrogates) is the dominant open question. If ternary routed experts fail the gate, the fallback is shared experts at Q4, or AL-2 #2 (2:4) in place of #1, since #1/#2/#3 are mutually exclusive.

## Files

- composition_matrix.py — all 4 experiments, stack accounting, JSON output, table printout
- test_composition.py — 21 CPU tests
- composition_results.json — full numeric results
- run_output.txt, test_output.txt — captured outputs
