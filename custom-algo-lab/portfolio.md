# Wave 5 Custom Algorithm Lab — Portfolio & Gate Ledger (`portfolio.md`)

**Owner:** Algorithm Chief (AL-0)  
**Project:** Apple M1 16 GB Local LLM (68.25 GB/s theoretical bandwidth; target 50–100 tok/s, 4K operating context)  
**Last updated:** 2026-12-23 (America/Detroit)  
**Primary target:** DeepSeek-V2-Lite-Chat-4bit-mlx (`DS`)  
**Secondary dense reference:** Qwen3-8B-4bit (`Qwen`)

---

## Gate Verdicts

```text
GATE A1 | PASS | evidence: /workspace/custom-algo-lab/bounds.md (single-number 2K & 4K byte-bound caps for all 8 seeds + separate KV ceiling; no code written; grounded in mlx-lm 0.32.2 decompressed KV) | survivors: AL-2 [#1 Ternary 1.58-bit, #2 2:4 Sparsity, #3 Low-Rank Binary (conditional on quality pre-check)], AL-3 [#8 Layer Skip, #5 Adaptive top-K MoE, #6 Retrieval Skip (Qwen only / parked on DS@4K)] | killed: #4 Tropical Attention (0.0%), #7 Cross-Request KV Reuse (0.0%), #6 Retrieval Skip on DS@2K (0.0%) | next: unlock AL-2 & AL-3 once AL-4 confirms heldout seal; add Candidate #9 (Absorbed Latent MLA KV Cache) for AL-1 bound addendum & AL-3 Priority #1
```

---

## 1. Official Module A1 Portfolio Table (SURVIVE vs KILL)

Kill rule enforced: any mechanism with Deriver decode cap `< 5%` on the primary target (`DS`) is **KILLED** before prototype code is written. Caps below are single-number decode tok/s improvement ceilings (`B_base / B_new - 1`) at unchanged achieved bandwidth from `bounds.md`.

| # | Mechanism | Class | Assigned Owner | DS 2K / 4K Cap | Qwen 2K / 4K Cap | Ruling | Priority & Conditions |
|---|---|---|---|---|---|---|---|
| 1 | LUT / bit-serial 1.58-bit GEMV (EXP-010 layout: 1.74 bpw DS / 1.72 bpw Qwen) | Arithmetic | **AL-2** | **65.8% / 44.4%** | **112.4% / 98.5%** | **SURVIVE** | **AL-2 Priority #1.** Best realistic weight-byte lever; must clear AL-4 quality gate (dPPL ≤ +3%, D_KL ≤ 0.035) under post-training ternarization. |
| 2 | 2:4 structured sparsity on decoder linears (3.50 bpw incl. index + group metadata) | Arithmetic | **AL-2** | **16.8% / 12.5%** | **23.5% / 21.7%** | **SURVIVE** | **AL-2 Priority #2 (fallback).** Mutually exclusive with #1 and #3 (same linear bytes). Lower ceiling on M1 (no 2:4 HW), lower quality risk than #3. |
| 3 | Low-rank binary factorization (`1.125 bpw`, `r = min(m,k)/2`) | Arithmetic | **AL-2** | **104.8% / 65.7%** | **235.6% / 192.8%** | **SURVIVE (CONDITIONAL)** | **AL-2 Priority #3 (quality-gated).** Highest byte ceiling, highest quality risk. Must pass fast dPPL/D_KL feasibility check before kernel investment; kill early if quality collapses. |
| 4 | Tropical (min-plus) attention | Arithmetic | — | 0.0% / 0.0% | 0.0% / 0.0% | **KILL** | **Anti-pattern: FLOPs-only on bandwidth-bound decode** (AI = 1.0–4.0 FLOPs/byte vs 76.19 FP16 ridge). Reads identical KV & weight bytes. |
| 5 | Adaptive top-K MoE (`K_avg` floor = 3 of 6 routed) | Structural | **AL-3** | **24.2% / 17.8%** | 0.0% / 0.0% (dense) | **SURVIVE** | **AL-3 Priority #3 (DS MoE only).** Composes multiplicatively with AL-2 weight formats on routed-expert bytes. |
| 6 | Retrieval-augmented skip (lossless verified speculation, `γ=3, α=0.5, τ=1.875`) | Structural | **AL-3** (Qwen only) | **0.0% / 7.3%** | **87.5% / 87.5%** | **KILL on DS @ 2K** (PARKED on DS @ 4K; SURVIVE on Qwen) | Killed on DS @ 2K (`-4.6%` net from 3.47× routed-expert union). DS @ 4K 7.3% cap relies on optimistic `α=0.5` (realistic prose `α=0.2–0.3` drops below 5%); do not spend DS effort unless expert-locality is solved or dense-Qwen track is requested. |
| 7 | Cross-request KV cache reuse | Structural | — | 0.0% / 0.0% | 0.0% / 0.0% | **KILL (for decode)** | **Anti-pattern: prefill/TTFT-only.** Reused KV is still streamed from DRAM on every steady-state decode step. |
| 8 | Dynamic layer skipping / early exit (25% layers: 7/27 DS, 9/36 Qwen) | Structural | **AL-3** | **32.2% / 32.8%** | **30.0% / 30.2%** | **SURVIVE** | **AL-3 Priority #2.** Drops both weights and KV of skipped layers (cap holds/rises with context). Must be true skipping (not full-stack LayerSkip verification) and pass AL-4 correctness gate. |
| **9 (Proposed)** | **Absorbed Latent MLA KV Cache (`576` vs `5120` FP16 elems/layer/tok)** | **Structural / Algebraic** | **AL-1 → AL-3** | **+34.8% / +66.7%** (sensitivity; pending formal A1 addendum) | n/a (GQA, not MLA) | **RECOMMEND ADD** | **Proposed AL-3 Priority #1.** Lossless representation change; cuts DS KV traffic 8.89× (`1.1325 GB → 0.1274 GB/tok` at 4K). Required to break 50 tok/s at 4K. |

---

## 2. Critical 4K Bottleneck Finding & Candidate #9 Recommendation

AL-1's primary accounting (`bounds.md` §1.3, §3, §5.2) exposes a hard physical wall on DeepSeek-V2-Lite at 4K:

- `mlx-lm 0.32.2` stores **decompressed per-head FP16 KV** (`5,120` elements/layer/token = `276,480 B/tok`), which accounts for **45.1% of per-token traffic at 4K** (`1.1325 GB/tok` for KV alone).
- At survey achieved bandwidth (~45.96 GB/s, 67.3% of the 68.25 GB/s M1 spec), clearing 50 tok/s at 4K requires `≤ 0.919 GB/tok` total. Because decompressed KV alone exceeds `0.919 GB/tok`, **no pair of the 8 seed mechanisms can reach 50 tok/s at 4K at survey efficiency** (best non-low-rank pairs project `34.85 tok/s` for `#1 + #8` and `35.02 tok/s` for `#1 + #6`; even `#3 + #8` only reaches `39.86 tok/s`).
- By contrast, switching DeepSeek-V2-Lite to an **Absorbed Latent MLA KV Cache** (`kv_lora_rank 512 + qk_rope 64 = 576` FP16 elements/layer/tok) cuts 4K KV reads from `1.1325 GB` to `0.1274 GB/tok`:
  - Latent MLA KV alone: `45.30 tok/s` ceiling / `30.51 tok/s` projected at 4K (`+66.7%` over `18.30 tok/s` baseline).
  - **Latent MLA KV (#9) + Ternary 1.58-bit (#1):** `92.95 tok/s` ceiling / **`62.59 tok/s` projected at 4K** (`68.17 tok/s` at 2K).

**AL-0 Recommendation:** **APPROVE adding Candidate #9 (Absorbed Latent MLA KV Cache)** immediately:
1. Task **AL-1** with a short A1 addendum for Candidate #9 that pins exact absorbed-attention FLOPs and arithmetic intensity (`q_nope @ W_uk^T` and `attn_out @ W_uv` per decode step at 2K/4K) to confirm decode remains bandwidth-bound (no hidden compute bottleneck) and gives exact composition numbers with `#1`, `#5`, and `#8`.
2. Assign Candidate #9 to **AL-3 (Structure Inventor)** as **Priority #1** on the DS 4K track.

---

## 3. Composition Rules (Enforced for A4)

- **No double-counting cannibalizing formats:** `#1` (Ternary), `#2` (2:4), and `#3` (Low-Rank Binary) all target the same decoder linear weights. Only one weight format can be active in a composed candidate.
- **Valid high-leverage compositions to target:**
  - **4K Primary Track:** `#9 Latent MLA KV` + `#1 Ternary 1.58-bit` (projected `62.59 tok/s` at 4K) ± `#5 Adaptive top-K` / `#8 Layer Skip`.
  - **2K Seed-Only Track:** `#1 Ternary 1.58-bit` + `#8 Layer Skip` (projected `50.82 tok/s` at 2K).

---

## 4. Anti-Pattern & Governance Controls (Active for A2–A5)

- **Held-out seal:** `/workspace/custom-algo-lab/heldout_report.md` records pre-A2 seal intact as of `2026-12-23 02:00:51 PM EST` (`MANIFEST.sha256` SHA-256 `b27eb2695425e1c2fe7e2fe8f5f0efa81627d5096f56821bfb896220e2f0a138`, 7/7 files OK, 15/15 self-tests PASS). AL-2 and AL-3 are strictly forbidden from reading `/workspace/custom-algo-lab/heldout/`.
- **Hard kill rules enforced by AL-0 at A5:**
  - Held-out delta `< 5%`, `≤ 0%`, or 95% CI lower bound `≤ 0%` → **KILL**.
  - Shrinkage `(Δ_in - Δ_heldout) / Δ_in > 50%` → **KILL**.
  - Correctness failure (`atol/rtol > 1e-2`, `D_KL > 0.035`, `top-1 < 88%`, `dPPL > +3%`, degenerate loops, or failed needle/dependency checks) → **KILL**.
  - Hardware mismatch (non-base M1 16 GB), `N < 256` tokens, `< 20` runs across `< 2` calendar days, or `CoV ≥ 5%` → **REJECT / NO PROMOTION**.
- **Anti-patterns policed:** No FLOPs-only decode claims, no prefill-only TTFT claims counted as decode, no synthetic/cherry-picked prompt benchmarks, no unverified quality-destructive compression.
