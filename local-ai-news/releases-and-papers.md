# Local AI Release & Paper Tracker: First Sweep

- **Sweep date/time:** Wednesday, Dec 23, 2026, finalized ~4:35 PM EST (America/Detroit, UTC-5). Source timestamps that came in UTC were converted to EST.
- **Scope:** Hugging Face new/trending weights (MoE, hybrid SSM/linear attention, ternary/MXFP4/NVFP4/low-bit, MLX/GGUF); GitHub releases and major PRs across 9 runtime projects; arXiv cs.LG / cs.CL / cs.AR papers from roughly Dec 1–22, 2026.
- **Project target anchor:** Apple **M1 16 GB** (base M1, ~68.25 GB/s unified memory bandwidth, ~10–12 GB usable RAM, 4K operating context), aiming for **60–100 tok/s** decode on an **8B–20B total-parameter** local LLM.
- **Sources:** live Hugging Face API (`/api/models`, sort `trendingScore` / `createdAt` / search), GitHub REST API via authenticated `gh`, arXiv export API, model cards, release notes, PR descriptions.
- **Verification:** every URL in this file was checked for HTTP 200 (or a valid API hit) before finalizing. See the verification note at the end.
- **Rule used for numbers:** every figure below is quoted from the source named. "Not reported" means the source does not state it. Anything labelled **Estimate** is my own bandwidth-ceiling arithmetic, not a source figure.
- **Per-item tag (Pip's addition):** each item is marked **Informs** (useful input that fits or supports our stack) or **Challenges** (pushes against our assumptions, budget, or target). Some items do both.
- **Cross-reference with Local AI News Scout:** `/workspace/local-ai-news/` was empty when this sweep started. By the time the brief was finalized (4:33 PM EST), the Scout had written `community-feed.md` there. That file was read for cross-referencing only and not edited. See section 6.

---

## 1. Executive Summary & Breakthrough Triage (top takeaways for M1 16 GB)

1. **(Challenges)** No official source in this sweep reports 60–100 tok/s on a base M1. The Apple speeds I found were measured on M2 Pro, M3 Pro, M4 Pro, M5 Pro, or M5 Max. Treat them as upper-generation reference points, not M1 numbers.
2. **Ternary dense ~27–30B models fit in memory but decode slowly on Apple GPUs.** Loyal 6GB (27B ternary, 6.16 GB) reached only **8.26 tok/s tg64 on an M3 Pro 36 GB** after Metal TQ1_0 support landed (llama.cpp #35093). Ternary Bonsai 2.5 27B reached **30.2 tok/s tg128 on an M5 Pro** (PQ2_0). Base-M1 decode will not be faster than these, so dense ternary 27B does not look like a 60–100 tok/s path.
3. **Small-active-parameter MoE is the more promising route, but the measured Apple numbers are still short of the target on mid-tier chips.** TernaryNet T-Qwen4-35B-A3B (8.9 GB on GPU, 2.10 bpw) decoded at **25.6 tok/s on an M2 Pro 16 GB**. The draft PR llama.cpp #34663 (Metal 4, **M3+ only**) streamed Qwen4-35B-A3B IQ4_NL from SSD within an 8–10 GiB budget at **25–47 tok/s TG on an M4 Pro**, and that plugin cannot run on M1.
4. **Runtime support for ternary on Metal arrived this month.** llama.cpp merged **PTQ1_0** (group-128 ternary, 1.75 bpw, #29672, Dec 14) and **Metal TQ1_0 matmul** (#35093, Dec 20). The merged TQ1_0 Metal kernel still excludes PTQ1_0, and the PR author says decode is "trit-decode ALU-bound". The kernel work is real, but it has not yet produced fast ternary decode on Apple GPUs.
5. **The n-gram / PLE / Engram lookup tables on Qwen4-family models are large (about 11.5–21.8 GB as files) but are read from SSD row by row.** Ollama #20343 cut peak resident memory on Qwen4 NVFP4 by 30% (34.5 → 24.3 GB) on an M5 Ultra by staging these rows from host files. This matters for fitting 16 GB, though those absolute sizes are far above our budget.

**Breakthrough triage:** **No item meets the high bar** of a demonstrated, material move toward 60–100 tok/s on a base M1 16 GB. Section 5 lists the closest watch items and why each falls short.

**Bandwidth-ceiling context (Estimate, mine, not from any source):** at 68.25 GB/s, reading ~1.0 GB of active weights per token caps decode near ~68 tok/s, and ~0.7 GB per token caps it near ~97 tok/s, before overhead. So a model with ~3B active parameters needs roughly 2–2.7 effective bits per active weight to land in the 60–100 tok/s band. A dense 8B model at 4-bit (~4 GB per token) would be capped near ~17 tok/s. This is why the active-parameter count matters more than the total.

---

## 2. Hugging Face New & Trending Weights

Method: `/api/models?sort=trendingScore` (top 80), `sort=createdAt`, and searches for ternary, bitnet, 1.58, mxfp4, nvfp4, mamba, hybrid ssm, linear attention, mlx, and apple silicon. File sizes come from the API blob listing (decimal GB).

### 2.1 LoyalAI/loyal-6gb: 27B dense ternary
- **URL:** https://huggingface.co/LoyalAI/loyal-6gb
- **Created:** Dec 15, 2026, 9:51 PM EST. **Trending score:** 410. Likes 876, downloads 386,094.
- **Architecture:** Qwen3.8-27B (hybrid linear and full attention), 26.90B parameters, dense, 262K context.
- **Quant / size:** ternary decoder weights in TQ1_0 (5.13 GB), output head Q3_K (0.55 GB), embeddings Q2_K (0.42 GB). One **6.16 GB** GGUF. Weights are stored in a rotated basis (sign flip + Hadamard).
- **Runtime:** needs a llama.cpp build at the commit in `runtime/llama-cpp-base-commit.txt` plus the `runtime/llama-cpp-explicit-post.patch`.
- **Reported speed:** not on the model card. llama.cpp PR #35093 measured this GGUF: **M3 Pro 36 GB, tg64 8.26 tok/s** with Metal TQ1_0 (5.71 on CPU fallback); **M5 Pro 24 GB, tg64 ~12.5 tok/s**.
- **M1 16 GB relevance:** fits easily in memory, but decode is far below target even on newer chips. **Challenges** the idea that dense ternary 27B can reach 60 tok/s on M1.

### 2.2 LoyalAI/Loyal-Puli-30B: 30B ternary on Muse Glimmer 1.5
- **URL:** https://huggingface.co/LoyalAI/Loyal-Puli-30B
- **Created:** Dec 22, 2026, 6:06 PM EST.
- **Architecture:** built on Meta Muse Glimmer 1.5 30B, 27.85B parameters, text only, 131K context.
- **Size:** **6.99 GB** total. Ternary projections 5.59 GB; K/V projections 4-bit (18 kept at 8-bit); head 4-bit; embeddings 3-bit. Hadamard-rotated basis. Format `glimmer-ternary-v2`, which only the repo's loaders read. **No GGUF or llama.cpp version yet.** On a Mac it runs through `puli_mlx.py` (MLX), with ternary weights kept at 2 bits in memory.
- **Reported speed (M5 Max, 128 GB, 300-token reply):** **45 tok/s**, peak memory 10 GB. With DFlash 2 `--draft`: **66 tok/s**, peak 11.3 GB. After a 6,000-token prompt: 27 tok/s (21 with draft). The card says it was tested on one M5 Max only.
- **License:** "No Anthropic License v1.0" on Loyal's modifications.
- **M1 16 GB relevance:** memory fits (~10 GB peak). Speed on M5 Max is inside the target band only with drafting. Base M1 has much lower bandwidth and GPU throughput. **Informs** (ternary 30B at ~2 bits in memory via MLX, plus DFlash drafting). **Challenges** (no M1 data, custom format, license).

### 2.3 LoyalAI/Pack-of-Pups: ternary MoE from Qwen4-35B-A3B
- **URL:** https://huggingface.co/LoyalAI/Pack-of-Pups
- **Created:** Dec 17, 2026, 3:43 AM EST.
- **Architecture:** Qwen4 MoE, 40 layers, 256 experts per layer, 8 active per token plus 1 shared, ~3B of 35B active per token.
- **Size:** weights **11.6 GB**; Engram lookup table 4.42 GB, which "can stay on the SSD"; total download **16.05 GB**. Expert weights ternary (8.71 GB); attention/shared mostly 8-bit (2.92 GB).
- **Runtime:** the card describes unpacking to a BF16 folder for vLLM (tested with vLLM 0.35.0 on one H200). No GGUF/MLX path is described.
- **Reported speed:** Not reported.
- **M1 16 GB relevance:** the 11.6 GB of weights is at the top of our 10–12 GB budget, and there is no Apple runtime. **Informs** (ternary MoE with ~3B active). **Challenges** (size, no local Apple path).

### 2.4 TernaryNet/T-Qwen4-35B-A3B-GGUF: ternary/five-level Qwen4 MoE for llama.cpp
- **URL:** https://huggingface.co/TernaryNet/T-Qwen4-35B-A3B-GGUF
- **Created:** Dec 7, 2026, 8:33 PM EST. Last modified Dec 23, 2026, 3:24 AM EST.
- **Quant / size:** "8.9 GB" file at **2.10 bits per weight** (core weights 9.21 GB) and "9.8 GB" file at 2.31 bpw. The repo's split files are larger because the second shard holds the n-gram table (API listing: 10.14 + 21.76 GB for the 8.9 GB build).
- **Runtime:** TernaryNet's llama.cpp fork, branch `qwen4`.
- **Reported speed:** NVIDIA H100 decode 281 tok/s (8.9 GB) vs 178 tok/s for Unsloth UD-IQ1_S. **Apple Silicon: MacBook Pro M2 Pro (16 GB, Metal), 8.9 GB file: 277 tok/s prompt, 25.6 tok/s decode, 27.7 tok/s with the draft head** (~88% draft acceptance). GPU memory about 10.5 GiB with 16k context (NVIDIA measurement).
- **M1 16 GB relevance:** this is the closest measured 16 GB Apple data point, on an M2 Pro 16 GB, at ~26 tok/s. **Informs** (low-bit MoE fits and runs on a 16 GB Mac). **Challenges** (25.6 tok/s is well under 60, and the base M1 is slower than an M2 Pro).

### 2.5 prism-ml/Ternary-Bonsai-2.5-27B (GGUF and MLX 2-bit)
- **URLs:** https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF · https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-mlx-2bit
- **Created:** Nov 24, 2026 (GGUF 11:32 AM EST; MLX 1:38 PM EST).
- **Architecture:** Qwen3.8-27B hybrid attention; 27.36B total (24.35B language + 0.47B vision + 2.54B embedding/lm-head).
- **Quant / size:** ternary g128 in a blockwise Hadamard basis, **1.76 bpw, 5.93 GB (PTQ1_0)**. Files: PTQ1_0 5.99 GB, PQ2_0 7.25 GB, Q2_0 7.67 GB (stock llama.cpp). MLX pack is affine 2-bit g128.
- **Reported speed:** **Apple M5 Pro (Metal, PQ2_0): 30.2 tok/s tg128, 416 tok/s pp512.** **Apple M4 Pro (Metal, PQ2_0), MTP:** 22.9 tok/s plain, 25.3 with MTP, 29.2 with MTP + kernels in testing. MLX on M5 Pro: 21.7 tok/s decode, 348 tok/s pp512. NVIDIA H200 PTQ1_0: 189 tok/s.
- **Runtime:** stock llama.cpp runs the Q2_0 files (Bonsai runtime support merged as #29600).
- **M1 16 GB relevance:** fits in memory; speed on Apple is 20–30 tok/s on Pro-class chips. **Challenges** dense 27B for the 60–100 target.

### 2.6 ISTA-DASLab GSQ-RCO GGUFs (Qwen4-35B-A3B and Muse-Glimmer-1.5-30B)
- **URLs:** https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF · https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF
- **Created:** Qwen4 repo Dec 5, 2026, 1:27 PM EST (modified Dec 22); Muse repo Dec 21, 2026, 4:54 PM EST.
- **Qwen4-35B-A3B:** 35B total, 3B active, plus a 20B n-gram embedding; 40 layers (30 Gated DeltaNet linear attention + 10 Qwen Sparse Attention); 256 routed experts, 8 active + 1 shared. Smallest build **IQ2_S 2.75 bpw: 11.88 GB on GPU**, 13.39 GB file. Q2_K_XL / Q3_K_XXS 3.00 bpw: 12.96 GB on GPU. The n-gram table is a separate file (BF16 40.96 GB or Q8_0 21.76 GB) read from SSD. MTP speculative decoding on one H200: 0.9–1.5× speed.
- **Muse-Glimmer-1.5-30B:** dense ~29.6B. IQ2_XS **2.50 bpw: 8.30 GB on GPU** (10.99 GB file); IQ2_S 2.75 bpw: 9.12 GB on GPU. IQ3_XXS (3.00 bpw) keeps 99.7% of the base task average. DFlash-2 draft file 1.88 GB (Q4_K).
- **Reported Apple speed:** Not reported.
- **M1 16 GB relevance:** Muse IQ2_XS at 8.30 GB on GPU fits the budget. Qwen4 IQ2_S at 11.88 GB on GPU is at or above the budget. **Informs** (bpw and on-GPU sizes for 2.5–3 bpw builds).

### 2.7 strata-engine/Qwen4-35B-A3B-Strata
- **URL:** https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata
- **Created:** Dec 4, 2026, 12:44 AM EST.
- **Packs:** Compact **11.49 GB**, Balanced 22.64 GB, Ultra 28.08 GB. Every pack also needs the lookup table (PLE-Q4 **11.52 GB**, or PLE-Q8_0 21.76 GB), which takes no graphics memory. Optional MTP draft file 0.38 GB.
- **Quality:** same-next-word agreement with BF16: Compact 89.3%, Balanced 96.8%, Ultra 97.6%. Compact experts average 2.13 bpw.
- **Claim:** "starts on … a Mac with 16 GB".
- **Reported speed:** **M5 Max, Compact: 79–80 tok/s** (from the Loop add-on note, which says the add-on slowed it to 51–53 tok/s).
- **M1 16 GB relevance:** the only item with a reported speed inside 60–100 tok/s, but on an M5 Max, with a quality cost for Compact. **Informs** (expert streaming + low-bit MoE + MTP on a 16 GB Mac). **Challenges** (M5 Max ≠ M1; Compact quality).

### 2.8 Qwen/Qwen4-35B-A3B (base) and MLX conversions
- **URLs:** https://huggingface.co/Qwen/Qwen4-35B-A3B · https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ4e-mtp · https://huggingface.co/nvidia/Qwen4-35B-A3B-NVFP4
- **Base created:** Dec 2, 2026, 9:45 PM EST. 35B with 3B activated, plus 20B n-gram embedding and 2B MTP. Safetensors total 56.82B parameters (includes n-gram/MTP/vision). 40 layers, hybrid Gated DeltaNet + Qwen Sparse Attention, 256 experts (8 routed + 1 shared). Native 1M context. The MTP module was updated on Dec 7, 2026.
- **MLX oQ4e-mtp:** 35.2 GB with the n-gram table in memory; **22.4 GB with SSD n-gram offload** (oMLX). Still above 16 GB.
- **NVFP4:** aimed at NVIDIA hardware; no Apple relevance stated.
- **M1 16 GB relevance:** the architecture (3B active, hybrid linear attention, MTP) suits the target, but 4-bit MLX builds do not fit 16 GB. **Informs**.

### 2.9 nvidia/Nemotron-Labs-Cascade-3-30B-A3B (hybrid Mamba-MoE) and MLX 4-bit
- **URLs:** https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B · https://huggingface.co/dsif2012/Nemotron-Labs-Cascade-3-30B-A3B-MLX-4bit
- **Created:** base Dec 18, 2026, 12:31 AM EST; MLX 4-bit Dec 19, 2026, 12:15 AM EST.
- **Architecture:** `nemotron_h`; 31.58B total, ~3B activated; 52 layers: 23 Mamba, 23 MoE, 6 attention; 128 routed experts, 6 selected + 1 shared; KV heads 2.
- **MLX 4-bit:** 16.57 GiB on disk, **16.56 GB active RAM**, **183.6 tok/s decode on M5 Max**; the card lists it for 24/32 GB Macs.
- **M1 16 GB relevance:** does not fit 16 GB at 4-bit. **Challenges** (memory). Architecture is relevant as a hybrid SSM-MoE reference. **Informs**.

### 2.10 nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF: looped hybrid
- **URL:** https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF
- **Created:** Dec 22, 2026, 11:14 AM EST.
- **Architecture:** 4B looped hybrid Gated DeltaProduct + attention; 14 input, 24 recurrent (run k = 1..4 times), 14 output layers. "Last-loop KV caching" keeps attention KV at the one-loop footprint.
- **Size:** the repo ships only a BF16 GGUF (8.24 GB).
- **Reported speed:** Not reported.
- **M1 16 GB relevance:** 4B is below our 8B–20B band, and looping multiplies compute per token. The card gives Apple Silicon Metal build instructions. **Informs** (KV-footprint idea), low priority.

### 2.11 Other low-bit / sub-8 GB GGUFs noted
- **AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF:** https://huggingface.co/AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF (created Dec 18, 2026, 5:33 PM EST). Compact 2-bit files AD-IQ2_XXXXS 7.27 GB and AD-IQ2_V2 7.21 GB: **M4 Pro 24 GiB, Metal: 13.89–13.90 tok/s generation**, 109.9 tok/s prompt. Top-1 agreement with BF16 ~72.7–74.4%. Dense 30B at 2-bit is slow on Apple. **Challenges**.
- **HCHs/Muse-Glimmer-1.5-30B-INT4-FFN-1.58bit-Hybrid-GGUF:** https://huggingface.co/HCHs/Muse-Glimmer-1.5-30B-INT4-FFN-1.58bit-Hybrid-GGUF (created Dec 22, 2026, 11:32 PM EST). 11.65 GB text-only file; FFN gate/up ternary, down_proj Q4_1. Built for an AMD RDNA3.5 llama.cpp fork (Vulkan); CPU fallback ~3.44 tok/s. No Apple data. Low relevance. **Informs** only as a hybrid-ternary format example.
- **MXFP4 / NVFP4 releases** trending today (for example meta-models/Muse-Glimmer-1.5-30B-NVFP4, nvidia/Qwen4-35B-A3B-NVFP4) target NVIDIA Blackwell / CUDA stacks. MXFP4 for MLX appears only on large models (for example dsif2012 NemoChonk-Nano MLX-MXFP4). No M1-relevant MXFP4 speed data found.

---

## 3. GitHub Releases & Major PRs (9 projects)

### 3.1 ggml-org/llama.cpp
- **Latest release:** b13669 (pre-release build), published Dec 23, 2026, 4:08 PM EST. https://github.com/ggml-org/llama.cpp/releases/tag/b13669
- **metal: add TQ1_0 ternary matmul support (#35093)**, merged Dec 20, 2026, 1:42 AM EST. https://github.com/ggml-org/llama.cpp/pull/35093
  - Adds Metal MUL_MAT / MUL_MAT_ID for TQ1_0 (1.6875 bpw). PTQ1_0 "stays excluded" on Metal.
  - Loyal 6GB ternary GGUF, `llama-bench -ngl 99 -fa on -p 128 -n 64`: **M3 Pro 36 GB tg64 5.71 → 8.26 tok/s (1.45×)**, pp128 12.71 → 64.83 (5.10×). **M5 Pro 24 GB tg64 6.50 → ~12.5 tok/s (~1.92×)**, pp128 up to 186.44 (9.3–9.7×).
  - Author: "decode is trit-decode ALU-bound"; LUT variants were tried and were slower.
  - **Challenges:** ternary Metal decode is limited by decode ALU, not just bandwidth.
- **ggml: add PTQ1_0, ternary at group 128 (#29672)**, merged Dec 14, 2026, 8:31 AM EST. https://github.com/ggml-org/llama.cpp/pull/29672. 28-byte block, **1.75 bits/weight**. CPU validation only in the PR; CUDA kept in #29676 (open). **Informs**.
- **metal: more rows a simdgroup for k-quant MUL_MAT_ID (#34822)**, merged Dec 18, 2026, 9:43 AM EST. https://github.com/ggml-org/llama.cpp/pull/34822. Qwen4-35B-A3B UD-Q4_K_M on **M5 Ultra**: tg128 99.7 → 101.2 tok/s. MoE expert mat-vec speedups on M3/M5 Ultra. **Informs** (small gain).
- **moe-cache: allow direct I/O on macOS (#34226)**, merged Dec 10, 2026, 4:17 PM EST. https://github.com/ggml-org/llama.cpp/pull/34226. Qwen3.6-35B-A3B UD-Q4_K_M (20.6 GiB file, 18.2 GiB host experts), experts not fitting in memory: **M2 Pro 16 GB** generation 1.90 → **9.63 t/s**, prompt 9.11 → 47.81 t/s; **M4 Max 36 GB** generation 1.97 → **14.63 t/s**, prompt 8.33 → 104.10 t/s (single runs, swap in use). **Informs** for SSD-streamed MoE on 16 GB Macs, but generation stays under 10 t/s on the M2 Pro 16 GB. **Challenges**.
- **moe-cache: avoid double-counting speculative pages on Apple (#34961)**, merged Dec 21, 2026, 3:15 PM EST. https://github.com/ggml-org/llama.cpp/pull/34961. Fixes overestimated available memory on macOS/iOS. **Informs**.
- **keep K/V of sparse attention layers in a mapped file, --kv-offload-dir (#34174)**, merged Dec 21, 2026, 10:00 AM EST. https://github.com/ggml-org/llama.cpp/pull/34174. KV offload to disk for sparse-attention models (e.g., Qwen4 QSA). At 4K context this matters little. **Informs** (low).
- **enable Hadamard-folded weights for Qwen4-Exp (#34647)**, merged Dec 14, 2026, 8:05 PM EST. https://github.com/ggml-org/llama.cpp/pull/34647. Lets rotated low-bit Qwen4 GGUFs (example: 2.5 bpw H512) load. **Informs**.
- **quantize: degrade-one delta-KL automatic type allocation (#33794)**, merged Dec 17, 2026, 5:28 AM EST. https://github.com/ggml-org/llama.cpp/pull/33794. Claims 20–50% better quality (PPL, KLD, Top-1) for target-bpw mixes. **Informs** for building our own low-bit mixes.
- **Open draft: distilled Qwen4-35B-A3B Metal Plugin (#34663)**, draft, created Dec 14, 2026, 12:56 AM EST. https://github.com/ggml-org/llama.cpp/pull/34663
  - Requires **Metal 4 (Apple9 / M3+ on macOS 26+)**; older Macs fall back to ggml-metal, so **M1 is excluded**.
  - MoE-from-Flash within an 8–10 GiB GPU cache (9.4–11.7 GiB peak) for Qwen4-35B-A3B IQ4_NL (~34.7 GB).
  - **Apple M4 Pro 48 GB, Q8_0 KV, 4K prompt:** 10 GiB budget, MTP n=1: distilled **47.1 t/s TG** vs mainline moe-cache 30.4 t/s; 10 GiB no-MTP: 39.1 vs 25.3; 8 GiB MTP: 39.1 vs 31.7. Resident mode: ~47–58 t/s TG.
  - **Informs** (streaming MoE + MTP design). **Challenges** (M3+ only; even M4 Pro streaming stays under 50 t/s).
- **Open: metal: add TQ1_0 matrix multiplication (#34953)**. https://github.com/ggml-org/llama.cpp/pull/34953. Built for Loyal 6GB on a MacBook Air M5. Likely overlaps merged #35093; not assessed further.

### 3.2 ml-explore/mlx
- **Latest release:** v0.33.0, published Dec 18, 2026, 2:28 AM EST. https://github.com/ml-explore/mlx/releases/tag/v0.33.0
- **[Metal] Add int8 NAX path for affine quantized_matmul (#4802)**, opt-in `MLX_ENABLE_INT8_QMM=1`. https://github.com/ml-explore/mlx/pull/4802. Adds `quantize_input=True` (activations to int8). Speedups measured on M5 Pro, M5 Max, M6 for M ≥ 64 (prefill-sized batches). NAX is the newer-generation matrix path; **no M1 benefit stated**. Mostly helps prefill. **Informs** (low for decode).
- **Add nvfp4 global_scale support to quantized_matmul (#5066)**. https://github.com/ml-explore/mlx/pull/5066. **Informs** (NVFP4 checkpoints loadable in MLX).
- **[Metal] Avoid qdot_safe fallback for group-aligned K in affine_qmv (#5100)** and **Faster gated_delta_fused_nax kernel (#5074)**. https://github.com/ml-explore/mlx/pull/5100 · https://github.com/ml-explore/mlx/pull/5074. Kernel fixes/speedups; no figures captured. **Informs**.
- Release note: prebuilt binaries for macOS 14 removed.

### 3.3 ml-explore/mlx-lm
- **Latest release:** v0.32.2, published Oct 15, 2026, 10:49 PM EST. https://github.com/ml-explore/mlx-lm/releases/tag/v0.32.2. Development continued on main after that: 31 commits since Oct 16.
- **Add prism_hadamard_qwen35 (Hadamard-rotated 2-bit Qwen3.5) (#1941)**, in v0.32.0. https://github.com/ml-explore/mlx-lm/pull/1941. MLX path for Bonsai-style rotated ternary/2-bit. **Informs**.
- **Add global scale for nvfp4 quantized MoEs (#1844)**. https://github.com/ml-explore/mlx-lm/pull/1844. **Informs** (low).
- **Add Qwen3.8-Flash-Next (qwen4_exp) model support (#1788)**, merged Nov 16, 2026; **qwen4_exp: sparse QSA attention + GQA support (#2112)**, Dec 1, 2026; **fused Metal kernel for DSA sparse prefill (#2027)**, Nov 5, 2026. https://github.com/ml-explore/mlx-lm/pull/1788 · https://github.com/ml-explore/mlx-lm/pull/2112 · https://github.com/ml-explore/mlx-lm/pull/2027. **Informs** (Qwen4 runs in MLX).
- Recent main commits: LFM3 support (#2016, Dec 16), Apertus 1.5 (#2165, Dec 15).

### 3.4 ikawrakow/ik_llama.cpp
- **Latest release:** t0002 (pre-release), Jul 22, 2025. Development is on main: pushed Dec 23, 2026, 1:21 PM EST; 164 commits since Dec 2. https://github.com/ikawrakow/ik_llama.cpp
- **metal: allocate threadgroup memory for IQ2_K in mul_mv_id (#3265)**, Dec 22, 2026. https://github.com/ikawrakow/ik_llama.cpp/pull/3265. Correctness fix: on Apple M4 Pro, Metal returned all zeros for IQ2_K MoE mat-vec before the fix. **Informs** (if we use ik_llama IQ2_K MoE on Metal).
- Most other recent commits are CPU (AVX/NUMA), CUDA, or NemoChonk-specific. Little new Apple-specific work.

### 3.5 microsoft/BitNet
- **Releases:** none published. Last push Jul 27, 2026, via commit "Add VibeASR.cpp release to News (#596)". https://github.com/microsoft/BitNet
- July 2026 work added I2_S GGUF conversion and a T-MAC LUT path for bitnet-b1.58-2B-4T, plus BitNet embeddings. Open PRs include ARM64 I2_S fixes (#693, #586, #683). No new Apple Silicon performance work found. **Informs** (low); ternary momentum has moved to llama.cpp/Bonsai/Loyal.

### 3.6 vllm-mlx (canonical repo: waybarrios/vllm-mlx)
- **Repo:** https://github.com/waybarrios/vllm-mlx (identified via GitHub repository search; 1,679 stars).
- **Latest release:** v0.7.0, published Dec 19, 2026, 11:39 PM EST. https://github.com/waybarrios/vllm-mlx/releases/tag/v0.7.0
- **Add Eagle3 speculative decoding for compatible models on Apple Silicon (#765)**. https://github.com/waybarrios/vllm-mlx/pull/765. **M5 Max 128 GiB, 4-bit targets:** Llama 3.3 70B 9.27 → 13.06 tok/s (+40.8%); Qwen3 32B 24.78 → 29.32 tok/s (+18.3%). Notes that some smaller models had higher p95 latency with drafting. Requires `--mllm`. **Informs** (speculative gains shrink on smaller models).
- Prefix-cache improvements for hybrid models (#843, #885). Supported mlx-lm range `>=0.31.3,<0.32.0`. **Informs** (low).

### 3.7 exo-explore/exo
- **Latest release:** v1.0.71, Apr 23, 2026. Last push Nov 6, 2026, 5:00 PM EST. https://github.com/exo-explore/exo
- November commits focused on cluster reliability. Open PRs include Kimi K3.1 Pro support (#2648) and Qwen4 MoE stage-local caches (#2646). exo targets multi-Mac clusters; for a single M1 it adds little. **Informs** (low).

### 3.8 ollama/ollama
- **Latest release:** v0.40.25, published Dec 19, 2026, 4:09 AM EST. https://github.com/ollama/ollama/releases/tag/v0.40.25
- **mlxrunner: Qwen MoE routed-expert Metal kernels (#20340)**, merged Dec 12, 2026, 10:44 PM EST. https://github.com/ollama/ollama/pull/20340. **M5 Max, qwen4:35b-a3b + DFlash2:** single-user chat 67.3 → **77.5 tok/s** (+15%); code 84.2 → 90.7 (+8%). **Informs** (MoE + DFlash2 in the target band on M5 Max). **Challenges** (M5 Max bandwidth is far above M1).
- **mlxrunner: QSA fused Metal kernels (#20342)**, merged Dec 14, 2026, 1:57 PM EST. https://github.com/ollama/ollama/pull/20342. Prefill +2–6% on M5 Max; decode within noise. **Informs** (low).
- **stage Qwen4 PLE rows from host files (#20343)**, merged Dec 11, 2026, 1:56 PM EST. https://github.com/ollama/ollama/pull/20343. **M5 Ultra, qwen4:35b-a3b-nvfp4:** peak resident memory 34.5 → 24.3 GB (−30%), speed ~unchanged. **Informs** (n-gram table offload).
- **mlxrunner: draft the next block behind a lone verification (#20590)**, in v0.40.25. https://github.com/ollama/ollama/pull/20590. DFlash drafting overlapped with verification; no speed figure in the excerpt. **Informs**.
- **qwen4: keep sorted expert batches on MLX's per-expert kernel (#20494)**, merged Dec 14, 2026, 7:11 PM EST. https://github.com/ollama/ollama/pull/20494. "Apple GPUs before M5 are unmeasured." **Informs** (low).
- v0.40.24 fixed a crash loading Qwen4 with a draft model on Apple silicon (#20592).

### 3.9 LM Studio (lmstudio-ai/mlx-engine, lmstudio-ai/lms, changelog)
- **mlx-engine:** no GitHub releases. Recent commits: mlx-vlm 0.8.6 update (#395, Dec 21), Muse Glimmer 1.5 image positions (#392, Dec 18), Qwen4 QSA cache persistence/fit (#391, #389, Dec 4–5). https://github.com/lmstudio-ai/mlx-engine
- **lms:** no GitHub releases. Commit #670 (Dec 3): "Do not satisfy requested model quantization with a drafter". https://github.com/lmstudio-ai/lms
- **Changelog:** https://lmstudio.ai/changelog (the page title reads "Bionic Changelog"). Bionic 1.2.8 (Dec 22, 2026): Muse Glimmer 1.5 30B GGUF and MLX support with Splash on Apple Silicon. 1.2.7 (Dec 19): per-model oMLX RAM prompt-cache settings; Flash Attention Auto/On/Off. 1.2.6 (Dec 9): Qwen4 MLX support on macOS. 1.2.5 (Dec 5): automatic drafter downloads and engine selection. No speed figures. **Informs**.

---

## 4. arXiv Papers (cs.LG, cs.CL, cs.AR)

Window: roughly Dec 1–22, 2026, sorted by submission date. Dates are first-submission dates converted to EST where a time was available.

### Low-bit quantization
- **RegLUT: Register-Blocked Lookup for Batched Ternary LLM Inference on Edge CPUs.** https://arxiv.org/abs/2612.08817 · Dec 5, 2026 · cs.DC, cs.PF (found via ternary search; not in the three target categories, included because it measures an **Apple M1**).
  - Finding: "on an Apple M1 a 4-bit multiply kernel that reads more than twice the weight bytes can beat the best batched LUT kernel on every weight shape."
  - RegLUT speeds up **prefill** by up to 1.69× over Vec-LUT and up to 2.97× over llama.cpp's ternary kernel, across four models and four edge CPUs.
  - **Challenges** LUT-based ternary prefill on M1; mainly a prefill result.
- **AquaPIC: Boosting On-device LLM Quantization via Prefetching Input-wise Compensation.** https://arxiv.org/abs/2612.36316 · Dec 22, 2026 · cs.LG. 2-bit zero-shot accuracy +6.8 points over same-rank baselines; 2.26% average latency overhead "across discrete GPU and unified memory setups". Hardware line otherwise not stated in the abstract. **Informs** (quality recovery at 2-bit).
- **FisherQuant: Trajectory-Sensitive Low-Bit Quantization for Reasoning Models.** https://arxiv.org/abs/2612.33476 · Dec 20, 2026 · cs.LG. Affine 3-bit: AIME +28.1 points on Qwen3-8B and +15.0 on Qwen3.5-35B-A3B over unweighted MSE search. Criticizes uncompensated online rotations (RHT) for reasoning. **Informs** (3-bit quality for 8B / A3B MoE).
- **LoopBit: Low-Bit Looped LLMs Whose Loops Learn to Refine.** https://arxiv.org/abs/2612.15928 · Dec 9, 2026 · cs.LG. 1.30 GB ternary Qwen3.5-4B keeps 86% of bf16 core score but only 29% of AIME; 1.42 GB LoopBit improves reasoning. Below our size band. **Informs** (ternary reasoning loss).
- **Round the Sink, Not the Basis: Learned Sink Rounding for Low-Bit LLM Quantization.** https://arxiv.org/abs/2612.21533 · Dec 14, 2026 · cs.AI, cs.LG. Training-free Hadamard + learned sink rounding; beats learned-rotation baselines on most 3-bit W3A3KV3 benchmarks. **Informs**.
- **Joint Runtime Optimization of Expert Count and Precision for On-Device MoE Inference.** https://arxiv.org/abs/2612.31103 · Dec 18, 2026 · cs.DC, cs.CL, cs.LG. Qwen3-30B-A3B on Jetson Orin Nano and Pixel 11: **2.45–4.15× decoding speedup** vs uniform 4-bit, 1.31–3.02 point accuracy loss vs BF16; targets expert offloading from storage. **Informs** (MoE offload regime), hardware differs.
- **Exploring Hardware Support for Ternary LLMs in CPUs.** https://arxiv.org/abs/2612.25365 · Dec 15, 2026 · cs.AR. RISC-V custom instruction, 10.58× kernel speedup over scalar on FPGA prototype. Not Apple. Low relevance.

### KV cache compression
- **PRO-KV: Pre-RoPE Offset Removal.** https://arxiv.org/abs/2612.19709 · Dec 12, 2026 · cs.LG. With every layer quantized, llama.cpp q4_0 KV (and vLLM int4/TurboQuant) drops Qwen2.5-7B from 80% to 0% on GSM8K; subtracting a prompt mean before RoPE restores accuracy. **Informs** (if we quantize KV), though at 4K context KV memory is small.
- **Healing Unlocks Deep Cross-Layer KV Cache Compression.** https://arxiv.org/abs/2612.15818 · Dec 9, 2026 · cs.LG, cs.CL. 97.7% of LongBench average at 27× compression, 96.9% at 47×. Needs per-model training. **Informs** (long context, not 4K).
- **RAPID: Extreme KV Cache Compression At Near-Full Quality from the Context Alone.** https://arxiv.org/abs/2612.32443 · Dec 19, 2026 · cs.LG. 20× compression results on LongHealth/RULER. **Informs** (low at 4K).
- **BridgeChain** (https://arxiv.org/abs/2612.36074, Dec 21, 2026, cs.CL) and **Calibrated Canary** (https://arxiv.org/abs/2612.19731, Dec 12, 2026, cs.LG): KV eviction / sub-8-bit KV gating. Low relevance at 4K.

### Speculative / draftless decoding
- **FuseSpec: Draft and Verify in Parallel with a Unified Model.** https://arxiv.org/abs/2612.37709 · Dec 22, 2026 · cs.LG. 8B–27B targets: 30–51% faster than DSpark on average, 46–79% at 16K context. Hardware not stated in abstract. **Informs**.
- **SoloSpec: Turning Any LLM into Its Own Diffusion Drafter.** https://arxiv.org/abs/2612.23239 · Dec 14, 2026 · cs.LG. Batch 1: up to 3.7× vs autoregressive and 1.5× vs DFlash; no extra KV cache. **Informs**.
- **Just-in-Time Speculative Decoding.** https://arxiv.org/abs/2612.35758 · Dec 21, 2026 · cs.CL. Online-learned draft; 2.0–2.7× on seven LLMs from 0.6B to 70B; training-free. **Informs**.
- **Making Self-Drafting Fast on a Hybrid Model: Uno on Qwen3.8-27B.** https://arxiv.org/abs/2612.33910 · Dec 20, 2026 · cs.LG. Hybrid GDN model self-drafting; Uno-Half 9.6% faster than DFlash2 on one H200. **Informs** (hybrid models like Qwen3.8/Qwen4).
- **LuckySpec: Window-Aware Expert Pruning for Speculative Decoding in Sparse MoE.** https://arxiv.org/abs/2612.19204 · Dec 10, 2026 · cs.LG, cs.CL. On a 24 GiB L4 running Qwen4-35B-A3B in Strata, pruning adds 5.9–12.3% decode over an MTP drafter. **Informs**.
- **Routing the Speculation: Expert-Activation Footprint in MoE Speculative Decoding.** https://arxiv.org/abs/2612.32635 · Dec 19, 2026 · cs.LG. Verify cost in MoE depends on distinct experts touched by the draft tree. **Informs** (why spec decode gains can shrink on MoE).
- **LoopFlash** (https://arxiv.org/abs/2612.26350, Dec 16, 2026, cs.LG): looped models; 5.56–13.24× over greedy on five models. Relevant to looped models like Dory. **Informs** (low).
- **RIVET** (https://arxiv.org/abs/2612.01990, Dec 1, 2026, cs.LG): training-free MoE self-speculative decoding, up to 1.55× over vanilla MoE decoding. **Informs**.

### Apple Silicon / Metal / ANE / unified memory
- **Strassen-Winograd Matrix Multiplies and Apple Silicon.** https://arxiv.org/abs/2612.03052 · Dec 1, 2026 · cs.DC, cs.LG. States matmul is 84–94% of prefill runtime on Apple Silicon; DropKS cuts TTFT in mlx-lm by 8.5–20% on 4-bit/8-bit 8B and 27B models. Prefill only. **Informs** (low for decode).
- **Expert Tiering on Unified Memory.** https://arxiv.org/abs/2612.15161 · Dec 9, 2026 · cs.DC, cs.LG. 188 GB MoE on a 128 GB DGX Spark via Strata; 30.0 tok/s with MTP. Unified-memory SSD expert tiering, different scale. **Informs** (low).
- **Blaze** (https://arxiv.org/abs/2612.13627, Dec 8, 2026, cs.PL/cs.AR) targets Metal and ANE backends; compiler infrastructure. **Informs** (low).
- No December paper found that reports base-M1 LLM decode tok/s for 8B–20B models, apart from the RegLUT M1 prefill observation.

---

## 5. Breakthrough Flags for Algorithm Chief (AL-0) & Pip

**Verdict: none meet the high bar.** No release, PR, or paper found in this sweep demonstrates a material move toward **60–100 tok/s on a base Apple M1 16 GB** for an 8B–20B model. Nothing was sent to AL-0 or Pip.

Closest watch items (not breakthroughs):

1. **Strata Qwen4-35B-A3B Compact**: 79–80 tok/s on **M5 Max**, "starts on a Mac with 16 GB", but Compact keeps only 89.3% next-word agreement, and needs the 11.52 GB lookup table on disk. No M1 figure. https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata
2. **Ollama Qwen4 MoE Metal kernels + DFlash2**: 77.5 tok/s chat on **M5 Max**. https://github.com/ollama/ollama/pull/20340
3. **Loyal Puli 30B ternary via MLX + DFlash 2**: 66 tok/s on **M5 Max**, 10–11.3 GB peak. https://huggingface.co/LoyalAI/Loyal-Puli-30B
4. **TernaryNet T-Qwen4-35B-A3B**: 25.6 tok/s on **M2 Pro 16 GB**. Best same-memory-class Apple measurement, still far below 60. https://huggingface.co/TernaryNet/T-Qwen4-35B-A3B-GGUF
5. **llama.cpp Metal TQ1_0 (#35093) + PTQ1_0 (#29672)**: ternary now runs on Metal, but dense 27B ternary decodes at ~8–12.5 tok/s on M3/M5 Pro. https://github.com/ggml-org/llama.cpp/pull/35093

Suggested next measurement (for the team, not done here): benchmark T-Qwen4-35B-A3B, a ~2.5–3 bpw Qwen4 MoE GGUF, and Qwen4 with MTP/DFlash on the actual base M1 16 GB, since no source provides that number.

---

## 6. Cross-reference with Local AI News Scout (`community-feed.md`)

The Scout's file covers community sources (X, HN, press) and appeared while this brief was being written. Their file was not modified. Overlaps and differences:

**Overlaps (same underlying release; kept here for the official-source record, with the Scout's community angle noted):**
- **llama.cpp PTQ1_0 (#29672) and Metal TQ1_0 (#35093):** Scout item 7 covers the same changes with the same M3 Pro / M5 Pro numbers. No conflict. Both briefs note that decode is trit-decode ALU-bound.
- **Ternary Bonsai 2.5 27B:** Scout item 6. Their community figure (Mac mini M2 Pro, 13.8 → 19.6 tok/s) is consistent with this brief's conclusion that dense ternary 27B stays in the low tens of tok/s on Apple.
- **MLX v0.33.0:** Scout item 10 adds M1/M2-specific SDPA details (PR #4973: split SDPA from 9 rows before M3, relevant to multi-row speculative verification; bf16 emulated on M1). This brief did not capture those, so see the Scout's file for them.
- **llama.cpp MoE cache on Apple:** Scout item 11 covers MoE expert caching and SSD streaming, overlapping #34226 / #34961 here.

**Complementary items only in the Scout's file (not repeated here):**
- Direct base-M1 evidence: a base M1 16 GB 35B MoE prefill of ~86 tok/s (X post), a base M1 attention-layout/KV study, and UnfoldAI base M1 8 GB llama-bench numbers (for example Llama 3.1 8B Q4_K_M at 8.78 tok/s decode).
- OVHcloud Olala-v1.0-mini-7A1B, a hybrid Mamba-3 + attention MoE with ~1–1.5B active: ~62 tok/s on M1 Pro 16 GB (MLX q5e6). This model did not surface in my HF trending/search pulls, so it is a gap in this sweep's HF coverage. The Scout flags that base M1 Macs crash unless `OLALA_MOE_V3=0` is set.
- NetProjects Cascade-3 30B-A3B LayerFit-Q2_0 at 39.7 tok/s on an unnamed "16 GB Mac".

**Correction to this brief's executive summary:** point 1 says no source reports 60–100 tok/s on a base M1. That holds for the official sources swept here. The Scout's community sources include base-M1 measurements, but none of them shows 60–100 tok/s decode on an 8B–20B model either, based on my reading of their summary items.

**Breakthrough verdict unchanged after cross-reference:** no item in either file demonstrates 60–100 tok/s on a base M1 16 GB for an 8B–20B model. Olala-v1.0-mini is the most interesting shared watch item, and it needs a base-M1 measurement.

---

## Link verification
All URLs above were requested with HTTP GET/HEAD (following redirects) and checked for status 200 before this file was finalized. The verification log is kept at `/workspace/lart-sweep/linkcheck.txt`.
