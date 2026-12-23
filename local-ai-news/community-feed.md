# Local AI Community Feed — Initial Sweep

- **Sweep date/time:** Wednesday, Dec 23, 2026, ~4:45 PM ET (America/Detroit, UTC-5)
- **Project target:** Apple **base M1, 16 GB unified memory, ~68 GB/s** memory bandwidth; 8B–20B total-parameter models; 4K context; goal **60–100 tok/s** decode.
- **Scope:** Breaking local-LLM news, Nov–Dec 2026: extreme/low-bit quantization (ternary, TQ1_0/PTQ1_0, trellis), Apple Silicon / MLX / llama.cpp Metal changes, MoE expert caching / SSD streaming, speculative decoding, and **SSM / hybrid edge models** (Mamba-3, linear/Gated-Delta hybrids, Nemotron hybrids).
- **Sources checked:**
  - **X / Twitter** via the X API connector: 12 topical searches (MLX/llama.cpp tok/s, Apple Silicon benchmarks, base-M1 posts, ternary/BitNet/MXFP4, speculative decoding, Bonsai/PrismML, SSM/hybrid models, MLX releases). Full long-post text was read.
  - **Hacker News** via the Algolia API (search + search_by_date, Nov 1 – Dec 23, 2026).
  - **r/LocalLLaMA:** Reddit's JSON and RSS endpoints returned 403 / a login redirect from this box, so Reddit was covered only through web-search results. One thread page (the Bonsai 2.5 GGUF post) was readable and is cited.
  - **Tech press & blogs:** Wccftech, XDA, 9to5Mac, UnfoldAI, llmcheck.net; plus developer sources: ggml/llama.cpp commits/PRs, MLX releases/PRs, Hugging Face model cards and blog, PrismML, GitHub project READMEs.
  - **Tom's Hardware:** the one relevant article found by search returned 404 when fetched, so it was dropped.
- **Verification:** Every URL below returned HTTP 200 when fetched on Dec 23, 2026, or was returned directly by the X API. X post times are converted from UTC to ET.
- **Deduplication:** `/workspace/local-ai-news/` was **empty** at the start of the sweep and still held no Local AI Release Tracker files when this was written, so there was nothing to deduplicate against. Stories that showed up in more than one source are merged into one entry that lists all links. Release-level items (llama.cpp v1.0, MLX releases) may overlap with the Release Tracker's future output. They are included here only for their community/benchmark angle.
- **Hardware rule:** Every benchmark lists the hardware exactly as the source reported it. **No M4/M5/RTX/M1 Max/M1 Pro speed is carried over to the base M1 16 GB.** The M1 implication is always stated separately.

**Bandwidth framing used below (our own arithmetic, not a source claim):** At ~68 GB/s, a decode step that reads *B* GB of weights tops out near 68/*B* tok/s. 60 tok/s means reading ≤ ~1.1 GB per token; 100 tok/s means ≤ ~0.68 GB per token. So 60–100 tok/s on the base M1 realistically needs roughly ≤1–3B active parameters at 4-bit, or a low-bit (ternary/2-bit) model of similar active size, plus speculative decoding where it pays off. Dense 8B Q4 (~4.5–5 GB) is bounded near ~14–15 tok/s.

---

## Priority 1 — Direct base-M1 evidence

### 1. Base M1 16 GB reality check: a 35B MoE fits, but prefill is ~86 tok/s
- **Date & Sources:** Nov 19, 2026, 6:04 PM ET — [@KuritoL on X](https://x.com/KuritoL/status/2123552997917753488)
- **What happened:** A user running a 35B MoE on a base M1 Mac mini points out that "fits in 16 GB" posts ignore prefill. The model fits at 13.1 GB resident and generates fine, but prompt reading is slow. They estimate a coding agent's ~15,000-token first request takes about three minutes before the first output token.
- **Hardware & Numbers:** **Base M1 Mac mini, 16 GB unified memory, ~68 GB/s** (the poster's own description). 35B MoE (exact model and quant not named), 13.1 GB resident, **prefill ≈ 86 tok/s**. No decode number given.
- **M1 16 GB Takeaway:** This is measured on our exact hardware class. Budget for prefill: at ~86 tok/s, a 4K prompt costs ~45–50 s before the first token unless the prefix is cached. Keep system prompts and tool schemas short and stable, and reuse the prompt/KV cache across turns. Judge the 60–100 tok/s goal on decode, and track time-to-first-token separately.
- **Escalation:** **High-leverage -> AL-0/Pip** (prefix caching and prompt-length budget for agent workloads)

### 2. Base M1 attention-layout study: GQA/MQA beat MLA; q4 KV cache helps only MHA
- **Date & Sources:** Dec 11, 2026 (batch 2) and Dec 12, 2026 — [@say_lee_x batch 2](https://x.com/say_lee_x/status/2131431275789787277), [@say_lee_x summary](https://x.com/say_lee_x/status/2131835790066139176). Related: [Dec 6 thread on llama.cpp GPU defaults](https://x.com/say_lee_x/status/2129489763203957063)
- **What happened:** A build-in-public benchmark series on a base M1 compared MHA, GQA, MQA and MLA for small models, with llama.cpp Metal and MLX, flash attention on/off, 0–32K context, and KV-cache quantization.
- **Hardware & Numbers:** **Base M1 MacBook**, llama.cpp Metal and mlx-lm 0.32.2.
  - 1B SLM at 32K: MQA 37.4, GQA 29.6, MLA 14.4, MHA 11.1 tok/s.
  - Decode FLASH_ATTN_EXT: MHA/GQA pull 55–60 GB/s of KV (81–89% of M1 peak). MQA and MLA-absorbed read only 9–12 GB/s but hit 280–370 GFLOP/s, the kernel's compute ceiling. The effective ridge point is ~6 FLOP/byte.
  - q4_0 KV cache at 32K: MHA 2.12x faster; GQA 0.85x and MQA 0.69x (slower); MLA-absorbed 0.16x (14.5 → 2.4 tok/s). Quality on Llama 3.2 1B: q8_0 showed no perplexity loss, q4_0 +4.3%.
  - MLX was ~10% faster than llama.cpp at short context for MHA/GQA/MQA (GQA 69.7 vs 62.9 tok/s), and ran MLA-absorbed decode at 17.9 vs 14.4 tok/s at 32K.
  - The Dec 6 thread says two llama.cpp GPU defaults were tuned on an M3 Ultra, and on the M1 one "faster" option is slower.
- **M1 16 GB Takeaway:** On the base M1, prefer **GQA/MQA models with an f16 (or q8_0) KV cache and flash attention on**. Do not turn on q4_0 KV for GQA/MQA models, because it slowed them down. MLA models pay a compute penalty on M1. Also benchmark llama.cpp's GPU defaults on the M1 instead of trusting them. At our 4K target context the KV cost is modest, but these defaults still matter.
- **Escalation:** **High-leverage -> AL-0/Pip** (KV-cache dtype and attention-kernel choices for M1)

### 3. "What actually runs on an 8 GB M1 in 2026" — measured base-M1 llama.cpp numbers
- **Date & Sources:** Dec 23, 2026 — [UnfoldAI article](https://unfoldai.com/what-actually-runs-on-8gb-m1/), [UnfoldAI on X](https://x.com/UnfoldAI_com/status/2135775427373523138) (posted 11:31 AM ET)
- **What happened:** A full llama-bench record for four small Q4_K_M models on a base M1 with 8 GB, covering Metal vs CPU, decode, prefill and depth up to 8K, including failures.
- **Hardware & Numbers:** **MacBook Pro 13" 2020, base Apple M1 (8-core CPU, 8-core GPU), 8 GB LPDDR4**, macOS 27.2.1, llama.cpp 1.2.0 build 13368, Q4_K_M, f16 KV.
  - Qwen3 1.7B: Metal decode 45.24 tok/s (38.52 at 2K depth, 26.31 at 8K); pp512 577.63 Metal vs 117.95 CPU.
  - Llama 3.2 3B: Metal 21.31 vs CPU 23.04 tok/s.
  - Qwen3 4B: Metal 17.28 vs CPU 20.03 tok/s (11.23 at 8K depth).
  - Llama 3.1 8B: 8.78 tok/s decode after a 512-token prompt, then Metal OOM at a 2048-token prompt.
  - CPU decode collapsed at 8K depth (1.7B: 44.33 → 4.45 tok/s).
- **M1 16 GB Takeaway:** Same chip, half the RAM, so these are the closest public base-M1 numbers. They show decode is bandwidth-bound: CPU matched or beat Metal on decode for 1.7B–4B, and Metal's advantage is prefill (~4–5x). On 16 GB the 8B Q4 fits, but expect dense-8B Q4 decode well below 60 tok/s. Hitting 60–100 tok/s means small active-parameter or low-bit models, not dense 8B.
- **Escalation:** Watch (baseline reference numbers for our chip)

---

## Priority 2 — SSM / hybrid edge models

### 4. OVHcloud Olala-v1.0-mini-7A1B: hybrid Mamba-3 + attention MoE, with a published M1 Pro 16 GB number
- **Date & Sources:** Released Nov 18, 2026 ([OVHcloud catalog](https://www.ovhcloud.com/en/public-cloud/ai-endpoints/catalog/olala-v1-0-mini-7a1b/)); X coverage Nov 20, 2026 ([@TeksEdge](https://x.com/TeksEdge/status/2123868988384203153)); MLX card ([OVHaiLLM/Olala-v1.0-mini-7A1B-MLX](https://huggingface.co/OVHaiLLM/Olala-v1.0-mini-7A1B-MLX), undated card)
- **What happened:** OVHcloud released an open-weight (Apache 2.0) reasoning model: 6.8B total parameters, hybrid Mamba-3 / attention / MoE (29 Mamba-3 + 7 attention layers per the X post), 32K context, tool calling. The OVHcloud catalog lists **1.5B active** parameters; the X posts say "~1B active". GGUF needs OVHcloud's llama.cpp fork, and MLX needs OVHcloud's mlx-engine fork.
- **Hardware & Numbers:**
  - **M5 MacBook Air, 16 GB**, GGUF, 512-token prompt / 128 generated (OVHcloud figures relayed by @TeksEdge): Q8_0 6.9 GB → 60 tps; **Q6_K 6.3 GB → 72 tps** (PP 932 tps); Q5_K_M 6.0 GB → 44 tps.
  - MLX card: mixed 5/6-bit uses 5.4 GB and generates **about 86 tok/s on a 16 GB MacBook Air M5**.
  - **M1 Pro 16 GB, q5e6 (MLX): about 62 tok/s.**
  - **M1 caveat from the card:** M1 Macs crash on the first generated token ("Thread group size … > 384") unless `export OLALA_MOE_V3=0` is set.
- **M1 16 GB Takeaway:** This is the most interesting SSM/hybrid candidate for our target. It has a small active footprint (~5 GB at 5–6 bit) and sits in the 60–100 tok/s band on M5 and M1 Pro 16 GB. **Those are not base-M1 numbers.** The base M1 has ~68 GB/s against ~200 GB/s on the M1 Pro, so expect clearly lower decode, and it must be measured. Worth a local benchmark with `OLALA_MOE_V3=0`. Its quality also needs checking against dense 8B models.
- **Escalation:** **High-leverage -> AL-0/Pip** (hybrid SSM + MoE with ~1–1.5B active as a 60+ tok/s candidate; needs a base-M1 measurement)

### 5. Other hybrid / linear-attention releases and runtime notes (Raon-1-mini, Nemotron 3.6, hybrid Mamba-2 on M4 Max)
- **Date & Sources:**
  - Raon-1-mini: Nov 25, 2026 — [@bebuu_ai](https://x.com/bebuu_ai/status/2125600112437248442)
  - Nemotron 3.6 Academia (unreleased, llama.cpp draft support): Nov 21, 2026 — [@aitrackerbot](https://x.com/aitrackerbot/status/2124257325825278307)
  - Apple "Attention to Mamba" distillation paper: Nov 2026 — [Apple ML Research](https://machinelearning.apple.com/research/attention-mamba-distillation), [HN](https://news.ycombinator.com/item?id=50453171)
  - Hybrid Mamba-2 benchmark: Sep 5, 2026 (older, background) — [mlx-lm Discussion #1847](https://github.com/ml-explore/mlx-lm/discussions/1847)
  - llama.cpp hybrid identity-copy removal: Nov 28, 2026 — [@rshrijayan](https://x.com/rshrijayan/status/2126550200777060714)
- **What happened:**
  - KRAFTON released Raon-1-mini: 28.8B total / 4.3B active hybrid linear-attention MoE, 18 of 25 layers linear attention, KV ~8 KiB/token, with GGUF and MLX support.
  - NVIDIA's unreleased Nemotron-3.6-Academia is described in a llama.cpp PR as a looped hybrid of Gated Delta Product and dense attention.
  - Apple published a recipe for distilling Transformers into Mamba SSMs.
  - On an M4 Max, mlx-lm ran hybrid Mamba-2 models roughly 1.7–2x faster than llama.cpp Q4_K_M at decode. The same post reports Falcon-H1 4-bit MLX output degenerating into repetition while 8-bit/bf16 did not.
- **Hardware & Numbers:** M4 Max 128 GB (Sep 5): Falcon-H1 1.5B mlx-lm 4-bit 300.0 vs llama.cpp 148.6 tok/s; Nemotron-3 Nano 4B 176.8 vs 88.4 tok/s. Raon-1-mini and Nemotron 3.6: no Apple Silicon speed reported in the posts reviewed.
- **M1 16 GB Takeaway:** Hybrid linear-attention/SSM designs cut KV growth, which helps long context more than 4K decode. For decode, active-parameter bytes still dominate. Raon-1-mini at 4.3B active is likely too heavy for 60 tok/s on base M1. Treat the Falcon-H1 4-bit MLX repetition report as a reason to sanity-check hybrid outputs at 4-bit. M4 Max speeds do not transfer to base M1.
- **Escalation:** Watch

---

## Priority 3 — Extreme / low-bit quantization

### 6. Ternary Bonsai 2.5 27B (PrismML): 1.76 bpw, 5.93 GB, agentic-tuned
- **Date & Sources:** Nov 24, 2026 — [PrismML announcement](https://prismml.com/news/bonsai-2-5-27b), [HN (545 pts)](https://news.ycombinator.com/item?id=50633922), [r/LocalLLaMA GGUF post](https://www.reddit.com/r/LocalLLaMA/comments/1y4mech/prismmlternarybonsai2527bgguf_hugging_face/); Mac speed update Dec 10, 2026 — [@_leonardoforl_](https://x.com/_leonardoforl_/status/2131041654656168059)
- **What happened:** An agentic upgrade of Ternary Bonsai 2 27B (base Qwen3.8-27B, hybrid attention ~75% linear / ~25% full). It keeps the 5.9 GB ternary footprint. Q2_0 GGUF files run on stock llama.cpp; PTQ1_0 is "under upstream review". MLX is supported on Apple devices. MTP variants add a draft head.
- **Hardware & Numbers:** PrismML reports 291 tok/s with MTP on **one NVIDIA H100**, and 204 tok/s with MTP on an **RTX 4090**. A community contributor reports **Mac mini M2 Pro**: 13.8 → 19.6 tok/s (~40% faster) after engine PRs. Quality: SWE-bench Verified 75.6 vs 80.6 for FP16 Qwen3.8-27B; AppWorld 90.5 vs 93.2.
- **M1 16 GB Takeaway:** At 5.9 GB the model fits 16 GB easily, but it is **dense 27B**. Even at ~1.76 bpw it reads several GB per token, so on ~68 GB/s it is far from 60 tok/s. The M2 Pro's ~19.6 tok/s already suggests low tens at best. Useful for quality per GB, not for the speed target.
- **Escalation:** Watch

### 7. llama.cpp adds ternary formats: PTQ1_0 (Dec 14) and Metal TQ1_0 matmul (Dec 20)
- **Date & Sources:** Dec 14, 2026 — [llama.cpp commit dc93509 "ggml: add PTQ1_0, ternary at group 128"](https://github.com/ggml-org/llama.cpp/commit/dc93509adb1c5a5dc9ab4907048b41d4df6f5691); Dec 20, 2026 — [PR #35093 "metal: add TQ1_0 ternary matmul support"](https://github.com/ggml-org/llama.cpp/pull/35093), [merge commit](https://github.com/ggml-org/llama.cpp/commit/8f504eec6c21bf13002fb32ffde8996deb14744f)
- **What happened:** PTQ1_0 (ternary, group 128) landed in ggml. PR #35093 then moved TQ1_0 (1.6875 bpw ternary) MUL_MAT / MUL_MAT_ID off the CPU fallback and onto Metal. The PR notes PTQ1_0 stays excluded from Metal support. The author found decode is "trit-decode ALU-bound", and LUT / wider-blocking variants were slower.
- **Hardware & Numbers:** Qwen3.8-27B "Loyal 6GB" ternary GGUF (5.73 GiB, TQ1_0), llama-bench pp128 / tg64:
  - **M3 Pro 36 GB:** pp 12.71 → 64.83 t/s (5.10x); tg 5.71 → 8.26 t/s (1.45x).
  - **M5 Pro 24 GB:** pp 19.29 → 179.90/186.44 t/s (9.3–9.7x); tg 6.50 → ~12.5 t/s (1.92x).
- **M1 16 GB Takeaway:** Ternary GGUFs now run on the Apple GPU in stock llama.cpp, which matters for memory footprint. The measured decode gain is modest (1.45–1.9x over CPU fallback), and the kernel is ALU-bound on trit decode, so ternary does not automatically beat 4-bit on speed. Smaller ternary models (e.g., Bonsai 1.7B, reported at 0.38 GB in a 1.75-bit MLX pack by [NetProjects on X, Dec 17](https://x.com/ParisMichalas/status/2133675107679637972)) are the speed-relevant case to test on base M1.
- **Escalation:** **High-leverage -> AL-0/Pip** (ternary Metal kernel is ALU-bound; a faster trit decode could matter for a custom engine)

### 8. NariQ: trellis-coded 3-bit / 2.5-bit Qwen3.8-27B at BF16-level quality, but slow on Apple GPUs
- **Date & Sources:** Nov 20, 2026 (model card); HN Nov 23, 2026 — [Hugging Face model card](https://huggingface.co/nari-labs/Qwen3.8-27B-NariQ-GGUF), [HN (196 pts)](https://news.ycombinator.com/item?id=50611402), [X community note on Mac speed](https://x.com/TedCai233/status/2125410126920093845)
- **What happened:** Nari Labs released trellis-coded PTQ GGUFs of Qwen3.8-27B: 3.0 bpw (10.12 GB), 2.5 bpw (8.44 GB), 2.0 bpw (6.75 GB). They require the nari-llama.cpp fork. The 3-bit and 2.5-bit files match BF16 on long-horizon agent tasks; 2-bit is weaker.
- **Hardware & Numbers:** Decode speeds are given for one **NVIDIA RTX PRO 6000 (Blackwell)**. The card says **Apple M-series (Metal) support is experimental, tested on an M3 Pro (18 GB) at about 3.8 tok/s (3.0 bpw) and 4.9 tok/s (2.0 bpw)**, and that Apple M-series GPUs are "slower than comparable GGUFs for now".
- **M1 16 GB Takeaway:** The 2.5-bit (8.4 GB) and 2.0-bit (6.8 GB) files fit 16 GB, but the fork's Metal path is currently far too slow, and the model is dense 27B anyway. Not a speed path today. Watch for Metal kernel work in the fork.
- **Escalation:** FYI

### 9. NetProjects low-bit packs for 16 GB Macs: Cascade-3 30B-A3B at 39.7 tok/s; ternary 1.75-bit MLX builds
- **Date & Sources:** Dec 21, 2026 — [@ModelTestLab on X](https://x.com/ModelTestLab/status/2135068195035975868); Dec 17, 2026 — [@ParisMichalas on X](https://x.com/ParisMichalas/status/2133675107679637972), [NetProjects 1.75-bit models on HF](https://huggingface.co/models?author=netprojects&search=1.75bit)
- **What happened:** A third-party test ran NVIDIA Cascade-3 30B-A3B on a 16 GB Mac using NetProjects' 9.7 GB LayerFit-Q2_0 quant in stock llama.cpp, with all 52 layers on the GPU. Separately, NetProjects updated its ternary 1.75-bit MLX builds (11 models including Bonsai, Loyal-6GB, BitNet), described as lossless and up to 22% smaller than 2-bit MLX, running in plain mlx-lm with `--trust-remote-code`.
- **Hardware & Numbers:** **"16 GB Mac"** (chip model not stated): Cascade-3 30B-A3B LayerFit-Q2_0, 39.7 tok/s writing, 377 tok/s reading, peak wired 11.6 GB. The 13.8 GB Q2_0_M needed 8 expert layers on the CPU and ran at 7.9 tok/s. Quality with thinking off: 24/30 prompts.
- **M1 16 GB Takeaway:** Shows a ~3B-active MoE at ~2 bpw reaching ~40 tok/s on *some* 16 GB Mac. Because the chip isn't named, do not assume it was a base M1. If it was an M2/M3/M4/M5 base chip (100+ GB/s), the base M1 would be slower. The "fits vs. spills experts to CPU" cliff (39.7 → 7.9 tok/s) is the key lesson: keep the whole MoE resident on 16 GB.
- **Escalation:** Watch

---

## Priority 4 — Apple Silicon runtimes, MoE streaming, clustering

### 10. MLX 0.32.5 / 0.33.0 and M1/M2-specific Metal SDPA changes
- **Date & Sources:** MLX v0.32.5 Nov 25, 2026 — [release](https://github.com/ml-explore/mlx/releases/tag/v0.32.5); MLX v0.33.0 Dec 18, 2026 — [release](https://github.com/ml-explore/mlx/releases/tag/v0.33.0); [PR #4973 merged Nov 29, 2026](https://github.com/ml-explore/mlx/pull/4973); M1/M2 SDPA fixes [PR #4719](https://github.com/ml-explore/mlx/pull/4719) and [PR #4708](https://github.com/ml-explore/mlx/pull/4708) (merged Oct 19, 2026)
- **What happened:**
  - v0.32.5 fixed the SDPA f16/f32 d512 max threadgroup for the M1/M2 generation and added an fp16 head_dim-256 SDPA vector kernel for M1/M2. PR #4719 notes bf16 is emulated on M1.
  - PR #4973 makes M1/M2 switch to the split SDPA kernel above 8 query rows instead of 32, which helps multi-row passes such as speculative verification.
  - v0.33.0 adds an opt-in int8 NAX path for quantized matmul, 32x32 steel GEMM tiles for small M, and using the split SDPA kernel from 9 rows before M3. It drops prebuilt binaries for macOS 14.
- **Hardware & Numbers:** PR #4973 kernel measurements are on an **M2 Max**. No end-to-end tok/s is given for base M1.
- **M1 16 GB Takeaway:** Update MLX to ≥0.33.0 to get the M1/M2 SDPA fixes and the split-kernel dispatch, especially if we test speculative decoding (multi-token verification). Prefer fp16 paths on M1, since bf16 is emulated there. Measure before and after on our machine.
- **Escalation:** Watch

### 11. MoE expert caching lands in llama.cpp; Apple Silicon MoE streaming engines (Inferrax, MoEShift, M1 Max SSD-streaming write-up)
- **Date & Sources:**
  - llama.cpp: Dec 17 — [`--moe-cache-fit`](https://github.com/ggml-org/llama.cpp/commit/0c93da0d76cbbb62489684e048407cfeff73bd31); Dec 21 — [MoE Cache Warmup](https://github.com/ggml-org/llama.cpp/commit/cf11ccf42ac683a251039bb1353d98f52855d5b3); Dec 21 — [Apple memory double-count fix](https://github.com/ggml-org/llama.cpp/commit/3432cc9afa7624e8ce6bf6d6da65f7cf05a40f41)
  - Inferrax: Dec 23, 2026 — [GitHub](https://github.com/erfanzar/inferrex), [HN Show HN (279 pts)](https://news.ycombinator.com/item?id=51022963)
  - MoEShift: [GitHub](https://github.com/davide-troiani/moeshift), HN Nov 9, 2026 — [HN](https://news.ycombinator.com/item?id=50432586)
  - M1 Max write-up: Nov 9, 2026 — [blog](https://mitln.github.io/moe-inference-engine/), [HN](https://news.ycombinator.com/item?id=50430323)
- **What happened:** llama.cpp gained MoE cache auto-configuration, cache warmup at load (better TTFT on long prompts), and a fix for overestimating free memory on Apple. Several Apple-Silicon engines stream MoE experts from SSD or keep bounded expert caches: Inferrax (Rust + Metal), MoEShift, and an unreleased prototype on an M1 Max.
- **Hardware & Numbers:**
  - **Inferrax, M5 Max (64 GiB):** Qwen4-35B-A3B decode 182.8 tok/s vs MLX 81.5; with DFlash2 274.9 tok/s. Mistral Large 5 95B-A7B in 23.19 GiB at 91.1 tok/s.
  - **MoEShift, 24 GB M4 Pro:** Qwen4-35B-A3B GSQ-RCO IQ3_XXS decode 37.94–40.10 tok/s at ~2.8–2.9 GB peak RAM. **24 GB M5 Pro:** 46.08 tok/s generation. Qwen 3.8 Flash Next (125B) IQ3_XXS: decode 9.84 (M4 Pro) vs 14.69 tok/s (M5 Pro).
  - **M1 Max 32 GB:** gpt-oss-120b (MXFP4 experts) averaged 7.84 tok/s vs TUFF 5.78, within a 16 GiB process budget.
  - Community 8 GB M1 MoE streaming ("ramgod"), [X, Nov 28](https://x.com/AiquestAcademy/status/2126810386020364503): Qwen3-30B-A3B Q4_K_M at 3.54 tok/s.
- **M1 16 GB Takeaway:** Expert streaming makes big MoEs *fit*, but SSD/streaming throughput caps decode far below 60 tok/s on M1-class machines. For 60–100 tok/s, keep a small-active MoE fully resident in 16 GB (see entry 9's cliff). llama.cpp's `--moe-cache-fit` and warmup are worth testing only if a chosen MoE does not fully fit.
- **Escalation:** Watch

### 12. Two M1 MacBook Pros running one LLM together over Thunderbolt 4 (Linux driver)
- **Date & Sources:** Dec 22, 2026, 5:16 PM ET — [@ZachColem on X](https://x.com/ZachColem/status/2135499724849594447) (2.1K likes)
- **What happened:** A developer says two M1 MacBook Pros ran an LLM together over Thunderbolt 4, "about 2x faster than stock llama.cpp". macOS only allows this kind of link on Thunderbolt 5 machines, so they wrote a driver for Linux. Open source; details are in a thread.
- **Hardware & Numbers:** Two M1 MacBook Pros, Thunderbolt 4, Linux. "~2x faster than stock llama.cpp"; model, quant and absolute tok/s not stated in the post.
- **M1 16 GB Takeaway:** Out of scope for a single base M1 16 GB on macOS, and it needs a second machine plus Linux. Noted only as a community hardware hack. Related context: Apple's unreleased "Harbor" local-inference Mac app is described as pooling Macs over Thunderbolt 5 ([9to5Mac, Nov 10, 2026](https://9to5mac.com/2026/11/10/apple-has-new-mac-app-coming-to-make-running-local-ai-models-easy/)), which excludes TB4-only M1.
- **Escalation:** FYI

### 13. Wccftech: M5 Pro runs Qwen4-35B-A3B at ~59 tok/s in Low Power Mode with Splash + DFlash2
- **Date & Sources:** Dec 9, 2026 — [Wccftech](https://wccftech.com/apple-silicon-low-power-mode-m5-pro-draws-5w-qwen4-35b-a3b-60-toks/) (relaying a Reddit post by u/abhishek_satish96)
- **What happened:** A 16-inch MacBook Pro M5 Pro ran Qwen4-35B-A3B UD-Q4_K_M in Splash 1.7.6 with DFlash2 speculative decoding and int8 KV cache.
- **Hardware & Numbers:** **M5 Pro, 18-core CPU / 20-core GPU, 64 GB.** Low Power Mode: prefill 1,072 tok/s, decode 58.9 tok/s, ~5 W mean. High Power Mode: prefill 2,263 tok/s, decode 121.7 tok/s, ~27.5 W.
- **M1 16 GB Takeaway:** This shows speculative decoding (DFlash2) driving a ~3B-active MoE, but on an M5 Pro with far more bandwidth and 64 GB. It does not predict base-M1 speed. The transferable idea is to pair a ~3B-active MoE with a DFlash-style drafter, and to check whether the drafter's overhead pays off on M1.
- **Escalation:** Watch (speculative decoding on small-active MoE)

### 14. llama.cpp v1.0.0: stable library API/ABI (community milestone)
- **Date & Sources:** Nov 13, 2026 — [Hugging Face blog](https://huggingface.co/blog/ggml-org/llama-cpp-v1), [HN](https://news.ycombinator.com/item?id=50492877)
- **What happened:** llama.cpp and ggml released libraries v1.0.0 and adopted semantic versioning, with major bumps for public C API/ABI breaks. Distribution channels include Homebrew, XCFramework and pre-release macOS artifacts.
- **Hardware & Numbers:** N/A — no benchmark reported.
- **M1 16 GB Takeaway:** Pin a known llama.cpp version for reproducible M1 benchmarks. Build numbers continue past v1.0 (b13669 on Dec 23), so record both the version and the build.
- **Escalation:** FYI

---

## Recommended passes to Algorithm Chief (AL-0) / Pip (recommendations only; no teammate was messaged)
1. **Hybrid Mamba-3 + attention MoE with ~1–1.5B active (Olala-v1.0-mini-7A1B)** — benchmark on the base M1 16 GB with `OLALA_MOE_V3=0`. Published: ~62 tok/s on M1 Pro 16 GB (MLX q5e6), ~86 tok/s on M5 Air 16 GB. Base-M1 speed is unknown.
2. **Base-M1 attention/KV findings** — default to GQA/MQA + f16/q8_0 KV + flash attention. Avoid q4_0 KV on GQA/MQA. Don't assume MLA helps on M1.
3. **Prefill / prefix caching** — a measured ~86 tok/s prefill on base M1 16 GB makes long agent prompts the latency bottleneck.
4. **Ternary Metal kernels** — TQ1_0 decode is ALU-bound on trit decode. Faster packed/integer trit decode is a possible custom-engine win. Small ternary models are the speed-relevant target.
5. **Resident small-active MoE vs expert streaming** — streaming fits big MoEs but caps speed. Keep the working set resident for the 60–100 tok/s goal.
