# Local AI Community Feed — Sweep & East Asia Expansion

- **Sweep date/time:** Wednesday, Dec 23, 2026 — Initial sweep ~4:45 PM ET; Refresh ~6:30 PM ET; East Asia (CN/JP/KR) regional sweep ~7:50 PM ET (America/Detroit, UTC-5)
- **Counts:** **25 entries** (1–14 initial, 15–19 refresh, 20–25 regional `[CN]`/`[JP]`/`[KR]`), **89 unique verified HTTP-200 URLs**.
- **Project target:** Apple **base M1, 16 GB unified memory, ~68 GB/s** memory bandwidth; 8B–20B total-parameter models; 4K context; goal **60–100 tok/s** decode.
- **Scope:** Breaking local-LLM news, Nov–Dec 2026: extreme/low-bit quantization (ternary, TQ1_0/PTQ1_0, trellis, IQ1/IQ2), Apple Silicon / MLX / llama.cpp / WebGPU Metal changes, MoE expert caching / SSD streaming, speculative decoding (EAGLE / MTP / DFlash2), and **SSM / hybrid edge models** (Mamba-3, linear/Gated-Delta hybrids, Nemotron hybrids).
- **Sources checked:**
  - **X / Twitter** via the X API connector: English topical searches plus 23 native-language searches (`lang:zh`, `lang:ja`, `lang:ko`). Full long-post text was read.
  - **Hacker News** via the Algolia API (search + search_by_date, Nov 1 – Dec 23, 2026).
  - **r/LocalLLaMA:** Reddit's JSON and RSS endpoints returned 403 / a login redirect from this box, so Reddit was covered only through web-search results. One thread page (the Bonsai 2.5 GGUF post) was readable and is cited.
  - **Tech press & developer sources:** Wccftech, XDA, 9to5Mac, UnfoldAI, llamaperf.com, llmcheck.net; ggml/llama.cpp commits/PRs, MLX / mlx-lm releases/PRs, Hugging Face model cards, PrismML, GitHub project READMEs. (One Tom's Hardware article returned 404 and was dropped.)
  - **East Asia native-language sources (included going forward):** China (Chinese X, V2EX, GitHub/blogs; Zhihu returned 403 and was excluded), Japan (Japanese X, Zenn, Qiita, note.com), South Korea (Korean X, GeekNews, Velog/Tistory).
- **Verification:** Every URL below returned HTTP 200 when checked on Dec 23, 2026, or was returned directly by the X API. X post times are converted from UTC to ET.
- **Deduplication:** Reconciled against `/workspace/local-ai-news/releases-and-papers.md` (Local AI Release Tracker, saved Dec 23, 4:34 PM ET). Four overlapping entries (6, 7, 10, 11) are kept with explicit cross-reference lines because they add community/M1/M2 measurements; tracker-only releases (Loyal, Puli, Pack-of-Pups, T-Qwen4, Strata, etc.) live in `releases-and-papers.md`. Stories that appeared in multiple sources are merged into one entry listing all verified links.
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
- **Cross-reference:** Release Tracker §2.5 (official M5 Pro / M4 Pro speeds for Bonsai 2.5).
- **Escalation:** Watch

### 7. llama.cpp adds ternary formats: PTQ1_0 (Dec 14) and Metal TQ1_0 matmul (Dec 20)
- **Date & Sources:** Dec 14, 2026 — [llama.cpp commit dc93509 "ggml: add PTQ1_0, ternary at group 128"](https://github.com/ggml-org/llama.cpp/commit/dc93509adb1c5a5dc9ab4907048b41d4df6f5691); Dec 20, 2026 — [PR #35093 "metal: add TQ1_0 ternary matmul support"](https://github.com/ggml-org/llama.cpp/pull/35093), [merge commit](https://github.com/ggml-org/llama.cpp/commit/8f504eec6c21bf13002fb32ffde8996deb14744f)
- **What happened:** PTQ1_0 (ternary, group 128) landed in ggml. PR #35093 then moved TQ1_0 (1.6875 bpw ternary) MUL_MAT / MUL_MAT_ID off the CPU fallback and onto Metal. The PR notes PTQ1_0 stays excluded from Metal support. The author found decode is "trit-decode ALU-bound", and LUT / wider-blocking variants were slower.
- **Hardware & Numbers:** Qwen3.8-27B "Loyal 6GB" ternary GGUF (5.73 GiB, TQ1_0), llama-bench pp128 / tg64:
  - **M3 Pro 36 GB:** pp 12.71 → 64.83 t/s (5.10x); tg 5.71 → 8.26 t/s (1.45x).
  - **M5 Pro 24 GB:** pp 19.29 → 179.90/186.44 t/s (9.3–9.7x); tg 6.50 → ~12.5 t/s (1.92x).
- **M1 16 GB Takeaway:** Ternary GGUFs now run on the Apple GPU in stock llama.cpp, which matters for memory footprint. The measured decode gain is modest (1.45–1.9x over CPU fallback), and the kernel is ALU-bound on trit decode, so ternary does not automatically beat 4-bit on speed. Smaller ternary models (e.g., Bonsai 1.7B, reported at 0.38 GB in a 1.75-bit MLX pack by [NetProjects on X, Dec 17](https://x.com/ParisMichalas/status/2133675107679637972)) are the speed-relevant case to test on base M1.
- **Cross-reference:** Release Tracker §3.1 (same PRs, same M3 Pro / M5 Pro numbers; no conflict).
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
- **Cross-reference:** Release Tracker §3.2 (MLX v0.33.0 release record).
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
- **Cross-reference:** Release Tracker §3.1 (llama.cpp moe-cache PRs #34226 and #34961 on Apple).
- **Escalation:** Watch

### 12. Two M1 MacBook Pros running one LLM together over Thunderbolt 4 (Linux driver)
- **Date & Sources:** Dec 22, 2026, 5:16 PM ET — [@ZachColem on X](https://x.com/ZachColem/status/2135499724849594447) (2.1K likes)
- **What happened:** A developer says two M1 MacBook Pros ran an LLM together over Thunderbolt 4, "about 2x faster than stock llama.cpp". macOS only allows this kind of link on Thunderbolt 5 machines, so they wrote a driver for Linux. Open source; details are in a thread.
- **Hardware & Numbers:** Two M1 MacBook Pros, Thunderbolt 4, Linux. "~2x faster than stock llama.cpp"; model, quant and absolute tok/s not stated in the original post. A follow-up post ([@WillngX, Dec 23, 3:58 AM ET](https://x.com/WillngX/status/2135661375468818734)) describes the machines as **two 32 GB M1 Pro MacBook Pros** running Qwen4-35B-A3B at 39.6 tok/s mean (34–52 across 6 prompts), vs 19.2 tok/s for stock llama.cpp. That is a second-hand summary, and these are M1 **Pro** machines, not base M1.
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

## Refresh entries (added ~6:30 PM ET) — missed December items, including direct base-M1 16 GB measurements

### 15. qwen4m1: Qwen4-35B-A3B on a base M1 with 16 GiB, measured at ~25–30 tok/s
- **Date & Sources:** Repo created Dec 12, 2026; stable release v2.0.0 on Dec 13, 2026, 7:43 AM ET; last push Dec 20, 2026 — [GitHub semsturgut/qwen4m1](https://github.com/semsturgut/qwen4m1), [release v2.0.0](https://github.com/semsturgut/qwen4m1/releases/tag/v2.0.0), [benchmark notes](https://github.com/semsturgut/qwen4m1/blob/main/m1/BENCHMARKS.md). Aggregator: [llamaperf M1 page](https://llamaperf.com/mac/m1) (Dec 15, 2026 report: "around 29-31 t/s … on a base M1 MacBook Pro with 16GB", qwen4m1, "Q2 XSS" weights, SSD streaming).
- **What happened:** qwen4m1 is an engine built to run Qwen4-35B-A3B (35B MoE, ~3B active) on 16 GiB Apple M1 Macs. It streams expert weights from SSD, uses Metal, and serves one conversation at a time through an OpenAI-compatible API. It uses ~2-bit IQ2_XXS weights, a DFlash2 draft model and NVFP4 KV cache.
- **Hardware & Numbers:** **Apple M1, eight GPU cores, 16 GiB unified memory** (the README's own description, i.e. the base M1).
  - V2 with Swift IQ2_XXS and vision enabled: mean **24.82 tok/s** over five short-prompt runs; pooled **30.28 tok/s** over four 512-token coding responses; mean process footprint ~8.9 GiB.
  - Earlier text-only 4.2 build: Swift IQ2_XXS pooled 28.90 tok/s, fastest request 35.40.
  - Historical comparison on the same Mac, Unsloth UD-IQ2_XXS: qwen4m1 V2 24.61 tok/s; Splash-M1 1.8.0-m1 stock 21.99; Unsloth llama.cpp b13146 10.96; llama.cpp b13171 9.65.
  - The llama.cpp runs used two MTP draft tokens, Q4_0 KV, and kept CPU experts in the first 14 layers after full GPU placement ran out of memory.
- **M1 16 GB Takeaway:** This is the best direct measurement so far of a ~3B-active MoE on our exact hardware class. It lands around **25–30 tok/s**, about half the 60 tok/s floor, even with ~2-bit experts, SSD streaming and DFlash2 drafting. Engine choice mattered a lot on this Mac: qwen4m1 and Splash-M1 were ~2.3–2.5x faster than llama.cpp builds. Treat ~30 tok/s as the current community ceiling for Qwen4-35B-A3B on base M1 16 GB. Reaching 60+ likely needs fewer active bytes per token (for example the ~1–1.5B-active Olala hybrid, entry 4) or better drafting, and that still has to be measured.
- **Escalation:** **High-leverage -> AL-0/Pip** (base-M1 baseline for a 3B-active MoE; engine-level gap vs llama.cpp)

### 16. Splash-M1: unofficial M1/M2 port of Inco's Splash (upstream is M3+ only), release 1.9.1-m1
- **Date & Sources:** Latest release 1.9.1-m1 on Dec 22, 2026, 2:30 AM ET — [GitHub paperniuk/splash](https://github.com/paperniuk/splash), [release 1.9.1-m1](https://github.com/paperniuk/splash/releases/tag/1.9.1-m1), [project page](https://paperniuk.com/splash-m1/), [M1 Pro 32 GB field report #189](https://github.com/paperniuk/splash/issues/189) (Dec 19, 2026)
- **What happened:** Official Splash refuses GPUs older than M3. This fork rewrites the Metal kernels for Apple7/8 (M1/M2) GPUs. It adds Neural Engine prefill for the dense 27B, splits long prefills into short GPU commands so macOS does not abort them on M1/M2, and ships prebuilt binaries (needs macOS 26.4+). 1.9.1-m1 adds Muse Glimmer 1.5 30B with its DFlash2 draft and claims 4–10% faster single-request decode on Qwen4, Inkling and the 27B. The release notes say upstream's faster Q4_K kernels for Muse do not run on M1/M2, and that upstream's new Inkling decode attention kernel was ~30% slower on M1.
- **Hardware & Numbers:**
  - **M1 Max, 32-core GPU, 64 GB**, 1.9.1-m1, short prompt, decode tok/s for 1 request: Qwen4-35B-A3B UD-Q4_K_M **146**; MLX 4-bit 143; Qwen3.8-27B MLX 4-bit 61; Muse Glimmer INT4 48. A cold 20K-token Qwen4 prompt takes 19–20 s to first token.
  - **M1 Pro 32 GB** (#189): Qwen4 UD-IQ4_XS with DFlash2 ran at 95–101 tok/s on short prompts (per the README's summary of that report).
  - **16 GB note from the README:** Ternary Bonsai 2 27B (7 GB) needs `iogpu.wired_limit_mb=12288`, because a stock 16 GB Mac gives the GPU about 10.7 GB.
  - The README's memory table starts at 16 GB only for Bonsai; the 35B MoE rows say 36 GB or more.
- **M1 16 GB Takeaway:** The M1 Max and M1 Pro numbers (400 GB/s and ~200 GB/s) do **not** carry over to base M1 (~68 GB/s). On the base M1 16 GB, Splash-M1 measured ~22–24 tok/s on Qwen4 IQ2_XXS (entry 15's comparison). It is still worth installing as an M1-tuned engine with DFlash2 drafting. Watch the ~10.7 GB GPU wired limit on 16 GB, and the Neural Engine prefill idea for dense models.
- **Escalation:** Watch (engine candidate for base-M1 tests; compare against qwen4m1)

### 17. llamaperf M1 page: crowd-sourced M1-family speeds, including base M1 16 GB
- **Date & Sources:** Page "as of 23 Dec 2026" — [llamaperf.com/mac/m1](https://llamaperf.com/mac/m1)
- **What happened:** An aggregator of user-reported llama.cpp/MLX/engine speeds for M1, M1 Pro, M1 Max and M1 Ultra at each memory size.
- **Hardware & Numbers:**
  - **M1 16 GB:** Gemma 4 8B (4.5B active), 4-bit, **8.2 t/s** generation (one run).
  - **M1 16 GB:** Qwen4-35B-A3B, qwen4m1, ~29–31 t/s (see entry 15).
  - **M1 Max 64 GB:** Qwen4-35B-A3B Q4_K_M 49.98 t/s and Q8_0 41.86 t/s in llama.cpp b12973; kapitsa engine with MTP KFlash2 60.8–64.8 t/s.
  - **M1 Pro 32 GB:** Splash 55 tok/s decode at ~4K.
  - **16 GB M1 iPad Pro:** gpt-oss 120B streamed from flash at 4.5 tok/s.
- **M1 16 GB Takeaway:** Useful as a running index of base-M1 reports. The base-M1 entries confirm ~30 tok/s-class decode for Qwen4-class MoEs and single-digit decode for a ~4.5B-active 4-bit model. M1 Max/Pro rows are reference only.
- **Escalation:** Watch (monitoring source for future sweeps)

### 18. MLX #5098 merged: skip the file cache when loading weights under memory pressure
- **Date & Sources:** Merged Dec 22, 2026, 8:26 PM ET — [ml-explore/mlx PR #5098](https://github.com/ml-explore/mlx/pull/5098)
- **What happened:** Every MLX load used to leave a second copy of the model in the macOS file cache. Under memory pressure macOS compressed other apps' memory instead of dropping that copy. The PR reads large files uncached when memory is short. The trade-off: reloading the same model is slower afterwards.
- **Hardware & Numbers:** **Apple M5 Max 64 GB**, macOS 27.2.1, Ornith-1.5-9B-MLX-8bit (9.51 GB). Under memory pressure, another process's memory compressed during load went from 1.4–2.9 GiB to 0 GiB, and that process touching its memory again went from 1.08–1.42 s to 0.36–0.37 s. Load time was about the same or slightly lower. Not yet in a tagged MLX release (latest is v0.33.0).
- **M1 16 GB Takeaway:** This is about system responsiveness and memory headroom, not tok/s. On 16 GB, avoiding a duplicate cached copy of multi-GB weights helps keep memory pressure and swap down while other apps run. Relevant once it ships in a release; no decode speedup claimed.
- **Escalation:** FYI

### 19. mlx-lm #2044 (open): grouped-expert Metal kernels for small batches of 4-bit MoE experts
- **Date & Sources:** Opened Nov 7, 2026; last updated Dec 21, 2026 — [ml-explore/mlx-lm PR #2044](https://github.com/ml-explore/mlx-lm/pull/2044)
- **What happened:** Adds Metal kernels that group (token, expert) slots by expert into tiles of up to 8, so an expert's 4-bit weights are read and decoded once per tile. It applies only with more than one token per step, which covers short-prompt prefill, speculative verification and concurrent requests.
- **Hardware & Numbers:** **M4 Pro 48 GB**, MLX 0.33.0, Qwen3-30B-A3B-4bit. Time to first token for one chat, 33 new tokens: 35% faster. Concurrent generation: 198 → 234 tok/s at 8 requests (1.18x), 239 → 363 at 32 (1.52x). Single-stream generation and long-prompt prefill were unchanged. Nothing was measured on M5/M6, and no M1 numbers are given.
- **M1 16 GB Takeaway:** Could speed up short-prompt prefill and speculative-decoding verification for 4-bit MoEs in MLX, which matters given the base M1's slow prefill (entry 1). It is unmerged and unmeasured on M1. Watch for merge.
- **Escalation:** Watch

---

## Checked in the refresh but not added (and why)
- **OXIL v0.2.5** ([release notes](https://oxil.dev/releases/v0-2-5), Dec 23; [HN](https://news.ycombinator.com/item?id=51029436)): Mistral 5 95B compressed to 26.0 GB for **32–36 GB** Macs. Too large for 16 GB.
- **bv-qwen4** ([GitHub](https://github.com/byteverity/bv-qwen4)): unquantized Qwen4-35B-A3B in 16 GB RAM, but **CPU-only on Linux x86** (Ryzen 9 9950X3D2 / i7-13620H), ~3–13 tok/s. macOS builds are only checked for loading.
- **OffRAM** ([GitHub](https://github.com/offram-org/offram)): NVMe KV-cache paging for 32K–128K contexts. Short-context speeds on an **M2 Max** are 90–97% of llama.cpp. Little benefit at our 4K target.
- **LFM3 draft-tree speculative decoding on iPhone 17 Pro** ([X](https://x.com/Nklockiewicz/status/2135849177628152058)): 94 → 172 tok/s on an A19 Pro. Phone hardware with GPU matrix units; not transferable to M1.
- **Draw Things "LLM & Quantization"** ([blog](https://engineering.drawthings.ai/p/llm-and-quantization), Dec 22): quantization research notes, including INT8-compatible IQ formats for Apple's GPU Neural Accelerators. No base-M1 benchmark.
- **TadadakCode llama.cpp vs MLX** ([blog](https://tadadakcode.com/posts/llama-cpp-vs-mlx-mac/), Dec 21): Qwen3-4B 4-bit on an **M2 Max 32 GB**; MLX decode 46–57% faster, llama.cpp faster prefill. Consistent with entry 2's base-M1 finding that MLX was ~10% faster at short context.

## Regional sweep — China / Japan / South Korea — Dec 23, 2026, ~7:50 PM ET

**Counts:** 19 entries before this sweep, **25 after** (entries 20–25, tagged `[CN]`, `[JP]`, `[KR]`).

**Tracker check:** `/workspace/local-ai-news/` still holds only `community-feed.md` and `releases-and-papers.md`. The tracker file is unchanged since 4:34 PM ET. None of the regional entries (LookAtMyQuant, Backburner, Inkling-2-Mini-Half, YouxAI WebGPU, Sushi) appears in the tracker or in entries 1–19, so nothing was removed or merged.

**Regional source coverage**
- **X / Twitter:** 23 native-language searches (`lang:zh`, `lang:ja`, `lang:ko`) covering M1/16 GB, MLX, llama.cpp, low-bit/ternary/MXFP4, Qwen4/MoE/SSM, speculative decoding, and named projects. Korean returned far fewer posts than Chinese or Japanese.
- **China:** V2EX and LINUX DO pages loaded (HTTP 200), but LINUX DO serves a notice that it "strictly prohibits" AI-generated content, so I did not mine its threads. **Zhihu returned 403**, so Zhihu items were not used. Juejin, CSDN, Bilibili and ModelScope turned up no relevant Nov–Dec base-M1 benchmark in search.
- **Japan:** Zenn (topic API), Qiita (API), and note.com were readable. These gave the best native-language base-M1 write-ups.
- **South Korea:** GeekNews (news.hada.io) loaded, but its recent pages and search had no M1 / MLX / local-LLM speed posts. Velog and Tistory search results were old (2025) or unrelated. Korean X posts were mostly about M4 Max / RTX 5090 / DGX Spark.
- **Going forward:** regional sources are now part of every sweep.

---

## Regional entries (added ~7:50 PM ET)

### 20. [CN] LookAtMyQuant: Qwen4-35B-A3B in ~3.5 GB of RAM by streaming experts from SSD, measured on a base M1 8 GB at 1.4–1.7 tok/s
- **Date & Sources:** GitHub benchmark issue opened Dec 16, 2026, 2:01 AM ET (benchmark dated Dec 15) — [LookAtMyQuant issue #34](https://github.com/ShinMegamiBoson/lookatmyquant/issues/34), [repo](https://github.com/ShinMegamiBoson/lookatmyquant), [build table](https://lookatmyquant.com/qwen4/), [3.5 GB model card](https://huggingface.co/shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-3.5-17.1GB). Chinese X post, Dec 18, 5:28 AM ET: [linxuKieran](https://x.com/linxuKieran/status/2133871896617689592) ("69GB → about 3.5GB… a 2020 base M1 MacBook Pro… only 1.7 tokens per second when coding"). Japanese fact-check, Dec 12: [note.com 神海](https://note.com/kamiumi_ai/n/n640b96c9444e). Speed-up PR (open, unmerged), Dec 10: [PR #22](https://github.com/ShinMegamiBoson/lookatmyquant/pull/22).
- **What happened:** LookAtMyQuant (by Shin Megami Boson) is a quantization compiler with an MLX runtime. Its two smallest Qwen4-35B-A3B builds (3.5 GB and 5.3 GB) keep only frequently used experts in RAM and read the rest, plus the n-gram table, from SSD on demand. The 3.5 GB build uses ~19.9 GB of disk.
- **Hardware & Numbers:** **MacBook Pro 13-inch (2020), Apple M1, 8 GB unified memory**, macOS 27.2.1, LookAtMyQuant 0.8.5, MLX 0.32.5.
  - React/TypeScript coding prompt, 256 output tokens: **1.4 tok/s** without MTP, **1.7 tok/s** with MTP (+21%). MTP cut prompt processing from 6.4 to 2.3 tok/s.
  - Memory: 7.0–7.15 GB used, 1.7–2.9 GB swap.
  - Author's figures on an **M5 Max**: 3.5 GB build 9.8 tok/s; fully resident 11.8 GB build 43.5 tok/s.
  - A user on a **base M4 16 GB** measured 1.5–2.1 tok/s on the 3.5 GB build.
  - PR #22 (open) reports the base M4 16 GB going from 1.4–2.0 to 4.6–5.6 tok/s by removing a GPU sync after each streamed expert. It was not tested on 8 GB devices.
- **M1 16 GB Takeaway:** Streaming a 35B MoE from SSD makes it fit even 8 GB, but on M1-class machines decode stays at ~1.5–2 tok/s. That is far below the ~25–30 tok/s qwen4m1 gets with Qwen4 on a base M1 16 GiB (entry 15), and nowhere near 60. Use streaming only to fit a model, not to go faster. PR #22's sync removal is a useful idea if we ever stream experts.
- **Escalation:** Watch

### 21. [CN] Qwen4-35B-A3B at ~1-bit (IQ1_S) on 16 GB Macs: M1 Pro 16 GB reports disagree (29.4 vs 3–5 tok/s)
- **Date & Sources:** Dec 9, 10:26 PM ET — [ASMD_BLSH on X](https://x.com/ASMD_BLSH/status/2130866834278658485); Dec 11, 08:40 UTC+8 (Dec 10, 7:40 PM ET) — [苏米客 guide](https://www.xmsumi.com/detail/4824)
- **What happened:** Two Chinese write-ups describe running Qwen4-35B-A3B on a 16 GB M1 Pro MacBook Pro with the Unsloth UD-IQ1_S GGUF (21.3 GB file). The n-gram / per-layer embedding table stays on SSD, llama.cpp uses mmap with lazy mode, 4K context, single request.
- **Hardware & Numbers:** **MacBook Pro, M1 Pro, 16 GB unified memory** (not base M1).
  - ASMD_BLSH: a 54-token short request took ~4.81 s, "about 29.36 token/s"; first health check ready in ~42 s; weights ~9.8 GB in memory after the table is left on SSD.
  - 苏米客: "generation speed about 3–5 tok/s" on M1 Pro 16 GB with IQ1_S.
  - Quality cost quoted by ASMD_BLSH from Unsloth's 300-question sample: IQ1_S 89.6%, IQ1_M 93.4%, IQ4_XS 95.2%.
- **M1 16 GB Takeaway:** The two reports conflict by roughly 6–10x, and neither is a base M1. Treat ~29 tok/s as unverified. Even if it held on an M1 Pro, base M1 has about a third of the M1 Pro's bandwidth, so it would not reach that. The useful, reproducible part is the recipe: IQ1_S plus leaving `per_layer_token_embd` on CPU/SSD to fit 16 GB. For speed, entry 15's ~2-bit IQ2_XXS results are the better base-M1 reference.
- **Escalation:** FYI

### 22. [JP] Base M1 16 GB Mac mini: 27B at 2-bit runs alone at ~4.1 tok/s; splitting a 4-bit 27B with an iPad over USB gives ~3.6 tok/s
- **Date & Sources:** Nov 13, 2026, 5:03 PM ET (Nov 13, 07:03 JST) — [note.com ALEXI5K, 「メモリの少ないM1 Macで、載らないはずの27Bを動かした話」 ("Running a 27B that shouldn't fit on a low-memory M1 Mac")](https://note.com/lllm2026/n/n010f6d6bb7a7). The detailed measurements are in the free part of the article.
- **What happened:** The author tried to run Qwen3.8 27B on a 16 GB M1. They tested the 2-bit model alone, then used **Backburner** (MIT-licensed) to split layers between the Mac and an iPad or iPhone over USB, so the 4-bit model could run.
- **Hardware & Numbers:** **Mac mini M1 (8-core, 16 GB)**; GPU working-set limit (`recommendedMaxWorkingSetSize`) measured at 12,713 MB. Partner devices: iPad Air 13-inch (M3) and iPhone Air.
  - **M1 alone, Qwen3.8 27B IQ2_XS (~9.1 GB), 16K context, q8_0 KV:** decode **4.11 / 4.13 tok/s** on short input; **3.44 / 3.48 tok/s** after 4K; prefill **~25.3–25.6 tok/s** at 2K and 4K. Swap was 4.1 GB.
  - **M1 + iPad Air, 4-bit IQ4_XS (~15.5 GB):** Mac holds layers 0–51 (10.93 GB), iPad holds layers 52–63 plus the output layer (3.62 GB). Decode ~3.6 tok/s (3.54 / 3.60) over a 10 Gb/s cable.
  - n-gram speculative decoding lifted copy-style input to **7.61 tok/s**, but gave no gain on normal conversation (3.64 vs 3.67).
  - Without a reboot, swap made decode fall to ~0.6 tok/s.
  - The author estimates the M1 side ran at ~54 GB/s effective, close to M1's ~68 GB/s.
- **M1 16 GB Takeaway:** This is a direct base-M1 16 GB measurement. A dense 27B, even at 2-bit, decodes at only ~4 tok/s, and splitting layers with another device does not make a dense model fast because the M1 side is bandwidth-bound. It confirms dense 20B+ models are the wrong target for 60–100 tok/s. Also noted: reboot before benchmarking, or swap ruins the numbers.
- **Escalation:** Watch (base-M1 baseline for dense models)

### 23. [JP] 8 GB M1 MacBook Air: 30B MoE at 1.4 tok/s; llama.cpp MoE cache made it worse; halving expert top-k doubled speed but hurt accuracy
- **Date & Sources:** note article Dec 23, 2026, 13:00 JST = Dec 22, 11:00 PM ET; X post Dec 22, 11:22 PM ET — [note 限界ローカルAI実験室](https://note.com/genkai_local_ai/n/n63e71bb704ee), [X @genkai_local_ai](https://x.com/genkai_local_ai/status/2135591816540164139)
- **What happened:** A Japanese hobby lab measured Qwen3-30B-A3B-Instruct-2507 Q4_K_M (~18.6 GB) on an 8 GB M1 Air, testing llama.cpp's MoE cache and reduced expert counts.
- **Hardware & Numbers:** **M1 MacBook Air, 8 GB**. llama.cpp 1.1.0 (build 12774), macOS 27.2.1, context 4096, KV q8_0, temperature 0, warm runs.
  - No cache: prefill 2.2 tok/s, decode **1.4 tok/s**.
  - `--moe-cache-mib 512`: decode **0.4 tok/s**, swap grew by ~14.2 GiB.
  - Cache 2048 MiB: swap reached 17.7 GB and the run was killed after more than 12 minutes.
  - top-k 8 → 4 (4 threads): decode 1.4 → **2.8 tok/s**, but 3 of 13 Japanese prompts became wrong where top-k 8 was right.
  - More threads (6 or 8) were slightly slower than 4.
- **M1 16 GB Takeaway:** The machine is an 8 GB base M1, not 16 GB. The lesson still applies to 16 GB: when a MoE is mmap'd from SSD, an extra expert cache can compete with the OS page cache and cause heavy swap. Only enable MoE caching if the model nearly fits. Lowering top-k is a speed/quality trade, not a free win.
- **Escalation:** Watch (relates to entry 11's llama.cpp MoE cache)

### 24. [JP] YouxAI WebGPU engine: Qwen3.5-2B in Chrome on an Apple M1 at ~45–48 tok/s plain, ~81–86 tok/s mean with exact speculative decoding
- **Date & Sources:** Japanese X post Dec 6, 2026, 8:00 AM ET — [rS_alonewolf](https://x.com/rS_alonewolf/status/2129561494472045028). Primary sources: [drafter model card](https://huggingface.co/Ar5en1c/YouxAI-Qwen3.5-2B-Drafter-EAGL1) (drafter created Dec 5, 6:33 PM ET), [engine repo](https://github.com/Ar5en1c/youxai-webgpu), [v0.4.0 release](https://github.com/Ar5en1c/youxai-webgpu/releases/tag/v0.4.0) (Dec 19, 1:01 AM ET). Receipt run: Dec 6, 2:35 AM ET.
- **What happened:** YouxAI Labs' browser engine runs 4-bit Qwen3.5-2B (hybrid Gated DeltaNet + attention) with WGSL kernels. It adds two lossless drafters: a trained 25.93 MiB EAGLE-style head, and Qwen3.5's own MTP head. Later versions load GGUF directly, including ternary PTQ1_0 Bonsai, and can save and restore prompt prefixes.
- **Hardware & Numbers:** **Apple M1**, macOS 27.0.1, Chrome 158. The memory size is not stated.
  - Same-session shootout, EAGL1 drafter: plain mean **47.58 tok/s**; with drafter mean **80.73 tok/s** (JSON 86.63, math 95.32, code 83.84, prose 57.15). Chrome RAM peak 2.54 GB. 12 of 12 outputs identical to plain greedy.
  - Native MTP head, separate busy-machine run: plain 44.71, MTP mean **86.35 tok/s** (JSON 88.88, math 98.54).
  - The Japanese post's headline figures (JSON 103.16, math 100.39, six-field average 85.32 tok/s) are **higher than the model card and receipt**, which show 86.63 and 95.32. I use the receipt numbers.
  - v0.4.0 on Apple M1: Ternary-Bonsai-2-4B PTQ1_0 with an MTP side-load 37.61 → 49.31 tok/s. A saved 1,401-token prefix reloads in 117.5 ms vs 10.8 s to prefill it cold.
- **M1 16 GB Takeaway:** This is the first measured route to the 60–100 tok/s band on a base M1, but only for a **2B** model, and through WebGPU in the browser. It shows that a ~2B 4-bit model plus an exact drafter can roughly double decode on M1, with the biggest gains on structured output (JSON, math, code) and little on prose (1.18x). Worth testing the same MTP/EAGLE drafting on small models in native MLX or Metal. It does not show 8B–20B models reaching 60 tok/s.
- **Escalation:** **High-leverage -> AL-0/Pip** (exact speculative decoding on small models on base M1; prefix save/restore)

### 25. [KR] Sushi: low-bit STQ / EXL3-Affine Metal engine with a 16 GB streaming recipe for Qwen4-35B-A3B, but no 16 GB or M1 speed published
- **Date & Sources:** Korean-language X post Dec 19, 2026, 12:33 PM ET — [xxxdemo9](https://x.com/xxxdemo9/status/2134341392927248564) (Sushi v1.11.1, Dec 19). Repo latest release [v1.11.2](https://github.com/beamivalice/sushi/releases/tag/v1.11.2), Dec 21, 6:02 AM ET. [Sushi repo](https://github.com/beamivalice/sushi), [streaming guide](https://github.com/beamivalice/sushi/blob/main/docs/usage-streaming.md).
- **What happened:** Sushi is an Apple Silicon inference server with its own Metal engine ("Sushi Cooler", no MLX). It serves low-bit Sushi Trellis Quant (STQ) and EXL3-Affine packs. Its README gives a recipe for streaming Qwen4-35B-A3B STQ-2.25bpw on a 16 GB Mac: raise the GPU wired limit to 12 GiB, keep the 38.15 GiB n-gram table on SSD, and cap memory with `--memory-budget-gb 10`, with MTP and 8-bit KV.
- **Hardware & Numbers:** No speed is given for the 16 GB setup, and no base-M1 numbers appear. Published speeds are on M5-class machines, e.g. M5 Ultra streaming a 422B model. A historical table lists a 32 GB M1 Max at ~20 tok/s on a streamed Qwen3.8 2bpw pack.
- **M1 16 GB Takeaway:** Another way to fit Qwen4 on 16 GB by streaming, with the same wired-limit tweak (12,288 MB) seen in Splash-M1 (entry 16). Without a 16 GB speed figure, it can't be ranked against qwen4m1's ~25–30 tok/s on base M1 16 GiB. Low priority unless someone posts M1 numbers.
- **Escalation:** FYI

### Regional items checked but not added
- **[JP] Inkling-2-Mini-Half on an M1 MacBook Air** ([sotongshi, Nov 25](https://x.com/sotongshi/status/2125531593318297758)): ~9 tok/s, 9.0 GB peak memory. The Air's memory size is not stated, and I could not find the model published under that name.
- **[JP] Zenn M1 Air 8 GB with Ollama** ([debay, Dec 15](https://zenn.dev/debay/articles/local-llm-m1-ollama-trial-2026)): Qwen3 4B ~13.6 tok/s, 1.7B ~33–34 tok/s. Consistent with entry 3; no new technique.
- **[JP] note: 16 GB Mac with Qwen3.5-4B/9B** ([mojiokoshi_duc, Nov 24](https://note.com/mojiokoshi_duc/n/nb8fd1e448598)): the ~20 tok/s figure is Qwen3.5-9B on a **Mac mini M4 16 GB**. The M1 16 GB Air is only described qualitatively.
- **[CN] X @frankzeng2020, Dec 19:** "16G M1" generated ~2 tok/s and ran out of GPU memory on a 2-bit model. The reply does not name the model.
- **[CN] X posts on M1 Max / M1 Pro Qwen4** (44.2 tok/s M1 Max 64 GB; 59 tok/s M1 Max 32 GB) and the TB4 two-M1-Pro setup: not base M1; the TB4 item is already entry 12.
- **[KR] @gnh1201, Nov 14–15:** combined BitNet / AngelSlim sub-2-bit forks of llama.cpp. No Apple Silicon benchmark.
- **[KR] @ShonerStyle, Dec 4:** Qwen4 memory-tier guide; speeds given only for M5 Max (~118 tok/s) and RTX 5090.

## Recommended passes to Algorithm Chief (AL-0) / Pip (recommendations only; no teammate was messaged)
1. **Hybrid Mamba-3 + attention MoE with ~1–1.5B active (Olala-v1.0-mini-7A1B)** — benchmark on the base M1 16 GB with `OLALA_MOE_V3=0`. Published: ~62 tok/s on M1 Pro 16 GB (MLX q5e6), ~86 tok/s on M5 Air 16 GB. Base-M1 speed is unknown.
2. **Base-M1 attention/KV findings** — default to GQA/MQA + f16/q8_0 KV + flash attention. Avoid q4_0 KV on GQA/MQA. Don't assume MLA helps on M1.
3. **Prefill / prefix caching** — a measured ~86 tok/s prefill on base M1 16 GB makes long agent prompts the latency bottleneck.
4. **Ternary Metal kernels** — TQ1_0 decode is ALU-bound on trit decode. Faster packed/integer trit decode is a possible custom-engine win. Small ternary models are the speed-relevant target.
5. **Resident small-active MoE vs expert streaming** — streaming fits big MoEs but caps speed. Keep the working set resident for the 60–100 tok/s goal.

**Added in the ~6:30 PM ET refresh:**

6. **Base-M1 16 GB baseline for Qwen4-35B-A3B (entry 15):** ~25–30 tok/s with qwen4m1 (IQ2_XXS, SSD-streamed experts, DFlash2), vs ~10–11 tok/s for llama.cpp builds on the same Mac. Use this as the measured yardstick. Closing the gap from ~30 to 60 tok/s on base M1 needs roughly half the active bytes per token or a higher draft acceptance rate.
7. **M1-tuned engines (entries 15–16):** qwen4m1 and Splash-M1 both beat stock llama.cpp on base M1 / M1-class hardware for Qwen4. Worth head-to-head testing on our machine, alongside Olala (entry 4).

**Added in the ~7:50 PM ET regional sweep:**

8. **Exact speculative decoding on small models on base M1 (entry 24):** Qwen3.5-2B in Chrome/WebGPU on an Apple M1 went from ~45–48 tok/s plain to ~81–86 tok/s mean with its MTP head or an EAGLE drafter, with identical output. Worth testing native MTP/EAGLE drafting for ~2B models in MLX/Metal. This is a 2B result, not evidence for 8B–20B.
9. **Streaming is for fitting, not speed (entries 20, 23, 25):** SSD-streamed 30–35B MoEs on 8 GB base M1 machines decode at ~1.4–1.7 tok/s, and an MoE cache made an 8 GB M1 Air slower through swap.
10. **Dense 27B on base M1 16 GB (entry 22):** ~4.1 tok/s at 2-bit on a Mac mini M1 16 GB. Dense 20B+ is not a path to 60 tok/s.

