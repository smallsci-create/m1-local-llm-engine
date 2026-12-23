# Wave 3 ("Sideways Search") — Shared Correctness & Benchmark Harness

**Owner:** Referee (sole authority for `GATE S<n>` lines, kill enforcement, `experiments.tsv`, `survivors.md`)
**Target:** Apple M1 (8-core GPU), 16 GB unified RAM, stock macOS
**Operating context:** 4K = 4096 tokens, fixed across Wave 3
**Harness status:** BUILT and dry-run verified on the Linux build box. **Wave 3 remains on HOLD** until the harness reproduces the Wave 2 M1 baseline tok/s on the Apple M1 16 GB. No Wave 2 baseline has been measured yet (`protocol.md` section 14: "No instrument has been executed on an Apple M1 yet"). No M1 timing exists in this harness or ledger.

Files:

| Path | Purpose |
|---|---|
| `/workspace/wave3/harness/harness.py` | Harness (executable script and importable module) |
| `/workspace/wave3/harness/run_exp.sh` | Portable wrapper: pre-registration check, 45-min build budget, 10-min run budget, KILL logging |
| `/workspace/wave3/harness/harness.md` | This document (symlinked from `/workspace/wave3/harness.md`) |
| `/workspace/wave3/harness/examples/builder_a_kernel_plugin.py` | Runnable Builder A example plugin (CPU stub, dry-run only) |
| `/workspace/wave3/harness/examples/builder_b_model_plugin.py` | Runnable Builder B example plugin (CPU stub, dry-run only) |
| `/workspace/wave3/experiments.tsv` | Append-only ledger |
| `/workspace/queue.tsv` | Pre-registration queue (EXP-001 … EXP-024) |

---

## 1. Wave 3 Referee rules (enforced by the harness)

1. **Pre-registration required.** The `--exp-id` must exist in `/workspace/queue.tsv` (column `id`; `family`, `builder`, `bottleneck`, `kill_criteria` are read from there). An unregistered ID is **REJECTED** before any build or timing and writes no ledger row (exit code 3). `run_exp.sh` performs this check before running `--build-cmd`.
2. **Correctness before speed.** Correctness runs first. If it is `FAIL`, tok/s is still recorded when it was measured (or `N/A` if timing was skipped or aborted) for diagnostics, but `verdict=FAIL`, and the row never counts as a win or survivor.
3. **Kill budget.** 45 min (2700 s) build, enforced by `run_exp.sh --build-cmd`. 10 min (600 s) run, enforced by `run_exp.sh` around the harness and again inside `harness.py` by wall clock. An overrun appends `verdict=KILL` (exit code 4). Budgets can be lowered for testing but never raised above the Referee limits. An experiment whose latest real row is `KILL` is rejected on rerun unless the Referee passes `--rerun-killed`.
4. **Wave cap.** 60 experiments. The harness counts non-dry-run rows in `experiments.tsv`. At 60 it rejects new real runs.
5. **Bottleneck routing.** Rows whose queue `bottleneck` is `prefill` (or that are flagged `--flop-only`) are FLOP-only. A passing one gets `verdict=ROUTED`, `routed_to=Wave2-M2`, and never counts as a decode win.
6. **Append-only ledger.** Rows are appended under an exclusive `fcntl.flock`, and the file is fsync'ed. Nothing rewrites or deletes existing rows. The harness refuses to append if the header does not match the schema.
7. **Baseline.** `delta_vs_baseline` is computed only against a reproduced Wave 2 M1 baseline supplied by the Referee (`--baseline-tok-s` or `/workspace/wave3/baseline.json` with key `decode_tok_s_4k`). Until then it reads `PENDING_BASELINE`, and a passing decode run gets `verdict=PENDING_BASELINE`. Modeled figures (for example the 10.6 tok/s in `queue.tsv`) are never used as the baseline.
8. **Verdicts.** `WIN` (provisional, pending Referee confirmation) / `LOSS` / `FAIL` / `KILL` / `ROUTED` / `PENDING_BASELINE`, plus `DRY_RUN_PASS` / `DRY_RUN_FAIL` / `DRY_RUN_ERROR` for dry runs. A decode run is a `LOSS` if its 4K delta is <= 0 or below the `< +X tok/s` threshold parsed from its `kill_criteria`. Quality clauses in `kill_criteria` (dPPL, needle, and so on) are copied into `notes` for the Referee and are not auto-evaluated.
9. **Dry-run never fabricates M1 numbers.** Dry-run rows write `PENDING_M1_HW` in every tok/s column and tag `notes` with `DRY_RUN_LINUX`. A dry run refuses to append to the canonical `/workspace/wave3/experiments.tsv`. With no `--tsv-path`, it writes to `${TMPDIR:-/tmp}/wave3_harness_dryrun/experiments.tsv`.

## 2. Pinned stack (from protocol.md section 3)

| Component | Pin |
|---|---|
| mlx | == 0.33.0 |
| mlx-lm | == 0.32.2 (tag v0.32.2 = 93e6d4a6447b3080861985947f0820e76fcb957d; Python >= 3.11) |
| Dense ruler | mlx-community/Qwen3-8B-4bit @ 545dc4251c05440727734bcd94334791f6ab0192 |
| MoE baseline | mlx-community/DeepSeek-V2-Lite-Chat-4bit-mlx @ a33a8ad64477b9ca7a65b6dc1d8c06c997f87216 |
| MoE alternate (not the ruler) | mlx-community/DeepSeek-Coder-V2-Lite-Instruct-4bit-mlx @ 5f60ee33ba169428b5bc249b05b5b99f827d2e5e |
| llama.cpp | tag b13542 = 8f504eec6c21bf13002fb32ffde8996deb14744f |
| TQ1_0 model | brunopio/Llama3-8B-1.58-100B-tokens-GGUF @ d0edcae1715f2be182b9885a9d8ef8209f2d74d9, file Llama3-8B-1.58-100B-tokens-TQ1_0.gguf, sha256 83282fd9a6871536d773758d8c9b7d54f299122405a0f4a396e6bd60c581d337 |

`harness.py --print-pins` prints these pins and checks that each one still appears in `protocol.md`. On Apple Silicon, a real run checks the installed `mlx` and `mlx-lm` versions and stops with `VERSION_MISMATCH` if they differ. On a non-M1 host a real run stops with `NOT_M1`, and `--check-env --dry-run` reports `DRY_RUN_LINUX`.

Timing follows protocol.md sections 7–9. Each context gets 1 warm-up pass, then 3 timed runs. Decoding is greedy (temp 0.0) with 128 generated tokens. Decode tok/s = (generation_tokens − 1) / (t_end − t_first). The protocol.md section 8 confounder controls (AC power, Low Power Mode off, Nominal thermal state, background apps closed) apply to every M1 run.

## 3. Correctness gates

**Kernel mode (`--mode kernel`).** For every shape in the plugin's `PRIMARY_SHAPES` and `HELD_OUT_SHAPES`, the harness calls `run_kernel_ref(shape, seed)` and `run_kernel_cand(shape, seed)` with a fixed seed (default 0).
- `max_abs_err = max |cand − ref|`
- `max_rel_err = max_abs_err / max|ref|` (normalized by the reference tensor scale so near-zero elements do not blow up the ratio)
- Defaults: `atol = rtol = 1e-2`. A plugin may set `ATOL`/`RTOL`, or the CLI may pass `--atol/--rtol`, but only to tighten. Anything looser is clamped to 1e-2.
- At least one held-out shape is required. With none declared, the result is `FAIL` (`heldout=MISSING`).
- Size mismatches and NaN/Inf values are `FAIL`.
- Alternative: a plugin can implement `check_correctness(ctx) -> {"status", "max_abs_err", "max_rel_err", "held_out_pass"}`.

**Model mode (`--mode model`).** Deterministic greedy decoding with a fixed seed. For every prompt in `PRIMARY_PROMPTS` and `HELD_OUT_PROMPTS`:
- logit `D_KL` = mean KL(reference ‖ candidate) in nats over positions. Hard floor: **<= 0.035**.
- Top-1 agreement = fraction of positions with the same argmax. Hard floor: **>= 88%**.
- 0 degenerate repetition loops. The automatic detector flags an n-gram (1–8 words or tokens) repeated consecutively at least 4 times when the repeated span covers at least half the output, or reaches the end and spans at least 32 units.
- At least one held-out prompt is required. With none declared, the result is `FAIL`.
- Alternative: `check_correctness(ctx) -> {"d_kl", "top1_agreement", "held_out_pass", "loops" | "generated_text" | "generated_tokens"}`.

## 4. Timing and statistics

- Contexts: default `--contexts 2048,4096`. `1024,2048,4096` is also supported. 4096 is the primary gate context and must be included.
- `--warmup 1 --runs 3` (real runs require at least 3).
- For each context the harness computes median, mean, stdev, CV%, min, and max of `decode_tok_s`, plus prefill tok/s and TTFT when the plugin reports them. The 4K median, mean, and CV% go in their own columns. The 4K samples, stdev, min, and max go in `notes`.
- `run_benchmark(ctx, context_len)` must return a dict with `decode_tok_s` (end-to-end decode at that KV length, measured as in protocol.md) and optionally `prefill_tok_s`, `ttft_ms`, `peak_mem_gb`, and `notes`.

## 5. experiments.tsv schema

```
timestamp	exp_id	family	builder	bottleneck	mode	pre_registered	correctness	max_err_or_dkl	top1_or_heldout	ctx_short_tok_s	ctx_4k_median_tok_s	ctx_4k_mean_tok_s	ctx_4k_cv_pct	delta_vs_baseline	build_min	run_min	verdict	routed_to	repro_cmd	notes
```

- `timestamp`: ISO 8601 in America/Detroit time (UTC−5).
- `max_err_or_dkl`: `abs=…;rel=…` for kernel mode, `dkl=…` for model mode.
- `top1_or_heldout`: `heldout=PASS|FAIL|MISSING` for kernel mode; `top1=…;heldout=…;loops=…` for model mode.
- `ctx_short_tok_s`: median decode tok/s at the short contexts, for example `1024:…;2048:…`.
- `build_min` is supplied by `run_exp.sh`. `run_min` is the harness wall time in minutes.
- `repro_cmd`: the exact harness command line.

## 6. Plugin contract (Builder A and Builder B)

A plugin is a Python file passed with `--plugin`. `ctx` is a dict with attribute access holding `exp_id, mode, seed, dry_run, queue_row, contexts, runs, gen_tokens (128), warmup_gen_tokens (32), temperature (0.0), pinned`.

| Function | Required | Purpose |
|---|---|---|
| `setup(ctx) -> dict \| None` | optional | Load models or compile kernels once |
| `run_kernel_ref(shape, seed)`, `run_kernel_cand(shape, seed)` | kernel mode (or `check_correctness`) | Reference and candidate outputs |
| `PRIMARY_SHAPES`, `HELD_OUT_SHAPES` | kernel mode | Shape lists; held-out must be non-empty |
| `get_reference_logits(prompt, seed)`, `get_candidate_logits(prompt, seed)` | model mode (or `check_correctness`) | Logits `[T, V]` or `[V]` |
| `generate_text(prompt, seed)` | model mode | Greedy output (str or token ids) for the loop check |
| `PRIMARY_PROMPTS`, `HELD_OUT_PROMPTS` | model mode | Prompt lists; held-out must be non-empty |
| `run_benchmark(ctx, context_len) -> dict` | always | One timed measurement |

### Builder A (kernel mode) template
```
python3 /workspace/wave3/harness/harness.py --write-template kernel --out my_kernel_plugin.py
```
```python
"""Builder A kernel-mode plugin template for the Wave 3 harness."""
MODE = "kernel"
PRIMARY_SHAPES = [(1, 4096, 4096)]          # decode GEMV-like shapes (M, K, N) at 4K
HELD_OUT_SHAPES = [(1, 2048, 11008)]        # shapes NOT used while tuning (required)
# ATOL = 1e-2                               # optional; may tighten, never loosen above 1e-2
# RTOL = 1e-2

def setup(ctx):
    """Optional. Load weights / compile kernels once. ctx has seed, dry_run, pinned."""
    return None

def run_kernel_ref(shape, seed):
    """FP32/FP16 reference output for shape (deterministic in seed)."""
    raise NotImplementedError

def run_kernel_cand(shape, seed):
    """Candidate kernel output for the same shape and seed."""
    raise NotImplementedError

def run_benchmark(ctx, context_len):
    """One timed end-to-end decode measurement with context_len tokens of KV.
    Follow protocol.md: greedy, 128 generated tokens,
    decode_tok_s = (generation_tokens - 1) / (t_end - t_first)."""
    return {"decode_tok_s": None, "prefill_tok_s": None, "ttft_ms": None,
            "peak_mem_gb": None, "notes": ""}
```

Builder A command (M1):
```bash
bash /workspace/wave3/harness/run_exp.sh --exp-id EXP-006 --builder A --mode kernel \
  --plugin /path/to/my_kernel_plugin.py --build-cmd "make -C /path/to/kernel" \
  --contexts 1024,2048,4096
```

### Builder B (model mode) template
```
python3 /workspace/wave3/harness/harness.py --write-template model --out my_model_plugin.py
```
```python
"""Builder B model-mode plugin template for the Wave 3 harness."""
MODE = "model"
PRIMARY_PROMPTS = ["<primary prompt, trimmed to exactly the context length>"]
HELD_OUT_PROMPTS = ["<held-out prompt not used while tuning>"]   # required

def setup(ctx):
    """Optional. Load pinned reference + candidate models; greedy (temp=0.0)."""
    return None

def get_reference_logits(prompt, seed):
    """Reference logits [T, V] (or [V]) from the FP16 / baseline model."""
    raise NotImplementedError

def get_candidate_logits(prompt, seed):
    """Candidate logits for the same prompt and positions."""
    raise NotImplementedError

def generate_text(prompt, seed):
    """Greedy candidate generation (>= 64 tokens recommended); str or token id list."""
    raise NotImplementedError

def run_benchmark(ctx, context_len):
    return {"decode_tok_s": None, "prefill_tok_s": None, "ttft_ms": None,
            "peak_mem_gb": None, "notes": ""}
```

Builder B command (M1):
```bash
bash /workspace/wave3/harness/run_exp.sh --exp-id EXP-001 --builder B --mode model \
  --plugin /path/to/my_model_plugin.py --contexts 2048,4096
```

### Dry-run on the Linux box (or anywhere without MLX)
```bash
# built-in synthetic plugins (scenarios: pass | fail | fail-loop)
python3 /workspace/wave3/harness/harness.py --dry-run --exp-id EXP-006 --mode kernel --contexts 1024,2048,4096
python3 /workspace/wave3/harness/harness.py --dry-run --exp-id EXP-008 --mode kernel --dry-scenario fail
python3 /workspace/wave3/harness/harness.py --dry-run --exp-id EXP-001 --mode model
python3 /workspace/wave3/harness/harness.py --dry-run --exp-id EXP-003 --mode model --dry-scenario fail-loop

# your own plugin, dry-run through the wrapper
bash /workspace/wave3/harness/run_exp.sh --dry-run --exp-id EXP-006 --mode kernel \
  --plugin /workspace/wave3/harness/examples/builder_a_kernel_plugin.py

# full automated verification (writes only to a temporary scratch ledger)
python3 /workspace/wave3/harness/harness.py --self-test

# utilities
python3 /workspace/wave3/harness/harness.py --check-registration EXP-006
python3 /workspace/wave3/harness/harness.py --check-env --dry-run
python3 /workspace/wave3/harness/harness.py --print-pins
```

Exit codes: 0 = correctness PASS; 2 = correctness FAIL or plugin error recorded; 3 = REJECTED (unregistered, cap reached, or previously killed); 4 = KILL (budget exceeded); 5 = harness/environment error; 64 = usage error.

---

## Wave 2 M1 Protocol — Reused Verbatim

The section below is a byte-for-byte copy of `/workspace/m1_instrumentation/protocol.md` (sha256 `6edf8d8ec7f66184aa2e7ab0a041be3acd71d1078071860f7318777ace65082b`, 75772 bytes). It begins immediately after the BEGIN marker line and ends immediately before the END marker line.

<!-- BEGIN VERBATIM protocol.md -->
# W2-EBE — M1 Gate Instrumentation Protocol (five-number coordinated run)

## 1. Target hardware and operating context

| Item | Value |
|---|---|
| Hardware | Apple M1 (8-core GPU), 16 GB unified RAM, 1 TB SSD |
| OS | Stock macOS, Apple Silicon; Xcode Command Line Tools; cmake for the llama.cpp build (brew install cmake) |
| Declared gate operating context | **4K = 4096 tokens** (the MoE baseline is also measured at 1K = 1024) |
| Later sweep | M6 records 2K / 4K / 8K / 16K |
| Apple M1 memory bandwidth spec | 68.25 GB/s (decimal GB = 10^9 bytes), upper-bound reference for number 1 |

## 2. The five M1 gate numbers

| # | Number | Instrument | Output line |
|---|---|---|---|
| 1 | Sustained streaming-read bandwidth | m1_bandwidth_probe (1 GiB buffer, >= 3 s warm-up, >= 30 s timed) | M1_GATE\|BANDWIDTH\|... |
| 2 | GPU-wireable memory | m1_bandwidth_probe (probe runs first, buffers released before the 1 GiB allocation) | M1_GATE\|MEMORY\|... |
| 3 | Dense 8B 4-bit ruler at 4K | m1_decode_baseline.py (Qwen3-8B-4bit, ctx=4096) | M1_GATE\|DECODE_BASELINE\|role=dense_8b_4k\|... |
| 4 | Load-bearing MoE baseline at 1K and 4K | m1_decode_baseline.py (DeepSeek-V2-Lite-Chat 4-bit, ctx=1024 and ctx=4096) | M1_GATE\|DECODE_BASELINE\|role=moe_16b_a2.4b_1k\|... and role=moe_16b_a2.4b_4k\|... |
| 5 | Sub-4-bit floor (TQ1_0, Metal) | m1_tq1_floor.sh (llama.cpp b13542, Llama3-8B-1.58 TQ1_0, tg128 @ depth 4096) | M1_GATE\|TQ1_0_FLOOR\|... |

The MoE reference values from the kernel survey, 27.5 tok/s at 1K and 18.3 tok/s at 4K, are what number 4 is compared against. They are survey figures, not measurements from this kit.

## 3. Pinned versions, commits and model revisions (verified live 2026-12-23)

| Component | Pin | Verification |
|---|---|---|
| mlx | == 0.33.0 | PyPI JSON, latest stable |
| mlx-lm | == 0.32.2 | PyPI JSON, latest stable; tag v0.32.2 = 93e6d4a6447b3080861985947f0820e76fcb957d; requires mlx>=0.32.2 on Darwin, Python >= 3.11 |
| Dense model | mlx-community/Qwen3-8B-4bit @ 545dc4251c05440727734bcd94334791f6ab0192 | HF API: gated=false, 4-bit group 64, ~4.62 GB |
| MoE model | mlx-community/DeepSeek-V2-Lite-Chat-4bit-mlx @ a33a8ad64477b9ca7a65b6dc1d8c06c997f87216 | HF API: gated=false, config DeepseekV2ForCausalLM, 64 routed experts + 2 shared, 6 experts/token, quantization bits=4 group_size=64, repo 8,844,878,208 bytes (~8.84 GB). mlx-lm 0.32.2 contains mlx_lm/models/deepseek_v2.py, so no trust_remote_code is needed. |
| MoE alternate (not the ruler) | mlx-community/DeepSeek-Coder-V2-Lite-Instruct-4bit-mlx @ 5f60ee33ba169428b5bc249b05b5b99f827d2e5e | HF API: gated=false, ~8.84 GB |
| llama.cpp | tag **b13542** = 8f504eec6c21bf13002fb32ffde8996deb14744f | Tag b13542 points directly at the merge commit of PR #35093 |
| llama.cpp PR #35093 | "metal: add TQ1_0 ternary matmul support", merged, merge commit 8f504eec6c21bf13002fb32ffde8996deb14744f, merged_at 2026-12-20T06:42:55Z (2026-12-20 01:42:55 AM ET) | GitHub API pulls/35093 and commits |
| TQ1_0 model | brunopio/Llama3-8B-1.58-100B-tokens-GGUF @ d0edcae1715f2be182b9885a9d8ef8209f2d74d9, file Llama3-8B-1.58-100B-tokens-TQ1_0.gguf | HF API: gated=false; size 2,207,544,064 bytes; LFS sha256 83282fd9a6871536d773758d8c9b7d54f299122405a0f4a396e6bd60c581d337. GGUF header (first bytes only): architecture llama, general.file_type 36 = LLAMA_FTYPE_MOSTLY_TQ1_0, 224 tensors of ggml type 34 = GGML_TYPE_TQ1_0, llama.context_length 8192. Base model HF1BitLLM/Llama3-8B-1.58-100B-tokens (a ternary-trained 8B). |
| Bandwidth probe compiler | clang++ -std=c++17 -O3 -fobjc-arc -Wall -Wextra -framework Metal -framework Foundation | Xcode CLT |

Why this TQ1_0 model: it is an ungated, pre-quantized, single-file TQ1_0 GGUF of an 8B-class ternary model (2.21 GB download), so the user does not need to download FP16/BF16 weights and quantize on a 16 GB machine. Other TQ1_0 files found were less suitable: BoscoTheDog/Llama3-8B-1.58-100B-tokens-TQ1_0_gguf_chunked (split into 5 shards), paulccg/Loyal-6GB-TQ1_0-GGUF (27B, 6.16 GB), Aisaieve/maple-preview-TQ1_0-abliterated-GGUF (abliterated MoE). microsoft/bitnet-b1.58-2B-4T-gguf ships only i2_s, not TQ1_0.

## 4. "oMLX v0.2.21 / MLX" — what it is

Verified: **oMLX is a separate project built on top of MLX, not the same thing as mlx / mlx-lm.**
- Repository: jundot/omlx (https://github.com/jundot/omlx, homepage https://omlx.ai), described as "LLM inference server with continuous batching & SSD caching for Apple Silicon — managed from the macOS menu bar", Apache-2.0.
- Release v0.2.21 exists (published 2026-03-25). Its release notes describe server features such as an experimental TurboQuant KV cache and oQe quantization. The latest release at verification time was v0.8.9 (2026-12-23).
- Its v0.2.21 pyproject.toml declares dependencies "mlx>=0.31.1" and "mlx-lm @ git+https://github.com/ml-explore/mlx-lm@564281f", plus mlx-vlm and mlx-embeddings git pins, fastapi and uvicorn. So it wraps MLX/mlx-lm with its own server, scheduler and caching layers.
- oMLX is not published on PyPI under the name "omlx".

Pinning choice: the M1 ruler stays **mlx==0.33.0 + mlx-lm==0.32.2** (plus llama.cpp b13542 for TQ1_0). Numbers measured through an oMLX server would include server scheduling, caching and API overhead and would not be comparable to the direct mlx-lm ruler. If a survey figure was labeled "oMLX v0.2.21 / MLX", treat it as a different stack and do not mix it into the gate comparison without noting that.

## 5. Verified mlx-lm 0.32.2 API facts used by the decode baselines

- stream_generate(model, tokenizer, prompt, max_tokens=256, draft_model=None, stream=..., **kwargs); a List[int] prompt is used as-is; sampler= is forwarded to generate_step.
- make_sampler(temp=0.0) returns greedy_sampler (argmax).
- GenerationResponse fields: text, token, logprobs, from_draft, prompt_tokens, prompt_tps, generation_tokens, generation_tps, peak_memory, finish_reason.
- prompt_tps = prompt_tokens / time until the first generated token is computed.
- generation_tps = generation_tokens / time from the first generated token to the last; about N/(N-1) above the per-step rate. The gate decode_tps is (generation_tokens - 1) / (t_end - t_first); mlx-lm generation_tps is also reported as decode_mlxlm_tps_mean.
- stream_generate stops on EOS; the script clears tokenizer.eos_token_ids so exactly 128 tokens are generated and checks generation_tokens.
- peak_memory = mx.get_peak_memory() / 1e9 (decimal GB).

## 6. llama-bench flags (verified in tools/llama-bench/llama-bench.cpp at b13542)

-d / --n-depth <n> (KV depth filled before the test), -p / --n-prompt <n> (default 512), -n / --n-gen <n> (default 128), -r / --repetitions <n>, -ngl / --n-gpu-layers, -o / --output <csv|json|jsonl|md|sql>, --no-warmup (warm-up is on by default).
The floor uses: -p 0 -n 128 -d 4096 -ngl 99 -r 3 -o json, which measures generation of 128 tokens with 4096 tokens already in the KV cache (tg128 @ d4096). -p 0 is required because the default prompt length is 512.

## 7. Warm-up procedure

- Memory probe: none needed; it runs before the bandwidth benchmark and releases all probe buffers.
- Bandwidth probe: CPU-fills the 1024 MiB buffer with non-zero values, then >= 3.0 s of continuous streaming reads before timing.
- Decode baselines: for each (model, context), 1 warm-up pass = full prefill of the context + 32 generated tokens; mx.clear_cache() and mx.reset_peak_memory() before each timed run.
- TQ1_0: llama-bench default warm-up run before the 3 measured repetitions.

## 8. Confounder controls

Power and thermal:
- AC power, Low Power Mode OFF, normal ambient temperature, lid open, hard surface.
- Start each step with thermal state Nominal. The bandwidth probe prints thermalState at start, after the memory probe, and at the end.
- The coordinated runner sleeps 60 s between steps; extend the cooldown if thermal state is not Nominal.

Memory and background:
- Close browsers, IDEs, Electron apps, VMs; pause Spotlight indexing and Time Machine.
- Check: pmset -g batt ; pmset -g | grep -i lowpower ; memory_pressure ; vm_stat ; sysctl vm.swapusage
- The MoE checkpoint is ~8.84 GB of weights. The decode script unloads the dense model (del, gc.collect(), mx.synchronize(), mx.clear_cache()) before loading it. Make sure at least 11 GB is free/reclaimable before the MoE load.

Memory probe safety:
- Probe cap = min(recommendedMaxWorkingSetSize, 12 GiB); 256 MiB shared chunks; stops on cap, nil allocation, GPU-touch failure, or thermal Serious/Critical. It never allocates past recommendedMaxWorkingSetSize.

Determinism:
- Greedy decoding (temp 0.0), fixed prompts trimmed to exactly the context length (prompt token count verified and logged with a sha256 prefix), fixed 128 generated tokens, greedy outputs compared across runs.
- llama.cpp and model downloads are commit-pinned; the GGUF sha256 is checked before benchmarking.

## 9. Repetition count

- Bandwidth: >= 3 s warm-up + >= 30 s timed; each sample = 4 passes = 4 GiB (about 450-550 samples).
- Each decode measurement: 1 warm-up + 3 timed runs (dense 4K; MoE 1K; MoE 4K).
- TQ1_0: llama-bench warm-up + 3 repetitions (-r 3).

## 10. Standardized one-line outputs (paste all of them back)

Fields are key=value separated by |. Every gate M1-M6 pastes these lines. Example lines below are illustrative format only; the numbers are placeholders, not measurements.

### 10.1 Memory (number 2)
M1_GATE|MEMORY|status=OK|device=Apple M1|model=MacBookPro17,1|recommended_max_ws_gib=10.667|wireable_probed_gib=10.500|chunk_mib=256|chunks_ok=42|probe_cap_gib=10.667|stop_reason=cap_reached|gpu_touch=YES|thermal_after_probe=Nominal

| Field | Meaning |
|---|---|
| status | OK if at least one chunk succeeded, else FAIL |
| recommended_max_ws_gib | device.recommendedMaxWorkingSetSize / 2^30 |
| wireable_probed_gib | highest cumulative shared memory allocated + CPU page-faulted (+ GPU-touched) / 2^30, in 256 MiB steps, bounded by the cap |
| chunks_ok | number of 256 MiB chunks that succeeded |
| probe_cap_gib | min(recommendedMaxWorkingSetSize, 12 GiB) |
| stop_reason | cap_reached, allocation_returned_nil, gpu_touch_failed, thermal_Serious, thermal_Critical, chunk_exceeds_maxBufferLength |
| gpu_touch | YES if the GPU touch kernel ran for each chunk |

Because the probe stops at recommendedMaxWorkingSetSize, wireable_probed_gib measures how much of the recommended working set can actually be allocated, backed and GPU-touched; it is not a search beyond that limit.

### 10.2 Bandwidth (number 1)
M1_GATE|BANDWIDTH|status=OK|device=Apple M1|model=MacBookPro17,1|os=Version 15.x (Build XXXXX)|buf_mib=1024|warmup_s=3.05|timed_s=30.04|samples=470|passes=1880|sustained_gbps=60.10|gpu_sustained_gbps=61.00|mean_gbps=60.12|stdev_gbps=0.40|min_gbps=58.90|max_gbps=61.30|cv_pct=0.67|thermal_start=Nominal|thermal_end=Fair|checksum=OK

Fields: status (OK / NON_DEFAULT_CONFIG / CHECKSUM_FAIL / ERROR), device, model (hw.model), os, buf_mib, warmup_s, timed_s, samples, passes, sustained_gbps (total bytes / 1e9 / wall s), gpu_sustained_gbps (GPU timestamps; -1.00 if unavailable), per-sample mean/stdev/min/max/cv_pct, thermal_start, thermal_end, checksum (GPU reduction vs CPU reference within relative 1e-3).

### 10.3 Decode baselines (numbers 3 and 4)
M1_GATE|DECODE_BASELINE|role=dense_8b_4k|status=OK|model=mlx-community/Qwen3-8B-4bit@545dc4251c05440727734bcd94334791f6ab0192|mlx=0.33.0|mlx_lm=0.32.2|ctx=4096|prompt_tokens=4096|gen_tokens=128|runs=3|ttft_ms_mean=...|ttft_ms_stdev=...|ttft_ms_min=...|ttft_ms_max=...|prefill_tps_mean=...|prefill_tps_stdev=...|prefill_tps_min=...|prefill_tps_max=...|decode_tps_mean=...|decode_tps_stdev=...|decode_tps_min=...|decode_tps_max=...|decode_tps_cv_pct=...|decode_mlxlm_tps_mean=...|peak_mem_gb=...|greedy_identical=YES
M1_GATE|DECODE_BASELINE|role=moe_16b_a2.4b_1k|status=OK|model=mlx-community/DeepSeek-V2-Lite-Chat-4bit-mlx@a33a8ad64477b9ca7a65b6dc1d8c06c997f87216|mlx=0.33.0|mlx_lm=0.32.2|ctx=1024|prompt_tokens=1024|gen_tokens=128|runs=3|...
M1_GATE|DECODE_BASELINE|role=moe_16b_a2.4b_4k|status=OK|model=mlx-community/DeepSeek-V2-Lite-Chat-4bit-mlx@a33a8ad64477b9ca7a65b6dc1d8c06c997f87216|mlx=0.33.0|mlx_lm=0.32.2|ctx=4096|prompt_tokens=4096|gen_tokens=128|runs=3|...

| Field | Meaning |
|---|---|
| role | dense_8b_4k, moe_16b_a2.4b_1k, moe_16b_a2.4b_4k |
| status | OK, LENGTH_MISMATCH, VERSION_MISMATCH, NONDETERMINISTIC, NON_DEFAULT_CONFIG |
| ctx / prompt_tokens / gen_tokens / runs | requested context, reported prompt tokens, generated tokens, timed runs |
| ttft_ms_* | wall time from stream_generate start to first yielded token |
| prefill_tps_* | mlx-lm prompt_tps |
| decode_tps_* | steady-state decode tok/s = (generation_tokens - 1) / (t_end - t_first) |
| decode_mlxlm_tps_mean | mean mlx-lm generation_tps |
| peak_mem_gb | max peak Metal memory over the runs (decimal GB) |
| greedy_identical | YES/NO |

The previous kit's DECODE_BASELINE line had no role field; it is now the dense_8b_4k role line with the same metric fields.

### 10.4 TQ1_0 floor (number 5)
M1_GATE|TQ1_0_FLOOR|status=OK|llama_cpp=b13542@8f504eec6c21|build_commit=8f504ee|model=brunopio/Llama3-8B-1.58-100B-tokens-GGUF@d0edcae1715f2be182b9885a9d8ef8209f2d74d9|file=Llama3-8B-1.58-100B-tokens-TQ1_0.gguf|quant=TQ1_0|test=tg128@d4096|depth=4096|n_gen=128|reps=3|ngl=99|backends=Metal,BLAS|gpu=Apple M1|tg_tps_mean=...|tg_tps_stddev=...|samples_ts=...,...,...|model_size_bytes=2207544064|model_n_params=...

Fields: status (OK / REPS_MISMATCH / PARSE_ERROR / NO_PYTHON / ERROR), llama.cpp tag@commit, build_commit reported by llama-bench, model repo@revision, file, quant, test, depth, n_gen, reps, ngl, backends (check it contains Metal), gpu, tg_tps_mean and tg_tps_stddev (llama-bench avg_ts / stddev_ts), samples_ts (per-repetition tok/s), model_size_bytes, model_n_params.

Paste back the full raw terminal output of the coordinated run, not only the gate lines.

## 11. Coordinated run — one block (writes all kit files, then runs all steps)

```bash
mkdir -p ~/m1_instrumentation && cd ~/m1_instrumentation
cat > m1_bandwidth_probe.mm <<'M1_BW_EOF'
// m1_bandwidth_probe.mm
// Wave 2 Syllabus (W2-EBE) - M1 gate instrumentation: sustained unified-memory
// streaming-read bandwidth probe for Apple Silicon (target: Apple M1 16 GB).
//
// Self-contained Objective-C++. The MSL compute shader is embedded below and
// compiled at runtime with newLibraryWithSource:options:error:.
//
// Build (stock macOS + Xcode Command Line Tools):
//   clang++ -std=c++17 -O3 -fobjc-arc -Wall -Wextra -framework Metal -framework Foundation m1_bandwidth_probe.mm -o m1_bandwidth_probe
// Run:
//   ./m1_bandwidth_probe   (defaults: 1024 MiB buffer, >= 3 s warm-up, >= 30 s timed)
//
// Method:
//   * One MTLBuffer of 1024 MiB (1,073,741,824 bytes, MTLResourceStorageModeShared),
//     filled from the CPU with deterministic non-zero float values so every page is
//     faulted in and physically backed before any GPU work.
//   * Grid-stride loop, unrolled 4x: thread t reads float4 elements t, t+G, t+2G,
//     t+3G (G = threads_per_grid), so consecutive threads read consecutive 16-byte
//     elements (coalesced). The accumulator is reduced with simd_sum plus a
//     threadgroup reduction; one float per threadgroup is written to a tiny output
//     buffer, so the reads cannot be dead-code eliminated. Output is
//     num_threadgroups * 4 bytes per pass (KiB) versus 1 GiB read.
//   * One sample = one command buffer containing PASSES_PER_SAMPLE (4) full passes
//     = 4 GiB of reads. Per-sample GB/s uses host wall clock around
//     commit..waitUntilCompleted; GPU time (GPUEndTime - GPUStartTime) is recorded too.
//   * Sustained GB/s = total_bytes_read / 1e9 / total_wall_seconds (decimal GB, the
//     unit of Apple's 68.25 GB/s M1 memory-bandwidth spec).
//   * After timing, the GPU reduction output is checked against a CPU reference sum.
//   * Before the bandwidth benchmark, a capped GPU-wireable memory probe reports
//     recommendedMaxWorkingSetSize and the highest successfully allocated, page-faulted
//     and GPU-touched amount of shared memory (M1_GATE|MEMORY line).

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <sys/sysctl.h>
#include <vector>

// ---------------------------------------------------------------------------
// Embedded MSL source
// ---------------------------------------------------------------------------
static const char* kShaderSource = R"MSL(
#include <metal_stdlib>
using namespace metal;

kernel void stream_read_f4(device const float4* in       [[buffer(0)]],
                           device float*        out      [[buffer(1)]],
                           constant uint&       n4       [[buffer(2)]],
                           uint gid        [[thread_position_in_grid]],
                           uint gsize      [[threads_per_grid]],
                           uint lid        [[thread_index_in_threadgroup]],
                           uint tg_size    [[threads_per_threadgroup]],
                           uint tg_id      [[threadgroup_position_in_grid]],
                           uint lane       [[thread_index_in_simdgroup]],
                           uint simd_id    [[simdgroup_index_in_threadgroup]],
                           uint simd_width [[thread_execution_width]]) {
    float4 acc = float4(0.0f);
    const uint step = gsize * 4u;
    uint i = gid;
    // 4x unrolled grid-stride reads.
    for (; i + 3u * gsize < n4; i += step) {
        acc += in[i];
        acc += in[i + gsize];
        acc += in[i + 2u * gsize];
        acc += in[i + 3u * gsize];
    }
    // Remainder (never taken when n4 is a multiple of 4 * gsize, as with defaults).
    for (; i < n4; i += gsize) {
        acc += in[i];
    }

    float s = (acc.x + acc.y) + (acc.z + acc.w);
    s = simd_sum(s);

    threadgroup float partial[32];          // Apple GPUs: SIMD width 32, <= 1024 threads/TG
    if (simd_id == 0u && lane < 32u) {
        partial[lane] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0u) {
        partial[simd_id] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid == 0u) {
        uint n_sg = (tg_size + simd_width - 1u) / simd_width;
        float total = 0.0f;
        for (uint k = 0u; k < n_sg; ++k) {
            total += partial[k];
        }
        out[tg_id] = total;
    }
}

// GPU-touch kernel for the wireable-memory probe: reads one uint per 4 KiB page of a
// probe chunk and accumulates it, writing a single uint so the reads cannot be removed.
kernel void touch_pages_u32(device const uint* in   [[buffer(0)]],
                            device uint*       out  [[buffer(1)]],
                            constant uint&     n    [[buffer(2)]],
                            constant uint&     stride_words [[buffer(3)]],
                            uint gid   [[thread_position_in_grid]],
                            uint gsize [[threads_per_grid]]) {
    uint acc = 0u;
    for (uint i = gid; i < n; i += gsize) {
        acc += in[i * stride_words];
    }
    acc = simd_sum(acc);
    if (gid == 0u) {
        out[0] = acc;
    }
}
)MSL";

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------
using Clock = std::chrono::steady_clock;

static double seconds_since(Clock::time_point t0) {
    return std::chrono::duration<double>(Clock::now() - t0).count();
}

static std::string sysctl_string(const char* name) {
    size_t len = 0;
    if (sysctlbyname(name, nullptr, &len, nullptr, 0) != 0 || len == 0) return "unknown";
    std::string s(len, '\0');
    if (sysctlbyname(name, &s[0], &len, nullptr, 0) != 0) return "unknown";
    if (!s.empty() && s.back() == '\0') s.pop_back();
    return s;
}

static uint64_t sysctl_u64(const char* name) {
    uint64_t v = 0;
    size_t len = sizeof(v);
    if (sysctlbyname(name, &v, &len, nullptr, 0) != 0) return 0;
    return v;
}

static const char* thermal_name(NSProcessInfoThermalState s) {
    switch (s) {
        case NSProcessInfoThermalStateNominal:  return "Nominal";
        case NSProcessInfoThermalStateFair:     return "Fair";
        case NSProcessInfoThermalStateSerious:  return "Serious";
        case NSProcessInfoThermalStateCritical: return "Critical";
    }
    return "Unknown";
}

struct Stats {
    double mean = 0, stdev = 0, min = 0, max = 0, cv_pct = 0;
    size_t n = 0;
};

static Stats compute_stats(const std::vector<double>& v) {
    Stats st;
    st.n = v.size();
    if (v.empty()) return st;
    double sum = 0;
    st.min = v[0];
    st.max = v[0];
    for (double x : v) {
        sum += x;
        st.min = std::min(st.min, x);
        st.max = std::max(st.max, x);
    }
    st.mean = sum / static_cast<double>(v.size());
    if (v.size() > 1) {
        double ss = 0;
        for (double x : v) ss += (x - st.mean) * (x - st.mean);
        st.stdev = std::sqrt(ss / static_cast<double>(v.size() - 1));  // sample stdev
    }
    st.cv_pct = st.mean != 0 ? 100.0 * st.stdev / st.mean : 0;
    return st;
}

static void usage(const char* prog) {
    std::printf("Usage: %s [--mib N] [--warmup SEC] [--seconds SEC] [--passes-per-sample K] [--tg N] [--threads N]\n", prog);
    std::printf("Defaults: --mib 1024 --warmup 3 --seconds 30 --passes-per-sample 4 --tg 1024 --threads 256\n");
    std::printf("The M1 gate requires the defaults (buffer >= 1 GiB, warm-up >= 3 s, timed >= 30 s).\n");
}

[[noreturn]] static void die(const std::string& msg) {
    std::fprintf(stderr, "ERROR: %s\n", msg.c_str());
    std::printf("M1_GATE|BANDWIDTH|status=ERROR|reason=%s\n", msg.c_str());
    std::exit(1);
}

// ---------------------------------------------------------------------------
// main
// ---------------------------------------------------------------------------
int main(int argc, const char* argv[]) {
    @autoreleasepool {
        size_t mib = 1024;
        double warmup_s = 3.0;
        double timed_s = 30.0;
        uint32_t passes_per_sample = 4;
        uint32_t num_tg = 1024;
        uint32_t threads_per_tg = 256;

        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            auto need = [&](const char* name) -> const char* {
                if (i + 1 >= argc) die(std::string("missing value for ") + name);
                return argv[++i];
            };
            if (a == "--help" || a == "-h") { usage(argv[0]); return 0; }
            else if (a == "--mib") mib = static_cast<size_t>(std::strtoull(need("--mib"), nullptr, 10));
            else if (a == "--warmup") warmup_s = std::strtod(need("--warmup"), nullptr);
            else if (a == "--seconds") timed_s = std::strtod(need("--seconds"), nullptr);
            else if (a == "--passes-per-sample") passes_per_sample = static_cast<uint32_t>(std::strtoul(need("--passes-per-sample"), nullptr, 10));
            else if (a == "--tg") num_tg = static_cast<uint32_t>(std::strtoul(need("--tg"), nullptr, 10));
            else if (a == "--threads") threads_per_tg = static_cast<uint32_t>(std::strtoul(need("--threads"), nullptr, 10));
            else die("unknown argument: " + a);
        }
        if (mib == 0 || passes_per_sample == 0 || num_tg == 0 || threads_per_tg == 0) die("zero-valued option");
        if (threads_per_tg % 32 != 0 || threads_per_tg > 1024) die("--threads must be a multiple of 32 and <= 1024");

        const uint64_t buf_bytes = static_cast<uint64_t>(mib) * 1024ull * 1024ull;
        if (buf_bytes % 16 != 0) die("buffer size must be a multiple of 16 bytes");
        if (buf_bytes / 16ull > 0xFFFFFFFFull) die("buffer too large for 32-bit element indexing");
        const uint32_t n4 = static_cast<uint32_t>(buf_bytes / 16ull);

        NSProcessInfo* pi = [NSProcessInfo processInfo];
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (device == nil) die("no Metal device found (MTLCreateSystemDefaultDevice returned nil)");

        // ---- metadata ----
        std::string dev_name = std::string([[device name] UTF8String]);
        std::string os_ver = std::string([[pi operatingSystemVersionString] UTF8String]);
        std::string hw_model = sysctl_string("hw.model");
        uint64_t mem_bytes = sysctl_u64("hw.memsize");
        NSProcessInfoThermalState thermal_start = [pi thermalState];

        std::printf("=== m1_bandwidth_probe (W2-EBE M1 gate instrumentation) ===\n");
        std::printf("device.name                    : %s\n", dev_name.c_str());
        std::printf("hw.model                       : %s\n", hw_model.c_str());
        std::printf("hw.memsize                     : %.2f GiB\n", static_cast<double>(mem_bytes) / 1073741824.0);
        std::printf("macOS                          : %s\n", os_ver.c_str());
        std::printf("hasUnifiedMemory               : %s\n", [device hasUnifiedMemory] ? "YES" : "NO");
        std::printf("recommendedMaxWorkingSetSize   : %llu bytes (%.2f GiB)\n",
                    static_cast<unsigned long long>([device recommendedMaxWorkingSetSize]),
                    static_cast<double>([device recommendedMaxWorkingSetSize]) / 1073741824.0);
        std::printf("maxBufferLength                : %llu bytes (%.2f GiB)\n",
                    static_cast<unsigned long long>([device maxBufferLength]),
                    static_cast<double>([device maxBufferLength]) / 1073741824.0);
        std::printf("maxThreadsPerThreadgroup       : %llu\n",
                    static_cast<unsigned long long>([device maxThreadsPerThreadgroup].width));
        std::printf("thermalState (initial)         : %s\n", thermal_name(thermal_start));
        std::printf("lowPowerModeEnabled            : %s\n", [pi lowPowerModeEnabled] ? "YES" : "NO");

        if (buf_bytes > static_cast<uint64_t>([device maxBufferLength])) {
            die("requested buffer of " + std::to_string(buf_bytes) + " bytes exceeds device.maxBufferLength (" +
                std::to_string(static_cast<uint64_t>([device maxBufferLength])) + " bytes)");
        }
        if (threads_per_tg > [device maxThreadsPerThreadgroup].width) die("--threads exceeds maxThreadsPerThreadgroup");
        if (![device hasUnifiedMemory]) {
            std::printf("WARNING: device does not report unified memory; this probe targets Apple Silicon.\n");
        }

        // ---- GPU-wireable memory probe (runs BEFORE the bandwidth benchmark) ----
        // Allocates MTLResourceStorageModeShared chunks of 256 MiB, writes a non-zero
        // uint32 to every 4 KiB page from the CPU (faults in / backs physical pages),
        // then has the GPU read one uint per page. Stops at the cap
        // min(recommendedMaxWorkingSetSize, 12 GiB), when an allocation returns nil,
        // when the GPU touch fails, or when thermalState reaches Serious/Critical.
        // Never allocates past recommendedMaxWorkingSetSize. All probe buffers are
        // released before the 1 GiB bandwidth buffer is allocated.
        double recommended_max_ws_gib = static_cast<double>([device recommendedMaxWorkingSetSize]) / 1073741824.0;
        double wireable_probed_gib = 0.0;
        uint64_t probed_bytes = 0;
        uint32_t probe_chunks_ok = 0;
        std::string probe_stop_reason = "not_run";
        bool probe_gpu_touch = false;
        const uint64_t kChunkBytes = 256ull * 1024ull * 1024ull;
        const uint64_t kHardCapBytes = 12ull * 1024ull * 1024ull * 1024ull;
        uint64_t probe_cap = kHardCapBytes;
        {
            uint64_t rec = static_cast<uint64_t>([device recommendedMaxWorkingSetSize]);
            if (rec > 0 && rec < probe_cap) probe_cap = rec;
        }
        @autoreleasepool {
            NSError* perr = nil;
            id<MTLLibrary> plib = [device newLibraryWithSource:[NSString stringWithUTF8String:kShaderSource]
                                                      options:[[MTLCompileOptions alloc] init]
                                                        error:&perr];
            id<MTLFunction> pfn = plib ? [plib newFunctionWithName:@"touch_pages_u32"] : nil;
            id<MTLComputePipelineState> ppso = pfn ? [device newComputePipelineStateWithFunction:pfn error:&perr] : nil;
            id<MTLCommandQueue> pqueue = ppso ? [device newCommandQueue] : nil;
            id<MTLBuffer> pout = pqueue ? [device newBufferWithLength:sizeof(uint32_t) options:MTLResourceStorageModeShared] : nil;
            probe_gpu_touch = (pout != nil);
            if (!probe_gpu_touch) {
                std::printf("WARNING: GPU-touch kernel unavailable (%s); probe will count CPU page-faulting only.\n",
                            perr ? [[perr localizedDescription] UTF8String] : "unknown");
            }
            NSMutableArray<id<MTLBuffer>>* chunks = [NSMutableArray array];
            probe_stop_reason = "cap_reached";
            std::printf("\n--- GPU-wireable memory probe ---\n");
            std::printf("probe cap                      : %.2f GiB (min of recommendedMaxWorkingSetSize and 12 GiB)\n",
                        static_cast<double>(probe_cap) / 1073741824.0);
            while (true) {
                if (probed_bytes + kChunkBytes > probe_cap) { probe_stop_reason = "cap_reached"; break; }
                if (kChunkBytes > static_cast<uint64_t>([device maxBufferLength])) { probe_stop_reason = "chunk_exceeds_maxBufferLength"; break; }
                NSProcessInfoThermalState ts = [pi thermalState];
                if (ts == NSProcessInfoThermalStateSerious || ts == NSProcessInfoThermalStateCritical) {
                    probe_stop_reason = std::string("thermal_") + thermal_name(ts);
                    break;
                }
                id<MTLBuffer> c = [device newBufferWithLength:static_cast<NSUInteger>(kChunkBytes)
                                                     options:MTLResourceStorageModeShared];
                if (c == nil) { probe_stop_reason = "allocation_returned_nil"; break; }
                // CPU page touch: non-zero uint32 at the start of every 4 KiB page.
                volatile uint32_t* w = static_cast<volatile uint32_t*>([c contents]);
                const uint64_t n_pages = kChunkBytes / 4096ull;
                for (uint64_t pg = 0; pg < n_pages; ++pg) {
                    w[pg * (4096ull / 4ull)] = 0x9E3779B9u ^ static_cast<uint32_t>(pg + probe_chunks_ok);
                }
                bool gpu_ok = true;
                if (probe_gpu_touch) {
                    uint32_t n = static_cast<uint32_t>(n_pages);
                    uint32_t stride_words = 4096u / 4u;
                    id<MTLCommandBuffer> cb = [pqueue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:ppso];
                    [enc setBuffer:c offset:0 atIndex:0];
                    [enc setBuffer:pout offset:0 atIndex:1];
                    [enc setBytes:&n length:sizeof(n) atIndex:2];
                    [enc setBytes:&stride_words length:sizeof(stride_words) atIndex:3];
                    NSUInteger tpg = std::min<NSUInteger>(256, [ppso maxTotalThreadsPerThreadgroup]);
                    NSUInteger groups = 16;
                    [enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(tpg, 1, 1)];
                    [enc endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                    gpu_ok = ([cb status] != MTLCommandBufferStatusError);
                    if (gpu_ok) {
                        // Verify the touched pattern: every page holds a non-zero value.
                        const uint32_t* r = static_cast<const uint32_t*>([c contents]);
                        for (uint64_t pg = 0; pg < n_pages; ++pg) {
                            if (r[pg * (4096ull / 4ull)] == 0u) { gpu_ok = false; break; }
                        }
                    }
                }
                if (!gpu_ok) {
                    probe_stop_reason = "gpu_touch_failed";
                    c = nil;
                    break;
                }
                [chunks addObject:c];
                ++probe_chunks_ok;
                probed_bytes += kChunkBytes;
                std::printf("  chunk %2u OK: cumulative %.2f GiB, device.currentAllocatedSize %.2f GiB\n",
                            probe_chunks_ok, static_cast<double>(probed_bytes) / 1073741824.0,
                            static_cast<double>([device currentAllocatedSize]) / 1073741824.0);
                std::fflush(stdout);
            }
            wireable_probed_gib = static_cast<double>(probed_bytes) / 1073741824.0;
            [chunks removeAllObjects];
            pout = nil;
            pqueue = nil;
            ppso = nil;
            plib = nil;
        }
        NSProcessInfoThermalState thermal_after_probe = [pi thermalState];
        std::printf("recommendedMaxWorkingSetSize   : %.3f GiB\n", recommended_max_ws_gib);
        std::printf("wireable probed                : %.3f GiB (%u x 256 MiB chunks allocated, page-faulted%s)\n",
                    wireable_probed_gib, probe_chunks_ok, probe_gpu_touch ? ", GPU-touched" : "");
        std::printf("probe stop reason              : %s\n", probe_stop_reason.c_str());
        std::printf("device.currentAllocatedSize    : %.3f GiB (after releasing probe buffers)\n",
                    static_cast<double>([device currentAllocatedSize]) / 1073741824.0);
        std::printf("thermalState (after probe)     : %s\n", thermal_name(thermal_after_probe));
        std::printf("\nM1_GATE|MEMORY|status=%s|device=%s|model=%s|recommended_max_ws_gib=%.3f|wireable_probed_gib=%.3f|"
                    "chunk_mib=256|chunks_ok=%u|probe_cap_gib=%.3f|stop_reason=%s|gpu_touch=%s|thermal_after_probe=%s\n\n",
                    probe_chunks_ok > 0 ? "OK" : "FAIL", dev_name.c_str(), hw_model.c_str(),
                    recommended_max_ws_gib, wireable_probed_gib, probe_chunks_ok,
                    static_cast<double>(probe_cap) / 1073741824.0, probe_stop_reason.c_str(),
                    probe_gpu_touch ? "YES" : "NO", thermal_name(thermal_after_probe));
        std::fflush(stdout);

        // ---- buffers ----
        id<MTLBuffer> in_buf = [device newBufferWithLength:static_cast<NSUInteger>(buf_bytes)
                                                  options:MTLResourceStorageModeShared];
        if (in_buf == nil) die("failed to allocate input MTLBuffer of " + std::to_string(buf_bytes) + " bytes");
        const uint64_t out_bytes = static_cast<uint64_t>(num_tg) * sizeof(float);
        id<MTLBuffer> out_buf = [device newBufferWithLength:static_cast<NSUInteger>(out_bytes)
                                                   options:MTLResourceStorageModeShared];
        if (out_buf == nil) die("failed to allocate output MTLBuffer");

        // Deterministic non-zero fill. Writing every element from the CPU faults in and
        // physically backs every page (no lazy zero-page / compressed-zero artifacts).
        {
            Clock::time_point t0 = Clock::now();
            float* p = static_cast<float*>([in_buf contents]);
            const uint64_t n_f = buf_bytes / 4ull;
            for (uint64_t i = 0; i < n_f; ++i) {
                // values in [0.5, 1.5), never zero
                p[i] = 0.5f + static_cast<float>(i % 4096ull) * (1.0f / 4096.0f);
            }
            std::memset([out_buf contents], 0, static_cast<size_t>(out_bytes));
            std::printf("buffer init (CPU fill)         : %.2f s\n", seconds_since(t0));
        }
        // CPU reference sum in double precision.
        double cpu_ref = 0.0;
        {
            const float* p = static_cast<const float*>([in_buf contents]);
            const uint64_t n_f = buf_bytes / 4ull;
            for (uint64_t i = 0; i < n_f; ++i) cpu_ref += static_cast<double>(p[i]);
        }

        // ---- pipeline ----
        NSError* err = nil;
        MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
        id<MTLLibrary> lib = [device newLibraryWithSource:[NSString stringWithUTF8String:kShaderSource]
                                                 options:opts
                                                   error:&err];
        if (lib == nil) {
            die(std::string("MSL runtime compilation failed: ") +
                (err ? std::string([[err localizedDescription] UTF8String]) : std::string("unknown error")));
        }
        id<MTLFunction> fn = [lib newFunctionWithName:@"stream_read_f4"];
        if (fn == nil) die("kernel stream_read_f4 not found in compiled library");
        id<MTLComputePipelineState> pso = [device newComputePipelineStateWithFunction:fn error:&err];
        if (pso == nil) {
            die(std::string("pipeline creation failed: ") +
                (err ? std::string([[err localizedDescription] UTF8String]) : std::string("unknown error")));
        }
        id<MTLCommandQueue> queue = [device newCommandQueue];
        if (queue == nil) die("failed to create command queue");

        std::printf("pipeline threadExecutionWidth  : %llu\n", static_cast<unsigned long long>([pso threadExecutionWidth]));
        std::printf("buffer size                    : %llu bytes (%zu MiB, %.4f GB decimal)\n",
                    static_cast<unsigned long long>(buf_bytes), mib, static_cast<double>(buf_bytes) / 1e9);
        std::printf("float4 elements                : %u\n", n4);
        std::printf("grid                           : %u threadgroups x %u threads = %u threads\n",
                    num_tg, threads_per_tg, num_tg * threads_per_tg);
        std::printf("passes per sample              : %u (%.3f GiB read per sample)\n",
                    passes_per_sample, static_cast<double>(buf_bytes) * passes_per_sample / 1073741824.0);
        std::printf("output bytes per pass          : %llu (%.5f%% of bytes read)\n",
                    static_cast<unsigned long long>(out_bytes), 100.0 * static_cast<double>(out_bytes) / static_cast<double>(buf_bytes));

        MTLSize grid = MTLSizeMake(num_tg, 1, 1);
        MTLSize tg = MTLSizeMake(threads_per_tg, 1, 1);

        // Runs one command buffer with the given number of dispatches (passes).
        auto run_sample = [&](uint32_t passes, double& wall_s, double& gpu_s) -> bool {
            Clock::time_point t0 = Clock::now();
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso];
            [enc setBuffer:in_buf offset:0 atIndex:0];
            [enc setBuffer:out_buf offset:0 atIndex:1];
            [enc setBytes:&n4 length:sizeof(n4) atIndex:2];
            for (uint32_t k = 0; k < passes; ++k) {
                [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
            }
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            wall_s = seconds_since(t0);
            if ([cb status] == MTLCommandBufferStatusError) {
                NSError* e = [cb error];
                std::fprintf(stderr, "ERROR: command buffer failed: %s\n",
                             e ? [[e localizedDescription] UTF8String] : "unknown");
                return false;
            }
            CFTimeInterval t_gs = [cb GPUStartTime];
            CFTimeInterval t_ge = [cb GPUEndTime];
            gpu_s = (t_ge > t_gs && t_gs > 0) ? static_cast<double>(t_ge - t_gs) : -1.0;
            return true;
        };

        // ---- warm-up ----
        double warm_done = 0;
        uint64_t warm_samples = 0;
        {
            Clock::time_point t0 = Clock::now();
            do {
                double w = 0, g = 0;
                if (!run_sample(passes_per_sample, w, g)) die("GPU error during warm-up");
                ++warm_samples;
            } while (seconds_since(t0) < warmup_s);
            warm_done = seconds_since(t0);
        }
        NSProcessInfoThermalState thermal_after_warmup = [pi thermalState];
        std::printf("warm-up                        : %.2f s (%llu samples), thermalState=%s\n",
                    warm_done, static_cast<unsigned long long>(warm_samples), thermal_name(thermal_after_warmup));
        std::fflush(stdout);

        // ---- timed phase ----
        std::vector<double> wall_gbps, gpu_gbps;
        wall_gbps.reserve(4096);
        gpu_gbps.reserve(4096);
        uint64_t gpu_time_missing = 0;
        const double bytes_per_sample = static_cast<double>(buf_bytes) * passes_per_sample;
        double total_wall = 0;
        double total_gpu = 0;
        uint64_t samples = 0;
        {
            Clock::time_point t_begin = Clock::now();
            double next_progress = 5.0;
            do {
                double w = 0, g = 0;
                if (!run_sample(passes_per_sample, w, g)) die("GPU error during timed phase");
                ++samples;
                wall_gbps.push_back(bytes_per_sample / 1e9 / w);
                if (g > 0) {
                    gpu_gbps.push_back(bytes_per_sample / 1e9 / g);
                    total_gpu += g;
                } else {
                    ++gpu_time_missing;
                }
                double el = seconds_since(t_begin);
                if (el >= next_progress) {
                    std::fprintf(stderr, "[progress] %.1f s elapsed, %llu samples\n", el,
                                 static_cast<unsigned long long>(samples));
                    next_progress += 5.0;
                }
            } while (seconds_since(t_begin) < timed_s);
            total_wall = seconds_since(t_begin);
        }
        NSProcessInfoThermalState thermal_end = [pi thermalState];

        const uint64_t passes_total = samples * passes_per_sample;
        const double total_bytes_read = static_cast<double>(buf_bytes) * static_cast<double>(passes_total);
        const double sustained_wall = total_bytes_read / 1e9 / total_wall;
        const double sustained_gpu = (gpu_time_missing == 0 && total_gpu > 0)
                                         ? total_bytes_read / 1e9 / total_gpu : -1.0;

        Stats ws = compute_stats(wall_gbps);
        Stats gs = compute_stats(gpu_gbps);

        // ---- correctness check of the last pass output ----
        double gpu_sum = 0.0;
        {
            const float* o = static_cast<const float*>([out_buf contents]);
            for (uint32_t i = 0; i < num_tg; ++i) gpu_sum += static_cast<double>(o[i]);
        }
        double rel_err = cpu_ref != 0 ? std::fabs(gpu_sum - cpu_ref) / std::fabs(cpu_ref) : std::fabs(gpu_sum - cpu_ref);
        bool checksum_ok = std::isfinite(gpu_sum) && gpu_sum != 0.0 && rel_err < 1e-3;

        std::printf("\n--- results ---\n");
        std::printf("timed samples                  : %llu (x %u passes = %llu passes)\n",
                    static_cast<unsigned long long>(samples), passes_per_sample,
                    static_cast<unsigned long long>(passes_total));
        std::printf("timed elapsed (wall)           : %.3f s\n", total_wall);
        std::printf("total bytes read               : %.0f (%.3f GiB)\n", total_bytes_read, total_bytes_read / 1073741824.0);
        std::printf("sustained wall-clock           : %.2f GB/s (decimal, bytes/1e9/s) = %.2f GiB/s\n",
                    sustained_wall, total_bytes_read / 1073741824.0 / total_wall);
        if (sustained_gpu > 0) {
            std::printf("sustained GPU-timestamp        : %.2f GB/s (sum of GPUEndTime-GPUStartTime = %.3f s)\n",
                        sustained_gpu, total_gpu);
        } else {
            std::printf("sustained GPU-timestamp        : n/a (%llu samples without valid GPU timestamps)\n",
                        static_cast<unsigned long long>(gpu_time_missing));
        }
        std::printf("per-sample wall GB/s           : mean %.2f  stdev %.2f  min %.2f  max %.2f  CV %.2f%%  (n=%zu)\n",
                    ws.mean, ws.stdev, ws.min, ws.max, ws.cv_pct, ws.n);
        if (!gpu_gbps.empty()) {
            std::printf("per-sample GPU  GB/s           : mean %.2f  stdev %.2f  min %.2f  max %.2f  CV %.2f%%  (n=%zu)\n",
                        gs.mean, gs.stdev, gs.min, gs.max, gs.cv_pct, gs.n);
        }
        std::printf("thermalState (final)           : %s\n", thermal_name(thermal_end));
        std::printf("checksum                       : gpu %.6e  cpu_ref %.6e  rel_err %.3e  %s\n",
                    gpu_sum, cpu_ref, rel_err, checksum_ok ? "OK" : "MISMATCH");

        bool defaults_ok = (mib >= 1024) && (warmup_s >= 3.0) && (timed_s >= 30.0) && (total_wall >= 30.0);
        const char* status = !checksum_ok ? "CHECKSUM_FAIL" : (defaults_ok ? "OK" : "NON_DEFAULT_CONFIG");

        std::printf("\nM1_GATE|BANDWIDTH|status=%s|device=%s|model=%s|os=%s|buf_mib=%zu|warmup_s=%.2f|timed_s=%.3f|"
                    "samples=%llu|passes=%llu|sustained_gbps=%.2f|gpu_sustained_gbps=%.2f|mean_gbps=%.2f|stdev_gbps=%.2f|"
                    "min_gbps=%.2f|max_gbps=%.2f|cv_pct=%.2f|thermal_start=%s|thermal_end=%s|checksum=%s\n",
                    status, dev_name.c_str(), hw_model.c_str(), os_ver.c_str(), mib, warm_done, total_wall,
                    static_cast<unsigned long long>(samples), static_cast<unsigned long long>(passes_total),
                    sustained_wall, sustained_gpu, ws.mean, ws.stdev, ws.min, ws.max, ws.cv_pct,
                    thermal_name(thermal_start), thermal_name(thermal_end), checksum_ok ? "OK" : "MISMATCH");
        return checksum_ok ? 0 : 2;
    }
}
M1_BW_EOF
cat > m1_decode_baseline.py <<'M1_DEC_EOF'
#!/usr/bin/env python3
"""m1_decode_baseline.py - Wave 2 Syllabus (W2-EBE) M1 gate decode baselines.

Rulers (pinned):
  mlx            == 0.33.0
  mlx-lm         == 0.32.2
  dense 8B 4-bit == mlx-community/Qwen3-8B-4bit @ 545dc4251c05440727734bcd94334791f6ab0192
  MoE 16B-A2.4B  == mlx-community/DeepSeek-V2-Lite-Chat-4bit-mlx @ a33a8ad64477b9ca7a65b6dc1d8c06c997f87216
                   (ungated, 4-bit, group_size 64, ~8.84 GB repo)

--suite all (default) measures, in one process and strictly sequentially:
  1. dense Qwen3-8B-4bit at ctx=4096           -> M1_GATE|DECODE_BASELINE|role=dense_8b_4k|...
  2. unload dense (del, gc.collect, mx.clear_cache)
  3. MoE DeepSeek-V2-Lite-Chat-4bit at ctx=1024 -> M1_GATE|DECODE_BASELINE|role=moe_16b_a2.4b_1k|...
  4. MoE DeepSeek-V2-Lite-Chat-4bit at ctx=4096 -> M1_GATE|DECODE_BASELINE|role=moe_16b_a2.4b_4k|...
--suite dense or --suite moe runs only that part.

Each measurement: exact context length prompt (token ids), greedy decoding (temp = 0.0),
128 generated tokens, 1 warm-up pass + 3 timed runs.

Verified mlx-lm 0.32.2 API facts this script relies on:
  * stream_generate(model, tokenizer, prompt, max_tokens=256, draft_model=None, ..., **kwargs)
    accepts a List[int] prompt (used as-is, no re-tokenization) and forwards kwargs
    such as sampler= to generate_step.
  * make_sampler(temp=0.0) returns greedy_sampler (argmax); generate_step also defaults
    to greedy_sampler when sampler is None.
  * GenerationResponse fields: text, token, logprobs, from_draft, prompt_tokens,
    prompt_tps, generation_tokens, generation_tps, peak_memory, finish_reason.
  * prompt_tps = prompt_tokens / (time from generation start until the first token is
    computed). generation_tps = generation_tokens / (time from the first token until the
    last generated token), i.e. about N/(N-1) higher than the per-step decode rate.
    decode_tps reported here is the steady-state per-step rate
    (generation_tokens - 1) / (t_end - t_first); mlx-lm generation_tps is also reported.
  * stream_generate stops when it samples an EOS token. To guarantee exactly 128
    generated tokens the tokenizer's eos_token_ids are cleared for the benchmark.
  * peak_memory is mx.get_peak_memory() / 1e9 (decimal GB).
  * mlx-lm 0.32.2 ships mlx_lm/models/deepseek_v2.py, so the DeepSeek-V2 checkpoint loads
    without trust_remote_code.
"""

import argparse
import gc
import hashlib
import importlib.metadata as md
import platform
import statistics
import subprocess
import sys
import time

PINNED_MLX = "0.33.0"
PINNED_MLX_LM = "0.32.2"

DENSE_REPO = "mlx-community/Qwen3-8B-4bit"
DENSE_REVISION = "545dc4251c05440727734bcd94334791f6ab0192"
MOE_REPO = "mlx-community/DeepSeek-V2-Lite-Chat-4bit-mlx"
MOE_REVISION = "a33a8ad64477b9ca7a65b6dc1d8c06c997f87216"

GEN_TOKENS = 128
WARMUP_GEN_TOKENS = 32
TIMED_RUNS = 3

# Deterministic, realistic prose used to build the prompt (repeated as needed).
PROMPT_PARAGRAPHS = [
    "The history of computing is a story of successive abstractions. Early mechanical "
    "calculators automated arithmetic, stored-program machines separated the description "
    "of a computation from the hardware that executed it, and high-level languages let "
    "programmers express algorithms without managing individual registers.",
    "Memory hierarchies exist because fast storage is expensive and slow storage is cheap. "
    "Registers sit closest to the arithmetic units, caches exploit temporal and spatial "
    "locality, main memory holds the working set of running programs, and solid-state "
    "drives keep data that must survive a restart.",
    "A transformer language model processes text as a sequence of tokens. Each layer mixes "
    "information across positions through attention and transforms each position through a "
    "feed-forward network. During generation the key and value projections of earlier "
    "tokens are cached so that every new token only needs to attend to what came before.",
    "Performance engineering begins with measurement. A benchmark must fix the hardware, "
    "the software versions, the inputs, and the stopping conditions, and it must report "
    "variation across repeated runs rather than a single best result.",
    "Unified memory architectures let the processor and the graphics processor share one "
    "pool of physical memory. This removes explicit copies between devices, but it also "
    "means that both processors compete for the same memory bandwidth.",
    "Quantization stores model weights with fewer bits than the original floating-point "
    "representation. Four-bit weights with a per-group scale and bias reduce the bytes "
    "that must be read for every generated token, which matters most when decoding is "
    "limited by memory bandwidth rather than arithmetic throughput.",
    "A mixture-of-experts layer routes each token to a small subset of expert feed-forward "
    "networks. Only the selected experts are read for that token, so the bytes moved per "
    "generated token are much smaller than the total parameter count would suggest.",
]


def pkg_version(name):
    try:
        return md.version(name)
    except md.PackageNotFoundError:
        return "not-installed"


def sysctl(name):
    try:
        out = subprocess.run(["sysctl", "-n", name], capture_output=True, text=True, timeout=5)
        return out.stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def thermal_state():
    """Best-effort NSProcessInfo.thermalState via pyobjc if present; else 'unknown'."""
    try:
        from Foundation import NSProcessInfo  # type: ignore

        s = int(NSProcessInfo.processInfo().thermalState())
        return {0: "Nominal", 1: "Fair", 2: "Serious", 3: "Critical"}.get(s, "unknown")
    except Exception:
        return "unknown"


def stats(values):
    mean = statistics.fmean(values)
    sd = statistics.stdev(values) if len(values) > 1 else 0.0  # sample stdev (n-1)
    return {
        "mean": mean,
        "stdev": sd,
        "min": min(values),
        "max": max(values),
        "cv_pct": (100.0 * sd / mean) if mean else 0.0,
    }


def build_prompt_tokens(tokenizer, n_tokens):
    """Tokenize deterministic prose and trim to exactly n_tokens ids."""
    text = "Read the following technical notes carefully.\n\n"
    block = "\n\n".join(PROMPT_PARAGRAPHS)
    reps = 1
    ids = []
    while True:
        candidate = text + "\n\n".join([block] * reps) + "\n\nQuestion: Summarize the notes above in detail.\nAnswer:"
        ids = tokenizer.encode(candidate, add_special_tokens=False)
        if len(ids) >= n_tokens:
            break
        reps += 1
    ids = list(ids[:n_tokens])
    if len(ids) != n_tokens:
        raise RuntimeError(f"could not build a {n_tokens}-token prompt (got {len(ids)})")
    return ids


def run_generation(stream_generate, mx, model, tokenizer, prompt_ids, sampler, max_tokens):
    """One generation pass. Returns a dict of timings and mlx-lm reported stats."""
    mx.synchronize()
    t0 = time.perf_counter()
    gen = stream_generate(
        model,
        tokenizer,
        prompt_ids,
        max_tokens=max_tokens,
        sampler=sampler,
    )
    responses = []
    t_first = None
    for resp in gen:
        if t_first is None:
            t_first = time.perf_counter()  # first token has been computed and yielded
        responses.append(resp)
    mx.synchronize()
    t_end = time.perf_counter()
    if not responses:
        raise RuntimeError("stream_generate yielded no responses")
    last = responses[-1]
    ttft_s = t_first - t0
    gen_tokens = int(last.generation_tokens)
    decode_window_s = t_end - t_first
    steady = (gen_tokens - 1) / decode_window_s if (gen_tokens > 1 and decode_window_s > 0) else float("nan")
    return {
        "prompt_tokens": int(last.prompt_tokens),
        "generation_tokens": gen_tokens,
        "finish_reason": last.finish_reason,
        "ttft_s": ttft_s,
        "total_s": t_end - t0,
        "prompt_tps": float(last.prompt_tps),
        "prefill_tps_wall": int(last.prompt_tokens) / ttft_s if ttft_s > 0 else float("nan"),
        "generation_tps": float(last.generation_tps),
        "decode_steady_tps": steady,
        "peak_memory_gb": float(last.peak_memory),
        "token_ids": [int(r.token) for r in responses],
        "text": "".join(r.text for r in responses),
    }


def measure(mx, stream_generate, model, tokenizer, sampler, role, repo, revision, ctx,
            runs_n, gen_tokens, versions_ok):
    """Warm-up + timed runs for one (model, context). Prints details and returns the gate line."""
    print(f"\n=== measurement role={role} model={repo}@{revision} ctx={ctx} ===")
    prompt_ids = build_prompt_tokens(tokenizer, ctx)
    prompt_sha = hashlib.sha256(",".join(map(str, prompt_ids)).encode()).hexdigest()[:16]
    print(f"prompt tokens (verified)       : {len(prompt_ids)} (sha256[:16]={prompt_sha})")
    print(f"prompt head ids                : {prompt_ids[:12]}")
    print(f"thermalState (before)          : {thermal_state()}")

    original_eos = set(tokenizer.eos_token_ids)
    tokenizer.eos_token_ids = set()
    try:
        mx.clear_cache()
        mx.reset_peak_memory()
        warm = run_generation(stream_generate, mx, model, tokenizer, prompt_ids, sampler, WARMUP_GEN_TOKENS)
        print(f"warm-up                        : prompt_tokens={warm['prompt_tokens']} "
              f"generated={warm['generation_tokens']} ttft={warm['ttft_s']*1e3:.1f} ms "
              f"prefill={warm['prompt_tps']:.2f} tok/s decode(mlx_lm)={warm['generation_tps']:.2f} tok/s")
        gc.collect()
        mx.clear_cache()

        runs = []
        for i in range(runs_n):
            mx.clear_cache()
            mx.reset_peak_memory()
            r = run_generation(stream_generate, mx, model, tokenizer, prompt_ids, sampler, gen_tokens)
            runs.append(r)
            print(f"run {i+1}                          : prompt_tokens={r['prompt_tokens']} "
                  f"generated={r['generation_tokens']} finish={r['finish_reason']} | "
                  f"ttft={r['ttft_s']*1e3:.1f} ms | prefill={r['prompt_tps']:.2f} tok/s "
                  f"(wall {r['prefill_tps_wall']:.2f}) | decode_steady={r['decode_steady_tps']:.2f} tok/s "
                  f"(mlx_lm generation_tps {r['generation_tps']:.2f}) | peak_mem={r['peak_memory_gb']:.3f} GB | "
                  f"total={r['total_s']:.3f} s")
            gc.collect()
            mx.clear_cache()
    finally:
        tokenizer.eos_token_ids = original_eos

    identical = all(r["token_ids"] == runs[0]["token_ids"] for r in runs)
    print(f"greedy outputs identical       : {'YES' if identical else 'NO'}")
    print(f"generated text (run 1, excerpt): {runs[0]['text'][:160]!r}")

    s_ttft = stats([r["ttft_s"] * 1e3 for r in runs])
    s_pre = stats([r["prompt_tps"] for r in runs])
    s_dec = stats([r["decode_steady_tps"] for r in runs])
    s_dec_mlx = stats([r["generation_tps"] for r in runs])
    peak = max(r["peak_memory_gb"] for r in runs)

    print("--- summary across timed runs (sample stdev) ---")
    print(f"{'metric':<28}{'mean':>12}{'stdev':>12}{'min':>12}{'max':>12}{'cv%':>9}")
    for name, s in [("TTFT (ms)", s_ttft), ("prefill (tok/s)", s_pre),
                    ("decode steady (tok/s)", s_dec), ("decode mlx_lm gen_tps", s_dec_mlx)]:
        print(f"{name:<28}{s['mean']:>12.2f}{s['stdev']:>12.3f}{s['min']:>12.2f}{s['max']:>12.2f}{s['cv_pct']:>9.2f}")
    print(f"peak Metal memory (max over runs): {peak:.3f} GB (decimal)")
    print(f"thermalState (after)           : {thermal_state()}")

    prompt_ok = all(r["prompt_tokens"] == ctx for r in runs) and len(prompt_ids) == ctx
    gen_ok = all(r["generation_tokens"] == gen_tokens for r in runs)
    config_ok = (runs_n == TIMED_RUNS and gen_tokens == GEN_TOKENS)
    if not (prompt_ok and gen_ok):
        status = "LENGTH_MISMATCH"
    elif not versions_ok:
        status = "VERSION_MISMATCH"
    elif not identical:
        status = "NONDETERMINISTIC"
    elif not config_ok:
        status = "NON_DEFAULT_CONFIG"
    else:
        status = "OK"

    line = (
        f"M1_GATE|DECODE_BASELINE|role={role}|status={status}|model={repo}@{revision}"
        f"|mlx={pkg_version('mlx')}|mlx_lm={pkg_version('mlx-lm')}|ctx={ctx}"
        f"|prompt_tokens={runs[0]['prompt_tokens']}|gen_tokens={runs[0]['generation_tokens']}|runs={len(runs)}"
        f"|ttft_ms_mean={s_ttft['mean']:.2f}|ttft_ms_stdev={s_ttft['stdev']:.2f}"
        f"|ttft_ms_min={s_ttft['min']:.2f}|ttft_ms_max={s_ttft['max']:.2f}"
        f"|prefill_tps_mean={s_pre['mean']:.2f}|prefill_tps_stdev={s_pre['stdev']:.2f}"
        f"|prefill_tps_min={s_pre['min']:.2f}|prefill_tps_max={s_pre['max']:.2f}"
        f"|decode_tps_mean={s_dec['mean']:.2f}|decode_tps_stdev={s_dec['stdev']:.2f}"
        f"|decode_tps_min={s_dec['min']:.2f}|decode_tps_max={s_dec['max']:.2f}|decode_tps_cv_pct={s_dec['cv_pct']:.2f}"
        f"|decode_mlxlm_tps_mean={s_dec_mlx['mean']:.2f}"
        f"|peak_mem_gb={peak:.3f}|greedy_identical={'YES' if identical else 'NO'}"
    )
    print(line)
    return status, line


def main():
    ap = argparse.ArgumentParser(description="W2-EBE M1 gate decode baselines (dense 8B 4-bit @4K; MoE 16B-A2.4B @1K and @4K).")
    ap.add_argument("--suite", choices=["all", "dense", "moe"], default="all")
    ap.add_argument("--runs", type=int, default=TIMED_RUNS)
    ap.add_argument("--gen-tokens", type=int, default=GEN_TOKENS)
    ap.add_argument("--allow-version-mismatch", action="store_true",
                    help="continue (with status flag) if installed mlx/mlx-lm differ from the pins")
    args = ap.parse_args()

    mlx_v = pkg_version("mlx")
    mlx_lm_v = pkg_version("mlx-lm")
    versions_ok = (mlx_v == PINNED_MLX and mlx_lm_v == PINNED_MLX_LM)

    print("=== m1_decode_baseline (W2-EBE M1 gate instrumentation) ===")
    print(f"suite                          : {args.suite}")
    print(f"python                         : {platform.python_version()} ({sys.executable})")
    print(f"platform                       : {platform.platform()}")
    print(f"macOS                          : {platform.mac_ver()[0] or 'unknown'}")
    print(f"hw.model                       : {sysctl('hw.model')}")
    memsize = sysctl("hw.memsize")
    if memsize.isdigit():
        print(f"hw.memsize                     : {int(memsize) / 2**30:.2f} GiB")
    print(f"chip                           : {sysctl('machdep.cpu.brand_string')}")
    print(f"mlx                            : {mlx_v} (pinned {PINNED_MLX})")
    print(f"mlx-lm                         : {mlx_lm_v} (pinned {PINNED_MLX_LM})")
    print(f"transformers                   : {pkg_version('transformers')}")
    print(f"dense model                    : {DENSE_REPO}@{DENSE_REVISION}")
    print(f"MoE model                      : {MOE_REPO}@{MOE_REVISION}")
    print(f"thermalState (start)           : {thermal_state()}")

    if not versions_ok:
        msg = (f"installed mlx=={mlx_v}, mlx-lm=={mlx_lm_v} differ from pinned "
               f"mlx=={PINNED_MLX}, mlx-lm=={PINNED_MLX_LM}")
        if not args.allow_version_mismatch:
            print(f"ERROR: {msg}. Re-install the pinned versions (see protocol.md).")
            print(f"M1_GATE|DECODE_BASELINE|role=none|status=VERSION_MISMATCH|mlx={mlx_v}|mlx_lm={mlx_lm_v}")
            return 3
        print(f"WARNING: {msg}; continuing because --allow-version-mismatch was given.")

    import mlx.core as mx
    from mlx_lm import load, stream_generate
    from mlx_lm.sample_utils import make_sampler

    try:
        print(f"mlx device                     : {mx.device_info()}")
    except Exception:
        pass

    sampler = make_sampler(temp=0.0)  # greedy (argmax) in mlx-lm 0.32.2
    results = []

    if args.suite in ("all", "dense"):
        t_load = time.perf_counter()
        model, tokenizer = load(DENSE_REPO, revision=DENSE_REVISION)
        mx.eval(model.parameters())
        print(f"dense model load               : {time.perf_counter() - t_load:.2f} s")
        results.append(measure(mx, stream_generate, model, tokenizer, sampler, "dense_8b_4k",
                               DENSE_REPO, DENSE_REVISION, 4096, args.runs, args.gen_tokens, versions_ok))
        # Fully unload the dense model before loading the ~8.84 GB MoE checkpoint.
        del model, tokenizer
        gc.collect()
        mx.synchronize()
        mx.clear_cache()
        try:
            print(f"after dense unload             : active={mx.get_active_memory()/1e9:.3f} GB "
                  f"cache={mx.get_cache_memory()/1e9:.3f} GB")
        except Exception:
            pass

    if args.suite in ("all", "moe"):
        t_load = time.perf_counter()
        model, tokenizer = load(MOE_REPO, revision=MOE_REVISION)
        mx.eval(model.parameters())
        print(f"\nMoE model load                 : {time.perf_counter() - t_load:.2f} s")
        for ctx, role in [(1024, "moe_16b_a2.4b_1k"), (4096, "moe_16b_a2.4b_4k")]:
            results.append(measure(mx, stream_generate, model, tokenizer, sampler, role,
                                   MOE_REPO, MOE_REVISION, ctx, args.runs, args.gen_tokens, versions_ok))
        del model, tokenizer
        gc.collect()
        mx.clear_cache()

    print("\n=== M1 gate decode summary lines ===")
    for _, line in results:
        print(line)
    return 0 if results and all(st == "OK" for st, _ in results) else 2


if __name__ == "__main__":
    sys.exit(main())
M1_DEC_EOF
cat > m1_tq1_floor.sh <<'M1_TQ1_EOF'
#!/bin/bash
# m1_tq1_floor.sh - Wave 2 Syllabus (W2-EBE) M1 gate, number 5: sub-4-bit floor (llama.cpp TQ1_0, Metal).
#
# Pins (verified 2026-12-23):
#   llama.cpp tag b13542 = commit 8f504eec6c21bf13002fb32ffde8996deb14744f
#     = merge commit of PR #35093 "metal: add TQ1_0 ternary matmul support"
#       (merged 2026-12-20T06:42:55Z = 2026-12-20 01:42:55 AM ET)
#   model: brunopio/Llama3-8B-1.58-100B-tokens-GGUF @ d0edcae1715f2be182b9885a9d8ef8209f2d74d9
#     file Llama3-8B-1.58-100B-tokens-TQ1_0.gguf (2,207,544,064 bytes, ungated)
#     sha256 83282fd9a6871536d773758d8c9b7d54f299122405a0f4a396e6bd60c581d337
#     GGUF header: general.file_type = 36 (MOSTLY_TQ1_0); 224 tensors of type TQ1_0 (ggml type 34)
#     llama.cpp b13542 defines LLAMA_FTYPE_MOSTLY_TQ1_0 = 36 and GGML_TYPE_TQ1_0 = 34.
#     Model context_length = 8192, so depth 4096 + 128 generated fits.
#
# Benchmark: llama-bench text generation of 128 tokens at depth 4096 (-p 0 -n 128 -d 4096),
# all layers on the Metal GPU (-ngl 99), 3 repetitions (-r 3), default warm-up enabled.
#
# Usage: bash m1_tq1_floor.sh
set -uo pipefail

LLAMA_TAG="b13542"
LLAMA_COMMIT="8f504eec6c21bf13002fb32ffde8996deb14744f"
MODEL_REPO="brunopio/Llama3-8B-1.58-100B-tokens-GGUF"
MODEL_REV="d0edcae1715f2be182b9885a9d8ef8209f2d74d9"
MODEL_FILE="Llama3-8B-1.58-100B-tokens-TQ1_0.gguf"
MODEL_SHA256="83282fd9a6871536d773758d8c9b7d54f299122405a0f4a396e6bd60c581d337"
MODEL_BYTES="2207544064"
DEPTH=4096
NGEN=128
REPS=3

WORK="${M1_GATE_DIR:-$HOME/m1_instrumentation}"
SRC="$WORK/llama.cpp-$LLAMA_TAG"
MODEL_DIR="$WORK/models"
MODEL_PATH="$MODEL_DIR/$MODEL_FILE"
JSON_OUT="$WORK/m1_tq1_floor.json"

fail() {
  echo "ERROR: $*" >&2
  echo "M1_GATE|TQ1_0_FLOOR|status=ERROR|reason=$*"
  exit 1
}

mkdir -p "$WORK" "$MODEL_DIR" || fail "cannot create $WORK"
cd "$WORK" || fail "cannot cd $WORK"

echo "=== m1_tq1_floor (W2-EBE M1 gate instrumentation) ==="
echo "macOS                          : $(sw_vers -productVersion 2>/dev/null || echo unknown) ($(sw_vers -buildVersion 2>/dev/null || echo unknown))"
echo "hw.model                       : $(sysctl -n hw.model 2>/dev/null || echo unknown)"
echo "chip                           : $(sysctl -n machdep.cpu.brand_string 2>/dev/null || echo unknown)"
echo "llama.cpp pin                  : $LLAMA_TAG ($LLAMA_COMMIT)"
echo "model pin                      : $MODEL_REPO@$MODEL_REV/$MODEL_FILE"

command -v git >/dev/null 2>&1 || fail "git not found (install Xcode Command Line Tools: xcode-select --install)"
command -v cmake >/dev/null 2>&1 || fail "cmake not found (install with: brew install cmake)"
command -v curl >/dev/null 2>&1 || fail "curl not found"
PY="$(command -v python3 || true)"

# ---- 1. pinned llama.cpp source ----
if [ ! -d "$SRC/.git" ]; then
  git clone --quiet --depth 1 --branch "$LLAMA_TAG" https://github.com/ggml-org/llama.cpp "$SRC" || fail "git clone failed"
fi
HAVE="$(git -C "$SRC" rev-parse HEAD)"
[ "$HAVE" = "$LLAMA_COMMIT" ] || fail "llama.cpp checkout is $HAVE, expected $LLAMA_COMMIT"
echo "llama.cpp checkout             : $HAVE (OK)"

# ---- 2. build llama-bench with Metal ----
BIN="$SRC/build/bin/llama-bench"
if [ ! -x "$BIN" ]; then
  cmake -S "$SRC" -B "$SRC/build" -DGGML_METAL=ON -DCMAKE_BUILD_TYPE=Release >"$WORK/m1_tq1_cmake.log" 2>&1 || { tail -20 "$WORK/m1_tq1_cmake.log"; fail "cmake configure failed (see m1_tq1_cmake.log)"; }
  cmake --build "$SRC/build" --target llama-bench -j "$(sysctl -n hw.ncpu)" >"$WORK/m1_tq1_build.log" 2>&1 || { tail -20 "$WORK/m1_tq1_build.log"; fail "build failed (see m1_tq1_build.log)"; }
fi
[ -x "$BIN" ] || fail "llama-bench binary not found at $BIN"
echo "llama-bench                    : $BIN"

# ---- 3. pinned model download ----
if [ ! -f "$MODEL_PATH" ] || [ "$(stat -f %z "$MODEL_PATH")" != "$MODEL_BYTES" ]; then
  echo "downloading $MODEL_FILE (~2.21 GB) ..."
  curl -L --fail --retry 3 -o "$MODEL_PATH.part" \
    "https://huggingface.co/$MODEL_REPO/resolve/$MODEL_REV/$MODEL_FILE" || fail "model download failed"
  mv "$MODEL_PATH.part" "$MODEL_PATH"
fi
SIZE="$(stat -f %z "$MODEL_PATH")"
SHA="$(shasum -a 256 "$MODEL_PATH" | awk '{print $1}')"
echo "model size                     : $SIZE bytes (expected $MODEL_BYTES)"
echo "model sha256                   : $SHA"
[ "$SHA" = "$MODEL_SHA256" ] || fail "model sha256 mismatch"
echo "GGUF type                      : TQ1_0 (general.file_type 36 = MOSTLY_TQ1_0, verified from header)"

# ---- 4. benchmark: tg128 at depth 4096 ----
echo
echo "--- llama-bench: -p 0 -n $NGEN -d $DEPTH -ngl 99 -r $REPS (warm-up enabled) ---"
"$BIN" -m "$MODEL_PATH" -p 0 -n "$NGEN" -d "$DEPTH" -ngl 99 -r "$REPS" -o json >"$JSON_OUT" 2>"$WORK/m1_tq1_bench.stderr"
RC=$?
cat "$WORK/m1_tq1_bench.stderr" >&2
cat "$JSON_OUT"
[ $RC -eq 0 ] || fail "llama-bench exited with $RC"

# ---- 5. standardized line ----
if [ -n "$PY" ]; then
  "$PY" - "$JSON_OUT" "$LLAMA_TAG" "$LLAMA_COMMIT" "$MODEL_REPO" "$MODEL_REV" "$MODEL_FILE" "$DEPTH" "$NGEN" "$REPS" <<'PYEOF'
import json, sys
path, tag, commit, repo, rev, fname, depth, ngen, reps = sys.argv[1:10]
rows = json.load(open(path))
row = None
for r in rows:
    if int(r.get("n_gen", 0)) == int(ngen) and int(r.get("n_prompt", 0)) == 0 and int(r.get("n_depth", 0)) == int(depth):
        row = r
if row is None:
    print("M1_GATE|TQ1_0_FLOOR|status=PARSE_ERROR|reason=no_tg_row")
    sys.exit(2)
samples = row.get("samples_ts", [])
status = "OK" if len(samples) == int(reps) else "REPS_MISMATCH"
gpu = str(row.get("gpu_info", "unknown")).replace("|", "/")
backends = str(row.get("backends", "unknown")).replace("|", "/")
s = ",".join("%.2f" % float(x) for x in samples)
print(
    "M1_GATE|TQ1_0_FLOOR|status=%s|llama_cpp=%s@%s|build_commit=%s"
    "|model=%s@%s|file=%s|quant=TQ1_0|test=tg%s@d%s|depth=%s|n_gen=%s|reps=%d"
    "|ngl=%s|backends=%s|gpu=%s"
    "|tg_tps_mean=%.2f|tg_tps_stddev=%.2f|samples_ts=%s"
    "|model_size_bytes=%s|model_n_params=%s"
    % (status, tag, commit[:12], row.get("build_commit", "unknown"),
       repo, rev, fname, ngen, depth, depth, ngen, len(samples),
       row.get("n_gpu_layers", "?"), backends, gpu,
       float(row["avg_ts"]), float(row["stddev_ts"]), s,
       row.get("model_size", "?"), row.get("model_n_params", "?"))
)
PYEOF
else
  echo "python3 not found: read avg_ts / stddev_ts from $JSON_OUT manually"
  echo "M1_GATE|TQ1_0_FLOOR|status=NO_PYTHON|llama_cpp=$LLAMA_TAG@$LLAMA_COMMIT|model=$MODEL_REPO@$MODEL_REV|file=$MODEL_FILE|see=$JSON_OUT"
fi
M1_TQ1_EOF
cat > run_m1_gate.sh <<'M1_RUN_EOF'
#!/bin/bash
# run_m1_gate.sh - Wave 2 Syllabus (W2-EBE) coordinated M1 gate run (five numbers).
#
#   1+2. m1_bandwidth_probe : M1_GATE|MEMORY (GPU-wireable memory) and M1_GATE|BANDWIDTH
#   3.   m1_decode_baseline : M1_GATE|DECODE_BASELINE|role=dense_8b_4k   (Qwen3-8B-4bit @ 4K)
#   4.   m1_decode_baseline : M1_GATE|DECODE_BASELINE|role=moe_16b_a2.4b_1k and role=moe_16b_a2.4b_4k
#   5.   m1_tq1_floor.sh    : M1_GATE|TQ1_0_FLOOR (llama.cpp b13542, TQ1_0, tg128 @ depth 4096)
#
# Run from the directory containing the kit files:  bash run_m1_gate.sh
# Steps run strictly one after another. A failing step is recorded and the next step still runs.
set -uo pipefail

KIT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$KIT_DIR" || exit 1
LOG_DIR="$KIT_DIR/logs"
mkdir -p "$LOG_DIR"
STAMP="$(date +%Y%m%d-%H%M%S)"
SUMMARY="$LOG_DIR/m1_gate_summary_$STAMP.txt"

echo "=== W2-EBE M1 gate coordinated run ($STAMP) ==="
echo "kit dir: $KIT_DIR"

echo
echo "##### Step A: memory probe + streaming bandwidth (m1_bandwidth_probe) #####"
if clang++ -std=c++17 -O3 -fobjc-arc -Wall -Wextra -framework Metal -framework Foundation \
     m1_bandwidth_probe.mm -o m1_bandwidth_probe 2>&1 | tee "$LOG_DIR/m1_bandwidth_build_$STAMP.log"; then
  ./m1_bandwidth_probe 2>&1 | tee "$LOG_DIR/m1_bandwidth_probe_$STAMP.log"
else
  echo "M1_GATE|BANDWIDTH|status=ERROR|reason=build_failed"
fi

echo
echo "##### cooldown 60 s #####"
sleep 60

echo
echo "##### Step B: dense 8B 4-bit @4K + MoE 16B-A2.4B @1K/@4K (m1_decode_baseline --suite all) #####"
if [ ! -d .venv ]; then
  python3 -m venv .venv || echo "ERROR: venv creation failed"
fi
# shellcheck disable=SC1091
if [ -f .venv/bin/activate ]; then
  . .venv/bin/activate
  python -m pip install --quiet --upgrade pip
  python -m pip install --quiet "mlx==0.33.0" "mlx-lm==0.32.2" || echo "ERROR: pinned pip install failed"
  python m1_decode_baseline.py --suite all 2>&1 | tee "$LOG_DIR/m1_decode_baseline_$STAMP.log"
  deactivate
else
  echo "M1_GATE|DECODE_BASELINE|role=none|status=ERROR|reason=venv_missing"
fi

echo
echo "##### cooldown 60 s #####"
sleep 60

echo
echo "##### Step C: TQ1_0 floor (m1_tq1_floor.sh) #####"
bash m1_tq1_floor.sh 2>&1 | tee "$LOG_DIR/m1_tq1_floor_$STAMP.log"

echo
echo "##### M1 gate summary lines #####"
{
  grep -h "^M1_GATE|" "$LOG_DIR/m1_bandwidth_probe_$STAMP.log" 2>/dev/null
  grep -h "^M1_GATE|DECODE_BASELINE|role=" "$LOG_DIR/m1_decode_baseline_$STAMP.log" 2>/dev/null | awk '!seen[$0]++'
  grep -h "^M1_GATE|TQ1_0_FLOOR" "$LOG_DIR/m1_tq1_floor_$STAMP.log" 2>/dev/null
} | tee "$SUMMARY"
echo
echo "summary saved to $SUMMARY"
M1_RUN_EOF
chmod +x m1_tq1_floor.sh run_m1_gate.sh
bash run_m1_gate.sh 2>&1 | tee m1_gate_coordinated.log
```

The runner executes, strictly sequentially: build + run m1_bandwidth_probe (MEMORY then BANDWIDTH lines), 60 s cooldown, create .venv and install mlx==0.33.0 and mlx-lm==0.32.2, run m1_decode_baseline.py --suite all (dense 4K, unload, MoE 1K, MoE 4K), 60 s cooldown, run m1_tq1_floor.sh, then print and save every M1_GATE line to logs/m1_gate_summary_<timestamp>.txt.

Downloads on first run: Qwen3-8B-4bit ~4.6 GB, DeepSeek-V2-Lite-Chat-4bit-mlx ~8.8 GB, TQ1_0 GGUF ~2.2 GB, plus the pinned Python packages and llama.cpp source. Allow about 17 GB of free disk space.

## 12. Step-by-step commands (alternative to the runner)

Prerequisites: xcode-select --install ; brew install cmake (needed only for the TQ1_0 step). If runtime Metal compilation reports a missing Metal toolchain: xcodebuild -downloadComponent MetalToolchain

Numbers 1 and 2 (bandwidth + GPU-wireable memory):

```bash
cd ~/m1_instrumentation && clang++ -std=c++17 -O3 -fobjc-arc -Wall -Wextra -framework Metal -framework Foundation m1_bandwidth_probe.mm -o m1_bandwidth_probe && ./m1_bandwidth_probe 2>&1 | tee m1_bandwidth_probe.log
```

Numbers 3 and 4 (dense 8B 4-bit at 4K, MoE at 1K and 4K):

```bash
cd ~/m1_instrumentation && python3 -m venv .venv && . .venv/bin/activate && python -m pip install --upgrade pip && python -m pip install "mlx==0.33.0" "mlx-lm==0.32.2" && python m1_decode_baseline.py --suite all 2>&1 | tee m1_decode_baseline.log
```

Use --suite dense or --suite moe to run only one part.

Number 5 (TQ1_0 floor):

```bash
cd ~/m1_instrumentation && bash m1_tq1_floor.sh 2>&1 | tee m1_tq1_floor.log
```

Collect the gate lines:

```bash
cd ~/m1_instrumentation && grep -h "^M1_GATE|" m1_bandwidth_probe.log m1_decode_baseline.log m1_tq1_floor.log
```

## 13. Order of execution

1. Apply the confounder controls in section 8.
2. Numbers 1+2: memory probe, then bandwidth benchmark (about 40 s plus compile).
3. 60 s cooldown if thermal state is not Nominal.
4. Number 3: dense Qwen3-8B-4bit at 4K; unload.
5. Number 4: MoE DeepSeek-V2-Lite-Chat-4bit at 1K, then at 4K.
6. 60 s cooldown if thermal state is not Nominal.
7. Number 5: TQ1_0 floor with llama.cpp b13542.
8. Paste back the full raw output, including all M1_GATE lines (MEMORY, BANDWIDTH, three DECODE_BASELINE role lines, TQ1_0_FLOOR).

## 14. Verification status of this kit

- Versions, SHAs, PR status, gated flags and file sizes were verified with the PyPI, GitHub and Hugging Face APIs. The TQ1_0 format was confirmed from the GGUF header bytes only (8 MiB range request); no model weights were downloaded or run on the build box.
- m1_decode_baseline.py: py_compile passed. Not executed (no MLX GPU on the build box).
- m1_bandwidth_probe.mm: Objective-C++ host syntax-checked clean with clang 19 -Wall -Wextra against stub Metal/Foundation headers (no macOS SDK on the build box). Not compiled with the macOS SDK or run.
- m1_tq1_floor.sh and run_m1_gate.sh: bash -n passed. The embedded JSON-summary parser was tested on a synthetic llama-bench JSON row.
- No instrument has been executed on an Apple M1 yet; the first real numbers come from the user's run.
<!-- END VERBATIM protocol.md -->
