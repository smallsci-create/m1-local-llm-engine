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
