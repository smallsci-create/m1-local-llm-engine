#!/usr/bin/env python3
"""
End-to-end Metal (FP32 KV) vs independent mlx-lm verification & warm alternating
speed benchmark for MLX Q4_G64 checkpoints (Qwen2.5-0.5B & Qwen3-0.6B QK-norm).

Verifies:
  1. 3-way step-0 full-vocab (151,936) logit precision diagnosis on Prompt 1:
       - Metal vs mlx-lm       (explicit PASS / MISS against rel_l2 <= 0.005)
       - Metal vs CPU-FP32     (our model_runner --kv-fmt fp32)
       - mlx-lm vs CPU-FP32    (isolates mlx-lm FP16/BF16 internal precision)
  2. Exact greedy token-ID match over 50 new tokens on BOTH Prompt 1 & Prompt 2.
  3. Warm-to-warm 5-pair alternating speed benchmark (Metal vs mlx-lm, 50 tok).
"""

import argparse
import os
import statistics
import subprocess
import sys
import tempfile
import time
import numpy as np

import mlx.core as mx
from mlx_lm import load as mlx_load
from mlx_lm.models.cache import make_prompt_cache

LOGIT_REL_L2_LIMIT = 0.005


def mlx_greedy_decode(model, prompt_ids, max_new_tokens: int):
    """Independent mlx-lm greedy decode using MLX's own quantized model & KVCache."""
    cache = make_prompt_cache(model)
    t0 = time.perf_counter()
    x = mx.array([prompt_ids], dtype=mx.int32)
    logits_raw = model(x, cache=cache)
    raw_dtype = str(logits_raw.dtype)
    last_logits = logits_raw[0, -1, :].astype(mx.float32)
    mx.eval(last_logits)
    step0_logits_np = np.array(last_logits, dtype=np.float32)
    prefill_ms = (time.perf_counter() - t0) * 1000.0

    gen_ids = []
    t_dec0 = time.perf_counter()
    next_tok = int(mx.argmax(last_logits).item())
    gen_ids.append(next_tok)

    for _ in range(max_new_tokens - 1):
        x_step = mx.array([[next_tok]], dtype=mx.int32)
        step_logits = model(x_step, cache=cache)[0, -1, :].astype(mx.float32)
        mx.eval(step_logits)
        next_tok = int(mx.argmax(step_logits).item())
        gen_ids.append(next_tok)
    decode_ms = (time.perf_counter() - t_dec0) * 1000.0
    decode_steps = max(max_new_tokens - 1, 1)
    decode_tok_s = decode_steps * 1000.0 / max(decode_ms, 1e-6)
    return gen_ids, step0_logits_np, raw_dtype, prefill_ms, decode_ms, decode_tok_s


def parse_kv_line(line: str):
    out = {}
    for part in line.split("|")[1:]:
        if "=" in part:
            k, v = part.split("=", 1)
            out[k.strip()] = v.strip()
    return out


def run_metal_engine(host_bin: str, engine_dir: str, ckpt_dir: str, prompt_ids, max_new_tokens: int,
                     dump_logits: str = "", warmup_runs: int = 0):
    cmd = [
        host_bin,
        "--e2e-dir", ckpt_dir,
        "--prompt-ids", ",".join(str(i) for i in prompt_ids),
        "--max-new-tokens", str(max_new_tokens),
    ]
    if warmup_runs > 0:
        cmd += ["--warmup-runs", str(warmup_runs)]
    if dump_logits:
        cmd += ["--dump-logits", dump_logits]
    proc = subprocess.run(cmd, cwd=engine_dir, capture_output=True, text=True)
    if proc.returncode != 0:
        print("[ERROR] engine_host exited non-zero:", proc.returncode, file=sys.stderr)
        print(proc.stdout, file=sys.stderr)
        print(proc.stderr, file=sys.stderr)
        sys.exit(proc.returncode)
    gen_ids = []
    m1_line = ""
    for line in proc.stdout.splitlines():
        s = line.strip()
        if s.startswith("GEN_IDS="):
            gen_ids = [int(x) for x in s.split("=", 1)[1].split(",") if x]
        elif s.startswith("M1_E2E_METAL|"):
            m1_line = s
    return gen_ids, m1_line, parse_kv_line(m1_line)


def run_cpu_step0(cpu_bin: str, ckpt_dir: str, prompt_ids, dump_logits: str):
    cmd = [
        cpu_bin,
        "--e2e-dir", ckpt_dir,
        "--prompt-ids", ",".join(str(i) for i in prompt_ids),
        "--max-new-tokens", "1",
        "--kv-fmt", "fp32",
        "--dump-logits", dump_logits,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        print("[ERROR] model_runner CPU step0 failed:", proc.returncode, file=sys.stderr)
        print(proc.stdout, file=sys.stderr)
        print(proc.stderr, file=sys.stderr)
        sys.exit(proc.returncode)
    return np.fromfile(dump_logits, dtype=np.float32)


def logit_pair_report(name: str, a: np.ndarray, b: np.ndarray, tokenizer):
    diff = a - b
    max_abs = float(np.max(np.abs(diff)))
    rel_l2 = float(np.linalg.norm(diff) / np.linalg.norm(b))
    cos_sim = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
    a_top5 = np.argsort(a)[::-1][:5].tolist()
    b_top5 = np.argsort(b)[::-1][:5].tolist()
    verdict = "PASS" if rel_l2 <= LOGIT_REL_L2_LIMIT else f"MISS (> {LOGIT_REL_L2_LIMIT})"
    print(f"  [{name:22s}] rel_l2={rel_l2:.6e} [{verdict}] | max_abs={max_abs:.6e} | cos_sim={cos_sim:.8f} | top1={a_top5[0]==b_top5[0]} | top5_exact={a_top5==b_top5}")
    return {
        "rel_l2": rel_l2,
        "max_abs": max_abs,
        "cos_sim": cos_sim,
        "verdict": verdict,
        "a_top5": a_top5,
        "b_top5": b_top5,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", required=True)
    ap.add_argument("--model-name", required=True)
    ap.add_argument("--host-bin", required=True)
    ap.add_argument("--cpu-bin", required=True)
    ap.add_argument("--engine-dir", required=True)
    ap.add_argument("--alt-pairs", type=int, default=5)
    args = ap.parse_args()

    print(f"================================================================================")
    print(f" MODEL: {args.model_name} ({args.ckpt_dir})")
    print(f" Provenance: CI_MEASURED_M1 (virtualized macos-15, NOT bare-metal MEASURED_M1)")
    print(f"================================================================================")
    model, tokenizer = mlx_load(args.ckpt_dir)
    print(f"MLX device: {mx.default_device()}")

    p1 = "The capital of France is"
    p2 = "Explain in one sentence what a prime number is:"
    p1_ids = tokenizer.encode(p1, add_special_tokens=False)
    p2_ids = tokenizer.encode(p2, add_special_tokens=False)

    with tempfile.TemporaryDirectory() as tmpd:
        # ---------------------------------------------------------------------
        # 1. 50-token greedy parity on BOTH Prompt 1 & Prompt 2 + 3-way step-0 logits
        # ---------------------------------------------------------------------
        for idx, (label, prompt, pids) in enumerate([("prompt1_50tok", p1, p1_ids), ("prompt2_50tok", p2, p2_ids)]):
            mlx_ids, mlx_logits0, raw_dtype, _, _, _ = mlx_greedy_decode(model, pids, 50)
            dump_metal = os.path.join(tmpd, f"metal_p{idx}.bin") if idx == 0 else ""
            metal_ids, m1_line, _ = run_metal_engine(
                args.host_bin, args.engine_dir, args.ckpt_dir, pids, 50, dump_logits=dump_metal, warmup_runs=0
            )
            matches = sum(1 for a, b in zip(mlx_ids, metal_ids) if a == b)
            first_div = next((i for i, (a, b) in enumerate(zip(mlx_ids, metal_ids)) if a != b), None)
            print(f"\n[{args.model_name} | {label}] prompt={prompt!r} | prompt_tokens={len(pids)} | new_tokens=50")
            print(f"  Exact token match : {matches}/50 (first_divergence={first_div})")
            if first_div is not None:
                print(f"    step {first_div}: mlx={mlx_ids[first_div]} ({tokenizer.decode([mlx_ids[first_div]])!r}) vs metal={metal_ids[first_div]} ({tokenizer.decode([metal_ids[first_div]])!r})")
            print(f"  mlx-lm decoded    : {tokenizer.decode(mlx_ids)!r}")
            print(f"  metal  decoded    : {tokenizer.decode(metal_ids)!r}")
            print(f"  metal  metrics    : {m1_line}")
            print(f"  PARITY_LINE|model={args.model_name}|run={label}|matches={matches}|total=50|first_div={first_div if first_div is not None else 'NONE'}|provenance=CI_MEASURED_M1")

            if idx == 0:
                metal_logits0 = np.fromfile(dump_metal, dtype=np.float32)
                if not np.all(np.isfinite(metal_logits0)):
                    print("[FAIL] Metal step-0 logits contain NaN/Inf!", file=sys.stderr)
                    sys.exit(1)
                cpu_logits0 = run_cpu_step0(args.cpu_bin, args.ckpt_dir, pids, os.path.join(tmpd, "cpu_p0.bin"))
                print(f"\n--- 3-Way Step-0 Full-Vocab Logit Diagnosis ({args.model_name}, 151,936 logits, limit rel_l2 <= {LOGIT_REL_L2_LIMIT}) ---")
                print(f"  mlx-lm raw logits dtype = {raw_dtype}")
                r_m_mlx = logit_pair_report("Metal vs mlx-lm",    metal_logits0, mlx_logits0, tokenizer)
                r_m_cpu = logit_pair_report("Metal vs CPU-FP32",  metal_logits0, cpu_logits0, tokenizer)
                r_x_cpu = logit_pair_report("mlx-lm vs CPU-FP32", mlx_logits0,   cpu_logits0, tokenizer)
                print(f"  top5_cpu   = {[(i, round(float(cpu_logits0[i]), 4), tokenizer.decode([i])) for i in r_m_cpu['b_top5']]}")
                print(f"  top5_metal = {[(i, round(float(metal_logits0[i]), 4), tokenizer.decode([i])) for i in r_m_cpu['a_top5']]}")
                print(f"  top5_mlx   = {[(i, round(float(mlx_logits0[i]), 4), tokenizer.decode([i])) for i in r_x_cpu['a_top5']]}")
                print(f"  LOGIT_DIAG|model={args.model_name}|mlx_dtype={raw_dtype}|metal_vs_mlx={r_m_mlx['rel_l2']:.6e}|metal_vs_mlx_status={r_m_mlx['verdict']}|metal_vs_cpu={r_m_cpu['rel_l2']:.6e}|mlx_vs_cpu={r_x_cpu['rel_l2']:.6e}")

        # ---------------------------------------------------------------------
        # 2. Warm-to-warm alternating speed trials (5 pairs = 10 timed 50-tok runs)
        # ---------------------------------------------------------------------
        print(f"\n--- Warm-to-Warm Alternating Speed Benchmark ({args.model_name}, {args.alt_pairs} pairs x 50 tok on Prompt 2, CI_MEASURED_M1) ---")
        # Warm up mlx-lm once
        mlx_greedy_decode(model, p2_ids, 16)

        metal_gpu_tps = []
        metal_wall_tps = []
        mlx_tps = []
        for pair in range(args.alt_pairs):
            metal_first = (pair % 2 == 0)
            order_str = "Metal->mlx-lm" if metal_first else "mlx-lm->Metal"
            if metal_first:
                _, _, kv = run_metal_engine(args.host_bin, args.engine_dir, args.ckpt_dir, p2_ids, 50, warmup_runs=1)
                mg, mw = float(kv["gpu_tok_s"]), float(kv["wall_tok_s"])
                _, _, _, _, _, xt = mlx_greedy_decode(model, p2_ids, 50)
            else:
                _, _, _, _, _, xt = mlx_greedy_decode(model, p2_ids, 50)
                _, _, kv = run_metal_engine(args.host_bin, args.engine_dir, args.ckpt_dir, p2_ids, 50, warmup_runs=1)
                mg, mw = float(kv["gpu_tok_s"]), float(kv["wall_tok_s"])
            metal_gpu_tps.append(mg)
            metal_wall_tps.append(mw)
            mlx_tps.append(xt)
            print(f"  Pair {pair + 1} ({order_str:13s}): Metal GPU={mg:6.2f} tok/s | Metal wall={mw:6.2f} tok/s | mlx-lm={xt:6.2f} tok/s")

        med_mg = statistics.median(metal_gpu_tps)
        med_mw = statistics.median(metal_wall_tps)
        med_xt = statistics.median(mlx_tps)
        delta_gpu_pct = (med_mg - med_xt) / med_xt * 100.0
        delta_wall_pct = (med_mw - med_xt) / med_xt * 100.0
        print(f"  MEDIAN Metal GPU  : {med_mg:.2f} tok/s (min={min(metal_gpu_tps):.2f}, max={max(metal_gpu_tps):.2f}) -> {delta_gpu_pct:+.1f}% vs mlx-lm")
        print(f"  MEDIAN Metal wall : {med_mw:.2f} tok/s (min={min(metal_wall_tps):.2f}, max={max(metal_wall_tps):.2f}) -> {delta_wall_pct:+.1f}% vs mlx-lm")
        print(f"  MEDIAN mlx-lm     : {med_xt:.2f} tok/s (min={min(mlx_tps):.2f}, max={max(mlx_tps):.2f})")
        print(f"  SPEED_SUMMARY|model={args.model_name}|pairs={args.alt_pairs}|metal_gpu_med={med_mg:.2f}|metal_gpu_min={min(metal_gpu_tps):.2f}|metal_gpu_max={max(metal_gpu_tps):.2f}|metal_wall_med={med_mw:.2f}|mlx_med={med_xt:.2f}|mlx_min={min(mlx_tps):.2f}|mlx_max={max(mlx_tps):.2f}|delta_gpu_pct={delta_gpu_pct:+.2f}|delta_wall_pct={delta_wall_pct:+.2f}|provenance=CI_MEASURED_M1")

    print(f"\n[DONE] {args.model_name} Metal E2E vs mlx-lm verification completed (CI_MEASURED_M1).")


if __name__ == "__main__":
    main()
