#!/usr/bin/env python3
"""
Cross-check our Metal E2E engine (engine_host --e2e-dir, FP32 KV baseline)
against independent mlx-lm on mlx-community/Qwen2.5-0.5B-Instruct-4bit.

Verifies:
  1. Step-0 full-vocab (151,936) FP32 logits parity vs mlx-lm (Prompt 1).
  2. Full greedy token-ID match across:
     - Prompt 1 ("The capital of France is") -> 24 new tokens
     - Prompt 2 ("Explain in one sentence what a prime number is:") -> 24 new tokens
     - Prompt 3 ("Explain in one sentence what a prime number is:") -> 50 new tokens
  3. CI_MEASURED_M1 Metal decode speed (ms/tok and tok/s on VirtualMac2,1).
"""

import argparse
import os
import subprocess
import sys
import tempfile
import time
import numpy as np

import mlx.core as mx
from mlx_lm import load as mlx_load
from mlx_lm.models.cache import make_prompt_cache


def mlx_greedy_decode(model, prompt_ids, max_new_tokens: int):
    """Independent mlx-lm greedy decode using MLX's own quantized model & KVCache."""
    cache = make_prompt_cache(model)
    # Prefill prompt token-by-token (or as a batch); batch prefill matches standard mlx-lm
    t0 = time.perf_counter()
    x = mx.array([prompt_ids], dtype=mx.int32)
    logits = model(x, cache=cache)
    last_logits = logits[0, -1, :].astype(mx.float32)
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
    return gen_ids, step0_logits_np, prefill_ms, decode_ms


def run_metal_engine(host_bin: str, engine_dir: str, ckpt_dir: str, prompt_ids, max_new_tokens: int, dump_logits: str = ""):
    cmd = [
        host_bin,
        "--e2e-dir", ckpt_dir,
        "--prompt-ids", ",".join(str(i) for i in prompt_ids),
        "--max-new-tokens", str(max_new_tokens),
    ]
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
    return gen_ids, m1_line, proc.stdout


def compare_runs(label: str, prompt: str, prompt_ids, mlx_ids, metal_ids, tokenizer, m1_line: str):
    n = min(len(mlx_ids), len(metal_ids))
    matches = sum(1 for a, b in zip(mlx_ids, metal_ids) if a == b)
    first_div = next((i for i, (a, b) in enumerate(zip(mlx_ids, metal_ids)) if a != b), None)
    mlx_text = tokenizer.decode(mlx_ids)
    metal_text = tokenizer.decode(metal_ids)
    print(f"\n================================================================================")
    print(f"[{label}] prompt={prompt!r} | prompt_tokens={len(prompt_ids)} | new_tokens={n}")
    print(f"  Exact token match : {matches}/{n} (first_divergence={first_div})")
    if first_div is not None:
        print(f"    at step {first_div}: mlx={mlx_ids[first_div]} ({tokenizer.decode([mlx_ids[first_div]])!r}) vs metal={metal_ids[first_div]} ({tokenizer.decode([metal_ids[first_div]])!r})")
    print(f"  mlx-lm ids        : {mlx_ids}")
    print(f"  metal  ids        : {metal_ids}")
    print(f"  mlx-lm decoded    : {mlx_text!r}")
    print(f"  metal  decoded    : {metal_text!r}")
    print(f"  metal metrics     : {m1_line}")
    print(f"  SUMMARY_LINE|run={label}|matches={matches}|total={n}|first_div={first_div if first_div is not None else 'NONE'}|provenance=CI_MEASURED_M1")
    return matches, n, first_div


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", required=True)
    ap.add_argument("--host-bin", required=True)
    ap.add_argument("--engine-dir", required=True)
    args = ap.parse_args()

    print("Loading checkpoint with independent mlx-lm:", args.ckpt_dir)
    model, tokenizer = mlx_load(args.ckpt_dir)
    print(f"MLX device: {mx.default_device()} | provenance: CI_MEASURED_M1 (virtualized macos-15, NOT bare-metal MEASURED_M1)")

    cases = [
        ("prompt1_24tok", "The capital of France is", 24),
        ("prompt2_24tok", "Explain in one sentence what a prime number is:", 24),
        ("prompt3_50tok", "Explain in one sentence what a prime number is:", 50),
    ]

    with tempfile.TemporaryDirectory() as tmpd:
        for idx, (label, prompt, n_tok) in enumerate(cases):
            prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
            mlx_ids, mlx_logits0, mlx_pf_ms, mlx_dec_ms = mlx_greedy_decode(model, prompt_ids, n_tok)
            dump_path = os.path.join(tmpd, f"metal_logits_{idx}.bin") if idx == 0 else ""
            metal_ids, m1_line, _ = run_metal_engine(
                args.host_bin, args.engine_dir, args.ckpt_dir, prompt_ids, n_tok, dump_path
            )
            compare_runs(label, prompt, prompt_ids, mlx_ids, metal_ids, tokenizer, m1_line)
            print(f"  mlx-lm timing     : prefill={mlx_pf_ms:.1f} ms, decode={mlx_dec_ms:.1f} ms ({(n_tok - 1) * 1000.0 / max(mlx_dec_ms, 1e-6):.2f} tok/s, CI_MEASURED_M1)")

            if idx == 0:
                metal_logits0 = np.fromfile(dump_path, dtype=np.float32)
                if not np.all(np.isfinite(metal_logits0)):
                    print("[FAIL] Metal step-0 logits contain NaN/Inf!", file=sys.stderr)
                    sys.exit(1)
                diff = metal_logits0 - mlx_logits0
                max_abs = float(np.max(np.abs(diff)))
                rel_l2 = float(np.linalg.norm(diff) / np.linalg.norm(mlx_logits0))
                cos_sim = float(np.dot(mlx_logits0, metal_logits0) / (np.linalg.norm(mlx_logits0) * np.linalg.norm(metal_logits0)))
                mlx_top5 = np.argsort(mlx_logits0)[::-1][:5].tolist()
                met_top5 = np.argsort(metal_logits0)[::-1][:5].tolist()
                print(f"\n--- Step-0 Full-Vocab Logits Parity (Metal FP32 KV vs mlx-lm, CI_MEASURED_M1) ---")
                print(f"  max_abs    = {max_abs:.6e}")
                print(f"  rel_l2     = {rel_l2:.6e}")
                print(f"  cos_sim    = {cos_sim:.8f}")
                print(f"  top1_match = {mlx_top5[0] == met_top5[0]} (mlx={mlx_top5[0]} {tokenizer.decode([mlx_top5[0]])!r}, metal={met_top5[0]} {tokenizer.decode([met_top5[0]])!r})")
                print(f"  top5_mlx   = {[(i, round(float(mlx_logits0[i]), 4), tokenizer.decode([i])) for i in mlx_top5]}")
                print(f"  top5_metal = {[(i, round(float(metal_logits0[i]), 4), tokenizer.decode([i])) for i in met_top5]}")
                print(f"  top5_exact = {mlx_top5 == met_top5}")

    print("\n[DONE] Metal E2E vs mlx-lm cross-check completed cleanly (CI_MEASURED_M1).")


if __name__ == "__main__":
    main()
