#!/usr/bin/env python3
"""
Final VM diagnostic: Metal E2E (FP32 KV) vs mlx-lm run in float32, on
mlx-community/Qwen2.5-0.5B-Instruct-4bit and mlx-community/Qwen3-0.6B-4bit.

  1. mlx-lm float32: cast every non-uint32 floating parameter to float32 and
     verify logits.dtype == float32. Step-0 full-vocab logit rel_l2 vs <= 0.005,
     and 50-token greedy parity on Prompt 1 & Prompt 2.
  2. Qwen3 Prompt 1 split: log logit('.') and logit(',') at step 1 for
     mlx-lm default (bf16/f16), mlx-lm float32, Metal, and our CPU-FP32 path.
  3. Teacher-forced (same-token) 50-step comparison on Qwen3 Prompt 1.
"""

import argparse
import os
import statistics
import subprocess
import sys
import tempfile

import numpy as np
import mlx.core as mx
import mlx.nn as nn
from mlx_lm import load as mlx_load
from mlx_lm.models.cache import make_prompt_cache

LIMIT = 0.005
V_EXPECT = 151936


def cast_model_f32(model):
    n_cast = 0
    n_keep_u32 = 0

    def f(p):
        nonlocal n_cast, n_keep_u32
        if p.dtype == mx.uint32:
            n_keep_u32 += 1
            return p
        if mx.issubdtype(p.dtype, mx.floating) and p.dtype != mx.float32:
            n_cast += 1
            return p.astype(mx.float32)
        return p

    model.update(nn.utils.tree_map(f, model.parameters()))
    mx.eval(model.parameters())
    left = [str(p.dtype) for _, p in nn.utils.tree_flatten(model.parameters())
            if mx.issubdtype(p.dtype, mx.floating) and p.dtype != mx.float32]
    return n_cast, n_keep_u32, left


def mlx_step(model, cache, tok):
    lg = model(mx.array([[tok]], dtype=mx.int32), cache=cache)
    return lg


def mlx_greedy(model, prompt_ids, n):
    cache = make_prompt_cache(model)
    lg = model(mx.array([prompt_ids], dtype=mx.int32), cache=cache)
    dtype = str(lg.dtype)
    last = lg[0, -1, :].astype(mx.float32)
    mx.eval(last)
    step0 = np.array(last, dtype=np.float32)
    ids = [int(mx.argmax(last).item())]
    for _ in range(n - 1):
        lg = mlx_step(model, cache, ids[-1])
        last = lg[0, -1, :].astype(mx.float32)
        mx.eval(last)
        ids.append(int(mx.argmax(last).item()))
    return ids, step0, dtype


def mlx_teacher_forced(model, prompt_ids, tf_ids):
    cache = make_prompt_cache(model)
    lg = model(mx.array([prompt_ids], dtype=mx.int32), cache=cache)
    dtype = str(lg.dtype)
    out = []
    for s in range(len(tf_ids)):
        last = lg[0, -1, :].astype(mx.float32)
        mx.eval(last)
        out.append(np.array(last, dtype=np.float32))
        if s + 1 < len(tf_ids):
            lg = mlx_step(model, cache, tf_ids[s])
    return np.stack(out), dtype


def run_metal(host_bin, engine_dir, ckpt, prompt_ids, n, dump=None, tf_ids=None, dump_steps=None):
    cmd = [host_bin, "--e2e-dir", ckpt, "--prompt-ids", ",".join(map(str, prompt_ids)),
           "--max-new-tokens", str(n)]
    if dump:
        cmd += ["--dump-logits", dump]
    if tf_ids is not None:
        cmd += ["--teacher-force-ids", ",".join(map(str, tf_ids))]
    if dump_steps:
        cmd += ["--dump-step-logits", dump_steps]
    p = subprocess.run(cmd, cwd=engine_dir, capture_output=True, text=True)
    if p.returncode != 0:
        print("[ERROR] engine_host rc", p.returncode, p.stdout, p.stderr, file=sys.stderr)
        sys.exit(1)
    ids = []
    for line in p.stdout.splitlines():
        s = line.strip()
        if s.startswith("GEN_IDS=") or s.startswith("TF_TOP1="):
            ids = [int(x) for x in s.split("=", 1)[1].split(",") if x]
    return ids


def run_cpu_tf(cpu_bin, ckpt, prompt_ids, tf_ids, dump_steps):
    cmd = [cpu_bin, "--e2e-dir", ckpt, "--prompt-ids", ",".join(map(str, prompt_ids)),
           "--kv-fmt", "fp32", "--teacher-force-ids", ",".join(map(str, tf_ids)),
           "--dump-step-logits", dump_steps]
    p = subprocess.run(cmd, capture_output=True, text=True)
    return p.returncode, p.stdout[-400:], p.stderr[-400:]


def pair(a, b):
    d = a.astype(np.float64) - b.astype(np.float64)
    rel = float(np.linalg.norm(d) / np.linalg.norm(b.astype(np.float64)))
    mx_abs = float(np.max(np.abs(d)))
    cos = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
    ta = np.argsort(a)[::-1][:5].tolist()
    tb = np.argsort(b)[::-1][:5].tolist()
    return rel, mx_abs, cos, ta == tb, ta[0] == tb[0]


def verdict(rel):
    return "PASS (<=0.005)" if rel <= LIMIT else "MISS (>0.005)"


def match_count(a, b):
    n = min(len(a), len(b))
    m = sum(1 for x, y in zip(a, b) if x == y)
    fd = next((i for i in range(n) if a[i] != b[i]), None)
    return m, n, fd


def top5(tok, lg):
    idx = np.argsort(lg)[::-1][:5].tolist()
    return [(int(i), round(float(lg[i]), 6), tok.decode([int(i)])) for i in idx]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", required=True)
    ap.add_argument("--model-name", required=True)
    ap.add_argument("--host-bin", required=True)
    ap.add_argument("--cpu-bin", default="")
    ap.add_argument("--engine-dir", required=True)
    ap.add_argument("--split-diag", action="store_true")
    args = ap.parse_args()
    name = args.model_name

    print("=" * 96)
    print(f" MODEL: {name} | provenance: CI_MEASURED_M1 (virtualized macos-15, NOT bare-metal MEASURED_M1)")
    print("=" * 96)

    model_def, tok = mlx_load(args.ckpt_dir)
    p1 = "The capital of France is"
    p2 = "Explain in one sentence what a prime number is:"
    p1_ids = tok.encode(p1, add_special_tokens=False)
    p2_ids = tok.encode(p2, add_special_tokens=False)

    def_p1, def_l0_p1, def_dtype = mlx_greedy(model_def, p1_ids, 50)
    def_p2, _, _ = mlx_greedy(model_def, p2_ids, 50)

    n_cast, n_u32, left = cast_model_f32(model_def)
    f32_p1, f32_l0_p1, f32_dtype_p1 = mlx_greedy(model_def, p1_ids, 50)
    f32_p2, _, f32_dtype_p2 = mlx_greedy(model_def, p2_ids, 50)
    print(f" mlx-lm default logits dtype : {def_dtype}")
    print(f" mlx-lm float32 cast         : cast={n_cast} floating params -> float32 | uint32 packed weights untouched={n_u32} | remaining non-f32 floating={len(left)}")
    print(f" mlx-lm float32 logits dtype : prompt1={f32_dtype_p1} prompt2={f32_dtype_p2} | verified_f32={f32_dtype_p1 == 'mlx.core.float32' and f32_dtype_p2 == 'mlx.core.float32'}")
    if left:
        print("[WARN] some floating params were not cast:", left[:5])

    with tempfile.TemporaryDirectory() as td:
        dump = os.path.join(td, "metal_step0.bin")
        metal_p1 = run_metal(args.host_bin, args.engine_dir, args.ckpt_dir, p1_ids, 50, dump=dump)
        metal_l0 = np.fromfile(dump, dtype=np.float32)
        metal_p2 = run_metal(args.host_bin, args.engine_dir, args.ckpt_dir, p2_ids, 50)

        print(f"\n--- Step-0 full-vocab logits ({name}, Prompt 1, vocab={len(metal_l0)}) ---")
        for label, a, b in [
            ("Metal vs mlx-lm(float32)", metal_l0, f32_l0_p1),
            (f"Metal vs mlx-lm({def_dtype.replace('mlx.core.', '')} default)", metal_l0, def_l0_p1),
            (f"mlx-lm(float32) vs mlx-lm({def_dtype.replace('mlx.core.', '')})", f32_l0_p1, def_l0_p1),
        ]:
            rel, ma, cos, t5, t1 = pair(a, b)
            print(f"  [{label:40s}] rel_l2={rel:.6e} [{verdict(rel)}] | max_abs={ma:.6e} | cos_sim={cos:.8f} | top1={t1} | top5_exact={t5}")

        for label, prompt, mlx_def_ids, mlx_f32_ids, metal_ids in [
            ("prompt1_50tok", p1, def_p1, f32_p1, metal_p1),
            ("prompt2_50tok", p2, def_p2, f32_p2, metal_p2),
        ]:
            mf, nf, fdf = match_count(metal_ids, mlx_f32_ids)
            md, nd, fdd = match_count(metal_ids, mlx_def_ids)
            fd2, _, fdx = match_count(mlx_f32_ids, mlx_def_ids)
            print(f"\n[{name} | {label}] prompt={prompt!r}")
            print(f"  Metal vs mlx-lm(float32) : {mf}/{nf} (first_divergence={fdf})")
            print(f"  Metal vs mlx-lm(default) : {md}/{nd} (first_divergence={fdd})")
            print(f"  mlx-lm(float32) vs mlx-lm(default): {fd2}/{min(len(mlx_f32_ids), len(mlx_def_ids))} (first_divergence={fdx})")
            print(f"  mlx-lm(default) decoded : {tok.decode(mlx_def_ids)!r}")
            print(f"  mlx-lm(float32) decoded : {tok.decode(mlx_f32_ids)!r}")
            print(f"  metal decoded           : {tok.decode(metal_ids)!r}")

        if not args.split_diag:
            print(f"\n[DONE] {name} float32 diagnostic (CI_MEASURED_M1).")
            return

        # ---------------- Qwen3 Prompt 1 split diagnostic ----------------
        print(f"\n--- Teacher-forced 50-step comparison ({name}, Prompt 1) ---")
        sequences = {
            "metal_greedy": metal_p1,
            "mlx_default_greedy": def_p1,
            "mlx_float32_greedy": f32_p1,
        }
        for seq_name, seq in sequences.items():
            steps_path = os.path.join(td, f"metal_steps_{seq_name}.bin")
            metal_tf_top1 = run_metal(args.host_bin, args.engine_dir, args.ckpt_dir, p1_ids, len(seq),
                                      tf_ids=seq, dump_steps=steps_path)
            metal_steps = np.fromfile(steps_path, dtype=np.float32).reshape(len(seq), -1)
            mlx_f32_steps, dt32 = mlx_teacher_forced(model_def, p1_ids, seq)
            # default-precision mlx model was cast in place; reload a fresh default model
            mlx_def_steps, dtdef = mlx_teacher_forced(model_default_fresh[0], p1_ids, seq) if model_default_fresh else (None, None)

            cpu_steps = None
            if args.cpu_bin:
                cpu_path = os.path.join(td, f"cpu_steps_{seq_name}.bin")
                rc, so, se = run_cpu_tf(args.cpu_bin, args.ckpt_dir, p1_ids, seq, cpu_path)
                if rc == 0 and os.path.exists(cpu_path):
                    cpu_steps = np.fromfile(cpu_path, dtype=np.float32).reshape(len(seq), -1)
                else:
                    print(f"  [note] CPU teacher-force unavailable rc={rc} {se.strip()[:200]}")

            m_top1 = metal_steps.argmax(axis=1).tolist()
            f_top1 = mlx_f32_steps.argmax(axis=1).tolist()
            agree_f = sum(1 for a, b in zip(m_top1, f_top1) if a == b)
            rels_f = [pair(metal_steps[s], mlx_f32_steps[s])[0] for s in range(len(seq))]
            print(f"\n  [sequence={seq_name}] steps={len(seq)} | mlx float32 dtype={dt32}")
            print(f"    top-1 agreement Metal vs mlx-lm(float32): {agree_f}/{len(seq)} | disagree steps={[s for s,(a,b) in enumerate(zip(m_top1, f_top1)) if a != b]}")
            print(f"    per-step rel_l2 Metal vs mlx-lm(float32): min={min(rels_f):.6e} median={statistics.median(rels_f):.6e} max={max(rels_f):.6e} | steps<=0.005: {sum(r <= LIMIT for r in rels_f)}/{len(seq)}")
            if mlx_def_steps is not None:
                d_top1 = mlx_def_steps.argmax(axis=1).tolist()
                agree_d = sum(1 for a, b in zip(m_top1, d_top1) if a == b)
                rels_d = [pair(metal_steps[s], mlx_def_steps[s])[0] for s in range(len(seq))]
                print(f"    top-1 agreement Metal vs mlx-lm(default {dtdef}): {agree_d}/{len(seq)} | disagree steps={[s for s,(a,b) in enumerate(zip(m_top1, d_top1)) if a != b]}")
                print(f"    per-step rel_l2 Metal vs mlx-lm(default): min={min(rels_d):.6e} median={statistics.median(rels_d):.6e} max={max(rels_d):.6e}")
                agree_fd = sum(1 for a, b in zip(f_top1, d_top1) if a == b)
                print(f"    top-1 agreement mlx-lm(float32) vs mlx-lm(default): {agree_fd}/{len(seq)}")
            if cpu_steps is not None:
                c_top1 = cpu_steps.argmax(axis=1).tolist()
                agree_c = sum(1 for a, b in zip(m_top1, c_top1) if a == b)
                rels_c = [pair(metal_steps[s], cpu_steps[s])[0] for s in range(len(seq))]
                print(f"    top-1 agreement Metal vs CPU-FP32: {agree_c}/{len(seq)} | per-step rel_l2 median={statistics.median(rels_c):.6e} max={max(rels_c):.6e}")

            # Step 1 = logits after feeding prompt + first generated token (' Paris')
            s = 1
            print(f"    --- step {s} (after {tok.decode(seq[:s])!r}) : ','=11 vs '.'=13 ---")
            runs = [("Metal (FP32 KV)", metal_steps[s]), ("mlx-lm(float32)", mlx_f32_steps[s])]
            if mlx_def_steps is not None:
                runs.append((f"mlx-lm(default {dtdef})", mlx_def_steps[s]))
            if cpu_steps is not None:
                runs.append(("CPU-FP32", cpu_steps[s]))
            for rname, lg in runs:
                order = np.argsort(lg)[::-1]
                rank = {int(t): int(np.where(order == t)[0][0]) + 1 for t in (11, 13)}
                print(f"      [{rname:24s}] logit('.')={float(lg[13]):.6f} logit(',')={float(lg[11]):.6f} gap(. - ,)={float(lg[13] - lg[11]):+.6f} | argmax={int(order[0])} {tok.decode([int(order[0])])!r} | rank('.')={rank[13]} rank(',')={rank[11]}")
                print(f"        top5 = {top5(tok, lg)}")
            print(f"    step-1 forced input token = {seq[0]} {tok.decode([seq[0]])!r} | fed sequence tokens[0..3]={seq[:4]}")

    print(f"\n[DONE] {name} float32 + split diagnostic (CI_MEASURED_M1).")


model_default_fresh = []

if __name__ == "__main__":
    # Load a second, untouched default-precision copy for the split diagnostic.
    if "--split-diag" in sys.argv:
        ck = sys.argv[sys.argv.index("--ckpt-dir") + 1]
        m, _ = mlx_load(ck)
        model_default_fresh.append(m)
    main()
