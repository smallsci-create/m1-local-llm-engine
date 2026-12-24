#!/usr/bin/env python3
"""
Batched-prefill CI harness (Priority #1 of the Dec 24 roadmap):
  Check 2: engine batched (C=128) vs sequential token-by-token prefill parity
           (step-0 logits + 50-token greedy) at 512 / 2048 / 4096, both dense models.
  Check 3: engine batched (C=128) step-0 logits vs mlx-lm float32 at 512 / 2048 / 4096.
  Check 4: Qwen3-0.6B 50-step teacher-forced same-token parity vs mlx-lm float32 at
           2048 / 4096, plus free-running greedy vs mlx-lm float32 and vs mlx-lm default.
  Check 5: Priority #2 alternating warm head-to-head vs mlx-lm (1 warm-up + 4 pairs
           AB/BA/AB/BA), prefill and decode reported separately (median + min-max).
(Check 1 = build + ./engine_host self-tests, run by the workflow before this script.)

Provenance: every number printed here is CI_MEASURED_M1 (virtualized GitHub-hosted
Apple Silicon runner) and is NOT a bare-metal MEASURED_M1 result.

User pass rules for the head-to-head:
  Rule 1: identical token IDs for both engines (real repo-text prompt sliced to
          512/2048/4096); engine prompt_source/prompt_len/prompt_ids_hash asserted;
          KV precision and prefill mode of both engines logged.
  Rule 2: engine step-0 logits within rel_l2 <= 0.005 of mlx-lm float32 (rel_l2 is the
          gate; max_abs and top-1 match printed alongside; misses printed, never hidden).
  Rule 3: 1 warm-up per engine, then alternating warm pairs; median and min-max range
          reported separately for prompt processing (prefill) and decode.
  Rule 4: whatever 4K shows is recorded.

Timing definitions (both engines, wall clock):
  prefill = processing all prompt tokens up to and including the logits after the
            last prompt token (first generated token chosen from them).
  decode  = the following (max_new_tokens - 1) single-token forward steps.
  engine prefill = batched_chunked (chunk=128 by default, --prefill-chunk) in this run;
  mlx-lm prefill = batched (chunks of prefill_step_size=2048).
"""

import argparse
import functools
import json
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import time

import numpy as np

LIMIT = 0.005
CTXS = [512, 2048, 4096]
CHUNK = 128  # default batched prefill chunk (engine default is also 128)
CORPUS_FILES = ["README.md", "EXPERIENCE.md", "STATUS.md", "architecture/budget_2min.md"]
PROV = "CI_MEASURED_M1"


def fnv1a64_hex(ids):
    h = functools.reduce(
        lambda h, b: ((h ^ b) * 0x100000001b3) & 0xFFFFFFFFFFFFFFFF,
        (b for t in ids for b in int(t).to_bytes(4, "little")),
        0xCBF29CE484222325,
    )
    return "%016x" % h


def log(*a):
    print(*a, flush=True)


class Budget:
    def __init__(self, minutes):
        self.t0 = time.time()
        self.limit = minutes * 60.0

    def elapsed(self):
        return time.time() - self.t0

    def left(self):
        return self.limit - self.elapsed()


def run_engine(args, ckpt, ids_file, ctx, kv, split, max_new, dump=None, warmup=0,
               nocache=False, timeout=1800, prefill_mode="batched", prefill_chunk=CHUNK,
               tf_file=None, tf_dump=None, profile=False):
    cmd = [args.host_bin, "--e2e-dir", ckpt, "--prompt-ids-file", ids_file,
           "--prefill-len", str(ctx), "--max-new-tokens", str(max_new),
           "--kv-dtype", kv, "--split-kv", split,
           "--prefill-mode", prefill_mode, "--prefill-chunk", str(prefill_chunk), "--json"]
    if dump:
        cmd += ["--dump-logits", dump]
    if warmup:
        cmd += ["--warmup-runs", str(warmup)]
    if nocache:
        cmd += ["--no-cache"]
    if tf_file:
        cmd += ["--teacher-forced-ids-file", tf_file]
    if tf_dump:
        cmd += ["--dump-tf-logits", tf_dump]
    if profile:
        cmd += ["--profile-kernels"]
    t0 = time.time()
    try:
        p = subprocess.run(cmd, cwd=args.engine_dir, capture_output=True, text=True, timeout=timeout)
        rc, out, err = p.returncode, p.stdout, p.stderr
    except subprocess.TimeoutExpired as e:
        rc, out, err = 124, (e.stdout or b"").decode() if isinstance(e.stdout, bytes) else (e.stdout or ""), "TIMEOUT"
    wall = time.time() - t0
    js = None
    gen = []
    kv_lines = {}
    tf_top1 = []
    for line in out.splitlines():
        s = line.strip()
        if s.startswith("{") and s.endswith("}"):
            try:
                js = json.loads(s)
            except json.JSONDecodeError:
                pass
        elif s.startswith("GEN_IDS="):
            gen = [int(x) for x in s.split("=", 1)[1].split(",") if x]
        elif s.startswith("TF_TOP1="):
            tf_top1 = [int(x) for x in s.split("=", 1)[1].split(",") if x]
        elif s.startswith("M1_E2E_TF|") or s.startswith("M1_E2E_METAL|"):
            for part in s.split("|")[1:]:
                if "=" in part:
                    k, v = part.split("=", 1)
                    kv_lines[k] = v
    return {"rc": rc, "json": js, "gen": gen, "stdout": out, "stderr": err, "proc_wall_s": wall,
            "cmd": " ".join(cmd), "kv_lines": kv_lines, "tf_top1": tf_top1}


def engine_meta(r):
    """Merge JSON and M1_E2E_* pipe-line fields (pipe line fills anything JSON lacks)."""
    m = dict(r.get("kv_lines") or {})
    if r.get("json"):
        m.update({k: v for k, v in r["json"].items()})
    return m


def check_prompt(js, ctx, expected_hash):
    if not js:
        return False, "no_engine_metadata"
    ok = (js.get("prompt_source") == "prompt_ids_file" and int(js.get("prompt_len", -1)) == ctx
          and js.get("prompt_ids_hash") == expected_hash)
    return ok, f"prompt_source={js.get('prompt_source')}|prompt_len={js.get('prompt_len')}|prompt_ids_hash={js.get('prompt_ids_hash')}|expected_hash={expected_hash}"


def pair_stats(a, b):
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    d = a - b
    rel = float(np.linalg.norm(d) / max(np.linalg.norm(b), 1e-30))
    return rel, float(np.max(np.abs(d))), int(np.argmax(a)), int(np.argmax(b))


def top2(v):
    v = np.asarray(v, dtype=np.float64)
    idx = np.argpartition(-v, 2)[:2]
    idx = idx[np.argsort(-v[idx])]
    return int(idx[0]), float(v[idx[0]]), int(idx[1]), float(v[idx[1]]), float(v[idx[0]] - v[idx[1]])


def greedy_match(a, b):
    n = min(len(a), len(b))
    m = sum(1 for x, y in zip(a, b) if x == y)
    fd = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)
    return m, n, fd


def med_range(xs):
    xs = [float(x) for x in xs if x is not None]
    if not xs:
        return None, None, None
    return statistics.median(xs), min(xs), max(xs)


def fmt(v, nd=2):
    return "NA" if v is None else f"{v:.{nd}f}"


def fnum(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


# ----------------------------------------------------------------------------- mlx helpers
def mlx_prefill_decode(model, mx, ids, max_new, prefill_step_size=2048, want_logits=False):
    """Batched mlx-lm-style prefill (generate_step chunking) + greedy decode, timed separately."""
    from mlx_lm.models.cache import make_prompt_cache
    cache = make_prompt_cache(model)
    prompt = mx.array(ids, dtype=mx.int32)
    t0 = time.perf_counter()
    while prompt.size > 1:
        n = min(prefill_step_size, prompt.size - 1)
        model(prompt[:n][None], cache=cache)
        mx.eval([c.state for c in cache])
        prompt = prompt[n:]
        mx.clear_cache()
    logits = model(prompt[None], cache=cache)
    last = logits[0, -1, :].astype(mx.float32)
    y = mx.argmax(last)
    mx.eval(y, last)
    t1 = time.perf_counter()
    step0 = np.array(last, dtype=np.float32) if want_logits else None
    kv_dtype = str(cache[0].keys.dtype) if getattr(cache[0], "keys", None) is not None else "unknown"
    gen = [int(y.item())]
    tok = y
    rows = [np.array(last, dtype=np.float32)] if want_logits else None
    for _ in range(max_new - 1):
        lg = model(tok.reshape(1, 1), cache=cache)[0, -1, :].astype(mx.float32)
        tok = mx.argmax(lg)
        mx.eval(tok, lg)
        gen.append(int(tok.item()))
        if want_logits:
            rows.append(np.array(lg, dtype=np.float32))
    t2 = time.perf_counter()
    prefill_s = t1 - t0
    decode_s = t2 - t1
    steps = max(max_new - 1, 0)
    return {
        "gen": gen, "step0": step0, "kv_dtype": kv_dtype,
        "rows": np.stack(rows) if want_logits else None,
        "prefill_s": prefill_s, "decode_s": decode_s,
        "prefill_tok_s": len(ids) / prefill_s if prefill_s > 0 else None,
        "decode_steps": steps,
        "decode_tok_s": (steps / decode_s) if (steps > 0 and decode_s > 0) else None,
    }


def cast_model_f32(model, mx):
    import mlx.nn as nn
    n_cast = 0

    def f(p):
        nonlocal n_cast
        if p.dtype == mx.uint32:
            return p
        if mx.issubdtype(p.dtype, mx.floating) and p.dtype != mx.float32:
            n_cast += 1
            return p.astype(mx.float32)
        return p

    model.update(nn.utils.tree_map(f, model.parameters()))
    mx.eval(model.parameters())
    return n_cast


def mlx_f32_step0(model, mx, ids, prefill_step_size=2048):
    from mlx_lm.models.cache import make_prompt_cache
    cache = make_prompt_cache(model)
    prompt = mx.array(ids, dtype=mx.int32)
    while prompt.size > 1:
        n = min(prefill_step_size, prompt.size - 1)
        model(prompt[:n][None], cache=cache)
        mx.eval([c.state for c in cache])
        prompt = prompt[n:]
    logits = model(prompt[None], cache=cache)
    dt = str(logits.dtype)
    last = logits[0, -1, :].astype(mx.float32)
    mx.eval(last)
    kv_dtype = str(cache[0].keys.dtype) if getattr(cache[0], "keys", None) is not None else "unknown"
    return np.array(last, dtype=np.float32), dt, kv_dtype


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-root", required=True)
    ap.add_argument("--engine-dir", required=True)
    ap.add_argument("--host-bin", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--qwen25-dir", required=True)
    ap.add_argument("--qwen3-dir", required=True)
    ap.add_argument("--budget-min", type=float, default=50.0)
    ap.add_argument("--pairs", type=int, default=4)
    ap.add_argument("--gen-tokens", type=int, default=50)
    ap.add_argument("--prefill-chunk", type=int, default=CHUNK,
                    help="engine batched prefill chunk size passed as --prefill-chunk (default 128)")
    ap.add_argument("--run-decode-ablation", action="store_true", default=False,
                    help="opt-in: run Check 7 (18-run 4K decode ablation); skipped by default")
    args = ap.parse_args()
    args.host_bin = os.path.abspath(args.host_bin)
    args.engine_dir = os.path.abspath(args.engine_dir)
    os.makedirs(args.out_dir, exist_ok=True)
    prompt_dir = os.path.join(args.out_dir, "prompts")
    dump_dir = os.path.join(args.out_dir, "logits")
    os.makedirs(prompt_dir, exist_ok=True)
    os.makedirs(dump_dir, exist_ok=True)
    budget = Budget(args.budget_min)
    G = args.gen_tokens
    if not (1 <= args.prefill_chunk <= 4096):
        log(f"[ERROR] --prefill-chunk must be in 1..4096, got {args.prefill_chunk}")
        sys.exit(2)
    summary = {"prefill_chunk": None, "run_decode_ablation": None, "provenance": PROV, "provenance_note": "virtualized GitHub-hosted Apple Silicon runner; NOT bare-metal MEASURED_M1",
               "models": {}, "bat_vs_seq": [], "logit_parity": [], "qwen3_teacher_forced": [], "qwen3_free_greedy": [],
               "h2h": [], "notes": []}

    import mlx.core as mx
    import mlx_lm
    from mlx_lm import load as mlx_load
    try:
        import importlib.metadata as md
        mlx_ver, mlxlm_ver = md.version("mlx"), md.version("mlx-lm")
    except Exception:
        mlx_ver, mlxlm_ver = "unknown", getattr(mlx_lm, "__version__", "unknown")
    log(f"VERSIONS|mlx={mlx_ver}|mlx_lm={mlxlm_ver}|python={platform.python_version()}|numpy={np.__version__}|mlx_default_device={mx.default_device()}|provenance={PROV}")
    summary["versions"] = {"mlx": mlx_ver, "mlx_lm": mlxlm_ver}
    summary["prefill_chunk"] = args.prefill_chunk
    summary["run_decode_ablation"] = bool(args.run_decode_ablation)
    log(f"HARNESS_CONFIG|prefill_chunk={args.prefill_chunk}|run_decode_ablation={bool(args.run_decode_ablation)}|gen_tokens={G}|pairs={args.pairs}|provenance={PROV}")

    models = [("Qwen2.5-0.5B-Instruct-4bit", os.path.abspath(args.qwen25_dir)),
              ("Qwen3-0.6B-4bit", os.path.abspath(args.qwen3_dir))]

    # ---------------- prompts: real repo text, tokenized per model, first 4096 ids -------
    text = "\n\n".join(open(os.path.join(args.repo_root, p), encoding="utf-8").read() for p in CORPUS_FILES)
    prompts = {}
    for name, ckpt in models:
        _, tok = mlx_load(ckpt)
        ids_all = tok.encode(text, add_special_tokens=False)
        log(f"PROMPT_CORPUS|model={name}|files={'+'.join(CORPUS_FILES)}|chars={len(text)}|tokens_total={len(ids_all)}|add_special_tokens=False")
        if len(ids_all) < 4096:
            log(f"[ERROR] corpus tokenizes to only {len(ids_all)} tokens for {name}")
            sys.exit(2)
        ids4k = [int(x) for x in ids_all[:4096]]
        prompts[name] = {}
        for ctx in CTXS:
            sl = ids4k[:ctx]
            path = os.path.join(prompt_dir, f"{name}_ctx{ctx}.txt")
            with open(path, "w") as fh:
                fh.write(",".join(map(str, sl)))
            prompts[name][ctx] = {"ids": sl, "file": path, "hash": fnv1a64_hex(sl), "unique": len(set(sl))}
            log(f"PROMPT|model={name}|ctx={ctx}|prompt_len={len(sl)}|prompt_ids_hash={prompts[name][ctx]['hash']}|unique_ids={len(set(sl))}|file={os.path.basename(path)}")

    bat_gen = {}   # (name, ctx) -> engine batched free-running greedy ids
    seq_gen = {}

    # ================ CHECK 2: batched (C=128) vs sequential parity ======================
    log("\n===== CHECK 2: engine batched (C=128) vs sequential_token_by_token prefill parity (fp16 KV, split_kv=auto, max_new=50) =====")
    for name, ckpt in models:
        for ctx in CTXS:
            pr = prompts[name][ctx]
            tag = f"{name}_ctx{ctx}"
            db = os.path.join(dump_dir, f"bat_{tag}_step0.bin")
            ds = os.path.join(dump_dir, f"seq_{tag}_step0.bin")
            rb = run_engine(args, ckpt, pr["file"], ctx, "fp16", "auto", G, dump=db, prefill_mode="batched", prefill_chunk=args.prefill_chunk, timeout=1800)
            rs = run_engine(args, ckpt, pr["file"], ctx, "fp16", "auto", G, dump=ds, prefill_mode="sequential", timeout=2400)
            mb, ms = engine_meta(rb), engine_meta(rs)
            okb, pib = check_prompt(mb, ctx, pr["hash"])
            oks, pis = check_prompt(ms, ctx, pr["hash"])
            bat_gen[(name, ctx)] = rb["gen"]
            seq_gen[(name, ctx)] = rs["gen"]
            row = {"model": name, "ctx": ctx, "rc_batched": rb["rc"], "rc_sequential": rs["rc"],
                   "prompt_ok_batched": okb, "prompt_ok_sequential": oks,
                   "batched_prefill_mode": mb.get("prefill_mode"), "batched_prefill_chunk_size": mb.get("prefill_chunk_size"),
                   "sequential_prefill_mode": ms.get("prefill_mode"), "sequential_prefill_chunk_size": ms.get("prefill_chunk_size"),
                   "batched_prefill_wall_ms": mb.get("prefill_wall_ms"), "sequential_prefill_wall_ms": ms.get("prefill_wall_ms"),
                   "batched_prefill_wall_tok_s": mb.get("prefill_wall_tok_s"), "sequential_prefill_wall_tok_s": ms.get("prefill_wall_tok_s"),
                   "prompt_ids_hash": pr["hash"]}
            if rb["rc"] == 0 and rs["rc"] == 0 and os.path.exists(db) and os.path.exists(ds):
                lb = np.fromfile(db, dtype=np.float32)
                ls = np.fromfile(ds, dtype=np.float32)
                rel, mxa, tb, ts = pair_stats(lb, ls)
                gm, gn, fd = greedy_match(rb["gen"], rs["gen"])
                finite = bool(np.all(np.isfinite(lb)) and np.all(np.isfinite(ls)))
                row.update({"rel_l2": rel, "max_abs": mxa, "top1_batched": tb, "top1_sequential": ts, "top1_match": tb == ts,
                            "greedy_match": gm, "greedy_n": gn, "first_div": fd, "gen_batched_n": len(rb["gen"]), "gen_sequential_n": len(rs["gen"]),
                            "finite": finite, "vocab": int(lb.size),
                            "status": ("PASS" if rel <= LIMIT else "MISS") if finite else "NONFINITE"})
            else:
                row["status"] = "ENGINE_ERROR"
                log(rb["stdout"][-1500:], rb["stderr"][-1500:], rs["stdout"][-1500:], rs["stderr"][-1500:])
            summary["bat_vs_seq"].append(row)
            extra = ""
            if "rel_l2" in row:
                extra = (f"|rel_l2={row['rel_l2']:.6e}|max_abs={row['max_abs']:.6e}|top1_batched={row['top1_batched']}|top1_sequential={row['top1_sequential']}|top1_match={row['top1_match']}"
                         f"|greedy_match={row['greedy_match']}/{row['greedy_n']}|first_div={row['first_div']}|finite={row['finite']}")
            log(f"BP_BAT_VS_SEQ|model={name}|ctx={ctx}|status={row['status']}|rc_batched={rb['rc']}|rc_sequential={rs['rc']}{extra}"
                f"|batched_prefill_mode={mb.get('prefill_mode')}|batched_prefill_chunk_size={mb.get('prefill_chunk_size')}"
                f"|sequential_prefill_mode={ms.get('prefill_mode')}|sequential_prefill_chunk_size={ms.get('prefill_chunk_size')}"
                f"|batched_prefill_wall_ms={mb.get('prefill_wall_ms')}|sequential_prefill_wall_ms={ms.get('prefill_wall_ms')}"
                f"|batched_prefill_wall_tok_s={mb.get('prefill_wall_tok_s')}|sequential_prefill_wall_tok_s={ms.get('prefill_wall_tok_s')}"
                f"|kv_dtype={mb.get('kv_dtype')}|split_kv={mb.get('split_kv')}|prompt_ok_batched={okb}|{pib}|prompt_ok_sequential={oks}|seq_prompt_ids_hash={ms.get('prompt_ids_hash')}|seq_prompt_source={ms.get('prompt_source')}"
                f"|seq_proc_wall_s={rs['proc_wall_s']:.1f}|provenance={PROV}")
            log(f"BP_GEN_IDS|model={name}|ctx={ctx}|batched={','.join(map(str, rb['gen']))}")
            log(f"BP_GEN_IDS|model={name}|ctx={ctx}|sequential={','.join(map(str, rs['gen']))}")
    log(f"BUDGET|after_check2_elapsed_s={budget.elapsed():.0f}|left_s={budget.left():.0f}")

    # ================ per-model mlx work: checks 3, 4, 5 ===============================
    for name, ckpt in models:
        log(f"\n===== MODEL {name}: CHECK 3 step-0 logits vs mlx-lm float32, CHECK 4 (Qwen3 TF), CHECK 5 head-to-head =====")
        model_def, _ = mlx_load(ckpt)
        probe_mlx = mlx_prefill_decode(model_def, mx, prompts[name][512]["ids"], 2)
        mlx_kv = probe_mlx["kv_dtype"]
        log(f"MLX_DEFAULT_KV|model={name}|mlx_lm_default_kv_cache_dtype={mlx_kv}")

        # mlx-lm default-dtype free-running greedy at each ctx (for the Qwen3 comparison)
        mlx_def_gen = {}
        for ctx in CTXS:
            mlx_def_gen[ctx] = mlx_prefill_decode(model_def, mx, prompts[name][ctx]["ids"], G)["gen"]

        # ---- CHECK 3: batched step-0 logits vs mlx-lm float32 ----
        model_f32, _ = mlx_load(ckpt)
        n_cast = cast_model_f32(model_f32, mx)
        log(f"MLX_F32_CAST|model={name}|floating_params_cast_to_float32={n_cast}")
        for ctx in CTXS:
            pr = prompts[name][ctx]
            dump = os.path.join(dump_dir, f"bat_{name}_ctx{ctx}_step0.bin")  # written by check 2
            ref, dt, kvdt = mlx_f32_step0(model_f32, mx, pr["ids"])
            ref = np.asarray(ref, dtype=np.float32)
            mlx_ref_path = os.path.join(dump_dir, f"mlx_f32_{name}_ctx{ctx}_step0.npy")
            np.save(mlx_ref_path, ref)
            log(f"BP_LOGIT_F32_ARCHIVE|model={name}|ctx={ctx}|mlx_f32_step0_file=logits/{os.path.basename(mlx_ref_path)}|shape={tuple(ref.shape)}|dtype={ref.dtype}"
                f"|engine_step0_file=logits/{os.path.basename(dump)}|prompt_ids_hash={pr['hash']}")
            if not os.path.exists(dump):
                r = run_engine(args, ckpt, pr["file"], ctx, "fp16", "auto", 1, dump=dump, prefill_mode="batched", prefill_chunk=args.prefill_chunk, timeout=1800)
            row = {"model": name, "ctx": ctx, "mlx_logits_dtype": dt, "mlx_f32_kv_dtype": kvdt, "expected_hash": pr["hash"]}
            if not os.path.exists(dump):
                row["status"] = "ENGINE_ERROR"
                summary["logit_parity"].append(row)
                log(f"BP_LOGIT_F32|model={name}|ctx={ctx}|status=ENGINE_ERROR")
                continue
            eng = np.fromfile(dump, dtype=np.float32)
            rel, mxa, t_e, t_m = pair_stats(eng, ref)
            finite = bool(np.all(np.isfinite(eng)))
            status = "PASS" if (rel <= LIMIT and finite) else "MISS"
            # prompt metadata from the check-2 batched run
            b2 = next((x for x in summary["bat_vs_seq"] if x["model"] == name and x["ctx"] == ctx), {})
            row.update({"rel_l2": rel, "max_abs": mxa, "engine_top1": t_e, "mlx_f32_top1": t_m, "top1_match": t_e == t_m,
                        "status": status, "finite": finite, "vocab": int(eng.size), "prompt_ok": b2.get("prompt_ok_batched"),
                        "prompt_ids_hash": pr["hash"], "engine_prefill_mode": b2.get("batched_prefill_mode"),
                        "engine_prefill_chunk_size": b2.get("batched_prefill_chunk_size"),
                        "mlx_f32_step0_file": f"logits/{os.path.basename(mlx_ref_path)}",
                        "engine_step0_file": f"logits/{os.path.basename(dump)}"})
            summary["logit_parity"].append(row)
            log(f"BP_LOGIT_F32|model={name}|ctx={ctx}|engine=batched_chunked(chunk={b2.get('batched_prefill_chunk_size')}),kv_dtype:FP16,split_kv:auto|ref=mlx-lm_float32(logits_dtype={dt},kv={kvdt})"
                f"|vocab={eng.size}|rel_l2={rel:.6e}|max_abs={mxa:.6e}|engine_top1={t_e}|mlx_f32_top1={t_m}|top1_match={t_e == t_m}|limit=0.005(rel_l2)|status={status}"
                f"|prompt_ok={b2.get('prompt_ok_batched')}|prompt_ids_hash={pr['hash']}|prompt_source=prompt_ids_file|provenance={PROV}")

        # ---- CHECK 4: Qwen3 teacher-forced same-token parity vs mlx-lm float32 ----
        mlx_f32_gen = {}
        if name == "Qwen3-0.6B-4bit":
            log("\n===== CHECK 4: Qwen3-0.6B 50-step teacher-forced same-token parity, engine batched (C=128) vs mlx-lm float32 =====")
            for ctx in [2048, 4096]:
                pr = prompts[name][ctx]
                g = mlx_prefill_decode(model_f32, mx, pr["ids"], G, want_logits=True)
                tf_ids = g["gen"]
                mlx_rows = g["rows"]
                mlx_f32_gen[ctx] = tf_ids
                tf_path = os.path.join(prompt_dir, f"qwen3_tf50_{ctx}.txt")
                with open(tf_path, "w") as fh:
                    fh.write(",".join(map(str, tf_ids)))
                tf_hash = fnv1a64_hex(tf_ids)
                tf_dump = os.path.join(dump_dir, f"qwen3_tf50_{ctx}_logits.bin")
                np.save(os.path.join(dump_dir, f"qwen3_tf50_{ctx}_mlx_f32_logits.npy"), mlx_rows)
                log(f"TF_MLX_F32|model={name}|ctx={ctx}|mlx_f32_greedy_n={len(tf_ids)}|tf_ids_hash={tf_hash}|mlx_rows_shape={tuple(mlx_rows.shape)}|mlx_kv={g['kv_dtype']}|prompt_ids_hash={pr['hash']}|tf_ids={','.join(map(str, tf_ids))}")
                rt = run_engine(args, ckpt, pr["file"], ctx, "fp16", "auto", G, prefill_mode="batched", prefill_chunk=args.prefill_chunk,
                                tf_file=tf_path, tf_dump=tf_dump, timeout=1800)
                mt = engine_meta(rt)
                okp, pip = check_prompt(mt, ctx, pr["hash"])
                row = {"model": name, "ctx": ctx, "rc": rt["rc"], "prompt_ok": okp, "tf_ids_hash_expected": tf_hash,
                       "tf_ids_hash_engine": mt.get("tf_ids_hash"), "tf_steps_engine": mt.get("tf_steps"),
                       "engine_prefill_mode": mt.get("prefill_mode"), "engine_prefill_chunk_size": mt.get("prefill_chunk_size"),
                       "prompt_ids_hash": pr["hash"]}
                tf_line = next((l.strip() for l in rt["stdout"].splitlines() if l.strip().startswith("M1_E2E_TF|")), None)
                log(f"TF_ENGINE_LINE|model={name}|ctx={ctx}|rc={rt['rc']}|{tf_line}")
                if rt["rc"] != 0 or not os.path.exists(tf_dump):
                    row["status"] = "ENGINE_ERROR"
                    log(rt["stdout"][-2000:], rt["stderr"][-2000:])
                    summary["qwen3_teacher_forced"].append(row)
                    continue
                V = mlx_rows.shape[1]
                eng_rows = np.fromfile(tf_dump, dtype=np.float32)
                if eng_rows.size != G * V:
                    row["status"] = f"BAD_DUMP_SIZE({eng_rows.size} floats, expected {G * V})"
                    summary["qwen3_teacher_forced"].append(row)
                    log(f"TF_RESULT|model={name}|ctx={ctx}|status={row['status']}")
                    continue
                eng_rows = eng_rows.reshape(G, V)
                hash_ok = (mt.get("tf_ids_hash") == tf_hash)
                steps = []
                for s in range(G):
                    rel, mxa, te, tm = pair_stats(eng_rows[s], mlx_rows[s])
                    steps.append({"step": s, "rel_l2": rel, "max_abs": mxa, "engine_top1": te, "mlx_f32_top1": tm, "top1_match": te == tm,
                                  "fed_token": tf_ids[s]})
                rels = [x["rel_l2"] for x in steps]
                le = sum(1 for x in rels if x <= LIMIT)
                t1m = sum(1 for x in steps if x["top1_match"])
                first_diff = next((x["step"] for x in steps if not x["top1_match"]), None)
                # engine TF_TOP1 line cross-check
                tt = rt["tf_top1"]
                tt_ok = (len(tt) == G and all(tt[s] == steps[s]["engine_top1"] for s in range(G))) if tt else None
                # sanity: mlx float32 greedy self-consistency (its own argmax per row equals tf_ids[s])
                mlx_self = all(steps[s]["mlx_f32_top1"] == tf_ids[s] for s in range(G))
                row.update({"steps": steps, "steps_le_0005": le, "max_rel_l2": max(rels), "median_rel_l2": statistics.median(rels),
                            "max_abs": max(x["max_abs"] for x in steps), "top1_matches": t1m, "first_top1_diff_step": first_diff,
                            "tf_ids_hash_match": hash_ok, "engine_tf_top1_line_consistent_with_dump": tt_ok,
                            "mlx_f32_rows_argmax_equals_tf_ids": mlx_self,
                            "finite": bool(np.all(np.isfinite(eng_rows))),
                            "n_steps": G, "steps_over_0005": [x["step"] for x in steps if not (x["rel_l2"] <= LIMIT)],
                            "status": ("OK" if (le == G and len(steps) == G) else "FAIL") if (hash_ok and okp) else "CHECK_METADATA"})
                summary["qwen3_teacher_forced"].append(row)
                log(f"TF_RESULT|model={name}|ctx={ctx}|steps_le_0.005={le}/{G}|max_rel_l2={max(rels):.6e}|median_rel_l2={statistics.median(rels):.6e}"
                    f"|max_abs={row['max_abs']:.6e}|top1_matches={t1m}/{G}|first_top1_diff_step={first_diff}|tf_ids_hash={tf_hash}|engine_tf_ids_hash={mt.get('tf_ids_hash')}|tf_ids_hash_match={hash_ok}"
                    f"|prompt_ok={okp}|{pip}|engine_prefill_mode={mt.get('prefill_mode')}|engine_prefill_chunk_size={mt.get('prefill_chunk_size')}"
                    f"|engine_tf_top1_line_consistent_with_dump={tt_ok}|mlx_f32_rows_argmax_equals_tf_ids={mlx_self}|finite={row['finite']}"
                    f"|steps_over_0.005={row['steps_over_0005']}|gate=steps_le_0.005=={G}|status={row['status']}|provenance={PROV}")
                log("TF_STEP|model|ctx|step|fed_token|rel_l2|max_abs|engine_top1|mlx_f32_top1|top1_match")
                for x in steps:
                    log(f"TF_STEP|{name}|{ctx}|{x['step']}|{x['fed_token']}|{x['rel_l2']:.6e}|{x['max_abs']:.6e}|{x['engine_top1']}|{x['mlx_f32_top1']}|{x['top1_match']}")
                for x in steps:
                    if not x["top1_match"]:
                        s = x["step"]
                        e1, ev1, e2, ev2, em = top2(eng_rows[s])
                        m1, mv1, m2, mv2, mm = top2(mlx_rows[s])
                        log(f"TF_TOP1_DIFF|model={name}|ctx={ctx}|step={s}|engine_top1={e1}({ev1:.4f})|engine_top2={e2}({ev2:.4f})|engine_margin={em:.4f}"
                            f"|mlx_f32_top1={m1}({mv1:.4f})|mlx_f32_top2={m2}({mv2:.4f})|mlx_f32_margin={mm:.4f}"
                            f"|engine_logit_of_mlx_top1={float(eng_rows[s][m1]):.4f}|mlx_logit_of_engine_top1={float(mlx_rows[s][e1]):.4f}|fed_token={tf_ids[s]}")

            # free-running greedy comparisons
            log("\n===== CHECK 4b: Qwen3-0.6B free-running 50-token greedy, engine vs mlx-lm float32 and vs mlx-lm default =====")
            for ctx in [2048, 4096]:
                f32 = mlx_f32_gen[ctx]
                dflt = mlx_def_gen[ctx]
                for label, eg in [("batched", bat_gen.get((name, ctx), [])), ("sequential", seq_gen.get((name, ctx), []))]:
                    m1, n1, d1 = greedy_match(eg, f32)
                    m2, n2, d2 = greedy_match(eg, dflt)
                    summary["qwen3_free_greedy"].append({"ctx": ctx, "engine_mode": label, "vs_mlx_f32": m1, "n_f32": n1, "first_div_f32": d1,
                                                         "vs_mlx_default": m2, "n_default": n2, "first_div_default": d2})
                    log(f"TF_FREE_GREEDY|model={name}|ctx={ctx}|engine={label}|engine_n={len(eg)}|match_vs_mlx_lm_float32={m1}/{n1}|first_div_f32={d1}"
                        f"|match_vs_mlx_lm_default({mlx_kv})={m2}/{n2}|first_div_default={d2}|provenance={PROV}")
                m3, n3, d3 = greedy_match(dflt, f32)
                log(f"TF_FREE_GREEDY|model={name}|ctx={ctx}|mlx_lm_default({mlx_kv})_vs_mlx_lm_float32={m3}/{n3}|first_div={d3}|provenance={PROV}")
                log(f"TF_FREE_GREEDY_IDS|model={name}|ctx={ctx}|mlx_lm_default={','.join(map(str, dflt))}")
        else:
            for ctx in CTXS:
                eg = bat_gen.get((name, ctx), [])
                m2, n2, d2 = greedy_match(eg, mlx_def_gen[ctx])
                log(f"FREE_GREEDY|model={name}|ctx={ctx}|engine=batched|match_vs_mlx_lm_default({mlx_kv})={m2}/{n2}|first_div_default={d2}")
        del model_f32

        # ---- CHECK 5: alternating warm head-to-head ----
        for ctx in CTXS:
            pr = prompts[name][ctx]
            pairs = args.pairs
            rw = run_engine(args, ckpt, pr["file"], ctx, "fp16", "auto", G, warmup=1, prefill_mode="batched", prefill_chunk=args.prefill_chunk, timeout=2400)
            mlx_prefill_decode(model_def, mx, pr["ids"], G)
            okw, _ = check_prompt(engine_meta(rw), ctx, pr["hash"])
            log(f"P2_WARMUP|model={name}|ctx={ctx}|engine_rc={rw['rc']}|engine_prompt_ok={okw}|gen_tokens={G}|proc_wall_s={rw['proc_wall_s']:.1f}")
            eng_rows, mlx_rows_t, orders = [], [], []
            for p in range(pairs):
                engine_first = (p % 2 == 0)
                orders.append("engine->mlx" if engine_first else "mlx->engine")

                def do_engine():
                    return run_engine(args, ckpt, pr["file"], ctx, "fp16", "auto", G, warmup=1, prefill_mode="batched", prefill_chunk=args.prefill_chunk, timeout=2400)

                def do_mlx():
                    return mlx_prefill_decode(model_def, mx, pr["ids"], G)

                if engine_first:
                    er = do_engine(); mr = do_mlx()
                else:
                    mr = do_mlx(); er = do_engine()
                j = engine_meta(er)
                ok, pinfo = check_prompt(j, ctx, pr["hash"])
                e_row = {"rc": er["rc"], "prompt_ok": ok, "prefill_wall_tok_s": fnum(j.get("prefill_wall_tok_s")), "prefill_gpu_tok_s": fnum(j.get("prefill_gpu_tok_s")),
                         "prefill_wall_ms": fnum(j.get("prefill_wall_ms")), "prefill_gpu_ms": fnum(j.get("prefill_gpu_ms")),
                         "decode_wall_tok_s": fnum(j.get("decode_wall_tok_s")), "decode_gpu_tok_s": fnum(j.get("decode_gpu_tok_s")),
                         "decode_wall_ms_tok": fnum(j.get("decode_wall_ms_tok")), "decode_gpu_ms_tok": fnum(j.get("decode_gpu_ms_tok")),
                         "decode_wall_ms": fnum(j.get("decode_wall_ms")),
                         "decode_steps": j.get("decode_steps"), "kv_dtype": j.get("kv_dtype"), "split_kv": j.get("split_kv"),
                         "prefill_mode": j.get("prefill_mode"), "prefill_chunk_size": j.get("prefill_chunk_size"),
                         "gen": er["gen"], "prompt_ids_hash": j.get("prompt_ids_hash"), "proc_wall_s": er["proc_wall_s"]}
                m_row = {"prefill_tok_s": mr["prefill_tok_s"], "decode_tok_s": mr["decode_tok_s"], "decode_steps": mr["decode_steps"],
                         "prefill_ms": mr["prefill_s"] * 1000.0, "decode_ms": mr["decode_s"] * 1000.0,
                         "decode_ms_tok": (mr["decode_s"] * 1000.0 / mr["decode_steps"]) if mr["decode_steps"] else None,
                         "kv_dtype": mr["kv_dtype"], "gen": mr["gen"], "prompt_ids_hash": fnv1a64_hex(pr["ids"])}
                eng_rows.append(e_row); mlx_rows_t.append(m_row)
                gm, gn, _ = greedy_match(er["gen"], mr["gen"])
                log(f"P2_PAIR|model={name}|ctx={ctx}|pair={p}|order={orders[-1]}|engine_rc={er['rc']}|engine_prompt_ok={ok}|{pinfo}"
                    f"|engine_prefill_mode={e_row['prefill_mode']}|engine_prefill_chunk_size={e_row['prefill_chunk_size']}"
                    f"|engine_prefill_wall_ms={fmt(e_row['prefill_wall_ms'])}|engine_prefill_wall_tok_s={fmt(e_row['prefill_wall_tok_s'])}|engine_prefill_gpu_tok_s={fmt(e_row['prefill_gpu_tok_s'])}"
                    f"|engine_decode_wall_ms_tok={fmt(e_row['decode_wall_ms_tok'], 3)}|engine_decode_wall_tok_s={fmt(e_row['decode_wall_tok_s'])}|engine_decode_gpu_tok_s={fmt(e_row['decode_gpu_tok_s'])}|engine_decode_steps={e_row['decode_steps']}"
                    f"|mlx_prefill_ms={fmt(m_row['prefill_ms'])}|mlx_prefill_tok_s={fmt(m_row['prefill_tok_s'])}|mlx_decode_ms_tok={fmt(m_row['decode_ms_tok'], 3)}|mlx_decode_tok_s={fmt(m_row['decode_tok_s'])}|mlx_decode_steps={m_row['decode_steps']}"
                    f"|greedy_match_engine_vs_mlx_default={gm}/{gn}|engine_proc_wall_s={er['proc_wall_s']:.1f}")
                if er["rc"] != 0:
                    log(er["stdout"][-1500:], er["stderr"][-1500:])
            epm = sorted(set(f"{x['prefill_mode']}(chunk={x['prefill_chunk_size']})" for x in eng_rows))
            res = {"model": name, "ctx": ctx, "pairs": pairs, "orders": orders, "gen_tokens": G,
                   "prompt_ids_hash": pr["hash"], "mlx_prompt_ids_hash": fnv1a64_hex(pr["ids"]),
                   "engine_kv": "FP16 split_kv=auto", "mlx_kv_dtype": mlx_kv,
                   "engine_prefill_mode": ";".join(epm), "mlx_prefill_mode": "batched (prefill_step_size=2048)",
                   "engine": eng_rows, "mlx": mlx_rows_t}
            for key, src, k in [("engine_prefill_wall", eng_rows, "prefill_wall_tok_s"), ("engine_prefill_gpu", eng_rows, "prefill_gpu_tok_s"),
                                ("engine_prefill_wall_ms", eng_rows, "prefill_wall_ms"),
                                ("engine_decode_wall", eng_rows, "decode_wall_tok_s"), ("engine_decode_gpu", eng_rows, "decode_gpu_tok_s"),
                                ("engine_decode_wall_ms_tok", eng_rows, "decode_wall_ms_tok"),
                                ("mlx_prefill", mlx_rows_t, "prefill_tok_s"), ("mlx_decode", mlx_rows_t, "decode_tok_s"),
                                ("mlx_prefill_ms", mlx_rows_t, "prefill_ms"), ("mlx_decode_ms_tok", mlx_rows_t, "decode_ms_tok")]:
                md_, lo, hi = med_range([x[k] for x in src])
                res[key] = {"median": md_, "min": lo, "max": hi}
            summary["h2h"].append(res)
            hashes_ok = all(x["prompt_ok"] for x in eng_rows) and res["mlx_prompt_ids_hash"] == pr["hash"]
            log(f"P2_H2H_SUMMARY|model={name}|ctx={ctx}|pairs={pairs}|orders={','.join(orders)}|prompt_ids_hash={pr['hash']}|mlx_prompt_ids_hash={res['mlx_prompt_ids_hash']}|all_prompt_checks_ok={hashes_ok}"
                f"|engine_kv_dtype=FP16|engine_split_kv=auto|mlx_kv_dtype={mlx_kv}|engine_prefill_mode={res['engine_prefill_mode']}|mlx_prefill_mode=batched(prefill_step_size=2048)")
            for label, key, unit in [("PREFILL engine wall", "engine_prefill_wall", "tok_s"), ("PREFILL engine gpu", "engine_prefill_gpu", "tok_s"), ("PREFILL engine wall ms", "engine_prefill_wall_ms", "ms"),
                                     ("PREFILL mlx-lm", "mlx_prefill", "tok_s"), ("PREFILL mlx-lm ms", "mlx_prefill_ms", "ms"),
                                     ("DECODE engine wall", "engine_decode_wall", "tok_s"), ("DECODE engine gpu", "engine_decode_gpu", "tok_s"),
                                     ("DECODE engine wall ms/tok", "engine_decode_wall_ms_tok", "ms"),
                                     ("DECODE mlx-lm", "mlx_decode", "tok_s"), ("DECODE mlx-lm ms/tok", "mlx_decode_ms_tok", "ms")]:
                d = res[key]
                nd = 3 if unit == "ms" and "DECODE" in label else 2
                log(f"P2_H2H_STAT|model={name}|ctx={ctx}|{label}|median_{unit}={fmt(d['median'], nd)}|min_{unit}={fmt(d['min'], nd)}|max_{unit}={fmt(d['max'], nd)}|n={pairs}|provenance={PROV}")
            for phase, ek, mk in [("PREFILL", "engine_prefill_wall", "mlx_prefill"), ("DECODE", "engine_decode_wall", "mlx_decode")]:
                em, mm = res[ek], res[mk]
                if em["median"] and mm["median"]:
                    ratio = em["median"] / mm["median"]
                    overlap = not (em["max"] < mm["min"] or mm["max"] < em["min"])
                    log(f"P2_H2H_RATIO|model={name}|ctx={ctx}|phase={phase}|engine_wall_median/mlx_median={ratio:.3f}|ranges_overlap={overlap}|note={'overlapping ranges: treat as tie unless repeated' if overlap else 'ranges do not overlap'}|provenance={PROV}")
        del model_def

    # ================ CHECK 6: opt-in 4K per-kernel GPU profile (separate from H2H) ======
    log("\n===== CHECK 6: 4K per-kernel GPU profile (--profile-kernels) | PROFILED_CB_SPLIT (not for wall-speed headline) =====")
    summary["kernel_profile"] = []
    for name, ckpt in models:
        ctx = 4096
        pr = prompts[name][ctx]
        rp = run_engine(args, ckpt, pr["file"], ctx, "fp16", "auto", G, warmup=1, prefill_mode="batched", prefill_chunk=args.prefill_chunk,
                        profile=True, timeout=2400)
        j = rp["json"] or {}
        ok, pinfo = check_prompt(engine_meta(rp), ctx, pr["hash"])
        kp = j.get("kernel_profile")
        row = {"model": name, "ctx": ctx, "rc": rp["rc"], "prompt_ok": ok, "kernel_profile": kp,
               "label": "PROFILED_CB_SPLIT (not for wall-speed headline)",
               "engine_prefill_wall_ms": j.get("prefill_wall_ms"), "engine_decode_wall_tok_s": j.get("decode_wall_tok_s")}
        if rp["rc"] != 0 or not kp:
            row["status"] = "ENGINE_ERROR" if rp["rc"] != 0 else "NO_KERNEL_PROFILE"
            log(rp["stdout"][-2000:], rp["stderr"][-2000:])
        else:
            row["status"] = "OK"
        summary["kernel_profile"].append(row)
        log(f"KP_RUN|model={name}|ctx={ctx}|rc={rp['rc']}|prompt_ok={ok}|{pinfo}|status={row['status']}|label=PROFILED_CB_SPLIT (not for wall-speed headline)|provenance={PROV}")
        for l in rp["stdout"].splitlines():
            if "KERNEL_PROFILE" in l or l.strip().startswith(("PREFILL", "DECODE", "total")) or "NOTE:" in l or l.strip().startswith("embed") :
                log(f"KP_STDOUT|model={name}|ctx={ctx}|{l.rstrip()}")
        if kp:
            log(f"KP_META|model={name}|ctx={ctx}|timer={kp.get('timer')}|profiled_command_buffers={kp.get('profiled_command_buffers')}")
            for phase in ("prefill", "decode"):
                ph = kp.get(phase) or {}
                log(f"KP_TABLE|model={name}|ctx={ctx}|phase={phase}|units={ph.get('units')}|bucket | gpu_ms | pct_gpu | wall_ms | calls")
                for bname, b in ph.items():
                    if bname == "units" or not isinstance(b, dict):
                        continue
                    log(f"KP_ROW|model={name}|ctx={ctx}|phase={phase}|{bname}|gpu_ms={b.get('gpu_ms')}|pct={b.get('pct')}|wall_ms={b.get('wall_ms')}|calls={b.get('calls')}|PROFILED_CB_SPLIT (not for wall-speed headline)")

    # ================ CHECK 7: 4K decode ablation fp32/split0 vs fp16/split0 vs fp16/split-auto ======
    summary["decode_ablation_4k"] = []
    if not args.run_decode_ablation:
        summary["decode_ablation_4k_status"] = "SKIPPED (opt-in --run-decode-ablation not passed)"
        log("\n===== CHECK 7: 4K decode ablation SKIPPED (opt-in --run-decode-ablation not passed; completed on run 51650138707) =====")
    else:
        summary["decode_ablation_4k_status"] = "RUN"
        log("\n===== CHECK 7: 4K decode ablation (batched C=128 prefill, max_new=50, 1 warm-up + 3 measured runs per config, unprofiled) =====")
    for name, ckpt in (models if args.run_decode_ablation else []):
        ctx = 4096
        pr = prompts[name][ctx]
        cfg_rows = {}
        for cfg, kv, split in [("fp32/split0", "fp32", "0"), ("fp16/split0", "fp16", "0"), ("fp16/split-auto", "fp16", "auto")]:
            rw = run_engine(args, ckpt, pr["file"], ctx, kv, split, G, warmup=1, prefill_mode="batched", prefill_chunk=args.prefill_chunk, timeout=2400)
            log(f"ABL4K_WARMUP|model={name}|ctx={ctx}|cfg={cfg}|rc={rw['rc']}|proc_wall_s={rw['proc_wall_s']:.1f}")
            runs = []
            for rep in range(3):
                r = run_engine(args, ckpt, pr["file"], ctx, kv, split, G, warmup=1, prefill_mode="batched", prefill_chunk=args.prefill_chunk, timeout=2400)
                j = engine_meta(r)
                ok, pinfo = check_prompt(j, ctx, pr["hash"])
                rr = {"rep": rep, "rc": r["rc"], "prompt_ok": ok, "kv_dtype": j.get("kv_dtype"), "split_kv": j.get("split_kv"), "split_kv_eff": j.get("split_kv_eff"),
                      "kv_bytes": j.get("kv_bytes"), "prefill_mode": j.get("prefill_mode"), "prefill_chunk_size": j.get("prefill_chunk_size"),
                      "prefill_wall_ms": fnum(j.get("prefill_wall_ms")),
                      "decode_wall_tok_s": fnum(j.get("decode_wall_tok_s")), "decode_gpu_tok_s": fnum(j.get("decode_gpu_tok_s")),
                      "decode_wall_ms_tok": fnum(j.get("decode_wall_ms_tok")), "decode_gpu_ms_tok": fnum(j.get("decode_gpu_ms_tok")),
                      "decode_steps": j.get("decode_steps"), "gen": r["gen"]}
                runs.append(rr)
                log(f"ABL4K_RUN|model={name}|ctx={ctx}|cfg={cfg}|rep={rep}|rc={r['rc']}|prompt_ok={ok}|{pinfo}|kv_dtype={rr['kv_dtype']}|split_kv={rr['split_kv']}|split_kv_eff={rr['split_kv_eff']}|kv_bytes={rr['kv_bytes']}"
                    f"|prefill_mode={rr['prefill_mode']}|prefill_chunk_size={rr['prefill_chunk_size']}|prefill_wall_ms={fmt(rr['prefill_wall_ms'])}"
                    f"|decode_steps={rr['decode_steps']}|decode_wall_tok_s={fmt(rr['decode_wall_tok_s'])}|decode_gpu_tok_s={fmt(rr['decode_gpu_tok_s'])}|decode_wall_ms_tok={fmt(rr['decode_wall_ms_tok'], 3)}|decode_gpu_ms_tok={fmt(rr['decode_gpu_ms_tok'], 3)}|first_tok={r['gen'][0] if r['gen'] else None}|proc_wall_s={r['proc_wall_s']:.1f}|provenance={PROV}")
                if r["rc"] != 0:
                    log(r["stdout"][-1500:], r["stderr"][-1500:])
            res = {"model": name, "ctx": ctx, "cfg": cfg, "runs": runs, "warmup_rc": rw["rc"],
                   "all_ok": all(x["rc"] == 0 and x["prompt_ok"] for x in runs)}
            for key in ("decode_wall_tok_s", "decode_gpu_tok_s", "decode_wall_ms_tok", "decode_gpu_ms_tok", "prefill_wall_ms"):
                md_, lo, hi = med_range([x[key] for x in runs if x["rc"] == 0])
                res[key] = {"median": md_, "min": lo, "max": hi}
            gm = [greedy_match(runs[0]["gen"], x["gen"])[0] for x in runs[1:]] if runs else []
            res["gen_consistent_with_rep0"] = gm
            summary["decode_ablation_4k"].append(res)
            cfg_rows[cfg] = res
        base = cfg_rows.get("fp32/split0", {}).get("decode_wall_tok_s", {}).get("median")
        for cfg, res in cfg_rows.items():
            d = res["decode_wall_tok_s"]
            sp = (d["median"] / base) if (base and d["median"]) else None
            log(f"ABL4K_SUMMARY|model={name}|ctx={ctx}|cfg={cfg}|all_ok={res['all_ok']}"
                f"|decode_wall_tok_s={fmt(d['median'])} [{fmt(d['min'])}-{fmt(d['max'])}]"
                f"|decode_gpu_tok_s={fmt(res['decode_gpu_tok_s']['median'])} [{fmt(res['decode_gpu_tok_s']['min'])}-{fmt(res['decode_gpu_tok_s']['max'])}]"
                f"|decode_wall_ms_tok={fmt(res['decode_wall_ms_tok']['median'], 3)} [{fmt(res['decode_wall_ms_tok']['min'], 3)}-{fmt(res['decode_wall_ms_tok']['max'], 3)}]"
                f"|decode_gpu_ms_tok={fmt(res['decode_gpu_ms_tok']['median'], 3)}|prefill_wall_ms_median={fmt(res['prefill_wall_ms']['median'])}"
                f"|decode_wall_speedup_vs_fp32_split0={fmt(sp, 3)}|gen_consistent_with_rep0={res['gen_consistent_with_rep0']}|provenance={PROV}")
        # cross-config greedy agreement (numerical differences can change tokens)
        names_cfg = list(cfg_rows.keys())
        for i in range(len(names_cfg)):
            for k in range(i + 1, len(names_cfg)):
                g1 = cfg_rows[names_cfg[i]]["runs"][0]["gen"]; g2 = cfg_rows[names_cfg[k]]["runs"][0]["gen"]
                m, n, fd = greedy_match(g1, g2)
                log(f"ABL4K_GREEDY|model={name}|ctx={ctx}|{names_cfg[i]}_vs_{names_cfg[k]}|match={m}/{n}|first_div={fd}")

    # ---------------- final tables ---------------------------------------------------
    log("\n===== FINAL TABLE: CHECK 2 batched (C=128) vs sequential parity =====")
    log("model | ctx | step0 rel_l2 | max_abs | top1 bat/seq | greedy match | first_div | status | bat mode/chunk | seq mode/chunk | bat prefill ms | seq prefill ms | prompt_ids_hash")
    for r in summary["bat_vs_seq"]:
        if "rel_l2" in r:
            log(f"{r['model']} | {r['ctx']} | {r['rel_l2']:.6e} | {r['max_abs']:.6e} | {r['top1_batched']}/{r['top1_sequential']} | {r['greedy_match']}/{r['greedy_n']} | {r['first_div']} | {r['status']} | {r['batched_prefill_mode']}/{r['batched_prefill_chunk_size']} | {r['sequential_prefill_mode']}/{r['sequential_prefill_chunk_size']} | {r['batched_prefill_wall_ms']} | {r['sequential_prefill_wall_ms']} | {r['prompt_ids_hash']}")
        else:
            log(f"{r['model']} | {r['ctx']} | {r['status']}")
    log("\n===== FINAL TABLE: CHECK 3 batched step-0 logit parity vs mlx-lm float32 =====")
    log("model | ctx | rel_l2 | max_abs | top1 engine/mlx_f32 | top1_match | status | prompt_ids_hash | prompt_ok")
    for r in summary["logit_parity"]:
        if "rel_l2" in r:
            log(f"{r['model']} | {r['ctx']} | {r['rel_l2']:.6e} | {r['max_abs']:.6e} | {r['engine_top1']}/{r['mlx_f32_top1']} | {r['top1_match']} | {r['status']} | {r['prompt_ids_hash']} | {r['prompt_ok']}")
        else:
            log(f"{r['model']} | {r['ctx']} | {r['status']}")
    log("\n===== FINAL TABLE: CHECK 4 Qwen3-0.6B teacher-forced vs mlx-lm float32 =====")
    log("ctx | steps rel_l2<=0.005 | max_rel_l2 | median_rel_l2 | max_abs | top1 matches | first top1 diff | tf_ids_hash match | status")
    for r in summary["qwen3_teacher_forced"]:
        if "steps_le_0005" in r:
            log(f"{r['ctx']} | {r['steps_le_0005']}/50 | {r['max_rel_l2']:.6e} | {r['median_rel_l2']:.6e} | {r['max_abs']:.6e} | {r['top1_matches']}/50 | {r['first_top1_diff_step']} | {r['tf_ids_hash_match']} | {r['status']}")
        else:
            log(f"{r['ctx']} | {r['status']}")
    log("\n===== FINAL TABLE: CHECK 5 head-to-head (median [min-max]) =====")
    log("model | ctx | phase | engine wall tok/s median [min-max] | engine gpu tok/s median [min-max] | mlx-lm tok/s median [min-max] | engine ms median | mlx-lm ms median | engine KV | mlx KV | engine prefill_mode | mlx prefill_mode | pairs")
    for r in summary["h2h"]:
        for phase, ew, eg, mk, ems, mms in [("prefill", "engine_prefill_wall", "engine_prefill_gpu", "mlx_prefill", "engine_prefill_wall_ms", "mlx_prefill_ms"),
                                            ("decode", "engine_decode_wall", "engine_decode_gpu", "mlx_decode", "engine_decode_wall_ms_tok", "mlx_decode_ms_tok")]:
            a, b, c = r[ew], r[eg], r[mk]
            log(f"{r['model']} | {r['ctx']} | {phase} | {fmt(a['median'])} [{fmt(a['min'])}-{fmt(a['max'])}] | {fmt(b['median'])} [{fmt(b['min'])}-{fmt(b['max'])}] | {fmt(c['median'])} [{fmt(c['min'])}-{fmt(c['max'])}] | {fmt(r[ems]['median'], 3)} | {fmt(r[mms]['median'], 3)} | {r['engine_kv']} | {r['mlx_kv_dtype']} | {r['engine_prefill_mode']} | {r['mlx_prefill_mode']} | {r['pairs']}")
    log("\n===== FINAL TABLE: CHECK 7 4K decode ablation (median [min-max], 3 measured runs) =====")
    if not args.run_decode_ablation:
        log("SKIPPED (opt-in --run-decode-ablation not passed)")
    log("model | cfg | decode wall tok/s | decode gpu tok/s | decode wall ms/tok | all_ok")
    for r in summary["decode_ablation_4k"]:
        d = r["decode_wall_tok_s"]; g_ = r["decode_gpu_tok_s"]; m_ = r["decode_wall_ms_tok"]
        log(f"{r['model']} | {r['cfg']} | {fmt(d['median'])} [{fmt(d['min'])}-{fmt(d['max'])}] | {fmt(g_['median'])} [{fmt(g_['min'])}-{fmt(g_['max'])}] | {fmt(m_['median'], 3)} [{fmt(m_['min'], 3)}-{fmt(m_['max'], 3)}] | {r['all_ok']}")
    log("\n===== CHECK 6 status (PROFILED_CB_SPLIT, not for wall-speed headline) =====")
    for r in summary["kernel_profile"]:
        log(f"KP_STATUS|model={r['model']}|ctx={r['ctx']}|status={r['status']}")

    failures = []
    for r in summary["bat_vs_seq"]:
        if r.get("status") != "PASS":
            failures.append(f"check2 {r['model']} ctx={r['ctx']} status={r.get('status')}")
    if len(summary["bat_vs_seq"]) != len(models) * len(CTXS):
        failures.append(f"check2 incomplete rows={len(summary['bat_vs_seq'])}")
    for r in summary["logit_parity"]:
        if r.get("status") != "PASS":
            failures.append(f"check3 {r['model']} ctx={r['ctx']} status={r.get('status')}")
    if len(summary["logit_parity"]) != len(models) * len(CTXS):
        failures.append(f"check3 incomplete rows={len(summary['logit_parity'])}")
    tf_rows = summary["qwen3_teacher_forced"]
    if len(tf_rows) != 2:
        failures.append(f"check4 incomplete rows={len(tf_rows)}")
    for r in tf_rows:
        if ("steps_le_0005" not in r or r.get("steps_le_0005") != G or r.get("status") != "OK"
                or not r.get("tf_ids_hash_match") or not r.get("prompt_ok")):
            failures.append(f"check4 ctx={r['ctx']} status={r.get('status')} steps_le_0.005={r.get('steps_le_0005')}/{G}"
                            f" steps_over_0.005={r.get('steps_over_0005')} (gate: every step rel_l2 <= 0.005)")
    summary["failures"] = failures
    summary["exit_code"] = 1 if failures else 0
    summary["elapsed_s"] = budget.elapsed()
    with open(os.path.join(args.out_dir, "summary_batched_prefill.json"), "w") as fh:
        json.dump(summary, fh, indent=2, default=str)
    log(f"\n[DONE] harness elapsed {budget.elapsed():.0f} s | provenance={PROV}")

    if failures:
        for f in failures:
            log(f"HARNESS_FAILURE|{f}")
        log(f"HARNESS_EXIT|rc=1|failures={len(failures)}")
        sys.exit(1)
    log("HARNESS_EXIT|rc=0|failures=0")



if __name__ == "__main__":
    main()
