#!/usr/bin/env python3
"""
Priority #1 (FP16 KV + Split-KV ablation, F_NOCACHE cold-load A/B) and
Priority #2 (512 / 2048 / 4096 head-to-head vs mlx-lm) benchmark harness.

Provenance: every number printed here is CI_MEASURED_M1 (virtualized GitHub-hosted
Apple Silicon runner) and is NOT a bare-metal MEASURED_M1 result.

User pass rules enforced for Priority #2:
  Rule 1: identical token IDs for both engines (real-text 4K prompt, sliced to
          512/2048/4096), engine prompt_source/prompt_len/prompt_ids_hash asserted,
          KV precision of both engines logged (mlx-lm default KV cache dtype vs
          engine kv_dtype=FP16 split_kv=auto).
  Rule 2: engine step-0 logits within rel_l2 <= 0.005 of mlx-lm float32 at EACH
          context length (rel_l2, max_abs, top-1 match printed, PASS/MISS).
  Rule 3: 1 warm-up per engine, then alternating warm pairs (engine->mlx,
          mlx->engine, ...); median and min-max range reported separately for
          prompt processing (prefill) and decode.
  Rule 4: whatever 4K shows is recorded; misses are printed, never hidden.

Timing definitions (both engines, wall clock):
  prefill = processing all prompt tokens up to and including the logits after the
            last prompt token (first generated token chosen from them).
  decode  = the following (max_new_tokens - 1) single-token forward steps.
  engine prefill is sequential_token_by_token (GEMV per prompt token);
  mlx-lm prefill is batched (chunks of prefill_step_size=2048).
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
CORPUS_FILES = ["README.md", "EXPERIENCE.md", "STATUS.md", "architecture/budget_2min.md"]
P1_TEXT = "The capital of France is"
P2_TEXT = "Explain in one sentence what a prime number is:"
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
               nocache=False, timeout=1800):
    cmd = [args.host_bin, "--e2e-dir", ckpt, "--prompt-ids-file", ids_file,
           "--prefill-len", str(ctx), "--max-new-tokens", str(max_new),
           "--kv-dtype", kv, "--split-kv", split, "--json"]
    if dump:
        cmd += ["--dump-logits", dump]
    if warmup:
        cmd += ["--warmup-runs", str(warmup)]
    if nocache:
        cmd += ["--no-cache"]
    t0 = time.time()
    try:
        p = subprocess.run(cmd, cwd=args.engine_dir, capture_output=True, text=True, timeout=timeout)
        rc, out, err = p.returncode, p.stdout, p.stderr
    except subprocess.TimeoutExpired as e:
        rc, out, err = 124, (e.stdout or b"").decode() if isinstance(e.stdout, bytes) else (e.stdout or ""), "TIMEOUT"
    wall = time.time() - t0
    js = None
    gen = []
    for line in out.splitlines():
        s = line.strip()
        if s.startswith("{") and s.endswith("}"):
            try:
                js = json.loads(s)
            except json.JSONDecodeError:
                pass
        elif s.startswith("GEN_IDS="):
            gen = [int(x) for x in s.split("=", 1)[1].split(",") if x]
    return {"rc": rc, "json": js, "gen": gen, "stdout": out, "stderr": err, "proc_wall_s": wall, "cmd": " ".join(cmd)}


def check_prompt(js, ctx, expected_hash):
    if js is None:
        return False, "no_json"
    ok = (js.get("prompt_source") == "prompt_ids_file" and int(js.get("prompt_len", -1)) == ctx
          and js.get("prompt_ids_hash") == expected_hash)
    return ok, f"prompt_source={js.get('prompt_source')}|prompt_len={js.get('prompt_len')}|prompt_ids_hash={js.get('prompt_ids_hash')}|expected_hash={expected_hash}"


def pair_stats(a, b):
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    d = a - b
    rel = float(np.linalg.norm(d) / np.linalg.norm(b))
    return rel, float(np.max(np.abs(d))), int(np.argmax(a)), int(np.argmax(b))


def med_range(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return None, None, None
    return statistics.median(xs), min(xs), max(xs)


def fmt(v, nd=2):
    return "NA" if v is None else f"{v:.{nd}f}"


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
    for _ in range(max_new - 1):
        lg = model(tok.reshape(1, 1), cache=cache)[0, -1, :]
        tok = mx.argmax(lg)
        mx.eval(tok)
        gen.append(int(tok.item()))
    t2 = time.perf_counter()
    prefill_s = t1 - t0
    decode_s = t2 - t1
    steps = max(max_new - 1, 0)
    return {
        "gen": gen, "step0": step0, "kv_dtype": kv_dtype,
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


def mlx_greedy_short(model, mx, ids, n):
    r = mlx_prefill_decode(model, mx, ids, n)
    return r["gen"]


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
    args = ap.parse_args()
    args.host_bin = os.path.abspath(args.host_bin)
    args.engine_dir = os.path.abspath(args.engine_dir)
    os.makedirs(args.out_dir, exist_ok=True)
    prompt_dir = os.path.join(args.out_dir, "prompts")
    os.makedirs(prompt_dir, exist_ok=True)
    budget = Budget(args.budget_min)
    summary = {"provenance": PROV, "provenance_note": "virtualized GitHub-hosted Apple Silicon runner; NOT bare-metal MEASURED_M1",
               "models": {}, "ablation": [], "fnocache": [], "logit_parity": [], "h2h": [], "short_parity": [], "notes": []}

    import mlx.core as mx
    import mlx_lm
    from mlx_lm import load as mlx_load
    try:
        import importlib.metadata as md
        mlx_ver, mlxlm_ver = md.version("mlx"), md.version("mlx-lm")
    except Exception:
        mlx_ver, mlxlm_ver = "unknown", getattr(mlx_lm, "__version__", "unknown")
    log(f"VERSIONS|mlx={mlx_ver}|mlx_lm={mlxlm_ver}|python={platform.python_version()}|mlx_default_device={mx.default_device()}|provenance={PROV}")
    summary["versions"] = {"mlx": mlx_ver, "mlx_lm": mlxlm_ver}

    models = [("Qwen2.5-0.5B-Instruct-4bit", os.path.abspath(args.qwen25_dir)),
              ("Qwen3-0.6B-4bit", os.path.abspath(args.qwen3_dir))]

    # ---------------- prompts: real text, tokenized per model, first 4096 ids -------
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
            prompts[name][ctx] = {"ids": sl, "file": path, "hash": fnv1a64_hex(sl),
                                  "unique": len(set(sl))}
            log(f"PROMPT|model={name}|ctx={ctx}|prompt_len={len(sl)}|prompt_ids_hash={prompts[name][ctx]['hash']}|unique_ids={len(set(sl))}|file={os.path.basename(path)}")
        prompts[name]["tok"] = tok
        prompts[name]["p1"] = [int(x) for x in tok.encode(P1_TEXT, add_special_tokens=False)]
        prompts[name]["p2"] = [int(x) for x in tok.encode(P2_TEXT, add_special_tokens=False)]

    # ---------------- Priority #1: probe fp16/split-auto speed first -----------------
    log("\n===== PRIORITY #1 PROBE: fp16/split-auto single runs (ctx 512/2048/4096, max_new=8) =====")
    probe = {}
    for name, ckpt in models:
        for ctx in CTXS:
            pr = prompts[name][ctx]
            r = run_engine(args, ckpt, pr["file"], ctx, "fp16", "auto", 8, timeout=1500)
            ok, pinfo = check_prompt(r["json"], ctx, pr["hash"])
            j = r["json"] or {}
            probe[(name, ctx)] = r
            log(f"P1_PROBE|model={name}|ctx={ctx}|kv=fp16|split=auto|rc={r['rc']}|prompt_ok={ok}|{pinfo}|kv_dtype={j.get('kv_dtype')}|split_kv_eff={j.get('split_kv_eff')}"
                f"|prefill_mode={j.get('prefill_mode')}|prefill_wall_ms={j.get('prefill_wall_ms')}|prefill_wall_tok_s={j.get('prefill_wall_tok_s')}"
                f"|decode_steps={j.get('decode_steps')}|decode_wall_ms_tok={j.get('decode_wall_ms_tok')}|decode_wall_tok_s={j.get('decode_wall_tok_s')}|proc_wall_s={r['proc_wall_s']:.1f}")
            if r["rc"] != 0:
                log(r["stdout"][-1500:], r["stderr"][-1500:])

    def est_run_s(name, ctx, cfg, max_new, warmups=0):
        """Estimate wall seconds of one engine run from the fp16/auto probe (fp32 serial assumed slower)."""
        r = probe.get((name, ctx))
        j = (r or {}).get("json") or {}
        if not j:
            base = {512: 30, 2048: 150, 4096: 400}[ctx]
            pre, dec = base * 1000.0, base
        else:
            pre = float(j["prefill_wall_ms"])
            dec = float(j["decode_wall_ms_tok"]) * max(max_new - 1, 1)
        factor = 1.0
        if cfg == "fp32/0":
            factor = {512: 2.0, 2048: 3.0, 4096: 4.0}[ctx]
        elif cfg == "fp16/0":
            factor = {512: 1.2, 2048: 1.8, 4096: 2.5}[ctx]
        load = float(j.get("load_ms", 3000)) / 1000.0 + 8.0  # load + runtime shader compile margin
        return ((pre + dec) * (1 + warmups) * factor) / 1000.0 + load

    # ---------------- Priority #2 reserve estimate --------------------------------
    def est_p2_s():
        tot = 0.0
        for name, _ in models:
            for ctx in CTXS:
                e = est_run_s(name, ctx, "fp16/auto", args.gen_tokens, warmups=1)
                tot += e * (1 + 1 + args.pairs)  # logit run + warmup + pairs
                tot += 0.5 * e * (1 + args.pairs)  # mlx runs (unknown; assume half)
                tot += 20.0
        return tot + 120.0

    # ---------------- Priority #1 ablation -----------------------------------------
    log("\n===== PRIORITY #1 ABLATION: fp32/split0 vs fp16/split0 vs fp16/split-auto (single runs) =====")
    reserve_p2 = est_p2_s()
    log(f"BUDGET|elapsed_s={budget.elapsed():.0f}|left_s={budget.left():.0f}|reserved_for_priority2_s={reserve_p2:.0f}")
    abl_plan = []
    for name, ckpt in models:
        for ctx in [512, 2048]:
            for cfg in ["fp32/0", "fp16/0", "fp16/auto"]:
                abl_plan.append((name, ckpt, ctx, cfg, 32))
    for name, ckpt in models:
        for cfg in ["fp16/auto", "fp16/0", "fp32/0"]:
            abl_plan.append((name, ckpt, 4096, cfg, 16))
    for name, ckpt, ctx, cfg, max_new in abl_plan:
        kv, split = cfg.split("/")
        est = est_run_s(name, ctx, cfg, max_new)
        avail = budget.left() - reserve_p2
        if est > avail or est > 900:
            why = "budget" if est > avail else "per-run cap 900s"
            log(f"P1_ABLATION|model={name}|ctx={ctx}|cfg={cfg}|max_new={max_new}|status=SKIPPED_{why}|est_s={est:.0f}|avail_after_p2_reserve_s={avail:.0f}")
            summary["ablation"].append({"model": name, "ctx": ctx, "cfg": cfg, "max_new": max_new, "status": f"SKIPPED_{why}", "est_s": est})
            continue
        pr = prompts[name][ctx]
        r = run_engine(args, ckpt, pr["file"], ctx, kv, split, max_new, timeout=int(min(1200, max(120, est * 3))))
        ok, pinfo = check_prompt(r["json"], ctx, pr["hash"])
        j = r["json"] or {}
        row = {"model": name, "ctx": ctx, "cfg": cfg, "max_new": max_new, "rc": r["rc"], "prompt_ok": ok, **{k: j.get(k) for k in
               ["kv_dtype", "split_kv", "split_kv_eff", "kv_bytes", "prefill_mode", "prefill_wall_ms", "prefill_wall_tok_s", "prefill_gpu_tok_s",
                "decode_steps", "decode_wall_ms_tok", "decode_wall_tok_s", "decode_gpu_tok_s", "prompt_ids_hash", "prompt_source"]}}
        row["status"] = "OK" if r["rc"] == 0 and ok else "ERROR"
        summary["ablation"].append(row)
        log(f"P1_ABLATION|model={name}|ctx={ctx}|cfg={cfg}|max_new={max_new}|status={row['status']}|rc={r['rc']}|prompt_ok={ok}|{pinfo}|kv_dtype={j.get('kv_dtype')}|split_kv={j.get('split_kv')}|split_kv_eff={j.get('split_kv_eff')}|kv_bytes={j.get('kv_bytes')}"
            f"|prefill_mode={j.get('prefill_mode')}|prefill_wall_ms={j.get('prefill_wall_ms')}|prefill_wall_tok_s={j.get('prefill_wall_tok_s')}|prefill_gpu_tok_s={j.get('prefill_gpu_tok_s')}"
            f"|decode_steps={j.get('decode_steps')}|decode_wall_ms_tok={j.get('decode_wall_ms_tok')}|decode_wall_tok_s={j.get('decode_wall_tok_s')}|decode_gpu_tok_s={j.get('decode_gpu_tok_s')}|proc_wall_s={r['proc_wall_s']:.1f}|provenance={PROV}")
        if r["rc"] != 0:
            log(r["stdout"][-1500:], r["stderr"][-1500:])

    # ---------------- F_NOCACHE A/B -------------------------------------------------
    log("\n===== PRIORITY #1 F_NOCACHE A/B (Qwen2.5-0.5B-Instruct-4bit, max_new=4, 3 alternating reps) =====")
    name, ckpt = models[0]
    pr = prompts[name][512]
    for rep in range(3):
        order = [False, True] if rep % 2 == 0 else [True, False]
        for nc in order:
            r = run_engine(args, ckpt, pr["file"], 512, "fp16", "auto", 4, nocache=nc, timeout=600)
            j = r["json"] or {}
            ok, pinfo = check_prompt(j, 512, pr["hash"])
            row = {"rep": rep, "no_cache": nc, "rc": r["rc"], "prompt_ok": ok, "first_tok": j.get("first_tok"), "gen": r["gen"],
                   **{k: j.get(k) for k in ["load_ms", "peak_rss_bytes", "cached_reads", "cached_bytes", "nocache_reads", "nocache_bytes", "no_cache_min_bytes"]}}
            summary["fnocache"].append(row)
            log(f"F_NOCACHE|rep={rep}|no_cache={nc}|rc={r['rc']}|prompt_ok={ok}|load_ms={j.get('load_ms')}|peak_rss_bytes={j.get('peak_rss_bytes')}"
                f"|cached_reads={j.get('cached_reads')}|cached_bytes={j.get('cached_bytes')}|nocache_reads={j.get('nocache_reads')}|nocache_bytes={j.get('nocache_bytes')}"
                f"|no_cache_min_bytes={j.get('no_cache_min_bytes')}|first_tok={j.get('first_tok')}|gen_ids={','.join(map(str, r['gen']))}|provenance={PROV}")

    # ---------------- Priority #2 ---------------------------------------------------
    for name, ckpt in models:
        log(f"\n===== PRIORITY #2 MODEL {name} =====")
        tok = prompts[name]["tok"]
        model_def, _ = mlx_load(ckpt)

        # short-prompt 50-token greedy parity (engine fp16/auto vs mlx-lm default)
        for label, pids in [("prompt1", prompts[name]["p1"]), ("prompt2", prompts[name]["p2"])]:
            pf = os.path.join(prompt_dir, f"{name}_{label}.txt")
            with open(pf, "w") as fh:
                fh.write(",".join(map(str, pids)))
            mlx_ids = mlx_greedy_short(model_def, mx, pids, 50)
            r = run_engine(args, ckpt, pf, len(pids), "fp16", "auto", 50, timeout=600)
            ok, pinfo = check_prompt(r["json"], len(pids), fnv1a64_hex(pids))
            m = sum(1 for a, b in zip(r["gen"], mlx_ids) if a == b)
            fd = next((i for i, (a, b) in enumerate(zip(r["gen"], mlx_ids)) if a != b), None)
            summary["short_parity"].append({"model": name, "prompt": label, "matches": m, "engine_n": len(r["gen"]), "mlx_n": len(mlx_ids), "first_div": fd, "prompt_ok": ok})
            log(f"P2_SHORT_PARITY|model={name}|prompt={label}|engine=fp16/auto|mlx=default_dtype|match={m}/{min(len(r['gen']), len(mlx_ids))}|first_div={fd}|prompt_ok={ok}|{pinfo}")

        # Rule 2: logits vs mlx-lm float32 at each ctx (engine run fresh process)
        model_f32, _ = mlx_load(ckpt)
        n_cast = cast_model_f32(model_f32, mx)
        log(f"MLX_F32_CAST|model={name}|floating_params_cast_to_float32={n_cast}")
        engine_logits = {}
        with tempfile.TemporaryDirectory() as td:
            for ctx in CTXS:
                pr = prompts[name][ctx]
                dump = os.path.join(td, f"eng_{ctx}.bin")
                r = run_engine(args, ckpt, pr["file"], ctx, "fp16", "auto", 1, dump=dump, timeout=1800)
                ok, pinfo = check_prompt(r["json"], ctx, pr["hash"])
                j = r["json"] or {}
                if r["rc"] != 0 or not os.path.exists(dump):
                    log(f"P2_LOGIT|model={name}|ctx={ctx}|status=ENGINE_ERROR|rc={r['rc']}")
                    log(r["stdout"][-1500:], r["stderr"][-1500:])
                    summary["logit_parity"].append({"model": name, "ctx": ctx, "status": "ENGINE_ERROR", "rc": r["rc"]})
                    continue
                eng = np.fromfile(dump, dtype=np.float32)
                ref, dt, kvdt = mlx_f32_step0(model_f32, mx, pr["ids"])
                rel, mxa, t_e, t_m = pair_stats(eng, ref)
                finite = bool(np.all(np.isfinite(eng)))
                status = "PASS" if (rel <= LIMIT and finite) else "MISS"
                row = {"model": name, "ctx": ctx, "rel_l2": rel, "max_abs": mxa, "engine_top1": t_e, "mlx_f32_top1": t_m,
                       "top1_match": t_e == t_m, "status": status, "prompt_ok": ok, "prompt_ids_hash": j.get("prompt_ids_hash"),
                       "expected_hash": pr["hash"], "prompt_source": j.get("prompt_source"), "engine_kv_dtype": j.get("kv_dtype"),
                       "engine_split_kv": j.get("split_kv"), "mlx_logits_dtype": dt, "mlx_f32_kv_dtype": kvdt, "finite": finite, "vocab": int(eng.size)}
                summary["logit_parity"].append(row)
                log(f"P2_LOGIT|model={name}|ctx={ctx}|engine=kv_dtype:{j.get('kv_dtype')},split_kv:{j.get('split_kv')}|ref=mlx-lm_float32(logits_dtype={dt},kv={kvdt})"
                    f"|vocab={eng.size}|rel_l2={rel:.6e}|max_abs={mxa:.6e}|engine_top1={t_e}|mlx_f32_top1={t_m}|top1_match={t_e == t_m}|limit=0.005|status={status}"
                    f"|prompt_ok={ok}|{pinfo}|provenance={PROV}")
        del model_f32

        # default mlx KV dtype
        probe_mlx = mlx_prefill_decode(model_def, mx, prompts[name][512]["ids"], 2)
        mlx_kv = probe_mlx["kv_dtype"]
        log(f"MLX_DEFAULT_KV|model={name}|mlx_lm_default_kv_cache_dtype={mlx_kv}")

        # Rule 3: alternating warm runs
        for ctx in CTXS:
            pr = prompts[name][ctx]
            gen_tokens = args.gen_tokens
            est_e = est_run_s(name, ctx, "fp16/auto", gen_tokens, warmups=1)
            pairs = args.pairs
            # warm-up both engines once
            rw = run_engine(args, ckpt, pr["file"], ctx, "fp16", "auto", gen_tokens, warmup=1, timeout=2400)
            mlx_prefill_decode(model_def, mx, pr["ids"], gen_tokens)
            okw, _ = check_prompt(rw["json"], ctx, pr["hash"])
            log(f"P2_WARMUP|model={name}|ctx={ctx}|engine_rc={rw['rc']}|engine_prompt_ok={okw}|gen_tokens={gen_tokens}|proc_wall_s={rw['proc_wall_s']:.1f}")
            eng_rows, mlx_rows, orders = [], [], []
            for p in range(pairs):
                engine_first = (p % 2 == 0)
                orders.append("engine->mlx" if engine_first else "mlx->engine")

                def do_engine():
                    return run_engine(args, ckpt, pr["file"], ctx, "fp16", "auto", gen_tokens, warmup=1, timeout=2400)

                def do_mlx():
                    return mlx_prefill_decode(model_def, mx, pr["ids"], gen_tokens)

                if engine_first:
                    er = do_engine(); mr = do_mlx()
                else:
                    mr = do_mlx(); er = do_engine()
                ok, pinfo = check_prompt(er["json"], ctx, pr["hash"])
                j = er["json"] or {}
                e_row = {"rc": er["rc"], "prompt_ok": ok, "prefill_wall_tok_s": j.get("prefill_wall_tok_s"), "prefill_gpu_tok_s": j.get("prefill_gpu_tok_s"),
                         "decode_wall_tok_s": j.get("decode_wall_tok_s"), "decode_gpu_tok_s": j.get("decode_gpu_tok_s"),
                         "decode_steps": j.get("decode_steps"), "kv_dtype": j.get("kv_dtype"), "split_kv": j.get("split_kv"),
                         "split_kv_eff": j.get("split_kv_eff"), "gen": er["gen"], "prompt_ids_hash": j.get("prompt_ids_hash")}
                m_row = {"prefill_tok_s": mr["prefill_tok_s"], "decode_tok_s": mr["decode_tok_s"], "decode_steps": mr["decode_steps"],
                         "kv_dtype": mr["kv_dtype"], "gen": mr["gen"], "prompt_ids_hash": fnv1a64_hex(pr["ids"])}
                eng_rows.append(e_row); mlx_rows.append(m_row)
                gm = sum(1 for a, b in zip(er["gen"], mr["gen"]) if a == b)
                log(f"P2_PAIR|model={name}|ctx={ctx}|pair={p}|order={orders[-1]}|engine_rc={er['rc']}|engine_prompt_ok={ok}|{pinfo}"
                    f"|engine_prefill_wall_tok_s={fmt(e_row['prefill_wall_tok_s'])}|engine_prefill_gpu_tok_s={fmt(e_row['prefill_gpu_tok_s'])}"
                    f"|engine_decode_wall_tok_s={fmt(e_row['decode_wall_tok_s'])}|engine_decode_gpu_tok_s={fmt(e_row['decode_gpu_tok_s'])}|engine_decode_steps={e_row['decode_steps']}"
                    f"|mlx_prefill_tok_s={fmt(m_row['prefill_tok_s'])}|mlx_decode_tok_s={fmt(m_row['decode_tok_s'])}|mlx_decode_steps={m_row['decode_steps']}"
                    f"|greedy_match_engine_vs_mlx_default={gm}/{min(len(er['gen']), len(mr['gen']))}|engine_proc_wall_s={er['proc_wall_s']:.1f}")
            res = {"model": name, "ctx": ctx, "pairs": pairs, "orders": orders, "gen_tokens": gen_tokens,
                   "prompt_ids_hash": pr["hash"], "mlx_prompt_ids_hash": fnv1a64_hex(pr["ids"]),
                   "engine_kv": "FP16 split_kv=auto", "mlx_kv_dtype": mlx_kv,
                   "engine_prefill_mode": "sequential_token_by_token", "mlx_prefill_mode": "batched (prefill_step_size=2048)",
                   "engine": eng_rows, "mlx": mlx_rows}
            for key, src, k in [("engine_prefill_wall", eng_rows, "prefill_wall_tok_s"), ("engine_prefill_gpu", eng_rows, "prefill_gpu_tok_s"),
                                ("engine_decode_wall", eng_rows, "decode_wall_tok_s"), ("engine_decode_gpu", eng_rows, "decode_gpu_tok_s"),
                                ("mlx_prefill", mlx_rows, "prefill_tok_s"), ("mlx_decode", mlx_rows, "decode_tok_s")]:
                md_, lo, hi = med_range([x[k] for x in src])
                res[key] = {"median": md_, "min": lo, "max": hi}
            summary["h2h"].append(res)
            hashes_ok = all(x["prompt_ok"] for x in eng_rows) and res["mlx_prompt_ids_hash"] == pr["hash"]
            log(f"P2_H2H_SUMMARY|model={name}|ctx={ctx}|pairs={pairs}|orders={','.join(orders)}|prompt_ids_hash={pr['hash']}|mlx_prompt_ids_hash={res['mlx_prompt_ids_hash']}|all_prompt_checks_ok={hashes_ok}"
                f"|engine_kv_dtype=FP16|engine_split_kv=auto|mlx_kv_dtype={mlx_kv}|engine_prefill_mode=sequential_token_by_token|mlx_prefill_mode=batched")
            for label, key in [("PREFILL engine wall", "engine_prefill_wall"), ("PREFILL engine gpu", "engine_prefill_gpu"), ("PREFILL mlx-lm", "mlx_prefill"),
                               ("DECODE engine wall", "engine_decode_wall"), ("DECODE engine gpu", "engine_decode_gpu"), ("DECODE mlx-lm", "mlx_decode")]:
                d = res[key]
                log(f"P2_H2H_STAT|model={name}|ctx={ctx}|{label}|median_tok_s={fmt(d['median'])}|min_tok_s={fmt(d['min'])}|max_tok_s={fmt(d['max'])}|n={pairs}|provenance={PROV}")
            for phase, ek, mk in [("PREFILL", "engine_prefill_wall", "mlx_prefill"), ("DECODE", "engine_decode_wall", "mlx_decode")]:
                em, mm = res[ek], res[mk]
                if em["median"] and mm["median"]:
                    ratio = em["median"] / mm["median"]
                    overlap = not (em["max"] < mm["min"] or mm["max"] < em["min"])
                    log(f"P2_H2H_RATIO|model={name}|ctx={ctx}|phase={phase}|engine_wall_median/mlx_median={ratio:.3f}|ranges_overlap={overlap}|note={'overlapping ranges: treat as tie unless repeated' if overlap else 'ranges do not overlap'}|provenance={PROV}")
        del model_def

    # ---------------- final tables ---------------------------------------------------
    log("\n===== FINAL TABLE: Priority #2 logit parity vs mlx-lm float32 =====")
    log("model | ctx | rel_l2 | max_abs | top1 engine/mlx_f32 | top1_match | status | prompt_ids_hash | prompt_source | prompt_ok")
    for r in summary["logit_parity"]:
        if "rel_l2" in r:
            log(f"{r['model']} | {r['ctx']} | {r['rel_l2']:.6e} | {r['max_abs']:.6e} | {r['engine_top1']}/{r['mlx_f32_top1']} | {r['top1_match']} | {r['status']} | {r['prompt_ids_hash']} | {r['prompt_source']} | {r['prompt_ok']}")
        else:
            log(f"{r['model']} | {r['ctx']} | {r['status']}")
    log("\n===== FINAL TABLE: Priority #2 head-to-head (median [min-max] tok/s) =====")
    log("model | ctx | phase | engine wall median [min-max] | engine gpu median [min-max] | mlx-lm median [min-max] | engine KV | mlx KV | engine prefill_mode | mlx prefill_mode | pairs")
    for r in summary["h2h"]:
        for phase, ew, eg, mk in [("prefill", "engine_prefill_wall", "engine_prefill_gpu", "mlx_prefill"), ("decode", "engine_decode_wall", "engine_decode_gpu", "mlx_decode")]:
            a, b, c = r[ew], r[eg], r[mk]
            log(f"{r['model']} | {r['ctx']} | {phase} | {fmt(a['median'])} [{fmt(a['min'])}-{fmt(a['max'])}] | {fmt(b['median'])} [{fmt(b['min'])}-{fmt(b['max'])}] | {fmt(c['median'])} [{fmt(c['min'])}-{fmt(c['max'])}] | {r['engine_kv']} | {r['mlx_kv_dtype']} | {r['engine_prefill_mode']} | {r['mlx_prefill_mode']} | {r['pairs']}")
    summary["elapsed_s"] = budget.elapsed()
    with open(os.path.join(args.out_dir, "summary_ctx_h2h.json"), "w") as fh:
        json.dump(summary, fh, indent=2, default=str)
    log(f"\n[DONE] harness elapsed {budget.elapsed():.0f} s | provenance={PROV}")


if __name__ == "__main__":
    main()
