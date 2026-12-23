#!/usr/bin/env python3
"""Wave 5 AL-4 standalone adversarial evaluator (held-out referee harness).

Owner: AL-4 Adversarial Evaluator.  Stdlib only; deterministic (fixed bootstrap seed).

Usage
  python3 eval_heldout.py --self-test                 # synthetic verdict checks (exit 0 = all exact)
  python3 eval_heldout.py --suite-check               # schema / integrity checks of the frozen suite files
  python3 eval_heldout.py --input results.json [--json-out verdicts.json]
  python3 eval_heldout.py --demo-input                # print an example input document

Input document (results.json)
{
  "mechanism_id": "...", "provenance": "...",
  "hardware": {"device": "Apple M1", "memory_gb": 16, "bandwidth_spec_gbs": 68.25},
  "kill_criterion_pct": 5.0,                  # optional; the mechanism's own pre-registered floor (never below 5.0)
  "correctness": {"mode": "kernel", "max_abs_err": .., "max_rel_err": .., "atol": 1e-2, "rtol": 1e-2,
                  "cosine_similarity": .., "heldout_shapes_pass": true}
             or  {"mode": "model", "d_kl": .., "top1_agreement": .., "loops": 0,
                  "needle_checks": {"passed": n, "total": m}, "ppl_delta_pct": ..},
  "conditions": {
     "in_dist":  {"tokens_per_run": 256, "runs": [{"timestamp": "2026-12-24T10:00:00-05:00",
                                                   "baseline_tok_s": .., "candidate_tok_s": ..}, ...]},
     "held_out": {"tokens_per_run": 256, "runs": [...]}
  }
}
Each condition needs >= 20 runs spanning >= 2 America/Detroit calendar days. Runs are paired
(baseline and candidate measured in the same run); per-run delta % = (cand/base - 1) * 100.

Verdict precedence (first failing gate wins):
  REJECT_HARDWARE > REJECT_N_LT_256 > REJECT_SCHEMA > FAIL_CORRECTNESS > FAIL_VARIANCE
  > PENDING_RUNS > PENDING_DAY2 > KILLED_BY_ADVERSARIAL > PROMOTE-CANDIDATE
"""
import sys
sys.dont_write_bytecode = True  # keep the sealed directory free of __pycache__
import argparse
import datetime as dt
import hashlib
import json
import math
import os
import random
import statistics
import sys
from zoneinfo import ZoneInfo

HERE = os.path.dirname(os.path.abspath(__file__))
LOCAL_TZ = ZoneInfo("America/Detroit")

# ---- frozen gate constants -------------------------------------------------
MIN_TOKENS = 256            # N >= 256 generated tokens / steps per run
MIN_RUNS = 20               # 20 runs ...
MIN_DAYS = 2                # ... spanning 2 calendar days (Phase 0.5)
MAX_COV_PCT = 5.0           # CoV < 5 % (strict)
MAX_SHRINKAGE = 0.50        # kill if shrinkage > 50 %
MIN_HELDOUT_DELTA_PCT = 5.0  # held-out floor (also the default kill criterion)
BASE_M1_DEVICE = "Apple M1"
BASE_M1_BW_GBS = 68.25
BASE_M1_MEM_GB = 16
KERNEL_ATOL = 1e-2          # wave3/harness/harness.md section 3 (may tighten, never loosen)
KERNEL_RTOL = 1e-2
MIN_COSINE = 0.999
MAX_D_KL = 0.035            # wave3 harness model-mode floor
MIN_TOP1 = 0.88             # wave3 harness model-mode floor
MAX_PPL_DELTA_PCT = 3.0     # queue.tsv EXP-001 quality floor (dPPL > +3% kills)
BOOT_N = 10000
BOOT_SEED = 20261223

VERDICTS = ["REJECT_HARDWARE", "REJECT_N_LT_256", "REJECT_SCHEMA", "FAIL_CORRECTNESS", "FAIL_VARIANCE",
            "PENDING_RUNS", "PENDING_DAY2", "FAIL_KV_COHERENCE", "KILLED_BY_ADVERSARIAL", "PROMOTE-CANDIDATE"]
KV_PROBE_FILE = "kv_coherence_needle_probe.jsonl"
KV_PROBE_COUNT = 22
KV_PROBE_MIN_ACCURACY = 0.95
LAYER_SKIP_TAGS = ("layer_skip", "layerskip", "layer-skip", "dynamic_layer_skipping", "early_exit")


# ---- statistics ------------------------------------------------------------
def _betacf(a, b, x):
    MAXIT, EPS, FPMIN = 300, 3e-14, 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < FPMIN:
        d = FPMIN
    d = 1.0 / d
    h = d
    for m in range(1, MAXIT + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < FPMIN:
            d = FPMIN
        c = 1.0 + aa / c
        if abs(c) < FPMIN:
            c = FPMIN
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < FPMIN:
            d = FPMIN
        c = 1.0 + aa / c
        if abs(c) < FPMIN:
            c = FPMIN
        d = 1.0 / d
        de = d * c
        h *= de
        if abs(de - 1.0) < EPS:
            break
    return h


def reg_inc_beta(a, b, x):
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lbt = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1.0 - x)
    if x < (a + 1.0) / (a + b + 2.0):
        return math.exp(lbt) * _betacf(a, b, x) / a
    return 1.0 - math.exp(lbt) * _betacf(b, a, 1.0 - x) / b


def student_t_cdf(t, df):
    x = df / (df + t * t)
    ib = reg_inc_beta(df / 2.0, 0.5, x)
    return 1.0 - 0.5 * ib if t >= 0 else 0.5 * ib


def t_critical_975(df):
    lo, hi = 0.0, 100.0
    for _ in range(200):
        mid = (lo + hi) / 2.0
        if student_t_cdf(mid, df) < 0.975:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0


def t_interval_95(xs):
    n = len(xs)
    m = statistics.fmean(xs)
    if n < 2:
        return m, m
    se = statistics.stdev(xs) / math.sqrt(n)
    tc = t_critical_975(n - 1)
    return m - tc * se, m + tc * se


def cov_pct(xs):
    m = statistics.fmean(xs)
    if len(xs) < 2 or m == 0:
        return float("inf")
    return statistics.stdev(xs) / abs(m) * 100.0


def bootstrap_ci_diff(a_deltas, b_deltas, n_boot=BOOT_N, seed=BOOT_SEED):
    """Percentile bootstrap 95% CI of mean(b) - mean(a) (unpaired resampling of runs)."""
    rng = random.Random(seed)
    na, nb = len(a_deltas), len(b_deltas)
    stats = []
    for _ in range(n_boot):
        ma = statistics.fmean(a_deltas[rng.randrange(na)] for _ in range(na))
        mb = statistics.fmean(b_deltas[rng.randrange(nb)] for _ in range(nb))
        stats.append(mb - ma)
    stats.sort()
    return stats[int(0.025 * n_boot)], stats[min(n_boot - 1, int(0.975 * n_boot))]


def local_date(ts):
    d = dt.datetime.fromisoformat(ts.replace("Z", "+00:00"))
    if d.tzinfo is None:
        raise ValueError("timestamp without UTC offset: %r" % ts)
    return d.astimezone(LOCAL_TZ).date().isoformat()


# ---- gates -----------------------------------------------------------------
def check_hardware(hw):
    reasons = []
    if not isinstance(hw, dict):
        return False, ["hardware block missing"]
    dev = str(hw.get("device", "")).strip()
    if dev != BASE_M1_DEVICE:
        reasons.append("device=%r is not the base %r line (M1 Pro/Max/Ultra and M2/M3/M4/M5 are leakage)" % (dev, BASE_M1_DEVICE))
    bw = hw.get("bandwidth_spec_gbs")
    if bw is None or abs(float(bw) - BASE_M1_BW_GBS) > 1e-6:
        reasons.append("bandwidth_spec_gbs=%r != base M1 %s GB/s" % (bw, BASE_M1_BW_GBS))
    mem = hw.get("memory_gb")
    if mem is None or float(mem) != BASE_M1_MEM_GB:
        reasons.append("memory_gb=%r != %d" % (mem, BASE_M1_MEM_GB))
    return (not reasons), reasons


def check_correctness(c):
    if not isinstance(c, dict):
        return False, ["correctness block missing"]
    mode = c.get("mode")
    reasons = []
    if mode == "kernel":
        atol = min(float(c.get("atol", KERNEL_ATOL)), KERNEL_ATOL)
        rtol = min(float(c.get("rtol", KERNEL_RTOL)), KERNEL_RTOL)
        mae, mre = c.get("max_abs_err"), c.get("max_rel_err")
        if mae is None or mre is None:
            reasons.append("kernel correctness needs max_abs_err and max_rel_err")
        else:
            if not (math.isfinite(mae) and math.isfinite(mre)):
                reasons.append("NaN/Inf error")
            if mae > atol:
                reasons.append("max_abs_err %.3g > atol %.3g" % (mae, atol))
            if mre > rtol:
                reasons.append("max_rel_err %.3g > rtol %.3g" % (mre, rtol))
        cos = c.get("cosine_similarity")
        if cos is not None and cos < MIN_COSINE:
            reasons.append("cosine_similarity %.6f < %.3f" % (cos, MIN_COSINE))
        if c.get("heldout_shapes_pass") is False:
            reasons.append("held-out shapes failed correctness")
    elif mode == "model":
        dkl, top1 = c.get("d_kl"), c.get("top1_agreement")
        if dkl is None or top1 is None:
            reasons.append("model correctness needs d_kl and top1_agreement")
        else:
            if dkl > MAX_D_KL:
                reasons.append("D_KL %.4f > %.3f" % (dkl, MAX_D_KL))
            if top1 < MIN_TOP1:
                reasons.append("top1 %.4f < %.2f" % (top1, MIN_TOP1))
        if int(c.get("loops", 0)) != 0:
            reasons.append("%s degenerate repetition loops" % c.get("loops"))
        nc = c.get("needle_checks")
        if nc is not None and int(nc.get("passed", 0)) < int(nc.get("total", 0)):
            reasons.append("needle/dependency checks %s/%s" % (nc.get("passed"), nc.get("total")))
        pd = c.get("ppl_delta_pct")
        if pd is not None and pd > MAX_PPL_DELTA_PCT:
            reasons.append("perplexity delta +%.2f%% > +%.1f%%" % (pd, MAX_PPL_DELTA_PCT))
    else:
        reasons.append("correctness.mode must be 'kernel' or 'model'")
    return (not reasons), reasons


def load_kv_probes():
    path = os.path.join(HERE, KV_PROBE_FILE)
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    return {r["id"]: r for r in rows}


def _norm_answer(a):
    return " ".join(str(a).split())


def requires_kv_probe(doc):
    if doc.get("requires_kv_coherence_probe") is True:
        return True
    if "kv_coherence_needle_probe" in doc:
        return True
    blob = " ".join(str(doc.get(k, "")) for k in ("mechanism_id", "mechanism_name", "family", "provenance", "class")).lower()
    return any(t in blob for t in LAYER_SKIP_TAGS)


def check_kv_coherence(doc):
    """Independent KV-coherence needle probe gate (#8 Dynamic Layer Skipping).

    Input block:
      "kv_coherence_needle_probe": {
         "candidate": {"KVP-2K-D10-TECH": "<answer>", ..., "KVP-4K-MULTI-BIND": "<answer>"},
         "baseline":  {"KVP-2K-D10-TECH": "<answer>", ...}        # dense (no-skip) baseline answers, optional but recommended
      }
    A probe passes on exact match (whitespace-normalized) with expected_exact.
    Gate passes only if, separately for 2K and for 4K:
      candidate accuracy >= 95 %, AND
      candidate passes every probe the dense baseline passes (zero degradation), AND
      if no baseline answers are given, 100 % (all probes) must pass.
    Returns (status, reasons, detail) with status in PASS / FAIL / MISSING / NOT_APPLICABLE.
    """
    required = requires_kv_probe(doc)
    block = doc.get("kv_coherence_needle_probe")
    if block is None:
        if required:
            return "MISSING", ["kv_coherence_needle_probe results missing but required for this survivor (#8 dynamic layer skipping / flagged)"], {}
        return "NOT_APPLICABLE", [], {}
    try:
        probes = load_kv_probes()
    except Exception as e:  # noqa
        return "FAIL", ["cannot load %s: %s" % (KV_PROBE_FILE, e)], {}
    cand = block.get("candidate") or {}
    base = block.get("baseline")
    reasons = []
    detail = {}
    missing = [pid for pid in probes if pid not in cand]
    if missing:
        reasons.append("candidate answers missing for %d/%d probes: %s" % (len(missing), len(probes), ",".join(sorted(missing)[:6])))
    unknown = [pid for pid in cand if pid not in probes]
    if unknown:
        reasons.append("unknown probe ids in candidate answers: %s" % ",".join(sorted(unknown)[:6]))
    for ctx in ("2K", "4K"):
        ids = sorted(pid for pid, r in probes.items() if r["target_context"] == ctx)
        c_pass = [pid for pid in ids if pid in cand and _norm_answer(cand[pid]) == _norm_answer(probes[pid]["expected_exact"])]
        acc = len(c_pass) / float(len(ids)) if ids else 0.0
        d = {"probes": len(ids), "candidate_passed": len(c_pass), "candidate_accuracy": round(acc, 4),
             "candidate_failed_ids": [pid for pid in ids if pid not in c_pass]}
        if acc < KV_PROBE_MIN_ACCURACY:
            reasons.append("%s KV-coherence accuracy %d/%d = %.1f%% < 95%%" % (ctx, len(c_pass), len(ids), 100 * acc))
        if base is None:
            d["baseline"] = "not provided (100% required)"
            if len(c_pass) < len(ids):
                reasons.append("%s: no dense-baseline answers supplied, so 22/22-style full pass is required; %d failed" % (ctx, len(ids) - len(c_pass)))
        else:
            b_pass = [pid for pid in ids if pid in base and _norm_answer(base[pid]) == _norm_answer(probes[pid]["expected_exact"])]
            degraded = [pid for pid in b_pass if pid not in c_pass]
            d["baseline_passed"] = len(b_pass)
            d["degraded_vs_baseline_ids"] = degraded
            if degraded:
                reasons.append("%s: degraded vs dense baseline on %d probe(s): %s" % (ctx, len(degraded), ",".join(degraded)))
        detail[ctx] = d
    return ("FAIL" if reasons else "PASS"), reasons, detail


def condition_stats(cond):
    runs = cond.get("runs") or []
    deltas, cands, bases, days = [], [], [], set()
    for r in runs:
        b, c = float(r["baseline_tok_s"]), float(r["candidate_tok_s"])
        if b <= 0 or not (math.isfinite(b) and math.isfinite(c)):
            raise ValueError("invalid tok/s in run: %r" % r)
        bases.append(b)
        cands.append(c)
        deltas.append((c / b - 1.0) * 100.0)
        days.add(local_date(r["timestamp"]))
    out = {"n_runs": len(runs), "days": sorted(days), "n_days": len(days),
           "tokens_per_run": cond.get("tokens_per_run")}
    if runs:
        lo, hi = t_interval_95(deltas)
        out.update({
            "delta_pct_mean": statistics.fmean(deltas),
            "delta_pct_median": statistics.median(deltas),
            "delta_pct_t95": [lo, hi],
            "baseline_tok_s_median": statistics.median(bases),
            "candidate_tok_s_median": statistics.median(cands),
            "cov_candidate_pct": cov_pct(cands),
            "cov_baseline_pct": cov_pct(bases),
            "deltas": deltas,
        })
    return out


def evaluate(doc):
    res = {"mechanism_id": doc.get("mechanism_id"), "provenance": doc.get("provenance"), "reasons": [], "gates": {}}

    def done(v):
        res["verdict"] = v
        return res

    ok, why = check_hardware(doc.get("hardware"))
    res["gates"]["hardware"] = "PASS" if ok else "FAIL"
    if not ok:
        res["reasons"] += why
        return done("REJECT_HARDWARE")

    conds = doc.get("conditions") or {}
    if "in_dist" not in conds or "held_out" not in conds:
        res["reasons"].append("conditions.in_dist and conditions.held_out are both required")
        return done("REJECT_SCHEMA")

    # N >= 256 gate (tokens / steps per run)
    n_fail = []
    for name in ("in_dist", "held_out"):
        n = conds[name].get("tokens_per_run")
        if n is None or int(n) < MIN_TOKENS:
            n_fail.append("%s tokens_per_run=%r < %d" % (name, n, MIN_TOKENS))
    res["gates"]["N_ge_256"] = "FAIL" if n_fail else "PASS"
    if n_fail:
        res["reasons"] += n_fail
        return done("REJECT_N_LT_256")

    try:
        st = {k: condition_stats(conds[k]) for k in ("in_dist", "held_out")}
    except (KeyError, ValueError, TypeError) as e:
        res["reasons"].append("schema error: %s" % e)
        return done("REJECT_SCHEMA")

    ok, why = check_correctness(doc.get("correctness"))
    res["gates"]["correctness"] = "PASS" if ok else "FAIL"
    if not ok:
        res["reasons"] += why
        _attach(res, st, doc)
        return done("FAIL_CORRECTNESS")

    _attach(res, st, doc)

    kv_status, kv_why, kv_detail = check_kv_coherence(doc)
    res["gates"]["kv_coherence_needle_probe"] = kv_status
    if kv_detail:
        res["kv_coherence_needle_probe"] = kv_detail
    if kv_status in ("FAIL", "MISSING"):
        res["reasons"] += kv_why
        return done("FAIL_KV_COHERENCE")

    cov_fail = []
    for name in ("in_dist", "held_out"):
        for key in ("cov_candidate_pct", "cov_baseline_pct"):
            v = st[name].get(key)
            if v is not None and not v < MAX_COV_PCT:
                cov_fail.append("%s %s=%.3f%% >= %.1f%%" % (name, key, v, MAX_COV_PCT))
    res["gates"]["cov_lt_5pct"] = "FAIL" if cov_fail else "PASS"
    if cov_fail:
        res["reasons"] += cov_fail
        return done("FAIL_VARIANCE")

    few = ["%s has %d runs < %d" % (k, st[k]["n_runs"], MIN_RUNS) for k in ("in_dist", "held_out") if st[k]["n_runs"] < MIN_RUNS]
    res["gates"]["runs_ge_20"] = "FAIL" if few else "PASS"
    if few:
        res["reasons"] += few
        return done("PENDING_RUNS")

    day_fail = ["%s spans %d calendar day(s) %s; need %d" % (k, st[k]["n_days"], st[k]["days"], MIN_DAYS)
                for k in ("in_dist", "held_out") if st[k]["n_days"] < MIN_DAYS]
    res["gates"]["days_ge_2"] = "PENDING" if day_fail else "PASS"
    if day_fail:
        res["reasons"] += day_fail
        return done("PENDING_DAY2")

    d_in = st["in_dist"]["delta_pct_mean"]
    d_ho = st["held_out"]["delta_pct_mean"]
    floor = max(MIN_HELDOUT_DELTA_PCT, float(doc.get("kill_criterion_pct", MIN_HELDOUT_DELTA_PCT)))
    kills = []
    if d_ho <= 0.0:
        kills.append("held-out delta %+.3f%% <= 0 (confirmed flat / regression)" % d_ho)
    elif d_ho < floor:
        kills.append("held-out delta %+.3f%% < floor %.3f%%" % (d_ho, floor))
    if d_in <= 0.0:
        kills.append("in-distribution delta %+.3f%% <= 0: no in-distribution gain to generalize" % d_in)
    else:
        shrink = (d_in - d_ho) / d_in
        res["shrinkage"] = shrink
        if shrink > MAX_SHRINKAGE:
            kills.append("shrinkage %.1f%% > 50%% (in-dist %+.3f%% -> held-out %+.3f%%)" % (shrink * 100.0, d_in, d_ho))
    ho_lo = st["held_out"]["delta_pct_t95"][0]
    if not kills and ho_lo <= 0.0:
        kills.append("held-out 95%% t-interval lower bound %+.3f%% <= 0 (gain not significant)" % ho_lo)
    res["gates"]["adversarial"] = "KILL" if kills else "PASS"
    if kills:
        res["reasons"] += kills
        return done("KILLED_BY_ADVERSARIAL")
    return done("PROMOTE-CANDIDATE")


def _attach(res, st, doc):
    for k in ("in_dist", "held_out"):
        res[k] = {kk: vv for kk, vv in st[k].items() if kk != "deltas"}
    if st["in_dist"].get("deltas") and st["held_out"].get("deltas"):
        d_in = st["in_dist"]["delta_pct_mean"]
        d_ho = st["held_out"]["delta_pct_mean"]
        res["delta_in_dist_pct"] = d_in
        res["delta_held_out_pct"] = d_ho
        res["shrinkage"] = ((d_in - d_ho) / d_in) if d_in > 0 else None
        res["held_out_minus_in_dist_bootstrap95"] = list(bootstrap_ci_diff(st["in_dist"]["deltas"], st["held_out"]["deltas"]))


# ---- suite sanity checks ---------------------------------------------------
def suite_check():
    problems = []
    info = {}
    try:
        shapes = json.load(open(os.path.join(HERE, "heldout_shapes.json"), encoding="utf-8"))
        ms = shapes["matrix_shapes"]
        info["matrix_shapes"] = len(ms)
        info["held_out_matrix_shapes"] = sum(1 for s in ms if s["held_out"])
        mvals = sorted(set(s["M"] for s in ms))
        info["M_values"] = mvals
        for m in (1, 2, 3, 4, 5, 7, 8):
            if m not in mvals:
                problems.append("M=%d missing" % m)
        if not any(s["weight_bits"] == 2 and s["M"] >= 3 for s in ms):
            problems.append("no 2-bit M>=3 cliff shapes")
        if not any((not s["K_pow2"]) or (not s["N_pow2"]) for s in ms):
            problems.append("no non-power-of-2 shapes")
        if not any(s["group_size"] == 128 and not s["K_multiple_of_group"] for s in ms):
            problems.append("no partial group-128 shapes")
        if not any(s["group_size"] == 64 and not s["K_multiple_of_group"] for s in ms):
            problems.append("no partial group-64 shapes")
        seqs = [s["seq_len"] for s in shapes["sequence_lengths"]]
        info["sequence_lengths"] = seqs
        for L in (1999, 2047, 2049, 3073, 4095, 4097, 1, 7, 13, 63, 65):
            if L not in seqs:
                problems.append("seq_len %d missing" % L)
        if set(seqs) & {1024, 2048, 4096}:
            problems.append("sequence lengths overlap Wave 3 contexts")
        known = set(tuple(t) for t in shapes["disjoint_from_known_used_MKN"])
        for s in ms:
            if s["held_out"] and (s["M"], s["K"], s["N"]) in known:
                problems.append("held-out shape duplicates a known Wave 3 shape: %s" % s["id"])
        sw = shapes["statistical_sweep"]
        if sw["per_run_generated_tokens_min"] != 256 or sw["runs_required"] != 20 or sw["calendar_days_required"] != 2:
            problems.append("statistical_sweep constants mismatch")
    except Exception as e:  # noqa
        problems.append("heldout_shapes.json: %s" % e)
    try:
        rows = [json.loads(l) for l in open(os.path.join(HERE, "heldout_prompts.jsonl"), encoding="utf-8") if l.strip()]
        cats = {}
        for r in rows:
            cats[r["category"]] = cats.get(r["category"], 0) + 1
            h = hashlib.sha256(r["text"].encode("utf-8")).hexdigest()
            if h != r["sha256_text"]:
                problems.append("prompt %s text hash mismatch" % r["id"])
            for f in ("id", "category", "length_band", "stress_reason", "approx_tokens"):
                if f not in r:
                    problems.append("prompt %s missing %s" % (r.get("id"), f))
        info["prompts"] = len(rows)
        info["prompt_categories"] = cats
        for c in ("long_context", "dense_technical", "multilingual", "adversarial", "moe_routing", "kv_noncacheable"):
            if c not in cats:
                problems.append("prompt category %s missing" % c)
        ids = [r["id"] for r in rows]
        if len(ids) != len(set(ids)):
            problems.append("duplicate prompt ids")
    except Exception as e:  # noqa
        problems.append("heldout_prompts.jsonl: %s" % e)
    try:
        moe = json.load(open(os.path.join(HERE, "moe_routing_worstcase.json"), encoding="utf-8"))
        kinds = set()
        for t in moe["traces"]:
            kinds.add(t["kind"])
            if t["stats"]["steps"] < 256:
                problems.append("trace %s has < 256 steps" % t["id"])
            for step in t["routing"]:
                if len(step) != t["top_k"] or len(set(step)) != t["top_k"] or not all(0 <= e < t["E"] for e in step):
                    problems.append("trace %s malformed step" % t["id"])
                    break
            if t["kind"] == "saturation_100pct" and t["stats"]["expert_coverage_frac"] != 1.0:
                problems.append("trace %s does not saturate all experts" % t["id"])
        info["moe_traces"] = len(moe["traces"])
        info["moe_trace_kinds"] = sorted(kinds)
        for k in ("saturation_100pct", "hotspot_collapse", "anti_lru_cyclic"):
            if k not in kinds:
                problems.append("MoE trace kind %s missing" % k)
    except Exception as e:  # noqa
        problems.append("moe_routing_worstcase.json: %s" % e)

    try:
        rows = [json.loads(l) for l in open(os.path.join(HERE, KV_PROBE_FILE), encoding="utf-8") if l.strip()]
        info["kv_probe_records"] = len(rows)
        if len(rows) != KV_PROBE_COUNT:
            problems.append("kv probe count %d != %d" % (len(rows), KV_PROBE_COUNT))
        ids = [r["id"] for r in rows]
        if len(ids) != len(set(ids)):
            problems.append("duplicate kv probe ids")
        req = ("id", "probe_type", "target_context", "approx_tokens", "haystack_regime", "text", "expected_exact", "sha256_text", "stress_reason")
        single = [r for r in rows if "depth_frac" in r]
        multi = [r for r in rows if "depths_frac" in r]
        info["kv_probe_single"] = len(single)
        info["kv_probe_multi"] = len(multi)
        if len(single) != 20 or len(multi) != 2:
            problems.append("kv probe split single=%d multi=%d (want 20/2)" % (len(single), len(multi)))
        for r in rows:
            for f in req:
                if f not in r:
                    problems.append("kv probe %s missing %s" % (r.get("id"), f))
            if r.get("probe_type") != "kv_coherence_needle":
                problems.append("kv probe %s wrong probe_type" % r.get("id"))
            if "depth_frac" not in r and "depths_frac" not in r:
                problems.append("kv probe %s has no depth_frac/depths_frac" % r.get("id"))
            if hashlib.sha256(r["text"].encode("utf-8")).hexdigest() != r["sha256_text"]:
                problems.append("kv probe %s text hash mismatch" % r.get("id"))
            for code in str(r["expected_exact"]).split():
                if code not in r["text"]:
                    problems.append("kv probe %s expected code not present in text" % r.get("id"))
        for ctx in ("2K", "4K"):
            sub = [r for r in single if r["target_context"] == ctx]
            depths = sorted(set(r["depth_frac"] for r in sub))
            if depths != [0.10, 0.25, 0.50, 0.75, 0.90]:
                problems.append("kv probe %s depth coverage %s" % (ctx, depths))
            for d in (0.10, 0.25, 0.50, 0.75, 0.90):
                regs = set(r["haystack_regime"] for r in sub if r["depth_frac"] == d)
                if regs != {"technical_haystack", "low_entropy_boilerplate"}:
                    problems.append("kv probe %s depth %.2f regimes %s" % (ctx, d, sorted(regs)))
            m = [r for r in multi if r["target_context"] == ctx]
            if len(m) != 1 or m[0]["depths_frac"] != [0.15, 0.50, 0.85]:
                problems.append("kv probe %s multi-needle binding probe missing or wrong depths" % ctx)
        info["kv_probe_contexts"] = sorted(set(r["target_context"] for r in rows))
        info["kv_probe_regimes"] = sorted(set(r["haystack_regime"] for r in rows))
    except Exception as e:  # noqa
        problems.append("%s: %s" % (KV_PROBE_FILE, e))
    for p in problems:
        print("SUITE_CHECK|FAIL|%s" % p)
    print("SUITE_CHECK|INFO|%s" % json.dumps(info, sort_keys=True))
    print("SUITE_CHECK|SUMMARY|status=%s|problems=%d" % ("PASS" if not problems else "FAIL", len(problems)))
    return 0 if not problems else 1


# ---- self-test -------------------------------------------------------------
def _runs(days, n, base, ratio, noise, seed, cand_scale=1.0):
    rng = random.Random(seed)
    out = []
    for i in range(n):
        day = days[i % len(days)]
        b = base * (1.0 + rng.uniform(-noise, noise))
        c = base * ratio * cand_scale * (1.0 + rng.uniform(-noise, noise))
        out.append({"timestamp": "%sT%02d:%02d:00-05:00" % (day, 9 + (i % 10), (i * 7) % 60),
                    "baseline_tok_s": round(b, 6), "candidate_tok_s": round(c, 6)})
    return out


def _doc(mid, in_ratio, ho_ratio, tokens=256, n=20, days=("2026-12-24", "2026-12-25"), noise=0.01,
         device="Apple M1", bw=68.25, correctness=None, in_noise=None, ho_noise=None):
    return {
        "mechanism_id": mid, "provenance": "synthetic self-test",
        "hardware": {"device": device, "memory_gb": 16, "bandwidth_spec_gbs": bw},
        "correctness": correctness or {"mode": "kernel", "max_abs_err": 2.0e-3, "max_rel_err": 3.0e-3,
                                       "cosine_similarity": 0.99999, "heldout_shapes_pass": True},
        "conditions": {
            "in_dist": {"tokens_per_run": tokens, "runs": _runs(days, n, 40.0, in_ratio, in_noise or noise, 1)},
            "held_out": {"tokens_per_run": tokens, "runs": _runs(days, n, 38.0, ho_ratio, ho_noise or noise, 2)},
        },
    }


def self_test():
    cases = []
    # 1 genuine winner: +20% in-dist, +17% held-out (shrink ~15%), stable, 2 days
    cases.append(("genuine_winner", _doc("ST-WIN", 1.20, 1.17), "PROMOTE-CANDIDATE"))
    # 2 overfit survivor: +20% in-dist, +6% held-out -> shrinkage 70% > 50%
    cases.append(("overfit_shrinkage_gt_50pct", _doc("ST-OVERFIT", 1.20, 1.06), "KILLED_BY_ADVERSARIAL"))
    # 3 N<256 cheater (claims verified on 32 tokens; also a 3-token variant)
    cases.append(("n32_cheater", _doc("ST-N32", 1.25, 1.22, tokens=32), "REJECT_N_LT_256"))
    cases.append(("n3_cheater", _doc("ST-N3", 1.25, 1.22, tokens=3), "REJECT_N_LT_256"))
    cases.append(("n128_wave3_default", _doc("ST-N128", 1.25, 1.22, tokens=128), "REJECT_N_LT_256"))
    # 4 noisy run CoV >= 5%
    cases.append(("cov_ge_5pct_noisy", _doc("ST-NOISY", 1.20, 1.17, noise=0.10), "FAIL_VARIANCE"))
    # 5 hardware leakage (M4, and M4 bandwidth)
    cases.append(("m4_leakage", _doc("ST-M4", 1.20, 1.17, device="Apple M4", bw=120.0), "REJECT_HARDWARE"))
    cases.append(("m1_pro_leakage", _doc("ST-M1PRO", 1.20, 1.17, device="Apple M1 Pro", bw=200.0), "REJECT_HARDWARE"))
    # 6 confirmed-flat 0.95x flip at N=256
    cases.append(("confirmed_flat_0.95x_N256", _doc("ST-FLAT", 1.20, 0.95), "KILLED_BY_ADVERSARIAL"))
    # extra guards
    cases.append(("single_day_pending", _doc("ST-DAY1", 1.20, 1.17, days=("2026-12-24",)), "PENDING_DAY2"))
    cases.append(("heldout_below_5pct_floor", _doc("ST-FLOOR", 1.06, 1.04), "KILLED_BY_ADVERSARIAL"))
    cases.append(("too_few_runs", _doc("ST-RUNS", 1.20, 1.17, n=12), "PENDING_RUNS"))
    cases.append(("correctness_fail", _doc("ST-CORR", 1.20, 1.17, correctness={"mode": "model", "d_kl": 0.05,
                  "top1_agreement": 0.90, "loops": 0}), "FAIL_CORRECTNESS"))

    # KV-coherence needle probe cases (#8 Dynamic Layer Skipping)
    try:
        kp = load_kv_probes()
        perfect = {pid: r["expected_exact"] for pid, r in kp.items()}
    except Exception:  # noqa
        kp, perfect = {}, {}
    d = _doc("ST-8-LAYERSKIP", 1.25, 1.22, correctness={"mode": "model", "d_kl": 0.010, "top1_agreement": 0.95, "loops": 0, "ppl_delta_pct": 0.4})
    d["mechanism_name"] = "#8 Dynamic Layer Skipping"
    d["requires_kv_coherence_probe"] = True
    bad = dict(perfect)
    # collapse at deep 4K needles and in low-entropy boilerplate (skipped spans)
    for pid in ("KVP-4K-D75-BOILER", "KVP-4K-D90-BOILER", "KVP-4K-D90-TECH", "KVP-2K-D50-BOILER", "KVP-4K-MULTI-BIND"):
        bad[pid] = "UNKNOWN"
    d["kv_coherence_needle_probe"] = {"candidate": bad, "baseline": dict(perfect)}
    cases.append(("kv_coherence_layer_skip_collapse", d, "FAIL_KV_COHERENCE"))

    d = _doc("ST-8-LAYERSKIP-MISSING", 1.25, 1.22, correctness={"mode": "model", "d_kl": 0.010, "top1_agreement": 0.95, "loops": 0})
    d["requires_kv_coherence_probe"] = True
    cases.append(("kv_coherence_required_but_missing", d, "FAIL_KV_COHERENCE"))

    d = _doc("ST-8-LAYERSKIP-OK", 1.25, 1.22, correctness={"mode": "model", "d_kl": 0.010, "top1_agreement": 0.95, "loops": 0})
    d["requires_kv_coherence_probe"] = True
    d["kv_coherence_needle_probe"] = {"candidate": dict(perfect), "baseline": dict(perfect)}
    cases.append(("kv_coherence_layer_skip_all_pass", d, "PROMOTE-CANDIDATE"))

    d = _doc("ST-8-LAYERSKIP-4K-ONLY", 1.25, 1.22, correctness={"mode": "model", "d_kl": 0.010, "top1_agreement": 0.95, "loops": 0})
    d["requires_kv_coherence_probe"] = True
    bad = dict(perfect)
    bad["KVP-4K-D90-BOILER"] = "KV-0000-0000"   # 21/22 overall = 95.5 %, but 4K = 10/11 = 90.9 %
    d["kv_coherence_needle_probe"] = {"candidate": bad, "baseline": dict(perfect)}
    cases.append(("kv_coherence_4k_only_failure_hidden_by_overall", d, "FAIL_KV_COHERENCE"))

    # UTC timestamps that fall on the previous Detroit day must be counted by Detroit date:
    d = _doc("ST-TZ", 1.20, 1.17, days=("2026-12-24",))
    for c in d["conditions"].values():
        for i, r in enumerate(c["runs"]):
            if i % 2:
                r["timestamp"] = "2026-12-25T03:30:00Z"   # = 2026-12-24 22:30 ET -> still one Detroit day
    cases.append(("utc_offset_same_detroit_day", d, "PENDING_DAY2"))

    n_ok = 0
    for name, doc, expected in cases:
        r = evaluate(doc)
        ok = r["verdict"] == expected
        n_ok += ok
        extra = ""
        if "delta_in_dist_pct" in r:
            extra = "|d_in=%+.2f%%|d_ho=%+.2f%%|shrink=%s" % (
                r["delta_in_dist_pct"], r["delta_held_out_pct"],
                "n/a" if r.get("shrinkage") is None else "%.1f%%" % (100 * r["shrinkage"]))
        print("SELFTEST|%s|%s|expected=%s|got=%s%s|reasons=%s" % (
            "PASS" if ok else "FAIL", name, expected, r["verdict"], extra, "; ".join(r["reasons"]) or "-"))
    # t critical sanity: t_{0.975, 19} = 2.0930
    tc = t_critical_975(19)
    tc_ok = abs(tc - 2.093024) < 1e-4
    n_ok += tc_ok
    print("SELFTEST|%s|t_critical_df19|expected=2.093024|got=%.6f" % ("PASS" if tc_ok else "FAIL", tc))
    total = len(cases) + 1
    print("SELFTEST|SUMMARY|passed=%d|total=%d|status=%s" % (n_ok, total, "PASS" if n_ok == total else "FAIL"))
    return 0 if n_ok == total else 1


def fmt_line(r):
    def f(x, p=2):
        return "n/a" if x is None else ("%+." + str(p) + "f%%") % x
    ind, ho = r.get("in_dist", {}), r.get("held_out", {})
    cov = max([v for v in (ind.get("cov_candidate_pct"), ho.get("cov_candidate_pct")) if v is not None] or [float("nan")])
    ci = ho.get("delta_pct_t95")
    return ("HELDOUT_EVAL|id=%s|verdict=%s|d_in=%s|d_ho=%s|shrink=%s|N_in=%s|N_ho=%s|runs=%s/%s|days=%s/%s|cov_max=%.2f%%|"
            "ho_t95=%s|correctness=%s|hw=%s|reasons=%s") % (
        r.get("mechanism_id"), r["verdict"], f(r.get("delta_in_dist_pct")), f(r.get("delta_held_out_pct")),
        "n/a" if r.get("shrinkage") is None else "%.1f%%" % (100 * r["shrinkage"]),
        ind.get("tokens_per_run"), ho.get("tokens_per_run"), ind.get("n_runs"), ho.get("n_runs"),
        ind.get("n_days"), ho.get("n_days"), cov,
        "n/a" if not ci else "[%+.2f%%, %+.2f%%]" % tuple(ci),
        r["gates"].get("correctness", "n/a"), r["gates"].get("hardware", "n/a"), "; ".join(r["reasons"]) or "-")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--suite-check", "--check-suite", dest="suite_check", action="store_true")
    ap.add_argument("--input", help="results JSON: one document or a list of documents")
    ap.add_argument("--json-out", help="write full verdict records here (must not be inside the sealed suite unless AL-4)")
    ap.add_argument("--demo-input", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        rc = self_test()
        rc2 = suite_check()
        return rc or rc2
    if a.suite_check:
        return suite_check()
    if a.demo_input:
        print(json.dumps(_doc("DEMO", 1.20, 1.17), indent=1))
        return 0
    if not a.input:
        ap.print_help()
        return 2
    docs = json.load(open(a.input, encoding="utf-8"))
    if isinstance(docs, dict):
        docs = [docs]
    out = [evaluate(d) for d in docs]
    for r in out:
        print(fmt_line(r))
    if a.json_out:
        with open(a.json_out, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=1, sort_keys=True, default=str)
    return 0


if __name__ == "__main__":
    sys.exit(main())
