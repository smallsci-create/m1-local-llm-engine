#!/usr/bin/env python3
"""Wave 3 ("Sideways Search") shared correctness & benchmark harness.

Referee-owned. Apple M1 16 GB, 4K (4096 tokens) fixed operating context.

Usage (see harness.md for the full plugin contract):
  harness.py --exp-id EXP-006 --mode kernel --plugin /path/plugin.py [--dry-run]
  harness.py --exp-id EXP-001 --mode model  --plugin /path/plugin.py [--dry-run]
  harness.py --log-kill --exp-id EXP-006 --kill-reason "build exceeded 2700 s" ...
  harness.py --check-registration EXP-006
  harness.py --check-env [--dry-run]
  harness.py --write-template kernel|model --out plugin.py
  harness.py --self-test [--keep]

Hard rules enforced here:
  * pre-registration: the EXP id must exist in queue.tsv, otherwise REJECTED (no row).
  * correctness before speed: speed never counts unless correctness == PASS.
  * 60-experiment wave cap (non-dry-run rows in experiments.tsv).
  * 10-min run kill budget (45-min build budget is enforced by run_exp.sh).
  * FLOP-only / prefill wins route to Wave 2 M2 and never count as decode wins.
  * append-only ledger, atomic appends under fcntl.flock.
  * dry-run never writes to the canonical ledger and never reports M1 tok/s.
"""
from __future__ import annotations

import argparse
import csv
import datetime as _dt
import fcntl
import hashlib
import importlib.metadata as _md
import importlib.util
import json
import math
import os
import platform
import re
import shlex
import statistics
import subprocess
import sys
import tempfile
import time
import traceback

HARNESS_VERSION = "wave3-harness-1.0"
HERE = os.path.dirname(os.path.abspath(__file__))
WAVE3_DIR = os.path.dirname(HERE)
DEFAULT_TSV = os.path.join(WAVE3_DIR, "experiments.tsv")
DEFAULT_QUEUE = "/workspace/queue.tsv"
PROTOCOL_PATH = "/workspace/m1_instrumentation/protocol.md"
DRYRUN_DIR = os.path.join(tempfile.gettempdir(), "wave3_harness_dryrun")

# ---------------------------------------------------------------------------
# Pinned stack (copied from /workspace/m1_instrumentation/protocol.md section 3;
# verify_pins_against_protocol() checks every value still appears there).
# ---------------------------------------------------------------------------
PINNED_STACK = {
    "mlx": "0.33.0",
    "mlx_lm": "0.32.2",
    "mlx_lm_tag_commit": "93e6d4a6447b3080861985947f0820e76fcb957d",
    "dense_model": "mlx-community/Qwen3-8B-4bit@545dc4251c05440727734bcd94334791f6ab0192",
    "moe_model": "mlx-community/DeepSeek-V2-Lite-Chat-4bit-mlx@a33a8ad64477b9ca7a65b6dc1d8c06c997f87216",
    "moe_alternate_not_ruler": "mlx-community/DeepSeek-Coder-V2-Lite-Instruct-4bit-mlx@5f60ee33ba169428b5bc249b05b5b99f827d2e5e",
    "llama_cpp_tag": "b13542",
    "llama_cpp_commit": "8f504eec6c21bf13002fb32ffde8996deb14744f",
    "tq1_model": "brunopio/Llama3-8B-1.58-100B-tokens-GGUF@d0edcae1715f2be182b9885a9d8ef8209f2d74d9",
    "tq1_file": "Llama3-8B-1.58-100B-tokens-TQ1_0.gguf",
    "tq1_sha256": "83282fd9a6871536d773758d8c9b7d54f299122405a0f4a396e6bd60c581d337",
    "python_min": "3.11",
}

# Protocol section 7/8/9 timing conventions.
GEN_TOKENS = 128
WARMUP_GEN_TOKENS = 32
DEFAULT_RUNS = 3
DEFAULT_WARMUP = 1
PRIMARY_CONTEXT = 4096
DEFAULT_CONTEXTS = (2048, 4096)
ALLOWED_CONTEXTS = (1024, 2048, 4096)

# Referee gates.
WAVE_CAP = 60
BUILD_BUDGET_S = 45 * 60
RUN_BUDGET_S = 10 * 60
DKL_MAX_NATS = 0.035        # hard floor, cannot be loosened
TOP1_MIN = 0.88             # hard floor, cannot be loosened
KERNEL_TOL_DEFAULT = 1e-2
KERNEL_TOL_UPPER = 1e-2     # plugins may tighten, never loosen

TSV_COLUMNS = [
    "timestamp", "exp_id", "family", "builder", "bottleneck", "mode", "pre_registered",
    "correctness", "max_err_or_dkl", "top1_or_heldout", "ctx_short_tok_s",
    "ctx_4k_median_tok_s", "ctx_4k_mean_tok_s", "ctx_4k_cv_pct", "delta_vs_baseline",
    "build_min", "run_min", "verdict", "routed_to", "repro_cmd", "notes",
]
DRY_TAG = "DRY_RUN_LINUX"
PENDING = "PENDING_M1_HW"

EXIT_OK, EXIT_FAIL, EXIT_REJECTED, EXIT_KILL, EXIT_ERROR, EXIT_USAGE = 0, 2, 3, 4, 5, 64


class HarnessError(Exception):
    pass


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------
def now_iso() -> str:
    try:
        from zoneinfo import ZoneInfo
        return _dt.datetime.now(ZoneInfo("America/Detroit")).isoformat(timespec="seconds")
    except Exception:
        return _dt.datetime.now().astimezone().isoformat(timespec="seconds")


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def clean_cell(v) -> str:
    if v is None:
        return "N/A"
    if isinstance(v, float):
        s = f"{v:.4f}" if math.isfinite(v) else "N/A"
    else:
        s = str(v)
    return s.replace("\t", " ").replace("\r", " ").replace("\n", " ").strip() or "N/A"


def fmt(v, nd=4) -> str:
    if v is None:
        return "N/A"
    if isinstance(v, str):
        return v
    try:
        v = float(v)
    except (TypeError, ValueError):
        return str(v)
    if not math.isfinite(v):
        return "inf" if v > 0 else "-inf"
    return f"{v:.{nd}g}"


def is_apple_silicon() -> bool:
    return sys.platform == "darwin" and platform.machine() in ("arm64", "aarch64")


def dist_version(name: str):
    try:
        return _md.version(name)
    except Exception:
        return None


# ---------------------------------------------------------------------------
# environment / pins
# ---------------------------------------------------------------------------
def verify_pins_against_protocol(path: str = PROTOCOL_PATH) -> dict:
    if not os.path.isfile(path):
        return {"protocol": "MISSING", "path": path}
    with open(path, encoding="utf-8") as f:
        text = f.read()
    flat = " ".join(text.replace(" @ ", "@").split())
    missing = [k for k, v in PINNED_STACK.items() if k != "python_min" and v not in flat]
    return {"protocol": path, "sha256": hashlib.sha256(text.encode()).hexdigest(),
            "pins_found": "ALL" if not missing else "MISSING:" + ",".join(missing)}


def check_environment(dry_run: bool) -> dict:
    info = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "apple_silicon": is_apple_silicon(),
        "mlx": dist_version("mlx"),
        "mlx_lm": dist_version("mlx-lm"),
        "numpy": dist_version("numpy"),
    }
    problems = []
    if tuple(int(x) for x in platform.python_version_tuple()[:2]) < (3, 11):
        problems.append("python " + info["python"] + " < " + PINNED_STACK["python_min"])
    if dry_run:
        info["status"] = DRY_TAG
        info["note"] = "dry-run: pinned MLX stack not required; M1 timings are not produced"
    elif not is_apple_silicon():
        info["status"] = "NOT_M1"
        problems.append("real runs require Apple Silicon macOS; use --dry-run on this host")
    else:
        if info["mlx"] != PINNED_STACK["mlx"]:
            problems.append("mlx %s != pinned %s" % (info["mlx"], PINNED_STACK["mlx"]))
        if info["mlx_lm"] != PINNED_STACK["mlx_lm"]:
            problems.append("mlx-lm %s != pinned %s" % (info["mlx_lm"], PINNED_STACK["mlx_lm"]))
        info["status"] = "PINNED_OK" if not problems else "VERSION_MISMATCH"
    info["problems"] = problems
    info["pins"] = verify_pins_against_protocol()
    return info


# ---------------------------------------------------------------------------
# queue.tsv (pre-registration)
# ---------------------------------------------------------------------------
QUEUE_ALIASES = {
    "id": ("id", "exp_id", "exp"),
    "family": ("family",),
    "builder": ("builder",),
    "bottleneck": ("bottleneck",),
    "kill_if": ("kill_criteria", "kill_if", "kill"),
    "budget": ("budget",),
    "hypothesis": ("hypothesis",),
}


def normalize_exp_id(s: str) -> str:
    s = (s or "").strip().upper()
    m = re.fullmatch(r"(?:EXP-?)?(\d+)", s)
    if m:
        return "EXP-%03d" % int(m.group(1))
    return s


def read_queue(path: str = DEFAULT_QUEUE) -> dict:
    if not os.path.isfile(path):
        raise HarnessError("queue file not found: " + path)
    with open(path, encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE))
    if not rows:
        raise HarnessError("queue file is empty: " + path)
    header = [h.strip().lower() for h in rows[0]]
    idx = {}
    for key, names in QUEUE_ALIASES.items():
        for n in names:
            if n in header:
                idx[key] = header.index(n)
                break
    if "id" not in idx:
        raise HarnessError("queue file %s has no id column (header: %s)" % (path, header))
    out = {}
    for r in rows[1:]:
        if not r or not any(c.strip() for c in r):
            continue
        rec = {k: (r[i].strip() if i < len(r) else "") for k, i in idx.items()}
        rec["id"] = normalize_exp_id(rec["id"])
        if rec["id"]:
            out[rec["id"]] = rec
    return out


def lookup_registration(exp_id: str, queue_path: str = DEFAULT_QUEUE):
    return read_queue(queue_path).get(normalize_exp_id(exp_id))


# ---------------------------------------------------------------------------
# append-only ledger
# ---------------------------------------------------------------------------
def _same_file(a: str, b: str) -> bool:
    try:
        return os.path.exists(a) and os.path.exists(b) and os.path.samefile(a, b)
    except OSError:
        return False


def is_canonical_ledger(path: str) -> bool:
    return os.path.abspath(path) == os.path.abspath(DEFAULT_TSV) or _same_file(path, DEFAULT_TSV)


def read_ledger(path: str):
    if not os.path.exists(path):
        return None, []
    with open(path, encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE))
    if not rows:
        return [], []
    return rows[0], [r for r in rows[1:] if any(c.strip() for c in r)]


def count_experiments(path: str) -> int:
    """Non-dry-run rows in the ledger = experiments consumed against the 60 cap."""
    header, rows = read_ledger(path)
    if not header:
        return 0
    return sum(1 for r in rows if DRY_TAG not in "\t".join(r))


def append_row(path: str, row: dict, dry_run: bool) -> None:
    if dry_run and is_canonical_ledger(path):
        raise HarnessError("dry-run refuses to append to the canonical ledger " + DEFAULT_TSV
                           + "; pass --tsv-path with a scratch file")
    line = "\t".join(clean_cell(row.get(c)) for c in TSV_COLUMNS) + "\n"
    header_line = "\t".join(TSV_COLUMNS)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_APPEND, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        size = os.fstat(fd).st_size
        if size == 0:
            os.write(fd, (header_line + "\n").encode("utf-8"))
        else:
            os.lseek(fd, 0, os.SEEK_SET)
            head = os.read(fd, min(size, 8192)).split(b"\n", 1)[0].decode("utf-8")
            if head.rstrip("\r") != header_line:
                raise HarnessError("ledger header mismatch in %s; refusing to append. found: %r"
                                   % (path, head))
            os.lseek(fd, -1, os.SEEK_END)
            if os.read(fd, 1) != b"\n":
                os.write(fd, b"\n")
        os.write(fd, line.encode("utf-8"))
        os.fsync(fd)
    finally:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


# ---------------------------------------------------------------------------
# numeric helpers (numpy if present, pure python otherwise)
# ---------------------------------------------------------------------------
try:
    import numpy as _np  # type: ignore
except Exception:  # pragma: no cover
    _np = None


def flatten(x):
    """Flat list of floats from nested lists/tuples, numpy arrays, mlx arrays."""
    if hasattr(x, "tolist") and not isinstance(x, (list, tuple)):
        x = x.tolist()
    out = []

    def rec(v):
        if isinstance(v, (list, tuple)):
            for e in v:
                rec(e)
        else:
            out.append(float(v))
    rec(x)
    return out


def max_abs_rel_err(ref, cand):
    r = flatten(ref)
    c = flatten(cand)
    if len(r) != len(c):
        return math.inf, math.inf, "shape/size mismatch ref=%d cand=%d" % (len(r), len(c))
    if not r:
        return math.inf, math.inf, "empty output"
    if _np is not None:
        ra = _np.asarray(r, dtype=_np.float64)
        ca = _np.asarray(c, dtype=_np.float64)
        if not (_np.all(_np.isfinite(ra)) and _np.all(_np.isfinite(ca))):
            return math.inf, math.inf, "non-finite values"
        d = _np.abs(ca - ra)
        # max relative error normalized by the reference tensor scale max|ref|
        # (documented in harness.md)
        scale = max(float(_np.abs(ra).max()), 1e-12)
        return float(d.max()), float(d.max()) / scale, ""
    ma = mr = 0.0
    scale = max(max(abs(x) for x in r), 1e-12)
    for a, b in zip(r, c):
        if not (math.isfinite(a) and math.isfinite(b)):
            return math.inf, math.inf, "non-finite values"
        d = abs(b - a)
        ma = max(ma, d)
        mr = ma / scale
    return ma, mr, ""


def _log_softmax(v):
    m = max(v)
    lse = m + math.log(sum(math.exp(x - m) for x in v))
    return [x - lse for x in v]


def _as_positions(logits):
    """Normalize logits to a list of positions, each a vocab list. Accepts [V], [T, V], [B, T, V]."""
    if hasattr(logits, "tolist") and not isinstance(logits, (list, tuple)):
        logits = logits.tolist()
    if not isinstance(logits, (list, tuple)) or not logits:
        raise HarnessError("logits must be a non-empty list/array")
    first = logits[0]
    if isinstance(first, (int, float)):
        return [[float(x) for x in logits]]
    if isinstance(first[0], (list, tuple)):
        return [[float(x) for x in t] for b in logits for t in b]
    return [[float(x) for x in t] for t in logits]


def kl_and_top1(ref_logits, cand_logits):
    """Mean KL(ref || cand) in nats over positions, and top-1 agreement fraction."""
    rp = _as_positions(ref_logits)
    cp = _as_positions(cand_logits)
    if len(rp) != len(cp):
        raise HarnessError("logit position count mismatch ref=%d cand=%d" % (len(rp), len(cp)))
    kls, agree = [], 0
    for r, c in zip(rp, cp):
        if len(r) != len(c):
            raise HarnessError("vocab size mismatch ref=%d cand=%d" % (len(r), len(c)))
        lr, lc = _log_softmax(r), _log_softmax(c)
        kls.append(max(sum(math.exp(a) * (a - b) for a, b in zip(lr, lc)), 0.0))
        if max(range(len(r)), key=r.__getitem__) == max(range(len(c)), key=c.__getitem__):
            agree += 1
    return sum(kls) / len(kls), agree / len(rp), len(rp)


_WORD_RE = re.compile(r"\S+")


def flatten_tokens(t):
    out = []
    for e in t:
        if isinstance(e, (list, tuple)):
            out.extend(flatten_tokens(e))
        else:
            out.append(e)
    return out


def detect_loops(text_or_tokens, ngram_max: int = 8, min_repeats: int = 4,
                 tail_fraction: float = 0.5):
    """Degenerate repetition detector.

    Flags a loop when an n-gram (1..ngram_max units) repeats consecutively >= min_repeats
    times AND the repeated span covers >= tail_fraction of the sequence, or reaches the end
    and spans >= 32 units. Returns (loops_found, detail).
    """
    if text_or_tokens is None:
        return 1, "no generated output"
    if isinstance(text_or_tokens, str):
        units = _WORD_RE.findall(text_or_tokens)
    else:
        if hasattr(text_or_tokens, "tolist"):
            text_or_tokens = text_or_tokens.tolist()
        units = flatten_tokens(text_or_tokens)
    n_units = len(units)
    if n_units == 0:
        return 1, "empty generation"
    found = []
    for n in range(1, ngram_max + 1):
        i = 0
        while i + n <= n_units:
            gram = units[i:i + n]
            reps = 1
            j = i + n
            while j + n <= n_units and units[j:j + n] == gram:
                reps += 1
                j += n
            if reps >= min_repeats:
                span = reps * n
                reaches_end = j >= n_units - n
                if span >= tail_fraction * n_units or (reaches_end and span >= 32):
                    found.append("%d-gram x%d at %d" % (n, reps, i))
                    i = j
                    continue
            i += 1
    return len(found), "; ".join(found[:3])


# ---------------------------------------------------------------------------
# stats
# ---------------------------------------------------------------------------
def summarize(vals):
    vals = [float(v) for v in vals]
    if not vals:
        return {"n": 0}
    mean = statistics.fmean(vals)
    sd = statistics.stdev(vals) if len(vals) > 1 else 0.0
    return {"n": len(vals), "median": statistics.median(vals), "mean": mean, "stdev": sd,
            "cv_pct": (100.0 * sd / mean) if mean else float("nan"),
            "min": min(vals), "max": max(vals), "samples": vals}


# ---------------------------------------------------------------------------
# plugin loading
# ---------------------------------------------------------------------------
def load_plugin(path: str):
    if not path or not os.path.isfile(path):
        raise HarnessError("plugin not found: %s" % path)
    name = "wave3_plugin_" + hashlib.sha1(os.path.abspath(path).encode()).hexdigest()[:10]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, os.path.dirname(os.path.abspath(path)))
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.path.pop(0)
    return mod


class Ctx(dict):
    """Context passed to plugins (a dict with attribute access)."""
    def __getattr__(self, k):
        try:
            return self[k]
        except KeyError as e:
            raise AttributeError(k) from e


# ---------------------------------------------------------------------------
# built-in synthetic dry-run plugins (CPU only, NOT M1 measurements)
# ---------------------------------------------------------------------------
class _SyntheticKernel:
    """Synthetic kernel plugin used by --dry-run when no --plugin is given."""
    MODE = "kernel"
    PRIMARY_SHAPES = [(1, 4096, 4096), (1, 1024, 4096)]
    HELD_OUT_SHAPES = [(1, 2048, 11008), (4, 512, 4096)]
    broken = False

    def _ref(self, shape, seed):
        import random
        rnd = random.Random("%s-%s" % (tuple(shape), seed))
        n = 1
        for s in shape:
            n *= s
        n = min(n, 20000)
        return [rnd.uniform(-1, 1) for _ in range(n)]

    def run_kernel_ref(self, shape, seed):
        return self._ref(shape, seed)

    def run_kernel_cand(self, shape, seed):
        ref = self._ref(shape, seed)
        out = [x + 1e-3 * math.sin(i) for i, x in enumerate(ref)]   # quantization-like noise
        if self.broken and tuple(shape) == tuple(self.HELD_OUT_SHAPES[0]):
            out = [x * 1.5 for x in out]                              # held-out shape breaks
        return out

    def run_benchmark(self, ctx, context_len):
        acc = 0.0
        for i in range(20000):
            acc += math.sqrt(i + context_len)
        return {"decode_tok_s": None, "notes": "synthetic CPU dry-run workload (not M1)"}


class _SyntheticModel:
    MODE = "model"
    PRIMARY_PROMPTS = ["primary prompt A", "primary prompt B"]
    HELD_OUT_PROMPTS = ["held-out prompt C"]
    V = 64
    broken_kl = False
    broken_loop = False

    def _logits(self, prompt, seed):
        import random
        rnd = random.Random("%s-%s" % (prompt, seed))
        return [[rnd.gauss(0, 2) for _ in range(self.V)] for _ in range(16)]

    def get_reference_logits(self, prompt, seed):
        return self._logits(prompt, seed)

    def get_candidate_logits(self, prompt, seed):
        ref = self._logits(prompt, seed)
        if self.broken_kl and prompt in self.HELD_OUT_PROMPTS:
            return [[-x for x in row] for row in ref]      # inverted -> large D_KL
        return [[x + 0.01 * math.cos(j) for j, x in enumerate(row)] for row in ref]

    def generate_text(self, prompt, seed):
        if self.broken_loop:
            return "the answer is yes " + " ".join(["and so on"] * 40)
        return ("Memory hierarchies exist because fast storage is expensive and slow storage "
                "is cheap. Registers sit closest to the arithmetic units, caches exploit "
                "temporal and spatial locality, and main memory holds the working set of "
                "a running program while disks keep long-term state.")

    def run_benchmark(self, ctx, context_len):
        acc = 0.0
        for i in range(20000):
            acc += math.sqrt(i + context_len)
        return {"decode_tok_s": None, "notes": "synthetic CPU dry-run workload (not M1)"}


def builtin_dry_plugin(mode: str, scenario: str):
    if mode == "kernel":
        p = _SyntheticKernel()
        p.broken = scenario == "fail"
        return p
    p = _SyntheticModel()
    p.broken_kl = scenario == "fail"
    p.broken_loop = scenario == "fail-loop"
    return p


# ---------------------------------------------------------------------------
# correctness
# ---------------------------------------------------------------------------
def _call_check_correctness(plugin, ctx):
    res = plugin.check_correctness(ctx)
    if not isinstance(res, dict):
        raise HarnessError("check_correctness(ctx) must return a dict")
    return res


def kernel_correctness(plugin, ctx, atol, rtol):
    details = []
    if hasattr(plugin, "run_kernel_ref") and hasattr(plugin, "run_kernel_cand"):
        primary = list(getattr(plugin, "PRIMARY_SHAPES", []) or [])
        held = list(getattr(plugin, "HELD_OUT_SHAPES", []) or [])
        if not primary:
            raise HarnessError("kernel plugin declares no PRIMARY_SHAPES")
        if not held:
            return {"status": "FAIL", "reason": "no held-out shapes declared",
                    "max_err": "N/A", "heldout": "MISSING", "details": details}
        ok, held_ok = True, True
        worst_abs = worst_rel = 0.0
        for group, shapes in (("primary", primary), ("held_out", held)):
            for shape in shapes:
                ref = plugin.run_kernel_ref(shape, ctx["seed"])
                cand = plugin.run_kernel_cand(shape, ctx["seed"])
                ma, mr, why = max_abs_rel_err(ref, cand)
                shape_ok = (not why) and ma <= atol and mr <= rtol
                ok = ok and shape_ok
                if group == "held_out":
                    held_ok = held_ok and shape_ok
                worst_abs, worst_rel = max(worst_abs, ma), max(worst_rel, mr)
                details.append("%s%s:abs=%s,rel=%s,%s%s" % (
                    group, tuple(shape), fmt(ma), fmt(mr), "PASS" if shape_ok else "FAIL",
                    (" " + why) if why else ""))
        return {"status": "PASS" if ok else "FAIL",
                "max_err": "abs=%s;rel=%s" % (fmt(worst_abs), fmt(worst_rel)),
                "heldout": "PASS" if held_ok else "FAIL", "details": details,
                "atol": atol, "rtol": rtol,
                "reason": "" if ok else "kernel tolerance or held-out check failed"}
    if hasattr(plugin, "check_correctness"):
        res = _call_check_correctness(plugin, ctx)
        held = res.get("held_out_pass", res.get("heldout_pass"))
        ma, mr = res.get("max_abs_err"), res.get("max_rel_err")
        ok = str(res.get("status", "")).upper() == "PASS" and held is True
        if ma is None and mr is None:
            ok = False
        if ma is not None and not (float(ma) <= atol):
            ok = False
        if mr is not None and not (float(mr) <= rtol):
            ok = False
        return {"status": "PASS" if ok else "FAIL",
                "max_err": "abs=%s;rel=%s" % (fmt(ma), fmt(mr)),
                "heldout": "PASS" if held is True else ("FAIL" if held is False else "MISSING"),
                "details": [str(res.get("details", ""))],
                "reason": "" if ok else "plugin-reported kernel check failed"}
    raise HarnessError("kernel plugin must define run_kernel_ref/run_kernel_cand or check_correctness")


def model_correctness(plugin, ctx, dkl_max, top1_min):
    details = []
    if hasattr(plugin, "get_reference_logits") and hasattr(plugin, "get_candidate_logits"):
        primary = list(getattr(plugin, "PRIMARY_PROMPTS", []) or []) or [None]
        held = list(getattr(plugin, "HELD_OUT_PROMPTS", []) or [])
        if not held:
            return {"status": "FAIL", "reason": "no held-out prompts declared",
                    "dkl": "N/A", "top1": "N/A", "heldout": "MISSING", "loops": "N/A",
                    "details": details}
        worst_kl, worst_top1 = 0.0, 1.0
        ok, held_ok = True, True
        for group, prompts in (("primary", primary), ("held_out", held)):
            for p in prompts:
                ref = plugin.get_reference_logits(p, ctx["seed"])
                cand = plugin.get_candidate_logits(p, ctx["seed"])
                kl, top1, npos = kl_and_top1(ref, cand)
                p_ok = kl <= dkl_max and top1 >= top1_min
                ok = ok and p_ok
                if group == "held_out":
                    held_ok = held_ok and p_ok
                worst_kl, worst_top1 = max(worst_kl, kl), min(worst_top1, top1)
                details.append("%s[%s]:dkl=%s,top1=%s,pos=%d,%s" % (
                    group, p, fmt(kl, 5), fmt(top1), npos, "PASS" if p_ok else "FAIL"))
        loops_total = 0
        if hasattr(plugin, "generate_text"):
            for p in primary + held:
                gen = plugin.generate_text(p, ctx["seed"])
                loops, why = detect_loops(gen)
                loops_total += loops
                details.append("gen[%s]:loops=%d%s" % (p, loops, (" " + why) if why else ""))
        else:
            loops_total = -1
            details.append("generate_text missing: 0-loop check cannot pass")
        ok = ok and loops_total == 0
        return {"status": "PASS" if ok else "FAIL", "dkl": fmt(worst_kl, 5),
                "top1": fmt(worst_top1), "heldout": "PASS" if held_ok else "FAIL",
                "loops": loops_total if loops_total >= 0 else "N/A", "details": details,
                "reason": "" if ok else "model fidelity gate failed"}
    if hasattr(plugin, "check_correctness"):
        res = _call_check_correctness(plugin, ctx)
        kl = res.get("d_kl", res.get("dkl"))
        top1 = res.get("top1_agreement", res.get("top1"))
        held = res.get("held_out_pass", res.get("heldout_pass"))
        loops = res.get("loops")
        if loops is None and res.get("generated_text") is not None:
            loops, _ = detect_loops(res.get("generated_text"))
        if loops is None and res.get("generated_tokens") is not None:
            loops, _ = detect_loops(res.get("generated_tokens"))
        if top1 is not None and float(top1) > 1.0:
            top1 = float(top1) / 100.0
        ok = (kl is not None and float(kl) <= dkl_max and top1 is not None
              and float(top1) >= top1_min and held is True and loops == 0
              and str(res.get("status", "PASS")).upper() == "PASS")
        return {"status": "PASS" if ok else "FAIL", "dkl": fmt(kl, 5), "top1": fmt(top1),
                "heldout": "PASS" if held is True else ("FAIL" if held is False else "MISSING"),
                "loops": "N/A" if loops is None else loops,
                "details": [str(res.get("details", ""))],
                "reason": "" if ok else "plugin-reported model check failed"}
    raise HarnessError("model plugin must define get_reference_logits/get_candidate_logits "
                       "or check_correctness")


# ---------------------------------------------------------------------------
# benchmark
# ---------------------------------------------------------------------------
def run_timing(plugin, ctx, contexts, runs, warmup, deadline):
    """Warm-up + timed runs per context. Returns (per_ctx, killed, reason, peak_mem, notes)."""
    if not hasattr(plugin, "run_benchmark"):
        raise HarnessError("plugin must define run_benchmark(ctx, context_len)")
    per_ctx, notes, peak = {}, [], None
    for c in contexts:
        for _ in range(warmup):
            if time.monotonic() > deadline:
                return per_ctx, True, "run budget %ds exceeded during warm-up" % RUN_BUDGET_S, peak, notes
            plugin.run_benchmark(ctx, c)
        dec, pre, ttft = [], [], []
        for _ in range(runs):
            if time.monotonic() > deadline:
                return per_ctx, True, "run budget %ds exceeded" % RUN_BUDGET_S, peak, notes
            r = plugin.run_benchmark(ctx, c)
            if not isinstance(r, dict):
                raise HarnessError("run_benchmark must return a dict")
            if r.get("decode_tok_s") is not None:
                dec.append(float(r["decode_tok_s"]))
            if r.get("prefill_tok_s") is not None:
                pre.append(float(r["prefill_tok_s"]))
            if r.get("ttft_ms") is not None:
                ttft.append(float(r["ttft_ms"]))
            if r.get("peak_mem_gb") is not None:
                peak = max(peak or 0.0, float(r["peak_mem_gb"]))
            if r.get("notes"):
                notes.append(str(r["notes"]))
        per_ctx[c] = {"decode": summarize(dec), "prefill": summarize(pre), "ttft": summarize(ttft),
                      "decode_stats_full": summarize(dec)}
    if time.monotonic() > deadline:
        return per_ctx, True, "run budget %ds exceeded" % RUN_BUDGET_S, peak, notes
    return per_ctx, False, "", peak, sorted(set(notes))


# ---------------------------------------------------------------------------
# verdict
# ---------------------------------------------------------------------------
def is_flop_only(bottleneck, forced=False) -> bool:
    bn = (bottleneck or "").strip().lower()
    return forced or bn in ("prefill", "flop", "flops", "flop-only", "flop_only")


def decide_verdict(correctness, bottleneck, delta, kill_if, dry_run, killed, forced_flop):
    flop_only = is_flop_only(bottleneck, forced_flop)
    route = "Wave2-M2" if flop_only else "none"
    if killed:
        return "KILL", route if flop_only else "none"
    if dry_run:
        return ("DRY_RUN_PASS" if correctness == "PASS" else "DRY_RUN_FAIL"), route
    if correctness != "PASS":
        return "FAIL", "none"
    if flop_only:
        return "ROUTED", "Wave2-M2"
    if delta is None:
        return "PENDING_BASELINE", "none"
    if delta <= 0:
        return "LOSS", "none"
    m = re.search(r"<\s*\+?\s*([0-9]*\.?[0-9]+)\s*tok/s", kill_if or "")
    if m and delta < float(m.group(1)):
        return "LOSS", "none"      # below the pre-registered decode threshold
    return "WIN", "none"           # provisional; only the Referee confirms survivors


def repro_command(argv) -> str:
    return " ".join(shlex.quote(p) for p in ["python3", os.path.abspath(__file__)] + list(argv))


# ---------------------------------------------------------------------------
# main experiment flow
# ---------------------------------------------------------------------------
def run_experiment(args, argv) -> int:
    dry = args.dry_run
    exp_id = normalize_exp_id(args.exp_id)
    tsv = args.tsv_path
    notes = []

    # 1. pre-registration
    reg = lookup_registration(exp_id, args.queue)
    if reg is None:
        print("REJECTED|%s|reason=not_pre_registered|queue=%s" % (exp_id, args.queue))
        return EXIT_REJECTED
    if args.builder and reg.get("builder") and args.builder.upper() != reg["builder"].upper():
        notes.append("builder arg %s != queue builder %s" % (args.builder, reg["builder"]))
    print("REGISTERED|%s|family=%s|builder=%s|bottleneck=%s|kill_if=%s" % (
        exp_id, reg.get("family"), reg.get("builder"), reg.get("bottleneck"), reg.get("kill_if")))

    # 2. wave cap (+ previously killed)
    if not dry:
        used = count_experiments(tsv)
        if used >= WAVE_CAP:
            print("REJECTED|%s|reason=wave_cap_reached|used=%d|cap=%d" % (exp_id, used, WAVE_CAP))
            return EXIT_REJECTED
        _, rows = read_ledger(tsv)
        vi = TSV_COLUMNS.index("verdict")
        prior = [r for r in rows if len(r) > vi and r[1] == exp_id and DRY_TAG not in "\t".join(r)]
        if prior and prior[-1][vi] == "KILL" and not args.rerun_killed:
            print("REJECTED|%s|reason=previously_killed_by_referee" % exp_id)
            return EXIT_REJECTED

    # 3. environment / pins
    env = check_environment(dry)
    print("ENV|" + "|".join("%s=%s" % (k, v) for k, v in env.items() if k != "problems"))
    if env["status"] in ("NOT_M1", "VERSION_MISMATCH"):
        print("ERROR|%s|env=%s|problems=%s" % (exp_id, env["status"], "; ".join(env["problems"])))
        return EXIT_ERROR
    if env["pins"].get("pins_found") != "ALL":
        notes.append("pin check vs protocol.md: %s" % env["pins"].get("pins_found"))

    # 4. baseline (only a reproduced Wave 2 M1 baseline counts; never a modeled figure)
    baseline = args.baseline_tok_s
    if baseline is None and args.baseline_file and os.path.isfile(args.baseline_file):
        with open(args.baseline_file) as f:
            baseline = float(json.load(f)["decode_tok_s_4k"])

    # 5. plugin
    if args.plugin:
        plugin = load_plugin(args.plugin)
    elif dry:
        mode_guess = args.mode or "kernel"
        plugin = builtin_dry_plugin(mode_guess, args.dry_scenario)
        notes.append("built-in synthetic %s plugin scenario=%s" % (mode_guess, args.dry_scenario))
    else:
        print("ERROR|%s|--plugin is required for real runs" % exp_id)
        return EXIT_USAGE

    mode = args.mode or getattr(plugin, "MODE", None)
    if mode not in ("kernel", "model"):
        print("ERROR|%s|--mode kernel|model required" % exp_id)
        return EXIT_USAGE

    contexts = [int(x) for x in str(args.contexts).split(",") if x.strip()]
    for c in contexts:
        if c not in ALLOWED_CONTEXTS:
            print("ERROR|%s|unsupported context %d; allowed %s" % (exp_id, c, ALLOWED_CONTEXTS))
            return EXIT_USAGE
    if PRIMARY_CONTEXT not in contexts:
        print("ERROR|%s|primary gate context %d must be included" % (exp_id, PRIMARY_CONTEXT))
        return EXIT_USAGE
    if args.runs < 3 and not dry:
        print("ERROR|%s|protocol requires >= 3 timed runs" % exp_id)
        return EXIT_USAGE

    # tolerances: plugins may tighten, never loosen beyond the strict upper bound
    atol = rtol = KERNEL_TOL_DEFAULT
    p_atol = args.atol if args.atol is not None else getattr(plugin, "ATOL", None)
    p_rtol = args.rtol if args.rtol is not None else getattr(plugin, "RTOL", None)
    if p_atol is not None:
        atol = min(float(p_atol), KERNEL_TOL_UPPER)
        if float(p_atol) > KERNEL_TOL_UPPER:
            notes.append("requested atol %s clamped to %s" % (p_atol, KERNEL_TOL_UPPER))
    if p_rtol is not None:
        rtol = min(float(p_rtol), KERNEL_TOL_UPPER)
        if float(p_rtol) > KERNEL_TOL_UPPER:
            notes.append("requested rtol %s clamped to %s" % (p_rtol, KERNEL_TOL_UPPER))

    ctx = Ctx(exp_id=exp_id, mode=mode, seed=args.seed, dry_run=dry, queue_row=reg,
              contexts=contexts, runs=args.runs, gen_tokens=GEN_TOKENS,
              warmup_gen_tokens=WARMUP_GEN_TOKENS, temperature=0.0,
              pinned=dict(PINNED_STACK), harness_version=HARNESS_VERSION)

    t_start = time.monotonic()
    deadline = t_start + RUN_BUDGET_S
    correctness, corr = "FAIL", {}
    killed, kill_reason, err = False, "", None
    per_ctx, peak = {}, None
    try:
        if hasattr(plugin, "setup"):
            plugin.setup(ctx)
        # 6. correctness BEFORE speed
        if mode == "kernel":
            corr = kernel_correctness(plugin, ctx, atol, rtol)
        else:
            corr = model_correctness(plugin, ctx, DKL_MAX_NATS, TOP1_MIN)
        correctness = corr["status"]
        print("CORRECTNESS|%s|mode=%s|status=%s|" % (exp_id, mode, correctness)
              + "|".join("%s=%s" % (k, v) for k, v in corr.items() if k not in ("status", "details")))
        for d in corr.get("details", []):
            if d:
                print("  CORRECTNESS_DETAIL|" + d)
        if time.monotonic() > deadline:
            killed, kill_reason = True, "run budget %ds exceeded during correctness" % RUN_BUDGET_S
        # 7. timing: recorded even when correctness FAIL (diagnostics only, never counted)
        if not killed and not (correctness == "FAIL" and args.skip_timing_on_fail):
            per_ctx, killed, kill_reason, peak, bench_notes = run_timing(
                plugin, ctx, contexts, args.runs, args.warmup, deadline)
            notes.extend(bench_notes)
    except Exception as e:  # plugin crash / harness contract violation
        err = "%s: %s" % (type(e).__name__, e)
        traceback.print_exc()

    run_s = time.monotonic() - t_start
    if run_s > RUN_BUDGET_S and not killed:
        killed, kill_reason = True, "run budget %ds exceeded (%.1fs)" % (RUN_BUDGET_S, run_s)

    # 8. assemble row
    def dec_stat(c, key):
        s = per_ctx.get(c, {}).get("decode", {})
        return s.get(key) if s.get("n") else None

    short_ctx = [c for c in contexts if c != PRIMARY_CONTEXT]
    k4_med, k4_mean, k4_cv = (dec_stat(PRIMARY_CONTEXT, k) for k in ("median", "mean", "cv_pct"))

    if dry:
        # Never report M1 tok/s from a dry run.
        short_str = ";".join("%d:%s" % (c, PENDING) for c in short_ctx) or PENDING
        k4_med_s = k4_mean_s = k4_cv_s = PENDING
        delta, delta_s = None, "N/A_DRY_RUN"
    else:
        short_str = ";".join("%d:%s" % (c, fmt(dec_stat(c, "median"))) for c in short_ctx) or "N/A"
        k4_med_s = fmt(k4_med) if k4_med is not None else "N/A"
        k4_mean_s = fmt(k4_mean) if k4_mean is not None else "N/A"
        k4_cv_s = fmt(k4_cv, 3) if k4_cv is not None else "N/A"
        delta = (k4_med - baseline) if (k4_med is not None and baseline is not None) else None
        delta_s = ("%+.4f" % delta) if delta is not None else (
            "PENDING_BASELINE" if baseline is None else "N/A")
        st = per_ctx.get(PRIMARY_CONTEXT, {}).get("decode", {})
        if st.get("n"):
            notes.append("4k decode samples=%s stdev=%s min=%s max=%s" % (
                ",".join(fmt(x) for x in st["samples"]), fmt(st["stdev"]), fmt(st["min"]), fmt(st["max"])))

    if err:
        correctness = "ERROR"
    verdict, routed = decide_verdict("PASS" if correctness == "PASS" else "FAIL",
                                     reg.get("bottleneck"), delta, reg.get("kill_if"),
                                     dry, killed, args.flop_only)
    if err and not killed:
        verdict = "DRY_RUN_ERROR" if dry else "FAIL"

    if mode == "kernel":
        max_err_or_dkl = corr.get("max_err", "N/A")
        top1_or_held = "heldout=%s" % corr.get("heldout", "N/A")
    else:
        max_err_or_dkl = "dkl=%s" % corr.get("dkl", "N/A")
        top1_or_held = "top1=%s;heldout=%s;loops=%s" % (
            corr.get("top1", "N/A"), corr.get("heldout", "N/A"), corr.get("loops", "N/A"))

    if dry:
        notes.insert(0, "%s: synthetic CPU check only; M1 tok/s %s" % (DRY_TAG, PENDING))
    if killed:
        notes.append("KILL: " + kill_reason)
    if err:
        notes.append("plugin error: " + err)
    if corr.get("reason"):
        notes.append(corr["reason"])
    if correctness == "FAIL":
        notes.append("tok/s recorded for diagnostics only; not counted")
    if peak is not None and not dry:
        notes.append("peak_mem_gb=%s" % fmt(peak))
    for c in contexts:
        s = per_ctx.get(c, {})
        if s.get("prefill", {}).get("n") and not dry:
            notes.append("prefill_tok_s_median@%d=%s" % (c, fmt(s["prefill"]["median"])))
        if s.get("ttft", {}).get("n") and not dry:
            notes.append("ttft_ms_median@%d=%s" % (c, fmt(s["ttft"]["median"])))
    notes.append("seed=%d;runs=%d;warmup=%d;ctx=%s" % (
        args.seed, args.runs, args.warmup, ",".join(map(str, contexts))))
    if reg.get("kill_if"):
        notes.append("kill_if: " + reg["kill_if"])
    if args.notes:
        notes.append(args.notes)
    if verdict == "WIN":
        notes.append("provisional WIN pending Referee confirmation")

    row = {
        "timestamp": now_iso(), "exp_id": exp_id, "family": reg.get("family"),
        "builder": reg.get("builder"), "bottleneck": reg.get("bottleneck"), "mode": mode,
        "pre_registered": "YES", "correctness": correctness,
        "max_err_or_dkl": max_err_or_dkl, "top1_or_heldout": top1_or_held,
        "ctx_short_tok_s": short_str, "ctx_4k_median_tok_s": k4_med_s,
        "ctx_4k_mean_tok_s": k4_mean_s, "ctx_4k_cv_pct": k4_cv_s,
        "delta_vs_baseline": delta_s,
        "build_min": "N/A" if args.build_min is None else "%.2f" % args.build_min,
        "run_min": "%.3f" % (run_s / 60.0), "verdict": verdict, "routed_to": routed,
        "repro_cmd": repro_command(argv), "notes": " | ".join(notes),
    }
    if not args.no_append:
        append_row(tsv, row, dry)
    print("ROW|" + "\t".join(clean_cell(row[c]) for c in TSV_COLUMNS))
    print("RESULT|%s|correctness=%s|verdict=%s|routed_to=%s|ledger=%s" % (
        exp_id, correctness, verdict, routed, tsv if not args.no_append else "not_appended"))
    if killed:
        return EXIT_KILL
    if err:
        return EXIT_ERROR
    if correctness != "PASS":
        return EXIT_FAIL
    return EXIT_OK


def log_kill(args, argv) -> int:
    dry = args.dry_run
    exp_id = normalize_exp_id(args.exp_id)
    reg = lookup_registration(exp_id, args.queue)
    if reg is None:
        print("REJECTED|%s|reason=not_pre_registered|queue=%s" % (exp_id, args.queue))
        return EXIT_REJECTED
    notes = []
    if dry:
        notes.append("%s: kill logging exercised in dry-run" % DRY_TAG)
    notes.append("KILL: " + (args.kill_reason or "budget exceeded"))
    if reg.get("kill_if"):
        notes.append("kill_if: " + reg["kill_if"])
    flop = is_flop_only(reg.get("bottleneck"), args.flop_only)
    row = {
        "timestamp": now_iso(), "exp_id": exp_id, "family": reg.get("family"),
        "builder": reg.get("builder"), "bottleneck": reg.get("bottleneck"),
        "mode": args.mode or "N/A", "pre_registered": "YES", "correctness": "NOT_RUN",
        "max_err_or_dkl": "N/A", "top1_or_heldout": "N/A",
        "ctx_short_tok_s": PENDING if dry else "N/A",
        "ctx_4k_median_tok_s": PENDING if dry else "N/A",
        "ctx_4k_mean_tok_s": PENDING if dry else "N/A",
        "ctx_4k_cv_pct": "N/A", "delta_vs_baseline": "N/A",
        "build_min": "N/A" if args.build_min is None else "%.2f" % args.build_min,
        "run_min": "N/A" if args.run_min is None else "%.3f" % args.run_min,
        "verdict": "KILL", "routed_to": "Wave2-M2" if flop else "none",
        "repro_cmd": repro_command(argv), "notes": " | ".join(notes),
    }
    append_row(args.tsv_path, row, dry)
    print("ROW|" + "\t".join(clean_cell(row[c]) for c in TSV_COLUMNS))
    print("RESULT|%s|verdict=KILL|ledger=%s" % (exp_id, args.tsv_path))
    return EXIT_KILL


# ---------------------------------------------------------------------------
# templates
# ---------------------------------------------------------------------------
KERNEL_TEMPLATE = '''"""Builder A kernel-mode plugin template for the Wave 3 harness."""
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
'''

MODEL_TEMPLATE = '''"""Builder B model-mode plugin template for the Wave 3 harness."""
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
'''


# ---------------------------------------------------------------------------
# self-test (dry-run verification on Linux; never touches the canonical ledger)
# ---------------------------------------------------------------------------
def self_test(keep: bool = False) -> int:
    import shutil
    tmp = tempfile.mkdtemp(prefix="wave3_selftest_")
    tsv = os.path.join(tmp, "wave3_dryrun_experiments.tsv")
    with open(tsv, "w") as f:
        f.write("\t".join(TSV_COLUMNS) + "\n")
    canon_before = sha256_file(DEFAULT_TSV) if os.path.exists(DEFAULT_TSV) else None
    me = os.path.abspath(__file__)
    sh = os.path.join(HERE, "run_exp.sh")
    results = []

    def nrows():
        return len(read_ledger(tsv)[1])

    def last():
        rows = read_ledger(tsv)[1]
        return dict(zip(TSV_COLUMNS, rows[-1])) if rows else {}

    def run(name, cmd, expect_rc, check):
        p = subprocess.run(cmd, capture_output=True, text=True)
        ok, msg = check(p)
        ok = ok and p.returncode == expect_rc
        results.append((name, ok))
        print("SELFTEST|%s|%s|rc=%d (expected %d)|%s" % (
            "PASS" if ok else "FAIL", name, p.returncode, expect_rc, msg))
        if not ok:
            print(p.stdout[-3000:])
            print(p.stderr[-3000:])
        return p

    base = [sys.executable, me, "--dry-run", "--tsv-path", tsv]

    def c1(p):
        r = last()
        return (r.get("correctness") == "PASS" and r.get("verdict") == "DRY_RUN_PASS"
                and "heldout=PASS" in r.get("top1_or_heldout", "")
                and r.get("ctx_4k_median_tok_s") == PENDING and nrows() == 1,
                "correctness=%s verdict=%s %s %s 4k=%s short=%s rows=%d" % (
                    r.get("correctness"), r.get("verdict"), r.get("max_err_or_dkl"),
                    r.get("top1_or_heldout"), r.get("ctx_4k_median_tok_s"),
                    r.get("ctx_short_tok_s"), nrows()))
    run("1 kernel PASS (primary + held-out shapes)",
        base + ["--exp-id", "EXP-006", "--mode", "kernel", "--contexts", "1024,2048,4096"], 0, c1)

    def c2(p):
        r = last()
        return (r.get("correctness") == "FAIL" and r.get("verdict") == "DRY_RUN_FAIL"
                and "heldout=FAIL" in r.get("top1_or_heldout", "") and nrows() == 2,
                "correctness=%s verdict=%s %s %s rows=%d" % (
                    r.get("correctness"), r.get("verdict"), r.get("max_err_or_dkl"),
                    r.get("top1_or_heldout"), nrows()))
    run("2 kernel FAIL (held-out shape broken)",
        base + ["--exp-id", "EXP-008", "--mode", "kernel", "--dry-scenario", "fail"], EXIT_FAIL, c2)

    def c3(p):
        r = last()
        t = r.get("top1_or_heldout", "")
        return (r.get("correctness") == "PASS" and "heldout=PASS" in t and "loops=0" in t
                and r.get("max_err_or_dkl", "").startswith("dkl=") and nrows() == 3,
                "correctness=%s %s %s rows=%d" % (r.get("correctness"), r.get("max_err_or_dkl"), t, nrows()))
    run("3 model PASS (D_KL, Top-1, 0 loops)",
        base + ["--exp-id", "EXP-001", "--mode", "model"], 0, c3)

    def c4(p):
        r = last()
        return (r.get("correctness") == "FAIL" and r.get("verdict") == "DRY_RUN_FAIL" and nrows() == 4,
                "correctness=%s verdict=%s %s %s rows=%d" % (
                    r.get("correctness"), r.get("verdict"), r.get("max_err_or_dkl"),
                    r.get("top1_or_heldout"), nrows()))
    run("4a model FAIL (D_KL violation on held-out prompt)",
        base + ["--exp-id", "EXP-002", "--mode", "model", "--dry-scenario", "fail"], EXIT_FAIL, c4)

    def c4b(p):
        r = last()
        t = r.get("top1_or_heldout", "")
        return (r.get("correctness") == "FAIL" and "loops=" in t and "loops=0" not in t and nrows() == 5,
                "correctness=%s %s rows=%d" % (r.get("correctness"), t, nrows()))
    run("4b model FAIL (repetition loop)",
        base + ["--exp-id", "EXP-003", "--mode", "model", "--dry-scenario", "fail-loop"], EXIT_FAIL, c4b)

    def c5(p):
        return ("REJECTED" in p.stdout and nrows() == 5, "rows=%d (unchanged)" % nrows())
    run("5 unregistered EXP-999 rejected",
        base + ["--exp-id", "EXP-999", "--mode", "kernel"], EXIT_REJECTED, c5)

    def c6(p):
        r = last()
        return (r.get("routed_to") == "Wave2-M2" and r.get("bottleneck") == "prefill"
                and r.get("verdict") != "WIN" and nrows() == 6,
                "bottleneck=%s routed_to=%s verdict=%s rows=%d" % (
                    r.get("bottleneck"), r.get("routed_to"), r.get("verdict"), nrows()))
    run("6 prefill/FLOP-only routed to Wave2-M2",
        base + ["--exp-id", "EXP-021", "--mode", "kernel"], 0, c6)

    def c7(p):
        r = last()
        return (r.get("exp_id") == "EXP-010" and nrows() == 7 and DRY_TAG in r.get("notes", "")
                and r.get("build_min") not in (None, "N/A"),
                "exp_id=%s verdict=%s build_min=%s rows=%d" % (
                    r.get("exp_id"), r.get("verdict"), r.get("build_min"), nrows()))
    run("7 run_exp.sh --dry-run end-to-end (with --build-cmd)",
        ["bash", sh, "--exp-id", "EXP-010", "--mode", "kernel", "--dry-run", "--tsv-path", tsv,
         "--build-cmd", "true"], 0, c7)

    canon_rows_before = len(read_ledger(DEFAULT_TSV)[1]) if os.path.exists(DEFAULT_TSV) else 0

    def c8(p):
        after = len(read_ledger(DEFAULT_TSV)[1]) if os.path.exists(DEFAULT_TSV) else 0
        return ("canonical ledger" in (p.stdout + p.stderr) and after == canon_rows_before,
                "canonical ledger rows=%d (unchanged)" % after)
    run("8 dry-run refuses canonical ledger",
        [sys.executable, me, "--dry-run", "--exp-id", "EXP-006", "--mode", "kernel",
         "--tsv-path", DEFAULT_TSV], EXIT_ERROR, c8)

    def c9(p):
        r = last()
        return (r.get("verdict") == "KILL" and r.get("exp_id") == "EXP-013" and nrows() == 8,
                "exp_id=%s verdict=%s build_min=%s rows=%d" % (
                    r.get("exp_id"), r.get("verdict"), r.get("build_min"), nrows()))
    run("9 run_exp.sh build over budget -> KILL row",
        ["bash", sh, "--exp-id", "EXP-013", "--mode", "kernel", "--dry-run", "--tsv-path", tsv,
         "--build-budget-s", "1", "--build-cmd", "sleep 5"], EXIT_KILL, c9)

    slow = os.path.join(tmp, "slow_plugin.py")
    with open(slow, "w") as f:
        f.write(MODEL_TEMPLATE.replace(
            "def setup(ctx):", "def setup(ctx):\n    import time; time.sleep(8)\n    return None\n\ndef _unused(ctx):"))
    def c10(p):
        r = last()
        return (r.get("verdict") == "KILL" and r.get("exp_id") == "EXP-014" and nrows() == 9,
                "exp_id=%s verdict=%s run_min=%s rows=%d" % (
                    r.get("exp_id"), r.get("verdict"), r.get("run_min"), nrows()))
    run("10 run_exp.sh run over budget -> KILL row",
        ["bash", sh, "--exp-id", "EXP-014", "--mode", "model", "--dry-run", "--tsv-path", tsv,
         "--run-budget-s", "2", "--plugin", slow], EXIT_KILL, c10)

    marker = os.path.join(tmp, "should_not_exist")

    def c11(p):
        return ("REJECTED" in (p.stdout + p.stderr) and nrows() == 9 and not os.path.exists(marker),
                "rows=%d (unchanged); build ran=%s" % (nrows(), os.path.exists(marker)))
    run("11 run_exp.sh rejects unregistered EXP-999 before build",
        ["bash", sh, "--exp-id", "EXP-999", "--mode", "kernel", "--dry-run", "--tsv-path", tsv,
         "--build-cmd", "touch " + marker], EXIT_REJECTED, c11)

    cap_tsv = os.path.join(tmp, "cap.tsv")
    with open(cap_tsv, "w") as f:
        f.write("\t".join(TSV_COLUMNS) + "\n")
        for _ in range(WAVE_CAP):
            f.write("\t".join(["t", "EXP-006"] + ["x"] * (len(TSV_COLUMNS) - 2)) + "\n")
        f.write("\t".join(["t", "EXP-006"] + ["x"] * 5 + [DRY_TAG] + ["x"] * (len(TSV_COLUMNS) - 7)) + "\n")
    n_cap = count_experiments(cap_tsv)
    results.append(("12 cap counter", n_cap == WAVE_CAP))
    print("SELFTEST|%s|12 cap counter counts 60 non-dry rows and ignores dry rows|count=%d" % (
        "PASS" if n_cap == WAVE_CAP else "FAIL", n_cap))

    loops_bad, why_bad = detect_loops("ok start " + " ".join(["and so on"] * 30))
    loops_good, _ = detect_loops("The history of computing is a story of successive abstractions. "
                                 "Early mechanical calculators automated arithmetic.")
    det_ok = loops_bad > 0 and loops_good == 0
    results.append(("13 loop detector", det_ok))
    print("SELFTEST|%s|13 loop detector|looping=%d (%s) clean=%d" % (
        "PASS" if det_ok else "FAIL", loops_bad, why_bad, loops_good))

    canon_after = sha256_file(DEFAULT_TSV) if os.path.exists(DEFAULT_TSV) else None
    same = canon_before == canon_after
    results.append(("14 canonical unchanged", same))
    print("SELFTEST|%s|14 canonical experiments.tsv unchanged|sha256=%s" % ("PASS" if same else "FAIL", canon_after))

    pins = verify_pins_against_protocol()
    pins_ok = pins.get("pins_found") == "ALL"
    results.append(("15 pins", pins_ok))
    print("SELFTEST|%s|15 embedded pins all present in protocol.md|%s" % ("PASS" if pins_ok else "FAIL", pins))

    print("--- scratch ledger written during self-test: %s ---" % tsv)
    with open(tsv) as f:
        print(f.read())
    n_ok = sum(1 for r in results if r[1])
    print("SELFTEST_SUMMARY|%d/%d passed|tmp=%s" % (n_ok, len(results), tmp))
    if not keep:
        shutil.rmtree(tmp, ignore_errors=True)
    return 0 if n_ok == len(results) else 1


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_parser():
    ap = argparse.ArgumentParser(description="Wave 3 shared correctness & benchmark harness")
    ap.add_argument("--exp-id")
    ap.add_argument("--mode", choices=["kernel", "model"])
    ap.add_argument("--plugin")
    ap.add_argument("--builder", choices=["A", "B", "a", "b"])
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--dry-scenario", default="pass", choices=["pass", "fail", "fail-loop"])
    ap.add_argument("--contexts", default=",".join(map(str, DEFAULT_CONTEXTS)))
    ap.add_argument("--runs", type=int, default=DEFAULT_RUNS)
    ap.add_argument("--warmup", type=int, default=DEFAULT_WARMUP)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--atol", type=float)
    ap.add_argument("--rtol", type=float)
    ap.add_argument("--queue", default=DEFAULT_QUEUE)
    ap.add_argument("--tsv-path", default=None)
    ap.add_argument("--baseline-tok-s", type=float, default=None,
                    help="reproduced Wave 2 M1 baseline decode tok/s at 4K (Referee-supplied)")
    ap.add_argument("--baseline-file", default=os.path.join(WAVE3_DIR, "baseline.json"))
    ap.add_argument("--build-min", type=float, default=None)
    ap.add_argument("--run-min", type=float, default=None)
    ap.add_argument("--flop-only", action="store_true", help="force routing to Wave2-M2")
    ap.add_argument("--skip-timing-on-fail", action="store_true")
    ap.add_argument("--rerun-killed", action="store_true", help="Referee only")
    ap.add_argument("--no-append", action="store_true")
    ap.add_argument("--notes", default="")
    ap.add_argument("--log-kill", action="store_true")
    ap.add_argument("--kill-reason", default="")
    ap.add_argument("--check-registration", metavar="EXP_ID")
    ap.add_argument("--check-env", action="store_true")
    ap.add_argument("--print-pins", action="store_true")
    ap.add_argument("--write-template", choices=["kernel", "model"])
    ap.add_argument("--out")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--keep", action="store_true")
    return ap


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    args = build_parser().parse_args(argv)

    if args.print_pins:
        print(json.dumps({"pinned": PINNED_STACK, "protocol": verify_pins_against_protocol()}, indent=2))
        return 0
    if args.check_env:
        print(json.dumps(check_environment(args.dry_run or not is_apple_silicon()), indent=2))
        return 0
    if args.write_template:
        text = KERNEL_TEMPLATE if args.write_template == "kernel" else MODEL_TEMPLATE
        if args.out:
            with open(args.out, "w") as f:
                f.write(text)
            print(args.out)
        else:
            sys.stdout.write(text)
        return 0
    if args.self_test:
        return self_test(args.keep)
    if args.check_registration:
        try:
            reg = lookup_registration(args.check_registration, args.queue)
        except HarnessError as e:
            print("ERROR|%s" % e)
            return EXIT_ERROR
        if reg is None:
            print("REJECTED|%s|reason=not_pre_registered" % normalize_exp_id(args.check_registration))
            return EXIT_REJECTED
        print("REGISTERED|" + "|".join("%s=%s" % (k, v) for k, v in reg.items()))
        return 0

    if not args.exp_id:
        print("ERROR|--exp-id is required")
        return EXIT_USAGE

    if args.tsv_path is None:
        if args.dry_run:
            os.makedirs(DRYRUN_DIR, exist_ok=True)
            args.tsv_path = os.path.join(DRYRUN_DIR, "experiments.tsv")
            if not os.path.exists(args.tsv_path):
                with open(args.tsv_path, "w") as f:
                    f.write("\t".join(TSV_COLUMNS) + "\n")
        else:
            args.tsv_path = DEFAULT_TSV

    try:
        if args.log_kill:
            return log_kill(args, argv)
        return run_experiment(args, argv)
    except HarnessError as e:
        print("ERROR|%s|%s" % (args.exp_id, e))
        return EXIT_ERROR


if __name__ == "__main__":
    sys.exit(main())
