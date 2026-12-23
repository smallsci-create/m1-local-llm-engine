#!/usr/bin/env python3
# =============================================================================
# EXP-005 | family: conditional/routing | builder: B | bottleneck: decode
# bench_m1.py - macOS Apple M1 runner for MoE-Spec verification-time expert
# budgeting. Kill criteria (queue.tsv, verbatim): kill if MoE-Spec speedup over
# the non-speculative MoE target is < 1.10x at 4K, or if budgeted verification
# changes greedy output beyond the M4 fidelity floor
# Budget: 45min build / 10min run | Source ref: https://arxiv.org/abs/2602.16052
# Pinned: mlx==0.33.0, mlx-lm==0.32.2,
#   mlx-community/DeepSeek-V2-Lite-Chat-4bit-mlx @ a33a8ad64477b9ca7a65b6dc1d8c06c997f87216
# M1 timings: PENDING_M1 until this script runs on the M1. No tok/s is invented.
#
# Modes
#   --dry-run (default on non-Darwin): prints the pre-registration header, the
#       exact bytes/token math and STATUS: PENDING_M1. Needs only NumPy.
#   macOS: loads the pinned model, compiles moe_spec_router.metal through
#       mx.fast.metal_kernel and checks it against the NumPy reference, measures
#       greedy non-speculative decode at 4K, then runs a 4K self-speculative
#       decode (n-gram/prompt-lookup drafter, no draft model needed) in three
#       variants: non-spec reference, naive MoE speculation (unbounded union),
#       MoE-Spec with C = ceil(1.4k) and anchor-priority budgeting.
# =============================================================================
from __future__ import annotations

import argparse
import importlib.metadata as md
import os
import platform
import statistics
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import moe_spec_budget as mb  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
PIN_MLX = "0.33.0"
PIN_MLX_LM = "0.32.2"
MODEL_REPO = "mlx-community/DeepSeek-V2-Lite-Chat-4bit-mlx"
MODEL_REV = "a33a8ad64477b9ca7a65b6dc1d8c06c997f87216"
CTX = 4096

PROSE = (
    "The history of computing hardware is a story of moving data less often and doing more with each "
    "byte that moves. Early machines spent most of their time waiting for memory, and modern processors "
    "still do, especially when a model generates one token at a time. Mixture-of-experts layers reduce "
    "the bytes read per token by activating only a few experts, but verifying several draft tokens at "
    "once can activate many different experts and undo that saving. A budget on the union of experts "
    "keeps the memory traffic bounded while the draft tokens are checked in parallel. "
)


def header() -> str:
    return "\n".join([
        "=" * 78,
        f"EXP_ID: {mb.EXP_ID}",
        f"FAMILY: {mb.FAMILY}",
        f"BUILDER: {mb.BUILDER}",
        f"BOTTLENECK: {mb.BOTTLENECK}",
        f"HYPOTHESIS: {mb.HYPOTHESIS}",
        f"KILL_CRITERIA: {mb.KILL_CRITERIA}",
        f"BUDGET: {mb.BUDGET}",
        f"SOURCE_REF: {mb.SOURCE_REF}",
        f"PINNED: mlx=={PIN_MLX} mlx-lm=={PIN_MLX_LM} {MODEL_REPO} @ {MODEL_REV}",
        "HARDWARE: Apple7 M1 8-core GPU, 32 KB threadgroup memory, SIMD 32, 68.25 GB/s spec, ~55 GB/s sustained",
        "=" * 78,
    ])


def dry_run() -> None:
    print(header())
    for m in (mb.DEEPSEEK_V2_LITE, mb.LING_MINI_2):
        print(mb.format_roofline(m))
        print()
    print(f"host: {platform.system()} {platform.machine()} python {platform.python_version()}")
    print("M1_TOK_S: non_spec=PENDING_M1 naive_moe_spec=PENDING_M1 moe_spec=PENDING_M1")
    print("STATUS: PENDING_M1")


# -----------------------------------------------------------------------------
# Metal kernel wrapper
# -----------------------------------------------------------------------------
def metal_sources() -> Tuple[str, str]:
    src = open(os.path.join(HERE, "moe_spec_router.metal")).read()
    marker = "kernel void moe_spec_budget_dispatch("
    i = src.index(marker)
    pre = src[:i]
    # drop the host-only stub include branch
    h0 = pre.index("#if defined(__METAL_VERSION__)")
    h1 = pre.index("#endif", h0) + len("#endif")
    header_txt = pre[:h0] + "#include <metal_stdlib>\nusing namespace metal;\n" + pre[h1:]
    body_start = src.index("{", src.index("[[simdgroup_index_in_threadgroup]]", i)) + 1
    body_end = src.rindex("}")
    body = src[body_start:body_end]
    prelude = ("    uint tid = thread_position_in_threadgroup.x;\n"
               "    uint simd_lane = thread_index_in_simdgroup;\n"
               "    uint simd_id = simdgroup_index_in_threadgroup;\n")
    return header_txt, prelude + body


class MetalBudgetKernel:
    INPUTS = ["logits", "bias", "params", "scalars"]
    OUTPUTS = ["selected", "seg_offsets", "pair_token", "pair_slot", "pair_weight",
               "route_ids", "route_w", "stats", "scores_out"]

    def __init__(self, mx):
        self.mx = mx
        hdr, body = metal_sources()
        self.kernel = mx.fast.metal_kernel(name="moe_spec_budget_dispatch", input_names=self.INPUTS,
                                           output_names=self.OUTPUTS, source=body, header=hdr)

    def __call__(self, logits: np.ndarray, k: int, C: int, scoring: str, policy: str, router: str,
                 norm_topk: bool, routed_scaling: float, bias: Optional[np.ndarray] = None) -> Dict[str, np.ndarray]:
        mx = self.mx
        K, E = logits.shape
        params = np.array([K, E, k, C, mb.SCORINGS.index(scoring), mb.POLICIES.index(policy),
                           0 if router == "softmax" else 1, int(norm_topk), int(bias is not None), 0], dtype=np.int32)
        b = np.zeros(E, np.float32) if bias is None else np.asarray(bias, np.float32)
        outs = self.kernel(
            inputs=[mx.array(np.asarray(logits, np.float32).reshape(-1)), mx.array(b), mx.array(params),
                    mx.array(np.array([routed_scaling], np.float32))],
            grid=(256, 1, 1), threadgroup=(256, 1, 1),
            output_shapes=[(mb.MAX_C,), (mb.MAX_C + 1,), (mb.MAX_K * mb.MAX_KTOP,), (mb.MAX_K * mb.MAX_KTOP,),
                           (mb.MAX_K * mb.MAX_KTOP,), (K, k), (K, k), (8,), (mb.MAX_E,)],
            output_dtypes=[mx.int32] * 4 + [mx.float32] + [mx.int32, mx.float32, mx.int32, mx.float32],
        )
        mx.eval(outs)
        names = ["selected", "seg_offsets", "pair_token", "pair_slot", "pair_weight", "route_ids", "route_w",
                 "stats", "scores"]
        return {n: np.array(o) for n, o in zip(names, outs)}


def check_metal_kernel(mx, n_windows: int = 64, seed: int = 7) -> Dict:
    kern = MetalBudgetKernel(mx)
    rng = np.random.default_rng(seed)
    res = {}
    for label, E, k, router, norm, scale in (("deepseek_v2_lite", 64, 6, "softmax", False, 1.0),
                                             ("ling_mini_2", 256, 8, "sigmoid", True, 2.5)):
        worst = dict(ids_mismatch=0, int_mismatch=0, weight_maxabs=0.0, prob_maxabs=0.0, cases=0)
        for K in (2, 4, 5, 8):
            for scoring in mb.SCORINGS:
                for policy in mb.POLICIES:
                    L = mb.synthetic_router_logits(rng, K, E, skew=1.0, locality=0.5, n_windows=n_windows)
                    for w in L:
                        p = mb.router_probs(w, router)
                        ref = mb.compact_dispatch(p, k, mb.budget_C(k), scoring, policy, norm, scale)
                        got = kern(w, k, mb.budget_C(k), scoring, policy, router, norm, scale)
                        worst["cases"] += 1
                        for f in ("selected", "seg_offsets", "pair_token", "pair_slot", "route_ids", "stats"):
                            if not np.array_equal(ref[f], got[f]):
                                worst["int_mismatch"] += 1
                        worst["weight_maxabs"] = max(worst["weight_maxabs"],
                                                     float(np.max(np.abs(ref["pair_weight"] - got["pair_weight"]))),
                                                     float(np.max(np.abs(ref["route_w"] - got["route_w"]))))
                        worst["prob_maxabs"] = max(worst["prob_maxabs"],
                                                   float(np.max(np.abs(ref["scores"] - got["scores"]))))
        res[label] = worst
    # timing of the fused kernel (GPU), microseconds per launch
    for label, E, k in (("deepseek_v2_lite", 64, 6), ("ling_mini_2", 256, 8)):
        w = mb.synthetic_router_logits(rng, 4, E, 1.0, 0.5, 1)[0]
        for _ in range(10):
            kern(w, k, mb.budget_C(k), "position_priority", "substitute", "softmax", False, 1.0)
        t0 = time.perf_counter()
        N = 200
        for _ in range(N):
            kern(w, k, mb.budget_C(k), "position_priority", "substitute", "softmax", False, 1.0)
        res[label]["kernel_us_per_launch_incl_python_overhead"] = (time.perf_counter() - t0) / N * 1e6
    return res


# -----------------------------------------------------------------------------
# MoE budgeting patch for mlx-lm DeepSeek-V2 (runtime monkeypatch, files untouched)
# -----------------------------------------------------------------------------
class BudgetState:
    def __init__(self, mode: str, C: Optional[int], scoring: str, policy: str):
        self.mode = mode  # "naive" or "moespec"
        self.C = C
        self.scoring = scoring
        self.policy = policy
        self.active = False
        self.union_sizes: List[int] = []
        self.loaded_sizes: List[int] = []


def patch_deepseek_moe(mx, nn, state: BudgetState):
    import mlx_lm.models.deepseek_v2 as dsv2

    orig_call = dsv2.DeepseekV2MoE.__call__

    def patched(self, x):
        if not state.active or x.shape[1] <= 1:
            return orig_call(self, x)
        k = self.num_experts_per_tok
        gates = x @ self.gate.weight.T
        probs = mx.softmax(gates.astype(mx.float32), axis=-1, precise=True)  # (B, K, E)
        p_np = np.array(probs[0], dtype=np.float32)
        K = p_np.shape[0]
        nat_ids, nat_w = mb.natural_routing(p_np, k, False, float(self.gate.routed_scaling_factor))
        state.union_sizes.append(int(len(np.unique(nat_ids))))
        if state.mode == "naive":
            ids, w = nat_ids, nat_w
        else:
            b = mb.budget_experts(p_np, k, state.C, state.scoring, state.policy, False,
                                  float(self.gate.routed_scaling_factor))
            ids, w = b.ids, b.w
            state.loaded_sizes.append(int(len(b.loaded)))
        ids_mx = mx.array(np.maximum(ids, 0).astype(np.uint32))[None]
        w_mx = mx.array(w.astype(np.float32))[None].astype(x.dtype)
        y = self.switch_mlp(x, ids_mx)
        y = (y * w_mx[..., None]).sum(axis=-2)
        if self.config.n_shared_experts is not None:
            y = y + self.shared_experts(x)
        return y

    dsv2.DeepseekV2MoE.__call__ = patched
    return orig_call


# -----------------------------------------------------------------------------
# Decoding loops
# -----------------------------------------------------------------------------
def build_prompt(tokenizer, n_tokens: int) -> List[int]:
    ids: List[int] = []
    text = PROSE
    while len(ids) < n_tokens:
        ids = tokenizer.encode(text)
        text += PROSE
    return ids[:n_tokens]


def logits_np(mx, logits) -> np.ndarray:
    return np.array(logits.astype(mx.float32))


def greedy_nonspec(mx, model, cache_mod, prompt: List[int], n_gen: int) -> Tuple[List[int], float]:
    cache = cache_mod.make_prompt_cache(model)
    logits = model(mx.array(prompt)[None], cache=cache)
    tok = int(mx.argmax(logits[0, -1]).item())
    out = [tok]
    mx.synchronize()
    t0 = time.perf_counter()
    while len(out) < n_gen:
        logits = model(mx.array([tok])[None], cache=cache)
        tok = int(mx.argmax(logits[0, -1]).item())
        out.append(tok)
    mx.synchronize()
    dt = time.perf_counter() - t0
    return out, (len(out) - 1) / dt


def ngram_draft(history: List[int], n: int, gamma: int) -> List[int]:
    """Prompt-lookup drafting: find the most recent earlier occurrence of the last
    n tokens and copy the continuation."""
    if len(history) <= n:
        return []
    key = history[-n:]
    for start in range(len(history) - n - 1, -1, -1):
        if history[start:start + n] == key:
            cont = history[start + n:start + n + gamma]
            return list(cont)
    return []


def speculative(mx, model, cache_mod, prompt: List[int], n_gen: int, gamma: int, state: Optional[BudgetState],
                ngram: int = 3) -> Dict:
    cache = cache_mod.make_prompt_cache(model)
    logits = model(mx.array(prompt)[None], cache=cache)
    pending = int(mx.argmax(logits[0, -1]).item())  # anchor token, not yet fed
    out = [pending]
    history = list(prompt) + [pending]
    rounds = accepted = drafted = 0
    mx.synchronize()
    t0 = time.perf_counter()
    while len(out) < n_gen:
        draft = ngram_draft(history, ngram, gamma)
        if not draft:
            if state is not None:
                state.active = False
            logits = model(mx.array([pending])[None], cache=cache)
            pending = int(mx.argmax(logits[0, -1]).item())
            out.append(pending)
            history.append(pending)
            continue
        g = len(draft)
        if state is not None:
            state.active = True
        window = [pending] + draft
        logits = model(mx.array(window)[None], cache=cache)
        lg = logits_np(mx, logits[0])
        v = mb.speculative_verify_greedy(draft, lg)
        if state is not None:
            state.active = False
        committed = v["committed"]
        n_acc = v["n_accepted"]
        # KV: window fed g+1 tokens; keep pending + accepted drafts
        trim = (g + 1) - (1 + n_acc)
        if trim > 0:
            cache_mod.trim_prompt_cache(cache, trim)
        rounds += 1
        accepted += n_acc
        drafted += g
        for tkn in committed:
            out.append(tkn)
            history.append(tkn)
        pending = committed[-1]
    mx.synchronize()
    dt = time.perf_counter() - t0
    out = out[:n_gen]
    return dict(tokens=out, tok_s=(len(out) - 1) / dt, rounds=rounds, drafted=drafted, accepted=accepted,
                accept_rate=(accepted / drafted) if drafted else float("nan"),
                tokens_per_round=((len(out) - 1) / rounds) if rounds else float("nan"))


def pkg_version(name):
    try:
        return md.version(name)
    except Exception:
        return "not-installed"


def run_m1(args) -> int:
    print(header())
    for m in (mb.DEEPSEEK_V2_LITE, mb.LING_MINI_2):
        print(mb.format_roofline(m))
        print()
    try:
        import mlx.core as mx
        import mlx.nn as nn
        import mlx_lm
        from mlx_lm import load
        from mlx_lm.models import cache as cache_mod
    except Exception as e:  # pragma: no cover
        print(f"mlx/mlx-lm import failed: {e}")
        print("STATUS: PENDING_M1")
        return 2
    v_mlx, v_lm = pkg_version("mlx"), pkg_version("mlx-lm")
    print(f"versions: mlx={v_mlx} mlx-lm={v_lm}")
    if (v_mlx != PIN_MLX or v_lm != PIN_MLX_LM) and not args.allow_version_mismatch:
        print("PIN MISMATCH: rerun with the pinned versions or pass --allow-version-mismatch")
        print("STATUS: PENDING_M1")
        return 3

    print("--- Metal fused router/budget kernel check vs NumPy reference ---")
    try:
        kr = check_metal_kernel(mx)
        for label, r in kr.items():
            print(f"METAL_KERNEL|{label}|cases={r['cases']}|int_field_mismatches={r['int_mismatch']}"
                  f"|weight_maxabs={r['weight_maxabs']:.3e}|score_maxabs={r['prob_maxabs']:.3e}"
                  f"|kernel_us={r['kernel_us_per_launch_incl_python_overhead']:.1f}")
    except Exception as e:
        print(f"METAL_KERNEL|FAIL|{type(e).__name__}: {e}")

    print("--- loading pinned model ---")
    model, tokenizer = load(MODEL_REPO, revision=MODEL_REV)
    prompt = build_prompt(tokenizer, CTX)
    m = mb.DEEPSEEK_V2_LITE
    K = args.gamma + 1
    C = mb.budget_C(m.k)

    # warm-up
    greedy_nonspec(mx, model, cache_mod, prompt, 16)

    base_runs, base_tokens = [], None
    for _ in range(args.runs):
        toks, tps = greedy_nonspec(mx, model, cache_mod, prompt, args.gen_tokens)
        base_runs.append(tps)
        base_tokens = toks
    base_tps = statistics.median(base_runs)

    results = {}
    for mode in ("naive", "moespec"):
        state = BudgetState(mode, C, args.scoring, args.policy)
        patch_deepseek_moe(mx, nn, state)
        runs = []
        r = None
        for _ in range(args.runs):
            state.union_sizes.clear()
            state.loaded_sizes.clear()
            r = speculative(mx, model, cache_mod, prompt, args.gen_tokens, args.gamma, state, args.ngram)
            runs.append(r["tok_s"])
        results[mode] = dict(r, tok_s=statistics.median(runs), runs=runs,
                             mean_union=float(np.mean(state.union_sizes)) if state.union_sizes else float("nan"),
                             mean_loaded=float(np.mean(state.loaded_sizes)) if state.loaded_sizes else float("nan"))

    def fidelity(toks):
        n = min(len(toks), len(base_tokens))
        same = sum(1 for a, b in zip(toks[:n], base_tokens[:n]) if a == b)
        pref = 0
        for a, b in zip(toks[:n], base_tokens[:n]):
            if a != b:
                break
            pref += 1
        return same / n, pref

    print(f"EXP005|non_spec|ctx={CTX}|gen={args.gen_tokens}|tok_s_median={base_tps:.3f}|runs={[round(x,3) for x in base_runs]}")
    for mode in ("naive", "moespec"):
        r = results[mode]
        fid, pref = fidelity(r["tokens"])
        sp = r["tok_s"] / base_tps
        print(f"EXP005|{mode}|K={K}|C={C if mode == 'moespec' else 'unbounded'}|scoring={args.scoring}|policy={args.policy}"
              f"|tok_s_median={r['tok_s']:.3f}|speedup_vs_non_spec={sp:.3f}|accept_rate={r['accept_rate']:.3f}"
              f"|mean_naive_union={r['mean_union']:.2f}|mean_loaded={r['mean_loaded']:.2f}"
              f"|greedy_token_match={fid:.4f}|identical_prefix={pref}")
    sp = results["moespec"]["tok_s"] / base_tps
    print(f"EXP005|kill_speedup_threshold=1.10|moe_spec_speedup={sp:.3f}|"
          f"{'meets' if sp >= 1.10 else 'below'} threshold (Referee decides; fidelity floor is the M4 floor)")
    print("STATUS: MEASURED_M1")
    return 0


def main():
    ap = argparse.ArgumentParser(description="EXP-005 MoE-Spec M1 benchmark runner")
    ap.add_argument("--dry-run", action="store_true", help="print header + bytes/token math + PENDING_M1")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--gen-tokens", type=int, default=128)
    ap.add_argument("--gamma", type=int, default=3, help="draft tokens per round; K = gamma + 1")
    ap.add_argument("--ngram", type=int, default=3)
    ap.add_argument("--scoring", default="position_priority", choices=list(mb.SCORINGS))
    ap.add_argument("--policy", default="substitute", choices=list(mb.POLICIES))
    ap.add_argument("--allow-version-mismatch", action="store_true")
    args = ap.parse_args()
    if args.dry_run or platform.system() != "Darwin":
        dry_run()
        return 0
    return run_m1(args)


if __name__ == "__main__":
    sys.exit(main())
