#!/usr/bin/env python3
# =============================================================================
# Candidate #5 | Adaptive Top-K MoE | Structure Inventor (AL-3) | Module A3
# bench_m1_mlx.py - Apple M1 16 GB runner (MLX / Metal) for per-token adaptive-K
# routing on DeepSeek-V2-Lite-Chat-4bit-mlx, batch-1 single-token decode.
#
#   origin = CUSTOM | mechanism_novel = NO | hardware_timings = PENDING_M1
#
# Modes
#   --dry-run   (automatic on non-Darwin or when mlx / mlx_lm are missing):
#               prints provenance, exact analytical byte deltas and
#               status: "PENDING_M1". Needs only NumPy. Never prints a tok/s.
#   M1 (macOS + mlx + mlx_lm):
#     1. loads the pinned model,
#     2. patches every DeepseekV2MoE so that batch-1 decode dispatches ONLY the
#        K_t selected experts (inds[..., :K_t] after sorting the static top-6 by
#        score), so the unselected experts' quantized weights are not gathered;
#        prefill (T > 1) keeps the stock static top-6 path,
#     3. --dump-router   : records real router probabilities and K_t statistics,
#     4. --check-equivalence : p_thresh = 1.0 must reproduce stock greedy tokens,
#     5. measures decode tok/s for stock vs adaptive at 2K and 4K (>= N tokens),
#        and writes results JSON. Quality (D_KL, top-1, dPPL) is computed against
#        the stock model on the same prompt tokens.
#
# Dispatch design (why unused experts are not read):
#   mlx-lm SwitchGLU -> QuantizedSwitchLinear.__call__ -> mx.gather_qmm(...,
#   rhs_indices=indices). gather_qmm reads the expert matrices named by
#   rhs_indices. Passing a (1, 1, K_t) index tensor therefore gathers K_t experts.
#   Passing a padded (1, 1, 6) tensor with duplicated / zero-weight slots would
#   still read those slots' experts, so the patch never pads.
#   K_t is data dependent, so it is read back with .item() once per MoE layer per
#   decode token (26 syncs/token). The cost of those syncs is part of what the M1
#   run must measure; a bucketed alternative (K_t rounded up to {1,2,3,4,6}) is
#   provided via --buckets to trade a few extra expert reads for fewer shapes.
# =============================================================================
from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import sys
import time
from typing import Dict, List, Optional

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import adaptive_topk_moe as atm  # noqa: E402

PIN_MLX_LM = "0.32.2"
MODEL_REPO = "mlx-community/DeepSeek-V2-Lite-Chat-4bit-mlx"
MODEL_REV = "a33a8ad64477b9ca7a65b6dc1d8c06c997f87216"

PROVENANCE = {
    "candidate": 5,
    "name": "Adaptive Top-K MoE (per-token cumulative-probability-mass routing)",
    "origin": "CUSTOM",
    "mechanism_novel": "NO",
    "hardware_timings": "PENDING_M1",
    "scope": "single-token batch-1 decode; NOT MoE-Spec verification-time budgeting (EXP-005)",
}


# --------------------------------------------------------------------------------------
# Dry run (Linux / no MLX)
# --------------------------------------------------------------------------------------
def dry_run(k_avg: float) -> Dict[str, object]:
    table = atm.traffic_table(k_avg)
    out = {
        "provenance": PROVENANCE,
        "host": {"system": platform.system(), "machine": platform.machine()},
        "model": f"{MODEL_REPO} @ {MODEL_REV}",
        "pinned_mlx_lm": PIN_MLX_LM,
        "k_avg_assumed": k_avg,
        "expert_bytes_each": atm.EXPERT_BYTES,
        "routed_bytes_static_top6": atm.routed_bytes(6),
        "routed_bytes_adaptive": atm.routed_bytes(k_avg),
        "traffic": table,
        "status": "PENDING_M1",
        "decode_tok_s": "PENDING_M1",
        "note": "No M1 measurement was run here. Byte caps are analytical bounds at unchanged "
                "achieved bandwidth, not measured speedups.",
    }
    print("=" * 78)
    print("Candidate #5 Adaptive Top-K MoE - M1 MLX runner (dry run)")
    print(f"origin={PROVENANCE['origin']} mechanism_novel={PROVENANCE['mechanism_novel']} "
          f"hardware_timings={PROVENANCE['hardware_timings']}")
    print(f"host: {platform.system()} {platform.machine()} | model: {MODEL_REPO}")
    print(f"assumed K_avg = {k_avg}")
    print(f"routed-expert bytes/token: static top-6 = {atm.routed_bytes(6):,.0f} B, "
          f"adaptive = {atm.routed_bytes(k_avg):,.0f} B, saved = "
          f"{atm.routed_bytes(6) - atm.routed_bytes(k_avg):,.0f} B")
    for name, t in table.items():
        print(f"  {name:>22}: base {t['baseline_bytes_per_token']/1e9:.6f} GB/tok -> "
              f"adaptive {t['adaptive_bytes_per_token']/1e9:.6f} GB/tok | routed share "
              f"{100*t['routed_share_of_baseline']:.2f}% | incremental cap "
              f"+{100*t['incremental_cap']:.2f}% | vs decompressed baseline "
              f"+{100*t['vs_decompressed_baseline']:.2f}%")
    print('status: "PENDING_M1"')
    print("decode tok/s: PENDING_M1")
    print("=" * 78)
    return out


# --------------------------------------------------------------------------------------
# MLX patch (only imported on the M1 path)
# --------------------------------------------------------------------------------------
class AdaptiveState:
    """Shared state for all patched MoE layers of one model."""

    def __init__(self, p_thresh: float, mass_mode: str, renorm: str, k_min: int, k_max: int,
                 controller: Optional[atm.EMAThresholdController], buckets: Optional[List[int]],
                 dump: bool):
        self.p_thresh = p_thresh
        self.mass_mode = mass_mode
        self.renorm = renorm
        self.k_min = k_min
        self.k_max = k_max
        self.controller = controller
        self.buckets = sorted(buckets) if buckets else None
        self.dump = dump
        self.enabled = True
        self.k_log: List[int] = []
        self.prob_log: List[np.ndarray] = []
        self.step_k: List[int] = []

    def threshold(self) -> float:
        return self.controller.thr if self.controller is not None else self.p_thresh

    def bucket(self, k: int) -> int:
        if not self.buckets:
            return k
        for b in self.buckets:
            if k <= b:
                return b
        return self.k_max


def _choose_k_numpy(p_sorted: np.ndarray, thr: float, mass_mode: str, k_min: int, k_max: int) -> int:
    if thr >= 1.0:
        return k_max
    mass = p_sorted / p_sorted.sum() if mass_mode == "topk" else p_sorted
    cum = np.cumsum(mass)
    hit = np.nonzero(cum >= thr)[0]
    k = int(hit[0] + 1) if hit.size else k_max
    return int(min(max(k, k_min), k_max))


def patch_model(model, state: AdaptiveState):
    """Replace DeepseekV2MoE.__call__ with an adaptive-K batch-1 decode path."""
    import mlx.core as mx
    from mlx_lm.models import deepseek_v2 as dsv2

    MoE = dsv2.DeepseekV2MoE
    if getattr(MoE, "_cand05_patched", False):
        MoE._cand05_state = state
        return
    stock_call = MoE.__call__

    def adaptive_call(self, x):
        st: AdaptiveState = MoE._cand05_state
        # prefill / batched inputs or disabled -> stock static top-6
        if (not st.enabled) or x.shape[0] != 1 or x.shape[1] != 1:
            return stock_call(self, x)
        if getattr(self.gate, "topk_method", "greedy") == "group_limited_greedy":
            raise NotImplementedError("Candidate #5 patch supports V2-Lite greedy top-k routing only")

        inds6, scores6 = self.gate(x)            # (1,1,6) unsorted top-6, raw probs
        order = mx.argsort(-scores6, axis=-1)
        inds_s = mx.take_along_axis(inds6, order, axis=-1)
        sc_s = mx.take_along_axis(scores6, order, axis=-1)
        p_sorted = np.array(sc_s.astype(mx.float32)).reshape(-1)[: st.k_max]
        if getattr(self.gate, "routed_scaling_factor", 1.0) not in (1.0,):
            p_sorted = p_sorted / float(self.gate.routed_scaling_factor)
        k = _choose_k_numpy(p_sorted.astype(np.float64), st.threshold(), st.mass_mode,
                            st.k_min, st.k_max)
        k_disp = st.bucket(k)
        st.k_log.append(k)
        st.step_k.append(k)
        if st.controller is not None and len(st.step_k) >= atm.N_MOE_LAYERS:
            # one controller update per decode token, using the mean K over the 26 MoE layers
            st.controller.update(float(np.mean(st.step_k[-atm.N_MOE_LAYERS:])))
            st.step_k.clear()
        if st.dump:
            gates = x @ self.gate.weight.T
            st.prob_log.append(np.array(mx.softmax(gates.astype(mx.float32), axis=-1)).reshape(-1))

        # ONLY K_t (or bucket) experts are dispatched: no padding to 6.
        inds_k = inds_s[..., :k_disp]
        w_k = sc_s[..., :k_disp]
        # If bucketed (k_disp > k), the extra slots are the next-best static experts with
        # their own weights: bucketed dispatch reads k_disp experts, never 6 unless needed.
        if st.renorm == "preserve_norm" and k < st.k_max:
            w_k = w_k * (mx.sum(sc_s[..., :k]) / mx.sum(w_k))
        y = self.switch_mlp(x, inds_k)
        y = (y * w_k[..., None]).sum(axis=-2)
        if self.config.n_shared_experts is not None:
            y = y + self.shared_experts(x)
        return y

    MoE.__call__ = adaptive_call
    MoE._cand05_patched = True
    MoE._cand05_state = state
    return stock_call


def set_enabled(flag: bool):
    from mlx_lm.models import deepseek_v2 as dsv2
    dsv2.DeepseekV2MoE._cand05_state.enabled = flag


# --------------------------------------------------------------------------------------
# M1 measurement helpers
# --------------------------------------------------------------------------------------
def _encode_prompt(tokenizer, target_len: int) -> List[int]:
    base = ("The history of computing hardware is a story of moving data less often and doing more "
            "with each byte that moves. ")
    ids = tokenizer.encode(base * (target_len // 8 + 8))
    return ids[:target_len]


def decode_run(model, tokenizer, ctx: int, n_tokens: int) -> Dict[str, object]:
    import mlx.core as mx
    from mlx_lm.models.cache import make_prompt_cache

    cache = make_prompt_cache(model)
    ids = _encode_prompt(tokenizer, ctx)
    logits = model(mx.array(ids)[None], cache=cache)
    mx.eval(logits)
    tok = mx.argmax(logits[:, -1, :], axis=-1)
    mx.eval(tok)
    gen = []
    t0 = time.perf_counter()
    for _ in range(n_tokens):
        logits = model(tok[None], cache=cache)
        tok = mx.argmax(logits[:, -1, :], axis=-1)
        mx.eval(tok)
        gen.append(int(tok.item()))
    dt = time.perf_counter() - t0
    return {"ctx": ctx, "n_tokens": n_tokens, "seconds": dt, "tok_s": n_tokens / dt, "tokens": gen}


def quality_vs_stock(model, tokenizer, ctx: int, n_tokens: int, state: AdaptiveState) -> Dict[str, float]:
    """Teacher-forced next-token comparison on the stock model's greedy continuation."""
    import mlx.core as mx
    from mlx_lm.models.cache import make_prompt_cache

    def trajectory(adaptive: bool):
        set_enabled(False)
        cache = make_prompt_cache(model)
        ids = _encode_prompt(tokenizer, ctx)
        logits = model(mx.array(ids)[None], cache=cache)
        tok = mx.argmax(logits[:, -1, :], axis=-1)
        mx.eval(tok)
        outs, toks = [], []
        for _ in range(n_tokens):
            toks.append(int(tok.item()))
            set_enabled(adaptive)
            logits = model(tok[None], cache=cache)
            mx.eval(logits)
            outs.append(np.array(logits[0, -1].astype(mx.float32)))
            set_enabled(False)
            tok = mx.argmax(logits[:, -1, :], axis=-1)
            mx.eval(tok)
        return np.stack(outs)

    ls = trajectory(False)
    la = trajectory(True)
    kl = atm.kl_rows(ls, la)
    top1 = float(np.mean(np.argmax(ls, -1) == np.argmax(la, -1)))
    # NLL of the stock greedy tokens under each model
    tgt = np.argmax(ls, -1)
    def nll(lg):
        lp = np.log(np.clip(atm.softmax(lg), 1e-300, 1))
        return float(-np.mean(lp[np.arange(len(tgt)), tgt]))
    ppl_s, ppl_a = np.exp(nll(ls)), np.exp(nll(la))
    return {"D_KL_mean": float(np.mean(kl)), "top1_agreement": top1,
            "ppl_stock_on_greedy": float(ppl_s), "ppl_adaptive_on_greedy": float(ppl_a),
            "dPPL_percent": float(100 * (ppl_a / ppl_s - 1)), "n_tokens": n_tokens}


def m1_main(args) -> int:
    import mlx.core as mx
    from mlx_lm import load

    model, tokenizer = load(MODEL_REPO, revision=MODEL_REV)
    controller = atm.EMAThresholdController(target_k=args.target_k) if args.ema else None
    state = AdaptiveState(args.p_thresh, args.mass_mode, args.renorm, args.k_min, 6,
                          controller, args.buckets, args.dump_router)
    patch_model(model, state)
    results: Dict[str, object] = {"provenance": PROVENANCE, "args": vars(args), "runs": []}

    if args.check_equivalence:
        state.p_thresh = 1.0
        state.controller = None
        set_enabled(False)
        ref = decode_run(model, tokenizer, 2048, 128)["tokens"]
        set_enabled(True)
        got = decode_run(model, tokenizer, 2048, 128)["tokens"]
        results["equivalence_pthresh1_greedy_identical"] = bool(ref == got)
        print(f"p_thresh=1.0 greedy identical to stock: {ref == got}")
        state.p_thresh = args.p_thresh
        state.controller = controller

    for ctx in args.contexts:
        for rep in range(args.reps):
            set_enabled(False)
            base = decode_run(model, tokenizer, ctx, args.tokens)
            set_enabled(True)
            state.k_log.clear()
            ada = decode_run(model, tokenizer, ctx, args.tokens)
            k_arr = np.array(state.k_log)
            results["runs"].append({
                "ctx": ctx, "rep": rep,
                "stock_tok_s": base["tok_s"], "adaptive_tok_s": ada["tok_s"],
                "speedup": ada["tok_s"] / base["tok_s"],
                "K_avg": float(np.mean(k_arr)) if k_arr.size else None,
                "K_hist": atm.k_histogram(k_arr) if k_arr.size else None,
                "greedy_identical_tokens": int(np.sum(np.array(base["tokens"]) == np.array(ada["tokens"]))),
            })
            print(f"ctx={ctx} rep={rep} stock={base['tok_s']:.3f} tok/s adaptive={ada['tok_s']:.3f} tok/s "
                  f"K_avg={float(np.mean(k_arr)) if k_arr.size else float('nan'):.3f}")
        q = quality_vs_stock(model, tokenizer, ctx, min(args.tokens, 256), state)
        results.setdefault("quality", {})[str(ctx)] = q
        print(f"ctx={ctx} quality vs stock: {q}")

    if args.dump_router and state.prob_log:
        P = np.stack(state.prob_log)
        np.savez(os.path.join(HERE, "router_probs_m1.npz"), probs=P, k=np.array(state.k_log))
        results["router_dump"] = {"n": int(P.shape[0]),
                                  "mean_entropy_nats": float(np.mean(atm.router_entropy(P)))}
    for ctx in args.contexts:
        sp = [r["speedup"] for r in results["runs"] if r["ctx"] == ctx]
        results.setdefault("summary", {})[str(ctx)] = {
            "median_speedup": statistics.median(sp), "n_reps": len(sp)}
    results["status"] = "MEASURED_M1"
    with open(args.out, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"wrote {args.out}")
    return 0


def mlx_available() -> bool:
    if platform.system() != "Darwin":
        return False
    try:
        import mlx.core  # noqa: F401
        import mlx_lm  # noqa: F401
        return True
    except Exception:
        return False


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Candidate #5 adaptive top-K MoE M1 runner")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--k-avg", type=float, default=3.0, help="K_avg assumed for analytical bytes")
    ap.add_argument("--p-thresh", type=float, default=0.6561,
                    help="fixed threshold (CPU synthetic-mixed calibration for topk mass mode)")
    ap.add_argument("--mass-mode", choices=("topk", "full"), default="topk")
    ap.add_argument("--renorm", choices=("none", "preserve_norm"), default="none")
    ap.add_argument("--k-min", type=int, default=1)
    ap.add_argument("--ema", action="store_true", help="online EMA threshold controller")
    ap.add_argument("--target-k", type=float, default=3.0)
    ap.add_argument("--buckets", type=int, nargs="*", default=None)
    ap.add_argument("--contexts", type=int, nargs="+", default=[2048, 4096])
    ap.add_argument("--tokens", type=int, default=256)
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--dump-router", action="store_true")
    ap.add_argument("--check-equivalence", action="store_true")
    ap.add_argument("--out", default=os.path.join(HERE, "bench_m1_results.json"))
    ap.add_argument("--json", default=None, help="dry-run: write analytical JSON here")
    args = ap.parse_args(argv)

    if args.dry_run or not mlx_available():
        out = dry_run(args.k_avg)
        if args.json:
            with open(args.json, "w") as f:
                json.dump(out, f, indent=2)
        return 0
    return m1_main(args)


if __name__ == "__main__":
    sys.exit(main())
