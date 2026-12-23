#!/usr/bin/env python3
"""Candidate #5 - Adaptive Top-K MoE (per-token cumulative-probability-mass routing).

Wave 5 Custom Algorithm Lab, Module A3, Structure Inventor (AL-3).
Target: DeepSeek-V2-Lite-Chat-4bit-mlx on Apple M1 16 GB, batch-1 single-token decode.

Provenance:
  origin           = CUSTOM
  mechanism_novel  = NO   (nucleus / top-p style adaptive-K routing is known from
                           AdaMoE, DynMoE and related work; here it is adapted to
                           M1 batch-1 decode DRAM-read skipping and composed with
                           Candidate #9 absorbed latent MLA KV)
  hardware_timings = PENDING_M1

Contents (NumPy only, no MLX needed):
  * StaticTopKRouter     - softmax + top-6 as implemented by mlx-lm 0.32.2 MoEGate
                           for DeepSeek-V2-Lite (raw probabilities, NO top-k renorm).
  * AdaptiveTopKRouter   - per-token cumulative-mass K_t in [k_min, k_max], with
                           "preserve_norm" rescaling of the kept weights.
  * EMAThresholdController - online controller driving K_avg -> target.
  * MoELayerSim          - 2 shared + 64 routed SwiGLU MoE layer simulator.
  * Byte / traffic accounting for DS 2K/4K decompressed KV and 2K/4K latent MLA KV.
  * Routing simulation sweep over router-entropy regimes.

Nothing in this file is a hardware timing. All hardware fields are PENDING_M1.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

# --------------------------------------------------------------------------------------
# Architecture constants (DeepSeek-V2-Lite-Chat-4bit-mlx, bounds.md sections 1 and 2.2)
# --------------------------------------------------------------------------------------
HIDDEN = 2048
MOE_INTERMEDIATE = 1408
N_ROUTED = 64
N_SHARED = 2
TOP_K = 6
N_LAYERS = 27
N_MOE_LAYERS = 26  # layer 0 dense, layers 1..26 MoE
BPW = 4.5          # MLX 4-bit affine, group 64: 36 B / 64 weights

PROVENANCE = {
    "candidate": 5,
    "name": "Adaptive Top-K MoE (cumulative-probability-mass routing)",
    "origin": "CUSTOM",
    "mechanism_novel": "NO",
    "hardware_timings": "PENDING_M1",
}


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    z = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=axis, keepdims=True)


# --------------------------------------------------------------------------------------
# Routers
# --------------------------------------------------------------------------------------
@dataclass
class RoutingResult:
    """Per-token routing. inds/weights are (T, k_max); slot j >= k[t] is inactive.

    Inactive slots hold index -1 and weight 0.0, so a padded static-shape dispatch can
    never accidentally add an expert; the intended batch-1 decode path slices
    inds[t, :k[t]] so only K_t experts are dispatched (see bench_m1_mlx.py).
    """
    inds: np.ndarray      # (T, k_max) int64
    weights: np.ndarray   # (T, k_max) float64
    k: np.ndarray         # (T,) int64
    probs: np.ndarray     # (T, E) full softmax probabilities

    @property
    def k_avg(self) -> float:
        return float(np.mean(self.k))

    def active(self, t: int) -> Tuple[np.ndarray, np.ndarray]:
        kt = int(self.k[t])
        return self.inds[t, :kt], self.weights[t, :kt]


class StaticTopKRouter:
    """DeepSeek-V2-Lite router as implemented by mlx-lm 0.32.2 MoEGate.

    softmax over 64 experts -> top-6 -> the raw probabilities are the weights
    (V2-Lite has norm_topk_prob=false, routed_scaling_factor=1.0), i.e. NO
    renormalization of the top-6. norm_topk_prob=True is supported for completeness.
    """

    def __init__(self, n_experts: int = N_ROUTED, k: int = TOP_K,
                 norm_topk_prob: bool = False, routed_scaling_factor: float = 1.0):
        self.n_experts = n_experts
        self.k = k
        self.norm_topk_prob = norm_topk_prob
        self.routed_scaling_factor = routed_scaling_factor

    def probs_from_logits(self, logits: np.ndarray) -> np.ndarray:
        return softmax(np.atleast_2d(logits), axis=-1)

    def topk_sorted(self, probs: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """(inds, p) of the top-k experts per token, sorted by probability desc.

        Ties are broken by ascending expert index (stable argsort).
        """
        order = np.argsort(-probs, axis=-1, kind="stable")[:, : self.k]
        p = np.take_along_axis(probs, order, axis=-1)
        return order.astype(np.int64), p

    def route_probs(self, probs: np.ndarray) -> RoutingResult:
        probs = np.atleast_2d(probs)
        inds, p = self.topk_sorted(probs)
        w = p.copy()
        if self.norm_topk_prob:
            w = w / w.sum(axis=-1, keepdims=True)
        w = w * self.routed_scaling_factor
        k = np.full(probs.shape[0], self.k, dtype=np.int64)
        return RoutingResult(inds=inds, weights=w, k=k, probs=probs)

    def route(self, logits: np.ndarray) -> RoutingResult:
        return self.route_probs(self.probs_from_logits(logits))


class AdaptiveTopKRouter(StaticTopKRouter):
    """Per-token cumulative-probability-mass (nucleus / top-p) adaptive K.

    For each token take the static top-k_max experts sorted by probability
    p_(1) >= ... >= p_(k_max) and choose the smallest K in [k_min, k_max] such that
    the cumulative mass reaches p_thresh:

      mass_mode="topk" (default): cumulative over the top-k_max-NORMALIZED mass
                        c_j = sum_{i<=j} p_(i) / sum_{i<=k_max} p_(i)
      mass_mode="full"          : cumulative over the full 64-expert softmax mass
                        c_j = sum_{i<=j} p_(i)

    Kept weights:
      renorm="preserve_norm": w_i = w_static_i * S_static / S_kept, where
            S_static is the sum of the static top-k_max weights (raw probabilities for
            V2-Lite). Kept weights therefore sum to exactly the static top-6 norm.
      renorm="none" (default): w_i = w_static_i, i.e. the kept experts keep their ORIGINAL
            static weights (for V2-Lite this is the faithful choice, see mechanism note:
            static top-6 is NOT renormalized, and on the CPU simulation rescaling the kept
            weights up increased output drift).

    p_thresh may be a scalar or a length-T array. p_thresh >= 1.0 reproduces the static
    router exactly (identical indices and weights).
    """

    def __init__(self, n_experts: int = N_ROUTED, k_max: int = TOP_K, k_min: int = 1,
                 p_thresh: float = 0.8, mass_mode: str = "topk",
                 renorm: str = "none", norm_topk_prob: bool = False,
                 routed_scaling_factor: float = 1.0):
        super().__init__(n_experts, k_max, norm_topk_prob, routed_scaling_factor)
        if not (1 <= k_min <= k_max <= n_experts):
            raise ValueError("require 1 <= k_min <= k_max <= n_experts")
        if mass_mode not in ("topk", "full"):
            raise ValueError("mass_mode must be 'topk' or 'full'")
        if renorm not in ("preserve_norm", "none"):
            raise ValueError("renorm must be 'preserve_norm' or 'none'")
        self.k_max = k_max
        self.k_min = k_min
        self.p_thresh = p_thresh
        self.mass_mode = mass_mode
        self.renorm = renorm

    def choose_k(self, p_top: np.ndarray, p_thresh) -> np.ndarray:
        """p_top: (T, k_max) sorted-desc probabilities of the static top-k_max."""
        T = p_top.shape[0]
        thr = np.broadcast_to(np.asarray(p_thresh, dtype=np.float64), (T,))
        if self.mass_mode == "topk":
            mass = p_top / p_top.sum(axis=-1, keepdims=True)
        else:
            mass = p_top
        cum = np.cumsum(mass, axis=-1)
        reached = cum >= thr[:, None]
        any_reached = reached.any(axis=-1)
        first = np.where(any_reached, reached.argmax(axis=-1) + 1, self.k_max)
        k = np.clip(first, self.k_min, self.k_max)
        # threshold >= 1 -> always static k_max (guards fp edge cases)
        k = np.where(thr >= 1.0, self.k_max, k)
        return k.astype(np.int64)

    def route_probs(self, probs: np.ndarray, p_thresh=None) -> RoutingResult:
        probs = np.atleast_2d(probs)
        thr = self.p_thresh if p_thresh is None else p_thresh
        inds, p_top = self.topk_sorted(probs)
        k = self.choose_k(p_top, thr)
        if np.all(k == self.k_max):
            st = super().route_probs(probs)
            return RoutingResult(inds=st.inds, weights=st.weights, k=k, probs=probs)
        slot = np.arange(self.k_max)[None, :]
        keep = slot < k[:, None]

        static_w = p_top.copy()
        if self.norm_topk_prob:
            static_w = static_w / static_w.sum(axis=-1, keepdims=True)
        if self.renorm == "preserve_norm":
            s_static = static_w.sum(axis=-1, keepdims=True)
            s_kept = np.where(keep, static_w, 0.0).sum(axis=-1, keepdims=True)
            w = static_w * (s_static / np.maximum(s_kept, 1e-300))
        else:
            w = static_w
        w = w * self.routed_scaling_factor
        w = np.where(keep, w, 0.0)
        inds_out = np.where(keep, inds, -1)
        return RoutingResult(inds=inds_out, weights=w, k=k, probs=probs)

    def route(self, logits: np.ndarray, p_thresh=None) -> RoutingResult:
        return self.route_probs(self.probs_from_logits(logits), p_thresh)


class EMAThresholdController:
    """Online controller adapting p_thresh so the running K_avg -> target.

    Per decode step (K_step = mean K over that step's MoE layers):
        ema <- (1 - beta) * ema + beta * K_step
        thr <- clip(thr + lr * (target - ema), thr_min, thr_max)
    K is non-decreasing in thr, so this is negative feedback.
    """

    def __init__(self, target_k: float = 3.0, p_init: float = 0.75, lr: float = 0.01,
                 beta: float = 0.02, thr_min: float = 0.05, thr_max: float = 0.999):
        self.target_k = target_k
        self.thr = float(p_init)
        self.lr = lr
        self.beta = beta
        self.thr_min = thr_min
        self.thr_max = thr_max
        self.ema = float(target_k)
        self.history: List[float] = []

    def update(self, k_step: float) -> float:
        self.ema = (1.0 - self.beta) * self.ema + self.beta * float(k_step)
        self.thr = float(np.clip(self.thr + self.lr * (self.target_k - self.ema),
                                 self.thr_min, self.thr_max))
        self.history.append(self.thr)
        return self.thr


def calibrate_threshold(router: AdaptiveTopKRouter, probs: np.ndarray, target_k: float = 3.0,
                        tol: float = 1e-4, iters: int = 60) -> Tuple[float, float]:
    """Offline bisection for a fixed p_thresh with K_avg on probs ~= target_k."""
    lo, hi = 0.0, 1.0
    best = (1.0, float(np.mean(router.route_probs(probs, 1.0).k)))
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        kavg = float(np.mean(router.route_probs(probs, mid).k))
        if abs(kavg - target_k) < abs(best[1] - target_k):
            best = (mid, kavg)
        if abs(kavg - target_k) <= tol:
            break
        if kavg < target_k:
            lo = mid
        else:
            hi = mid
    return best


# --------------------------------------------------------------------------------------
# MoE layer simulator
# --------------------------------------------------------------------------------------
def silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-x))


class MoELayerSim:
    """n_shared shared + E routed SwiGLU experts with a softmax router (NumPy, FP64)."""

    def __init__(self, hidden: int = 256, inter: int = 176, n_routed: int = N_ROUTED,
                 n_shared: int = N_SHARED, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.hidden, self.inter = hidden, inter
        self.n_routed, self.n_shared = n_routed, n_shared
        s_in = 1.0 / math.sqrt(hidden)
        s_dn = 1.0 / math.sqrt(inter)
        mk = lambda o, i, s: rng.normal(0.0, s, size=(o, i))
        self.Wg = mk(n_routed, hidden, s_in)
        self.E_gate = mk(n_routed * inter, hidden, s_in).reshape(n_routed, inter, hidden)
        self.E_up = mk(n_routed * inter, hidden, s_in).reshape(n_routed, inter, hidden)
        self.E_down = mk(n_routed * hidden, inter, s_dn).reshape(n_routed, hidden, inter)
        sh = inter * max(n_shared, 1)
        self.S_gate = mk(sh, hidden, s_in)
        self.S_up = mk(sh, hidden, s_in)
        self.S_down = mk(hidden, sh, 1.0 / math.sqrt(sh))

    def router_logits(self, x: np.ndarray) -> np.ndarray:
        return x @ self.Wg.T

    def expert(self, e: int, x: np.ndarray) -> np.ndarray:
        return (silu(x @ self.E_gate[e].T) * (x @ self.E_up[e].T)) @ self.E_down[e].T

    def shared(self, x: np.ndarray) -> np.ndarray:
        return (silu(x @ self.S_gate.T) * (x @ self.S_up.T)) @ self.S_down.T

    def forward(self, x: np.ndarray, routing: RoutingResult,
                include_shared: bool = True) -> np.ndarray:
        """Dispatch ONLY the active K_t experts of each token."""
        x = np.atleast_2d(x)
        out = np.zeros((x.shape[0], self.hidden))
        for t in range(x.shape[0]):
            inds, w = routing.active(t)
            acc = np.zeros(self.hidden)
            for e, wi in zip(inds, w):
                acc += wi * self.expert(int(e), x[t])
            out[t] = acc
        if include_shared and self.n_shared:
            out += self.shared(x)
        return out

    def forward_padded_static_shape(self, x: np.ndarray, routing: RoutingResult) -> np.ndarray:
        """Padded reference: always iterate k_max slots (inactive weight 0). Numerically
        equal to forward(); on hardware a padded path would still READ k_max experts."""
        x = np.atleast_2d(x)
        out = np.zeros((x.shape[0], self.hidden))
        for t in range(x.shape[0]):
            for j in range(routing.inds.shape[1]):
                e = int(routing.inds[t, j])
                if e < 0:
                    continue
                out[t] += routing.weights[t, j] * self.expert(e, x[t])
        if self.n_shared:
            out += self.shared(x)
        return out

    @staticmethod
    def expert_bytes(k: float, hidden: int = HIDDEN, inter: int = MOE_INTERMEDIATE,
                     n_moe_layers: int = N_MOE_LAYERS, bpw: float = BPW) -> float:
        """Exact DS-V2-Lite routed-expert DRAM bytes per token for k experts per layer."""
        return k * n_moe_layers * 3 * hidden * inter * bpw / 8.0


# --------------------------------------------------------------------------------------
# Synthetic router-probability regimes
# --------------------------------------------------------------------------------------
REGIMES = ("peaked", "mixed", "flat")


def make_router_probs(regime: str, n_tokens: int, n_experts: int = N_ROUTED,
                      seed: int = 0) -> np.ndarray:
    """Synthetic router distributions with controllable entropy.

    peaked : confident tokens - 1-3 strongly dominant experts.
    mixed  : heterogeneous stream - per-token temperature log-uniform in [0.35, 2.2],
             35% of tokens get 2 boosted experts.
    flat   : uncertain tokens - near-uniform router output (logit std 0.35).
    SYNTHETIC stand-ins only; real DeepSeek-V2-Lite router statistics must be measured
    on M1 (bench_m1_mlx.py --dump-router).
    """
    rng = np.random.default_rng(seed)
    if regime == "peaked":
        logits = rng.normal(0.0, 1.0, size=(n_tokens, n_experts))
        for t in range(n_tokens):
            m = int(rng.integers(1, 4))
            idx = rng.choice(n_experts, size=m, replace=False)
            logits[t, idx] += rng.uniform(3.0, 6.0, size=m)
    elif regime == "flat":
        logits = rng.normal(0.0, 0.35, size=(n_tokens, n_experts))
    elif regime == "mixed":
        base = rng.normal(0.0, 1.0, size=(n_tokens, n_experts))
        temp = np.exp(rng.uniform(math.log(0.35), math.log(2.2), size=(n_tokens, 1)))
        logits = base / temp
        boost = rng.random(n_tokens) < 0.35
        for t in np.where(boost)[0]:
            idx = rng.choice(n_experts, size=2, replace=False)
            logits[t, idx] += rng.uniform(1.5, 4.0, size=2)
    else:
        raise ValueError(f"unknown regime {regime}")
    return softmax(logits, axis=-1)


def router_entropy(probs: np.ndarray) -> np.ndarray:
    p = np.clip(probs, 1e-300, 1.0)
    return -np.sum(p * np.log(p), axis=-1)


# --------------------------------------------------------------------------------------
# Quality metrics (CPU simulation proxies - NOT AL-4 held-out measurements)
# --------------------------------------------------------------------------------------
def cosine_rows(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    na = np.linalg.norm(a, axis=-1)
    nb = np.linalg.norm(b, axis=-1)
    return np.sum(a * b, axis=-1) / np.maximum(na * nb, 1e-300)


def rel_l2_rows(a: np.ndarray, ref: np.ndarray) -> np.ndarray:
    return np.linalg.norm(a - ref, axis=-1) / np.maximum(np.linalg.norm(ref, axis=-1), 1e-300)


def kl_rows(p_logits: np.ndarray, q_logits: np.ndarray) -> np.ndarray:
    """KL(softmax(p) || softmax(q)) per row."""
    lp = np.log(np.clip(softmax(p_logits), 1e-300, 1.0))
    lq = np.log(np.clip(softmax(q_logits), 1e-300, 1.0))
    return np.sum(np.exp(lp) * (lp - lq), axis=-1)


class LogitProxyHead:
    """Fixed random unembedding over a residual-style input, used only as a proxy for
    next-token logits in the CPU simulation."""

    def __init__(self, hidden: int, vocab: int = 2048, seed: int = 1234):
        rng = np.random.default_rng(seed)
        self.W = rng.normal(0.0, 1.0 / math.sqrt(hidden), size=(hidden, vocab))

    def __call__(self, residual_in: np.ndarray, moe_out: np.ndarray) -> np.ndarray:
        return (residual_in + moe_out) @ self.W


# --------------------------------------------------------------------------------------
# Byte / traffic accounting (exact, analytical - bounds.md convention)
# --------------------------------------------------------------------------------------
BYTES_PER_PARAM = BPW / 8.0
EXPERT_PARAMS = 3 * HIDDEN * MOE_INTERMEDIATE                  # 8,650,752
EXPERT_BYTES = EXPERT_PARAMS * BYTES_PER_PARAM                  # 4,866,048
ROUTED_TOPK_BYTES = TOP_K * N_MOE_LAYERS * EXPERT_BYTES         # 759,103,488

FIXED_BYTES = (                  # everything except routed experts and KV
    209_018_880    # MLA projections x27
    + 37_822_464   # dense MLP layer 0
    + 253_034_496  # shared experts x26
    + 1_916_928    # routers x26
    + 117_964_800  # LM head
    + 1_152        # embedding lookup (1 row)
    + 263_296      # norms FP16
)  # = 620,022,016
KV_PER_CTX_TOKEN_DECOMPRESSED = 27 * 5120 * 2   # 276,480
KV_PER_CTX_TOKEN_LATENT = 27 * 576 * 2          # 31,104

BASELINES = {
    "DS_2K_decompressed": (2048, KV_PER_CTX_TOKEN_DECOMPRESSED),
    "DS_4K_decompressed": (4096, KV_PER_CTX_TOKEN_DECOMPRESSED),
    "DS_2K_latent_mla": (2048, KV_PER_CTX_TOKEN_LATENT),
    "DS_4K_latent_mla": (4096, KV_PER_CTX_TOKEN_LATENT),
}


def routed_bytes(k_avg: float) -> float:
    return k_avg * N_MOE_LAYERS * EXPERT_BYTES


def bytes_per_token(ctx: int, kv_per_ctx_token: int, k_avg: float = TOP_K) -> float:
    return FIXED_BYTES + routed_bytes(k_avg) + ctx * kv_per_ctx_token


def traffic_table(k_avg: float = 3.0) -> Dict[str, Dict[str, float]]:
    """Exact analytical per-token traffic and byte-bound caps.

    cap = B_base / B_new - 1 at unchanged achieved bandwidth (bounds.md convention).
    incremental = gain of adding #5 on top of the same KV layout.
    vs_decompressed_baseline = gain relative to the mlx-lm decompressed-KV baseline.
    """
    out: Dict[str, Dict[str, float]] = {}
    dec_base = {c: bytes_per_token(c, KV_PER_CTX_TOKEN_DECOMPRESSED, TOP_K) for c in (2048, 4096)}
    for name, (ctx, kv) in BASELINES.items():
        base = bytes_per_token(ctx, kv, TOP_K)
        new = bytes_per_token(ctx, kv, k_avg)
        out[name] = {
            "context": ctx,
            "kv_bytes": ctx * kv,
            "baseline_bytes_per_token": base,
            "adaptive_bytes_per_token": new,
            "routed_bytes_static": routed_bytes(TOP_K),
            "routed_bytes_adaptive": routed_bytes(k_avg),
            "routed_bytes_saved": routed_bytes(TOP_K) - routed_bytes(k_avg),
            "routed_share_of_baseline": routed_bytes(TOP_K) / base,
            "incremental_cap": base / new - 1.0,
            "vs_decompressed_baseline": dec_base[ctx] / new - 1.0,
        }
    return out


# --------------------------------------------------------------------------------------
# Routing simulation sweep
# --------------------------------------------------------------------------------------
def k_histogram(k: np.ndarray, k_max: int = TOP_K) -> Dict[str, float]:
    k = np.asarray(k)
    T = len(k)
    return {f"K={j}": float(np.sum(k == j)) / T for j in range(1, k_max + 1)}


def evaluate_routing(layer: MoELayerSim, x: np.ndarray, probs: np.ndarray,
                     adaptive: AdaptiveTopKRouter, p_thresh, head: LogitProxyHead,
                     static: Optional[StaticTopKRouter] = None) -> Dict[str, object]:
    static = static or StaticTopKRouter()
    rs = static.route_probs(probs)
    ra = adaptive.route_probs(probs, p_thresh)
    ys = layer.forward(x, rs, include_shared=True)
    ya = layer.forward(x, ra, include_shared=True)
    ys_r = layer.forward(x, rs, include_shared=False)
    ya_r = layer.forward(x, ra, include_shared=False)
    ls = head(x, ys)
    la = head(x, ya)
    kl = kl_rows(ls, la)
    top1 = float(np.mean(np.argmax(ls, axis=-1) == np.argmax(la, axis=-1)))
    p_sorted = np.take_along_axis(probs, np.argsort(-probs, axis=-1, kind="stable")[:, :TOP_K], -1)
    cum = np.cumsum(p_sorted, axis=-1)
    retained = cum[np.arange(len(ra.k)), ra.k - 1] / cum[:, -1]
    l2 = rel_l2_rows(ya, ys)
    cos = cosine_rows(ya, ys)
    kavg = ra.k_avg
    return {
        "n_tokens": int(len(ra.k)),
        "mean_router_entropy_nats": float(np.mean(router_entropy(probs))),
        "K_avg": kavg,
        "K_hist": k_histogram(ra.k),
        "retained_top6_mass_mean": float(np.mean(retained)),
        "moe_out_rel_l2_mean": float(np.mean(l2)),
        "moe_out_rel_l2_p95": float(np.percentile(l2, 95)),
        "moe_out_cosine_mean": float(np.mean(cos)),
        "moe_out_cosine_min": float(np.min(cos)),
        "routed_only_rel_l2_mean": float(np.mean(rel_l2_rows(ya_r, ys_r))),
        "routed_only_cosine_mean": float(np.mean(cosine_rows(ya_r, ys_r))),
        "logit_KL_proxy_mean": float(np.mean(kl)),
        "logit_KL_proxy_p95": float(np.percentile(kl, 95)),
        "top1_preservation_proxy": top1,
        "routed_bytes_per_token": routed_bytes(kavg),
        "routed_bytes_saved_per_token": routed_bytes(TOP_K) - routed_bytes(kavg),
        "routed_bytes_saved_fraction": 1.0 - kavg / TOP_K,
    }


def run_sweep(n_tokens: int = 1024, target_k: float = 3.0, seed: int = 0,
              hidden: int = 256, inter: int = 176, mass_mode: str = "topk",
              renorm: str = "none", use_ema: bool = True) -> Dict[str, object]:
    """Calibrate on the mixed regime, evaluate all regimes at that threshold, plus an
    online EMA-controlled pass over a regime-shifting stream."""
    layer = MoELayerSim(hidden=hidden, inter=inter, seed=seed + 7)
    head = LogitProxyHead(hidden)
    adaptive = AdaptiveTopKRouter(mass_mode=mass_mode, renorm=renorm)
    static = StaticTopKRouter()

    data = {}
    for i, reg in enumerate(REGIMES):
        x = np.random.default_rng(seed + 100 + i).normal(0.0, 1.0, size=(n_tokens, hidden))
        # router probabilities are generated independently of x so entropy is controlled
        probs = make_router_probs(reg, n_tokens, seed=seed + 200 + i)
        data[reg] = (x, probs)

    p_cal = make_router_probs("mixed", n_tokens, seed=seed + 400)
    thr, k_cal = calibrate_threshold(adaptive, p_cal, target_k)

    results: Dict[str, object] = {
        "provenance": PROVENANCE,
        "config": {"n_tokens": n_tokens, "target_k": target_k, "mass_mode": mass_mode,
                   "renorm": renorm, "sim_hidden": hidden, "sim_intermediate": inter,
                   "seed": seed},
        "calibration": {"regime": "mixed", "p_thresh": thr, "K_avg_calibration": k_cal},
        "fixed_threshold": {},
        "hardware_timings": "PENDING_M1",
    }
    for reg in REGIMES:
        x, probs = data[reg]
        results["fixed_threshold"][reg] = evaluate_routing(layer, x, probs, adaptive, thr, head, static)

    x, probs = data["mixed"]
    r1 = adaptive.route_probs(probs, 1.0)
    rs = static.route_probs(probs)
    results["pthresh_1_equals_static"] = bool(np.array_equal(r1.inds, rs.inds)
                                             and np.array_equal(r1.weights, rs.weights))

    abl_mode = "preserve_norm" if renorm == "none" else "none"
    abl = AdaptiveTopKRouter(mass_mode=mass_mode, renorm=abl_mode)
    results["ablation_renorm"] = abl_mode
    results["ablation_other_renorm_mixed"] = evaluate_routing(layer, x, probs, abl, thr, head, static)

    sweep = []
    for t in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0):
        m = evaluate_routing(layer, x, probs, adaptive, t, head, static)
        sweep.append({"p_thresh": t, "K_avg": m["K_avg"],
                      "moe_out_cosine_mean": m["moe_out_cosine_mean"],
                      "moe_out_rel_l2_mean": m["moe_out_rel_l2_mean"],
                      "logit_KL_proxy_mean": m["logit_KL_proxy_mean"],
                      "top1_preservation_proxy": m["top1_preservation_proxy"],
                      "K_hist": m["K_hist"]})
    results["threshold_sweep_mixed"] = sweep

    if use_ema:
        stream = ["peaked"] * 300 + ["mixed"] * 300 + ["flat"] * 300 + ["mixed"] * 300
        ctrl = EMAThresholdController(target_k=target_k)
        ks = []
        pools = {reg: data[reg][1] for reg in REGIMES}
        rng = np.random.default_rng(seed + 500)
        for reg in stream:
            p = pools[reg][rng.integers(0, n_tokens)][None, :]
            kt = float(adaptive.route_probs(p, ctrl.thr).k[0])
            ks.append(kt)
            ctrl.update(kt)
        ks = np.array(ks)
        seg = {}
        for reg in REGIMES:
            idx = [j for j, s in enumerate(stream) if s == reg]
            seg[reg] = float(np.mean(ks[idx]))
        results["ema_controller"] = {
            "stream": "peaked*300, mixed*300, flat*300, mixed*300",
            "K_avg_overall": float(np.mean(ks)),
            "K_avg_second_half": float(np.mean(ks[len(ks) // 2:])),
            "K_avg_by_regime_in_stream": seg,
            "final_p_thresh": ctrl.thr,
            "K_hist": k_histogram(ks.astype(np.int64)),
            "stationary_per_regime": {},
        }
        for reg in REGIMES:
            c = EMAThresholdController(target_k=target_k)
            kk = []
            pool = pools[reg]
            for step in range(1500):
                p = pool[step % n_tokens][None, :]
                kt = int(adaptive.route_probs(p, c.thr).k[0])
                kk.append(kt)
                c.update(float(kt))
            results["ema_controller"]["stationary_per_regime"][reg] = {
                "K_avg_last_1000": float(np.mean(kk[-1000:])), "final_p_thresh": c.thr}

    results["traffic"] = traffic_table(target_k)
    results["traffic_at_measured_mixed_K_avg"] = traffic_table(
        float(results["fixed_threshold"]["mixed"]["K_avg"]))
    return results


def _fmt(v) -> str:
    if isinstance(v, float):
        return f"{v:.5g}"
    return str(v)


def print_summary(res: Dict[str, object]) -> None:
    print("Candidate #5 Adaptive Top-K MoE - CPU routing simulation (synthetic router regimes)")
    print(f"provenance: origin={PROVENANCE['origin']} mechanism_novel={PROVENANCE['mechanism_novel']} "
          f"hardware_timings={PROVENANCE['hardware_timings']}")
    cal = res["calibration"]
    print(f"calibration: regime={cal['regime']} p_thresh={cal['p_thresh']:.4f} "
          f"K_avg={cal['K_avg_calibration']:.4f}")
    print(f"p_thresh=1.0 equals static top-6 (indices+weights identical): {res['pthresh_1_equals_static']}")
    hdr = ("regime", "H(nats)", "K_avg", "retain", "relL2", "cos", "cos_min", "KLproxy", "top1", "savedMB")
    print("  ".join(f"{h:>8}" for h in hdr))
    for reg, m in res["fixed_threshold"].items():
        row = (reg, m["mean_router_entropy_nats"], m["K_avg"], m["retained_top6_mass_mean"],
               m["moe_out_rel_l2_mean"], m["moe_out_cosine_mean"], m["moe_out_cosine_min"],
               m["logit_KL_proxy_mean"], m["top1_preservation_proxy"],
               m["routed_bytes_saved_per_token"] / 1e6)
        print("  ".join(f"{_fmt(v):>8}" for v in row))
        print(" " * 10 + "K_hist: " + ", ".join(f"{k}:{v:.3f}" for k, v in m["K_hist"].items()))
    a = res["ablation_other_renorm_mixed"]
    print(f"ablation renorm={res['ablation_renorm']} (mixed): relL2={a['moe_out_rel_l2_mean']:.4f} "
          f"cos={a['moe_out_cosine_mean']:.4f} KLproxy={a['logit_KL_proxy_mean']:.5f} "
          f"top1={a['top1_preservation_proxy']:.4f}")
    print("threshold sweep (mixed):")
    for s in res["threshold_sweep_mixed"]:
        print(f"  p={s['p_thresh']:.2f} K_avg={s['K_avg']:.3f} cos={s['moe_out_cosine_mean']:.4f} "
              f"relL2={s['moe_out_rel_l2_mean']:.4f} KLproxy={s['logit_KL_proxy_mean']:.5f} "
              f"top1={s['top1_preservation_proxy']:.4f}")
    if "ema_controller" in res:
        e = res["ema_controller"]
        print(f"EMA controller (shifting stream): K_avg overall={e['K_avg_overall']:.4f} "
              f"second half={e['K_avg_second_half']:.4f} final p_thresh={e['final_p_thresh']:.4f}")
        for reg, v in e["stationary_per_regime"].items():
            print(f"  EMA stationary {reg:>6}: K_avg(last 1000)={v['K_avg_last_1000']:.4f} "
                  f"p_thresh={v['final_p_thresh']:.4f}")
    print("analytical byte traffic (K_avg = 3.0):")
    for name, t in res["traffic"].items():
        print(f"  {name:>22}: base={t['baseline_bytes_per_token']/1e9:.6f} GB  "
              f"new={t['adaptive_bytes_per_token']/1e9:.6f} GB  saved={t['routed_bytes_saved']/1e6:.2f} MB  "
              f"routed_share={100*t['routed_share_of_baseline']:.2f}%  "
              f"incremental_cap=+{100*t['incremental_cap']:.2f}%  "
              f"vs_decompressed=+{100*t['vs_decompressed_baseline']:.2f}%")
    print("hardware tok/s: PENDING_M1")


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Candidate #5 adaptive top-K MoE CPU simulation")
    ap.add_argument("--tokens", type=int, default=1024)
    ap.add_argument("--target-k", type=float, default=3.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mass-mode", choices=("topk", "full"), default="topk")
    ap.add_argument("--renorm", choices=("preserve_norm", "none"), default="none")
    ap.add_argument("--json", type=str, default=None, help="write full results JSON here")
    args = ap.parse_args(argv)
    res = run_sweep(n_tokens=args.tokens, target_k=args.target_k, seed=args.seed,
                    mass_mode=args.mass_mode, renorm=args.renorm)
    print_summary(res)
    if args.json:
        with open(args.json, "w") as f:
            json.dump(res, f, indent=2)
        print(f"wrote {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
