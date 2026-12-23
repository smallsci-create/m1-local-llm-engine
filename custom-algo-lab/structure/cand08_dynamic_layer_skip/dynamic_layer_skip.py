#!/usr/bin/env python3
"""Candidate #8 - Dynamic Layer Skipping (zero-retraining, true skipping) - CPU prototype.

Wave 5 Custom Algorithm Lab, Module A3, Structure Inventor (AL-3).
Primary target : DeepSeek-V2-Lite-Chat-4bit-mlx (27 layers: 0 dense, 1..26 MoE, hidden 2048)
Secondary ref  : Qwen3-8B-4bit (36 layers, hidden 4096)

What this module contains
-------------------------
1. Exact byte-traffic model (LayerSkipInstrumentation) reproducing bounds.md section 4.8 for
   DS (decompressed KV and latent/#9 KV) and Qwen at 2K and 4K, with per-mode accounting for
   the KV-coherence strategies.
2. DynamicLayerSkipGate: zero-retraining per-token gates
     - residual_norm : predicted relative residual delta ||dh_l|| / ||h_l|| (per-layer EMA,
                       optionally modulated per token by the incoming residual change)
     - cosine        : ShortGPT-style angular redundancy cos(h_l, h_{l-1}) (per-layer EMA,
                       optionally modulated per token by the incoming cosine)
   plus an online PI/EMA threshold controller that locks the skip rate onto
   target_skip_rate * n_layers skipped layers per token, and protected boundary layers.
3. KV-coherence strategies, implemented in a NumPy pre-norm decoder stack with paged,
   compacting per-layer KV caches:
     - kv_omit             : skipped (token, layer) writes no KV; later queries never see it
     - kv_lightweight_proj : skipped (token, layer) writes its KV from the layer input
                             (DS: kv_a latent + RoPE key only) and skips attention + FFN/MoE
     - kv_stale_copy       : skipped (token, layer) copies the KV of the latest earlier
                             position stored in that layer and skips attention + FFN/MoE
4. A NumPy mirror of the mlx-lm 0.32.2 decode loop (LayerSkipRuntime) that the MLX/Metal
   benchmark (bench_m1_mlx.py) reuses, so the control flow benchmarked on M1 is the one
   tested here on CPU.

No hardware timing is produced anywhere in this file. All M1 timings are PENDING_M1.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

# --------------------------------------------------------------------------------------
# Exact byte model (ground truth: bounds.md sections 1.2, 2.1, 2.2, 4.8, A9.1)
# --------------------------------------------------------------------------------------
BPW = 4.5  # MLX 4-bit affine, group 64: 32 B payload + fp16 scale + fp16 bias


def _wb(params: float) -> float:
    """Weight bytes at 4.5 bpw."""
    return params * BPW / 8.0


@dataclass(frozen=True)
class ModelBytes:
    name: str
    n_layers: int
    n_skip_target: int
    layer_weight_bytes: Tuple[float, ...]      # per layer: projections + FFN/experts + router
    kv_bytes_per_ctx_token: Tuple[float, ...]  # per layer, primary KV layout
    fixed_bytes: float                         # LM head + embedding row + norms (all layers)
    kv_layout: str
    kv_write_weight_bytes: Tuple[float, ...]   # weights needed to produce this token's KV entry
    norms_per_layer: float

    def baseline_bytes(self, ctx: int) -> float:
        return (sum(self.layer_weight_bytes) + self.fixed_bytes
                + ctx * sum(self.kv_bytes_per_ctx_token))


def ds_model(latent_kv: bool = False) -> ModelBytes:
    mla = _wb(13_762_560)                     # q + kv_a + kv_b + o per layer
    dense_mlp = _wb(3 * 2048 * 10944)         # layer 0
    shared = _wb(449_839_104 / 26)            # 2 shared experts
    routed = _wb(1_349_517_312 / 26)          # top-6 of 64 routed experts
    router = _wb(3_407_872 / 26)
    moe_layer = mla + shared + routed + router
    dense_layer = mla + dense_mlp
    lw = tuple([dense_layer] + [moe_layer] * 26)
    kv = tuple([(576 if latent_kv else 5120) * 2] * 27)
    fixed = _wb(209_715_200) + _wb(2048) + 263_296
    kva = _wb(1_179_648)
    kvb = _wb(2_097_152)
    # latent cache stores kv_a output directly; decompressed cache also expands via kv_b
    kvw = tuple([kva if latent_kv else kva + kvb] * 27)
    return ModelBytes("DeepSeek-V2-Lite-Chat-4bit-mlx" + (" [latent MLA KV #9]" if latent_kv else " [decompressed KV]"),
                      27, 7, lw, kv, fixed, "latent" if latent_kv else "decompressed", kvw,
                      263_296 / 27)


def qwen_model() -> ModelBytes:
    attn = _wb(1_509_949_440 / 36)
    ffn = _wb(5_435_817_984 / 36)
    lw = tuple([attn + ffn] * 36)
    kv = tuple([2 * 8 * 128 * 2] * 36)
    fixed = _wb(622_329_856) + _wb(4096) + 616_448
    kvw = tuple([_wb(2 * 1024 * 4096)] * 36)   # k_proj + v_proj
    return ModelBytes("Qwen3-8B-4bit", 36, 9, lw, kv, fixed, "gqa", kvw, 616_448 / 36)


KV_MODES = ("kv_omit", "kv_lightweight_proj", "kv_stale_copy")


class LayerSkipInstrumentation:
    """Exact per-token decode byte accounting for a skip pattern.

    skip_frac[l] = fraction of decoded tokens for which layer l is skipped.
    full_len[l]  = KV length the layer would hold without skipping (context).

    Modes (bytes read for one decoded token):
      kv_omit            : skipped layer reads nothing. Each layer's stored KV holds only the
                           positions that executed it, so a layer executed at this token reads
                           (1 - skip_frac[l]) * full_len[l] entries (compacted paged cache).
      kv_lightweight_proj: skipped layer reads only its KV-entry projection weights (DS latent:
                           kv_a; DS decompressed: kv_a + kv_b; Qwen: k_proj + v_proj) and writes
                           the entry; it reads no KV. Executed layers read the full KV length.
      kv_stale_copy      : skipped layer copies an earlier entry (no weights, no KV read); the
                           copied entry is stored, so executed layers read the full KV length.

    The prefill of a prompt is not re-accounted: prompt positions are assumed computed by the
    full stack (every prompt position present in every layer), as in bounds.md.
    """

    def __init__(self, model: ModelBytes):
        self.m = model

    def account(self, ctx: int, skip_frac: Sequence[float], mode: str = "kv_omit") -> Dict[str, float]:
        if mode not in KV_MODES:
            raise ValueError(mode)
        m = self.m
        sf = np.asarray(skip_frac, dtype=np.float64)
        if sf.shape != (m.n_layers,):
            raise ValueError("skip_frac length mismatch")
        base = m.baseline_bytes(ctx)
        w = np.asarray(m.layer_weight_bytes)
        kv = np.asarray(m.kv_bytes_per_ctx_token) * ctx
        kvw = np.asarray(m.kv_write_weight_bytes)
        exec_frac = 1.0 - sf
        weights_read = float(np.sum(exec_frac * w))
        if mode == "kv_omit":
            # executed layers read only stored (executed) positions
            kv_read = float(np.sum(exec_frac * kv * exec_frac))
            extra_w = 0.0
        else:
            kv_read = float(np.sum(exec_frac * kv))
            extra_w = float(np.sum(sf * kvw)) if mode == "kv_lightweight_proj" else 0.0
        total = weights_read + extra_w + kv_read + m.fixed_bytes
        base_kv = float(np.sum(kv))
        return {
            "baseline_bytes": base,
            "bytes_per_token": total,
            "weights_read": weights_read + extra_w,
            "kv_read": kv_read,
            "bytes_saved": base - total,
            "byte_share_saved": (base - total) / base,
            "decode_cap": base / total - 1.0,   # byte-bound ceiling, NOT a measured speedup
            "kv_slots_fraction": (kv_read / base_kv) if base_kv else 1.0,
            "mode": mode,
        }

    @staticmethod
    def static_pattern(n_layers: int, skipped: Sequence[int]) -> List[float]:
        f = [0.0] * n_layers
        for l in skipped:
            f[l] = 1.0
        return f

    def bounds_reproduction(self, ctx: int) -> Dict[str, float]:
        """bounds.md 4.8 convention: a fixed set of layers skipped for every token, each skipped
        layer reads neither its weights nor its KV slice."""
        m = self.m
        if m.n_layers == 27:
            skipped = list(range(1, 8))          # 7 MoE layers
        else:
            skipped = list(range(1, 10))         # 9 layers
        r = self.account(ctx, self.static_pattern(m.n_layers, skipped), "kv_omit")
        r["skipped_layers"] = skipped
        r["skipped_bytes"] = r["bytes_saved"]
        return r

    @staticmethod
    def skip_histogram(skip_counts: Sequence[int], n_tokens: int) -> List[float]:
        return [c / max(1, n_tokens) for c in skip_counts]


# --------------------------------------------------------------------------------------
# Quality metrics
# --------------------------------------------------------------------------------------
def _log_softmax(x: np.ndarray) -> np.ndarray:
    x = x - x.max(axis=-1, keepdims=True)
    return x - np.log(np.exp(x).sum(axis=-1, keepdims=True))


def kl_rows(p_logits: np.ndarray, q_logits: np.ndarray) -> np.ndarray:
    """KL(p || q) per row, p = baseline."""
    lp, lq = _log_softmax(p_logits), _log_softmax(q_logits)
    return np.sum(np.exp(lp) * (lp - lq), axis=-1)


def quality_metrics(base_logits: np.ndarray, cand_logits: np.ndarray,
                    base_hidden: np.ndarray, cand_hidden: np.ndarray,
                    targets: np.ndarray) -> Dict[str, float]:
    """base/cand_logits: [N, V] next-token logits; hidden: [N, D] final hidden; targets: [N]."""
    dkl = kl_rows(base_logits, cand_logits)
    top1 = float(np.mean(np.argmax(base_logits, -1) == np.argmax(cand_logits, -1)))
    bn = base_hidden / (np.linalg.norm(base_hidden, axis=-1, keepdims=True) + 1e-12)
    cn = cand_hidden / (np.linalg.norm(cand_hidden, axis=-1, keepdims=True) + 1e-12)
    cos = float(np.mean(np.sum(bn * cn, axis=-1)))
    l2 = float(np.mean(np.linalg.norm(cand_hidden - base_hidden, axis=-1)
                       / (np.linalg.norm(base_hidden, axis=-1) + 1e-12)))
    idx = np.arange(len(targets))
    nll_b = float(np.mean(-_log_softmax(base_logits)[idx, targets]))
    nll_c = float(np.mean(-_log_softmax(cand_logits)[idx, targets]))
    ppl_b, ppl_c = math.exp(nll_b), math.exp(nll_c)
    return {
        "D_KL": float(np.mean(dkl)),
        "D_KL_p95": float(np.percentile(dkl, 95)),
        "top1_agreement": top1,
        "cosine_final_hidden": cos,
        "rel_l2_drift": l2,
        "ppl_proxy_baseline": ppl_b,
        "ppl_proxy_candidate": ppl_c,
        "dPPL": ppl_c / ppl_b - 1.0,
    }


KILL = {"D_KL": 0.035, "top1_agreement": 0.88, "dPPL": 0.03}


def kill_threshold_check(q: Dict[str, float]) -> Dict[str, bool]:
    return {"D_KL_ok": q["D_KL"] <= KILL["D_KL"],
            "top1_ok": q["top1_agreement"] >= KILL["top1_agreement"],
            "dPPL_ok": q["dPPL"] <= KILL["dPPL"]}


# --------------------------------------------------------------------------------------
# Gate
# --------------------------------------------------------------------------------------
@dataclass
class GateConfig:
    n_layers: int
    gate: str = "cosine"               # "cosine" | "residual_norm"
    target_skip_rate: float = 0.25     # fraction of ALL layers (bounds.md convention)
    protect_first: int = 1             # layer 0 never skipped
    protect_last: int = 1              # final k_end layers never skipped
    calib_tokens: int = 32
    kp: float = 0.25
    ki: float = 0.02
    ema_beta: float = 0.9
    per_token_modulation: bool = True
    max_skip_per_token: Optional[int] = None
    fixed_threshold: Optional[float] = None   # disable controller, use this threshold


class DynamicLayerSkipGate:
    """Zero-retraining per-token layer-skip gate with an online threshold controller.

    Decision for layer l of token t is taken on entry to layer l, from quantities that are
    already available (no extra layer compute):
      residual_norm : s = ema_delta[l] * (incoming_change / ema_incoming_change[l])
                      skip if s < tau          (small predicted update = redundant)
      cosine        : s = 1 - (1 - ema_cos[l]) * (incoming_ang / ema_incoming_ang[l])
                      skip if s > tau          (high angular redundancy)
    ema_delta[l] = EMA of ||h_l - h_{l-1}|| / ||h_{l-1}|| over executions of layer l
    ema_cos[l]   = EMA of cos(h_l, h_{l-1}) over executions of layer l
    Statistics are updated only when the layer executes (skipped layers give no observation).

    Controller (per token, after the stack):
      e = target_skip_count - skipped_this_token
      cosine   : tau -= kp * e + ki * I      (lower tau -> more skips)
      residual : tau += kp * e + ki * I
      with tau expressed in units of the spread (std) of eligible layer scores; I clipped.
    """

    def __init__(self, cfg: GateConfig):
        if cfg.gate not in ("cosine", "residual_norm"):
            raise ValueError(cfg.gate)
        self.cfg = cfg
        L = cfg.n_layers
        self.protected = np.zeros(L, dtype=bool)
        self.protected[: cfg.protect_first] = True
        if cfg.protect_last > 0:
            self.protected[L - cfg.protect_last:] = True
        self.eligible = ~self.protected
        self.n_eligible = int(self.eligible.sum())
        self.target_count = cfg.target_skip_rate * L
        self.ema_delta = np.full(L, np.nan)
        self.ema_cos = np.full(L, np.nan)
        self.ema_in_change = np.full(L, np.nan)
        self.ema_in_ang = np.full(L, np.nan)
        self.tau_u: Optional[float] = None      # threshold in score units
        self.integral = 0.0
        self.tokens_seen = 0
        self.calib_scores: List[np.ndarray] = []
        self.skip_counts = np.zeros(L, dtype=np.int64)
        self.tokens_counted = 0
        self.rate_ema: Optional[float] = None
        self.history: List[int] = []

    # -- statistics ----------------------------------------------------------------
    def _ema(self, arr, l, v):
        b = self.cfg.ema_beta
        arr[l] = v if np.isnan(arr[l]) else b * arr[l] + (1 - b) * v

    def observe_execution(self, l: int, h_in: np.ndarray, h_out: np.ndarray) -> None:
        d = float(np.linalg.norm(h_out - h_in) / (np.linalg.norm(h_in) + 1e-12))
        c = _cos(h_out, h_in)
        self._ema(self.ema_delta, l, d)
        self._ema(self.ema_cos, l, c)

    def layer_scores(self, incoming_change: np.ndarray, incoming_ang: np.ndarray) -> np.ndarray:
        L = self.cfg.n_layers
        s = np.zeros(L)
        for l in range(L):
            if self.cfg.gate == "residual_norm":
                base = self.ema_delta[l]
                if np.isnan(base):
                    s[l] = np.inf
                    continue
                if self.cfg.per_token_modulation and not np.isnan(self.ema_in_change[l]) \
                        and self.ema_in_change[l] > 0:
                    base = base * incoming_change[l] / self.ema_in_change[l]
                s[l] = base
            else:
                base = self.ema_cos[l]
                if np.isnan(base):
                    s[l] = -np.inf
                    continue
                if self.cfg.per_token_modulation and not np.isnan(self.ema_in_ang[l]) \
                        and self.ema_in_ang[l] > 0:
                    red = (1.0 - base) * incoming_ang[l] / self.ema_in_ang[l]
                    s[l] = 1.0 - red
                else:
                    s[l] = base
        return s

    def update_incoming(self, l: int, incoming_change: float, incoming_ang: float) -> None:
        self._ema(self.ema_in_change, l, incoming_change)
        self._ema(self.ema_in_ang, l, incoming_ang)

    # -- decision ------------------------------------------------------------------
    @property
    def calibrating(self) -> bool:
        return self.tokens_seen < self.cfg.calib_tokens

    def decide(self, l: int, score: float, skipped_so_far: int) -> bool:
        if self.protected[l] or self.calibrating:
            return False
        if self.cfg.fixed_threshold is None and self.tau_u is None:
            return False
        tau = self.cfg.fixed_threshold if self.cfg.fixed_threshold is not None else self.tau_u
        if self.cfg.max_skip_per_token is not None and skipped_so_far >= self.cfg.max_skip_per_token:
            return False
        if self.cfg.gate == "residual_norm":
            return bool(score < tau)
        return bool(score > tau)

    def _score_spread(self) -> float:
        vals = self.ema_cos[self.eligible] if self.cfg.gate == "cosine" else self.ema_delta[self.eligible]
        vals = vals[~np.isnan(vals)]
        sd = float(np.std(vals)) if vals.size > 1 else 1.0
        return sd if sd > 1e-9 else 1e-3

    def _init_threshold(self) -> None:
        """Set tau so that the expected number of skipped eligible layers equals target_count,
        using the calibration-token score distribution."""
        S = np.array(self.calib_scores)  # [T, L]
        elig = S[:, self.eligible]
        # For each candidate count k, fraction of eligible scores beyond the k-th order statistic
        flat = np.sort(elig.reshape(-1))
        frac = min(1.0, self.target_count / self.n_eligible)
        if self.cfg.gate == "cosine":
            # skip if s > tau: tau = (1-frac) quantile
            self.tau_u = float(np.quantile(flat, 1.0 - frac))
        else:
            self.tau_u = float(np.quantile(flat, frac))

    def end_token(self, skipped_layers: Sequence[int], scores: Optional[np.ndarray], count: bool = True) -> None:
        k = len(skipped_layers)
        if self.calibrating and scores is not None:
            self.calib_scores.append(np.array(scores, dtype=np.float64))
        self.tokens_seen += 1
        if self.tokens_seen == self.cfg.calib_tokens and self.cfg.fixed_threshold is None:
            self._init_threshold()
        if count:
            for l in skipped_layers:
                self.skip_counts[l] += 1
            self.tokens_counted += 1
            self.history.append(k)
        if (not self.calibrating) and self.cfg.fixed_threshold is None and self.tau_u is not None:
            e = (self.target_count - k) / max(1.0, self.target_count)
            self.integral = float(np.clip(self.integral + e, -20.0, 20.0))
            step = (self.cfg.kp * e + self.cfg.ki * self.integral) * self._score_spread()
            if self.cfg.gate == "cosine":
                self.tau_u -= step
            else:
                self.tau_u += step
        r = k / self.cfg.n_layers
        self.rate_ema = r if self.rate_ema is None else 0.95 * self.rate_ema + 0.05 * r

    # -- reporting -----------------------------------------------------------------
    def skip_rate(self) -> float:
        return float(self.skip_counts.sum() / max(1, self.tokens_counted) / self.cfg.n_layers)

    def per_layer_skip_rate(self) -> List[float]:
        return (self.skip_counts / max(1, self.tokens_counted)).tolist()


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / ((np.linalg.norm(a) * np.linalg.norm(b)) + 1e-12))


# --------------------------------------------------------------------------------------
# KV-coherence aware cache (paged, compacting)
# --------------------------------------------------------------------------------------
class LayerKVCache:
    """Per-layer KV store with explicit slot accounting.

    positions[i] = sequence position of slot i. In kv_omit a skipped (token, layer) owns no
    slot, so the cache is physically compacted; attention simply reads every stored slot with
    position <= query position (slots are appended in position order).
    """

    def __init__(self):
        self.k: List[np.ndarray] = []
        self.v: List[np.ndarray] = []
        self.positions: List[int] = []

    def append(self, pos: int, k: np.ndarray, v: np.ndarray) -> None:
        self.k.append(k)
        self.v.append(v)
        self.positions.append(pos)

    def copy_latest_before(self, pos: int) -> bool:
        if not self.k:
            return False
        self.append(pos, self.k[-1].copy(), self.v[-1].copy())
        return True

    def __len__(self) -> int:
        return len(self.k)

    def arrays(self) -> Tuple[np.ndarray, np.ndarray]:
        return np.stack(self.k), np.stack(self.v)


# --------------------------------------------------------------------------------------
# NumPy pre-norm decoder stack with realistic layer-wise residual profile
# --------------------------------------------------------------------------------------
@dataclass
class StackSpec:
    n_layers: int
    d: int = 128
    n_heads: int = 4
    ffn_mult: int = 2
    vocab: int = 512
    seed: int = 8
    moe: bool = False            # DS-like: layer 0 dense, others MoE (top-2 of 8 toy experts)
    n_experts: int = 8
    top_k: int = 2


def residual_profile(n_layers: int) -> np.ndarray:
    """Target relative residual magnitude per layer: heavy early/late, flatter (smaller) middle."""
    x = np.linspace(0.0, 1.0, n_layers)
    prof = 0.35 + 0.9 * (np.abs(x - 0.5) / 0.5) ** 1.5
    return prof


class NumpyDecoderStack:
    def __init__(self, spec: StackSpec):
        self.spec = spec
        rng = np.random.default_rng(spec.seed)
        d, L = spec.d, spec.n_layers
        self.rng = rng
        self.emb = rng.normal(0, 1.0, (spec.vocab, d))
        self.pos_scale = 1.0
        prof = residual_profile(L)
        self.profile = prof
        self.layers = []
        for l in range(L):
            g = prof[l]
            lay = {
                "ln1": np.ones(d), "ln2": np.ones(d),
                "wq": rng.normal(0, d ** -0.5, (d, d)),
                "wk": rng.normal(0, d ** -0.5, (d, d)),
                "wv": rng.normal(0, d ** -0.5, (d, d)),
                "wo": rng.normal(0, d ** -0.5, (d, d)) * math.sqrt(g),
            }
            h = d * spec.ffn_mult
            if spec.moe and l > 0:
                lay["experts"] = [(rng.normal(0, d ** -0.5, (d, h)),
                                   rng.normal(0, h ** -0.5, (h, d)) * math.sqrt(g))
                                  for _ in range(spec.n_experts)]
                lay["router"] = rng.normal(0, d ** -0.5, (d, spec.n_experts))
            else:
                lay["w1"] = rng.normal(0, d ** -0.5, (d, h))
                lay["w2"] = rng.normal(0, h ** -0.5, (h, d)) * math.sqrt(g)
            self.layers.append(lay)
        self.lnf = np.ones(d)
        self.wu = rng.normal(0, d ** -0.5, (d, spec.vocab))
        # fixed random rotary-free positional signal added to embeddings
        self.pos = rng.normal(0, 0.3, (8192, d))

    # -- primitives ----------------------------------------------------------------
    @staticmethod
    def rmsnorm(x, w, eps=1e-6):
        return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps) * w

    def embed(self, tok: int, pos: int) -> np.ndarray:
        return self.emb[tok] + self.pos[pos]

    def kv_entry(self, l: int, h: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        lay = self.layers[l]
        x = self.rmsnorm(h, lay["ln1"])
        return x @ lay["wk"], x @ lay["wv"]

    def attention(self, l: int, h: np.ndarray, cache: LayerKVCache) -> np.ndarray:
        lay = self.layers[l]
        H = self.spec.n_heads
        d = self.spec.d
        dh = d // H
        x = self.rmsnorm(h, lay["ln1"])
        q = (x @ lay["wq"]).reshape(H, dh)
        K, V = cache.arrays()
        K = K.reshape(-1, H, dh)
        V = V.reshape(-1, H, dh)
        att = np.einsum("hd,nhd->hn", q, K) / math.sqrt(dh)
        att = att - att.max(axis=-1, keepdims=True)
        p = np.exp(att)
        p /= p.sum(axis=-1, keepdims=True)
        o = np.einsum("hn,nhd->hd", p, V).reshape(d)
        return o @ lay["wo"]

    def ffn(self, l: int, h: np.ndarray) -> np.ndarray:
        lay = self.layers[l]
        x = self.rmsnorm(h, lay["ln2"])
        if "experts" in lay:
            logits = x @ lay["router"]
            idx = np.argsort(-logits)[: self.spec.top_k]
            w = np.exp(logits[idx] - logits[idx].max())
            w /= w.sum()
            out = np.zeros_like(h)
            for wi, e in zip(w, idx):
                w1, w2 = lay["experts"][e]
                z = x @ w1
                z = z / (1.0 + np.exp(-z)) * z  # SiLU
                out += wi * (z @ w2)
            return out
        z = x @ lay["w1"]
        z = z / (1.0 + np.exp(-z)) * z
        return z @ lay["w2"]

    def head(self, h: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        hf = self.rmsnorm(h, self.lnf)
        return hf @ self.wu, hf


# --------------------------------------------------------------------------------------
# Runtime: prefill + decode with the gate (NumPy mirror of the mlx-lm decode loop)
# --------------------------------------------------------------------------------------
class LayerSkipRuntime:
    """Token-by-token forward through the stack.

    Prefill: full stack for every prompt token (gate only observes statistics).
    Decode: for each generated token and each layer, the gate decides on entry; a skipped
    layer performs neither attention nor FFN/MoE (h_out = h_in) and applies the KV mode.
    """

    def __init__(self, stack: NumpyDecoderStack, gate: Optional[DynamicLayerSkipGate],
                 kv_mode: str = "kv_omit"):
        if kv_mode not in KV_MODES:
            raise ValueError(kv_mode)
        self.stack = stack
        self.gate = gate
        self.kv_mode = kv_mode
        self.caches = [LayerKVCache() for _ in range(stack.spec.n_layers)]
        self.pos = 0
        self.decode_skip_counts = np.zeros(stack.spec.n_layers, dtype=np.int64)
        self.decode_tokens = 0
        self.slots_written = np.zeros(stack.spec.n_layers, dtype=np.int64)
        self.decode_positions: List[int] = []

    def _layer(self, l: int, h: np.ndarray, pos: int, skip: bool) -> np.ndarray:
        cache = self.caches[l]
        st = self.stack
        if not skip:
            k, v = st.kv_entry(l, h)
            cache.append(pos, k, v)
            h = h + st.attention(l, h, cache)
            h = h + st.ffn(l, h)
            return h
        # skipped: no attention, no FFN/MoE
        if self.kv_mode == "kv_omit":
            pass                                   # no write, no slot
        elif self.kv_mode == "kv_lightweight_proj":
            k, v = st.kv_entry(l, h)               # KV from layer input only
            cache.append(pos, k, v)
        elif self.kv_mode == "kv_stale_copy":
            # copy the latest stored entry; if the layer holds nothing yet, compute the
            # entry (KV-projection weights) so coverage stays complete
            if not cache.copy_latest_before(pos):
                k, v = st.kv_entry(l, h)
                cache.append(pos, k, v)
        return h

    def forward_token(self, tok: int, decode: bool, force_skip: Optional[Sequence[int]] = None,
                      count_gate: bool = True):
        st = self.stack
        pos = self.pos
        h = st.embed(tok, pos)
        L = st.spec.n_layers
        skipped: List[int] = []
        prev_h = None
        in_change = np.zeros(L)
        in_ang = np.zeros(L)
        # incoming residual change at layer l: ||h_in[l] - h_in[l-1]|| / ||h_in[l-1]||
        h_prev_in = None
        scores_used = np.zeros(L)
        for l in range(L):
            if h_prev_in is None:
                in_change[l] = 1.0
                in_ang[l] = 1.0
            else:
                in_change[l] = float(np.linalg.norm(h - h_prev_in) / (np.linalg.norm(h_prev_in) + 1e-12))
                in_ang[l] = 1.0 - _cos(h, h_prev_in)
            h_in = h
            skip = False
            if decode and force_skip is not None:
                skip = (l in force_skip) and not (self.gate is not None and self.gate.protected[l])
            elif decode and self.gate is not None:
                sc = self.gate.layer_scores(in_change, in_ang)
                scores_used = sc
                skip = self.gate.decide(l, sc[l], len(skipped))
                if not self.gate.protected[l]:
                    self.gate.update_incoming(l, in_change[l], in_ang[l])
            if skip:
                skipped.append(l)
            h = self._layer(l, h, pos, skip)
            if (not skip) and self.gate is not None:
                self.gate.observe_execution(l, h_in, h)
            h_prev_in = h_in
        if self.gate is not None:
            if decode and force_skip is None:
                self.gate.end_token(skipped, scores_used, count=count_gate)
            elif not decode:
                # prefill: observe scores for calibration, never skip
                sc = self.gate.layer_scores(in_change, in_ang)
                if self.gate.calibrating:
                    self.gate.calib_scores.append(np.array(sc))
                    self.gate.tokens_seen += 1
                    if self.gate.tokens_seen == self.gate.cfg.calib_tokens and \
                            self.gate.cfg.fixed_threshold is None:
                        self.gate._init_threshold()
        if decode:
            self.decode_tokens += 1
            self.decode_positions.append(pos)
            for l in skipped:
                self.decode_skip_counts[l] += 1
        self.pos += 1
        logits, hf = st.head(h)
        return logits, hf, skipped

    def prefill(self, tokens: Sequence[int]):
        out = None
        for t in tokens:
            out = self.forward_token(int(t), decode=False)
        return out

    def cache_lengths(self) -> List[int]:
        return [len(c) for c in self.caches]


# --------------------------------------------------------------------------------------
# Simulation driver
# --------------------------------------------------------------------------------------
def make_corpus(vocab: int, n_seq: int, length: int, seed: int = 1234) -> np.ndarray:
    """Synthetic token stream with learnable structure (order-2 Markov mixture), so the toy
    stack's next-token distribution is non-trivial and quality deltas are meaningful."""
    rng = np.random.default_rng(seed)
    T = rng.dirichlet(np.full(vocab, 0.3), size=vocab)   # T[a] = P(next | prev)
    seqs = np.zeros((n_seq, length), dtype=np.int64)
    for s in range(n_seq):
        a = rng.integers(vocab)
        b = rng.integers(vocab)
        seqs[s, 0], seqs[s, 1] = a, b
        for i in range(2, length):
            p = 0.7 * T[b] + 0.3 * T[a]
            c = rng.choice(vocab, p=p / p.sum())
            seqs[s, i] = c
            a, b = b, c
    return seqs


def run_simulation(n_layers: int, gate_kind: str = "cosine", kv_mode: str = "kv_omit",
                   moe: bool = False, target: float = 0.25, n_seq: int = 6,
                   prompt_len: int = 48, decode_len: int = 64, seed: int = 8,
                   per_token_modulation: bool = True, fixed_threshold: Optional[float] = None,
                   controller: bool = True, collect_profile: bool = False) -> Dict:
    spec = StackSpec(n_layers=n_layers, seed=seed, moe=moe)
    corpus = make_corpus(spec.vocab, n_seq, prompt_len + decode_len + 1)
    base_logits, cand_logits, base_h, cand_h, targets = [], [], [], [], []
    gates: List[DynamicLayerSkipGate] = []
    skip_counts = np.zeros(n_layers, dtype=np.int64)
    n_dec = 0
    slot_ratio = np.zeros(n_layers)
    nan_found = False
    profile_delta = np.zeros(n_layers)
    profile_cos = np.zeros(n_layers)
    profile_n = 0
    for s in range(n_seq):
        seq = corpus[s]
        cfg = GateConfig(n_layers=n_layers, gate=gate_kind, target_skip_rate=target,
                         calib_tokens=prompt_len, per_token_modulation=per_token_modulation,
                         fixed_threshold=fixed_threshold)
        if not controller and fixed_threshold is None:
            pass
        gate = DynamicLayerSkipGate(cfg)
        st_b = NumpyDecoderStack(spec)
        st_c = NumpyDecoderStack(spec)
        rt_b = LayerSkipRuntime(st_b, None, kv_mode)
        rt_c = LayerSkipRuntime(st_c, gate, kv_mode)
        lb = rt_b.prefill(seq[:prompt_len])
        lc = rt_c.prefill(seq[:prompt_len])
        if not controller and fixed_threshold is None:
            gate.cfg.fixed_threshold = gate.tau_u   # freeze calibrated threshold
        for i in range(decode_len):
            pos_tok = int(seq[prompt_len + i])
            nxt = int(seq[prompt_len + i + 1])
            lgb, hb, _ = rt_b.forward_token(pos_tok, decode=True)
            lgc, hc, skipped = rt_c.forward_token(pos_tok, decode=True)
            if not (np.all(np.isfinite(lgc)) and np.all(np.isfinite(hc))):
                nan_found = True
            base_logits.append(lgb); cand_logits.append(lgc)
            base_h.append(hb); cand_h.append(hc); targets.append(nxt)
        if controller is False and fixed_threshold is None:
            pass
        skip_counts += rt_c.decode_skip_counts
        n_dec += rt_c.decode_tokens
        slot_ratio += np.array(rt_c.cache_lengths()) / np.array(rt_b.cache_lengths())
        gates.append(gate)
    q = quality_metrics(np.array(base_logits), np.array(cand_logits), np.array(base_h),
                        np.array(cand_h), np.array(targets))
    per_layer = (skip_counts / max(1, n_dec)).tolist()
    return {
        "n_layers": n_layers, "gate": gate_kind, "kv_mode": kv_mode,
        "skip_rate": float(skip_counts.sum() / max(1, n_dec) / n_layers),
        "mean_skipped_layers_per_token": float(skip_counts.sum() / max(1, n_dec)),
        "per_layer_skip_rate": per_layer,
        "protected_skipped": int(skip_counts[0] + skip_counts[-1]),
        "decode_tokens": n_dec,
        "quality": q,
        "kill_check_surrogate": kill_threshold_check(q),
        "nan_found": nan_found,
        "cache_len_ratio_vs_full": (slot_ratio / n_seq).tolist(),
        "final_tau": [g.tau_u for g in gates],
    }


def measure_residual_profile(n_layers: int, moe: bool = False, seed: int = 8,
                             prompt_len: int = 48, decode_len: int = 64) -> Dict[str, List[float]]:
    spec = StackSpec(n_layers=n_layers, seed=seed, moe=moe)
    corpus = make_corpus(spec.vocab, 2, prompt_len + decode_len + 1)
    dsum = np.zeros(n_layers); csum = np.zeros(n_layers); n = 0
    for s in range(2):
        st = NumpyDecoderStack(spec)
        rt = LayerSkipRuntime(st, None)
        seq = corpus[s]
        rt.prefill(seq[:prompt_len])
        for i in range(decode_len):
            h = st.embed(int(seq[prompt_len + i]), rt.pos)
            for l in range(n_layers):
                h_in = h
                h = rt._layer(l, h, rt.pos, False)
                dsum[l] += np.linalg.norm(h - h_in) / (np.linalg.norm(h_in) + 1e-12)
                csum[l] += _cos(h, h_in)
            rt.pos += 1
            n += 1
    return {"rel_residual_delta": (dsum / n).tolist(), "cos_out_in": (csum / n).tolist()}


if __name__ == "__main__":
    import json
    out = {}
    for name, mk, ctxs in (("DS_decompressed", lambda: ds_model(False), (2048, 4096)),
                           ("DS_latent", lambda: ds_model(True), (2048, 4096)),
                           ("Qwen", qwen_model, (2048, 4096))):
        inst = LayerSkipInstrumentation(mk())
        for c in ctxs:
            r = inst.bounds_reproduction(c)
            out[f"{name}@{c}"] = {k: r[k] for k in ("baseline_bytes", "bytes_per_token", "skipped_bytes",
                                                    "byte_share_saved", "decode_cap")}
    print(json.dumps(out, indent=2))
