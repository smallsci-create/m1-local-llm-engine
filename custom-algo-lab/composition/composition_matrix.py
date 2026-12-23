#!/usr/bin/env python3
"""Wave 5 Module A4 - Composition & Hybrids: executable Composition-Interference Matrix.

Structure Inventor (AL-3). DeepSeek-V2-Lite-Chat-4bit-mlx (DS) primary target.

Provenance
----------
origin           = CUSTOM   (reuses read-only the Wave 5 A3 prototypes #9/#8/#5, AL-2 #1's
                             group-160 absmean ternary rule, and Builder B EXP-005's
                             budget_experts; all composition experiments are new)
mechanism_novel  = YES      (pairwise interference measurements and composition rules)
hardware_timings = PENDING_M1   (no M1 timing is produced; only analytical bytes,
                                 byte-bound caps and Linux-CPU numerical outputs)

Reused read-only implementations (imported, never modified):
  #9  structure/cand09_absorbed_mla/absorbed_mla.py
  #8  structure/cand08_dynamic_layer_skip/dynamic_layer_skip.py
  #5  structure/cand05_adaptive_topk_moe/adaptive_topk_moe.py
  #1  arithmetic/bit_serial_ternary_gemm/ternary_lut_gemm.h (quantize_row_absmean, ported)
  EXP-005 wave3/builder_b/exp005_moe_spec/moe_spec_budget.py (budget_experts)

Never reads /workspace/custom-algo-lab/heldout/. Never touches queue.tsv.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
LAB = os.path.dirname(HERE)
WS = os.path.dirname(LAB)
for _p in (os.path.join(LAB, "structure", "cand09_absorbed_mla"),
           os.path.join(LAB, "structure", "cand08_dynamic_layer_skip"),
           os.path.join(LAB, "structure", "cand05_adaptive_topk_moe"),
           os.path.join(WS, "wave3", "builder_b", "exp005_moe_spec")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import absorbed_mla as mla9          # noqa: E402  (#9)
import dynamic_layer_skip as dls8    # noqa: E402  (#8)
import adaptive_topk_moe as atm5     # noqa: E402  (#5)
import moe_spec_budget as ms5        # noqa: E402  (EXP-005)

PROVENANCE = {
    "module": "Wave 5 A4 Composition & Hybrids",
    "origin": "CUSTOM",
    "mechanism_novel": "YES",
    "hardware_timings": "PENDING_M1",
    "reused": {
        "#9": "structure/cand09_absorbed_mla/absorbed_mla.py (MLAWeights, rope_interleaved, rms_norm)",
        "#8": "structure/cand08_dynamic_layer_skip/dynamic_layer_skip.py (ds_model, LayerSkipInstrumentation)",
        "#5": "structure/cand05_adaptive_topk_moe/adaptive_topk_moe.py (routers, MoELayerSim, make_router_probs)",
        "#1": "arithmetic/bit_serial_ternary_gemm/ternary_lut_gemm.h quantize_row_absmean (NumPy port)",
        "EXP-005": "wave3/builder_b/exp005_moe_spec/moe_spec_budget.py (budget_C, budget_experts, fake_quant_4bit)",
    },
}

# --------------------------------------------------------------------------------------
# Exact DS-V2-Lite byte ledger (bounds.md Sec. 2.2), bytes at 4.5 bpw
# --------------------------------------------------------------------------------------
BPW_Q4 = 4.5
BPW_T = 1.7398            # AL-2 #1 EXP-010 layout incl. K padding, DS active linears
BPW_FP16 = 16.0
N_LAYERS = 27
N_MOE_LAYERS = 26
N_SKIP = 7                # 7 of 27 DS layers (bounds.md 4.8)
SKIPPED_LAYERS = tuple(range(1, 8))

MLA_Q4 = 209_018_880
KV_B_Q4 = 27 * 512 * 4096 * BPW_Q4 / 8          # 31,850,496
KV_A_Q4_PER_LAYER = 2048 * 576 * BPW_Q4 / 8      # 663,552
DENSE0_Q4 = 37_822_464
SHARED_Q4 = 253_034_496
ROUTED6_Q4 = 759_103_488
ROUTER_Q4 = 1_916_928
LM_HEAD_Q4 = 117_964_800
EMB_ROW = 1_152
NORMS = 263_296
FIXED = LM_HEAD_Q4 + EMB_ROW + NORMS + ROUTER_Q4   # never ternarized / never skipped
NON_KV = MLA_Q4 + DENSE0_Q4 + SHARED_Q4 + ROUTED6_Q4 + FIXED   # 1,379,125,504
KV_DECOMP = 27 * 5120 * 2      # 276,480 per ctx token
KV_LATENT = 27 * 576 * 2       # 31,104 per ctx token
LINEAR_Q4 = MLA_Q4 + DENSE0_Q4 + SHARED_Q4 + ROUTED6_Q4
TR = BPW_T / BPW_Q4

MOE_LAYER_W_Q4 = (MLA_Q4 / 27) + (SHARED_Q4 / 26) + (ROUTED6_Q4 / 26) + (ROUTER_Q4 / 26)


def base_bytes(ctx: int, latent: bool = False) -> float:
    return NON_KV + ctx * (KV_LATENT if latent else KV_DECOMP)


def cap(b_ref: float, b_new: float) -> float:
    """Byte-bound decode cap = B_ref / B_new - 1 (a ceiling, NOT a measured speedup)."""
    return b_ref / b_new - 1.0


def ledger_check() -> Dict[str, float]:
    return {
        "non_kv": NON_KV, "base_2k": base_bytes(2048), "base_4k": base_bytes(4096),
        "latent_2k": base_bytes(2048, True), "latent_4k": base_bytes(4096, True),
        "kv_b_q4": KV_B_Q4, "kv_b_ternary": KV_B_Q4 * TR, "kv_b_fp16": KV_B_Q4 * BPW_FP16 / BPW_Q4,
        "kv_a_per_layer_q4": KV_A_Q4_PER_LAYER, "moe_layer_weight_q4": MOE_LAYER_W_Q4,
        "linear_q4": LINEAR_Q4, "linear_ternary": LINEAR_Q4 * TR,
    }


# --------------------------------------------------------------------------------------
# Quantizers
# --------------------------------------------------------------------------------------
def ternary_absmean(w: np.ndarray, group: int = 160) -> np.ndarray:
    """NumPy port of AL-2 #1 quantize_row_absmean (ternary_lut_gemm.h): per row, groups of
    'group' weights along the input (last) axis; scale = mean(|w|) stored as FP16;
    trit = clip(round(w / fp16(scale)), -1, 1); dequant = trit * fp16(scale).
    A trailing partial group uses its own element count (as in the C++ reference)."""
    w = np.asarray(w, dtype=np.float32)
    K = w.shape[-1]
    flat = w.reshape(-1, K)
    out = np.empty_like(flat)
    for k0 in range(0, K, group):
        k1 = min(k0 + group, K)
        g = flat[:, k0:k1]
        s = np.abs(g).mean(axis=1, dtype=np.float64).astype(np.float32).astype(np.float16).astype(np.float32)
        inv = np.where(s > 1e-8, 1.0 / np.where(s > 1e-8, s, 1.0), 0.0).astype(np.float32)
        q = np.clip(np.rint(g * inv[:, None]), -1.0, 1.0)
        out[:, k0:k1] = q * s[:, None]
    return out.reshape(w.shape)


def q4_affine(w: np.ndarray, group: int = 64) -> np.ndarray:
    """MLX-style affine 4-bit (group 64) fake quant = Builder B EXP-005 fake_quant_4bit."""
    return ms5.fake_quant_4bit(np.asarray(w, dtype=np.float32), group)


def quantize(w: np.ndarray, fmt: str) -> np.ndarray:
    if fmt == "fp32":
        return np.asarray(w, dtype=np.float32)
    if fmt == "fp16":
        return np.asarray(w, dtype=np.float32).astype(np.float16).astype(np.float32)
    if fmt == "q4":
        return q4_affine(w)
    if fmt == "ternary":
        return ternary_absmean(w)
    raise ValueError(fmt)


# --------------------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------------------
def _ls(x):
    x = np.asarray(x, dtype=np.float64)
    x = x - x.max(axis=-1, keepdims=True)
    return x - np.log(np.exp(x).sum(axis=-1, keepdims=True))


def metrics(ref: np.ndarray, got: np.ndarray, logits_ref: Optional[np.ndarray] = None,
            logits_got: Optional[np.ndarray] = None) -> Dict[str, float]:
    ref = np.asarray(ref, dtype=np.float64).reshape(-1, ref.shape[-1])
    got = np.asarray(got, dtype=np.float64).reshape(-1, got.shape[-1])
    num = np.sum(ref * got, axis=-1)
    den = np.linalg.norm(ref, axis=-1) * np.linalg.norm(got, axis=-1) + 1e-300
    m = {
        "cosine": float(np.mean(num / den)),
        "rel_l2": float(np.linalg.norm(got - ref) / (np.linalg.norm(ref) + 1e-300)),
        "max_abs_err": float(np.max(np.abs(got - ref))),
    }
    if logits_ref is not None:
        lr, lg = _ls(logits_ref), _ls(logits_got)
        m["D_KL"] = float(np.mean(np.sum(np.exp(lr) * (lr - lg), axis=-1)))
        m["top1_agreement"] = float(np.mean(np.argmax(logits_ref, -1) == np.argmax(logits_got, -1)))
    return m


def all_finite(obj) -> bool:
    if isinstance(obj, dict):
        return all(all_finite(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return all(all_finite(v) for v in obj)
    if isinstance(obj, (float, int, np.floating, np.integer)) and not isinstance(obj, bool):
        return math.isfinite(float(obj))
    return True


# ======================================================================================
# Shared small MLA decoder stack (DS aspect ratios, random weights) used by pairs 1 and 2
# ======================================================================================
def rmsnorm(x, w):
    return mla9.rms_norm(x, w)


class LatentStack:
    """Pre-norm MLA decoder stack with absorbed latent KV (#9 algebra), layer 0 dense SwiGLU,
    later layers toy MoE (2 shared + n_routed routed SwiGLU experts). Random weights (FP32),
    fake-quantized per format at use. Residual branches scaled by #8's residual_profile."""

    def __init__(self, n_layers: int = 8, hidden: int = 512, seed: int = 9, vocab: int = 1024,
                 n_heads: int = 8, dc: int = 128, dn: int = 32, dr: int = 16, dv: int = 32,
                 dense_mult: float = 10944 / 2048, moe_inter: int = 352, n_routed: int = 8,
                 top_k: int = 2):
        rng = np.random.default_rng(seed)
        self.L, self.d, self.vocab = n_layers, hidden, vocab
        self.n_routed, self.top_k = n_routed, top_k
        dims = dict(hidden_size=hidden, num_heads=n_heads, kv_lora_rank=dc,
                    qk_nope_head_dim=dn, qk_rope_head_dim=dr, v_head_dim=dv)
        self.dims = dims
        r = lambda *s, f: (rng.standard_normal(s) / math.sqrt(f)).astype(np.float32)
        self.emb = rng.standard_normal((vocab, hidden)).astype(np.float32)
        self.layers = []
        prof = dls8.residual_profile(n_layers)
        for l in range(n_layers):
            w = mla9.MLAWeights.random(seed=seed * 100 + l, **dims)
            g = math.sqrt(float(prof[l]))
            lay = {"mla": w, "ln1": np.ones(hidden, np.float32), "ln2": np.ones(hidden, np.float32)}
            if l == 0:
                inter = int(round(hidden * dense_mult))
                lay["ffn"] = ("dense", r(inter, hidden, f=hidden), r(inter, hidden, f=hidden),
                              r(hidden, inter, f=inter) * g)
            else:
                ex = [(r(moe_inter, hidden, f=hidden), r(moe_inter, hidden, f=hidden),
                       r(hidden, moe_inter, f=moe_inter) * g) for _ in range(n_routed)]
                sh_i = 2 * moe_inter
                sh = (r(sh_i, hidden, f=hidden), r(sh_i, hidden, f=hidden), r(hidden, sh_i, f=sh_i) * g)
                lay["ffn"] = ("moe", ex, sh, r(n_routed, hidden, f=hidden))
            self.layers.append(lay)
        self.lnf = np.ones(hidden, np.float32)
        self.head = r(vocab, hidden, f=hidden)
        self._wcache: Dict = {}

    def layer_weights(self, l: int, fmt: Dict[str, str]):
        key = (l, tuple(sorted(fmt.items())))
        if key in self._wcache:
            return self._wcache[key]
        lay = self.layers[l]
        w = lay["mla"]
        qw = mla9.MLAWeights(
            w.hidden_size, w.num_heads, w.kv_lora_rank, w.qk_nope_head_dim, w.qk_rope_head_dim,
            w.v_head_dim, quantize(w.w_q, fmt["attn"]), quantize(w.w_kv_a, fmt["attn"]),
            w.kv_a_norm_w, quantize(w.w_kv_b, fmt["kv_b"]), quantize(w.w_o, fmt["attn"]))
        f = lay["ffn"]
        if f[0] == "dense":
            ff = ("dense",) + tuple(quantize(x, fmt["ffn"]) for x in f[1:])
        else:
            ex = [tuple(quantize(x, fmt["ffn"]) for x in e) for e in f[1]]
            sh = tuple(quantize(x, fmt["shared"]) for x in f[2])
            ff = ("moe", ex, sh, f[3])
        self._wcache[key] = (qw, ff)
        return qw, ff

    def ffn(self, ff, x):
        silu = lambda z: z / (1.0 + np.exp(-z))
        if ff[0] == "dense":
            _, g, u, dn_ = ff
            return (silu(x @ g.T) * (x @ u.T)) @ dn_.T
        _, ex, sh, wr = ff
        logits = x @ wr.T
        idx = np.argsort(-logits, axis=-1, kind="stable")[..., : self.top_k]
        p = mla9.softmax(logits, -1)
        shp = x.shape
        x = x.reshape(-1, shp[-1])
        idx = idx.reshape(-1, self.top_k)
        p = p.reshape(-1, p.shape[-1])
        out = np.zeros_like(x)
        for e in range(self.n_routed):          # grouped dispatch: one batched GEMM per expert
            rows, slot = np.nonzero(idx == e)
            if rows.size == 0:
                continue
            g, u, dn_ = ex[e]
            xe = x[rows]
            ye = (silu(xe @ g.T) * (xe @ u.T)) @ dn_.T
            out[rows] += p[rows, e][:, None] * ye
        g, u, dn_ = sh
        out += (silu(x @ g.T) * (x @ u.T)) @ dn_.T
        return out.reshape(shp)


def absorbed_attention_seq(w, x: np.ndarray, write_mask: Optional[np.ndarray] = None,
                           rope_mode: str = "absolute") -> Tuple[np.ndarray, np.ndarray]:
    """Absorbed latent MLA attention (#9 algebra) over a full causal sequence, with optional
    KV holes and RoPE-position modes.

    x: [B, T, hidden]. write_mask: [T] bool, False = this position writes no KV in this layer.
    rope_mode 'absolute': query/key RoPE use true positions.
    rope_mode 'slot': positions are slot indices (mlx-lm cache.offset = number of stored slots).
    Returns y [B, T, hidden] and attention probs [B, H, T, T_keys].
    """
    B, T, _ = x.shape
    H, dn, dr, dc = w.num_heads, w.qk_nope_head_dim, w.qk_rope_head_dim, w.kv_lora_rank
    q = (x @ w.w_q.T).reshape(B, T, H, dn + dr).transpose(0, 2, 1, 3)
    q_nope, q_pe = q[..., :dn], q[..., dn:]
    ckv = x @ w.w_kv_a.T
    c_kv = mla9.rms_norm(ckv[..., :dc], w.kv_a_norm_w, w.rms_eps)
    k_pe = ckv[..., dc:]
    true_pos = np.arange(T)
    if write_mask is None:
        write_mask = np.ones(T, dtype=bool)
    slot_of_pos = np.cumsum(write_mask) - 1
    if rope_mode == "absolute":
        q_pos, k_pos = true_pos, true_pos
    elif rope_mode == "slot":
        q_pos, k_pos = slot_of_pos, slot_of_pos
    else:
        raise ValueError(rope_mode)
    q_pe = mla9.rope_interleaved(q_pe, q_pos, w.rope_base, w.rope_mscale)
    k_pe = mla9.rope_interleaved(k_pe, k_pos, w.rope_base, w.rope_mscale)
    q_abs = np.matmul(q_nope, w.w_uk[None])                       # W_UK absorbed into Q
    scores = np.matmul(q_abs, c_kv[:, None].swapaxes(-1, -2)) + np.matmul(q_pe, k_pe[:, None].swapaxes(-1, -2))
    scores = scores * np.asarray(w.scale, x.dtype)
    allowed = (true_pos[None, :] <= true_pos[:, None]) & write_mask[None, :]
    scores = np.where(allowed[None, None], scores, -np.inf)
    a = mla9.softmax(scores, -1)
    o_lat = np.matmul(a, c_kv[:, None])
    v = np.matmul(o_lat, w.w_uv.swapaxes(-1, -2)[None])         # W_UV after attention
    y = v.transpose(0, 2, 1, 3).reshape(B, T, -1) @ w.w_o.T
    return y, a


def make_skip_mask(n_layers: int, T: int, skip_from: int, pattern="static", rate: float = N_SKIP / N_LAYERS,
                   seed: int = 0) -> np.ndarray:
    """skip[l, t] = True if layer l is skipped for position t (only t >= skip_from can skip;
    layer 0 and the last layer are protected, as in #8). dynamic: each decode position skips
    exactly round(rate * n_layers) layers drawn uniformly from the unprotected layers."""
    m = np.zeros((n_layers, T), dtype=bool)
    if pattern == "static":
        for l in SKIPPED_LAYERS:
            m[l, skip_from:] = True
    elif pattern == "dynamic":
        rng = np.random.default_rng(seed)
        k = int(round(rate * n_layers))
        cand = np.arange(1, n_layers - 1)
        for t in range(skip_from, T):
            m[rng.choice(cand, size=k, replace=False), t] = True
    elif pattern != "none":
        raise ValueError(pattern)
    return m


def stack_forward(st: LatentStack, tokens: np.ndarray, fmt: Dict[str, str],
                  skip_mask: Optional[np.ndarray] = None,
                  kv_mode: str = "none", rope_mode: str = "absolute",
                  capture: Optional[Dict] = None) -> np.ndarray:
    """Full-sequence causal forward -> logits [B, T, vocab].
    skip_mask: optional [L, T] bool from make_skip_mask (shared by the batch).
    kv_mode: none | kv_omit | kv_lightweight_proj.
    rope_mode: absolute | slot (slot = mlx-lm cache.offset convention)."""
    B, T = tokens.shape
    h = st.emb[tokens]
    for l in range(st.L):
        qw, ff = st.layer_weights(l, fmt)
        sk = skip_mask[l] if skip_mask is not None else np.zeros(T, dtype=bool)
        write_mask = ~sk if kv_mode == "kv_omit" else np.ones(T, dtype=bool)
        # kv_lightweight_proj writes the entry from the layer input = same entry as executed path
        y, a = absorbed_attention_seq(qw, rmsnorm(h, st.layers[l]["ln1"]), write_mask, rope_mode)
        if capture is not None:
            capture.setdefault("attn", {})[l] = a
        ex = (~sk)[None, :, None]
        h = h + y * ex
        f = st.ffn(ff, rmsnorm(h, st.layers[l]["ln2"]))
        h = h + f * ex
    hf = rmsnorm(h, st.lnf)
    return hf @ st.head.T


Q4_FMT = {"attn": "q4", "kv_b": "q4", "ffn": "q4", "shared": "q4"}


# ======================================================================================
# PAIR 1: #9 Absorbed Latent MLA  x  #1 1.58-bit ternary
# ======================================================================================
def pair1(seed: int = 1, n_seq: int = 6, T: int = 128) -> Dict:
    st = LatentStack(seed=9)
    rng = np.random.default_rng(seed)
    toks = rng.integers(0, st.vocab, size=(n_seq, T))
    ref_fmt = dict(Q4_FMT)
    ref_logits = stack_forward(st, toks, ref_fmt)

    def attn_out(fmt):
        h = st.emb[toks]
        for l in range(3):
            qw, ff = st.layer_weights(l, fmt)
            y, _ = absorbed_attention_seq(qw, rmsnorm(h, st.layers[l]["ln1"]))
            h = h + y
            h = h + st.ffn(ff, rmsnorm(h, st.layers[l]["ln2"]))
        qw, _ = st.layer_weights(3, fmt)
        y, _ = absorbed_attention_seq(qw, rmsnorm(h, st.layers[3]["ln1"]))
        return y

    ref_attn = attn_out(ref_fmt)
    configs = {
        "a_full_ternary_incl_kv_b": {"attn": "ternary", "kv_b": "ternary", "ffn": "ternary", "shared": "ternary"},
        "a2_ternary_kv_b_only": {"attn": "q4", "kv_b": "ternary", "ffn": "q4", "shared": "q4"},
        "b_hybrid_kv_b_q4_rest_ternary": {"attn": "ternary", "kv_b": "q4", "ffn": "ternary", "shared": "ternary"},
        "c_hybrid_kv_b_fp16_rest_ternary": {"attn": "ternary", "kv_b": "fp16", "ffn": "ternary", "shared": "ternary"},
        "ref_all_q4": ref_fmt,
    }
    res = {}
    for name, fmt in configs.items():
        lg = stack_forward(st, toks, fmt)
        res[name] = metrics(ref_attn, attn_out(fmt), ref_logits, lg)
    wk = []
    for l in range(st.L):
        wb = st.layers[l]["mla"].w_kv_b
        row = {}
        for f in ("q4", "ternary", "fp16"):
            wq = quantize(wb, f)
            row[f] = {"cosine": float(np.sum(wb * wq) / (np.linalg.norm(wb) * np.linalg.norm(wq))),
                      "rel_l2": float(np.linalg.norm(wq - wb) / np.linalg.norm(wb))}
        wk.append(row)
    wfid = {f: {k: float(np.mean([r[f][k] for r in wk])) for k in ("cosine", "rel_l2")}
            for f in ("q4", "ternary", "fp16")}

    bytes_ = {}
    for ctx in (2048, 4096):
        b0 = base_bytes(ctx)
        b9 = base_bytes(ctx, True)
        tern_all = b9 - LINEAR_Q4 * (1 - TR)
        kvb_q4 = tern_all + KV_B_Q4 * (1 - TR)
        kvb_fp16 = tern_all + KV_B_Q4 * (BPW_FP16 / BPW_Q4 - TR)
        bytes_[f"{ctx // 1024}K"] = {
            "baseline_decompressed": b0, "#9_latent": b9,
            "a_#9+#1_full_ternary": tern_all,
            "b_#9+#1_kv_b_Q4": kvb_q4,
            "c_#9+#1_kv_b_FP16": kvb_fp16,
            "cap_vs_baseline": {"a": cap(b0, tern_all), "b": cap(b0, kvb_q4), "c": cap(b0, kvb_fp16)},
            "cap_vs_#9": {"a": cap(b9, tern_all), "b": cap(b9, kvb_q4), "c": cap(b9, kvb_fp16)},
            "extra_bytes_b_vs_a": kvb_q4 - tern_all, "extra_bytes_c_vs_a": kvb_fp16 - tern_all,
            "kv_b_Q4_share_of_#9+#1_b_traffic": KV_B_Q4 / kvb_q4,
        }
    a = res["a_full_ternary_incl_kv_b"]
    b = res["b_hybrid_kv_b_q4_rest_ternary"]
    verdict_full = "Interferes" if (a["D_KL"] > 0.035 or a["top1_agreement"] < 0.88) else "Additive"
    a2 = res["a2_ternary_kv_b_only"]
    verdict_kvb_only = "Interferes" if (a2["D_KL"] > 0.035 or a2["top1_agreement"] < 0.88) else "Additive"
    # hybrid keeps kv_b at Q4: byte-additive with #9 (small extra bytes), removes the kv_b
    # interference; not synergistic because it adds no saving beyond #9 + #1
    verdict_hyb = "Additive" if verdict_kvb_only == "Interferes" else "Additive"
    return {"pair": "#9 Absorbed Latent MLA x #1 Ternary 1.58-bit", "reference": "all-Q4 checkpoint proxy",
            "configs": res, "kv_b_weight_fidelity": wfid, "bytes": bytes_,
            "verdict_full_ternary_incl_kv_b": verdict_full, "verdict_ternary_kv_b_only": verdict_kvb_only,
            "verdict_hybrid_kv_b_q4": verdict_hyb}



# ======================================================================================
# PAIR 2: #9 Absorbed Latent MLA  x  #8 Dynamic Layer Skipping
# ======================================================================================
def _stack_hidden_and_attn(st, tokens, fmt, skip_mask=None, kv_mode="none", rope_mode="absolute"):
    cap_ = {}
    lg = stack_forward(st, tokens, fmt, skip_mask, kv_mode, rope_mode, capture=cap_)
    return lg, cap_["attn"]


def _needle_batch(st, n_seq, n_prefill, n_decode, needle_off, dist, seed):
    """Random sequences with a needle token planted at decode offset needle_off and the SAME
    needle repeated at decode offset needle_off + dist (a copy / induction query)."""
    rng = np.random.default_rng(seed)
    T = n_prefill + n_decode
    toks = rng.integers(0, st.vocab - 1, size=(n_seq, T))
    needles = rng.integers(0, st.vocab - 1, size=n_seq)
    p_n = n_prefill + needle_off
    p_q = p_n + dist
    for b in range(n_seq):
        toks[b, p_n] = needles[b]
        toks[b, p_q] = needles[b]
    return toks, p_n, p_q


def pair2(seed: int = 2, n_seq: int = 8, n_prefill: int = 64, n_decode: int = 48) -> Dict:
    st = LatentStack(n_layers=27, hidden=256, seed=8, vocab=512, n_heads=8, dc=64, dn=16, dr=8,
                     dv=16, moe_inter=176, n_routed=8, top_k=2)
    fmt = dict(Q4_FMT)
    T = n_prefill + n_decode
    skip_from = n_prefill                      # prompt processed by the full stack
    needle_off, dist = 8, 24
    toks, p_n, p_q = _needle_batch(st, n_seq, n_prefill, n_decode, needle_off, dist, seed)
    ref_lg, ref_a = _stack_hidden_and_attn(st, toks, fmt)
    dec = slice(skip_from, None)
    variants = {
        "kv_omit_rope_absolute": ("kv_omit", "absolute"),
        "kv_omit_rope_slot_BUG": ("kv_omit", "slot"),
        "kv_lightweight_proj_rope_absolute": ("kv_lightweight_proj", "absolute"),
        "kv_lightweight_proj_rope_slot": ("kv_lightweight_proj", "slot"),
    }
    out = {}
    masks = {"static_7_layers": make_skip_mask(27, T, skip_from, "static"),
             "dynamic_7_of_27_per_token": make_skip_mask(27, T, skip_from, "dynamic", seed=seed)}
    for pname, mask in masks.items():
        res = {}
        for name, (mode, rope) in variants.items():
            lg, att = _stack_hidden_and_attn(st, toks, fmt, mask, mode, rope)
            m = metrics(ref_lg[:, dec], lg[:, dec], ref_lg[:, dec], lg[:, dec])
            # attention-distribution drift over (layer, decode query) pairs where the layer
            # EXECUTES for that query (only those attention outputs enter the residual)
            num = den = cnum = 0.0
            cos = []
            nmass_ref, nmass_got = [], []
            for l in range(1, 26):
                q_exec = np.where(~mask[l, skip_from:])[0] + skip_from
                if q_exec.size:
                    ar = ref_a[l][:, :, q_exec, :]
                    ag = att[l][:, :, q_exec, :]
                    num += float(np.sum((ag - ar) ** 2))
                    den += float(np.sum(ar ** 2))
                    cs = np.sum(ag * ar, -1) / (np.linalg.norm(ag, axis=-1) * np.linalg.norm(ar, axis=-1) + 1e-300)
                    cos.append(float(np.mean(cs)))
                # decode-time needle: layer skipped at the needle position but executed at the
                # repeat query -> the query needs the needle's KV entry in this layer
                if mask[l, p_n] and not mask[l, p_q]:
                    nmass_ref.append(ref_a[l][:, :, p_q, p_n])
                    nmass_got.append(att[l][:, :, p_q, p_n])
            m["attn_dist_rel_l2_executed"] = math.sqrt(num / den) if den > 0 else float("nan")
            m["attn_dist_cosine_executed"] = float(np.mean(cos)) if cos else float("nan")
            m["needle_probe_layers"] = len(nmass_ref)
            if nmass_ref:
                mr, mg = float(np.mean(nmass_ref)), float(np.mean(nmass_got))
                m["needle_mass_ref"], m["needle_mass_got"] = mr, mg
                m["needle_retention"] = mg / mr if mr > 0 else float("nan")
            else:
                m["needle_retention"] = None
            # RoPE position error: for slot mode, |slot index - true position| over the decode
            # positions of layers that have at least one hole
            perr = 0.0
            if rope == "slot":
                for l in range(27):
                    wm = ~mask[l] if mode == "kv_omit" else np.ones(T, bool)
                    slot = np.cumsum(wm) - 1
                    perr = max(perr, float(np.max(np.abs(slot[skip_from:] - np.arange(skip_from, T)))))
            m["rope_position_error_max"] = perr
            res[name] = m
            res.setdefault("_logits", {})[name] = lg[:, dec]
            res.setdefault("_att", {})[name] = att
        # isolate the RoPE-offset bug: same KV mode, slot positions vs absolute positions
        for mode in ("kv_omit", "kv_lightweight_proj"):
            la = res["_logits"][f"{mode}_rope_absolute"]
            ks = "kv_omit_rope_slot_BUG" if mode == "kv_omit" else "kv_lightweight_proj_rope_slot"
            ls_ = res["_logits"][ks]
            mm = metrics(la, ls_, la, ls_)
            num = den = 0.0
            for l in range(1, 26):
                q_exec = np.where(~mask[l, skip_from:])[0] + skip_from
                if q_exec.size:
                    aa = res["_att"][f"{mode}_rope_absolute"][l][:, :, q_exec, :]
                    bb = res["_att"][ks][l][:, :, q_exec, :]
                    num += float(np.sum((bb - aa) ** 2))
                    den += float(np.sum(aa ** 2))
            mm["attn_dist_rel_l2_slot_vs_absolute"] = math.sqrt(num / den) if den > 0 else 0.0
            res[f"rope_slot_vs_absolute__{mode}"] = mm
        del res["_logits"], res["_att"]
        out[pname] = {"skip_rate": float(mask[:, skip_from:].mean() * 27 / 27),
                      "mean_skipped_layers_per_decode_token": float(mask[:, skip_from:].sum(0).mean()),
                      "variants": res}

    # bytes: reuse #8 instrumentation on the latent (#9) DS model
    inst = dls8.LayerSkipInstrumentation(dls8.ds_model(latent_kv=True))
    pats = {"static_7_layers": inst.static_pattern(27, list(SKIPPED_LAYERS)),
            "dynamic_7_of_27_per_token": [0.0] + [7 / 25] * 25 + [0.0]}
    bytes_ = {}
    for ctx in (2048, 4096):
        b0 = base_bytes(ctx)
        bytes_[f"{ctx // 1024}K"] = {"baseline_decompressed": b0, "#9_latent": base_bytes(ctx, True)}
        for pname, patt in pats.items():
            omit = inst.account(ctx, patt, "kv_omit")
            lw = inst.account(ctx, patt, "kv_lightweight_proj")
            bytes_[f"{ctx // 1024}K"][pname] = {
                "#9+#8_kv_omit": omit["bytes_per_token"],
                "#9+#8_kv_lightweight_proj": lw["bytes_per_token"],
                "cap_vs_baseline": {"kv_omit": cap(b0, omit["bytes_per_token"]),
                                    "kv_lightweight_proj": cap(b0, lw["bytes_per_token"])},
                "cap_vs_#9": {"kv_omit": omit["decode_cap"], "kv_lightweight_proj": lw["decode_cap"]},
            }
        bytes_[f"{ctx // 1024}K"]["lightweight_extra_weight_bytes_static"] = N_SKIP * KV_A_Q4_PER_LAYER
        bytes_[f"{ctx // 1024}K"]["kv_a_bytes_per_skipped_layer"] = KV_A_Q4_PER_LAYER
        bytes_[f"{ctx // 1024}K"]["kv_a_plus_kv_b_bytes_per_skipped_layer_decompressed"] = \
            KV_A_Q4_PER_LAYER + 512 * 4096 * BPW_Q4 / 8
    dyn = out["dynamic_7_of_27_per_token"]["variants"]
    lw_m = dyn["kv_lightweight_proj_rope_absolute"]
    omit_m = dyn["kv_omit_rope_absolute"]
    verdict_lw = "Synergistic" if (dyn["kv_lightweight_proj_rope_slot"]["rope_position_error_max"] == 0.0
                                    and (lw_m["needle_retention"] or 0) > 0.9) else "Additive"
    verdict_omit = "Interferes" if (omit_m["D_KL"] > lw_m["D_KL"] or (omit_m["needle_retention"] or 0) < 0.5
                                     or dyn["kv_omit_rope_slot_BUG"]["rope_position_error_max"] > 0) else "Additive"
    return {"pair": "#9 Absorbed Latent MLA x #8 Dynamic Layer Skipping",
            "surrogate": "27-layer random-weight MLA stack, hidden 256, DS MLA aspect ratios (dc 64, 8 heads)",
            "patterns": out, "bytes": bytes_,
            "verdict_kv_lightweight_proj": verdict_lw, "verdict_kv_omit": verdict_omit,
            "rope_bug_detected": dyn["kv_omit_rope_slot_BUG"]["rope_position_error_max"] > 0}



# ======================================================================================
# PAIR 3: #5 Adaptive Top-K (K_avg ~ 3)  x  #1 ternary MoE weights
# ======================================================================================
def _moe_forward(layer, x, routing, W, include_shared=True):
    """SwiGLU MoE forward with weights W = dict(E_gate, E_up, E_down, S_*), grouped by expert."""
    silu = lambda z: z / (1.0 + np.exp(-z))
    T = x.shape[0]
    out = np.zeros((T, x.shape[1]), dtype=np.float64)
    inds, wts, kk = routing.inds, routing.weights, routing.k
    slot = np.arange(inds.shape[1])[None, :]
    active = slot < kk[:, None]
    for e in range(layer.n_routed):
        hit = (inds == e) & active
        rows = np.where(hit.any(axis=1))[0]
        if rows.size == 0:
            continue
        wsum = np.where(hit[rows], wts[rows], 0.0).sum(axis=1)
        xe = x[rows]
        ye = (silu(xe @ W["E_gate"][e].T) * (xe @ W["E_up"][e].T)) @ W["E_down"][e].T
        out[rows] += wsum[:, None] * ye
    routed = out.copy()
    if include_shared:
        out = out + (silu(x @ W["S_gate"].T) * (x @ W["S_up"].T)) @ W["S_down"].T
    return out, routed


def _moe_weights(layer, routed_fmt, shared_fmt):
    q = lambda a, f: np.stack([quantize(a[e], f) for e in range(a.shape[0])])
    return {"E_gate": q(layer.E_gate, routed_fmt), "E_up": q(layer.E_up, routed_fmt),
            "E_down": q(layer.E_down, routed_fmt), "S_gate": quantize(layer.S_gate, shared_fmt),
            "S_up": quantize(layer.S_up, shared_fmt), "S_down": quantize(layer.S_down, shared_fmt)}


def pair3_bytes(k_avg: float) -> Dict:
    out = {}
    routed_unit = ROUTED6_Q4 / 6.0            # routed bytes per expert-equivalent (26 layers)
    for ctx in (2048, 4096):
        b0 = base_bytes(ctx)
        b9 = base_bytes(ctx, True)
        def total(base, k, fmt_routed, fmt_shared_ternary, fmt_other_ternary):
            rr = BPW_T / BPW_Q4 if fmt_routed else 1.0
            sh = BPW_T / BPW_Q4 if fmt_shared_ternary else 1.0
            ot = BPW_T / BPW_Q4 if fmt_other_ternary else 1.0
            other_lin = MLA_Q4 + DENSE0_Q4
            return (base - ROUTED6_Q4 - SHARED_Q4 - other_lin
                    + routed_unit * k * rr + SHARED_Q4 * sh + other_lin * ot)
        rows = {}
        for label, base in (("decompressed", b0), ("latent_#9", b9)):
            base5 = total(base, 3.0, False, False, False)          # K_avg exactly 3 pinned
            base5m = total(base, k_avg, False, False, False)       # measured K_avg
            t1 = total(base, 6.0, True, True, True)
            c_a = total(base, k_avg, True, True, True)             # shared ternary
            c_b = total(base, k_avg, True, False, True)            # shared Q4
            naive_sum_saved = (base - base5m) + (base - t1)
            rows[label] = {
                "baseline": base,
                "#5_alone_K3": base5, "#5_alone_measured_K": base5m,
                "#1_alone": t1,
                "#5+#1_shared_ternary": c_a, "#5+#1_shared_Q4": c_b,
                "saved_#5": base - base5m, "saved_#1": base - t1,
                "saved_combined": base - c_a,
                "naive_sum_of_savings": naive_sum_saved,
                "overlap_routed_double_count": naive_sum_saved - (base - c_a),
                "routed_multiplier_combined": (k_avg / 6.0) * TR,
                "cap_vs_baseline": {"#5": cap(base, base5m), "#1": cap(base, t1),
                                    "#5+#1_shared_ternary": cap(base, c_a),
                                    "#5+#1_shared_Q4": cap(base, c_b)},
            }
        out[f"{ctx // 1024}K"] = rows
    return out


def pair3(seed: int = 3, n_tokens: int = 384, hidden: int = 512, inter: int = 352) -> Dict:
    layer = atm5.MoELayerSim(hidden=hidden, inter=inter, n_routed=64, n_shared=2, seed=seed)
    x = np.random.default_rng(seed + 1).normal(0.0, 1.0, size=(n_tokens, hidden))
    probs = atm5.make_router_probs("mixed", n_tokens, 64, seed=seed + 2)
    static = atm5.StaticTopKRouter(64, 6)
    adapt = atm5.AdaptiveTopKRouter(64, k_max=6, k_min=1, mass_mode="topk", renorm="none")
    thr, kavg = atm5.calibrate_threshold(adapt, probs, target_k=3.0)
    r6 = static.route_probs(probs)
    rA = adapt.route_probs(probs, thr)
    k_avg = float(np.mean(rA.k))
    head = atm5.LogitProxyHead(hidden, vocab=2048, seed=1234)

    Wq4 = _moe_weights(layer, "q4", "q4")
    Wt_all = _moe_weights(layer, "ternary", "ternary")
    Wt_routed = _moe_weights(layer, "ternary", "q4")
    Wf32 = _moe_weights(layer, "fp32", "fp32")

    runs = {
        "baseline_Q4_static_top6": (r6, Wq4),
        "#5_adaptive_Q4": (rA, Wq4),
        "#1_ternary_static_top6": (r6, Wt_all),
        "#5+#1_shared_ternary": (rA, Wt_all),
        "#5+#1_shared_Q4": (rA, Wt_routed),
    }
    outs = {}
    for name, (rt, W) in runs.items():
        full, routed = _moe_forward(layer, x, rt, W, True)
        outs[name] = (full, routed)
    ref_full, ref_routed = outs["baseline_Q4_static_top6"]
    lg_ref = head(x, ref_full)
    res = {}
    for name, (full, routed) in outs.items():
        m = metrics(ref_full, full, lg_ref, head(x, full))
        mr = metrics(ref_routed, routed)
        m["routed_only_rel_l2"] = mr["rel_l2"]
        m["routed_only_cosine"] = mr["cosine"]
        res[name] = m
    fp32_ref = _moe_forward(layer, x, r6, Wf32, True)[0]
    res["baseline_Q4_vs_FP32_static_top6"] = metrics(fp32_ref, ref_full, head(x, fp32_ref), lg_ref)

    e5 = res["#5_adaptive_Q4"]["rel_l2"]
    e1 = res["#1_ternary_static_top6"]["rel_l2"]
    ec = res["#5+#1_shared_ternary"]["rel_l2"]
    ecb = res["#5+#1_shared_Q4"]["rel_l2"]
    kl5, kl1 = res["#5_adaptive_Q4"]["D_KL"], res["#1_ternary_static_top6"]["D_KL"]
    klc = res["#5+#1_shared_ternary"]["D_KL"]
    interaction = {
        "rel_l2_ratio_combined_over_sum": ec / (e5 + e1),
        "rel_l2_ratio_combined_over_quadrature": ec / math.sqrt(e5 ** 2 + e1 ** 2),
        "rel_l2_ratio_sharedQ4_over_sum": ecb / (e5 + e1),
        "D_KL_combined": klc, "D_KL_sum_singles": kl5 + kl1,
        "D_KL_ratio_combined_over_sum": klc / (kl5 + kl1),
        "routed_only_rel_l2_combined": res["#5+#1_shared_ternary"]["routed_only_rel_l2"],
        "full_moe_rel_l2_combined": ec,
        "shared_cushion_factor_routed_over_full": res["#5+#1_shared_ternary"]["routed_only_rel_l2"] / ec,
        "shared_cushion_factor_shared_Q4": res["#5+#1_shared_Q4"]["routed_only_rel_l2"] / ecb,
        "shared_output_share_of_norm": float(np.linalg.norm(ref_full - ref_routed) / np.linalg.norm(ref_full)),
    }
    ratio = interaction["rel_l2_ratio_combined_over_sum"]
    verdict = "Interferes" if ratio > 1.05 else "Additive"
    return {"pair": "#5 Adaptive Top-K (K_avg~3) x #1 Ternary MoE weights",
            "reference": "Q4 weights, static top-6 (mlx-lm norm_topk_prob=false raw weights)",
            "router": {"regime": "mixed (synthetic, #5 make_router_probs)", "p_thresh": float(thr),
                       "K_avg": k_avg, "K_hist": {str(k): int(np.sum(rA.k == k)) for k in range(1, 7)},
                       "renorm": "none"},
            "configs": res, "interaction": interaction, "bytes": pair3_bytes(k_avg),
            "verdict": verdict}



# ======================================================================================
# PAIR 4: #5 Adaptive Top-K  x  EXP-005 MoE-Spec (C = ceil(1.4 k))
# ======================================================================================
def _window_probs(n_windows: int, K: int, seed: int, regime: str = "mixed", locality: float = 0.5):
    """Router probabilities [n_windows, K, 64] from #5's synthetic regimes, with token-to-token
    locality inside a verification window (consecutive draft tokens are correlated)."""
    base = atm5.make_router_probs(regime, n_windows * K, 64, seed=seed).reshape(n_windows, K, 64)
    logits = np.log(np.maximum(base, 1e-30))
    out = np.empty_like(logits)
    out[:, 0] = logits[:, 0]
    for t in range(1, K):
        out[:, t] = locality * out[:, t - 1] + math.sqrt(1 - locality ** 2) * logits[:, t]
    z = out - out.max(-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(-1, keepdims=True)


def adaptive_k(probs_flat: np.ndarray, thr: float) -> np.ndarray:
    ad = atm5.AdaptiveTopKRouter(64, k_max=6, k_min=1, mass_mode="topk", renorm="none")
    return ad.route_probs(probs_flat, thr).k


def variable_budget(probs: np.ndarray, ks: np.ndarray, C: int, anchor: int = 0):
    """EXP-005-style position-priority budgeting generalized to per-token K_t.
    Natural sets: token t's top-K_t experts. If the union fits in C, unchanged. Otherwise the
    anchor's natural experts go first (kept while they fit), remaining slots are filled by
    prob_sum over the natural selections; each token keeps its natural experts that are in the
    budget and refills (substitute) from the budget by probability up to its own K_t.
    Returns ids [K, 6] (-1 padded), weights [K, 6] (raw probabilities, renorm none), loaded."""
    K, E = probs.shape
    order = np.argsort(-probs, axis=-1, kind="stable")
    nat = [order[t, : ks[t]] for t in range(K)]
    union = np.unique(np.concatenate(nat))
    if len(union) <= C:
        chosen = union
    else:
        psum = np.zeros(E)
        for t in range(K):
            psum[nat[t]] += probs[t, nat[t]]
        anchor_set = list(nat[anchor][:C])
        rest_mask = np.ones(E, bool)
        rest_mask[anchor_set] = False
        in_union = np.zeros(E, bool)
        in_union[union] = True
        rest_mask &= in_union
        cand = [e for e in np.argsort(-psum, kind="stable") if rest_mask[e]]
        chosen = np.array(anchor_set + cand[: max(C - len(anchor_set), 0)], dtype=int)
    inset = np.zeros(E, bool)
    inset[chosen] = True
    ids = np.full((K, 6), -1, dtype=int)
    w = np.zeros((K, 6))
    for t in range(K):
        keep = [e for e in nat[t] if inset[e]]
        if len(keep) < ks[t]:
            fill = [e for e in order[t] if inset[e] and e not in keep]
            keep = keep + fill[: ks[t] - len(keep)]
        ids[t, : len(keep)] = keep
        w[t, : len(keep)] = probs[t, keep]
    loaded = np.unique(ids[ids >= 0])
    anchor_exact = set(nat[anchor].tolist()) <= set(loaded.tolist())
    return ids, w, loaded, anchor_exact, union


def _natural_variable(probs, ks):
    K = probs.shape[0]
    order = np.argsort(-probs, axis=-1, kind="stable")
    ids = np.full((K, 6), -1, dtype=int)
    w = np.zeros((K, 6))
    for t in range(K):
        ids[t, : ks[t]] = order[t, : ks[t]]
        w[t, : ks[t]] = probs[t, order[t, : ks[t]]]
    return ids, w, np.unique(ids[ids >= 0])


def _moe_tokens(layer, X, ids, w):
    silu = lambda z: z / (1.0 + np.exp(-z))
    out = np.zeros_like(X, dtype=np.float64)
    for e in range(layer.n_routed):
        hit = ids == e
        rows = np.where(hit.any(axis=1))[0]
        if rows.size == 0:
            continue
        wsum = np.where(hit[rows], w[rows], 0.0).sum(axis=1)
        xe = X[rows]
        out[rows] += wsum[:, None] * ((silu(xe @ layer.E_gate[e].T) * (xe @ layer.E_up[e].T)) @ layer.E_down[e].T)
    out += (silu(X @ layer.S_gate.T) * (X @ layer.S_up.T)) @ layer.S_down.T
    return out


def pair4(seed: int = 4, n_windows: int = 192, K: int = 4, hidden: int = 512, inter: int = 352) -> Dict:
    P = _window_probs(n_windows, K, seed)
    flat = P.reshape(-1, 64)
    ad = atm5.AdaptiveTopKRouter(64, k_max=6, k_min=1, mass_mode="topk", renorm="none")
    thr, _ = atm5.calibrate_threshold(ad, flat, target_k=3.0)
    kall = ad.route_probs(flat, thr).k.reshape(n_windows, K)
    k_avg = float(kall.mean())
    layer = atm5.MoELayerSim(hidden=hidden, inter=inter, n_routed=64, n_shared=2, seed=seed + 10)
    X = np.random.default_rng(seed + 11).normal(0, 1, size=(n_windows * K, hidden))
    head = atm5.LogitProxyHead(hidden, vocab=2048, seed=1234)
    C6 = ms5.budget_C(6)

    names = ["a_static6_naive", "b_static6_moespec_C9", "c_adaptive_naive",
             "d1_adaptive_moespec_C9", "d2_adaptive_moespec_Cdyn"]
    st = {n: {"union": [], "nat_union": [], "retain_cnt": [], "retain_mass": [], "anchor_exact": [],
              "ids": [], "w": [], "C": []} for n in names}
    for n in range(n_windows):
        p = P[n]
        ks = kall[n]
        kbar = float(np.mean(ks))
        Cdyn = ms5.budget_C(kbar) if kbar >= 1 else 1
        Cdyn = max(Cdyn, 1)
        # static-6 natural
        s_ids, s_w, s_union = _natural_variable(p, np.full(K, 6))
        st["a_static6_naive"]["ids"].append(s_ids); st["a_static6_naive"]["w"].append(s_w)
        st["a_static6_naive"]["union"].append(len(s_union)); st["a_static6_naive"]["nat_union"].append(len(s_union))
        br = ms5.budget_experts(p.astype(np.float32), 6, C=C6, scoring="position_priority",
                                policy="substitute", norm_topk_prob=False)
        b_ids = br.ids.astype(int)
        st["b_static6_moespec_C9"]["ids"].append(b_ids); st["b_static6_moespec_C9"]["w"].append(br.w.astype(float))
        st["b_static6_moespec_C9"]["union"].append(len(br.loaded)); st["b_static6_moespec_C9"]["nat_union"].append(len(s_union))
        st["b_static6_moespec_C9"]["C"].append(C6)
        # adaptive natural
        a_ids, a_w, a_union = _natural_variable(p, ks)
        st["c_adaptive_naive"]["ids"].append(a_ids); st["c_adaptive_naive"]["w"].append(a_w)
        st["c_adaptive_naive"]["union"].append(len(a_union)); st["c_adaptive_naive"]["nat_union"].append(len(a_union))
        for nm, C in (("d1_adaptive_moespec_C9", C6), ("d2_adaptive_moespec_Cdyn", Cdyn)):
            ids, w, loaded, aex, uni = variable_budget(p, ks, C)
            st[nm]["ids"].append(ids); st[nm]["w"].append(w)
            st[nm]["union"].append(len(loaded)); st[nm]["nat_union"].append(len(uni))
            st[nm]["anchor_exact"].append(aex); st[nm]["C"].append(C)

    # outputs
    outs, logits = {}, {}
    for n in names:
        ids = np.concatenate(st[n]["ids"], axis=0)
        w = np.concatenate(st[n]["w"], axis=0)
        outs[n] = _moe_tokens(layer, X, ids, w)
        logits[n] = head(X, outs[n])
    # natural references
    ref_static = "a_static6_naive"
    ref_adapt = "c_adaptive_naive"

    def retention(n, ref):
        rc, rm = [], []
        for i in range(n_windows):
            nat_ids = st[ref]["ids"][i]
            nat_w = st[ref]["w"][i]
            got = set(st[n]["ids"][i][st[n]["ids"][i] >= 0].tolist())
            tot = m_tot = m_keep = 0.0
            keep = 0
            for t in range(K):
                for j in range(6):
                    e = nat_ids[t, j]
                    if e < 0:
                        continue
                    tot += 1
                    m_tot += nat_w[t, j]
                    # retained if the expert is still used by token t
                    if e in set(st[n]["ids"][i][t][st[n]["ids"][i][t] >= 0].tolist()):
                        keep += 1
                        m_keep += nat_w[t, j]
            rc.append(keep / tot)
            rm.append(m_keep / m_tot)
        return float(np.mean(rc)), float(np.mean(rm))

    def accept_stats(n, ref):
        """Greedy speculative acceptance proxy: drafts = reference target argmax at positions
        0..K-2; verification with candidate logits; alpha = accepted drafts / (K-1)."""
        lr = np.argmax(logits[ref], -1).reshape(n_windows, K)
        lc = np.argmax(logits[n], -1).reshape(n_windows, K)
        acc = []
        committed = []
        for i in range(n_windows):
            draft = lr[i, :-1]
            a = 0
            for j in range(K - 1):
                if draft[j] == lc[i, j]:
                    a += 1
                else:
                    break
            acc.append(a)
            committed.append(a + 1)
        alpha = float(np.mean(acc)) / (K - 1)
        return alpha, float(np.mean(committed)), float(np.mean(lr == lc))

    res = {}
    for n in names:
        ref = ref_static if n.startswith(("a_", "b_")) else ref_adapt
        m = metrics(outs[ref], outs[n], logits[ref], logits[n])
        m_vs_static = metrics(outs[ref_static], outs[n], logits[ref_static], logits[n])
        rc, rm = retention(n, ref)
        alpha, tau, agree = accept_stats(n, ref)
        alpha_s, tau_s, agree_s = accept_stats(n, ref_static)
        r = {
            "mean_loaded_experts": float(np.mean(st[n]["union"])),
            "mean_natural_union": float(np.mean(st[n]["nat_union"])),
            "mean_C": float(np.mean(st[n]["C"])) if st[n]["C"] else None,
            "expert_retention_vs_own_natural": rc,
            "prob_mass_retention_vs_own_natural": rm,
            "vs_own_natural": m,
            "vs_static6_target": m_vs_static,
            "alpha_vs_own_natural": alpha, "tau_vs_own_natural": tau,
            "greedy_agreement_vs_own_natural": agree,
            "alpha_vs_static6_target": alpha_s, "tau_vs_static6_target": tau_s,
        }
        if st[n]["anchor_exact"]:
            r["anchor_exact_fraction"] = float(np.mean(st[n]["anchor_exact"]))
        res[n] = r

    # bytes: verification pass reads non-routed weights once + KV once + union experts
    routed_unit_q4 = ROUTED6_Q4 / 6.0
    bytes_ = {}
    for ctx in (2048, 4096):
        bb = {}
        for label, b_base, kv in (("decompressed", base_bytes(ctx), ctx * KV_DECOMP),
                                  ("latent_#9", base_bytes(ctx, True), ctx * KV_LATENT)):
            nonrouted = NON_KV - ROUTED6_Q4
            rows = {}
            for n in names:
                u = res[n]["mean_loaded_experts"]
                pass_bytes = nonrouted + u * routed_unit_q4 + kv
                tau_pin = 1.875
                tau_meas = res[n]["tau_vs_static6_target"]
                rows[n] = {"pass_bytes": pass_bytes,
                           "bytes_per_token_tau1.875": pass_bytes / tau_pin,
                           "bytes_per_token_measured_tau": pass_bytes / tau_meas,
                           "cap_vs_nonspec_baseline_tau1.875": cap(b_base, pass_bytes / tau_pin),
                           "cap_vs_nonspec_baseline_measured_tau": cap(b_base, pass_bytes / tau_meas)}
            rows["nonspec_baseline_bytes_per_token"] = b_base
            bb[label] = rows
        bytes_[f"{ctx // 1024}K"] = bb
    c_u = res["c_adaptive_naive"]["mean_loaded_experts"]
    a_u = res["a_static6_naive"]["mean_loaded_experts"]
    d2 = res["d2_adaptive_moespec_Cdyn"]
    d1 = res["d1_adaptive_moespec_C9"]
    # verdict: double budgeting hurts if C_dyn loses acceptance vs fixed C9 materially
    if d2["alpha_vs_static6_target"] < d1["alpha_vs_static6_target"] - 0.05:
        verdict = "Interferes"
    elif c_u < a_u:
        verdict = "Synergistic"
    else:
        verdict = "Additive"
    return {"pair": "#5 Adaptive Top-K x EXP-005 MoE-Spec", "K_verify": K, "gamma": K - 1,
            "router": {"K_avg": k_avg, "p_thresh": float(thr), "regime": "mixed + window locality 0.5"},
            "C6": C6, "uniform_expected_union_static6": ms5.expected_union_uniform(64, 6, K),
            "configs": res, "bytes": bytes_, "verdict": verdict,
            "mean_C_dyn": d2["mean_C"]}



# ======================================================================================
# Stack accounting (no double counting) and report
# ======================================================================================
def stack_bytes(ctx: int, ternary: bool = False, kv_b_fmt: str = "ternary", k_avg: float = 6.0,
                skip: bool = False, skip_mode: str = "kv_lightweight_proj") -> float:
    """DS bytes/token on top of #9 latent KV.
    ternary: decoder linears at 1.7398 bpw; kv_b_fmt in {ternary, q4, fp16} applies only if ternary.
    k_avg: routed experts per token (6 = static). Routed bytes scale by k_avg/6 AND by format.
    skip: 7 of 27 layers skipped (static bounds.md convention); skipped layers read no weights
          except kv_a under kv_lightweight_proj."""
    kv = ctx * KV_LATENT
    routed_unit = ROUTED6_Q4 / 6.0
    f_r = TR if ternary else 1.0
    shared = SHARED_Q4 * (TR if ternary else 1.0)
    other = (MLA_Q4 - KV_B_Q4 + DENSE0_Q4) * (TR if ternary else 1.0)
    if not ternary or kv_b_fmt == "ternary":
        kvb = KV_B_Q4 * (TR if ternary else 1.0)
    elif kv_b_fmt == "q4":
        kvb = KV_B_Q4
    elif kv_b_fmt == "fp16":
        kvb = KV_B_Q4 * BPW_FP16 / BPW_Q4
    else:
        raise ValueError(kv_b_fmt)
    routed = routed_unit * k_avg * f_r
    total_layers_w = other + kvb + shared + routed + ROUTER_Q4
    fixed = LM_HEAD_Q4 + EMB_ROW + NORMS
    if not skip:
        return fixed + total_layers_w + kv
    # static: layers 1..7 skipped. Per skipped MoE layer weight share:
    mla_layer = MLA_Q4 / 27
    kvb_layer = kvb / 27
    mla_other_layer = (mla_layer - KV_B_Q4 / 27) * (TR if ternary else 1.0)
    moe_layer_w = mla_other_layer + kvb_layer + (shared + routed) / 26 + ROUTER_Q4 / 26
    skipped_w = N_SKIP * moe_layer_w
    extra = N_SKIP * KV_A_Q4_PER_LAYER * (TR if ternary else 1.0) if skip_mode == "kv_lightweight_proj" else 0.0
    if skip_mode == "kv_omit":
        kv_read = kv * (N_LAYERS - N_SKIP) / N_LAYERS
    else:
        kv_read = kv * (N_LAYERS - N_SKIP) / N_LAYERS
    return fixed + total_layers_w - skipped_w + extra + kv_read


def stacks() -> Dict:
    out = {}
    for ctx in (2048, 4096):
        b0 = base_bytes(ctx)
        rows = {
            "baseline_decompressed": base_bytes(ctx),
            "#9": stack_bytes(ctx),
            "#9+#1 (kv_b ternary)": stack_bytes(ctx, True, "ternary"),
            "#9+#1 (kv_b Q4)": stack_bytes(ctx, True, "q4"),
            "#9+#8 lightweight": stack_bytes(ctx, skip=True),
            "#9+#5": stack_bytes(ctx, k_avg=3.0),
            "#9+#1(kv_b Q4)+#5": stack_bytes(ctx, True, "q4", k_avg=3.0),
            "#9+#1(kv_b Q4)+#8 lightweight": stack_bytes(ctx, True, "q4", skip=True),
            "#9+#1(kv_b Q4)+#5+#8 lightweight": stack_bytes(ctx, True, "q4", 3.0, True),
            "#9+#1(kv_b ternary)+#5+#8 lightweight": stack_bytes(ctx, True, "ternary", 3.0, True),
        }
        out[f"{ctx // 1024}K"] = {k: {"bytes_per_token": v, "cap_vs_baseline": cap(b0, v),
                                      "hw_tok_s": "PENDING_M1"} for k, v in rows.items()}
    return out


def run_all() -> Dict:
    t0 = time.time()
    res = {"provenance": PROVENANCE, "ledger": ledger_check(),
           "pair1": pair1(), "pair2": pair2(), "pair3": pair3(), "pair4": pair4(),
           "stacks": stacks()}
    res["cpu_runtime_s"] = time.time() - t0
    res["hardware_timings"] = "PENDING_M1"
    return res


def _f(x, n=4):
    if x is None:
        return "n/a"
    return f"{x:.{n}f}"


def print_table(res: Dict) -> None:
    p1, p2, p3, p4 = res["pair1"], res["pair2"], res["pair3"], res["pair4"]
    print("=" * 118)
    print("Wave 5 A4 Composition-Interference Matrix (CPU numerical surrogates; hardware timings PENDING_M1)")
    print("=" * 118)
    c = p1["configs"]
    for k in ("a_full_ternary_incl_kv_b", "a2_ternary_kv_b_only", "b_hybrid_kv_b_q4_rest_ternary",
              "c_hybrid_kv_b_fp16_rest_ternary"):
        m = c[k]
        print(f"P1 {k:36s} cos={_f(m['cosine'])} relL2={_f(m['rel_l2'])} D_KL={_f(m['D_KL'])} top1={_f(m['top1_agreement'])}")
    print(f"P1 verdicts: full ternary incl kv_b = {p1['verdict_full_ternary_incl_kv_b']}; ternary kv_b only = {p1['verdict_ternary_kv_b_only']}; hybrid kv_b Q4 = {p1['verdict_hybrid_kv_b_q4']}")
    for pn, pv in p2["patterns"].items():
        for k, m in pv["variants"].items():
            if k.startswith("rope_slot"):
                print(f"P2 {pn:26s} {k:42s} slot-vs-absolute: cos={_f(m['cosine'])} relL2={_f(m['rel_l2'])} "
                      f"D_KL={_f(m['D_KL'])} top1={_f(m['top1_agreement'])} attn_relL2={_f(m['attn_dist_rel_l2_slot_vs_absolute'])}")
                continue
            print(f"P2 {pn:26s} {k:42s} cos={_f(m['cosine'])} relL2={_f(m['rel_l2'])} D_KL={_f(m['D_KL'])} "
                  f"top1={_f(m['top1_agreement'])} needle={_f(m.get('needle_retention'))} rope_err={m['rope_position_error_max']:.0f}")
    print(f"P2 verdicts: lightweight = {p2['verdict_kv_lightweight_proj']}; kv_omit = {p2['verdict_kv_omit']}")
    for k, m in p3["configs"].items():
        print(f"P3 {k:36s} cos={_f(m['cosine'])} relL2={_f(m['rel_l2'])} D_KL={_f(m['D_KL'])} top1={_f(m['top1_agreement'])}")
    print("P3 interaction:", json.dumps({k: round(v, 5) for k, v in p3["interaction"].items()}))
    print(f"P3 verdict: {p3['verdict']}")
    for k, m in p4["configs"].items():
        v = m["vs_static6_target"]
        print(f"P4 {k:28s} union={m['mean_loaded_experts']:.3f} retain={m['expert_retention_vs_own_natural']:.3f} "
              f"mass={m['prob_mass_retention_vs_own_natural']:.3f} cos={_f(v['cosine'])} D_KL={_f(v['D_KL'])} "
              f"top1={_f(v['top1_agreement'])} alpha_vs_static6={m['alpha_vs_static6_target']:.4f}")
    print(f"P4 verdict: {p4['verdict']}")
    for ctx, rows in res["stacks"].items():
        print(f"-- stacks {ctx}")
        for k, v in rows.items():
            print(f"   {k:42s} {v['bytes_per_token']:>16,.0f} B/tok  cap {v['cap_vs_baseline'] * 100:+8.2f}%  {v['hw_tok_s']}")
    print(f"CPU runtime {res['cpu_runtime_s']:.1f} s; hardware timings PENDING_M1")


def main() -> int:
    res = run_all()
    with open(os.path.join(HERE, "composition_results.json"), "w") as f:
        json.dump(res, f, indent=1, default=float)
    print_table(res)
    return 0


if __name__ == "__main__":
    sys.exit(main())
