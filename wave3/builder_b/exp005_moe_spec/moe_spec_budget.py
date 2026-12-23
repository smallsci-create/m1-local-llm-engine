#!/usr/bin/env python3
# =============================================================================
# EXP-005 | family: conditional/routing | builder: B | bottleneck: decode
# Hypothesis: MoE-Spec verification-time expert budgeting on an MoE target with
#   speculative draft tokens (K tokens verified in parallel): cap the union of
#   routed experts loaded across K draft tokens at C = ceil(1.4 * k) using
#   top-score/frequency union budgeting, avoiding the 2.45-2.9x expert-union
#   DRAM byte blow-up that turns naive MoE speculation into a slowdown on M1.
# Kill criteria (queue.tsv, verbatim): kill if MoE-Spec speedup over the
#   non-speculative MoE target is < 1.10x at 4K, or if budgeted verification
#   changes greedy output beyond the M4 fidelity floor
# Budget: 45min build / 10min run
# Source ref: https://arxiv.org/abs/2602.16052  (MoE-Spec: Expert Budgeting for
#   Efficient Speculative Decoding; router-based ranking s_i = sum_t g_i(h_t),
#   substitution coverage policy)
# Targets: DeepSeek-V2-Lite 16B-A2.4B (E=64, k=6, C=9) and
#          inclusionAI/Ling-mini-2.0 (E=256, k=8, C=12), 4-bit ~4.5 bpw, 4K ctx.
# Hardware: Apple7 M1, 8-core GPU, 32 KB threadgroup memory, SIMD 32,
#   68.25 GB/s spec, ~55 GB/s sustained.
# M1 hardware timings: PENDING_M1 (nothing in this file is a measurement).
# =============================================================================
"""MoE-Spec expert budgeting: bytes/token roofline, budgeting algorithm,
speculative accept/reject verification, and a CPU NumPy SwiGLU MoE reference.

Conventions
-----------
* A verification window has K positions. Position 0 holds the *anchor* token
  (the last committed token, or the bonus/correction token of the previous
  round). Its output distribution predicts the next committed token and must be
  exact, otherwise greedy speculative decoding is no longer lossless at the
  anchor. Positions 1..K-1 hold draft tokens d_1..d_{K-1}; the output of
  position j verifies draft d_{j+1}.
* Router probabilities g are softmax over experts for DeepSeek-V2-Lite
  (norm_topk_prob=false -> mixing weights are the raw probabilities) and
  sigmoid for Ling-mini-2.0 (norm_topk_prob=true -> mixing weights are
  renormalized over the selected experts, then scaled by 2.5).
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

EXP_ID = "EXP-005"
FAMILY = "conditional/routing"
BUILDER = "B"
BOTTLENECK = "decode"
KILL_CRITERIA = ("kill if MoE-Spec speedup over the non-speculative MoE target is < 1.10x at 4K, "
                 "or if budgeted verification changes greedy output beyond the M4 fidelity floor")
BUDGET = "45min build / 10min run"
SOURCE_REF = "https://arxiv.org/abs/2602.16052"
HYPOTHESIS = ("MoE-Spec verification-time expert budgeting on an MoE target (EXP-001 Ling-mini-2.0) with "
              "EAGLE-3 drafts: cap the union of experts loaded across K draft tokens at C = ceil(1.4k), "
              "avoiding the 2.45-2.9x expert-union byte blow-up that turns naive MoE speculation into a slowdown")

M1_SPEC_BW_GBS = 68.25
M1_SUSTAINED_BW_GBS = 55.0
BPW = 4.5  # MLX 4-bit, group_size 64: 4 bits + 16-bit scale + 16-bit bias per 64 weights
CTX = 4096

NEG = np.float32(-3.0e38)  # must match MS_NEG in moe_spec_router.metal
NEG_CUTOFF = np.float32(-1.0e38)


def budget_C(k: int, ratio: float = 1.4) -> int:
    """C = ceil(ratio * k); guard against binary floating error (e.g. 1.4*5)."""
    return int(math.ceil(round(ratio * k, 9)))


# -----------------------------------------------------------------------------
# Model shapes -> exact parameter / byte accounting from HF configs
# -----------------------------------------------------------------------------
@dataclass
class ModelShape:
    name: str
    E: int
    k: int
    hidden: int
    moe_inter: int
    dense_inter: int
    shared_experts: int
    shared_inter: int
    n_layers: int
    first_k_dense: int
    vocab: int
    attn: str                 # "mla" or "gqa"
    n_heads: int
    kv_heads: int = 0
    head_dim: int = 0
    kv_lora_rank: int = 0
    qk_rope_head_dim: int = 0
    qk_nope_head_dim: int = 0
    v_head_dim: int = 0
    router: str = "softmax"
    norm_topk_prob: bool = False
    routed_scaling: float = 1.0
    repo: str = ""
    revision: str = ""

    @property
    def C(self) -> int:
        return budget_C(self.k)

    @property
    def moe_layers(self) -> int:
        return self.n_layers - self.first_k_dense

    # --- parameter counts (biases absent in both configs) ---
    def attn_params(self) -> int:
        h = self.hidden
        if self.attn == "mla":
            q = h * self.n_heads * (self.qk_nope_head_dim + self.qk_rope_head_dim)
            kv_a = h * (self.kv_lora_rank + self.qk_rope_head_dim)
            kv_b = self.kv_lora_rank * self.n_heads * (self.qk_nope_head_dim + self.v_head_dim)
            o = self.n_heads * self.v_head_dim * h
            return q + kv_a + kv_b + o
        q = h * self.n_heads * self.head_dim
        kv = 2 * h * self.kv_heads * self.head_dim
        o = self.n_heads * self.head_dim * h
        qk_norm = 2 * self.head_dim  # Ling use_qk_norm
        return q + kv + o + qk_norm

    def expert_params(self) -> int:
        return 3 * self.hidden * self.moe_inter

    def kv_elems_per_token_per_layer(self) -> int:
        if self.attn == "mla":
            return self.kv_lora_rank + self.qk_rope_head_dim  # compressed latent + RoPE key
        return 2 * self.kv_heads * self.head_dim

    def accounting(self, bpw: float = BPW) -> Dict[str, float]:
        h = self.hidden
        bpp = bpw / 8.0
        emb = self.vocab * h
        lm_head = self.vocab * h  # tie_word_embeddings = false in both
        attn = self.attn_params()
        norms = 2 * h
        dense = 3 * h * self.dense_inter
        shared = 3 * h * self.shared_inter
        router = h * self.E
        expert = self.expert_params()
        L_moe, L_dense = self.moe_layers, self.first_k_dense
        always_params = (lm_head
                         + L_dense * (attn + norms + dense)
                         + L_moe * (attn + norms + shared + router)
                         + self.n_layers * 0)  # final norm negligible
        routed_k1_params = L_moe * self.k * expert
        kv_bytes = self.n_layers * self.kv_elems_per_token_per_layer() * 2 * CTX  # FP16 KV
        always_bytes = always_params * bpp
        routed_expert_bytes = expert * bpp
        total_params = emb + lm_head + L_dense * (attn + dense) + L_moe * (attn + shared + router + self.E * expert)
        return dict(
            expert_params=expert,
            routed_expert_bytes=routed_expert_bytes,
            always_params=always_params,
            always_bytes=always_bytes,
            routed_k1_params=routed_k1_params,
            kv_bytes=kv_bytes,
            bytes_k1=always_bytes + routed_k1_params * bpp + kv_bytes,
            total_params=total_params,
            embedding_params=emb,
        )

    def bytes_for_union(self, u: float, bpw: float = BPW) -> float:
        """DRAM bytes of one target forward that verifies K positions and loads on
        average u distinct routed experts per MoE layer (weights read once per
        forward; KV cache read once per forward)."""
        a = self.accounting(bpw)
        return a["always_bytes"] + self.moe_layers * u * a["routed_expert_bytes"] + a["kv_bytes"]


DEEPSEEK_V2_LITE = ModelShape(
    name="DeepSeek-V2-Lite 16B-A2.4B", E=64, k=6, hidden=2048, moe_inter=1408, dense_inter=10944,
    shared_experts=2, shared_inter=2 * 1408, n_layers=27, first_k_dense=1, vocab=102400,
    attn="mla", n_heads=16, kv_lora_rank=512, qk_rope_head_dim=64, qk_nope_head_dim=128, v_head_dim=128,
    router="softmax", norm_topk_prob=False, routed_scaling=1.0,
    repo="mlx-community/DeepSeek-V2-Lite-Chat-4bit-mlx", revision="a33a8ad64477b9ca7a65b6dc1d8c06c997f87216")

LING_MINI_2 = ModelShape(
    name="inclusionAI/Ling-mini-2.0 16B-A1.4B", E=256, k=8, hidden=2048, moe_inter=512, dense_inter=5120,
    shared_experts=1, shared_inter=512, n_layers=20, first_k_dense=1, vocab=157184,
    attn="gqa", n_heads=16, kv_heads=4, head_dim=128,
    router="sigmoid", norm_topk_prob=True, routed_scaling=2.5,
    repo="inclusionAI/Ling-mini-2.0", revision="(MLX 4-bit conversion; not the pinned ruler)")

MODELS = {"deepseek_v2_lite": DEEPSEEK_V2_LITE, "ling_mini_2": LING_MINI_2}


# -----------------------------------------------------------------------------
# Expert-union math
# -----------------------------------------------------------------------------
def expected_union_uniform(E: int, k: int, K: int) -> float:
    """E[unique experts] across K independently, uniformly routed tokens."""
    return E * (1.0 - (1.0 - k / E) ** K)


def expected_union_locality(E: int, k: int, K: int, rho: float) -> float:
    """Each later token reuses a fraction rho of the previous token's experts and
    draws the rest uniformly. K_eff = 1 + (1-rho)(K-1)."""
    k_eff = 1.0 + (1.0 - rho) * (K - 1)
    return E * (1.0 - (1.0 - k / E) ** k_eff)


def expected_accepted(alpha: float, K: int) -> float:
    """tau = (1 - alpha^K) / (1 - alpha): K-1 draft tokens + 1 bonus/correction."""
    if alpha >= 1.0:
        return float(K)
    return (1.0 - alpha ** K) / (1.0 - alpha)


def roofline_table(m: ModelShape, Ks: Sequence[int] = (2, 3, 4, 5, 6, 8),
                   alphas: Sequence[float] = (0.6, 0.7, 0.8), draft_cost_per_token: float = 0.05,
                   locality_rho: float = 0.25, bw: float = M1_SUSTAINED_BW_GBS) -> List[Dict]:
    a = m.accounting()
    b1 = a["bytes_k1"]
    rows = []
    for K in Ks:
        u_unif = expected_union_uniform(m.E, m.k, K)
        u_loc = expected_union_locality(m.E, m.k, K, locality_rho)
        b_unif = m.bytes_for_union(u_unif)
        b_loc = m.bytes_for_union(u_loc)
        b_cap = m.bytes_for_union(min(m.C, u_unif))  # upper bound: always load C
        b_cap_loc = m.bytes_for_union(min(m.C, u_loc))
        draft = draft_cost_per_token * (K - 1)
        row = dict(K=K, E_union_uniform=u_unif, E_union_locality=u_loc, C=m.C,
                   bytes_k1_GB=b1 / 1e9,
                   bytes_naive_uniform_GB=b_unif / 1e9, bytes_naive_locality_GB=b_loc / 1e9,
                   bytes_moespec_cap_GB=b_cap / 1e9,
                   blowup_naive_uniform=b_unif / b1, blowup_naive_locality=b_loc / b1,
                   blowup_moespec_cap=b_cap / b1,
                   expert_count_blowup_uniform=u_unif / m.k,
                   speedups={})
        for al in alphas:
            tau = expected_accepted(al, K)
            row["speedups"][al] = dict(
                tau=tau,
                nonspec=1.0,
                naive_uniform=tau / (b_unif / b1 + draft),
                naive_locality=tau / (b_loc / b1 + draft),
                moespec_cap=tau / (b_cap / b1 + draft),
                moespec_cap_locality=tau / (b_cap_loc / b1 + draft),
                dense_like_upper=tau / (1.0 + draft),
            )
        # modeled ceilings at 55 GB/s, NOT measurements
        row["modeled_nonspec_tok_s_ceiling"] = bw / (b1 / 1e9)
        rows.append(row)
    return rows


def format_roofline(m: ModelShape, **kw) -> str:
    a = m.accounting()
    out = []
    out.append(f"== {m.name}: E={m.E} routed, k={m.k}, C=ceil(1.4*{m.k})={m.C}, MoE layers={m.moe_layers} (+{m.first_k_dense} dense)")
    out.append(f"   total params (incl. embedding) = {a['total_params']/1e9:.3f} B; one routed expert = {a['expert_params']/1e6:.3f} M params"
               f" = {a['routed_expert_bytes']/1e6:.3f} MB @ {BPW} bpw")
    out.append(f"   always-read params/forward (lm_head + attn + shared + routers + dense) = {a['always_params']/1e9:.3f} B"
               f" = {a['always_bytes']/1e9:.4f} GB; routed @K=1 = {a['routed_k1_params']/1e9:.3f} B;"
               f" FP16 KV @4K = {a['kv_bytes']/1e6:.1f} MB")
    out.append(f"   bytes/token K=1 = {a['bytes_k1']/1e9:.4f} GB -> modeled ceiling @55 GB/s = {M1_SUSTAINED_BW_GBS/(a['bytes_k1']/1e9):.1f} tok/s"
               f" | measured non-spec tok/s: PENDING_M1")
    out.append("   K | E[U] unif | E[U] loc | naive bytes GB (unif/loc) | naive blow-up (unif/loc) | MoE-Spec<=C bytes GB | MoE-Spec blow-up")
    rows = roofline_table(m, **kw)
    for r in rows:
        out.append(f"   {r['K']} | {r['E_union_uniform']:8.2f} | {r['E_union_locality']:7.2f} |"
                   f" {r['bytes_naive_uniform_GB']:.4f} / {r['bytes_naive_locality_GB']:.4f} |"
                   f" {r['blowup_naive_uniform']:.3f}x / {r['blowup_naive_locality']:.3f}x |"
                   f" {r['bytes_moespec_cap_GB']:.4f} | {r['blowup_moespec_cap']:.3f}x")
    out.append("   modeled effective speedup vs non-spec MoE (tau / (byte_blowup + 0.05*(K-1) draft cost)); MODELED, not measured:")
    out.append("   K | alpha | tau | naive unif | naive loc | MoE-Spec cap | MoE-Spec cap (loc) | dense-like upper")
    for r in rows:
        for al, s in r["speedups"].items():
            out.append(f"   {r['K']} | {al:.1f} | {s['tau']:.3f} | {s['naive_uniform']:.3f}x | {s['naive_locality']:.3f}x |"
                       f" {s['moespec_cap']:.3f}x | {s['moespec_cap_locality']:.3f}x | {s['dense_like_upper']:.3f}x")
    out.append("   M1 measured tok/s (non-spec / naive spec / MoE-Spec): PENDING_M1 / PENDING_M1 / PENDING_M1")
    return "\n".join(out)


# -----------------------------------------------------------------------------
# Router probabilities and ordering helpers (float32, deterministic ties)
# -----------------------------------------------------------------------------
def router_probs(logits: np.ndarray, router: str = "softmax") -> np.ndarray:
    z = np.asarray(logits, dtype=np.float32)
    if router == "softmax":
        z = z - z.max(axis=-1, keepdims=True)
        e = np.exp(z, dtype=np.float32)
        return (e / e.sum(axis=-1, keepdims=True, dtype=np.float32)).astype(np.float32)
    if router == "sigmoid":
        return (1.0 / (1.0 + np.exp(-z, dtype=np.float32))).astype(np.float32)
    raise ValueError(router)


def order_desc(scores: np.ndarray, allowed: Optional[np.ndarray] = None) -> np.ndarray:
    """Indices sorted by score descending, ties -> lower expert index first.
    Disallowed experts go last. Uses a stable sort, so the result is unique."""
    s = np.asarray(scores, dtype=np.float32).copy()
    if allowed is not None:
        s = np.where(allowed, s, NEG)
    idx = np.broadcast_to(np.arange(s.shape[-1]), s.shape)
    # lexsort: last key is primary. Sort by index ascending first (stable), then by -score.
    return np.lexsort((idx, -s), axis=-1)


def topk_route(probs: np.ndarray, k: int, allowed: Optional[np.ndarray] = None,
               bias: Optional[np.ndarray] = None) -> np.ndarray:
    """Top-k expert ids per position. Selection score may add a correction bias
    (Ling expert bias); the bias never enters the mixing weights."""
    sel = probs if bias is None else (probs + np.asarray(bias, dtype=np.float32))
    return order_desc(sel, allowed)[..., :k]


# -----------------------------------------------------------------------------
# Verification-time expert budgeting
# -----------------------------------------------------------------------------
SCORINGS = ("prob_sum", "frequency", "position_priority", "position_priority_frequency")
POLICIES = ("substitute", "truncate")


@dataclass
class BudgetResult:
    selected: np.ndarray          # (C,) int32, ascending expert id, -1 padded if unused slots
    loaded: np.ndarray            # selected experts that receive >= 1 token after re-routing (<= C)
    scores: np.ndarray            # (E,) aggregate scores used for ranking
    natural_ids: np.ndarray       # (K, k) unbudgeted top-k
    natural_w: np.ndarray         # (K, k)
    ids: np.ndarray               # (K, k) budgeted routing (-1 = dropped slot under truncation)
    w: np.ndarray                 # (K, k) float32 mixing weights
    naive_union: np.ndarray       # sorted unique experts of natural routing
    scoring: str
    policy: str
    C: int


def combine_weights(probs_sel: np.ndarray, norm_topk_prob: bool, routed_scaling: float) -> np.ndarray:
    w = probs_sel.astype(np.float32)
    if norm_topk_prob:
        # sequential float32 accumulation, same order as the Metal kernel
        denom = np.zeros(w.shape[:-1] + (1,), dtype=np.float32)
        for j in range(w.shape[-1]):
            denom[..., 0] = denom[..., 0] + w[..., j]
        w = np.where(denom > 0, w / np.where(denom > 0, denom, 1.0), 0.0).astype(np.float32)
    return (w * np.float32(routed_scaling)).astype(np.float32)


def natural_routing(probs: np.ndarray, k: int, norm_topk_prob: bool, routed_scaling: float,
                    bias: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
    ids = topk_route(probs, k, None, bias)
    w = combine_weights(np.take_along_axis(probs, ids, axis=-1), norm_topk_prob, routed_scaling)
    return ids.astype(np.int32), w


def budget_experts(probs: np.ndarray, k: int, C: Optional[int] = None, scoring: str = "position_priority",
                   policy: str = "substitute", norm_topk_prob: bool = False, routed_scaling: float = 1.0,
                   bias: Optional[np.ndarray] = None, anchor: int = 0) -> BudgetResult:
    """MoE-Spec verification-time expert budgeting for one MoE layer.

    probs: (K, E) router probabilities (float32).
    scoring:
      prob_sum   - s_e = sum_t g_t,e over the experts in each position's natural top-k
                   (paper eq. 5 restricted to selected experts), top-C.
      frequency  - s_e = #positions whose natural top-k contains e, tie-break prob_sum.
      position_priority / position_priority_frequency - the anchor position's natural
                   top-k experts are placed first (guaranteed in the budget since
                   C >= k), remaining C-k slots filled by prob_sum / frequency.
    policy: substitute (re-route within the budget, always k experts) or truncate
            (drop missing experts; weights unchanged; dropped slots get id -1, w 0).
    """
    probs = np.asarray(probs, dtype=np.float32)
    K, E = probs.shape
    if C is None:
        C = budget_C(k)
    if scoring not in SCORINGS:
        raise ValueError(scoring)
    if policy not in POLICIES:
        raise ValueError(policy)
    nat_ids, nat_w = natural_routing(probs, k, norm_topk_prob, routed_scaling, bias)
    contrib = np.zeros((K, E), dtype=np.float32)
    freq = np.zeros((K, E), dtype=np.float32)
    for t in range(K):
        contrib[t, nat_ids[t]] = probs[t, nat_ids[t]]
        freq[t, nat_ids[t]] = 1.0
    psum = contrib.sum(axis=0, dtype=np.float32)
    fsum = freq.sum(axis=0, dtype=np.float32)
    if scoring in ("prob_sum", "position_priority"):
        scores = psum
    else:
        scores = (fsum * np.float32(K + 1) + psum / np.float32(K + 1)).astype(np.float32)
    naive_union = np.unique(nat_ids)

    if len(naive_union) <= C:
        chosen = naive_union  # budget not binding: identical to naive verification
    elif scoring.startswith("position_priority"):
        anchor_set = np.unique(nat_ids[anchor])
        rest_mask = np.ones(E, dtype=bool)
        rest_mask[anchor_set] = False
        rest = order_desc(scores, rest_mask)[: max(C - len(anchor_set), 0)]
        rest = rest[rest_mask[rest]]
        chosen = np.concatenate([anchor_set, rest])
    else:
        in_union = np.zeros(E, dtype=bool)
        in_union[naive_union] = True
        top = order_desc(scores, in_union)[:C]
        chosen = top[in_union[top]]
    selected = np.sort(chosen).astype(np.int32)
    inset = np.zeros(E, dtype=bool)
    inset[selected] = True

    ids = np.full((K, k), -1, dtype=np.int32)
    w = np.zeros((K, k), dtype=np.float32)
    if policy == "substitute":
        sub = topk_route(probs, k, inset, bias).astype(np.int32)
        ids[:] = sub
        w[:] = combine_weights(np.take_along_axis(probs, sub, axis=-1), norm_topk_prob, routed_scaling)
    else:
        keep = inset[nat_ids]
        ids[:] = np.where(keep, nat_ids, -1)
        if norm_topk_prob:  # renormalize over the surviving experts
            # sequential float32 accumulation, same order as the Metal kernel
            nat_p = np.take_along_axis(probs, nat_ids, axis=-1).astype(np.float32)
            for t in range(K):
                kept = np.float32(0)
                allp = np.float32(0)
                for j in range(k):
                    allp = np.float32(allp + nat_p[t, j])
                    if keep[t, j]:
                        kept = np.float32(kept + nat_p[t, j])
                scale = np.float32(allp / kept) if kept > 0 else np.float32(0)
                for j in range(k):
                    w[t, j] = np.float32(nat_w[t, j] * scale) if keep[t, j] else np.float32(0)
        else:
            w[:] = np.where(keep, nat_w, 0.0)
    loaded = np.unique(ids[ids >= 0]).astype(np.int32)
    sel_padded = np.full(C, -1, dtype=np.int32)
    sel_padded[: len(selected)] = selected
    return BudgetResult(sel_padded, loaded, scores, nat_ids, nat_w, ids, w, naive_union.astype(np.int32),
                        scoring, policy, C)


# -----------------------------------------------------------------------------
# Compact dispatch table (same layout and algorithm as moe_spec_router.metal)
# -----------------------------------------------------------------------------
MAX_K, MAX_E, MAX_KTOP, MAX_C = 8, 256, 16, 32
DISPATCH_FIELDS = ("selected", "seg_offsets", "pair_token", "pair_slot", "pair_weight",
                   "route_ids", "route_w", "stats", "scores")
STATS_FIELDS = ("n_selected", "n_pairs", "naive_union", "loaded", "anchor_exact", "n_substituted_slots", "K", "C")


def compact_dispatch(probs: np.ndarray, k: int, C: Optional[int] = None, scoring: str = "position_priority",
                     policy: str = "substitute", norm_topk_prob: bool = False, routed_scaling: float = 1.0,
                     bias: Optional[np.ndarray] = None, pad: bool = True) -> Dict[str, np.ndarray]:
    """Kernel-equivalent sequential formulation: selection sort with the kernel's
    tie rule (better = higher key, or equal key and lower index)."""
    probs = np.asarray(probs, dtype=np.float32)
    K, E = probs.shape
    assert 1 <= K <= MAX_K and k <= E <= MAX_E and k <= MAX_KTOP
    if C is None:
        C = budget_C(k)
    assert k <= C <= MAX_C
    mode = SCORINGS.index(scoring)
    pri = mode >= 2
    use_freq = mode in (1, 3)

    def better(key_a, idx_a, key_b, idx_b):
        return key_a > key_b or (key_a == key_b and idx_a < idx_b)

    nat = np.zeros((K, k), dtype=np.int32)
    contrib = np.zeros((K, E), dtype=np.float32)
    for t in range(K):
        selscore = probs[t] if bias is None else (probs[t] + bias).astype(np.float32)
        chosen: List[int] = []
        for j in range(k):
            best, bk = -1, NEG
            for e in range(E):
                if e in chosen:
                    continue
                if best < 0 or better(selscore[e], e, bk, best):
                    best, bk = e, selscore[e]
            chosen.append(best)
        nat[t] = chosen
        for e in chosen:
            contrib[t, e] = probs[t, e]
    scores = np.zeros(E, dtype=np.float32)
    for e in range(E):
        ps, fs = np.float32(0), np.float32(0)
        for t in range(K):
            ps = np.float32(ps + contrib[t, e])
            fs = np.float32(fs + (1.0 if contrib[t, e] > 0 or _in_nat(nat, t, e) else 0.0))
        scores[e] = np.float32(fs * np.float32(K + 1) + ps / np.float32(K + 1)) if use_freq else ps
    in_union = np.zeros(E, dtype=bool)
    for t in range(K):
        in_union[nat[t]] = True
    U = int(in_union.sum())

    selected: List[int] = []
    if U <= C:
        selected = [e for e in range(E) if in_union[e]]
    else:
        anchor_flag = np.zeros(E, dtype=bool)
        if pri:
            anchor_flag[nat[0]] = True
            selected = [e for e in range(E) if anchor_flag[e]]
        taken = anchor_flag.copy()
        while len(selected) < C:
            best, bk = -1, NEG
            for e in range(E):
                if not in_union[e] or taken[e]:
                    continue
                if best < 0 or better(scores[e], e, bk, best):
                    best, bk = e, scores[e]
            if best < 0:
                break
            selected.append(best)
            taken[best] = True
    selected_sorted = sorted(selected)
    inset = np.zeros(E, dtype=bool)
    inset[selected_sorted] = True

    r_ids = np.full((K, k), -1, dtype=np.int32)
    r_w = np.zeros((K, k), dtype=np.float32)
    n_sub = 0
    for t in range(K):
        if policy == "substitute":
            selscore = probs[t] if bias is None else (probs[t] + bias).astype(np.float32)
            chosen = []
            for j in range(k):
                best, bk = -1, NEG
                for e in range(E):
                    if not inset[e] or e in chosen:
                        continue
                    if best < 0 or better(selscore[e], e, bk, best):
                        best, bk = e, selscore[e]
                chosen.append(best)
            r_ids[t] = chosen
            n_sub += sum(1 for e in chosen if e not in set(nat[t].tolist()))
            ps = np.array([probs[t, e] for e in chosen], dtype=np.float32)
            if norm_topk_prob:
                d = np.float32(0)
                for v in ps:
                    d = np.float32(d + v)
                ps = (ps / d).astype(np.float32)
            r_w[t] = (ps * np.float32(routed_scaling)).astype(np.float32)
        else:
            keep = [inset[e] for e in nat[t]]
            r_ids[t] = [e if kp else -1 for e, kp in zip(nat[t], keep)]
            natw = combine_weights(np.array([[probs[t, e] for e in nat[t]]], dtype=np.float32),
                                   norm_topk_prob, routed_scaling)[0]
            if norm_topk_prob:
                kp = np.float32(0)
                ap = np.float32(0)
                for e, k_ in zip(nat[t], keep):
                    ap = np.float32(ap + probs[t, e])
                    if k_:
                        kp = np.float32(kp + probs[t, e])
                sc = np.float32(ap / kp) if kp > 0 else np.float32(0)
                r_w[t] = [np.float32(wv * sc) if k_ else 0.0 for wv, k_ in zip(natw, keep)]
            else:
                r_w[t] = [wv if k_ else 0.0 for wv, k_ in zip(natw, keep)]
            n_sub += sum(1 for k_ in keep if not k_)
    # segments: for each selected expert (ascending), tokens ascending
    seg_offsets = [0]
    pair_token, pair_slot, pair_weight = [], [], []
    loaded = 0
    for e in selected_sorted:
        cnt = 0
        for t in range(K):
            for j in range(k):
                if r_ids[t, j] == e:
                    pair_token.append(t)
                    pair_slot.append(j)
                    pair_weight.append(r_w[t, j])
                    cnt += 1
        loaded += 1 if cnt > 0 else 0
        seg_offsets.append(seg_offsets[-1] + cnt)
    anchor_exact = int(sorted(r_ids[0][r_ids[0] >= 0].tolist()) == sorted(nat[0].tolist())
                       and np.array_equal(np.sort(r_w[0]), np.sort(
                           combine_weights(np.array([[probs[0, e] for e in nat[0]]], dtype=np.float32),
                                           norm_topk_prob, routed_scaling)[0])))
    stats = [len(selected_sorted), len(pair_token), U, loaded, anchor_exact, n_sub, K, C]
    out = dict(selected=np.array(selected_sorted, dtype=np.int32),
               seg_offsets=np.array(seg_offsets, dtype=np.int32),
               pair_token=np.array(pair_token, dtype=np.int32),
               pair_slot=np.array(pair_slot, dtype=np.int32),
               pair_weight=np.array(pair_weight, dtype=np.float32),
               route_ids=r_ids, route_w=r_w.astype(np.float32),
               stats=np.array(stats, dtype=np.int32), scores=scores,
               natural_ids=nat)
    if pad:
        out = pad_dispatch(out, K, k, C, E)
    return out


def _in_nat(nat, t, e) -> bool:
    return bool((nat[t] == e).any())


def pad_dispatch(d: Dict[str, np.ndarray], K: int, k: int, C: int, E: int) -> Dict[str, np.ndarray]:
    """Pad to the fixed Metal output shapes."""
    def pd(a, n, val=0, dt=None):
        a = np.asarray(a, dtype=dt or a.dtype)
        o = np.full(n, val, dtype=a.dtype)
        o[: len(a)] = a
        return o
    return dict(
        selected=pd(d["selected"], MAX_C, -1, np.int32),
        seg_offsets=pd(d["seg_offsets"], MAX_C + 1, len(d["pair_token"]), np.int32),
        pair_token=pd(d["pair_token"], MAX_K * MAX_KTOP, -1, np.int32),
        pair_slot=pd(d["pair_slot"], MAX_K * MAX_KTOP, -1, np.int32),
        pair_weight=pd(d["pair_weight"], MAX_K * MAX_KTOP, 0.0, np.float32),
        route_ids=d["route_ids"].astype(np.int32),
        route_w=d["route_w"].astype(np.float32),
        stats=d["stats"].astype(np.int32),
        scores=pd(d["scores"], MAX_E, 0.0, np.float32),
        natural_ids=d["natural_ids"].astype(np.int32),
    )


# -----------------------------------------------------------------------------
# Speculative accept/reject verification
# -----------------------------------------------------------------------------
def _softmax64(x):
    z = np.asarray(x, dtype=np.float64)
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def speculative_verify_greedy(draft: Sequence[int], logits: np.ndarray) -> Dict:
    """Greedy speculative verification.
    draft: d_1..d_{K-1}; logits: (K, V) target logits, logits[j] predicts the token
    after window position j. Returns committed tokens (accepted drafts + 1
    correction/bonus), n_accepted drafts, and per-position target argmax."""
    draft = list(map(int, draft))
    K = len(draft) + 1
    assert logits.shape[0] == K
    tgt = np.argmax(logits, axis=-1).astype(int)
    committed, n_acc = [], 0
    for j in range(K - 1):
        if draft[j] == tgt[j]:
            committed.append(draft[j])
            n_acc += 1
        else:
            committed.append(int(tgt[j]))
            break
    else:
        committed.append(int(tgt[K - 1]))  # bonus token
    return dict(committed=committed, n_accepted=n_acc, target_argmax=tgt.tolist(),
                anchor_token=int(tgt[0]))


def speculative_verify_stochastic(draft: Sequence[int], target_logits: np.ndarray, draft_probs: np.ndarray,
                                  rng: np.random.Generator, temperature: float = 1.0) -> Dict:
    """Leviathan et al. rejection sampling. draft_probs: (K-1, V) draft distribution
    q_j that produced d_{j+1}. Accept with prob min(1, p/q); on rejection resample
    from norm(max(p - q, 0))."""
    draft = list(map(int, draft))
    K = len(draft) + 1
    p_all = _softmax64(np.asarray(target_logits, dtype=np.float64) / temperature)
    committed, n_acc = [], 0
    for j in range(K - 1):
        x = draft[j]
        p, q = p_all[j], np.asarray(draft_probs[j], dtype=np.float64)
        r = rng.random()
        if r < min(1.0, p[x] / max(q[x], 1e-30)):
            committed.append(x)
            n_acc += 1
        else:
            resid = np.maximum(p - q, 0.0)
            s = resid.sum()
            resid = resid / s if s > 0 else p
            committed.append(int(rng.choice(len(p), p=resid)))
            break
    else:
        committed.append(int(rng.choice(p_all.shape[1], p=p_all[K - 1])))
    return dict(committed=committed, n_accepted=n_acc, anchor_dist=p_all[0])


# -----------------------------------------------------------------------------
# CPU NumPy SwiGLU MoE reference
# -----------------------------------------------------------------------------
def silu(x):
    x = np.asarray(x, dtype=np.float32)
    return (x / (1.0 + np.exp(-x, dtype=np.float32))).astype(np.float32)


def fake_quant_4bit(w: np.ndarray, group: int = 64) -> np.ndarray:
    """MLX-style affine 4-bit quantization/dequantization along the last axis."""
    *lead, n = w.shape
    if n % group:
        group = max(dd for dd in range(1, min(group, n) + 1) if n % dd == 0)
    g = w.reshape(-1, n // group, group).astype(np.float32)
    mn = g.min(axis=-1, keepdims=True)
    mx_ = g.max(axis=-1, keepdims=True)
    scale = np.maximum((mx_ - mn) / 15.0, 1e-12)
    q = np.clip(np.round((g - mn) / scale), 0, 15)
    deq = q * scale + mn
    return deq.reshape(*lead, n).astype(np.float32)


@dataclass
class MoELayer:
    d_model: int
    d_ff: int
    E: int
    k: int
    n_shared: int = 0
    router: str = "softmax"
    norm_topk_prob: bool = False
    routed_scaling: float = 1.0
    Wg: np.ndarray = field(default=None, repr=False)
    Wu: np.ndarray = field(default=None, repr=False)
    Wd: np.ndarray = field(default=None, repr=False)
    Sg: np.ndarray = field(default=None, repr=False)
    Su: np.ndarray = field(default=None, repr=False)
    Sd: np.ndarray = field(default=None, repr=False)
    Wr: np.ndarray = field(default=None, repr=False)

    @staticmethod
    def random(d_model, d_ff, E, k, n_shared=0, seed=0, quantize=True, **kw) -> "MoELayer":
        rng = np.random.default_rng(seed)
        s_in, s_dn = 1.0 / math.sqrt(d_model), 1.0 / math.sqrt(d_ff)
        Wg = rng.normal(0, s_in, (E, d_model, d_ff)).astype(np.float32)
        Wu = rng.normal(0, s_in, (E, d_model, d_ff)).astype(np.float32)
        Wd = rng.normal(0, s_dn, (E, d_ff, d_model)).astype(np.float32)
        if quantize:
            Wg, Wu, Wd = fake_quant_4bit(Wg), fake_quant_4bit(Wu), fake_quant_4bit(Wd)
        lay = MoELayer(d_model, d_ff, E, k, n_shared, **kw)
        lay.Wg, lay.Wu, lay.Wd = Wg, Wu, Wd
        if n_shared:
            lay.Sg = rng.normal(0, s_in, (d_model, d_ff * n_shared)).astype(np.float32)
            lay.Su = rng.normal(0, s_in, (d_model, d_ff * n_shared)).astype(np.float32)
            lay.Sd = rng.normal(0, s_dn, (d_ff * n_shared, d_model)).astype(np.float32)
        lay.Wr = rng.normal(0, 1.0 / math.sqrt(d_model), (d_model, E)).astype(np.float32)
        return lay

    def logits(self, x: np.ndarray) -> np.ndarray:
        return (x.astype(np.float32) @ self.Wr).astype(np.float32)

    def probs(self, x: np.ndarray) -> np.ndarray:
        return router_probs(self.logits(x), self.router)

    def expert_params(self) -> int:
        return 3 * self.d_model * self.d_ff

    def expert(self, e: int, x: np.ndarray) -> np.ndarray:
        g = x @ self.Wg[e]
        u = x @ self.Wu[e]
        return ((silu(g) * u) @ self.Wd[e]).astype(np.float32)

    def shared(self, x: np.ndarray) -> np.ndarray:
        if not self.n_shared:
            return np.zeros((x.shape[0], self.d_model), dtype=np.float32)
        return ((silu(x @ self.Sg) * (x @ self.Su)) @ self.Sd).astype(np.float32)

    def forward_routed(self, x: np.ndarray, ids: np.ndarray, w: np.ndarray, sequential: bool = False):
        """Grouped (expert-major) SwiGLU evaluation: each distinct expert's weights
        are 'read' once and applied to all tokens routed to it. sequential=True
        emulates K=1 decode: every (token, expert) pair is its own read.
        Returns (output, routed_expert_reads, distinct_experts_loaded)."""
        x = np.asarray(x, dtype=np.float32)
        T = x.shape[0]
        out = np.zeros((T, self.d_model), dtype=np.float32)
        reads = 0
        distinct = set()
        if sequential:
            for t in range(T):
                for j in range(ids.shape[1]):
                    e = int(ids[t, j])
                    if e < 0:
                        continue
                    out[t] += w[t, j] * self.expert(e, x[t:t + 1])[0]
                    reads += 1
                    distinct.add(e)
        else:
            for e in np.unique(ids[ids >= 0]):
                ts, js = np.nonzero(ids == e)
                ye = self.expert(int(e), x[ts])
                out[ts] += w[ts, js][:, None] * ye
                reads += 1
                distinct.add(int(e))
        out += self.shared(x)
        return out, reads, len(distinct)


def compare_forwards(layer: MoELayer, x: np.ndarray, K: Optional[int] = None, C: Optional[int] = None,
                     scoring: str = "position_priority", policy: str = "substitute") -> Dict:
    """(a) non-speculative K=1 sequential, (b) naive K-token verification,
    (c) MoE-Spec C-capped verification. x: (K, d_model) MoE inputs."""
    x = np.asarray(x, dtype=np.float32)
    K = K or x.shape[0]
    x = x[:K]
    probs = layer.probs(x)
    nat_ids, nat_w = natural_routing(probs, layer.k, layer.norm_topk_prob, layer.routed_scaling)
    y_seq, reads_seq, _ = layer.forward_routed(x, nat_ids, nat_w, sequential=True)
    y_naive, reads_naive, uniq_naive = layer.forward_routed(x, nat_ids, nat_w, sequential=False)
    b = budget_experts(probs, layer.k, C, scoring, policy, layer.norm_topk_prob, layer.routed_scaling)
    y_spec, reads_spec, uniq_spec = layer.forward_routed(x, b.ids, b.w, sequential=False)
    eb = layer.expert_params() * BPW / 8.0
    return dict(
        y_seq=y_seq, y_naive=y_naive, y_spec=y_spec, budget=b,
        seq_vs_naive_maxabs=float(np.max(np.abs(y_seq - y_naive))),
        pos0_spec_vs_naive_maxabs=float(np.max(np.abs(y_spec[0] - y_naive[0]))),
        expert_reads=dict(sequential=reads_seq, naive=reads_naive, moespec=reads_spec),
        unique_experts=dict(naive=uniq_naive, moespec=uniq_spec, budget=b.C),
        routed_expert_bytes=dict(sequential=reads_seq * eb, naive=reads_naive * eb, moespec=reads_spec * eb),
    )


# -----------------------------------------------------------------------------
# Synthetic router distributions with controllable skew / temporal locality
# -----------------------------------------------------------------------------
def synthetic_router_logits(rng: np.random.Generator, K: int, E: int, skew: float = 1.0,
                            locality: float = 0.0, n_windows: int = 1) -> np.ndarray:
    """Returns (n_windows, K, E) logits. skew scales a fixed per-expert popularity
    bias (Zipf-like); locality in [0,1] mixes each position's hidden state with the
    previous one."""
    pop = skew * np.log(1.0 / (1.0 + np.arange(E)))
    pop = pop[rng.permutation(E)]
    Wr = rng.normal(0, 1.0, (64, E))
    out = np.zeros((n_windows, K, E), dtype=np.float32)
    for n in range(n_windows):
        h_prev = None
        for t in range(K):
            h = rng.normal(0, 1.0, 64)
            if h_prev is not None and locality > 0:
                h = locality * h_prev + math.sqrt(max(1 - locality ** 2, 0.0)) * h
            h_prev = h
            out[n, t] = (h @ Wr) / 8.0 * 3.0 + pop
    return out


if __name__ == "__main__":
    print(f"{EXP_ID} | family={FAMILY} | builder={BUILDER} | bottleneck={BOTTLENECK}")
    print(f"kill_criteria: {KILL_CRITERIA}")
    for m in (DEEPSEEK_V2_LITE, LING_MINI_2):
        print(format_roofline(m))
        print()
