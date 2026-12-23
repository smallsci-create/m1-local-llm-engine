"""Candidate #9 - Absorbed Latent MLA KV Cache (DeepSeek-V2-Lite-Chat-4bit-mlx).

Wave 5 Custom Algorithm Lab, Structure Inventor (AL-3), Module A3.

Provenance
----------
origin           = CUSTOM   (custom NumPy reference + custom MLX patch in bench_m1_mlx.py;
                             the MLA matrix-absorption algebra itself is from DeepSeek-V2,
                             arXiv:2405.04434, Sec. 2.1.3 / Appendix C)
mechanism_novel  = NO       (lossless algebraic absorption used to fix mlx-lm 0.32.2's
                             decompressed per-head KV cache)
hardware_timings = PENDING_M1

Conventions (match mlx-lm 0.32.2 ``mlx_lm/models/deepseek_v2.py``)
-----------------------------------------------------------------
* Row-vector convention: ``nn.Linear`` stores ``weight`` as [out, in], y = x @ W.T.
* ``kv_b_proj.weight`` has shape [H * (d_nope + d_v), d_c]; reshaped to
  [H, d_nope + d_v, d_c] and split into W_UK [H, d_nope, d_c] and W_UV [H, d_v, d_c].
    k_nope_h = c_KV @ W_UK_h.T        v_h = c_KV @ W_UV_h.T
* ``c_KV`` is cached AFTER ``kv_a_layernorm`` (RMSNorm); ``k_R`` is cached AFTER RoPE.
* RoPE is the interleaved ("traditional=True") rotation mlx-lm uses for DeepSeek, with an
  optional YaRN mscale multiplier applied to q_pe and k_pe.
* Softmax scale = q_head_dim ** -0.5 (= 192 ** -0.5), optionally times YaRN mscale**2.

Algebra (exact, per head h)
---------------------------
  q_nope_h . k_nope_h,t = q_nope_h . (W_UK_h c_t) = (W_UK_h.T q_nope_h) . c_t
      => q_nope_abs_h = einsum('...hd,hdr->...hr', q_nope, W_UK)     (W_UK absorbed into Q)
  o_h = sum_t a_t v_h,t = sum_t a_t (W_UV_h c_t) = W_UV_h (sum_t a_t c_t)
      => explicit: v_h = o_lat_h @ W_UV_h.T, then o_proj
      => fused:    y   = sum_h o_lat_h @ M_h, M_h = W_UV_h.T @ W_O[:, h*d_v:(h+1)*d_v].T
                   (W_O_abs[h] = M_h.T, shape [hidden, d_c]; mlx-lm layout: W_O_abs_h = W_O_h @ W_UV_h)
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Optional

import numpy as np

# --------------------------------------------------------------------------------------
# DeepSeek-V2-Lite ground truth (bounds.md)
# --------------------------------------------------------------------------------------
DS_V2_LITE = dict(
    num_layers=27,
    hidden_size=2048,
    num_heads=16,
    kv_lora_rank=512,
    qk_nope_head_dim=128,
    qk_rope_head_dim=64,
    v_head_dim=128,
)

# Non-KV per-token traffic of DeepSeek-V2-Lite at 4.5 bpw (bounds.md Sec. 2.2):
#   MLA projections 209,018,880 + dense layer 0 37,822,464 + shared experts 253,034,496
#   + routed experts (top-6) 759,103,488 + routers 1,916,928 + LM head 117,964,800
#   + embedding row 1,152 + norms 263,296 = 1,379,125,504
DS_NON_KV_BYTES_PER_TOKEN = 1_379_125_504

M1_BANDWIDTH_GBS = 68.25
M1_FP16_GFLOPS = 5200.0
M1_FP32_GFLOPS = 2600.0
M1_FP16_RIDGE = M1_FP16_GFLOPS / M1_BANDWIDTH_GBS   # 76.1905 FLOPs/byte
M1_FP32_RIDGE = M1_FP32_GFLOPS / M1_BANDWIDTH_GBS   # 38.0952 FLOPs/byte
KV_B_BYTES_4P5BPW = 31_850_496                       # kv_b_proj, all 27 layers, 4.5 bpw


# --------------------------------------------------------------------------------------
# Building blocks
# --------------------------------------------------------------------------------------
def rms_norm(x: np.ndarray, weight: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """RMSNorm as in mlx.nn.RMSNorm."""
    ms = np.mean(x * x, axis=-1, keepdims=True)
    return (x * (1.0 / np.sqrt(ms + eps)).astype(x.dtype)) * weight


def rope_interleaved(x: np.ndarray, positions: np.ndarray, base: float = 10000.0,
                     mscale: float = 1.0) -> np.ndarray:
    """Interleaved rotary embedding (mlx ``mx.fast.rope(..., traditional=True)``).

    x: [..., L, d_rope]; positions: [L] absolute positions.
    Pair (x[2i], x[2i+1]) is rotated by angle pos * base^(-2i/d).
    """
    d = x.shape[-1]
    assert d % 2 == 0
    half = d // 2
    inv_freq = base ** (-np.arange(half, dtype=np.float64) / half)
    ang = np.asarray(positions, dtype=np.float64)[:, None] * inv_freq[None, :]  # [L, half]
    cos = np.cos(ang).astype(x.dtype)
    sin = np.sin(ang).astype(x.dtype)
    x = x * np.asarray(mscale, dtype=x.dtype)
    x1 = x[..., 0::2]
    x2 = x[..., 1::2]
    out = np.empty_like(x)
    out[..., 0::2] = x1 * cos - x2 * sin
    out[..., 1::2] = x1 * sin + x2 * cos
    return out


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    m = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - m)
    return e / np.sum(e, axis=axis, keepdims=True)


def causal_mask(q_positions: np.ndarray, k_positions: np.ndarray) -> np.ndarray:
    """[Lq, Lk] boolean, True where key position <= query position."""
    return k_positions[None, :] <= q_positions[:, None]


# --------------------------------------------------------------------------------------
# Weights
# --------------------------------------------------------------------------------------
@dataclass
class MLAWeights:
    hidden_size: int
    num_heads: int
    kv_lora_rank: int
    qk_nope_head_dim: int
    qk_rope_head_dim: int
    v_head_dim: int
    w_q: np.ndarray            # [H*(d_nope+d_rope), hidden]
    w_kv_a: np.ndarray         # [d_c + d_rope, hidden]
    kv_a_norm_w: np.ndarray    # [d_c]
    w_kv_b: np.ndarray         # [H*(d_nope+d_v), d_c]
    w_o: np.ndarray            # [hidden, H*d_v]
    rope_base: float = 10000.0
    rope_mscale: float = 1.0       # YaRN mscale applied to q_pe/k_pe
    softmax_mscale: float = 1.0    # YaRN mscale**2 applied to the softmax scale
    rms_eps: float = 1e-6
    _fused: Dict[str, np.ndarray] = field(default_factory=dict, repr=False)

    @property
    def q_head_dim(self) -> int:
        return self.qk_nope_head_dim + self.qk_rope_head_dim

    @property
    def scale(self) -> float:
        return self.q_head_dim ** -0.5 * self.softmax_mscale

    @property
    def w_uk(self) -> np.ndarray:
        H, dn, dv, dc = self.num_heads, self.qk_nope_head_dim, self.v_head_dim, self.kv_lora_rank
        return self.w_kv_b.reshape(H, dn + dv, dc)[:, :dn, :]

    @property
    def w_uv(self) -> np.ndarray:
        H, dn, dv, dc = self.num_heads, self.qk_nope_head_dim, self.v_head_dim, self.kv_lora_rank
        return self.w_kv_b.reshape(H, dn + dv, dc)[:, dn:, :]

    @property
    def w_o_abs(self) -> np.ndarray:
        """Fused output absorption, mlx-lm layout: W_O_abs[h] = W_O_h @ W_UV_h, [H, hidden, d_c]."""
        if "w_o_abs" not in self._fused:
            H, dv = self.num_heads, self.v_head_dim
            w_o_h = self.w_o.reshape(self.hidden_size, H, dv)        # [hidden, H, d_v]
            m = np.einsum("hvr,ohv->hro", self.w_uv, w_o_h)           # [H, d_c, hidden]
            self._fused["w_o_abs"] = np.ascontiguousarray(m.transpose(0, 2, 1))
        return self._fused["w_o_abs"]

    def astype(self, dtype) -> "MLAWeights":
        return MLAWeights(
            self.hidden_size, self.num_heads, self.kv_lora_rank, self.qk_nope_head_dim,
            self.qk_rope_head_dim, self.v_head_dim,
            self.w_q.astype(dtype), self.w_kv_a.astype(dtype), self.kv_a_norm_w.astype(dtype),
            self.w_kv_b.astype(dtype), self.w_o.astype(dtype),
            self.rope_base, self.rope_mscale, self.softmax_mscale, self.rms_eps)

    @staticmethod
    def random(seed: int = 0, dtype=np.float32, rope_mscale: float = 1.0,
               softmax_mscale: float = 1.0, **dims) -> "MLAWeights":
        d = dict(DS_V2_LITE)
        d.pop("num_layers")
        d.update(dims)
        rng = np.random.default_rng(seed)
        hs, H = d["hidden_size"], d["num_heads"]
        dc, dn, dr, dv = (d["kv_lora_rank"], d["qk_nope_head_dim"],
                          d["qk_rope_head_dim"], d["v_head_dim"])

        def rnd(*shape, fan_in):
            return (rng.standard_normal(shape) / math.sqrt(fan_in)).astype(dtype)

        return MLAWeights(
            hs, H, dc, dn, dr, dv,
            w_q=rnd(H * (dn + dr), hs, fan_in=hs),
            w_kv_a=rnd(dc + dr, hs, fan_in=hs),
            kv_a_norm_w=(1.0 + 0.1 * rng.standard_normal(dc)).astype(dtype),
            w_kv_b=rnd(H * (dn + dv), dc, fan_in=dc),
            w_o=rnd(hs, H * dv, fan_in=H * dv),
            rope_mscale=rope_mscale, softmax_mscale=softmax_mscale)


# --------------------------------------------------------------------------------------
# Caches
# --------------------------------------------------------------------------------------
class DecompressedKVCache:
    """mlx-lm 0.32.2 layout: keys [B, H, T, d_nope + d_rope], values [B, H, T, d_v]."""

    kind = "decompressed"

    def __init__(self, dtype=np.float32, store_dtype=None):
        self.dtype = np.dtype(dtype)                       # compute dtype
        self.store_dtype = np.dtype(store_dtype or dtype)  # cache storage dtype (e.g. fp16)
        self.keys = None
        self.values = None
        self.offset = 0

    def update_and_fetch(self, keys, values):
        keys = keys.astype(self.store_dtype)
        values = values.astype(self.store_dtype)
        if self.keys is None:
            self.keys, self.values = keys, values
        else:
            self.keys = np.concatenate([self.keys, keys], axis=2)
            self.values = np.concatenate([self.values, values], axis=2)
        self.offset = self.keys.shape[2]
        return self.keys.astype(self.dtype), self.values.astype(self.dtype)

    def nbytes(self) -> int:
        if self.keys is None:
            return 0
        return int(self.keys.nbytes + self.values.nbytes)

    def elems_per_token_per_layer(self) -> int:
        if self.keys is None:
            return 0
        B, T = self.keys.shape[0], self.keys.shape[2]
        return int((self.keys.size + self.values.size) // (B * T))


class LatentMLAKVCache:
    """Absorbed latent layout: c_kv [B, T, d_c] (post kv_a_layernorm) + k_rope [B, T, d_rope]
    (post RoPE, shared across heads, stored once)."""

    kind = "latent"

    def __init__(self, dtype=np.float32, store_dtype=None):
        self.dtype = np.dtype(dtype)
        self.store_dtype = np.dtype(store_dtype or dtype)
        self.c_kv = None
        self.k_rope = None
        self.offset = 0

    def update_and_fetch(self, c_kv, k_rope):
        c_kv = c_kv.astype(self.store_dtype)
        k_rope = k_rope.astype(self.store_dtype)
        if self.c_kv is None:
            self.c_kv, self.k_rope = c_kv, k_rope
        else:
            self.c_kv = np.concatenate([self.c_kv, c_kv], axis=1)
            self.k_rope = np.concatenate([self.k_rope, k_rope], axis=1)
        self.offset = self.c_kv.shape[1]
        return self.c_kv.astype(self.dtype), self.k_rope.astype(self.dtype)

    def nbytes(self) -> int:
        if self.c_kv is None:
            return 0
        return int(self.c_kv.nbytes + self.k_rope.nbytes)

    def elems_per_token_per_layer(self) -> int:
        if self.c_kv is None:
            return 0
        B, T = self.c_kv.shape[0], self.c_kv.shape[1]
        return int((self.c_kv.size + self.k_rope.size) // (B * T))


# --------------------------------------------------------------------------------------
# Shared projections
# --------------------------------------------------------------------------------------
def _project_q_kv(w: MLAWeights, x: np.ndarray, offset: int):
    """x [B, L, hidden] -> q_nope [B,H,L,dn], q_pe [B,H,L,dr] (roped),
    c_kv [B,L,dc] (post kv_a_layernorm), k_pe [B,L,dr] (roped, shared across heads)."""
    B, L, _ = x.shape
    H, dn, dr, dc = w.num_heads, w.qk_nope_head_dim, w.qk_rope_head_dim, w.kv_lora_rank
    q = (x @ w.w_q.T).reshape(B, L, H, dn + dr).transpose(0, 2, 1, 3)
    q_nope, q_pe = q[..., :dn], q[..., dn:]
    ckv = x @ w.w_kv_a.T
    compressed, k_pe = ckv[..., :dc], ckv[..., dc:]
    c_kv = rms_norm(compressed, w.kv_a_norm_w, w.rms_eps)
    pos = offset + np.arange(L)
    q_pe = rope_interleaved(q_pe, pos, w.rope_base, w.rope_mscale)
    k_pe = rope_interleaved(k_pe, pos, w.rope_base, w.rope_mscale)
    return q_nope, q_pe, c_kv, k_pe


# --------------------------------------------------------------------------------------
# (a) Baseline: standard decompressed MLA (mlx-lm 0.32.2)
# --------------------------------------------------------------------------------------
class DecompressedMLAAttention:
    """Reference implementation of mlx-lm 0.32.2 DeepseekV2Attention.

    Cache stores concat(k_nope, k_pe) [d_nope + d_rope] and v [d_v] per head
    = H * (d_nope + d_rope + d_v) elements per layer per token (5,120 for DS-V2-Lite).
    """

    def __init__(self, w: MLAWeights):
        self.w = w

    def make_cache(self, dtype=np.float32, store_dtype=None) -> DecompressedKVCache:
        return DecompressedKVCache(dtype, store_dtype)

    def __call__(self, x: np.ndarray, cache: Optional[DecompressedKVCache] = None,
                 causal: bool = True, return_scores: bool = False):
        w = self.w
        B, L, _ = x.shape
        H, dn, dr, dv = w.num_heads, w.qk_nope_head_dim, w.qk_rope_head_dim, w.v_head_dim
        offset = cache.offset if cache is not None else 0
        q_nope, q_pe, c_kv, k_pe = _project_q_kv(w, x, offset)

        kv = (c_kv @ w.w_kv_b.T).reshape(B, L, H, dn + dv).transpose(0, 2, 1, 3)
        k_nope, values = kv[..., :dn], kv[..., dn:]
        k_pe_rep = np.broadcast_to(k_pe[:, None], (B, H, L, dr))
        keys = np.concatenate([k_nope, k_pe_rep], axis=-1)
        if cache is not None:
            keys, values = cache.update_and_fetch(keys, values)
        queries = np.concatenate([q_nope, q_pe], axis=-1)

        T = keys.shape[2]
        scores = np.einsum("bhld,bhtd->bhlt", queries, keys) * np.asarray(w.scale, x.dtype)
        if causal:
            m = causal_mask(offset + np.arange(L), np.arange(T))
            scores = np.where(m[None, None], scores, np.asarray(-np.inf, x.dtype))
        a = softmax(scores, axis=-1)
        out = np.einsum("bhlt,bhtv->bhlv", a, values)
        out = out.transpose(0, 2, 1, 3).reshape(B, L, H * dv)
        y = out @ w.w_o.T
        if return_scores:
            return y, a
        return y


# --------------------------------------------------------------------------------------
# (b) Absorbed latent MLA
# --------------------------------------------------------------------------------------
class AbsorbedLatentMLAAttention:
    """Stores ONLY post-norm c_KV [d_c] + post-RoPE k_R [d_rope] per layer per token
    (576 elements for DS-V2-Lite).

    output_mode:
      "explicit" - latent weighted sum o_lat [H, d_c]; v_h = o_lat_h @ W_UV_h.T; then o_proj.
      "fused"    - y = sum_h o_lat_h @ W_O_abs[h].T with W_O_abs[h] = W_O_h @ W_UV_h.
    """

    def __init__(self, w: MLAWeights, output_mode: str = "explicit"):
        assert output_mode in ("explicit", "fused")
        self.w = w
        self.output_mode = output_mode

    def make_cache(self, dtype=np.float32, store_dtype=None) -> LatentMLAKVCache:
        return LatentMLAKVCache(dtype, store_dtype)

    def __call__(self, x: np.ndarray, cache: Optional[LatentMLAKVCache] = None,
                 causal: bool = True, return_scores: bool = False):
        w = self.w
        B, L, _ = x.shape
        offset = cache.offset if cache is not None else 0
        q_nope, q_pe, c_kv, k_pe = _project_q_kv(w, x, offset)

        if cache is not None:
            c_all, k_all = cache.update_and_fetch(c_kv, k_pe)
        else:
            c_all, k_all = c_kv, k_pe
        T = c_all.shape[1]

        # W_UK absorbed into the query: [B,H,L,dn] x [H,dn,dc] -> [B,H,L,dc]
        q_nope_abs = np.einsum("bhld,hdr->bhlr", q_nope, w.w_uk)
        scores = np.einsum("bhlr,btr->bhlt", q_nope_abs, c_all)
        scores = scores + np.einsum("bhlr,btr->bhlt", q_pe, k_all)
        scores = scores * np.asarray(w.scale, x.dtype)
        if causal:
            m = causal_mask(offset + np.arange(L), np.arange(T))
            scores = np.where(m[None, None], scores, np.asarray(-np.inf, x.dtype))
        a = softmax(scores, axis=-1)

        # latent weighted sum: [B,H,L,dc]
        o_lat = np.einsum("bhlt,btr->bhlr", a, c_all)
        if self.output_mode == "explicit":
            v = np.einsum("bhlr,hvr->bhlv", o_lat, w.w_uv)          # W_UV after attention
            B_, L_ = v.shape[0], v.shape[2]
            y = v.transpose(0, 2, 1, 3).reshape(B_, L_, -1) @ w.w_o.T
        else:
            y = np.einsum("bhlr,hor->blo", o_lat, w.w_o_abs)        # W_UV fused into W_O
        if return_scores:
            return y, a
        return y


# --------------------------------------------------------------------------------------
# (c) Byte traffic / KV memory / FLOPs / arithmetic intensity accounting
# --------------------------------------------------------------------------------------
def kv_elems_per_layer_token(latent: bool, dims: dict = DS_V2_LITE) -> int:
    if latent:
        return dims["kv_lora_rank"] + dims["qk_rope_head_dim"]
    return dims["num_heads"] * (dims["qk_nope_head_dim"] + dims["qk_rope_head_dim"]
                                + dims["v_head_dim"])


def accounting(context: int, kv_dtype_bytes: int = 2, dims: dict = DS_V2_LITE) -> dict:
    """Exact decode accounting for one decode token at KV length ``context`` (all layers).

    FLOPs: 2 per MAC, over the KV loop plus kv_b-related work, per decode token.
    Decompressed (per layer): scores 2*H*(dn+dr)*N + weighted sum 2*H*dv*N
                              + kv_b expansion of the new token 2*dc*H*(dn+dv).
    Absorbed (per layer):     q absorption 2*H*dn*dc + scores 2*H*(dc+dr)*N
                              + latent sum 2*H*dc*N + output absorption 2*H*dv*dc.
    """
    L, H = dims["num_layers"], dims["num_heads"]
    dc, dn, dr, dv = (dims["kv_lora_rank"], dims["qk_nope_head_dim"],
                      dims["qk_rope_head_dim"], dims["v_head_dim"])
    N = int(context)
    e_dec = kv_elems_per_layer_token(False, dims)
    e_lat = kv_elems_per_layer_token(True, dims)

    dec_kv_per_tok = L * e_dec * kv_dtype_bytes
    lat_kv_per_tok = L * e_lat * kv_dtype_bytes
    dec_kv = dec_kv_per_tok * N
    lat_kv = lat_kv_per_tok * N
    base_total = DS_NON_KV_BYTES_PER_TOKEN + dec_kv
    new_total = DS_NON_KV_BYTES_PER_TOKEN + lat_kv

    dec_scores = L * 2 * H * (dn + dr) * N
    dec_wsum = L * 2 * H * dv * N
    dec_kvb = L * 2 * dc * H * (dn + dv)
    dec_flops = dec_scores + dec_wsum + dec_kvb

    ab_qabs = L * 2 * H * dn * dc
    ab_scores = L * 2 * H * (dc + dr) * N
    ab_lsum = L * 2 * H * dc * N
    ab_oabs = L * 2 * H * dv * dc
    ab_flops = ab_qabs + ab_scores + ab_lsum + ab_oabs
    ab_kvloop = ab_scores + ab_lsum

    def ms_compute(flops, gflops):
        return flops / (gflops * 1e9) * 1e3

    def ms_mem(nbytes):
        return nbytes / (M1_BANDWIDTH_GBS * 1e9) * 1e3

    return dict(
        context=N,
        kv_elems_per_layer_token_decompressed=e_dec,
        kv_elems_per_layer_token_latent=e_lat,
        kv_ratio=e_dec / e_lat,
        kv_bytes_per_context_token_decompressed=dec_kv_per_tok,
        kv_bytes_per_context_token_latent=lat_kv_per_tok,
        kv_bytes_decompressed=dec_kv,
        kv_bytes_latent=lat_kv,
        kv_bytes_saved=dec_kv - lat_kv,
        kv_bytes_reduction_pct=100.0 * (1 - lat_kv / dec_kv),
        non_kv_bytes=DS_NON_KV_BYTES_PER_TOKEN,
        bytes_per_token_baseline=base_total,
        bytes_per_token_absorbed=new_total,
        kv_share_baseline_pct=100.0 * dec_kv / base_total,
        kv_share_absorbed_of_baseline_pct=100.0 * lat_kv / base_total,
        kv_share_absorbed_of_new_pct=100.0 * lat_kv / new_total,
        decode_speedup_cap_pct=100.0 * (base_total / new_total - 1),
        ceiling_tok_s_baseline_68gbs=M1_BANDWIDTH_GBS * 1e9 / base_total,
        ceiling_tok_s_absorbed_68gbs=M1_BANDWIDTH_GBS * 1e9 / new_total,
        flops=dict(
            decompressed_scores=dec_scores, decompressed_weighted_sum=dec_wsum,
            decompressed_kv_b_expand=dec_kvb, decompressed_total=dec_flops,
            absorbed_q_absorption=ab_qabs, absorbed_scores=ab_scores,
            absorbed_latent_weighted_sum=ab_lsum, absorbed_output_absorption=ab_oabs,
            absorbed_total=ab_flops, absorbed_kv_loop=ab_kvloop,
            absorbed_over_decompressed=ab_flops / dec_flops,
        ),
        arithmetic_intensity=dict(
            absorbed_kv_loop=ab_kvloop / lat_kv,
            absorbed_incl_absorption_kv_bytes_only=ab_flops / lat_kv,
            absorbed_incl_absorption_and_kvb_weights=ab_flops / (lat_kv + KV_B_BYTES_4P5BPW),
            decompressed_kv_loop=(dec_scores + dec_wsum) / dec_kv,
            m1_fp16_ridge=M1_FP16_RIDGE,
            m1_fp32_ridge=M1_FP32_RIDGE,
        ),
        roofline_ms=dict(
            absorbed_fp16_compute_lb=ms_compute(ab_flops, M1_FP16_GFLOPS),
            absorbed_fp32_compute_lb=ms_compute(ab_flops, M1_FP32_GFLOPS),
            latent_kv_memory_lb=ms_mem(lat_kv),
            latent_kv_plus_kvb_memory_lb=ms_mem(lat_kv + KV_B_BYTES_4P5BPW),
            whole_token_memory_lb=ms_mem(new_total),
        ),
        kvb_weight_byte_delta=0,
        hardware_timings="PENDING_M1",
    )


def accounting_table(contexts=(2048, 4096)) -> str:
    rows = [accounting(c) for c in contexts]
    lines = [f"{'quantity':52s}" + "".join(f"{('N=' + str(r['context'])):>20s}" for r in rows)]

    def row(label, fn, fmt="{:,}"):
        lines.append(f"{label:52s}" + "".join(f"{fmt.format(fn(r)):>20s}" for r in rows))

    row("KV elems/layer/token decompressed", lambda r: r["kv_elems_per_layer_token_decompressed"])
    row("KV elems/layer/token latent", lambda r: r["kv_elems_per_layer_token_latent"])
    row("KV ratio", lambda r: r["kv_ratio"], "{:.6f}")
    row("KV bytes/context token decompressed", lambda r: r["kv_bytes_per_context_token_decompressed"])
    row("KV bytes/context token latent", lambda r: r["kv_bytes_per_context_token_latent"])
    row("KV bytes decompressed", lambda r: r["kv_bytes_decompressed"])
    row("KV bytes latent", lambda r: r["kv_bytes_latent"])
    row("KV bytes saved", lambda r: r["kv_bytes_saved"])
    row("bytes/token baseline (decompressed)", lambda r: r["bytes_per_token_baseline"])
    row("bytes/token absorbed", lambda r: r["bytes_per_token_absorbed"])
    row("KV share of baseline %", lambda r: r["kv_share_baseline_pct"], "{:.4f}")
    row("latent KV share of absorbed total %", lambda r: r["kv_share_absorbed_of_new_pct"], "{:.4f}")
    row("decode speedup cap % (byte bound)", lambda r: r["decode_speedup_cap_pct"], "{:.4f}")
    row("ceiling tok/s baseline @68.25GB/s", lambda r: r["ceiling_tok_s_baseline_68gbs"], "{:.4f}")
    row("ceiling tok/s absorbed @68.25GB/s", lambda r: r["ceiling_tok_s_absorbed_68gbs"], "{:.4f}")
    row("FLOPs decompressed attention", lambda r: r["flops"]["decompressed_total"])
    row("FLOPs absorbed attention", lambda r: r["flops"]["absorbed_total"])
    row("FLOPs ratio absorbed/decompressed", lambda r: r["flops"]["absorbed_over_decompressed"], "{:.4f}")
    row("AI absorbed KV-loop FLOPs/byte", lambda r: r["arithmetic_intensity"]["absorbed_kv_loop"], "{:.4f}")
    row("AI absorbed incl absorption (KV bytes)", lambda r: r["arithmetic_intensity"]["absorbed_incl_absorption_kv_bytes_only"], "{:.4f}")
    row("AI absorbed incl absorption + kv_b", lambda r: r["arithmetic_intensity"]["absorbed_incl_absorption_and_kvb_weights"], "{:.4f}")
    row("M1 FP16 ridge FLOPs/byte", lambda r: r["arithmetic_intensity"]["m1_fp16_ridge"], "{:.4f}")
    row("M1 FP32 ridge FLOPs/byte", lambda r: r["arithmetic_intensity"]["m1_fp32_ridge"], "{:.4f}")
    row("absorbed FP32 compute LB ms", lambda r: r["roofline_ms"]["absorbed_fp32_compute_lb"], "{:.5f}")
    row("latent KV memory LB ms", lambda r: r["roofline_ms"]["latent_kv_memory_lb"], "{:.5f}")
    lines.append("hardware tok/s: PENDING_M1")
    return "\n".join(lines)


# --------------------------------------------------------------------------------------
# Comparison metrics
# --------------------------------------------------------------------------------------
def compare(ref: np.ndarray, got: np.ndarray, proxy_seed: int = 1234,
            proxy_vocab: int = 1024) -> dict:
    """Error metrics between two attention outputs.

    'logit KL proxy': both outputs pass through a fixed random [hidden, proxy_vocab]
    projection (stand-in for the LM head, identical for both paths); reports
    KL(softmax(ref) || softmax(got)), mean and max over positions.
    """
    ref = np.asarray(ref, dtype=np.float64)
    got = np.asarray(got, dtype=np.float64)
    diff = np.abs(ref - got)
    denom = np.maximum(np.abs(ref), 1e-12)
    rng = np.random.default_rng(proxy_seed)
    head = rng.standard_normal((ref.shape[-1], proxy_vocab)) / math.sqrt(ref.shape[-1])
    lr = softmax(ref @ head, -1)
    lg = softmax(got @ head, -1)
    kl = np.sum(lr * (np.log(lr + 1e-300) - np.log(lg + 1e-300)), axis=-1)
    rf, gf = ref.reshape(-1), got.reshape(-1)
    cos = float(rf @ gf / (np.linalg.norm(rf) * np.linalg.norm(gf) + 1e-300))
    per_pos_cos = np.sum(ref * got, -1) / (np.linalg.norm(ref, axis=-1) * np.linalg.norm(got, axis=-1) + 1e-300)
    return dict(
        max_abs_err=float(diff.max()),
        mean_abs_err=float(diff.mean()),
        max_rel_err=float((diff / denom).max()),
        rel_l2_err=float(np.linalg.norm(diff) / (np.linalg.norm(ref) + 1e-300)),
        cosine_similarity=cos,
        min_position_cosine=float(per_pos_cos.min()),
        logit_kl_proxy_mean=float(max(kl.mean(), 0.0)),
        logit_kl_proxy_max=float(max(kl.max(), 0.0)),
        top1_agreement_proxy=float(np.mean(np.argmax(lr, -1) == np.argmax(lg, -1))),
    )


if __name__ == "__main__":
    print(accounting_table())
