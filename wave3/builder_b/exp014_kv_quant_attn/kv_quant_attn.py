#!/usr/bin/env python3
"""kv_quant_attn.py - EXP-014 (Wave 3 Sideways Search, Builder B, data-movement, decode).

Pre-registration (verbatim from /workspace/queue.tsv, row EXP-014):
  hypothesis : Quantize the KV cache of Qwen3-8B-4bit to 8-bit or 4-bit (mlx-lm kv_bits /
               QServe KV4 / KIVI-style) so the 4K KV read (~0.604 GB FP16, ~12% of
               bytes/token) shrinks to ~0.32 GB (Q8) or ~0.17 GB (Q4)
  predicted  : +0.6 tok/s decode for Q8 KV, +1.0 tok/s for Q4 KV (modeled 11.2 / 11.5 vs
               10.6 tok/s); grows with context but context is fixed at 4K
  kill       : kill if < +0.3 tok/s decode at 4K, or if quantized-KV dequant overhead makes
               it slower than FP16 KV, or top-1 agreement < 92%
  budget     : 45min build / 10min run
  source_ref : https://github.com/ml-explore/mlx-examples/pull/1075 ;
               https://arxiv.org/abs/2402.02750 ; https://arxiv.org/abs/2405.04532

This module is the CPU/NumPy reference for:
  1. Exact KV bytes/token math (FP16, Q8, Q4; group_size 32) for Qwen3-8B-4bit and
     DeepSeek-V2-Lite (decompressed per-head KV as cached by mlx-lm, and MLA latent).
  2. Per-group affine KV quantization with the exact packed layout consumed by
     fused_kv_quant_decode.metal:
        Q8: uint8 codes, 1 byte/element (element d -> byte d)
        Q4: uint8 packed pairs, element 2j -> low nibble (byte & 0x0F),
            element 2j+1 -> high nibble (byte >> 4)
        per group of 32 consecutive elements along head_dim: FP16 scale + FP16 bias
        dequant(x) = code * scale + bias   (same convention as mx.quantize affine)
     Groups run along head_dim ("per-channel" keys / "per-token" values), which is the
     mlx-lm QuantizedKVCache layout, so the reference matches what mlx-lm computes.
  3. flash_decode_quant_attn_ref: split-K FlashDecoding decode attention with online
     softmax, GQA sharing, head_dim 128 (Qwen3) and qk_dim 192 / v_dim 128 (DeepSeek),
     dequantizing K/V on the fly from packed buffers (never materializing a full FP16 KV).
  4. Top-1 token agreement evaluator vs the FP16-KV reference.

All byte counts here are exact arithmetic. All M1 timings are PENDING_M1.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

EXP_ID = "EXP-014"
FAMILY = "data-movement"
BUILDER = "B"
BOTTLENECK = "decode"
KILL_CRITERIA = ("kill if < +0.3 tok/s decode at 4K, or if quantized-KV dequant overhead "
                 "makes it slower than FP16 KV, or top-1 agreement < 92%")
SOURCE_REF = ("https://github.com/ml-explore/mlx-examples/pull/1075 ; "
              "https://arxiv.org/abs/2402.02750 ; https://arxiv.org/abs/2405.04532")
GROUP_SIZE = 32
TOP1_KILL_FLOOR = 0.92

M1_SPEC_BW_GBS = 68.25
M1_SUSTAINED_BW_GBS = 55.0  # planning value used by the queue's modeled predictions
DENSE_BASELINE_MODELED_TOK_S = 10.6


# --------------------------------------------------------------------------------------
# Model shapes
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class ModelShape:
    name: str
    layers: int
    n_q_heads: int
    n_kv_heads: int
    qk_dim: int
    v_dim: int
    active_weight_gb: float
    note: str = ""


QWEN3_8B = ModelShape(
    name="Qwen3-8B-4bit",
    layers=36, n_q_heads=32, n_kv_heads=8, qk_dim=128, v_dim=128,
    # 5.19 GB/token implied by 10.6 tok/s modeled at 55 GB/s, minus 0.604 GB FP16 KV at 4K
    active_weight_gb=55.0 / DENSE_BASELINE_MODELED_TOK_S - 0.603979776,
    note="GQA 4:1; hidden 4096; 4-bit g64 weights",
)

DSV2_LITE_DECOMPRESSED = ModelShape(
    name="DeepSeek-V2-Lite (decompressed per-head KV, as cached by mlx-lm 0.32.2)",
    layers=27, n_q_heads=16, n_kv_heads=16, qk_dim=192, v_dim=128,
    active_weight_gb=1.35,
    note="mlx_lm/models/deepseek_v2.py caches concat(k_nope, k_pe) [.,192] and values [.,128] "
         "per head, 16 heads -> MHA 1:1",
)

DSV2_LITE_MLA_LATENT = ModelShape(
    name="DeepSeek-V2-Lite (MLA latent cache: kv_lora_rank 512 + k_rope 64)",
    layers=27, n_q_heads=16, n_kv_heads=1, qk_dim=512 + 64, v_dim=0,
    active_weight_gb=1.35,
    note="hypothetical absorbed-MLA cache; NOT what mlx-lm 0.32.2 stores (it stores the "
         "decompressed KV). v_dim=0 because the latent is one tensor per token.",
)

SHAPES = {
    "qwen3_8b": QWEN3_8B,
    "dsv2_lite_decompressed": DSV2_LITE_DECOMPRESSED,
    "dsv2_lite_mla_latent": DSV2_LITE_MLA_LATENT,
}


# --------------------------------------------------------------------------------------
# Exact bytes math
# --------------------------------------------------------------------------------------
def kv_bytes_per_token_per_layer(shape: ModelShape, fmt: str, group_size: int = GROUP_SIZE,
                                 meta: str = "affine") -> float:
    """Bytes of KV stored per cached token per layer.

    fmt  : 'fp16' | 'q8' | 'q4'
    meta : 'affine'     -> FP16 scale + FP16 bias per group (4 B/group; mlx-lm + this kernel)
           'scale_only' -> FP16 scale per group only (2 B/group; symmetric Q8_0/Q4_0 style)
    """
    elems_k = shape.n_kv_heads * shape.qk_dim
    elems_v = shape.n_kv_heads * shape.v_dim
    if fmt == "fp16":
        return float(2 * (elems_k + elems_v))
    if fmt not in ("q8", "q4"):
        raise ValueError(f"unknown fmt {fmt}")
    code_bytes = 1.0 if fmt == "q8" else 0.5
    meta_per_group = {"affine": 4, "scale_only": 2}[meta]
    if shape.qk_dim % group_size or (shape.v_dim and shape.v_dim % group_size):
        raise ValueError("head dims must be multiples of group_size")
    groups = shape.n_kv_heads * (shape.qk_dim // group_size + shape.v_dim // group_size)
    return (elems_k + elems_v) * code_bytes + groups * meta_per_group


def kv_bytes(shape: ModelShape, ctx: int, fmt: str, group_size: int = GROUP_SIZE,
             meta: str = "affine") -> int:
    per = kv_bytes_per_token_per_layer(shape, fmt, group_size, meta)
    total = per * shape.layers * ctx
    assert float(total).is_integer(), total
    return int(total)


def bytes_table(contexts: Sequence[int] = (1024, 4096), group_size: int = GROUP_SIZE) -> List[Dict]:
    rows = []
    for key, shape in SHAPES.items():
        for ctx in contexts:
            fp16 = kv_bytes(shape, ctx, "fp16")
            row = {"shape": key, "name": shape.name, "ctx": ctx, "fp16_bytes": fp16}
            for fmt in ("q8", "q4"):
                for meta in ("affine", "scale_only"):
                    b = kv_bytes(shape, ctx, fmt, group_size, meta)
                    row[f"{fmt}_{meta}_bytes"] = b
                    row[f"{fmt}_{meta}_ratio"] = fp16 / b
            w = shape.active_weight_gb * 1e9
            row["weights_bytes_modeled"] = w
            row["fp16_total_bytes_modeled"] = w + fp16
            for fmt in ("q8", "q4"):
                tot = w + row[f"{fmt}_affine_bytes"]
                row[f"{fmt}_total_bytes_modeled"] = tot
                row[f"{fmt}_modeled_speedup"] = (w + fp16) / tot
            rows.append(row)
    return rows


def format_bytes_table(contexts: Sequence[int] = (1024, 4096)) -> str:
    lines = []
    hdr = (f"{'model':<26}{'ctx':>6}{'FP16 KV B':>15}{'Q8 aff B':>14}{'Q8 s-only B':>14}"
           f"{'Q4 aff B':>14}{'Q4 s-only B':>14}{'FP16/Q8aff':>11}{'FP16/Q4aff':>11}")
    lines.append(hdr)
    lines.append("-" * len(hdr))
    for r in bytes_table(contexts):
        lines.append(
            f"{r['shape']:<26}{r['ctx']:>6}{r['fp16_bytes']:>15,}{r['q8_affine_bytes']:>14,}"
            f"{r['q8_scale_only_bytes']:>14,}{r['q4_affine_bytes']:>14,}"
            f"{r['q4_scale_only_bytes']:>14,}{r['q8_affine_ratio']:>11.3f}{r['q4_affine_ratio']:>11.3f}")
    lines.append("")
    lines.append("Modeled bandwidth ceilings (NOT measurements; M1 tok/s = PENDING_M1):")
    hdr2 = (f"{'model':<26}{'ctx':>6}{'weights GB':>12}{'FP16 tok/s':>12}{'Q8 tok/s':>10}"
            f"{'Q4 tok/s':>10}{'Q8 delta':>10}{'Q4 delta':>10}")
    lines.append(hdr2)
    lines.append("-" * len(hdr2))
    for r in bytes_table(contexts):
        bw = M1_SUSTAINED_BW_GBS * 1e9
        t16 = bw / r["fp16_total_bytes_modeled"]
        t8 = bw / r["q8_total_bytes_modeled"]
        t4 = bw / r["q4_total_bytes_modeled"]
        lines.append(f"{r['shape']:<26}{r['ctx']:>6}{r['weights_bytes_modeled']/1e9:>12.3f}"
                     f"{t16:>12.2f}{t8:>10.2f}{t4:>10.2f}{t8 - t16:>+10.2f}{t4 - t16:>+10.2f}")
    lines.append("  (ceiling = 55 GB/s / (active weight bytes + KV bytes); ignores dequant ALU,")
    lines.append("   launches and non-attention overhead. DeepSeek active weights 1.35 GB = task estimate.)")
    return "\n".join(lines)


# --------------------------------------------------------------------------------------
# Per-group affine quantization with the Metal kernel's packed layout
# --------------------------------------------------------------------------------------
@dataclass
class PackedKV:
    """Packed quantized tensor, groups of `group_size` along the last axis.

    codes  : uint8, last axis = D (Q8) or D/2 (Q4)
    scales : float16, last axis = D / group_size
    biases : float16, last axis = D / group_size
    """
    codes: np.ndarray
    scales: np.ndarray
    biases: np.ndarray
    bits: int
    group_size: int
    dim: int

    @property
    def nbytes(self) -> int:
        return int(self.codes.nbytes + self.scales.nbytes + self.biases.nbytes)


def _affine_params(x: np.ndarray, bits: int, group_size: int):
    """Return (codes uint8 in [0, 2^bits-1], scales fp16, biases fp16)."""
    x = np.asarray(x, dtype=np.float32)
    d = x.shape[-1]
    if d % group_size:
        raise ValueError(f"last dim {d} not divisible by group_size {group_size}")
    g = x.reshape(*x.shape[:-1], d // group_size, group_size)
    gmin = g.min(axis=-1)
    gmax = g.max(axis=-1)
    nmax = float((1 << bits) - 1)
    scale = (gmax - gmin) / nmax
    # Store scale/bias as FP16 (kernel layout) and quantize against the stored values so
    # encode and decode use identical parameters.
    scale16 = scale.astype(np.float16)
    bias16 = gmin.astype(np.float16)
    s32 = scale16.astype(np.float32)
    b32 = bias16.astype(np.float32)
    inv = np.where(s32 > 0, 1.0 / np.where(s32 > 0, s32, 1.0), 0.0).astype(np.float32)
    q = np.rint((g - b32[..., None]) * inv[..., None])
    q = np.clip(q, 0, nmax).astype(np.uint8)
    return q.reshape(*x.shape[:-1], d), scale16, bias16


def pack_q4(codes: np.ndarray) -> np.ndarray:
    """Pack uint8 codes in [0, 15] along the last axis: byte j = c[2j] | (c[2j+1] << 4)."""
    codes = np.asarray(codes, dtype=np.uint8)
    if codes.shape[-1] % 2:
        raise ValueError("Q4 packing needs an even last dimension")
    if codes.size and codes.max() > 15:
        raise ValueError("Q4 codes must be in [0, 15]")
    lo = codes[..., 0::2]
    hi = codes[..., 1::2]
    return (lo | (hi << 4)).astype(np.uint8)


def unpack_q4(packed: np.ndarray) -> np.ndarray:
    """Inverse of pack_q4."""
    packed = np.asarray(packed, dtype=np.uint8)
    out = np.empty(packed.shape[:-1] + (packed.shape[-1] * 2,), dtype=np.uint8)
    out[..., 0::2] = packed & 0x0F
    out[..., 1::2] = packed >> 4
    return out


def quantize_kv_q8(x: np.ndarray, group_size: int = GROUP_SIZE) -> PackedKV:
    codes, scales, biases = _affine_params(x, 8, group_size)
    return PackedKV(codes=np.ascontiguousarray(codes, dtype=np.uint8), scales=scales, biases=biases,
                    bits=8, group_size=group_size, dim=int(np.shape(x)[-1]))


def quantize_kv_q4(x: np.ndarray, group_size: int = GROUP_SIZE) -> PackedKV:
    codes, scales, biases = _affine_params(x, 4, group_size)
    return PackedKV(codes=np.ascontiguousarray(pack_q4(codes)), scales=scales, biases=biases,
                    bits=4, group_size=group_size, dim=int(np.shape(x)[-1]))


def unpack_codes(p: PackedKV) -> np.ndarray:
    if p.bits == 8:
        return np.asarray(p.codes, dtype=np.uint8)
    if p.bits == 4:
        return unpack_q4(p.codes)
    raise ValueError(p.bits)


def dequantize(p: PackedKV, dtype=np.float32) -> np.ndarray:
    codes = unpack_codes(p).astype(np.float32)
    d = p.dim
    g = codes.reshape(*codes.shape[:-1], d // p.group_size, p.group_size)
    out = g * p.scales.astype(np.float32)[..., None] + p.biases.astype(np.float32)[..., None]
    return out.reshape(*codes.shape[:-1], d).astype(dtype)


def dequantize_kv_q8(p: PackedKV, dtype=np.float32) -> np.ndarray:
    if p.bits != 8:
        raise ValueError("expected a Q8 PackedKV")
    return dequantize(p, dtype)


def dequantize_kv_q4(p: PackedKV, dtype=np.float32) -> np.ndarray:
    if p.bits != 4:
        raise ValueError("expected a Q4 PackedKV")
    return dequantize(p, dtype)


def quantize_kv(x: np.ndarray, bits: Optional[int], group_size: int = GROUP_SIZE):
    if bits is None or bits == 16:
        return np.asarray(x)
    if bits == 8:
        return quantize_kv_q8(x, group_size)
    if bits == 4:
        return quantize_kv_q4(x, group_size)
    raise ValueError(bits)


def packed_nbytes(x_shape: Tuple[int, ...], bits: int, group_size: int = GROUP_SIZE) -> int:
    d = x_shape[-1]
    n_vec = int(np.prod(x_shape[:-1])) if len(x_shape) > 1 else 1
    code = d if bits == 8 else d // 2
    meta = 2 * 2 * (d // group_size)
    return n_vec * (code + meta)


# --------------------------------------------------------------------------------------
# Attention references
# --------------------------------------------------------------------------------------
def _check_shapes(q, k, v):
    hq, dk = q.shape
    hkv, s, dk2 = k.shape
    hkv2, s2, dv = v.shape
    if dk != dk2 or hkv != hkv2 or s != s2:
        raise ValueError(f"shape mismatch q{q.shape} k{k.shape} v{v.shape}")
    if hq % hkv:
        raise ValueError("n_q_heads must be a multiple of n_kv_heads")
    return hq, hkv, s, dk, dv, hq // hkv


def naive_decode_attention(q: np.ndarray, k: np.ndarray, v: np.ndarray,
                           scale: Optional[float] = None, dtype=np.float32) -> np.ndarray:
    """Standard softmax decode attention. q [Hq, Dk], k [Hkv, S, Dk], v [Hkv, S, Dv]."""
    q = np.asarray(q, dtype=dtype)
    k = np.asarray(k, dtype=dtype)
    v = np.asarray(v, dtype=dtype)
    hq, hkv, s, dk, dv, rep = _check_shapes(q, k, v)
    scale = 1.0 / math.sqrt(dk) if scale is None else scale
    out = np.empty((hq, dv), dtype=dtype)
    for h in range(hq):
        kh = k[h // rep]
        vh = v[h // rep]
        sc = (kh @ q[h]) * dtype(scale)
        sc = sc - sc.max()
        p = np.exp(sc)
        p = p / p.sum()
        out[h] = p @ vh
    return out


def _kv_rows(kv, t0: int, t1: int) -> np.ndarray:
    """Rows [t0, t1) of K or V for all KV heads, dequantized on the fly if packed.

    Returns float32 [Hkv, t1 - t0, D]. Mirrors the kernel: packed codes are read and
    dequantized per tile; no full FP16 KV tensor is materialized for packed inputs.
    """
    if isinstance(kv, PackedKV):
        sub = PackedKV(codes=kv.codes[:, t0:t1], scales=kv.scales[:, t0:t1],
                       biases=kv.biases[:, t0:t1], bits=kv.bits, group_size=kv.group_size,
                       dim=kv.dim)
        return dequantize(sub, np.float32)
    return np.asarray(kv[:, t0:t1], dtype=np.float32)


@dataclass
class SplitState:
    m: np.ndarray    # [Hq, splits] running max
    l: np.ndarray    # [Hq, splits] running sum of exp
    o: np.ndarray    # [Hq, splits, Dv] unnormalized weighted sum


def flash_decode_splitk_partials(q, k, v, num_splits: int = 8, scale: Optional[float] = None,
                                 tile: int = 64) -> SplitState:
    """Kernel-1/2 analogue: each (query head, split) runs online softmax over its KV range."""
    q = np.asarray(q, dtype=np.float32)
    hq = q.shape[0]
    k_shape = k.codes.shape if isinstance(k, PackedKV) else np.shape(k)
    hkv, s = k_shape[0], k_shape[1]
    dk = q.shape[1]
    dv = v.dim if isinstance(v, PackedKV) else np.shape(v)[-1]
    if hq % hkv:
        raise ValueError("n_q_heads must be a multiple of n_kv_heads")
    rep = hq // hkv
    scale = 1.0 / math.sqrt(dk) if scale is None else scale
    if num_splits < 1:
        raise ValueError("num_splits >= 1")
    chunk = (s + num_splits - 1) // num_splits

    m = np.full((hq, num_splits), -np.inf, dtype=np.float64)
    l = np.zeros((hq, num_splits), dtype=np.float64)
    o = np.zeros((hq, num_splits, dv), dtype=np.float64)
    kv_of_q = np.arange(hq) // rep

    for sp in range(num_splits):
        start = sp * chunk
        end = min(s, start + chunk)
        for t0 in range(start, end, tile):
            t1 = min(end, t0 + tile)
            if t1 <= t0:
                continue
            kt = _kv_rows(k, t0, t1)  # [Hkv, T, Dk]
            vt = _kv_rows(v, t0, t1)  # [Hkv, T, Dv]
            sc = np.einsum("htd,hd->ht", kt[kv_of_q], q, dtype=np.float64) * scale
            tile_max = sc.max(axis=1)
            new_m = np.maximum(m[:, sp], tile_max)
            alpha = np.exp(m[:, sp] - new_m)
            p = np.exp(sc - new_m[:, None])
            l[:, sp] = l[:, sp] * alpha + p.sum(axis=1)
            o[:, sp] = o[:, sp] * alpha[:, None] + np.einsum("ht,htd->hd", p, vt[kv_of_q],
                                                             dtype=np.float64)
            m[:, sp] = new_m
    return SplitState(m=m, l=l, o=o)


def flash_decode_reduce(st: SplitState, dtype=np.float32) -> np.ndarray:
    """Kernel-3 analogue: stable log-sum-exp merge of split-K partials."""
    m, l, o = st.m, st.l, st.o
    gm = m.max(axis=1)
    w = np.exp(m - gm[:, None])
    w = np.where(np.isfinite(m), w, 0.0)
    denom = (w * l).sum(axis=1)
    num = (w[:, :, None] * o).sum(axis=1)
    safe = np.where(denom > 0, denom, 1.0)
    out = np.where(denom[:, None] > 0, num / safe[:, None], 0.0)
    return out.astype(dtype)


def flash_decode_quant_attn_ref(q: np.ndarray, k, v, num_splits: int = 8,
                                scale: Optional[float] = None, tile: int = 64,
                                dtype=np.float32) -> np.ndarray:
    """Fused split-K FlashDecoding decode attention reference.

    q : [Hq, Dk] float
    k : [Hkv, S, Dk] float (FP16/FP32 KV) or PackedKV (Q8/Q4 packed K)
    v : [Hkv, S, Dv] float or PackedKV
    Supports GQA (Hq / Hkv sharing), Dk=128 (Qwen3-8B) and Dk=192, Dv=128 (DeepSeek-V2-Lite).
    """
    st = flash_decode_splitk_partials(q, k, v, num_splits=num_splits, scale=scale, tile=tile)
    return flash_decode_reduce(st, dtype=dtype)


# --------------------------------------------------------------------------------------
# Metrics and top-1 agreement
# --------------------------------------------------------------------------------------
def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 1.0 if na == nb else 0.0
    return float(a @ b / (na * nb))


def make_synthetic_kv(n_kv_heads: int, seq: int, dk: int, dv: int, seed: int = 0,
                      outlier_channels: int = 2, outlier_scale: float = 8.0):
    """Realistic-ish decode KV: Gaussian plus a few high-magnitude key channels
    (the well-known key-channel outlier pattern)."""
    rng = np.random.default_rng(seed)
    k = rng.standard_normal((n_kv_heads, seq, dk)).astype(np.float32)
    v = rng.standard_normal((n_kv_heads, seq, dv)).astype(np.float32)
    for h in range(n_kv_heads):
        ch = rng.choice(dk, size=outlier_channels, replace=False)
        k[h][:, ch] *= outlier_scale
    return k, v, rng


def make_queries(k: np.ndarray, n_q_heads: int, n_steps: int, seed: int = 1,
                 strength: float = 0.35) -> np.ndarray:
    """Queries partially aligned with a random cached key so attention is non-uniform."""
    rng = np.random.default_rng(seed)
    hkv, s, dk = k.shape
    rep = n_q_heads // hkv
    qs = np.empty((n_steps, n_q_heads, dk), dtype=np.float32)
    for i in range(n_steps):
        for h in range(n_q_heads):
            anchor = k[h // rep, rng.integers(0, s)]
            qs[i, h] = strength * anchor * math.sqrt(dk) / 4.0 + rng.standard_normal(dk)
    return qs


def top1_agreement(attn_ref: np.ndarray, attn_test: np.ndarray, w_o: np.ndarray,
                   lm_head: np.ndarray) -> np.ndarray:
    """Top-1 token agreement between attention outputs projected to logits.

    attn_* : [N, Hq, Dv] attention outputs for N decode steps
    w_o    : [Hq*Dv, hidden] output projection
    lm_head: [hidden, vocab]
    returns boolean array [N]
    """
    a = attn_ref.reshape(attn_ref.shape[0], -1).astype(np.float32)
    b = attn_test.reshape(attn_test.shape[0], -1).astype(np.float32)
    la = (a @ w_o) @ lm_head
    lb = (b @ w_o) @ lm_head
    return la.argmax(axis=-1) == lb.argmax(axis=-1)


def synthetic_projections(hidden: int, seed: int = 7, vocab: int = 8192):
    rng = np.random.default_rng(seed)
    w_o = (rng.standard_normal((hidden, hidden)) / math.sqrt(hidden)).astype(np.float32)
    lm = (rng.standard_normal((hidden, vocab)) / math.sqrt(hidden)).astype(np.float32)
    return w_o, lm


def top1_agreement_rate(shape: ModelShape, bits: Optional[int], ctx: int = 4096, n_steps: int = 64,
                        seed: int = 0, num_splits: int = 8, group_size: int = GROUP_SIZE) -> Dict:
    """Synthetic-projection top-1 agreement of quantized-KV decode attention vs FP16-KV.

    NOTE: random synthetic projections are a proxy. The >= 92% kill floor must be
    confirmed on real model logits (bench_m1.py end-to-end greedy token agreement).
    """
    k16, v16, _ = make_synthetic_kv(shape.n_kv_heads, ctx, shape.qk_dim, shape.v_dim, seed=seed)
    k16h = k16.astype(np.float16).astype(np.float32)
    v16h = v16.astype(np.float16).astype(np.float32)
    qs = make_queries(k16h, shape.n_q_heads, n_steps, seed=seed + 1)
    kp = quantize_kv(k16h, bits, group_size)
    vp = quantize_kv(v16h, bits, group_size)
    ref = np.stack([naive_decode_attention(qs[i], k16h, v16h) for i in range(n_steps)])
    tst = np.stack([flash_decode_quant_attn_ref(qs[i], kp, vp, num_splits=num_splits)
                    for i in range(n_steps)])
    hidden = shape.n_q_heads * shape.v_dim
    w_o, lm = synthetic_projections(hidden, seed=seed + 2)
    agree = top1_agreement(ref, tst, w_o, lm)
    cos = [cosine_similarity(ref[i], tst[i]) for i in range(n_steps)]
    return {"bits": bits, "ctx": ctx, "n_steps": n_steps, "top1_agreement": float(agree.mean()),
            "cos_min": float(np.min(cos)), "cos_mean": float(np.mean(cos))}


def preregistration_header() -> str:
    return "\n".join([
        f"EXP_ID      : {EXP_ID}",
        f"family      : {FAMILY}",
        f"builder     : {BUILDER} (Structural)",
        f"bottleneck  : {BOTTLENECK}",
        f"kill        : {KILL_CRITERIA}",
        "budget      : 45min build / 10min run",
        f"source_ref  : {SOURCE_REF}",
        "target      : Apple M1 8-core GPU, 32 KB threadgroup memory, SIMD 32, 68.25 GB/s spec",
        "pins        : mlx==0.33.0 mlx-lm==0.32.2 Qwen3-8B-4bit@545dc425 "
        "DeepSeek-V2-Lite-Chat-4bit-mlx@a33a8ad6",
        "M1 timings  : PENDING_M1",
    ])


if __name__ == "__main__":
    print(preregistration_header())
    print()
    print(format_bytes_table())
