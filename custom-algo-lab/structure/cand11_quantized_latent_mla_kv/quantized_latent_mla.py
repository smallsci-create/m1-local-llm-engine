"""
Candidate #11 — Split-Precision Quantized Absorbed Latent MLA KV Cache
======================================================================
Provenance:
  origin           : CUSTOM
  mechanism_novel  : YES (split-precision c_KV-quantized / FP16-k_pe absorbed
                     MLA KV with 16-head-shared threadgroup dequant + FP16
                     inner accumulation for Apple7 M1 roofline)
  hardware_timings : PENDING_M1
  metal_syntax     : CPU_VERIFIED (mla_quant_latent_apple7.metal)

Target model: DeepSeek-V2-Lite-Chat-4bit-mlx
  H = 16, d_model = 2048, d_c = 512, d_rope = 64, d_nope = 128, d_v = 128,
  L_total = 27 layers (L_active = 20 in safe/fallback stack under #8 skip).

Split-Precision Layouts (512-dim c_KV quantized + 64-dim k_pe STRICTLY FP16):
  - fp16      (#9 ref)    : 1,024 B c_KV + 128 B k_pe = 1,152 B/layer/tok
  - q4_g64    (primary)   :   288 B c_KV + 128 B k_pe =   416 B/layer/tok  (8 x 36 B Q4G64Block)
  - mxfp4_g32 (secondary) :   272 B c_KV + 128 B k_pe =   400 B/layer/tok  (16 x 17 B Mxfp4Block32)
  - q8_g64    (fallback)  :   544 B c_KV + 128 B k_pe =   672 B/layer/tok  (8 x 68 B Q8G64Block)

Zero access to /workspace/custom-algo-lab/heldout/ and /workspace/queue.tsv.
"""

from __future__ import annotations

import math
import os
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np

# Reuse Candidate #9's exact FP16 absorbed MLA reference without modifying it.
_CAND09_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "cand09_absorbed_mla")
)
if _CAND09_DIR not in sys.path:
    sys.path.insert(0, _CAND09_DIR)

from absorbed_mla import (  # noqa: E402
    DS_V2_LITE,
    AbsorbedLatentMLAAttention,
    LatentMLAKVCache,
    MLAWeights,
    causal_mask,
    rms_norm,
    rope_interleaved,
    softmax,
)

# --------------------------------------------------------------------------------------
# Provenance & Architecture Constants (pinned to bounds.md §C1)
# --------------------------------------------------------------------------------------
ORIGIN = "CUSTOM"
MECHANISM_NOVEL = "YES"
HARDWARE_TIMINGS = "PENDING_M1"
METAL_SYNTAX = "CPU_VERIFIED"

VALID_MODES = ("fp16", "q4_g64", "mxfp4_g32", "q8_g64")
K_PE_BYTES_FP16 = 64 * 2  # 128 B/layer/tok (strictly FP16, never quantized)

C_KV_BYTES_BY_MODE: Dict[str, int] = {
    "fp16": 512 * 2,          # 1,024 B
    "q4_g64": 8 * 36,         #   288 B  (8 groups of 64 x 36 B Q4G64Block)
    "mxfp4_g32": 16 * 17,     #   272 B  (16 groups of 32 x 17 B Mxfp4Block32)
    "q8_g64": 8 * 68,         #   544 B  (8 groups of 64 x 68 B Q8G64Block)
}

TOTAL_BYTES_BY_MODE: Dict[str, int] = {
    m: c + K_PE_BYTES_FP16 for m, c in C_KV_BYTES_BY_MODE.items()
}
# Exact check: fp16=1152, q4_g64=416, mxfp4_g32=400, q8_g64=672

# bounds.md §C1 pinned baselines (20 active layers on safe/fallback stack)
SAFE_STACK_BYTES_2K = 436_292_082
SAFE_STACK_BYTES_4K = 483_478_002
SAFE_STACK_BYTES_8K = 577_849_842
FALLBACK_STACK_BYTES_2K = 591_497_819
FALLBACK_STACK_BYTES_4K = 638_683_739
ACTIVE_LAYERS_SAFE_STACK = 20
TOTAL_LAYERS_DS = 27
APPLE7_FP16_RIDGE = 76.19
KV_LOOP_FLOPS_PER_LAYER_TOK = 2 * 16 * (576 + 512)  # 34,816 FLOPs
SHARED_DEQUANT_OPS = 512 * 3                        #  1,536 ops (16-head shared)
PER_HEAD_DEQUANT_OPS = 16 * 512 * 3                 # 24,576 ops (naive per-head, KILLED)

# Exact OCP MXFP4 E2M1 decode LUT (matches /workspace/engine/mxfp4_ops.hpp)
MXFP4_E2M1_LUT = np.array(
    [
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
        -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ],
    dtype=np.float32,
)


# --------------------------------------------------------------------------------------
# 1. Exact Bit-Level Packers & Unpackers (matching /workspace/engine/q4_types.h)
# --------------------------------------------------------------------------------------
def pack_q4_g64(x: np.ndarray) -> np.ndarray:
    """Pack [..., D] (D % 64 == 0) into exact Q4G64Block bytes: 36 B / 64 elems.
    Layout per 64-elem group: [scale: fp16 (2B), bias: fp16 (2B), qs: uint8[32] (32B)].
    Nibble packing: low nibble = elem 2*j, high nibble = elem 2*j+1.
    """
    arr = np.asarray(x, dtype=np.float32)
    orig_shape = arr.shape
    D = orig_shape[-1]
    if D % 64 != 0:
        raise ValueError(f"Q4_G64 requires D % 64 == 0, got {D}")
    n_groups = D // 64
    flat = arr.reshape(-1, n_groups, 64)
    N = flat.shape[0]

    vmin = flat.min(axis=-1)                           # [N, G]
    vmax = flat.max(axis=-1)                           # [N, G]
    span = vmax - vmin
    scale_f16 = np.where(span > 0.0, span / 15.0, 0.0).astype(np.float16)
    bias_f16 = vmin.astype(np.float16)

    scale_f32 = scale_f16.astype(np.float32)[..., None]
    bias_f32 = bias_f16.astype(np.float32)[..., None]
    inv_scale = np.where(scale_f32 > 0.0, 1.0 / np.where(scale_f32 > 0.0, scale_f32, 1.0), 0.0)
    q = np.clip(np.rint((flat - bias_f32) * inv_scale), 0.0, 15.0).astype(np.uint8)

    lo = q[..., 0::2]
    hi = q[..., 1::2]
    packed_qs = (lo | (hi << np.uint8(4))).astype(np.uint8)  # [N, G, 32]

    out = np.empty((N, n_groups, 36), dtype=np.uint8)
    out[..., 0:2] = scale_f16.view(np.uint8).reshape(N, n_groups, 2)
    out[..., 2:4] = bias_f16.view(np.uint8).reshape(N, n_groups, 2)
    out[..., 4:36] = packed_qs
    return out.reshape(*orig_shape[:-1], n_groups * 36)


def unpack_q4_g64(packed: np.ndarray, out_dtype=np.float32) -> np.ndarray:
    """Unpack exact Q4G64Block bytes [..., n_groups * 36] -> [..., n_groups * 64]."""
    buf = np.asarray(packed, dtype=np.uint8)
    orig_shape = buf.shape
    row_bytes = orig_shape[-1]
    if row_bytes % 36 != 0:
        raise ValueError(f"Q4_G64 byte width must be multiple of 36, got {row_bytes}")
    n_groups = row_bytes // 36
    blk = np.ascontiguousarray(buf).reshape(-1, n_groups, 36)
    N = blk.shape[0]

    scale_f16 = np.ascontiguousarray(blk[..., 0:2]).view(np.float16).reshape(N, n_groups, 1)
    bias_f16 = np.ascontiguousarray(blk[..., 2:4]).view(np.float16).reshape(N, n_groups, 1)
    qs = blk[..., 4:36]
    lo = (qs & np.uint8(0x0F)).astype(np.uint8)
    hi = ((qs >> np.uint8(4)) & np.uint8(0x0F)).astype(np.uint8)

    q = np.empty((N, n_groups, 64), dtype=np.uint8)
    q[..., 0::2] = lo
    q[..., 1::2] = hi

    if np.dtype(out_dtype) == np.float16:
        val = q.astype(np.float16) * scale_f16 + bias_f16
    else:
        val = q.astype(np.float32) * scale_f16.astype(np.float32) + bias_f16.astype(np.float32)
        val = val.astype(out_dtype)
    return val.reshape(*orig_shape[:-1], n_groups * 64)


def _e8m0_from_amax_vec(amax: np.ndarray) -> np.ndarray:
    """Exact bit-level E8M0 = clamp(ceil(log2(amax / 6.0)) + 127, 0, 254).
    Matches /workspace/engine/mxfp4_ops.hpp (never emits 0xFF, never clips amax).
    """
    amax = np.asarray(amax, dtype=np.float32)
    out = np.zeros(amax.shape, dtype=np.uint8)
    pos = np.isfinite(amax) & (amax > 0.0)
    if np.any(pos):
        a = amax[pos].astype(np.float64)
        # Exact ceil(log2(a / 6.0)) verified against 6 * 2^e to eliminate float rounding at boundaries
        e = np.ceil(np.log2(a / 6.0)).astype(np.int64)
        # Correct any +/-1 ULP boundary rounding
        while np.any(a > 6.0 * np.ldexp(1.0, e)):
            e = np.where(a > 6.0 * np.ldexp(1.0, e), e + 1, e)
        while np.any(a <= 6.0 * np.ldexp(1.0, e - 1)):
            e = np.where(a <= 6.0 * np.ldexp(1.0, e - 1), e - 1, e)
        biased = np.clip(e + 127, 0, 254).astype(np.uint8)
        out[pos] = biased
    inf_mask = np.isinf(amax)
    if np.any(inf_mask):
        out[inf_mask] = 254
    return out


def _e8m0_to_f32_vec(e8m0: np.ndarray) -> np.ndarray:
    """Bit-exact E8M0 -> FP32 scale (matches mxfp4_ops.hpp & mla_quant_latent_apple7.metal)."""
    e = np.asarray(e8m0, dtype=np.uint32)
    bits = np.where(
        e == 0,
        np.uint32(0x00400000),   # 2^-127
        np.where(e == 255, np.uint32(0x7FC00000), e << np.uint32(23)),
    ).astype(np.uint32)
    return bits.view(np.float32)


def _nearest_e2m1_vec(v: np.ndarray) -> np.ndarray:
    """Nearest OCP E2M1 4-bit code (ties-to-even), matching mxfp4_ops.hpp."""
    a = np.abs(v)
    code = np.zeros(v.shape, dtype=np.uint8)
    code = np.where(a > 0.25, np.uint8(1), code)
    code = np.where(a >= 0.75, np.uint8(2), code)
    code = np.where(a > 1.25, np.uint8(3), code)
    code = np.where(a >= 1.75, np.uint8(4), code)
    code = np.where(a > 2.50, np.uint8(5), code)
    code = np.where(a >= 3.50, np.uint8(6), code)
    code = np.where(a > 5.00, np.uint8(7), code)
    sign = np.signbit(v)
    code = np.where(sign, code | np.uint8(0x08), code)
    return code


def pack_mxfp4_g32(x: np.ndarray) -> np.ndarray:
    """Pack [..., D] (D % 32 == 0) into exact Mxfp4Block32 bytes: 17 B / 32 elems.
    Layout per 32-elem group: [e8m0: uint8 (1B), qs: uint8[16] (16B)].
    """
    arr = np.asarray(x, dtype=np.float32)
    orig_shape = arr.shape
    D = orig_shape[-1]
    if D % 32 != 0:
        raise ValueError(f"MXFP4_G32 requires D % 32 == 0, got {D}")
    n_groups = D // 32
    flat = arr.reshape(-1, n_groups, 32)
    N = flat.shape[0]

    amax = np.max(np.abs(flat), axis=-1)               # [N, G]
    e8m0 = _e8m0_from_amax_vec(amax)                   # [N, G] uint8
    scale = _e8m0_to_f32_vec(e8m0)[..., None]          # [N, G, 1]
    nonzero = (amax > 0.0)[..., None]
    scaled = np.where(nonzero, flat / np.where(nonzero, scale, 1.0), 0.0)
    codes = np.where(nonzero, _nearest_e2m1_vec(scaled), np.uint8(0))

    lo = codes[..., 0::2]
    hi = codes[..., 1::2]
    packed_qs = (lo | (hi << np.uint8(4))).astype(np.uint8)  # [N, G, 16]

    out = np.empty((N, n_groups, 17), dtype=np.uint8)
    out[..., 0] = e8m0
    out[..., 1:17] = packed_qs
    return out.reshape(*orig_shape[:-1], n_groups * 17)


def unpack_mxfp4_g32(packed: np.ndarray, out_dtype=np.float32) -> np.ndarray:
    """Unpack exact Mxfp4Block32 bytes [..., n_groups * 17] -> [..., n_groups * 32]."""
    buf = np.asarray(packed, dtype=np.uint8)
    orig_shape = buf.shape
    row_bytes = orig_shape[-1]
    if row_bytes % 17 != 0:
        raise ValueError(f"MXFP4_G32 byte width must be multiple of 17, got {row_bytes}")
    n_groups = row_bytes // 17
    blk = np.ascontiguousarray(buf).reshape(-1, n_groups, 17)
    N = blk.shape[0]

    e8m0 = blk[..., 0]
    scale = _e8m0_to_f32_vec(e8m0)[..., None]
    qs = blk[..., 1:17]
    lo = (qs & np.uint8(0x0F))
    hi = ((qs >> np.uint8(4)) & np.uint8(0x0F))

    codes = np.empty((N, n_groups, 32), dtype=np.uint8)
    codes[..., 0::2] = lo
    codes[..., 1::2] = hi

    vals = MXFP4_E2M1_LUT[codes] * scale
    if np.dtype(out_dtype) == np.float16:
        vals = vals.astype(np.float16)
    else:
        vals = vals.astype(out_dtype)
    return vals.reshape(*orig_shape[:-1], n_groups * 32)


def pack_q8_g64(x: np.ndarray) -> np.ndarray:
    """Pack [..., D] (D % 64 == 0) into exact Q8G64Block bytes: 68 B / 64 elems.
    Layout per 64-elem group: [scale: fp16 (2B), bias: fp16 (2B), qs: uint8[64] (64B)].
    """
    arr = np.asarray(x, dtype=np.float32)
    orig_shape = arr.shape
    D = orig_shape[-1]
    if D % 64 != 0:
        raise ValueError(f"Q8_G64 requires D % 64 == 0, got {D}")
    n_groups = D // 64
    flat = arr.reshape(-1, n_groups, 64)
    N = flat.shape[0]

    vmin = flat.min(axis=-1)
    vmax = flat.max(axis=-1)
    span = vmax - vmin
    scale_f16 = np.where(span > 0.0, span / 255.0, 0.0).astype(np.float16)
    bias_f16 = vmin.astype(np.float16)

    scale_f32 = scale_f16.astype(np.float32)[..., None]
    bias_f32 = bias_f16.astype(np.float32)[..., None]
    inv_scale = np.where(scale_f32 > 0.0, 1.0 / np.where(scale_f32 > 0.0, scale_f32, 1.0), 0.0)
    q = np.clip(np.rint((flat - bias_f32) * inv_scale), 0.0, 255.0).astype(np.uint8)

    out = np.empty((N, n_groups, 68), dtype=np.uint8)
    out[..., 0:2] = scale_f16.view(np.uint8).reshape(N, n_groups, 2)
    out[..., 2:4] = bias_f16.view(np.uint8).reshape(N, n_groups, 2)
    out[..., 4:68] = q
    return out.reshape(*orig_shape[:-1], n_groups * 68)


def unpack_q8_g64(packed: np.ndarray, out_dtype=np.float32) -> np.ndarray:
    """Unpack exact Q8G64Block bytes [..., n_groups * 68] -> [..., n_groups * 64]."""
    buf = np.asarray(packed, dtype=np.uint8)
    orig_shape = buf.shape
    row_bytes = orig_shape[-1]
    if row_bytes % 68 != 0:
        raise ValueError(f"Q8_G64 byte width must be multiple of 68, got {row_bytes}")
    n_groups = row_bytes // 68
    blk = np.ascontiguousarray(buf).reshape(-1, n_groups, 68)
    N = blk.shape[0]

    scale_f16 = np.ascontiguousarray(blk[..., 0:2]).view(np.float16).reshape(N, n_groups, 1)
    bias_f16 = np.ascontiguousarray(blk[..., 2:4]).view(np.float16).reshape(N, n_groups, 1)
    q = blk[..., 4:68]

    if np.dtype(out_dtype) == np.float16:
        val = q.astype(np.float16) * scale_f16 + bias_f16
    else:
        val = q.astype(np.float32) * scale_f16.astype(np.float32) + bias_f16.astype(np.float32)
        val = val.astype(out_dtype)
    return val.reshape(*orig_shape[:-1], n_groups * 64)


def pack_c_kv(c_kv: np.ndarray, mode: str) -> np.ndarray:
    if mode == "fp16":
        return np.ascontiguousarray(c_kv.astype(np.float16)).view(np.uint8).reshape(
            *c_kv.shape[:-1], c_kv.shape[-1] * 2
        )
    if mode == "q4_g64":
        return pack_q4_g64(c_kv)
    if mode == "mxfp4_g32":
        return pack_mxfp4_g32(c_kv)
    if mode == "q8_g64":
        return pack_q8_g64(c_kv)
    raise ValueError(f"Unknown mode {mode!r}; expected one of {VALID_MODES}")


def unpack_c_kv(packed: np.ndarray, mode: str, out_dtype=np.float32) -> np.ndarray:
    if mode == "fp16":
        f16 = np.ascontiguousarray(packed).view(np.float16)
        return f16.astype(out_dtype)
    if mode == "q4_g64":
        return unpack_q4_g64(packed, out_dtype=out_dtype)
    if mode == "mxfp4_g32":
        return unpack_mxfp4_g32(packed, out_dtype=out_dtype)
    if mode == "q8_g64":
        return unpack_q8_g64(packed, out_dtype=out_dtype)
    raise ValueError(f"Unknown mode {mode!r}; expected one of {VALID_MODES}")


# --------------------------------------------------------------------------------------
# 2. SplitPrecisionLatentMLACache (with #8 kv_lightweight_proj + absolute RoPE)
# --------------------------------------------------------------------------------------
class SplitPrecisionLatentMLACache:
    """Split-precision latent MLA KV cache:
      - c_KV [B, T, 512] stored as exact packed bytes (fp16 | q4_g64 | mxfp4_g32 | q8_g64)
      - k_pe [B, T, 64]  stored STRICTLY as FP16 (128 B/layer/tok, zero extra quant error)
      - positions [T]    explicit absolute RoPE positions (supports #8 kv_lightweight_proj)
    """

    def __init__(self, mode: str = "q4_g64"):
        if mode not in VALID_MODES:
            raise ValueError(f"Unknown mode {mode!r}; expected one of {VALID_MODES}")
        self.mode = mode
        self.c_kv_packed: Optional[np.ndarray] = None  # [B, T, c_kv_bytes] uint8
        self.k_pe_fp16: Optional[np.ndarray] = None    # [B, T, 64] float16
        self.positions: Optional[np.ndarray] = None    # [T] int64
        self.offset: int = 0                           # next default absolute position

    def append(
        self,
        c_kv: np.ndarray,
        k_pe: np.ndarray,
        pos: Optional[np.ndarray] = None,
    ) -> None:
        """Quantize c_kv according to self.mode, store k_pe in strict FP16, track absolute pos."""
        L = c_kv.shape[1]
        c_packed = pack_c_kv(c_kv, self.mode)
        k_f16 = np.asarray(k_pe, dtype=np.float16)

        if pos is None:
            pos_arr = np.arange(self.offset, self.offset + L, dtype=np.int64)
        else:
            pos_arr = np.asarray(pos, dtype=np.int64).reshape(-1)
            if pos_arr.shape[0] != L:
                raise ValueError(f"pos length {pos_arr.shape[0]} != L {L}")

        if self.c_kv_packed is None:
            self.c_kv_packed = c_packed
            self.k_pe_fp16 = k_f16
            self.positions = pos_arr
        else:
            self.c_kv_packed = np.concatenate([self.c_kv_packed, c_packed], axis=1)
            self.k_pe_fp16 = np.concatenate([self.k_pe_fp16, k_f16], axis=1)
            self.positions = np.concatenate([self.positions, pos_arr], axis=0)

        self.offset = int(pos_arr[-1]) + 1

    def append_lightweight_proj(
        self,
        w: MLAWeights,
        x_in: np.ndarray,
        pos: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """#8 Dynamic Layer Skipping kv_lightweight_proj hook:
        Computes ONLY kv_a + kv_a_layernorm + RoPE(k_pe, pos) on skipped layers
        (skipping q_proj, attention, and FFN/MoE), storing exact quantized c_KV + FP16 k_pe
        at the explicit absolute RoPE position pos (zero RoPE slot-offset drift!).
        """
        L = x_in.shape[1]
        if pos is None:
            pos_arr = np.arange(self.offset, self.offset + L, dtype=np.int64)
        else:
            pos_arr = np.asarray(pos, dtype=np.int64).reshape(-1)
        dc = w.kv_lora_rank
        ckv = x_in.astype(np.float32) @ w.w_kv_a.astype(np.float32).T
        compressed, k_pe = ckv[..., :dc], ckv[..., dc:]
        c_kv = rms_norm(compressed, w.kv_a_norm_w.astype(np.float32), w.rms_eps)
        k_pe = rope_interleaved(k_pe, pos_arr, w.rope_base, w.rope_mscale)
        self.append(c_kv, k_pe, pos=pos_arr)
        return c_kv, k_pe

    def fetch(self, out_dtype=np.float32) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        if self.c_kv_packed is None or self.k_pe_fp16 is None or self.positions is None:
            raise RuntimeError("Cache is empty")
        c_kv = unpack_c_kv(self.c_kv_packed, self.mode, out_dtype=out_dtype)
        k_pe = self.k_pe_fp16.astype(out_dtype)
        return c_kv, k_pe, self.positions

    def seq_len(self) -> int:
        return 0 if self.k_pe_fp16 is None else int(self.k_pe_fp16.shape[1])

    def nbytes(self) -> int:
        if self.c_kv_packed is None or self.k_pe_fp16 is None:
            return 0
        return int(self.c_kv_packed.nbytes + self.k_pe_fp16.nbytes)

    def bytes_per_token_per_layer(self) -> int:
        if self.c_kv_packed is None or self.k_pe_fp16 is None:
            return TOTAL_BYTES_BY_MODE[self.mode]
        B, T = self.k_pe_fp16.shape[0], self.k_pe_fp16.shape[1]
        return int(self.nbytes() // (B * T))


# --------------------------------------------------------------------------------------
# 3. QuantizedAbsorbedMLAAttention (FP32 ref + Apple7 FP16-inner / FP32-softmax sim)
# --------------------------------------------------------------------------------------
class QuantizedAbsorbedMLAAttention:
    """Candidate #11 absorbed MLA attention supporting:
      - accum_mode = "fp32"       : standard FP32 accumulation after dequant
      - accum_mode = "fp16_inner" : bit-faithful simulation of mla_quant_latent_apple7.metal:
            16-head-shared FP16 dequant of c_KV, FP16 inner score dot-product &
            FP16 weighted value accumulation, with FP32 ONLY at the scalar
            online-softmax boundary (m_i, l_i, exp, alpha, p_w).
    """

    def __init__(
        self,
        weights: MLAWeights,
        accum_mode: str = "fp16_inner",
        output_mode: str = "explicit",
    ):
        if accum_mode not in ("fp32", "fp16_inner"):
            raise ValueError(f"Unknown accum_mode {accum_mode!r}")
        if output_mode not in ("explicit", "fused"):
            raise ValueError(f"Unknown output_mode {output_mode!r}")
        self.w = weights
        self.accum_mode = accum_mode
        self.output_mode = output_mode

    def _project_at_positions(
        self, x: np.ndarray, pos: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        w = self.w
        B, L, _ = x.shape
        H, dn, dr, dc = (
            w.num_heads,
            w.qk_nope_head_dim,
            w.qk_rope_head_dim,
            w.kv_lora_rank,
        )
        x32 = x.astype(np.float32)
        q = (x32 @ w.w_q.astype(np.float32).T).reshape(B, L, H, dn + dr).transpose(0, 2, 1, 3)
        q_nope, q_pe = q[..., :dn], q[..., dn:]
        ckv = x32 @ w.w_kv_a.astype(np.float32).T
        compressed, k_pe = ckv[..., :dc], ckv[..., dc:]
        c_kv = rms_norm(compressed, w.kv_a_norm_w.astype(np.float32), w.rms_eps)
        q_pe = rope_interleaved(q_pe, pos, w.rope_base, w.rope_mscale)
        k_pe = rope_interleaved(k_pe, pos, w.rope_base, w.rope_mscale)
        return q_nope, q_pe, c_kv, k_pe

    def _latent_attention_fp16_inner(
        self,
        q_nope_abs: np.ndarray,  # [B, H, L, d_c]
        q_pe: np.ndarray,        # [B, H, L, d_r]
        c_all_f16: np.ndarray,   # [B, T, d_c] float16 (shared across all H=16 heads!)
        k_all_f16: np.ndarray,   # [B, T, d_r] float16
        q_pos: np.ndarray,       # [L]
        k_pos: np.ndarray,       # [T]
        causal: bool,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Exact Apple7 FP16-inner / FP32-scalar-online-softmax simulation.
        Per-lane score dot product (32 lanes x 16 c_KV + 2 k_pe dims) runs in FP16,
        lane sums reduce in FP32 (simd_sum), online softmax (m, l, alpha, p_w) runs
        in FP32, and weighted latent value accumulation o_lat runs in FP16.
        """
        B, H, L, dc = q_nope_abs.shape
        T = c_all_f16.shape[1]
        scale = float(self.w.scale)

        q_abs_h = q_nope_abs.astype(np.float16)
        q_pe_h = q_pe.astype(np.float16)

        # Reshape into 32 Apple7 SIMD lanes (16 c_KV elems/lane, 2 k_pe elems/lane)
        # so the inner lane dot product mirrors metal's half dot_h accumulation!
        q_abs_lanes = q_abs_h.reshape(B, H, L, 16, 32)   # [B, H, L, 16, 32]
        q_pe_lanes = q_pe_h.reshape(B, H, L, 2, 32)      # [B, H, L, 2, 32]

        o_lat = np.zeros((B, H, L, dc), dtype=np.float16)
        m_i = np.full((B, H, L), -np.inf, dtype=np.float32)
        l_i = np.zeros((B, H, L), dtype=np.float32)
        all_scores = np.full((B, H, L, T), -np.inf, dtype=np.float32)

        for t in range(T):
            # Shared dequantized token tile reused across all H=16 heads
            c_t = c_all_f16[:, t, :]                     # [B, dc] float16
            k_t = k_all_f16[:, t, :]                     # [B, dr] float16
            c_t_lanes = c_t.reshape(B, 1, 1, 16, 32)
            k_t_lanes = k_t.reshape(B, 1, 1, 2, 32)

            # FP16 per-lane FMA loop (exact mirror of c11_fp16_inner_step)
            dot_lane = np.zeros((B, H, L, 32), dtype=np.float16)
            for i in range(16):
                dot_lane = (dot_lane + (q_abs_lanes[:, :, :, i, :] * c_t_lanes[:, :, :, i, :]).astype(np.float16)).astype(np.float16)
            dot_lane = (dot_lane + (q_pe_lanes[:, :, :, 0, :] * k_t_lanes[:, :, :, 0, :]).astype(np.float16)).astype(np.float16)
            dot_lane = (dot_lane + (q_pe_lanes[:, :, :, 1, :] * k_t_lanes[:, :, :, 1, :]).astype(np.float16)).astype(np.float16)

            # FP32 scalar online-softmax boundary (simd_sum -> float)
            score = np.sum(dot_lane.astype(np.float32), axis=-1) * scale  # [B, H, L]
            if causal:
                allowed = (k_pos[t] <= q_pos)[None, None, :]              # [1, 1, L]
                score = np.where(allowed, score, -np.inf)
            all_scores[:, :, :, t] = score

            valid = np.isfinite(score)
            m_new = np.where(valid, np.maximum(m_i, score), m_i)
            alpha = np.where(valid & np.isfinite(m_i), np.exp(m_i - m_new), np.where(valid, 0.0, 1.0))
            p_w = np.where(valid, np.exp(score - m_new), 0.0)
            l_i = l_i * alpha + p_w
            m_i = m_new

            # FP16 inner weighted latent value accumulation
            alpha_h = alpha.astype(np.float16)[..., None]
            pw_h = p_w.astype(np.float16)[..., None]
            c_t_b = c_t[:, None, None, :]
            o_lat = ((o_lat * alpha_h).astype(np.float16) + (pw_h * c_t_b).astype(np.float16)).astype(np.float16)

        inv_l = np.where(l_i > 0.0, 1.0 / np.where(l_i > 0.0, l_i, 1.0), 0.0).astype(np.float32)
        o_out = (o_lat.astype(np.float32) * inv_l[..., None]).astype(np.float16).astype(np.float32)
        attn_probs = softmax(all_scores, axis=-1)
        return o_out, attn_probs

    def __call__(
        self,
        x: np.ndarray,
        cache: SplitPrecisionLatentMLACache,
        pos: Optional[np.ndarray] = None,
        causal: bool = True,
        return_scores: bool = False,
    ):
        w = self.w
        B, L, _ = x.shape
        if pos is None:
            q_pos = np.arange(cache.offset, cache.offset + L, dtype=np.int64)
        else:
            q_pos = np.asarray(pos, dtype=np.int64).reshape(-1)

        q_nope, q_pe, c_kv, k_pe = self._project_at_positions(x, q_pos)
        cache.append(c_kv, k_pe, pos=q_pos)

        q_nope_abs = np.einsum("bhld,hdr->bhlr", q_nope, w.w_uk.astype(np.float32))

        if self.accum_mode == "fp16_inner":
            c_all_f16, k_all_f16, k_pos = cache.fetch(out_dtype=np.float16)
            o_lat, attn = self._latent_attention_fp16_inner(
                q_nope_abs, q_pe, c_all_f16, k_all_f16, q_pos, k_pos, causal=causal
            )
        else:
            c_all, k_all, k_pos = cache.fetch(out_dtype=np.float32)
            scores = np.einsum("bhlr,btr->bhlt", q_nope_abs, c_all)
            scores = scores + np.einsum("bhlr,btr->bhlt", q_pe, k_all)
            scores = scores * float(w.scale)
            if causal:
                m = causal_mask(q_pos, k_pos)
                scores = np.where(m[None, None], scores, -np.inf)
            attn = softmax(scores, axis=-1)
            o_lat = np.einsum("bhlt,btr->bhlr", attn, c_all)

        if self.output_mode == "explicit":
            v = np.einsum("bhlr,hvr->bhlv", o_lat, w.w_uv.astype(np.float32))
            y = v.transpose(0, 2, 1, 3).reshape(B, L, -1) @ w.w_o.astype(np.float32).T
        else:
            y = np.einsum("bhlr,hor->blo", o_lat, w.w_o_abs.astype(np.float32))

        if return_scores:
            return y, attn
        return y


# --------------------------------------------------------------------------------------
# 4. Exact Byte & Roofline Accounting (reproducing bounds.md §C1)
# --------------------------------------------------------------------------------------
def byte_and_roofline_accounting() -> Dict[str, dict]:
    """Reproduce exact bounds.md §C1 byte savings, safe/fallback caps, and KV-loop AI."""
    fp16_b = TOTAL_BYTES_BY_MODE["fp16"]  # 1,152 B/layer/tok
    results: Dict[str, dict] = {}
    for mode in VALID_MODES:
        b_tok = TOTAL_BYTES_BY_MODE[mode]
        saved_per_layer_tok = fp16_b - b_tok
        kv_reduction_ratio = fp16_b / b_tok

        saved_2k = saved_per_layer_tok * ACTIVE_LAYERS_SAFE_STACK * 2048
        saved_4k = saved_per_layer_tok * ACTIVE_LAYERS_SAFE_STACK * 4096
        saved_8k = saved_per_layer_tok * ACTIVE_LAYERS_SAFE_STACK * 8192

        safe_2k_new = SAFE_STACK_BYTES_2K - saved_2k
        safe_4k_new = SAFE_STACK_BYTES_4K - saved_4k
        safe_8k_new = SAFE_STACK_BYTES_8K - saved_8k
        fb_2k_new = FALLBACK_STACK_BYTES_2K - saved_2k
        fb_4k_new = FALLBACK_STACK_BYTES_4K - saved_4k

        cap_safe_2k = (SAFE_STACK_BYTES_2K / safe_2k_new - 1.0) * 100.0
        cap_safe_4k = (SAFE_STACK_BYTES_4K / safe_4k_new - 1.0) * 100.0
        cap_safe_8k = (SAFE_STACK_BYTES_8K / safe_8k_new - 1.0) * 100.0
        cap_fb_2k = (FALLBACK_STACK_BYTES_2K / fb_2k_new - 1.0) * 100.0
        cap_fb_4k = (FALLBACK_STACK_BYTES_4K / fb_4k_new - 1.0) * 100.0

        kv_ai = KV_LOOP_FLOPS_PER_LAYER_TOK / b_tok
        ai_shared = (KV_LOOP_FLOPS_PER_LAYER_TOK + (0 if mode == "fp16" else SHARED_DEQUANT_OPS)) / b_tok
        ai_per_head = (KV_LOOP_FLOPS_PER_LAYER_TOK + (0 if mode == "fp16" else PER_HEAD_DEQUANT_OPS)) / b_tok

        results[mode] = {
            "bytes_per_layer_tok": b_tok,
            "c_kv_bytes": C_KV_BYTES_BY_MODE[mode],
            "k_pe_bytes": K_PE_BYTES_FP16,
            "kv_reduction_vs_fp16": kv_reduction_ratio,
            "saved_bytes_safe_2k": saved_2k,
            "saved_bytes_safe_4k": saved_4k,
            "saved_bytes_safe_8k": saved_8k,
            "safe_2k_bytes": safe_2k_new,
            "safe_4k_bytes": safe_4k_new,
            "safe_8k_bytes": safe_8k_new,
            "cap_safe_2k_pct": cap_safe_2k,
            "cap_safe_4k_pct": cap_safe_4k,
            "cap_safe_8k_pct": cap_safe_8k,
            "cap_fallback_2k_pct": cap_fb_2k,
            "cap_fallback_4k_pct": cap_fb_4k,
            "kv_loop_ai": kv_ai,
            "ai_shared_dequant": ai_shared,
            "ai_per_head_dequant": ai_per_head,
            "exceeds_apple7_fp16_ridge": kv_ai > APPLE7_FP16_RIDGE,
            "hardware_timings": HARDWARE_TIMINGS,
        }
    return results


# --------------------------------------------------------------------------------------
# 5. Accuracy & Distribution Evaluation Harness (Gaussian + Heavy-Tailed c_KV)
# --------------------------------------------------------------------------------------
def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    af = a.reshape(-1).astype(np.float64)
    bf = b.reshape(-1).astype(np.float64)
    denom = np.linalg.norm(af) * np.linalg.norm(bf)
    if denom == 0.0:
        return 1.0
    return float(np.dot(af, bf) / denom)


def _kl_divergence_logits(logits_ref: np.ndarray, logits_cand: np.ndarray) -> float:
    """Mean KL(P_ref || P_cand) over [..., V] logits."""
    p = softmax(logits_ref.astype(np.float64), axis=-1)
    q = softmax(logits_cand.astype(np.float64), axis=-1)
    eps = 1e-12
    kl = np.sum(p * (np.log(np.clip(p, eps, 1.0)) - np.log(np.clip(q, eps, 1.0))), axis=-1)
    return float(np.mean(kl))


def evaluate_quantized_mla(
    distribution: str = "gaussian",
    seq_prefill: int = 32,
    seq_decode: int = 16,
    vocab_size: int = 1024,
    seed: int = 42,
) -> Dict[str, dict]:
    """Compare q4_g64, mxfp4_g32, and q8_g64 against #9 FP16 absorbed MLA reference.
    Tests both FP32 accumulation and Apple7 FP16-inner / FP32-softmax accumulation.
    """
    rng = np.random.default_rng(seed)
    w = MLAWeights.random(seed=seed, dtype=np.float32)
    # Downstream LM-head proxy for D_KL & Top-1 agreement
    w_lm = (rng.standard_normal((vocab_size, w.hidden_size)) / math.sqrt(w.hidden_size)).astype(np.float32)

    total_len = seq_prefill + seq_decode
    x = rng.standard_normal((1, total_len, w.hidden_size)).astype(np.float32)
    if distribution == "heavy_tailed":
        # Inject realistic LLM activation outliers (~2% channels at 10x magnitude)
        outlier_mask = rng.random(x.shape) < 0.02
        x = x + outlier_mask * (rng.choice([-1.0, 1.0], size=x.shape) * 10.0).astype(np.float32)
    elif distribution != "gaussian":
        raise ValueError(f"Unknown distribution {distribution!r}")

    # #9 Reference: FP16 LatentMLAKVCache + AbsorbedLatentMLAAttention (FP32 compute)
    ref_attn = AbsorbedLatentMLAAttention(w, output_mode="explicit")
    ref_cache = LatentMLAKVCache(dtype=np.float32, store_dtype=np.float16)
    _ = ref_attn(x[:, :seq_prefill, :], cache=ref_cache, causal=True)
    y_ref_steps = []
    for t in range(seq_prefill, total_len):
        y_t = ref_attn(x[:, t : t + 1, :], cache=ref_cache, causal=True)
        y_ref_steps.append(y_t)
    y_ref = np.concatenate(y_ref_steps, axis=1)  # [1, seq_decode, hidden]
    logits_ref = y_ref @ w_lm.T
    top1_ref = np.argmax(logits_ref, axis=-1)

    report: Dict[str, dict] = {}
    for mode in ("fp16", "q4_g64", "mxfp4_g32", "q8_g64"):
        for accum_mode in ("fp32", "fp16_inner"):
            key = f"{mode}__{accum_mode}"
            attn = QuantizedAbsorbedMLAAttention(w, accum_mode=accum_mode, output_mode="explicit")
            cache = SplitPrecisionLatentMLACache(mode=mode)
            _ = attn(x[:, :seq_prefill, :], cache=cache, causal=True)
            y_steps = []
            for t in range(seq_prefill, total_len):
                y_t = attn(x[:, t : t + 1, :], cache=cache, causal=True)
                y_steps.append(y_t)
            y_cand = np.concatenate(y_steps, axis=1)
            logits_cand = y_cand @ w_lm.T
            top1_cand = np.argmax(logits_cand, axis=-1)

            diff = np.abs(y_cand - y_ref)
            max_abs = float(np.max(diff))
            rel_l2 = float(np.linalg.norm(y_cand - y_ref) / (np.linalg.norm(y_ref) + 1e-12))
            cos_sim = _cosine_sim(y_cand, y_ref)
            d_kl = _kl_divergence_logits(logits_ref, logits_cand)
            top1_agree = float(np.mean(top1_cand == top1_ref))
            close_1e2 = float(np.mean(np.isclose(y_cand, y_ref, rtol=1e-2, atol=1e-2)))
            close_5e2 = float(np.mean(np.isclose(y_cand, y_ref, rtol=5e-2, atol=5e-2)))

            report[key] = {
                "mode": mode,
                "accum_mode": accum_mode,
                "distribution": distribution,
                "bytes_per_layer_tok": cache.bytes_per_token_per_layer(),
                "max_abs_err": max_abs,
                "rel_l2_err": rel_l2,
                "cosine_sim": cos_sim,
                "d_kl": d_kl,
                "top1_agree": top1_agree,
                "allclose_1e2_frac": close_1e2,
                "allclose_5e2_frac": close_5e2,
                "hardware_timings": HARDWARE_TIMINGS,
            }
    return report


def main() -> None:
    print(f"Candidate #11 — Split-Precision Quantized Absorbed Latent MLA KV")
    print(f"Provenance: origin={ORIGIN}, mechanism_novel={MECHANISM_NOVEL}, "
          f"hardware_timings={HARDWARE_TIMINGS}, metal_syntax={METAL_SYNTAX}\n")

    acct = byte_and_roofline_accounting()
    print("=== Exact Byte & Roofline Accounting (bounds.md §C1, 20 active layers) ===")
    print(f"{'Mode':<11} {'B/L/tok':>7} {'KV-AI':>8} {'AI(shr)':>8} {'AI(16h)':>8} "
          f"{'2K Cap':>8} {'4K Cap':>8} {'8K Cap':>8} {'4K Saved B':>12}")
    for m in VALID_MODES:
        r = acct[m]
        print(
            f"{m:<11} {r['bytes_per_layer_tok']:>7d} {r['kv_loop_ai']:>8.4f} "
            f"{r['ai_shared_dequant']:>8.4f} {r['ai_per_head_dequant']:>8.4f} "
            f"{r['cap_safe_2k_pct']:>7.4f}% {r['cap_safe_4k_pct']:>7.4f}% "
            f"{r['cap_safe_8k_pct']:>7.4f}% {r['saved_bytes_safe_4k']:>12,d}"
        )

    for dist in ("gaussian", "heavy_tailed"):
        print(f"\n=== Accuracy vs #9 FP16 Absorbed MLA Reference ({dist} c_KV) ===")
        rep = evaluate_quantized_mla(distribution=dist, seq_prefill=32, seq_decode=16, seed=42)
        print(f"{'Config':<22} {'MaxAbs':>9} {'RelL2':>9} {'CosSim':>10} {'D_KL':>11} {'Top1':>7} {'Close1e-2':>10}")
        for k, v in rep.items():
            print(
                f"{k:<22} {v['max_abs_err']:>9.5f} {v['rel_l2_err']:>9.5f} "
                f"{v['cosine_sim']:>10.6f} {v['d_kl']:>11.2e} {v['top1_agree']*100:>6.1f}% "
                f"{v['allclose_1e2_frac']*100:>9.2f}%"
            )


if __name__ == "__main__":
    main()
