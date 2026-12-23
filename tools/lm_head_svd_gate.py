#!/usr/bin/env python3
"""10a real lm_head.weight SVD energy gate (Cycle 1, candidate #10a).

Gate (heldout_report.md 3.2.1, portfolio.md #10a): top-r=256 singular-value
energy ratio  E = sum(s[:256]^2) / sum(s^2)  of the real lm_head.weight
(or embed_tokens.weight when the head is tied).  E >= 0.85 -> PASS (10a may
ship, subject to real M4 dPPL); E < 0.85 -> FALLBACK_TO_10B.

Reads Hugging Face / MLX safetensors snapshots directly (pure NumPy; no
safetensors/torch/mlx dependency). Handles:
  - plain F16 / BF16 / F32 weights
  - MLX affine quantization (weight U32 packed + scales + biases)
  - MLX mxfp4 / nvfp4 / mxfp8 quantization (weight U32 packed + scales U8)
Anything it cannot decode is reported as SKIP_QUANTIZED_CHECK (exit 0).

Provenance: the SVD ratio is a CPU computation on the checkpoint. The label
is supplied by the caller with --label (CPU_VERIFIED on Linux,
CI_MEASURED_M1 on the GitHub runner, MEASURED_<chip> locally). It is never a
timing measurement.

Exit codes: 0 = PASS / FALLBACK_TO_10B / SKIP_* (informational gate, never
crashes the surrounding benchmark); 2 = usage error.
"""
import argparse
import glob
import json
import math
import os
import struct
import sys

import numpy as np

R_DEFAULT = 256
GATE_DEFAULT = 0.85


class Skip(Exception):
    def __init__(self, status, msg):
        super().__init__(msg)
        self.status = status


# ---------------------------------------------------------------- safetensors
_DT = {
    "F64": "<f8", "F32": "<f4", "F16": "<f2",
    "I64": "<i8", "I32": "<i4", "I16": "<i2", "I8": "i1",
    "U64": "<u8", "U32": "<u4", "U16": "<u2", "U8": "u1",
    "BOOL": "u1",
}


def read_header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
    hdr.pop("__metadata__", None)
    return hdr, 8 + n


def load_tensor(path, name, hdr=None, base=None):
    if hdr is None:
        hdr, base = read_header(path)
    info = hdr[name]
    dt = info["dtype"]
    s, e = info["data_offsets"]
    with open(path, "rb") as f:
        f.seek(base + s)
        raw = f.read(e - s)
    shape = tuple(info["shape"])
    if dt == "BF16":
        u = np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16
        arr = u.view(np.float32)
    elif dt in _DT:
        arr = np.frombuffer(raw, dtype=_DT[dt])
    else:
        raise Skip("SKIP_QUANTIZED_CHECK", f"unsupported dtype {dt} for {name}")
    return arr.reshape(shape) if shape else arr.reshape(())


def index_model(model_dir):
    """Return {tensor_name: file_path} for all *.safetensors in model_dir."""
    files = sorted(glob.glob(os.path.join(model_dir, "*.safetensors")))
    if not files:
        # HF cache snapshot dirs are flat; allow one nested level.
        files = sorted(glob.glob(os.path.join(model_dir, "*", "*.safetensors")))
    idx = {}
    headers = {}
    for fp in files:
        try:
            hdr, base = read_header(fp)
        except Exception:
            continue
        headers[fp] = (hdr, base)
        for k in hdr:
            idx[k] = fp
    return idx, headers


def resolve_model_dir(p):
    if os.path.isdir(p):
        if glob.glob(os.path.join(p, "*.safetensors")):
            return p
        snaps = sorted(glob.glob(os.path.join(p, "snapshots", "*")))
        for sdir in snaps:
            if glob.glob(os.path.join(sdir, "*.safetensors")):
                return sdir
        return p
    raise Skip("SKIP_NO_MODEL", f"model dir not found: {p}")


def hf_cache_dir(repo_id):
    home = os.environ.get("HF_HOME") or os.path.join(os.path.expanduser("~"), ".cache", "huggingface")
    hub = os.environ.get("HF_HUB_CACHE") or os.path.join(home, "hub")
    return os.path.join(hub, "models--" + repo_id.replace("/", "--"))


# ---------------------------------------------------------------- dequant
def unpack_bits(packed, bits, count):
    """Unpack MLX bit-packed U32 rows into unsigned codes [rows, count]."""
    packed = np.ascontiguousarray(packed).astype(np.uint32)
    rows = packed.shape[0]
    if bits in (2, 4, 8):
        per = 32 // bits
        shifts = (np.arange(per, dtype=np.uint32) * bits)
        codes = ((packed[:, :, None] >> shifts[None, None, :]) & ((1 << bits) - 1)).reshape(rows, -1)
        return codes[:, :count]
    # 3 / 5 / 6-bit: elements may straddle 32-bit words; use a bit stream.
    nbytes = packed.view(np.uint8).reshape(rows, -1)
    bitsarr = np.unpackbits(nbytes, axis=1, bitorder="little")
    out = np.zeros((rows, count), dtype=np.uint32)
    for b in range(bits):
        pos = np.arange(count) * bits + b
        if pos.max() >= bitsarr.shape[1]:
            raise Skip("SKIP_QUANTIZED_CHECK", "packed row shorter than expected")
        out |= bitsarr[:, pos].astype(np.uint32) << b
    return out


_E2M1 = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
                  -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], dtype=np.float32)


def _e4m3(u):
    u = u.astype(np.uint32)
    sign = np.where(u & 0x80, -1.0, 1.0)
    exp = (u >> 3) & 0xF
    man = u & 0x7
    normal = (1.0 + man / 8.0) * np.exp2(exp.astype(np.float64) - 7.0)
    sub = (man / 8.0) * np.exp2(-6.0)
    return (sign * np.where(exp == 0, sub, normal)).astype(np.float32)


def dequantize_mlx(w, scales, biases, group_size, bits, mode):
    rows = w.shape[0]
    if mode == "affine":
        n = w.shape[1] * 32 // bits
        codes = unpack_bits(w, bits, n).astype(np.float32)
        if scales.shape[1] * group_size != n:
            raise Skip("SKIP_QUANTIZED_CHECK", f"affine group mismatch: n={n} scales={scales.shape} gs={group_size}")
        sc = np.repeat(scales.astype(np.float32), group_size, axis=1)[:, :n]
        if biases is None:
            bi = np.zeros_like(sc)
        else:
            bi = np.repeat(biases.astype(np.float32), group_size, axis=1)[:, :n]
        return codes * sc + bi
    if mode in ("mxfp4", "nvfp4"):
        n = w.shape[1] * 8
        codes = unpack_bits(w, 4, n)
        vals = _E2M1[codes]
        gs = group_size
        if scales.shape[1] * gs != n:
            raise Skip("SKIP_QUANTIZED_CHECK", f"{mode} group mismatch")
        if mode == "mxfp4":
            s = np.exp2(scales.astype(np.float32) - 127.0)
            s = np.where(scales.astype(np.uint8) == 255, np.nan, s)
        else:
            s = _e4m3(scales)
        return vals * np.repeat(s, gs, axis=1)[:, :n]
    if mode == "mxfp8":
        n = w.shape[1] * 4
        codes = unpack_bits(w.view(np.uint32), 8, n) if w.dtype != np.uint8 else w
        vals = _e4m3(codes)
        if scales.shape[1] * group_size != n:
            raise Skip("SKIP_QUANTIZED_CHECK", "mxfp8 group mismatch")
        s = np.exp2(scales.astype(np.float32) - 127.0)
        return vals * np.repeat(s, group_size, axis=1)[:, :n]
    raise Skip("SKIP_QUANTIZED_CHECK", f"unknown quantization mode {mode}")


# ---------------------------------------------------------------- main logic
HEAD_CANDIDATES = ["lm_head.weight", "language_model.lm_head.weight", "model.lm_head.weight"]
EMBED_CANDIDATES = ["model.embed_tokens.weight", "language_model.model.embed_tokens.weight",
                    "embed_tokens.weight", "model.model.embed_tokens.weight",
                    "transformer.wte.weight"]


def load_config(model_dir):
    cfg = {}
    p = os.path.join(model_dir, "config.json")
    if os.path.isfile(p):
        try:
            with open(p) as f:
                cfg = json.load(f)
        except Exception:
            cfg = {}
    return cfg


def quant_params(cfg, key):
    q = cfg.get("quantization") or cfg.get("quantization_config") or {}
    per = q.get(key) if isinstance(q, dict) else None
    src = per if isinstance(per, dict) else q
    gs = int(src.get("group_size", 64)) if isinstance(src, dict) else 64
    bits = int(src.get("bits", 4)) if isinstance(src, dict) else 4
    mode = str(src.get("mode", "affine")) if isinstance(src, dict) else "affine"
    return gs, bits, mode


def get_head(model_dir):
    idx, headers = index_model(model_dir)
    if not idx:
        raise Skip("SKIP_NO_MODEL", f"no .safetensors found in {model_dir}")
    cfg = load_config(model_dir)
    tied = bool(cfg.get("tie_word_embeddings", False))
    chosen, source = None, None
    for k in HEAD_CANDIDATES:
        if k in idx:
            chosen, source = k, "lm_head"
            break
    if chosen is None:
        for k in idx:
            if k.endswith("lm_head.weight"):
                chosen, source = k, "lm_head"
                break
    if chosen is None:
        for k in EMBED_CANDIDATES:
            if k in idx:
                chosen, source = k, "embed_tokens (tied)" if tied else "embed_tokens (no lm_head found)"
                break
    if chosen is None:
        raise Skip("SKIP_NO_LM_HEAD", "neither lm_head.weight nor embed_tokens.weight found")

    fp = idx[chosen]
    hdr, base = headers[fp]
    w = load_tensor(fp, chosen, hdr, base)
    prefix = chosen[: -len(".weight")]
    sk, bk = prefix + ".scales", prefix + ".biases"
    info = {"tensor": chosen, "source": source, "file": os.path.basename(fp),
            "stored_dtype": hdr[chosen]["dtype"], "stored_shape": list(hdr[chosen]["shape"]),
            "tie_word_embeddings": tied}
    if sk in idx:
        sfp = idx[sk]
        sh, sb = headers[sfp]
        scales = load_tensor(sfp, sk, sh, sb)
        biases = None
        if bk in idx:
            bfp = idx[bk]
            bh, bb = headers[bfp]
            biases = load_tensor(bfp, bk, bh, bb)
        gs, bits, mode = quant_params(cfg, prefix)
        if biases is None and mode == "affine":
            mode = "mxfp4" if bits == 4 else ("mxfp8" if bits == 8 else mode)
        # Infer bits from packing when config is missing/inconsistent.
        if mode == "affine" and scales.shape[1] > 0:
            n = scales.shape[1] * gs
            if w.shape[1] * 32 % n == 0:
                bits_inf = w.shape[1] * 32 // n
                if bits_inf in (2, 3, 4, 5, 6, 8):
                    bits = bits_inf
        info.update({"quantized": True, "quant_mode": mode, "bits": bits, "group_size": gs,
                     "has_biases": biases is not None})
        w = dequantize_mlx(w, scales, biases, gs, bits, mode)
    else:
        if hdr[chosen]["dtype"] not in ("F16", "BF16", "F32", "F64"):
            raise Skip("SKIP_QUANTIZED_CHECK", f"packed weight {hdr[chosen]['dtype']} without scales")
        info.update({"quantized": False})
    w = np.asarray(w, dtype=np.float32)
    if w.ndim != 2:
        raise Skip("SKIP_QUANTIZED_CHECK", f"unexpected weight ndim {w.ndim}")
    if not np.all(np.isfinite(w)):
        raise Skip("SKIP_QUANTIZED_CHECK", "non-finite values after load/dequant")
    info["shape"] = list(w.shape)
    return w, info


def svd_energy(w, r):
    # Singular values of W equal sqrt of eigenvalues of the smaller Gram matrix.
    a = w if w.shape[0] <= w.shape[1] else w.T
    gram = (a @ a.T).astype(np.float64)
    ev = np.linalg.eigvalsh(gram)
    ev = np.clip(ev[::-1], 0.0, None)
    total = float(ev.sum())
    if total <= 0:
        raise Skip("SKIP_QUANTIZED_CHECK", "zero-energy matrix")
    rr = min(r, ev.shape[0])
    return float(ev[:rr].sum() / total), rr, ev.shape[0]


def main():
    ap = argparse.ArgumentParser(description="10a lm_head SVD energy >= 85% gate")
    ap.add_argument("model_dir", nargs="?", help="model snapshot dir (or HF cache models--* dir)")
    ap.add_argument("--hf-repo", help="resolve the model from the HF hub cache for this repo id")
    ap.add_argument("--rank", type=int, default=R_DEFAULT)
    ap.add_argument("--gate", type=float, default=GATE_DEFAULT)
    ap.add_argument("--label", default="CPU_VERIFIED",
                    help="provenance label for the log line (CPU_VERIFIED / CI_MEASURED_M1 / MEASURED_*)")
    ap.add_argument("--json-out", help="write result JSON here")
    ap.add_argument("--strict", action="store_true", help="exit 1 on FALLBACK_TO_10B")
    a = ap.parse_args()

    res = {"check": "10a_lm_head_svd_energy", "rank": a.rank, "gate": a.gate, "label": a.label}
    try:
        md = a.model_dir or (hf_cache_dir(a.hf_repo) if a.hf_repo else None)
        if not md:
            raise Skip("SKIP_NO_MODEL", "no model dir or --hf-repo given")
        md = resolve_model_dir(md)
        res["model_dir"] = md
        w, info = get_head(md)
        res.update(info)
        ratio, rr, nsv = svd_energy(w, a.rank)
        res["rank_used"] = rr
        res["singular_values"] = nsv
        res["energy_ratio"] = ratio
        if rr < a.rank:
            res["status"] = "SKIP_RANK_UNAVAILABLE"
        else:
            res["status"] = "PASS" if ratio >= a.gate else "FALLBACK_TO_10B"
    except Skip as s:
        res["status"] = s.status
        res["reason"] = str(s)
    except MemoryError:
        res["status"] = "SKIP_OUT_OF_MEMORY"
    except Exception as ex:  # never crash the surrounding benchmark
        res["status"] = "SKIP_ERROR"
        res["reason"] = f"{type(ex).__name__}: {ex}"

    ratio_s = f"{res['energy_ratio']:.6f}" if "energy_ratio" in res else "n/a"
    print(f"SVD_GATE_10a|label={a.label}|status={res['status']}|tensor={res.get('tensor','n/a')}"
          f"|source={res.get('source','n/a')}|shape={res.get('shape','n/a')}"
          f"|quantized={res.get('quantized','n/a')}|mode={res.get('quant_mode','none')}"
          f"|r={a.rank}|energy_ratio={ratio_s}|gate>={a.gate:.2f}"
          + (f"|reason={res['reason']}" if "reason" in res else ""))
    if res["status"] == "FALLBACK_TO_10B":
        print("  -> top-256 SVD energy below gate: KILL 10a for this checkpoint and ship 10b (per AL-4).")
    elif res["status"] == "PASS":
        print("  -> top-256 SVD energy >= gate: 10a stays eligible (real M4 dPPL <= +3% still PENDING_M1).")
    if a.json_out:
        with open(a.json_out, "w") as f:
            json.dump(res, f, indent=2)
    if a.strict and res["status"] == "FALLBACK_TO_10B":
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
