#!/usr/bin/env python3
"""test_kv_quant_attn.py - CPU/NumPy correctness suite for EXP-014.

Run: python3 test_kv_quant_attn.py
No MLX / Metal required. M1 timings are PENDING_M1 and are not produced here.
"""
from __future__ import annotations

import math
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import kv_quant_attn as kvq  # noqa: E402

RESULTS = []


def check(name):
    def deco(fn):
        RESULTS.append((name, fn))
        return fn
    return deco


def fp16_kv(k, v):
    return k.astype(np.float16).astype(np.float32), v.astype(np.float16).astype(np.float32)


# ---------------------------------------------------------------------------------------
@check("Q8/Q4 pack-unpack bit-exactness")
def t_pack():
    rng = np.random.default_rng(0)
    codes = rng.integers(0, 16, size=(3, 7, 192), dtype=np.uint8)
    packed = kvq.pack_q4(codes)
    assert packed.shape == (3, 7, 96) and packed.dtype == np.uint8
    assert np.array_equal(kvq.unpack_q4(packed), codes)
    # explicit nibble convention: element 2j in low nibble, 2j+1 in high nibble
    c = np.array([[0x3, 0xA, 0x0, 0xF]], dtype=np.uint8)
    p = kvq.pack_q4(c)
    assert p[0, 0] == (0x3 | (0xA << 4)) and p[0, 1] == (0x0 | (0xF << 4)), p
    x = rng.standard_normal((2, 5, 128)).astype(np.float32)
    p8 = kvq.quantize_kv_q8(x)
    assert p8.codes.dtype == np.uint8 and p8.codes.shape == x.shape
    assert np.array_equal(kvq.unpack_codes(p8), p8.codes)
    assert p8.codes.max() <= 255
    p4 = kvq.quantize_kv_q4(x)
    assert p4.codes.shape == (2, 5, 64)
    assert kvq.unpack_codes(p4).max() <= 15
    for p in (p8, p4):
        assert p.scales.dtype == np.float16 and p.biases.dtype == np.float16
        assert p.scales.shape == (2, 5, 4)
    # dequant equals code*scale+bias computed element-wise from unpacked codes
    cu = kvq.unpack_codes(p4).astype(np.float32).reshape(2, 5, 4, 32)
    manual = (cu * p4.scales.astype(np.float32)[..., None] + p4.biases.astype(np.float32)[..., None]).reshape(2, 5, 128)
    assert np.array_equal(manual, kvq.dequantize_kv_q4(p4))
    # constant group -> exact reconstruction
    cst = np.full((1, 2, 64), 0.75, dtype=np.float32)
    assert np.allclose(kvq.dequantize_kv_q8(kvq.quantize_kv_q8(cst)), cst, atol=1e-3)
    assert np.allclose(kvq.dequantize_kv_q4(kvq.quantize_kv_q4(cst)), cst, atol=1e-3)
    return "nibble order verified; Q8 uint8 / Q4 packed uint8 round-trip exact"


@check("Q8/Q4 reconstruction MSE bounds")
def t_mse():
    rng = np.random.default_rng(1)
    out = []
    for d in (128, 192):
        x = rng.standard_normal((8, 4096, d)).astype(np.float32)
        x[..., 3] *= 8.0  # outlier channel
        var = float(x.var())
        e8 = float(np.mean((kvq.dequantize_kv_q8(kvq.quantize_kv_q8(x)) - x) ** 2))
        e4 = float(np.mean((kvq.dequantize_kv_q4(kvq.quantize_kv_q4(x)) - x) ** 2))
        # uniform-quantizer bound: MSE <= (step/2)^2 averaged; step = range/nmax <= ~range.
        # Loose but meaningful relative bounds for Gaussian data:
        assert e8 < 2e-4 * var * 4, (d, e8, var)
        assert e4 < 2e-2 * var * 4, (d, e4, var)
        assert e8 < e4
        out.append(f"D={d}: MSE Q8={e8:.3e} Q4={e4:.3e} (var={var:.3f})")
    return "; ".join(out)


@check("split-K online softmax == naive on unquantized inputs (atol 1e-5)")
def t_exact():
    msgs = []
    cases = [("qwen3", 32, 8, 128, 128, 4096), ("dsv2", 16, 16, 192, 128, 4096),
             ("qwen3", 32, 8, 128, 128, 1024)]
    for name, hq, hkv, dk, dv, s in cases:
        k, v, _ = kvq.make_synthetic_kv(hkv, s, dk, dv, seed=3)
        k, v = fp16_kv(k, v)
        q = kvq.make_queries(k, hq, 1, seed=4)[0]
        ref32 = kvq.naive_decode_attention(q, k, v, dtype=np.float32)
        ref64 = kvq.naive_decode_attention(q, k, v, dtype=np.float64)
        for splits in (1, 4, 8, 16):
            got = kvq.flash_decode_quant_attn_ref(q, k, v, num_splits=splits)
            d32 = float(np.max(np.abs(got - ref32)))
            d64 = float(np.max(np.abs(got - ref64)))
            assert d32 <= 1e-5 and d64 <= 1e-5, (name, s, splits, d32, d64)
        msgs.append(f"{name} S={s}: max|diff| vs fp32 {d32:.2e}, vs fp64 {d64:.2e}")
    return "; ".join(msgs)


@check("split-K reduction invariance (num_splits 1,4,8,16; also non-divisible S)")
def t_invariance():
    worst = 0.0
    for hq, hkv, dk, dv, s in [(32, 8, 128, 128, 4096), (16, 16, 192, 128, 4096), (32, 8, 128, 128, 1000)]:
        k, v, _ = kvq.make_synthetic_kv(hkv, s, dk, dv, seed=5)
        q = kvq.make_queries(k, hq, 1, seed=6)[0]
        for bits in (None, 8, 4):
            kp, vp = kvq.quantize_kv(k, bits), kvq.quantize_kv(v, bits)
            base = kvq.flash_decode_quant_attn_ref(q, kp, vp, num_splits=1)
            for splits in (4, 8, 16, 7):
                got = kvq.flash_decode_quant_attn_ref(q, kp, vp, num_splits=splits)
                worst = max(worst, float(np.max(np.abs(got - base))))
    assert worst <= 1e-5, worst
    return f"max deviation across splits = {worst:.2e}"


@check("quantized fused attention cosine vs FP16 KV at 4K (Q8 > 0.999, Q4 > 0.99)")
def t_cosine():
    """Gaussian KV (no injected outliers) is asserted against the spec bounds. The same check
    with 8x key-channel outliers is measured and reported (stress case, not asserted)."""
    msgs = []
    for osc in (1.0, 8.0):
        for name, hq, hkv, dk, dv in [("qwen3", 32, 8, 128, 128), ("dsv2", 16, 16, 192, 128)]:
            k, v, _ = kvq.make_synthetic_kv(hkv, 4096, dk, dv, seed=8, outlier_scale=osc)
            k, v = fp16_kv(k, v)
            qs = kvq.make_queries(k, hq, 4, seed=9)
            refs = [kvq.naive_decode_attention(qs[i], k, v) for i in range(4)]
            for bits, thr in ((8, 0.999), (4, 0.99)):
                kp, vp = kvq.quantize_kv(k, bits), kvq.quantize_kv(v, bits)
                outs = [kvq.flash_decode_quant_attn_ref(qs[i], kp, vp, num_splits=8) for i in range(4)]
                cs = [kvq.cosine_similarity(outs[i], refs[i]) for i in range(4)]
                # fused-on-packed equals naive-on-dequantized
                kd, vd = kvq.dequantize(kp), kvq.dequantize(vp)
                for i in range(4):
                    b = kvq.naive_decode_attention(qs[i], kd, vd, dtype=np.float64)
                    assert np.max(np.abs(outs[i] - b)) <= 1e-5, np.max(np.abs(outs[i] - b))
                ok = min(cs) > thr
                if osc == 1.0:
                    assert ok, (name, bits, cs)
                msgs.append(f"outlier_x{osc:g} {name} Q{bits}: cos min={min(cs):.6f} "
                            f"({'>' if ok else '<='} {thr})")
    return "; ".join(msgs)


@check("GQA 4:1 Qwen3-8B (32Q/8KV, D=128) and DeepSeek-V2-Lite (16 heads, qk 192 / v 128) shapes at 4K")
def t_shapes():
    msgs = []
    for sh in (kvq.QWEN3_8B, kvq.DSV2_LITE_DECOMPRESSED):
        k, v, _ = kvq.make_synthetic_kv(sh.n_kv_heads, 4096, sh.qk_dim, sh.v_dim, seed=10)
        q = kvq.make_queries(k, sh.n_q_heads, 1, seed=11)[0]
        out = kvq.flash_decode_quant_attn_ref(q, kvq.quantize_kv_q8(k), kvq.quantize_kv_q4(v), num_splits=16)
        assert out.shape == (sh.n_q_heads, sh.v_dim), out.shape
        # GQA mapping: query head h must use KV head h // rep. Compare against explicit repeat.
        rep = sh.n_q_heads // sh.n_kv_heads
        kk = np.repeat(k, rep, axis=0)
        vv = np.repeat(v, rep, axis=0)
        a = kvq.naive_decode_attention(q, k, v)
        b = np.stack([kvq.naive_decode_attention(q[h:h + 1], kk[h:h + 1], vv[h:h + 1])[0]
                      for h in range(sh.n_q_heads)])
        assert np.max(np.abs(a - b)) < 1e-6
        msgs.append(f"{sh.name.split(' (')[0]}: out{out.shape}, GQA rep={rep}")
    return "; ".join(msgs)


@check("top-1 agreement evaluator: unquantized path == FP16 reference (100%)")
def t_top1_identity():
    sh = kvq.QWEN3_8B
    r = kvq.top1_agreement_rate(sh, None, ctx=4096, n_steps=32, seed=12)
    assert r["top1_agreement"] == 1.0, r
    return f"top1={r['top1_agreement']:.3f}"


@check("top-1 agreement proxy vs FP16 KV at 4K (synthetic projections + 8x key-channel outliers)")
def t_top1():
    """Reports the synthetic-projection proxy. It is NOT the kill-floor verdict: the >= 92%
    floor is decided on real-model greedy tokens by bench_m1.py --mode e2e on the M1.
    Q8 is asserted >= 92% here; Q4 is measured and flagged (see README findings)."""
    msgs = []
    flags = []
    for sh in (kvq.QWEN3_8B, kvq.DSV2_LITE_DECOMPRESSED):
        for bits in (8, 4):
            r = kvq.top1_agreement_rate(sh, bits, ctx=4096, n_steps=64, seed=12)
            tag = "OK" if r["top1_agreement"] >= kvq.TOP1_KILL_FLOOR else "BELOW_92pct_PROXY"
            if bits == 8:
                assert r["top1_agreement"] >= kvq.TOP1_KILL_FLOOR, (sh.name, bits, r)
            if tag != "OK":
                flags.append(f"{sh.name.split(' (')[0]} Q{bits}")
            msgs.append(f"{sh.name.split(' (')[0]} Q{bits}: top1={r['top1_agreement']:.3f} "
                        f"cos_min={r['cos_min']:.5f} [{tag}]")
    if flags:
        msgs.append("FLAG: synthetic proxy below 92% for " + ", ".join(flags)
                    + " -> real-model check PENDING_M1")
    return "; ".join(msgs)


@check("exact bytes/token math")
def t_bytes():
    q = kvq.QWEN3_8B
    assert 36 * 2 * 8 * 4096 * 128 * 2 == 603_979_776
    assert kvq.kv_bytes(q, 4096, "fp16") == 603_979_776
    assert kvq.kv_bytes(q, 4096, "q8", meta="scale_only") == 320_864_256   # ~0.321 GB (pre-registration)
    assert kvq.kv_bytes(q, 4096, "q4", meta="scale_only") == 169_869_312   # ~0.170 GB (pre-registration)
    assert kvq.kv_bytes(q, 4096, "q8", meta="affine") == 339_738_624       # mlx-lm / kernel layout
    assert kvq.kv_bytes(q, 4096, "q4", meta="affine") == 188_743_680
    d = kvq.DSV2_LITE_DECOMPRESSED
    assert kvq.kv_bytes(d, 4096, "fp16") == 27 * 16 * (192 + 128) * 4096 * 2 == 1_132_462_080
    m = kvq.DSV2_LITE_MLA_LATENT
    assert kvq.kv_bytes(m, 4096, "fp16") == 27 * (512 + 64) * 4096 * 2 == 127_401_984
    # packed buffers really occupy the affine byte counts
    k = np.zeros((8, 16, 128), np.float32)
    assert kvq.quantize_kv_q8(k).nbytes == kvq.packed_nbytes(k.shape, 8) == 8 * 16 * (128 + 16)
    assert kvq.quantize_kv_q4(k).nbytes == kvq.packed_nbytes(k.shape, 4) == 8 * 16 * (64 + 16)
    k2 = np.zeros((16, 16, 192), np.float32)
    assert kvq.quantize_kv_q4(k2).nbytes == 16 * 16 * (96 + 24)
    return ("Qwen3 4K FP16 603,979,776 B; Q8 affine 339,738,624 / scale-only 320,864,256; "
            "Q4 affine 188,743,680 / scale-only 169,869,312")


@check("fused_kv_quant_decode.metal static syntax check (clang++ -fsyntax-only, stub MSL)")
def t_metal():
    clang = shutil.which("clang++")
    if not clang:
        return "SKIPPED: clang++ not found"
    cmd = [clang, "-std=c++17", "-fsyntax-only", "-Wall", "-Wextra", "-Wno-unknown-attributes",
           "-DEXP014_MSL_SYNTAX_CHECK", "-include", "_msl_syntax_check.h", "-x", "c++",
           "fused_kv_quant_decode.metal"]
    r = subprocess.run(cmd, cwd=HERE, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return "clang++ exit 0" + (f"; warnings: {r.stderr.strip()[:300]}" if r.stderr.strip() else "; no warnings")


def main():
    print(kvq.preregistration_header())
    print()
    failed = 0
    for name, fn in RESULTS:
        t0 = time.perf_counter()
        try:
            msg = fn()
            print(f"PASS  {name}  [{time.perf_counter() - t0:.2f}s]  {msg}")
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"FAIL  {name}: {e}")
            traceback.print_exc()
    print()
    print(f"{len(RESULTS) - failed}/{len(RESULTS)} checks passed")
    print("M1 timings: PENDING_M1")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
