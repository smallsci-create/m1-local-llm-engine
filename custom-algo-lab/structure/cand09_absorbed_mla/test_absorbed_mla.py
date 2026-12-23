"""CPU test suite for Candidate #9 (Absorbed Latent MLA KV Cache).

Run:  python3 test_absorbed_mla.py        (built-in runner, no pytest needed)
      python3 -m pytest -v test_absorbed_mla.py

All weights/activations are seeded random tensors with DeepSeek-V2-Lite MLA dimensions;
no model checkpoint is needed. Hardware timings: PENDING_M1.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from absorbed_mla import (  # noqa: E402
    MLAWeights, DecompressedMLAAttention, AbsorbedLatentMLAAttention,
    accounting, compare, rope_interleaved, rms_norm, softmax, _project_q_kv,
    kv_elems_per_layer_token, M1_FP16_RIDGE, M1_FP32_RIDGE,
)

FP32_ATOL = 2e-5      # FP32 equivalence tolerance on attention outputs (outputs are O(1))
RESULTS = {}          # collected metrics for the summary printout


def _mk(seed=0, **kw):
    w = MLAWeights.random(seed=seed, **kw)
    return w, DecompressedMLAAttention(w), AbsorbedLatentMLAAttention(w, "explicit"), \
        AbsorbedLatentMLAAttention(w, "fused")


def _inputs(seed, B, L, hidden=2048):
    return np.random.default_rng(seed).standard_normal((B, L, hidden)).astype(np.float32)


def _check(name, ref, got, atol=FP32_ATOL):
    m = compare(ref, got)
    RESULTS[name] = m
    assert m["max_abs_err"] <= atol, f"{name}: max_abs_err {m['max_abs_err']:.3e} > {atol}"
    assert m["cosine_similarity"] >= 1 - 1e-9, f"{name}: cosine {m['cosine_similarity']}"
    return m


def _incremental(attn, xs, prefill, cache=None):
    c = cache if cache is not None else attn.make_cache()
    outs = [attn(xs[:, :prefill], c)]
    for t in range(prefill, xs.shape[1]):
        outs.append(attn(xs[:, t:t + 1], c))
    return np.concatenate(outs, axis=1), c


# --------------------------------------------------------------------------------------
# Structure sanity
# --------------------------------------------------------------------------------------
def test_full_ds_v2_lite_head_dims():
    w = MLAWeights.random(seed=1)
    assert (w.num_heads, w.kv_lora_rank, w.qk_nope_head_dim, w.qk_rope_head_dim, w.v_head_dim) \
        == (16, 512, 128, 64, 128)
    assert w.w_q.shape == (16 * 192, 2048)
    assert w.w_kv_a.shape == (576, 2048)
    assert w.w_kv_b.shape == (4096, 512)
    assert w.w_o.shape == (2048, 2048)
    assert w.w_uk.shape == (16, 128, 512) and w.w_uv.shape == (16, 128, 512)
    assert w.w_o_abs.shape == (16, 2048, 512)
    assert abs(w.scale - 192 ** -0.5) < 1e-12


def test_kv_b_split_matches_decompression():
    """k_nope_h = c @ W_UK_h.T and v_h = c @ W_UV_h.T reproduce kv_b_proj output."""
    w = MLAWeights.random(seed=2)
    c = np.random.default_rng(3).standard_normal((5, 512)).astype(np.float32)
    kv = (c @ w.w_kv_b.T).reshape(5, 16, 256)
    kn = np.einsum("tc,hdc->thd", c, w.w_uk)
    v = np.einsum("tc,hvc->thv", c, w.w_uv)
    assert np.abs(kv[..., :128] - kn).max() < 1e-5
    assert np.abs(kv[..., 128:] - v).max() < 1e-5


def test_rope_interleaved_properties():
    rng = np.random.default_rng(4)
    x = rng.standard_normal((2, 7, 64)).astype(np.float64)
    y0 = rope_interleaved(x, np.zeros(7))
    assert np.abs(y0 - x).max() < 1e-12, "position 0 must be identity"
    y = rope_interleaved(x, np.arange(7))
    nx = x[..., 0::2] ** 2 + x[..., 1::2] ** 2
    ny = y[..., 0::2] ** 2 + y[..., 1::2] ** 2
    assert np.abs(nx - ny).max() < 1e-12
    q = rng.standard_normal(64)
    k = rng.standard_normal(64)

    def dot(m, n):
        return rope_interleaved(q[None], np.array([m]))[0] @ rope_interleaved(k[None], np.array([n]))[0]
    assert abs(dot(5, 2) - dot(11, 8)) < 1e-12      # depends on m - n only
    assert abs(dot(5, 2) - dot(5, 3)) > 1e-6


# --------------------------------------------------------------------------------------
# FP32 equivalence
# --------------------------------------------------------------------------------------
def test_single_token_decode_equivalence_fp32():
    w, base, ex, fu = _mk(seed=10)
    x = _inputs(11, 1, 1)
    yb = base(x)
    _check("single_token_explicit", yb, ex(x))
    _check("single_token_fused", yb, fu(x))


def test_prefill_causal_equivalence_fp32():
    w, base, ex, fu = _mk(seed=12)
    x = _inputs(13, 2, 48)
    yb, ab = base(x, causal=True, return_scores=True)
    ye, ae = ex(x, causal=True, return_scores=True)
    yf = fu(x, causal=True)
    _check("prefill_causal_explicit", yb, ye)
    _check("prefill_causal_fused", yb, yf)
    sm = float(np.abs(ab - ae).max())
    RESULTS["prefill_causal_softmax_weights_max_abs_err"] = sm
    assert sm < 1e-5, sm
    assert np.abs(base(x, causal=False) - yb).max() > 1e-3, "causal mask must matter"
    assert np.abs(ex(x, causal=False) - ye).max() > 1e-3, "causal mask must matter"


def test_incremental_autoregressive_decode_equivalence_fp32():
    """16-token prefill + 32 single-token decode steps, caches carried across steps."""
    w, base, ex, fu = _mk(seed=14)
    xs = _inputs(15, 1, 16 + 32)
    yb, cb = _incremental(base, xs, 16)
    ye, ce = _incremental(ex, xs, 16)
    yf, cf = _incremental(fu, xs, 16)
    assert cb.offset == ce.offset == cf.offset == 48
    _check("incremental_16prefill_32decode_explicit", yb, ye)
    _check("incremental_16prefill_32decode_fused", yb, yf)
    _check("incremental_vs_oneshot_baseline", base(xs), yb)
    _check("incremental_vs_oneshot_absorbed", ex(xs), ye)
    assert cb.elems_per_token_per_layer() == 5120
    assert ce.elems_per_token_per_layer() == 576 and cf.elems_per_token_per_layer() == 576
    RESULTS["incremental_cache_bytes_fp32"] = dict(decompressed=cb.nbytes(), latent=ce.nbytes(),
                                                  ratio=cb.nbytes() / ce.nbytes())


def test_incremental_decode_with_yarn_mscale_fp32():
    """YaRN-style mscale on q_pe/k_pe and mscale**2 on the softmax scale."""
    ms = 0.1 * np.log(40.0) + 1.0
    w, base, ex, fu = _mk(seed=16, rope_mscale=ms, softmax_mscale=ms * ms)
    xs = _inputs(17, 1, 16)
    yb, _ = _incremental(base, xs, 8)
    ye, _ = _incremental(ex, xs, 8)
    yf, _ = _incremental(fu, xs, 8)
    _check("yarn_mscale_incremental_explicit", yb, ye)
    _check("yarn_mscale_incremental_fused", yb, yf)


def test_rope_positions_are_used():
    """Absorbed path must apply RoPE at absolute positions (offset-aware)."""
    w, base, ex, fu = _mk(seed=18)
    xs = _inputs(19, 1, 12)
    inc, _ = _incremental(ex, xs, 6)
    assert np.abs(inc - ex(xs)).max() < FP32_ATOL
    c2 = ex.make_cache()
    ex(xs[:, :6], c2)
    c2.offset = 0                       # wrong position for the next token
    wrong = ex(xs[:, 6:7], c2)
    assert np.abs(wrong - inc[:, 6:7]).max() > 1e-4


def test_cached_latent_is_post_layernorm():
    """The latent cache must hold kv_a_layernorm(c_KV), not the raw compressed_kv."""
    w, base, ex, fu = _mk(seed=20)
    x = _inputs(21, 1, 5)
    c = ex.make_cache()
    ex(x, c)
    raw = (x @ w.w_kv_a.T)[..., :512]
    normed = rms_norm(raw, w.kv_a_norm_w)
    assert np.abs(c.c_kv - normed).max() < 1e-6
    assert np.abs(c.c_kv - raw).max() > 1e-3


def test_negative_control_prenorm_cache_breaks_equivalence():
    """Caching c_KV BEFORE kv_a_layernorm is wrong (RMSNorm rescales each token)."""
    w, base, ex, fu = _mk(seed=22)
    x = _inputs(23, 1, 9)
    yb = base(x)
    raw = (x @ w.w_kv_a.T)[..., :512]
    k_rope = ex.make_cache()
    ex(x, k_rope)
    q_nope, q_pe, _, _ = _project_q_kv(w, x, 0)
    q_abs = np.einsum("bhld,hdr->bhlr", q_nope, w.w_uk)
    s = (np.einsum("bhlr,btr->bhlt", q_abs, raw) + np.einsum("bhlr,btr->bhlt", q_pe, k_rope.k_rope)) * w.scale
    m = np.arange(9)[None, :] <= np.arange(9)[:, None]
    a = softmax(np.where(m[None, None], s, -np.inf))
    o = np.einsum("bhlt,btr->bhlr", a, raw)
    v = np.einsum("bhlr,hvr->bhlv", o, w.w_uv).transpose(0, 2, 1, 3).reshape(1, 9, -1)
    err = float(np.abs(yb - v @ w.w_o.T).max())
    RESULTS["negative_control_prenorm_cache_max_abs_err"] = err
    assert err > 1e-2, err


# --------------------------------------------------------------------------------------
# FP16 cache drift
# --------------------------------------------------------------------------------------
def test_fp16_cache_drift():
    w, base, ex, fu = _mk(seed=24)
    xs = _inputs(25, 1, 16 + 32)
    ref, _ = _incremental(base, xs, 16)
    yb16, cb16 = _incremental(base, xs, 16, base.make_cache(np.float32, np.float16))
    ye16, ce16 = _incremental(ex, xs, 16, ex.make_cache(np.float32, np.float16))
    yf16, cf16 = _incremental(fu, xs, 16, fu.make_cache(np.float32, np.float16))
    RESULTS["fp16_cache_drift_decompressed_vs_fp32_ref"] = compare(ref, yb16)
    RESULTS["fp16_cache_drift_absorbed_explicit_vs_fp32_ref"] = compare(ref, ye16)
    RESULTS["fp16_cache_drift_absorbed_fused_vs_fp32_ref"] = compare(ref, yf16)
    RESULTS["fp16_cache_absorbed_explicit_vs_fp16_decompressed"] = compare(yb16, ye16)
    RESULTS["fp16_cache_absorbed_fused_vs_fp16_decompressed"] = compare(yb16, yf16)
    RESULTS["fp16_cache_bytes"] = dict(decompressed=cb16.nbytes(), latent=ce16.nbytes(),
                                      ratio=cb16.nbytes() / ce16.nbytes())
    assert cb16.keys.dtype == np.float16 and ce16.c_kv.dtype == np.float16
    assert cb16.nbytes() == 48 * 5120 * 2 and ce16.nbytes() == 48 * 576 * 2
    for k in ("fp16_cache_drift_absorbed_explicit_vs_fp32_ref",
              "fp16_cache_drift_absorbed_fused_vs_fp32_ref",
              "fp16_cache_drift_decompressed_vs_fp32_ref"):
        m = RESULTS[k]
        assert m["rel_l2_err"] < 1e-2, (k, m)
        assert m["logit_kl_proxy_max"] < 0.035, (k, m)
        assert m["top1_agreement_proxy"] >= 0.88, (k, m)


def test_fp16_everything_drift():
    """Full FP16 arithmetic (weights, activations, cache), as MLX would run it in FP16."""
    w32 = MLAWeights.random(seed=26)
    xs32 = _inputs(27, 1, 16 + 32)
    ref, _ = _incremental(DecompressedMLAAttention(w32), xs32, 16)
    w16 = w32.astype(np.float16)
    xs16 = xs32.astype(np.float16)
    out = {}
    for name, attn in (("decompressed", DecompressedMLAAttention(w16)),
                       ("absorbed_explicit", AbsorbedLatentMLAAttention(w16, "explicit")),
                       ("absorbed_fused", AbsorbedLatentMLAAttention(w16, "fused"))):
        y, _ = _incremental(attn, xs16, 16, attn.make_cache(np.float16, np.float16))
        assert np.all(np.isfinite(y))
        out[name] = y
        RESULTS[f"fp16_all_{name}_vs_fp32_ref"] = compare(ref, y)
    RESULTS["fp16_all_absorbed_explicit_vs_fp16_decompressed"] = compare(out["decompressed"], out["absorbed_explicit"])
    RESULTS["fp16_all_absorbed_fused_vs_fp16_decompressed"] = compare(out["decompressed"], out["absorbed_fused"])
    for k in ("fp16_all_absorbed_explicit_vs_fp16_decompressed", "fp16_all_absorbed_fused_vs_fp16_decompressed"):
        m = RESULTS[k]
        assert m["rel_l2_err"] < 1e-2 and m["logit_kl_proxy_max"] < 0.035, (k, m)


# --------------------------------------------------------------------------------------
# Bytes / accounting
# --------------------------------------------------------------------------------------
def test_kv_cache_byte_ratio_exact():
    assert kv_elems_per_layer_token(False) == 5120
    assert kv_elems_per_layer_token(True) == 576
    ratio = 5120 / 576
    assert ratio == 80 / 9
    RESULTS["kv_ratio"] = ratio
    w, base, ex, fu = _mk(seed=28)
    x = _inputs(29, 1, 64)
    cb, ce = base.make_cache(store_dtype=np.float16), ex.make_cache(store_dtype=np.float16)
    base(x, cb)
    ex(x, ce)
    assert cb.nbytes() == 64 * 5120 * 2 == 655_360
    assert ce.nbytes() == 64 * 576 * 2 == 73_728
    assert cb.nbytes() / ce.nbytes() == ratio
    assert 27 * cb.nbytes() // 64 == 276_480 and 27 * ce.nbytes() // 64 == 31_104


def test_accounting_2k_4k_matches_bounds():
    a2, a4 = accounting(2048), accounting(4096)
    exp = {
        2048: dict(kv_bytes_decompressed=566_231_040, kv_bytes_latent=63_700_992,
                   kv_bytes_saved=502_530_048, bytes_per_token_baseline=1_945_356_544,
                   bytes_per_token_absorbed=1_442_826_496),
        4096: dict(kv_bytes_decompressed=1_132_462_080, kv_bytes_latent=127_401_984,
                   kv_bytes_saved=1_005_060_096, bytes_per_token_baseline=2_511_587_584,
                   bytes_per_token_absorbed=1_506_527_488),
    }
    for a in (a2, a4):
        for k, v in exp[a["context"]].items():
            assert a[k] == v, (a["context"], k, a[k], v)
        assert a["kv_bytes_per_context_token_decompressed"] == 276_480
        assert a["kv_bytes_per_context_token_latent"] == 31_104
    assert round(a2["decode_speedup_cap_pct"], 4) == 34.8296
    assert round(a4["decode_speedup_cap_pct"], 4) == 66.7137
    assert round(a2["kv_share_baseline_pct"], 4) == 29.1068
    assert round(a4["kv_share_baseline_pct"], 4) == 45.0895
    assert round(a2["kv_share_absorbed_of_new_pct"], 4) == 4.4150
    assert round(a4["kv_share_absorbed_of_new_pct"], 4) == 8.4567
    assert round(a4["kv_bytes_latent"] / 1e9, 4) == 0.1274
    assert round(a4["kv_bytes_decompressed"] / 1e9, 4) == 1.1325
    assert round(a4["bytes_per_token_absorbed"] / 1e9, 4) == 1.5065
    assert round(a4["bytes_per_token_baseline"] / 1e9, 4) == 2.5116
    f2, f4 = a2["flops"], a4["flops"]
    assert f2["absorbed_q_absorption"] == 56_623_104 and f4["absorbed_output_absorption"] == 56_623_104
    assert f2["absorbed_scores"] == 1_019_215_872 and f4["absorbed_scores"] == 2_038_431_744
    assert f2["absorbed_latent_weighted_sum"] == 905_969_664 and f4["absorbed_latent_weighted_sum"] == 1_811_939_328
    assert f2["absorbed_total"] == 2_038_431_744 and f4["absorbed_total"] == 3_963_617_280
    assert f2["absorbed_kv_loop"] == 1_925_185_536 and f4["absorbed_kv_loop"] == 3_850_371_072
    assert f2["decompressed_scores"] + f2["decompressed_weighted_sum"] == 566_231_040
    assert f4["decompressed_scores"] + f4["decompressed_weighted_sum"] == 1_132_462_080
    for a in (a2, a4):
        ai = a["arithmetic_intensity"]
        assert round(ai["absorbed_kv_loop"], 4) == 30.2222
        assert ai["absorbed_kv_loop"] < M1_FP32_RIDGE < M1_FP16_RIDGE
        assert ai["absorbed_incl_absorption_kv_bytes_only"] < M1_FP32_RIDGE
        assert a["roofline_ms"]["absorbed_fp32_compute_lb"] < a["roofline_ms"]["latent_kv_memory_lb"]
        assert a["hardware_timings"] == "PENDING_M1"
    assert round(a2["arithmetic_intensity"]["absorbed_incl_absorption_kv_bytes_only"], 4) == 32.0
    assert round(a4["arithmetic_intensity"]["absorbed_incl_absorption_kv_bytes_only"], 4) == 31.1111
    assert round(a2["arithmetic_intensity"]["absorbed_incl_absorption_and_kvb_weights"], 4) == 21.3333
    assert round(a4["arithmetic_intensity"]["absorbed_incl_absorption_and_kvb_weights"], 4) == 24.8889
    assert round(a2["roofline_ms"]["absorbed_fp32_compute_lb"], 5) == 0.78401
    assert round(a4["roofline_ms"]["latent_kv_memory_lb"], 5) == 1.86670
    RESULTS["accounting_2k"] = a2
    RESULTS["accounting_4k"] = a4


def test_smaller_dims_equivalence_fp32():
    """Same algebra at a smaller MLA shape (guards against dim-specific accidents)."""
    w, base, ex, fu = _mk(seed=30, hidden_size=256, num_heads=4, kv_lora_rank=64,
                          qk_nope_head_dim=32, qk_rope_head_dim=16, v_head_dim=32)
    xs = _inputs(31, 3, 20, hidden=256)
    yb, cb = _incremental(base, xs, 7)
    ye, ce = _incremental(ex, xs, 7)
    yf, cf = _incremental(fu, xs, 7)
    _check("small_dims_incremental_explicit", yb, ye)
    _check("small_dims_incremental_fused", yb, yf)
    assert cb.elems_per_token_per_layer() == 4 * (48 + 32) and ce.elems_per_token_per_layer() == 80


# --------------------------------------------------------------------------------------
# Runner
# --------------------------------------------------------------------------------------
def _run_all():
    tests = [(n, f) for n, f in globals().items() if n.startswith("test_") and callable(f)]
    tests.sort(key=lambda kv: kv[1].__code__.co_firstlineno)
    passed = failed = 0
    for name, fn in tests:
        try:
            fn()
            passed += 1
            print(f"PASS  {name}")
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"FAIL  {name}: {type(e).__name__}: {e}")
    print("\n=== Measured metrics ===")
    print(json.dumps(RESULTS, indent=2, default=float))
    print(f"\n{passed} passed, {failed} failed, {passed + failed} total")
    return failed == 0


if __name__ == "__main__":
    sys.exit(0 if _run_all() else 1)
