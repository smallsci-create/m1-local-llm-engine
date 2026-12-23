#!/usr/bin/env python3
"""CPU test suite for Candidate #8 Dynamic Layer Skipping.

Run:  python3 test_dynamic_layer_skip.py        (built-in runner, no pytest needed)
  or: python3 -m pytest -q test_dynamic_layer_skip.py   (if pytest is installed)

Writes test_results.json next to this file (measured CPU surrogate metrics + exact byte
accounting). No M1 timing is produced; hardware fields are PENDING_M1.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
import traceback

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import dynamic_layer_skip as dls  # noqa: E402

RESULTS: dict = {"hardware_timings": "PENDING_M1"}
N_SEQ = 6
PROMPT = 48
DECODE = 64

_SIM_CACHE: dict = {}


def sim(n_layers, gate, mode, **kw):
    key = (n_layers, gate, mode, tuple(sorted(kw.items())))
    if key not in _SIM_CACHE:
        _SIM_CACHE[key] = dls.run_simulation(n_layers, gate, mode, moe=(n_layers == 27),
                                             n_seq=N_SEQ, prompt_len=PROMPT, decode_len=DECODE, **kw)
    return _SIM_CACHE[key]


# ----------------------------------------------------------------------------------
def test_byte_model_reproduces_bounds():
    exp = {
        ("DS_decomp", 2048): (1_945_356_544, 474_005_504, 0.24366, 0.3222),
        ("DS_decomp", 4096): (2_511_587_584, 620_806_144, 0.24718, 0.3283),
        ("Qwen", 2048): (4_559_663_360, 1_052_246_016, 0.23077, 0.3000),
        ("Qwen", 4096): (4_861_653_248, 1_127_743_488, 0.23197, 0.3020),
    }
    models = {"DS_decomp": dls.ds_model(False), "Qwen": dls.qwen_model()}
    out = {}
    for (name, ctx), (base, skipped, share, cap) in exp.items():
        r = dls.LayerSkipInstrumentation(models[name]).bounds_reproduction(ctx)
        assert r["baseline_bytes"] == base, (name, ctx, r["baseline_bytes"])
        assert r["skipped_bytes"] == skipped, (name, ctx, r["skipped_bytes"])
        assert abs(r["byte_share_saved"] - share) < 5e-5
        assert abs(r["decode_cap"] - cap) < 5e-5, (name, ctx, r["decode_cap"])
        out[f"{name}@{ctx}"] = {"baseline_bytes": r["baseline_bytes"], "skipped_bytes": r["skipped_bytes"],
                                "byte_share_saved": r["byte_share_saved"], "decode_cap_byte_bound": r["decode_cap"]}
    # per skipped DS MoE layer
    m = dls.ds_model(False)
    assert m.layer_weight_bytes[1] + 2048 * m.kv_bytes_per_ctx_token[1] == 67_715_072
    assert m.layer_weight_bytes[1] + 4096 * m.kv_bytes_per_ctx_token[1] == 88_686_592
    RESULTS["bounds_reproduction"] = out


def test_byte_model_latent_kv_and_composition_with_cand9():
    inst = dls.LayerSkipInstrumentation(dls.ds_model(True))
    out = {}
    # bounds.md A9.3: #9 + #8 bytes/token 1.099107 GB @2K, 1.146292 GB @4K; gains +76.99% / +119.11%
    exp = {2048: (1_442_826_496, 1_099_106_560, 0.769944), 4096: (1_506_527_488, 1_146_292_480, 1.191053)}
    decomp_base = {2048: 1_945_356_544, 4096: 2_511_587_584}
    for ctx, (lb, new, gain) in exp.items():
        r = inst.bounds_reproduction(ctx)
        assert r["baseline_bytes"] == lb
        assert r["bytes_per_token"] == new, (ctx, r["bytes_per_token"])
        g = decomp_base[ctx] / new - 1
        assert abs(g - gain) < 1e-5
        out[f"DS_latent@{ctx}"] = {"latent_baseline_bytes": lb, "latent_plus_skip_bytes": new,
                                   "cap_vs_latent_baseline": r["decode_cap"],
                                   "gain_vs_decompressed_baseline": g}
    RESULTS["cand9_composition"] = out


def test_kv_mode_byte_costs():
    """Lightweight KV write costs extra bytes on skipped layers; stale copy costs none."""
    out = {}
    for name, mk in (("DS_decomp", lambda: dls.ds_model(False)), ("DS_latent", lambda: dls.ds_model(True)),
                     ("Qwen", dls.qwen_model)):
        m = mk()
        inst = dls.LayerSkipInstrumentation(m)
        skipped = list(range(1, 1 + m.n_skip_target))
        pat = inst.static_pattern(m.n_layers, skipped)
        for ctx in (2048, 4096):
            rows = {mode: inst.account(ctx, pat, mode) for mode in dls.KV_MODES}
            assert rows["kv_lightweight_proj"]["bytes_per_token"] > rows["kv_omit"]["bytes_per_token"]
            # static pattern skips the layer for every token: stale copy then reads no KV either
            assert rows["kv_stale_copy"]["bytes_per_token"] >= rows["kv_omit"]["bytes_per_token"]
            assert abs(rows["kv_stale_copy"]["bytes_per_token"] - rows["kv_lightweight_proj"]["bytes_per_token"]
                       + sum(m.kv_write_weight_bytes[l] for l in skipped)) < 1e-6
            out[f"{name}@{ctx}"] = {mode: {"bytes_per_token": r["bytes_per_token"],
                                           "byte_share_saved": r["byte_share_saved"],
                                           "decode_cap_byte_bound": r["decode_cap"]}
                                    for mode, r in rows.items()}
            out[f"{name}@{ctx}"]["kv_write_weight_bytes_per_skipped_layer"] = m.kv_write_weight_bytes[1]
    RESULTS["kv_mode_static_bytes"] = out


def test_dynamic_pattern_byte_accounting():
    """Use measured per-layer skip frequencies from the surrogate decode as the skip pattern."""
    out = {}
    for n_layers, name, mk in ((27, "DS_decomp", lambda: dls.ds_model(False)),
                               (27, "DS_latent", lambda: dls.ds_model(True)),
                               (36, "Qwen", dls.qwen_model)):
        r = sim(n_layers, "cosine", "kv_omit")
        inst = dls.LayerSkipInstrumentation(mk())
        for ctx in (2048, 4096):
            rows = {mode: inst.account(ctx, r["per_layer_skip_rate"], mode) for mode in dls.KV_MODES}
            out[f"{name}@{ctx}"] = {"measured_surrogate_skip_rate": r["skip_rate"],
                                    **{mode: {"bytes_per_token": x["bytes_per_token"],
                                              "byte_share_saved": x["byte_share_saved"],
                                              "decode_cap_byte_bound": x["decode_cap"]}
                                       for mode, x in rows.items()}}
            # dynamic omit saves at least the static-equivalent weights share; sanity: positive
            assert rows["kv_omit"]["bytes_saved"] > 0
    RESULTS["kv_mode_dynamic_bytes"] = out


def test_gate_calibration_hits_target_skip_rate():
    out = {}
    for n_layers in (27, 36):
        for gate in ("cosine", "residual_norm"):
            for mode in dls.KV_MODES:
                r = sim(n_layers, gate, mode)
                assert abs(r["skip_rate"] - 0.25) <= 0.03, (n_layers, gate, mode, r["skip_rate"])
                out[f"L{n_layers}|{gate}|{mode}"] = {
                    "skip_rate": r["skip_rate"],
                    "mean_skipped_layers_per_token": r["mean_skipped_layers_per_token"],
                    "per_layer_skip_rate": [round(x, 4) for x in r["per_layer_skip_rate"]],
                }
    RESULTS["skip_rates"] = out


def test_protected_layers_never_skipped():
    for n_layers in (27, 36):
        for gate in ("cosine", "residual_norm"):
            r = sim(n_layers, gate, "kv_omit")
            pl = r["per_layer_skip_rate"]
            assert pl[0] == 0.0 and pl[-1] == 0.0
            assert r["protected_skipped"] == 0
    # even with an extreme threshold that would skip everything, protection holds
    for gate, thr in (("cosine", -1.0), ("residual_norm", 1e9)):
        cfg = dls.GateConfig(n_layers=27, gate=gate, calib_tokens=0, fixed_threshold=thr, protect_last=2)
        g = dls.DynamicLayerSkipGate(cfg)
        g.ema_cos[:] = 0.99
        g.ema_delta[:] = 0.1
        decided = [l for l in range(27) if g.decide(l, 0.99 if gate == "cosine" else 0.1, 0)]
        assert 0 not in decided and 25 not in decided and 26 not in decided
        assert len(decided) == 24


def test_controller_tracks_changed_target():
    out = {}
    for tgt in (0.10, 0.15, 0.25):
        r = sim(27, "cosine", "kv_omit", target=tgt)
        assert abs(r["skip_rate"] - tgt) <= 0.03, (tgt, r["skip_rate"])
        out[str(tgt)] = r["skip_rate"]
    RESULTS["controller_target_tracking_L27_cosine"] = out


def test_kv_omit_outputs_finite_and_slot_accounting():
    spec = dls.StackSpec(n_layers=27, seed=8, moe=True)
    corpus = dls.make_corpus(spec.vocab, 1, PROMPT + DECODE + 1)[0]
    res = {}
    for mode in dls.KV_MODES:
        gate = dls.DynamicLayerSkipGate(dls.GateConfig(n_layers=27, gate="cosine", calib_tokens=PROMPT))
        rt = dls.LayerSkipRuntime(dls.NumpyDecoderStack(spec), gate, mode)
        rt.prefill(corpus[:PROMPT])
        for i in range(DECODE):
            lg, h, _ = rt.forward_token(int(corpus[PROMPT + i]), decode=True)
            assert np.all(np.isfinite(lg)) and np.all(np.isfinite(h))
        lens = rt.cache_lengths()
        skips = rt.decode_skip_counts
        for l in range(27):
            if mode == "kv_omit":
                assert lens[l] == PROMPT + DECODE - skips[l], (mode, l, lens[l], skips[l])
            else:
                assert lens[l] == PROMPT + DECODE, (mode, l, lens[l])
            c = rt.caches[l]
            assert c.positions == sorted(c.positions)
            assert len(set(c.positions)) == len(c.positions)
        assert skips[0] == 0 and skips[-1] == 0
        res[mode] = {"cache_lengths": lens, "decode_skips_per_layer": skips.tolist()}
    assert sum(res["kv_omit"]["decode_skips_per_layer"]) > 0
    RESULTS["slot_accounting"] = {m: {"total_slots": int(sum(v["cache_lengths"])),
                                      "total_decode_skips": int(sum(v["decode_skips_per_layer"]))}
                                  for m, v in res.items()}


def test_full_stack_equals_baseline_when_nothing_skipped():
    """With the gate disabled (threshold impossible), every mode reproduces the baseline exactly."""
    spec = dls.StackSpec(n_layers=12, seed=3)
    corpus = dls.make_corpus(spec.vocab, 1, 40)[0]
    ref = dls.LayerSkipRuntime(dls.NumpyDecoderStack(spec), None)
    ref.prefill(corpus[:20])
    ref_logits = [ref.forward_token(int(t), decode=True)[0] for t in corpus[20:39]]
    for mode in dls.KV_MODES:
        gate = dls.DynamicLayerSkipGate(dls.GateConfig(n_layers=12, calib_tokens=10**6))  # always calibrating
        rt = dls.LayerSkipRuntime(dls.NumpyDecoderStack(spec), gate, mode)
        rt.prefill(corpus[:20])
        for j, t in enumerate(corpus[20:39]):
            lg = rt.forward_token(int(t), decode=True)[0]
            assert np.array_equal(lg, ref_logits[j])


def test_kv_modes_quality_comparison():
    out = {}
    for n_layers in (27, 36):
        for gate in ("cosine", "residual_norm"):
            for mode in dls.KV_MODES:
                r = sim(n_layers, gate, mode)
                assert not r["nan_found"]
                q = r["quality"]
                for k in ("D_KL", "top1_agreement", "cosine_final_hidden", "rel_l2_drift", "dPPL"):
                    assert math.isfinite(q[k])
                out[f"L{n_layers}|{gate}|{mode}"] = {**{k: q[k] for k in q},
                                                     "skip_rate": r["skip_rate"],
                                                     "surrogate_kill_check": r["kill_check_surrogate"]}
    RESULTS["quality_surrogate_target25"] = out


def test_quality_vs_skip_rate_sweep():
    out = {}
    for n_layers in (27, 36):
        for tgt in (0.05, 0.10, 0.15, 0.25):
            r = sim(n_layers, "cosine", "kv_omit", target=tgt)
            q = r["quality"]
            out[f"L{n_layers}|target{tgt}"] = {"skip_rate": r["skip_rate"], "D_KL": q["D_KL"],
                                               "top1_agreement": q["top1_agreement"], "dPPL": q["dPPL"],
                                               "cosine_final_hidden": q["cosine_final_hidden"]}
    RESULTS["quality_sweep_surrogate_cosine_kv_omit"] = out


def test_needle_long_range_dependency():
    """Needle probe. A distinctive needle token sits at position 10. All later positions are read out
    through the final hidden state. Needle influence = mean L2 change of those later hidden states
    when the needle is replaced by a neutral token.

    Case A (prompt needle): the needle is inside the prompt, which is prefilled by the full stack, and
      decode tokens skip layers 12..18. Every prompt position is stored in every layer, so no KV mode
      can lose it.
    Case B (decode-time needle): the whole sequence is processed token by token with skipping enabled
      (as for tokens generated earlier in the same response), and the needle token itself skips layers.
      Here kv_omit drops the needle's KV entry in the skipped layers and kv_stale_copy replaces it.
    """
    spec = dls.StackSpec(n_layers=27, seed=8, moe=True)
    out = {}
    for label, needle_layers in (("skip7_layers_12_18", list(range(12, 19))),
                                 ("skip_all_25_eligible", list(range(1, 26)))):
        rng = np.random.default_rng(5)
        res = {k: [] for k in ("baseline",) + dls.KV_MODES}
        drift = {k: [] for k in dls.KV_MODES}
        for s in range(12):
            seq = rng.integers(20, spec.vocab, 96)
            npos = 10
            seq[npos] = 11
            alt = seq.copy()
            alt[npos] = 300

            def run(sq, mode, skip_needle):
                rt = dls.LayerSkipRuntime(dls.NumpyDecoderStack(spec), None, mode or "kv_omit")
                hs = []
                for p, t in enumerate(sq):
                    fs = needle_layers if (skip_needle and p == npos) else None
                    _, h, _ = rt.forward_token(int(t), decode=True, force_skip=fs)
                    hs.append(h)
                return np.array(hs[npos + 1:])

            b1, b0 = run(seq, None, False), run(alt, None, False)
            res["baseline"].append(np.mean(np.linalg.norm(b1 - b0, axis=-1)))
            for m in dls.KV_MODES:
                h1, h0 = run(seq, m, True), run(alt, m, True)
                res[m].append(np.mean(np.linalg.norm(h1 - h0, axis=-1)))
                drift[m].append(np.mean(np.linalg.norm(h1 - b1, axis=-1) / (np.linalg.norm(b1, axis=-1) + 1e-12)))
        means = {k: float(np.mean(v)) for k, v in res.items()}
        out[label] = {
            "needle_layers_skipped_at_needle_token": needle_layers,
            "needle_influence_mean_l2": means,
            "needle_influence_relative_to_baseline": {k: means[k] / means["baseline"] for k in means},
            "rel_l2_drift_vs_baseline_after_needle": {k: float(np.mean(v)) for k, v in drift.items()},
        }
        rel = out[label]["needle_influence_relative_to_baseline"]
        assert rel["kv_lightweight_proj"] > rel["kv_omit"]
        assert rel["kv_lightweight_proj"] > rel["kv_stale_copy"]
    rng = np.random.default_rng(99)
    infl = {k: [] for k in ("baseline",) + dls.KV_MODES}
    P, Dn, npos = 64, 32, 6
    for s in range(8):
        seq = rng.integers(20, spec.vocab, P + Dn)
        seq[npos] = 11
        alt = seq.copy()
        alt[npos] = 300

        def runp(sq, mode):
            rt = dls.LayerSkipRuntime(dls.NumpyDecoderStack(spec), None, mode or "kv_omit")
            rt.prefill(sq[:P])
            hs = []
            for i in range(Dn):
                _, h, _ = rt.forward_token(int(sq[P + i]), decode=True,
                                           force_skip=None if mode is None else list(range(12, 19)))
                hs.append(h)
            return np.array(hs)
        b1, b0 = runp(seq, None), runp(alt, None)
        infl["baseline"].append(np.mean(np.linalg.norm(b1 - b0, axis=-1)))
        for m in dls.KV_MODES:
            h1, h0 = runp(seq, m), runp(alt, m)
            infl[m].append(np.mean(np.linalg.norm(h1 - h0, axis=-1)))
    means = {k: float(np.mean(v)) for k, v in infl.items()}
    out["prompt_needle_decode_only_skip"] = {
        "needle_influence_mean_l2": means,
        "needle_influence_relative_to_baseline": {k: means[k] / means["baseline"] for k in means}}
    out["note"] = ("surrogate random-weight stack; measures retention of earlier-token information, "
                   "not a real-model needle test")
    RESULTS["needle_probe"] = out


def test_residual_profile_shape():
    out = {}
    for L, moe in ((27, True), (36, False)):
        p = dls.measure_residual_profile(L, moe, prompt_len=PROMPT, decode_len=DECODE)
        dd = np.array(p["rel_residual_delta"])
        mid = dd[L // 3: 2 * L // 3].mean()
        assert dd[0] > mid and dd[-1] >= mid * 0.9
        out[f"L{L}"] = {k: [round(x, 4) for x in v] for k, v in p.items()}
    RESULTS["surrogate_residual_profile"] = out


def main() -> int:
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    # keep definition order
    tests = [(n, f) for n, f in globals().items() if n.startswith("test_") and callable(f)]
    passed = failed = 0
    log = []
    t0 = time.time()
    for name, fn in tests:
        t = time.time()
        try:
            fn()
            passed += 1
            line = f"PASS {name} ({time.time() - t:.1f}s)"
        except Exception:
            failed += 1
            line = f"FAIL {name}\n{traceback.format_exc()}"
        print(line, flush=True)
        log.append(line)
    print(f"\n{passed} passed, {failed} failed, {len(tests)} total, {time.time() - t0:.1f}s")
    RESULTS["summary"] = {"passed": passed, "failed": failed, "total": len(tests)}
    with open(os.path.join(HERE, "test_results.json"), "w") as fh:
        json.dump(RESULTS, fh, indent=2)
    with open(os.path.join(HERE, "test_output.txt"), "w") as fh:
        fh.write("\n".join(log) + f"\n\n{passed} passed, {failed} failed, {len(tests)} total\n")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
