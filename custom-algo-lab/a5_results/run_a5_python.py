#!/usr/bin/env python3
"""AL-4 Adversarial Evaluator - Cycle 1 CPU-side A5 Sealed Held-Out Verification."""
from __future__ import annotations
import json, math, os, sys, time
from pathlib import Path
from typing import Any, Dict, List
import numpy as np

LAB = Path("/workspace/custom-algo-lab")
HELDOUT = LAB / "heldout"
OUT_DIR = LAB / "a5_results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(LAB / "structure" / "cand09_absorbed_mla"))
sys.path.insert(0, str(LAB / "structure" / "cand05_adaptive_topk_moe"))
sys.path.insert(0, str(LAB / "structure" / "cand08_dynamic_layer_skip"))
sys.path.insert(0, str(LAB / "composition"))

import absorbed_mla as mla
import adaptive_topk_moe as moe_mod
import dynamic_layer_skip as skip_mod
import composition_matrix as comp_mod

with open(HELDOUT / "heldout_shapes.json") as f:
    SHAPES = json.load(f)
with open(HELDOUT / "moe_routing_worstcase.json") as f:
    MOE_WC = json.load(f)
with open(HELDOUT / "kv_coherence_needle_probe.jsonl") as f:
    KV_PROBES = [json.loads(line) for line in f if line.strip()]
with open(HELDOUT / "heldout_prompts.jsonl") as f:
    HO_PROMPTS = [json.loads(line) for line in f if line.strip()]

RESULTS: Dict[str, Any] = {
    "meta": {
        "execution_env": "Linux CPU (x86_64), NumPy " + np.__version__,
        "provenance_label": "CPU_VERIFIED",
        "m1_hardware_status": "PENDING_M1",
    }
}

def eval_err(ref: np.ndarray, got: np.ndarray, atol: float = 1e-2, rtol: float = 1e-2) -> Dict[str, Any]:
    ref64 = np.asarray(ref, dtype=np.float64)
    got64 = np.asarray(got, dtype=np.float64)
    finite = bool(np.all(np.isfinite(ref64)) and np.all(np.isfinite(got64)))
    if not finite:
        return {"finite": False, "pass": False, "max_abs": float("inf"), "max_rel": float("inf"), "max_comb": float("inf")}
    diff = np.abs(ref64 - got64)
    max_abs = float(np.max(diff))
    mask = np.abs(ref64) > 1e-3
    max_rel = float(np.max(diff[mask] / np.abs(ref64[mask]))) if np.any(mask) else 0.0
    max_comb = float(np.max(diff / (atol + rtol * np.abs(ref64))))
    return {"finite": True, "pass": bool(max_comb <= 1.0), "max_abs": max_abs, "max_rel": max_rel, "max_comb": max_comb}

def audit_c1_c2_bpw():
    c1_ge512, c1_lt512, c2_ge512, c2_lt512 = [], [], [], []
    for s in SHAPES["matrix_shapes"]:
        if not s["held_out"]:
            continue
        K, N = s["K"], s["N"]
        kp1 = ((K + 159) // 160) * 160
        bpw1 = (kp1 // 160) * 34 * 8.0 / K
        kp2 = ((K + 63) // 64) * 64
        bpw2 = (kp2 // 64) * 28 * 8.0 / K
        if K >= 512:
            c1_ge512.append((s["id"], K, bpw1))
            c2_ge512.append((s["id"], K, bpw2))
        else:
            c1_lt512.append((s["id"], K, bpw1))
            c2_lt512.append((s["id"], K, bpw2))
    max_c1_ge = max(c1_ge512, key=lambda x: x[2])
    max_c2_ge = max(c2_ge512, key=lambda x: x[2])
    in1 = 1.0 - 1.70 / 4.5
    in2 = 1.0 - 3.50 / 4.5
    sh1_ge = (in1 - (1.0 - max_c1_ge[2] / 4.5)) / in1 * 100.0
    sh2_ge = (in2 - (1.0 - max_c2_ge[2] / 4.5)) / in2 * 100.0
    RESULTS["c1_c2_bpw_audit"] = {
        "c1_ge512_count": len(c1_ge512),
        "c1_ge512_max_bpw": round(max_c1_ge[2], 4),
        "c1_ge512_worst_shape": max_c1_ge[0],
        "c1_ge512_worst_K": max_c1_ge[1],
        "c1_ge512_saving_shrinkage_pct": round(sh1_ge, 3),
        "c1_lt512_count": len(c1_lt512),
        "c1_lt512_max_bpw": round(max(c1_lt512, key=lambda x: x[2])[2], 4),
        "c2_ge512_count": len(c2_ge512),
        "c2_ge512_max_bpw": round(max_c2_ge[2], 4),
        "c2_ge512_worst_shape": max_c2_ge[0],
        "c2_ge512_worst_K": max_c2_ge[1],
        "c2_ge512_saving_shrinkage_pct": round(sh2_ge, 3),
        "c2_lt512_count": len(c2_lt512),
        "c2_lt512_max_bpw": round(max(c2_lt512, key=lambda x: x[2])[2], 4),
    }

def test_cand09() -> Dict[str, Any]:
    print("\n=== A5 TEST: CANDIDATE #9 (Absorbed Latent MLA) ===")
    rng = np.random.default_rng(20261223)
    def make_weights(hidden, H, dc, dn, dr, dv, dtype=np.float32, rope_mscale=1.0, softmax_mscale=1.0):
        s = 0.04
        return mla.MLAWeights(
            hidden_size=hidden, num_heads=H, kv_lora_rank=dc,
            qk_nope_head_dim=dn, qk_rope_head_dim=dr, v_head_dim=dv,
            w_q=(rng.standard_normal((H * (dn + dr), hidden)) * s).astype(dtype),
            w_kv_a=(rng.standard_normal((dc + dr, hidden)) * s).astype(dtype),
            kv_a_norm_w=(1.0 + 0.1 * rng.standard_normal(dc)).astype(dtype),
            w_kv_b=(rng.standard_normal((H * (dn + dv), dc)) * s).astype(dtype),
            w_o=(rng.standard_normal((hidden, H * dv)) * s).astype(dtype),
            rope_mscale=rope_mscale, softmax_mscale=softmax_mscale,
        )
    w_small = make_weights(128, 4, 48, 16, 16, 16, np.float32, 1.05, 1.1025)
    seq_lens = [item["seq_len"] for item in SHAPES["sequence_lengths"]]
    seq_pass, seq_fail = 0, 0
    worst_abs_exp, worst_abs_fus, worst_comb = 0.0, 0.0, 0.0
    seq_failures = []
    max_ctx = max(seq_lens)
    X_all = (rng.standard_normal((1, max_ctx + 8, 128)) * 0.5).astype(np.float32)
    dec_attn = mla.DecompressedMLAAttention(w_small)
    abs_exp = mla.AbsorbedLatentMLAAttention(w_small, output_mode="explicit")
    abs_fus = mla.AbsorbedLatentMLAAttention(w_small, output_mode="fused")
    c_dec, c_exp, c_fus = mla.DecompressedKVCache(), mla.LatentMLAKVCache(), mla.LatentMLAKVCache()
    cur = 0
    for sl in sorted(seq_lens):
        if sl > cur:
            chunk = X_all[:, cur:sl, :]
            dec_attn(chunk, c_dec)
            abs_exp(chunk, c_exp)
            abs_fus(chunk, c_fus)
            cur = sl
        for M in (1, 2, 4, 8):
            cd = mla.DecompressedKVCache(np.float32); cd.keys = c_dec.keys.copy(); cd.values = c_dec.values.copy(); cd.offset = c_dec.offset
            ce = mla.LatentMLAKVCache(np.float32); ce.c_kv = c_exp.c_kv.copy(); ce.k_rope = c_exp.k_rope.copy(); ce.offset = c_exp.offset
            cf = mla.LatentMLAKVCache(np.float32); cf.c_kv = c_fus.c_kv.copy(); cf.k_rope = c_fus.k_rope.copy(); cf.offset = c_fus.offset
            xq = X_all[:, sl:sl + M, :]
            y_ref = dec_attn(xq, cd)
            y_exp = abs_exp(xq, ce)
            y_fus = abs_fus(xq, cf)
            e1 = eval_err(y_ref, y_exp)
            e2 = eval_err(y_ref, y_fus)
            worst_abs_exp = max(worst_abs_exp, e1["max_abs"])
            worst_abs_fus = max(worst_abs_fus, e2["max_abs"])
            worst_comb = max(worst_comb, e1["max_comb"], e2["max_comb"])
            if e1["pass"] and e2["pass"]:
                seq_pass += 1
            else:
                seq_fail += 1
                seq_failures.append({"seq_len": sl, "M": M, "e_exp": e1, "e_fus": e2})

    w_np2 = make_weights(131, 3, 53, 19, 18, 23, np.float32)
    X_np2 = (rng.standard_normal((1, 265, 131)) * 0.5).astype(np.float32)
    d_np2 = mla.DecompressedMLAAttention(w_np2)
    a_np2 = mla.AbsorbedLatentMLAAttention(w_np2, output_mode="fused")
    cd2, ca2 = mla.DecompressedKVCache(), mla.LatentMLAKVCache()
    d_np2(X_np2[:, :257, :], cd2)
    a_np2(X_np2[:, :257, :], ca2)
    e_np2 = eval_err(d_np2(X_np2[:, 257:265, :], cd2), a_np2(X_np2[:, 257:265, :], ca2))

    w_ds = make_weights(2048, 16, 512, 128, 64, 128, np.float16)
    c_kv_ds = (rng.standard_normal((1, 4097, 512)) * 0.3).astype(np.float16)
    k_pe_ds = (rng.standard_normal((1, 4097, 64)) * 0.3).astype(np.float16)
    k_nope_ds = np.einsum("btr,hdr->bhtd", c_kv_ds.astype(np.float32), w_ds.w_uk.astype(np.float32)).astype(np.float16)
    k_full_ds = np.concatenate([k_nope_ds, np.broadcast_to(k_pe_ds[:, None, :, :], (1, 16, 4097, 64))], axis=-1)
    v_full_ds = np.einsum("btr,hvr->bhtv", c_kv_ds.astype(np.float32), w_ds.w_uv.astype(np.float32)).astype(np.float16)

    ds_checks = {}
    dec_ds = mla.DecompressedMLAAttention(w_ds)
    abs_ds = mla.AbsorbedLatentMLAAttention(w_ds, output_mode="explicit")
    for sl in (2047, 2049, 4095, 4097):
        cd = mla.DecompressedKVCache(np.float16); cd.keys = k_full_ds[:, :, :sl, :].copy(); cd.values = v_full_ds[:, :, :sl, :].copy(); cd.offset = sl
        ca = mla.LatentMLAKVCache(np.float16); ca.c_kv = c_kv_ds[:, :sl, :].copy(); ca.k_rope = k_pe_ds[:, :sl, :].copy(); ca.offset = sl
        xq = (rng.standard_normal((1, 4, 2048)) * 0.3).astype(np.float16)
        ds_checks[f"DS_FP16_L{sl}_M4"] = eval_err(dec_ds(xq, cd), abs_ds(xq, ca))

    kvb_q4 = comp_mod.q4_affine(w_ds.w_kv_b.astype(np.float32), group=64).astype(np.float16)
    kvb_tern = comp_mod.ternary_absmean(w_ds.w_kv_b.astype(np.float32), group=160).astype(np.float16)
    w_ds_q4 = mla.MLAWeights(2048, 16, 512, 128, 64, 128, w_ds.w_q, w_ds.w_kv_a, w_ds.kv_a_norm_w, kvb_q4, w_ds.w_o)
    w_ds_t = mla.MLAWeights(2048, 16, 512, 128, 64, 128, w_ds.w_q, w_ds.w_kv_a, w_ds.kv_a_norm_w, kvb_tern, w_ds.w_o)
    abs_q4 = mla.AbsorbedLatentMLAAttention(w_ds_q4, output_mode="explicit")
    abs_t = mla.AbsorbedLatentMLAAttention(w_ds_t, output_mode="explicit")
    needle_q4_cos, needle_t_cos = [], []
    for ctx_len in (2048, 4096):
        for depth in (0.10, 0.25, 0.50, 0.75, 0.90):
            pos = int(ctx_len * depth)
            c_n = c_kv_ds[:, :ctx_len, :].copy()
            k_n = k_pe_ds[:, :ctx_len, :].copy()
            c_n[0, pos, :] = (rng.standard_normal(512) * 1.5).astype(np.float16)
            xq = (rng.standard_normal((1, 1, 2048)) * 0.3).astype(np.float16)
            def _mkc(cc, kk):
                o = mla.LatentMLAKVCache(np.float16); o.c_kv = cc.copy(); o.k_rope = kk.copy(); o.offset = cc.shape[1]; return o
            y_fp16 = abs_ds(xq, _mkc(c_n, k_n)).astype(np.float64).ravel()
            y_q4 = abs_q4(xq, _mkc(c_n, k_n)).astype(np.float64).ravel()
            y_t = abs_t(xq, _mkc(c_n, k_n)).astype(np.float64).ravel()
            needle_q4_cos.append(float(np.dot(y_fp16, y_q4) / (np.linalg.norm(y_fp16) * np.linalg.norm(y_q4) + 1e-12)))
            needle_t_cos.append(float(np.dot(y_fp16, y_t) / (np.linalg.norm(y_fp16) * np.linalg.norm(y_t) + 1e-12)))

    acc_2k, acc_4k = mla.accounting(2048), mla.accounting(4096)
    acc_2047, acc_4097, acc_65 = mla.accounting(2047), mla.accounting(4097), mla.accounting(65)
    shrink_4k_edge = (acc_4k["decode_speedup_cap_pct"] - acc_4097["decode_speedup_cap_pct"]) / acc_4k["decode_speedup_cap_pct"] * 100.0
    out = {
        "seq_x_M_tests": {"total": seq_pass + seq_fail, "pass": seq_pass, "fail": seq_fail,
                          "worst_abs_explicit": worst_abs_exp, "worst_abs_fused": worst_abs_fus,
                          "worst_comb": worst_comb, "failures": seq_failures},
        "non_pow2_dims_test": e_np2,
        "ds_full_fp16_edge_contexts": ds_checks,
        "needle_2k_4k_kvb_quant": {
            "kv_b_Q4_min_cosine": round(min(needle_q4_cos), 6),
            "kv_b_Q4_mean_cosine": round(float(np.mean(needle_q4_cos)), 6),
            "kv_b_ternary_min_cosine": round(min(needle_t_cos), 6),
            "kv_b_ternary_mean_cosine": round(float(np.mean(needle_t_cos)), 6),
        },
        "accounting": {
            "2048_cap_pct": round(acc_2k["decode_speedup_cap_pct"], 4),
            "4096_cap_pct": round(acc_4k["decode_speedup_cap_pct"], 4),
            "2047_cap_pct": round(acc_2047["decode_speedup_cap_pct"], 4),
            "4097_cap_pct": round(acc_4097["decode_speedup_cap_pct"], 4),
            "65_cap_pct": round(acc_65["decode_speedup_cap_pct"], 4),
            "4k_edge_shrinkage_pct": round(shrink_4k_edge, 4),
        },
    }
    print(f"  #9 seqxM: {seq_pass}/{seq_pass+seq_fail} PASS | worst_abs_exp={worst_abs_exp:.2e} | worst_abs_fus={worst_abs_fus:.2e}")
    print(f"  #9 non-pow2: pass={e_np2['pass']} abs={e_np2['max_abs']:.2e}")
    print("  #9 DS FP16 2K/4K edges: " + ", ".join(f"{k}:pass={v['pass']}(abs={v['max_abs']:.2e})" for k,v in ds_checks.items()))
    print(f"  #9 needle kv_b Q4 min_cos={out['needle_2k_4k_kvb_quant']['kv_b_Q4_min_cosine']} vs ternary min_cos={out['needle_2k_4k_kvb_quant']['kv_b_ternary_min_cosine']}")
    return out

def test_cand05() -> Dict[str, Any]:
    print("\n=== A5 TEST: CANDIDATE #5 (Adaptive Top-K MoE on 36 worst-case traces) ===")
    rng = np.random.default_rng(20261225)
    traces = MOE_WC["traces"]
    p_indist = moe_mod.make_router_probs("mixed", 2048, n_experts=64, seed=20261225)
    r_cal = moe_mod.AdaptiveTopKRouter(n_experts=64, k_max=6, k_min=1, p_thresh=0.8, mass_mode="topk", renorm="none")
    p_thresh_cal, k_cal = moe_mod.calibrate_threshold(r_cal, p_indist, target_k=3.0)
    indist_2k_cap = moe_mod.traffic_table(k_avg=3.0)["DS_2K_decompressed"]["incremental_cap"] * 100.0
    indist_4k_cap = moe_mod.traffic_table(k_avg=3.0)["DS_4K_decompressed"]["incremental_cap"] * 100.0
    indist_4k_lat_cap = moe_mod.traffic_table(k_avg=3.0)["DS_4K_latent_mla"]["incremental_cap"] * 100.0
    trace_summaries = []
    by_kind: Dict[str, List[Dict[str, Any]]] = {}
    sim_layer = moe_mod.MoELayerSim(hidden=256, inter=176, n_routed=64, n_shared=2, seed=42)
    proxy_head = moe_mod.LogitProxyHead(hidden=256, vocab=512, seed=42)
    x_sim = rng.standard_normal((512, 256)) * 0.5
    static_ds = moe_mod.StaticTopKRouter(n_experts=64, k=6)
    for tr in traces:
        E = tr["E"]
        routing = tr["routing"]
        k_static = len(routing[0])
        kind = tr["kind"]
        steps = len(routing)
        all_touched = len(set(e for step in routing for e in step))
        unions = {}
        for M in (2, 4, 8):
            u_sizes = []
            for i in range(0, steps - M + 1, M):
                u = set()
                for j in range(M):
                    u.update(routing[i + j])
                u_sizes.append(len(u))
            unions[f"M{M}_mean_union"] = round(float(np.mean(u_sizes)), 3)
            unions[f"M{M}_union_ratio_vs_k"] = round(float(np.mean(u_sizes)) / k_static, 3)
        probs = np.full((steps, E), 1e-4, dtype=np.float64)
        for t, active in enumerate(routing):
            if kind in ("saturation_100pct", "uniform_reference", "anti_lru_thrash", "disjoint_spec_union"):
                w = np.clip(1.0 + 0.05 * rng.standard_normal(k_static), 0.5, 1.5)
                for idx, e_id in enumerate(active):
                    probs[t, e_id] = 0.60 * w[idx] / np.sum(w)
            elif kind == "hotspot_collapse":
                w = np.array([10.0] + [1.0] * (k_static - 1), dtype=np.float64)
                for idx, e_id in enumerate(active):
                    probs[t, e_id] = 0.85 * w[idx] / np.sum(w)
            elif kind == "phase_shift_burst":
                if (t // 64) % 2 == 0:
                    w = np.array([10.0] + [1.0] * (k_static - 1), dtype=np.float64)
                    mass = 0.85
                else:
                    w = np.clip(1.0 + 0.05 * rng.standard_normal(k_static), 0.5, 1.5)
                    mass = 0.60
                for idx, e_id in enumerate(active):
                    probs[t, e_id] = mass * w[idx] / np.sum(w)
            else:
                for e_id in active:
                    probs[t, e_id] = 0.60 / k_static
            probs[t] /= np.sum(probs[t])
        r_tr = moe_mod.AdaptiveTopKRouter(n_experts=E, k_max=k_static, k_min=1, p_thresh=p_thresh_cal, mass_mode="topk", renorm="none")
        k_avg_fixed = r_tr.route_probs(probs).k_avg
        target_k = max(1.0, k_static / 2.0)
        ctrl = moe_mod.EMAThresholdController(target_k=target_k, p_init=p_thresh_cal, lr=0.02)
        ks_ema = []
        p_t = p_thresh_cal
        for t in range(steps):
            r_step = moe_mod.AdaptiveTopKRouter(n_experts=E, k_max=k_static, k_min=1, p_thresh=p_t, mass_mode="topk", renorm="none")
            kt = int(r_step.route_probs(probs[t:t+1]).k[0])
            ks_ema.append(kt)
            p_t = ctrl.update(kt)
        k_avg_ema = float(np.mean(ks_ema))
        ds_cap_4k_fixed = ds_shrink_4k_pct = ds_cap_4k_lat_fixed = ds_shrink_4k_lat_pct = ema_drift = None
        if E == 64 and k_static == 6:
            tt = moe_mod.traffic_table(k_avg=k_avg_fixed)
            ds_cap_4k_fixed = round(tt["DS_4K_decompressed"]["incremental_cap"] * 100.0, 3)
            ds_shrink_4k_pct = round((indist_4k_cap - ds_cap_4k_fixed) / indist_4k_cap * 100.0, 2)
            ds_cap_4k_lat_fixed = round(tt["DS_4K_latent_mla"]["incremental_cap"] * 100.0, 3)
            ds_shrink_4k_lat_pct = round((indist_4k_lat_cap - ds_cap_4k_lat_fixed) / indist_4k_lat_cap * 100.0, 2)
            if tr["id"] in ("MR-001", "MR-002", "MR-003", "MR-004", "MR-005", "MR-006"):
                r_ema_eval = moe_mod.AdaptiveTopKRouter(n_experts=64, k_max=6, k_min=1, p_thresh=p_t, mass_mode="topk", renorm="none")
                ev = moe_mod.evaluate_routing(sim_layer, x_sim, probs, r_ema_eval, p_t, proxy_head, static=static_ds)
                ema_drift = {k: (round(float(v), 5) if isinstance(v, (int, float, np.floating)) else v) for k, v in ev.items() if k != "k_hist"}
                ema_drift["final_p_thresh"] = round(p_t, 4)
        rec = {
            "id": tr["id"], "model": tr["model"], "E": E, "k_static": k_static, "kind": kind,
            "unique_experts_512": all_touched, "coverage_pct": round(100.0 * all_touched / E, 1),
            **unions, "k_avg_fixed_pthresh": round(k_avg_fixed, 3), "k_avg_ema_ctrl": round(k_avg_ema, 3),
            "ds_4k_cap_fixed_pct": ds_cap_4k_fixed, "ds_4k_shrinkage_pct": ds_shrink_4k_pct,
            "ds_4k_lat_cap_fixed_pct": ds_cap_4k_lat_fixed, "ds_4k_lat_shrinkage_pct": ds_shrink_4k_lat_pct,
            "ema_forced_drift": ema_drift,
        }
        trace_summaries.append(rec)
        by_kind.setdefault(kind, []).append(rec)
    ds_traces = [r for r in trace_summaries if r["id"] in ("MR-001", "MR-002", "MR-003", "MR-004", "MR-005", "MR-006")]
    worst_ds_trace = max(ds_traces, key=lambda r: r["ds_4k_shrinkage_pct"])
    out = {
        "calibrated_p_thresh": round(p_thresh_cal, 4), "indist_k_avg": round(k_cal, 3),
        "indist_ds_2k_cap_pct": round(indist_2k_cap, 3), "indist_ds_4k_cap_pct": round(indist_4k_cap, 3),
        "indist_ds_4k_latent_cap_pct": round(indist_4k_lat_cap, 3), "traces_tested": len(trace_summaries),
        "ds_v2_lite_traces": ds_traces, "worst_ds_shrinkage_pct": worst_ds_trace["ds_4k_shrinkage_pct"],
        "worst_ds_trace_id": worst_ds_trace["id"], "worst_ds_trace_kind": worst_ds_trace["kind"],
        "all_36_traces_by_kind_summary": {
            k: {
                "count": len(v),
                "mean_coverage_pct": round(float(np.mean([x["coverage_pct"] for x in v])), 1),
                "mean_M4_union_ratio": round(float(np.mean([x["M4_union_ratio_vs_k"] for x in v])), 3),
                "mean_M8_union_ratio": round(float(np.mean([x["M8_union_ratio_vs_k"] for x in v])), 3),
                "mean_k_fixed_ratio": round(float(np.mean([x["k_avg_fixed_pthresh"] / x["k_static"] for x in v])), 3),
            } for k, v in by_kind.items()
        },
    }
    print(f"  #5 calibrated p_thresh={p_thresh_cal:.4f} (in-dist K_avg={k_cal:.2f}, DS 4K cap={indist_4k_cap:.2f}%)")
    for r in ds_traces:
        print(f"    {r['id']} ({r['kind']:20s}): cov={r['coverage_pct']:5.1f}% M4_u={r['M4_mean_union']:4.1f} M8_u={r['M8_mean_union']:4.1f} | K_fix={r['k_avg_fixed_pthresh']:.2f} (4K_cap={r['ds_4k_cap_fixed_pct']}%, shrink={r['ds_4k_shrinkage_pct']}%) | EMA_drift={r['ema_forced_drift']}")
    return out

def test_cand08() -> Dict[str, Any]:
    print("\n=== A5 TEST: CANDIDATE #8 (Dynamic Layer Skip + 22 KV-Coherence Needle Probes) ===")
    m_ds_dec = skip_mod.ds_model(latent_kv=False)
    m_ds_lat = skip_mod.ds_model(latent_kv=True)
    skip_frac = np.zeros(27); skip_frac[10:17] = 1.0
    inst_dec = skip_mod.LayerSkipInstrumentation(m_ds_dec)
    inst_lat = skip_mod.LayerSkipInstrumentation(m_ds_lat)
    byte_audit = {}
    for mode in skip_mod.KV_MODES:
        a2d, a4d = inst_dec.account(2048, skip_frac, mode=mode), inst_dec.account(4096, skip_frac, mode=mode)
        a2l, a4l = inst_lat.account(2048, skip_frac, mode=mode), inst_lat.account(4096, skip_frac, mode=mode)
        byte_audit[mode] = {
            "DS_2K_dec_cap_pct": round(a2d["decode_cap"] * 100.0, 3), "DS_4K_dec_cap_pct": round(a4d["decode_cap"] * 100.0, 3),
            "DS_2K_lat_cap_pct": round(a2l["decode_cap"] * 100.0, 3), "DS_4K_lat_cap_pct": round(a4l["decode_cap"] * 100.0, 3),
        }
        print(f"  #8 bytes [{mode:20s}]: DS_dec 2K={a2d['decode_cap']*100:.2f}% 4K={a4d['decode_cap']*100:.2f}% | DS_lat 2K={a2l['decode_cap']*100:.2f}% 4K={a4l['decode_cap']*100:.2f}%")

    spec = skip_mod.StackSpec(n_layers=27, d=64, n_heads=4, ffn_mult=2, vocab=512, seed=20261223, moe=True)
    stack = skip_mod.NumpyDecoderStack(spec)
    def tokenize_probe(text: str, max_len: int) -> List[int]:
        words = text.split()
        if len(words) > max_len:
            idx = np.linspace(0, len(words) - 1, max_len, dtype=int)
            words = [words[i] for i in idx]
        return [16 + (sum(ord(c) * (i + 1) for i, c in enumerate(w)) % 496) for w in words]

    probe_results_by_mode: Dict[str, List[Dict[str, Any]]] = {m: [] for m in skip_mod.KV_MODES}
    for p_idx, probe in enumerate(KV_PROBES):
        pid = probe["id"]
        prefill_len = 160 if probe["target_context"] == "4K" else 96
        toks = tokenize_probe(probe["text"], prefill_len)
        df = probe.get("measured_depth_frac", probe.get("depth_frac", 0.5)); df = df[0] if isinstance(df, list) else float(df); n_pos = max(1, min(len(toks) - 2, int(round(df * len(toks)))))
        toks[n_pos] = 7
        decode_toks = [16 + ((p_idx * 31 + t * 17) % 496) for t in range(32)]
        decode_needle_step = 10
        decode_toks[decode_needle_step] = 11
        abs_dec_needle_pos = len(toks) + decode_needle_step
        rt_ref = skip_mod.LayerSkipRuntime(stack, gate=None, kv_mode="kv_omit")
        for tk in toks:
            rt_ref.forward_token(tk, decode=False)
        ref_out = [rt_ref.forward_token(tk, decode=True) for tk in decode_toks]
        ref_logits = np.stack([o[0] for o in ref_out])
        ref_hidden = np.stack([o[1] for o in ref_out])
        targets = np.array(decode_toks, dtype=np.int64)
        for mode in skip_mod.KV_MODES:
            cfg = skip_mod.GateConfig(n_layers=27, gate="cosine", target_skip_rate=7.0/27.0,
                                      protect_first=2, protect_last=2, calib_tokens=8)
            gate = skip_mod.DynamicLayerSkipGate(cfg)
            rt = skip_mod.LayerSkipRuntime(stack, gate=gate, kv_mode=mode)
            for tk in toks:
                rt.forward_token(tk, decode=False)
            cand_logits, cand_hidden, needle_skipped_layers = [], [], []
            for step, tk in enumerate(decode_toks):
                lg, hd, skipped = rt.forward_token(tk, decode=True)
                cand_logits.append(lg); cand_hidden.append(hd)
                if step == decode_needle_step:
                    needle_skipped_layers = list(skipped)
            cand_logits = np.stack(cand_logits); cand_hidden = np.stack(cand_hidden)
            prefill_present = decode_present = 0
            decode_k_cos, decode_v_cos, skipped_layer_k_cos, skipped_layer_v_cos = [], [], [], []
            for l in range(27):
                if n_pos in rt.caches[l].positions:
                    prefill_present += 1
                ref_idx = rt_ref.caches[l].positions.index(abs_dec_needle_pos)
                k_ref, v_ref = rt_ref.caches[l].k[ref_idx].ravel(), rt_ref.caches[l].v[ref_idx].ravel()
                if abs_dec_needle_pos in rt.caches[l].positions:
                    decode_present += 1
                    c_idx = rt.caches[l].positions.index(abs_dec_needle_pos)
                    k_got, v_got = rt.caches[l].k[c_idx].ravel(), rt.caches[l].v[c_idx].ravel()
                    kc = float(np.dot(k_ref, k_got) / (np.linalg.norm(k_ref) * np.linalg.norm(k_got) + 1e-12))
                    vc = float(np.dot(v_ref, v_got) / (np.linalg.norm(v_ref) * np.linalg.norm(v_got) + 1e-12))
                    decode_k_cos.append(kc); decode_v_cos.append(vc)
                    if l in needle_skipped_layers:
                        skipped_layer_k_cos.append(kc); skipped_layer_v_cos.append(vc)
            qm = skip_mod.quality_metrics(ref_logits, cand_logits, ref_hidden, cand_hidden, targets)
            actual_skip_rate = float(rt.decode_skip_counts.sum()) / (27.0 * len(decode_toks))
            probe_results_by_mode[mode].append({
                "id": pid, "context": probe["target_context"], "regime": probe["haystack_regime"],
                "depth": probe.get("depth_frac", df), "n_needles": probe["n_needles"],
                "actual_skip_rate": round(actual_skip_rate, 4),
                "prefill_needle_kv_layers_present": prefill_present,
                "decode_needle_kv_layers_present": decode_present,
                "decode_needle_skipped_layers_count": len(needle_skipped_layers),
                "decode_needle_k_cos_mean": round(float(np.mean(decode_k_cos)), 5) if decode_k_cos else 0.0,
                "decode_needle_v_cos_mean": round(float(np.mean(decode_v_cos)), 5) if decode_v_cos else 0.0,
                "skipped_layers_k_cos_mean": round(float(np.mean(skipped_layer_k_cos)), 5) if skipped_layer_k_cos else None,
                "skipped_layers_v_cos_mean": round(float(np.mean(skipped_layer_v_cos)), 5) if skipped_layer_v_cos else None,
                "logit_cosine": round(float(qm["cosine_final_hidden"]), 5), "D_KL": round(float(qm["D_KL"]), 5),
                "top1_agree": round(float(qm["top1_agreement"]), 4),
            })

    full_ctx_check = {}
    for ctx_len, pid in ((2048, "KVP-2K-D50-TECH"), (4096, "KVP-4K-D50-BOIL")):
        spec_f = skip_mod.StackSpec(n_layers=27, d=32, n_heads=2, ffn_mult=2, vocab=256, seed=99, moe=True)
        st_f = skip_mod.NumpyDecoderStack(spec_f)
        rng_f = np.random.default_rng(99)
        base_ks = [rng_f.standard_normal((ctx_len, 32)).astype(np.float64) * 0.2 for _ in range(27)]
        base_vs = [rng_f.standard_normal((ctx_len, 32)).astype(np.float64) * 0.2 for _ in range(27)]
        for mode in ("kv_omit", "kv_lightweight_proj"):
            rt = skip_mod.LayerSkipRuntime(st_f, gate=None, kv_mode=mode)
            for l in range(27):
                rt.caches[l].positions = list(range(ctx_len))
                rt.caches[l].k = [base_ks[l][i] for i in range(ctx_len)]
                rt.caches[l].v = [base_vs[l][i] for i in range(ctx_len)]
            rt.pos = ctx_len
            for t in range(4):
                rt.forward_token(10 + t, decode=True, force_skip=list(range(10, 17)))
            lens_skipped = [len(rt.caches[l].positions) for l in range(10, 17)]
            lens_active = [len(rt.caches[l].positions) for l in [0, 1, 25, 26]]
            full_ctx_check[f"{pid}_{mode}"] = {
                "ctx_len": ctx_len, "expected_final_len": ctx_len + 4,
                "skipped_layers_kv_len": lens_skipped[0], "active_layers_kv_len": lens_active[0],
                "slot_aligned": (lens_skipped[0] == ctx_len + 4),
            }

    mode_summary = {}
    for mode, rows in probe_results_by_mode.items():
        tech = [r for r in rows if r["regime"] == "technical_haystack"]
        boil = [r for r in rows if r["regime"] == "low_entropy_boilerplate"]
        sk_k = [r["skipped_layers_k_cos_mean"] for r in rows if r["skipped_layers_k_cos_mean"] is not None]
        sk_v = [r["skipped_layers_v_cos_mean"] for r in rows if r["skipped_layers_v_cos_mean"] is not None]
        mode_summary[mode] = {
            "probes_run": len(rows),
            "prefill_needle_present_min_of_27": min(r["prefill_needle_kv_layers_present"] for r in rows),
            "decode_needle_present_min_of_27": min(r["decode_needle_kv_layers_present"] for r in rows),
            "decode_needle_present_mean_of_27": round(float(np.mean([r["decode_needle_kv_layers_present"] for r in rows])), 2),
            "decode_needle_k_cos_min": round(min(r["decode_needle_k_cos_mean"] for r in rows), 5),
            "decode_needle_v_cos_min": round(min(r["decode_needle_v_cos_mean"] for r in rows), 5),
            "skipped_layers_k_cos_mean": round(float(np.mean(sk_k)), 5) if sk_k else 0.0,
            "skipped_layers_v_cos_mean": round(float(np.mean(sk_v)), 5) if sk_v else 0.0,
            "mean_skip_rate_tech": round(float(np.mean([r["actual_skip_rate"] for r in tech])), 4),
            "mean_skip_rate_boil": round(float(np.mean([r["actual_skip_rate"] for r in boil])), 4),
            "logit_cosine_min": round(min(r["logit_cosine"] for r in rows), 5),
            "logit_cosine_mean": round(float(np.mean([r["logit_cosine"] for r in rows])), 5),
            "D_KL_max": round(max(r["D_KL"] for r in rows), 5),
            "top1_agree_min": round(min(r["top1_agree"] for r in rows), 4),
            "top1_agree_mean": round(float(np.mean([r["top1_agree"] for r in rows])), 4),
        }
        print(f"  #8 22-probe [{mode:20s}]: dec_needle_slots={mode_summary[mode]['decode_needle_present_min_of_27']}/27 sk_K_cos={mode_summary[mode]['skipped_layers_k_cos_mean']:.4f} sk_V_cos={mode_summary[mode]['skipped_layers_v_cos_mean']:.4f} logit_cos={mode_summary[mode]['logit_cosine_mean']:.4f} top1={mode_summary[mode]['top1_agree_mean']:.4f} skip_tech={mode_summary[mode]['mean_skip_rate_tech']:.3f} skip_boil={mode_summary[mode]['mean_skip_rate_boil']:.3f}")
    non_cache_traps = [p for p in HO_PROMPTS if "cache" in p.get("category", "")]
    return {
        "byte_accounting": byte_audit, "kv_coherence_22_probes_summary": mode_summary,
        "full_2k_4k_slot_alignment": full_ctx_check, "non_cacheable_traps_in_suite": len(non_cache_traps),
        "per_probe_kv_lightweight_proj": probe_results_by_mode["kv_lightweight_proj"],
    }

def test_a4_composition(c5_res: Dict[str, Any]) -> Dict[str, Any]:
    print("\n=== A5 TEST: A4 COMPOSED STACK (composition_matrix.py) ===")
    ledger = comp_mod.ledger_check()
    base_2k = comp_mod.base_bytes(2048, latent=False)
    base_4k = comp_mod.base_bytes(4096, latent=False)
    safe_2k = comp_mod.stack_bytes(2048, ternary=True, kv_b_fmt="q4", k_avg=3.0, skip=True, skip_mode="kv_lightweight_proj")
    safe_4k = comp_mod.stack_bytes(4096, ternary=True, kv_b_fmt="q4", k_avg=3.0, skip=True, skip_mode="kv_lightweight_proj")
    cap_safe_4k = comp_mod.cap(base_4k, safe_4k) * 100.0
    worst_k = max(r["k_avg_fixed_pthresh"] for r in c5_res["ds_v2_lite_traces"])
    wc_4k_k = comp_mod.stack_bytes(4096, ternary=True, kv_b_fmt="q4", k_avg=worst_k, skip=True, skip_mode="kv_lightweight_proj")
    cap_wc_4k_k = comp_mod.cap(base_4k, wc_4k_k) * 100.0
    shrink_wc_k_pct = (cap_safe_4k - cap_wc_4k_k) / cap_safe_4k * 100.0
    wc_4k_k6 = comp_mod.stack_bytes(4096, ternary=True, kv_b_fmt="q4", k_avg=6.0, skip=True, skip_mode="kv_lightweight_proj")
    cap_wc_4k_k6 = comp_mod.cap(base_4k, wc_4k_k6) * 100.0
    shrink_wc_k6_pct = (cap_safe_4k - cap_wc_4k_k6) / cap_safe_4k * 100.0
    wc_4k_q4shared_k6 = wc_4k_k6 + 155_210_000.0
    cap_wc_4k_q4shared_k6 = comp_mod.cap(base_4k, wc_4k_q4shared_k6) * 100.0
    base_4097 = comp_mod.base_bytes(4097, latent=False)
    wc_4097 = comp_mod.stack_bytes(4097, ternary=True, kv_b_fmt="q4", k_avg=worst_k, skip=True, skip_mode="kv_lightweight_proj")
    cap_wc_4097 = comp_mod.cap(base_4097, wc_4097) * 100.0
    out = {
        "ledger_check": {k: round(v, 4) for k, v in ledger.items()},
        "safe_stack_2k_MB": round(safe_2k / 1e6, 2), "safe_stack_4k_MB": round(safe_4k / 1e6, 2),
        "safe_stack_4k_cap_pct": round(cap_safe_4k, 2), "worst_case_moe_k": round(worst_k, 3),
        "wc_moe_4k_MB": round(wc_4k_k / 1e6, 2), "wc_moe_4k_cap_pct": round(cap_wc_4k_k, 2),
        "wc_moe_shrinkage_pct": round(shrink_wc_k_pct, 2), "wc_k6_4k_MB": round(wc_4k_k6 / 1e6, 2),
        "wc_k6_4k_cap_pct": round(cap_wc_4k_k6, 2), "wc_k6_shrinkage_pct": round(shrink_wc_k6_pct, 2),
        "wc_q4shared_k6_4k_MB": round(wc_4k_q4shared_k6 / 1e6, 2),
        "wc_q4shared_k6_4k_cap_pct": round(cap_wc_4k_q4shared_k6, 2),
        "wc_4097_cap_pct": round(cap_wc_4097, 2),
    }
    print(f"  A4 safe 4K: {out['safe_stack_4k_MB']} MB/tok (+{out['safe_stack_4k_cap_pct']}%)")
    print(f"  A4 worst-case MoE (K={worst_k:.2f}): {out['wc_moe_4k_MB']} MB/tok (+{out['wc_moe_4k_cap_pct']}%, shrink={out['wc_moe_shrinkage_pct']}%)")
    print(f"  A4 full K=6 (no #5 saving): {out['wc_k6_4k_MB']} MB/tok (+{out['wc_k6_4k_cap_pct']}%, shrink={out['wc_k6_shrinkage_pct']}%)")
    return out

if __name__ == "__main__":
    t0 = time.time()
    audit_c1_c2_bpw()
    RESULTS["cand09_absorbed_mla"] = test_cand09()
    RESULTS["cand05_adaptive_topk_moe"] = test_cand05()
    RESULTS["cand08_dynamic_layer_skip"] = test_cand08()
    RESULTS["a4_composed_stack"] = test_a4_composition(RESULTS["cand05_adaptive_topk_moe"])
    RESULTS["elapsed_sec"] = round(time.time() - t0, 2)
    out_path = OUT_DIR / "a5_python_results.json"
    with open(out_path, "w") as f:
        json.dump(RESULTS, f, indent=2)
    print(f"\nSaved full results to {out_path} in {RESULTS['elapsed_sec']}s")
