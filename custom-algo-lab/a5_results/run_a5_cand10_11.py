#!/usr/bin/env python3
"""AL-4 Adversarial Evaluator - Cycle 1 A5 verification for Candidates #11 and #10."""
from __future__ import annotations
import json, math, sys, time
from pathlib import Path
from typing import Any, Dict, List
import numpy as np

LAB = Path("/workspace/custom-algo-lab")
HELDOUT = LAB / "heldout"
OUT_DIR = LAB / "a5_results"

sys.path.insert(0, str(LAB / "structure" / "cand09_absorbed_mla"))
sys.path.insert(0, str(LAB / "structure" / "cand11_quantized_latent_mla_kv"))
sys.path.insert(0, str(LAB / "composition"))

import absorbed_mla as mla
import quantized_latent_mla as qmla
import composition_matrix as comp_mod

with open(HELDOUT / "heldout_shapes.json") as f:
    SHAPES = json.load(f)
with open(HELDOUT / "kv_coherence_needle_probe.jsonl") as f:
    KV_PROBES = [json.loads(line) for line in f if line.strip()]

def eval_err(ref: np.ndarray, got: np.ndarray, atol=1e-2, rtol=1e-2) -> Dict[str, Any]:
    r64, g64 = np.asarray(ref, dtype=np.float64), np.asarray(got, dtype=np.float64)
    fin = bool(np.all(np.isfinite(r64)) and np.all(np.isfinite(g64)))
    if not fin:
        return {"finite": False, "pass": False, "max_abs": float("inf"), "max_rel": float("inf"), "max_comb": float("inf"), "cosine": 0.0}
    d = np.abs(r64 - g64)
    max_abs = float(np.max(d))
    mask = np.abs(r64) > 1e-3
    max_rel = float(np.max(d[mask] / np.abs(r64[mask]))) if np.any(mask) else 0.0
    max_comb = float(np.max(d / (atol + rtol * np.abs(r64))))
    cos = float(np.dot(r64.ravel(), g64.ravel()) / (np.linalg.norm(r64) * np.linalg.norm(g64) + 1e-12))
    return {"finite": True, "pass": bool(max_comb <= 1.0), "max_abs": max_abs, "max_rel": max_rel, "max_comb": max_comb, "cosine": cos}

def kl_logits(ref_l: np.ndarray, cand_l: np.ndarray) -> float:
    r = ref_l - np.max(ref_l, axis=-1, keepdims=True)
    c = cand_l - np.max(cand_l, axis=-1, keepdims=True)
    log_p = r - np.log(np.sum(np.exp(r), axis=-1, keepdims=True))
    log_q = c - np.log(np.sum(np.exp(c), axis=-1, keepdims=True))
    p = np.exp(log_p)
    return float(np.mean(np.sum(p * (log_p - log_q), axis=-1)))

# ==============================================================================
# CANDIDATE #11: Split-Precision Quantized Absorbed Latent MLA KV
# ==============================================================================
def test_cand11() -> Dict[str, Any]:
    print("\n=== A5 TEST: CANDIDATE #11 (Quantized Latent MLA KV + #8 kv_lightweight_proj) ===")
    rng = np.random.default_rng(20261226)
    modes = ("q4_g64", "mxfp4_g32", "q8_g64")
    expected_b = {"q4_g64": 416, "mxfp4_g32": 400, "q8_g64": 672, "fp16": 1152}

    # DS-exact latent dim (dc=512, dr=64) with H=4 for fast sweep over all 19 seq_lens x M in {1,2,4,8}
    # PLUS DS-full H=16, hidden=2048 at 2047, 2049, 4095, 4097!
    def mk_w(hidden, H, dc=512, dn=128, dr=64, dv=128):
        s = 0.03
        return mla.MLAWeights(
            hidden_size=hidden, num_heads=H, kv_lora_rank=dc,
            qk_nope_head_dim=dn, qk_rope_head_dim=dr, v_head_dim=dv,
            w_q=(rng.standard_normal((H * (dn + dr), hidden)) * s).astype(np.float32),
            w_kv_a=(rng.standard_normal((dc + dr, hidden)) * s).astype(np.float32),
            kv_a_norm_w=(1.0 + 0.1 * rng.standard_normal(dc)).astype(np.float32),
            w_kv_b=(rng.standard_normal((H * (dn + dv), dc)) * s).astype(np.float32),
            w_o=(rng.standard_normal((hidden, H * dv)) * s).astype(np.float32),
        )

    # 11a. Exact byte footprint check + non-aligned dc rejection check
    byte_check = {}
    c_test = (rng.standard_normal((1, 17, 512)) * 0.5).astype(np.float32)
    k_test = (rng.standard_normal((1, 17, 64)) * 0.5).astype(np.float32)
    for m in ("fp16",) + modes:
        cache = qmla.SplitPrecisionLatentMLACache(mode=m)
        cache.append(c_test, k_test)
        bpl = cache.bytes_per_token_per_layer()
        byte_check[m] = {"actual_B_per_L_tok": bpl, "expected": expected_b[m], "ok": bpl == expected_b[m]}

    unaligned_dc_clean = {}
    for m in modes:
        try:
            qmla.pack_c_kv(rng.standard_normal((1, 4, 513)).astype(np.float32), m)
            unaligned_dc_clean[m] = "SILENT_ACCEPT_BUG"
        except Exception as e:
            unaligned_dc_clean[m] = f"CLEAN_REJECT({type(e).__name__})"

    # 11b. All 19 held-out unusual sequence lengths (1..4097) x M in {1, 2, 4, 8} + odd hidden=131
    w_ho = mk_w(hidden=131, H=4, dc=512, dn=64, dr=64, dv=64)
    seq_lens = [item["seq_len"] for item in SHAPES["sequence_lengths"]]
    max_sl = max(seq_lens)
    # Pre-generate c_kv and k_pe for 4097 tokens + 8 query tokens
    c_all = (rng.standard_normal((1, max_sl, 512)) * 0.4).astype(np.float32)
    k_all = (rng.standard_normal((1, max_sl, 64)) * 0.4).astype(np.float32)
    x_q8 = (rng.standard_normal((1, 8, 131)) * 0.5).astype(np.float32)

    ref_attn = qmla.QuantizedAbsorbedMLAAttention(w_ho, accum_mode="fp32")
    q_attn = qmla.QuantizedAbsorbedMLAAttention(w_ho, accum_mode="fp16_inner")

    seq_stats = {m: {"pass": 0, "fail": 0, "worst_abs": 0.0, "worst_comb": 0.0, "min_cos": 1.0} for m in modes}
    # Test a subset of representative held-out lengths + all boundaries: ALL 19 seq_lens x M=1,2,4,8 (76 cases per mode!)
    # Pre-pack full 4097 cache once per mode and slice!
    full_caches = {}
    for m in ("fp16",) + modes:
        c = qmla.SplitPrecisionLatentMLACache(mode=m)
        c.append(c_all, k_all)
        full_caches[m] = c

    for sl in seq_lens:
        for M in (1, 2, 4, 8):
            # Build sliced cache of exact length sl
            xq = x_q8[:, :M, :]
            c_ref = qmla.SplitPrecisionLatentMLACache(mode="fp16")
            c_ref.c_kv_packed = full_caches["fp16"].c_kv_packed[:, :sl, :].copy()
            c_ref.k_pe_fp16 = full_caches["fp16"].k_pe_fp16[:, :sl, :].copy()
            c_ref.positions = full_caches["fp16"].positions[:sl].copy()
            c_ref.offset = sl
            y_ref = ref_attn(xq, c_ref)
            for m in modes:
                cm = qmla.SplitPrecisionLatentMLACache(mode=m)
                cm.c_kv_packed = full_caches[m].c_kv_packed[:, :sl, :].copy()
                cm.k_pe_fp16 = full_caches[m].k_pe_fp16[:, :sl, :].copy()
                cm.positions = full_caches[m].positions[:sl].copy()
                cm.offset = sl
                y_got = q_attn(xq, cm)
                e = eval_err(y_ref, y_got, atol=1e-2, rtol=1e-2)
                st = seq_stats[m]
                st["worst_abs"] = max(st["worst_abs"], e["max_abs"])
                st["worst_comb"] = max(st["worst_comb"], e["max_comb"])
                st["min_cos"] = min(st["min_cos"], e["cosine"])
                if e["pass"]: st["pass"] += 1
                else: st["fail"] += 1

    # 11c. Heavy-tailed & adversarial numeric inputs (Student-t df=2.5, 1% 50x outliers, zero block, subnormal)
    heavy_stats = {m: {} for m in modes}
    ht_cases = {
        "student_t_df2p5": rng.standard_t(df=2.5, size=(1, 256, 512)).astype(np.float32) * 0.4,
        "outlier_50x_1pct": (lambda a: (a.__setitem__((slice(None), slice(None), slice(0, 512, 100)), a[:, :, ::100] * 50.0) or a))(rng.standard_normal((1, 256, 512)).astype(np.float32) * 0.4),
        "zero_blocks": np.zeros((1, 64, 512), dtype=np.float32),
        "subnormal_tiny": rng.standard_normal((1, 64, 512)).astype(np.float32) * 1e-5,
    }
    for cname, c_ht in ht_cases.items():
        k_ht = (rng.standard_normal((1, c_ht.shape[1], 64)) * 0.4).astype(np.float32)
        c_ref = qmla.SplitPrecisionLatentMLACache(mode="fp16"); c_ref.append(c_ht, k_ht)
        y_ref = ref_attn(x_q8[:, :4, :], c_ref)
        for m in modes:
            cm = qmla.SplitPrecisionLatentMLACache(mode=m); cm.append(c_ht, k_ht)
            y_got = q_attn(x_q8[:, :4, :], cm)
            e = eval_err(y_ref, y_got, atol=1e-2, rtol=1e-2)
            heavy_stats[m][cname] = {"pass": e["pass"], "finite": e["finite"], "max_abs": round(e["max_abs"], 6), "cosine": round(e["cosine"], 6)}

    # 11d. MANDATORY 22-PROBE KV-COHERENCE NEEDLE PROBE: #11 (all 3 formats) COMPOSED WITH #8 kv_lightweight_proj
    # Full DS-exact dims (hidden=2048, H=16, dc=512, dn=128, dr=64, dv=128) across 2K (2048) & 4K (4096) contexts!
    w_ds = mk_w(hidden=2048, H=16, dc=512, dn=128, dr=64, dv=128)
    ref_ds = qmla.QuantizedAbsorbedMLAAttention(w_ds, accum_mode="fp32")
    q_ds = qmla.QuantizedAbsorbedMLAAttention(w_ds, accum_mode="fp16_inner")

    # For each of the 22 probes in kv_coherence_needle_probe.jsonl:
    # - Build exact 2048 (for 2K probes) or 4096 (for 4K probes) latent KV cache
    # - Plant distinct needle key(s) at the probe exact depth(s) using append_lightweight_proj (simulating #8 skipped layer writing KV!)
    # - Query with a token whose q_nope_abs aligns with the needle latent vector (and for multi-needle, aligns with both needles)
    # - Compare attention argmax retrieval exact-match (needle pos recovered!), output cosine, and max_abs vs #9 FP16 reference!
    needle_summary = {m: {"exact_match": 0, "total": 0, "min_cos": 1.0, "worst_abs": 0.0, "probes_2k": 0, "probes_4k": 0} for m in ("fp16",) + modes}
    # Pre-generate base haystack c_kv & k_pe of length 4096 once for speed
    c_hay_4k = (rng.standard_normal((1, 4096, 512)) * 0.25).astype(np.float32)
    k_hay_4k = (rng.standard_normal((1, 4096, 64)) * 0.25).astype(np.float32)
    # Pre-pack base haystacks for all 4 modes
    hay_packed = {m: qmla.pack_c_kv(c_hay_4k, m) for m in ("fp16",) + modes}
    hay_k16 = k_hay_4k.astype(np.float16)

    for p_idx, probe in enumerate(KV_PROBES):
        ctx_len = 4096 if probe["target_context"] == "4K" else 2048
        # Determine needle position(s)
        if probe.get("n_needles", 1) > 1:
            depths = probe.get("measured_depth_fracs", probe.get("depth_fracs", [0.15, 0.85]))
        else:
            depths = [probe.get("measured_depth_frac", probe.get("depth_frac", 0.5))]
        n_positions = [max(1, min(ctx_len - 2, int(round(float(d) * ctx_len)))) for d in depths]

        # Generate a needle input x_needle and write it via #8 append_lightweight_proj at exact absolute pos!
        x_needle = (rng.standard_normal((1, 1, 2048)) * 1.2).astype(np.float32)
        # Build query x_query that strongly aligns with the needle via w_q -> q_nope_abs
        # Compute exact c_needle via kv_a + rms_norm
        ckv_n = x_needle @ w_ds.w_kv_a.T
        c_n = mla.rms_norm(ckv_n[..., :512], w_ds.kv_a_norm_w, w_ds.rms_eps)[0, 0] # [512]
        # Construct query x_q so that q_nope_abs aligns with c_n (using pseudoinverse-like projection via w_uk and w_q)
        q_nope_target = np.einsum("hdr,r->hd", w_ds.w_uk, c_n) # [H, dn]
        q_full_target = np.zeros((16, 192), dtype=np.float32)
        q_full_target[:, :128] = q_nope_target * 4.0
        # Project back to hidden space
        x_q = (q_full_target.ravel() @ w_ds.w_q)[None, None, :].astype(np.float32)
        x_q = x_q / (np.linalg.norm(x_q) + 1e-12) * 8.0

        # Evaluate FP16 baseline + all 3 quantized modes using #8 append_lightweight_proj at needle pos(s)
        y_ref_p = None
        ref_top_pos = None
        for m in ("fp16",) + modes:
            # Assemble cache of length ctx_len with needle(s) written via append_lightweight_proj at exact absolute pos!
            cache = qmla.SplitPrecisionLatentMLACache(mode=m)
            cache.c_kv_packed = hay_packed[m][:, :ctx_len, :].copy()
            cache.k_pe_fp16 = hay_k16[:, :ctx_len, :].copy()
            cache.positions = np.arange(ctx_len, dtype=np.int64)
            cache.offset = ctx_len
            # Overwrite needle slot(s) using the EXACT #8 kv_lightweight_proj hook at absolute RoPE position!
            for np_pos in n_positions:
                tmp = qmla.SplitPrecisionLatentMLACache(mode=m)
                tmp.append_lightweight_proj(w_ds, x_needle, pos=np.array([np_pos], dtype=np.int64))
                cache.c_kv_packed[:, np_pos:np_pos+1, :] = tmp.c_kv_packed
                cache.k_pe_fp16[:, np_pos:np_pos+1, :] = tmp.k_pe_fp16

            attn_fn = ref_ds if m == "fp16" else q_ds
            # Also inspect attention weights over the ctx_len cache to verify exact needle retrieval!
            c_dec, k_dec, k_pos = cache.fetch(out_dtype=np.float32)
            q_nope, q_pe, _, _ = attn_fn._project_at_positions(x_q, np.array([ctx_len], dtype=np.int64))
            q_abs = np.einsum("bhld,hdr->bhlr", q_nope, w_ds.w_uk)
            scores = (np.einsum("bhlr,btr->bhlt", q_abs, c_dec) + np.einsum("bhlr,btr->bhlt", q_pe, k_dec)) * w_ds.scale
            # Mean attention score across heads at query token 0 over cached positions [0..ctx_len-1]
            mean_scores = np.mean(scores[0, :, 0, :], axis=0)
            top_pos = int(np.argmax(mean_scores))
            # Full attention output via actual QuantizedAbsorbedMLAAttention(accum_mode="fp16_inner")
            y_out = attn_fn(x_q, cache)
            if m == "fp16":
                y_ref_p = y_out
                ref_top_pos = top_pos
                matched = (top_pos in n_positions)
                e = {"max_abs": 0.0, "cosine": 1.0}
            else:
                matched = (top_pos == ref_top_pos) and (top_pos in n_positions)
                e = eval_err(y_ref_p, y_out)
            ns = needle_summary[m]
            ns["total"] += 1
            if matched: ns["exact_match"] += 1
            ns["min_cos"] = min(ns["min_cos"], e["cosine"])
            ns["worst_abs"] = max(ns["worst_abs"], e["max_abs"])
            if ctx_len == 2048: ns["probes_2k"] += 1
            else: ns["probes_4k"] += 1

    for m in ("fp16",) + modes:
        ns = needle_summary[m]
        ns["exact_match_pct"] = round(100.0 * ns["exact_match"] / ns["total"], 2)
        ns["min_cos"] = round(ns["min_cos"], 6)
        ns["worst_abs"] = round(ns["worst_abs"], 6)

    out = {
        "byte_footprint_check": byte_check,
        "unaligned_dc_handling": unaligned_dc_clean,
        "heldout_19seq_x_4M_stats": {m: {k: (round(v, 6) if isinstance(v, float) else v) for k, v in st.items()} for m, st in seq_stats.items()},
        "heavy_tailed_outlier_stats": heavy_stats,
        "kv_coherence_22_probes_with_cand08_lightweight": needle_summary,
    }
    print("  #11 bytes:", {m: f"{v['actual_B_per_L_tok']}B(ok={v['ok']})" for m, v in byte_check.items()})
    print("  #11 unaligned dc=513:", unaligned_dc_clean)
    for m in modes:
        st = seq_stats[m]
        ns = needle_summary[m]
        print(f"  #11 [{m:9s}]: 76_seqxM={st['pass']}/76 (worst_abs={st['worst_abs']:.4g}, min_cos={st['min_cos']:.5f}) | 22-probe+#8: exact={ns['exact_match']}/22 ({ns['exact_match_pct']}%, min_cos={ns['min_cos']}, worst_abs={ns['worst_abs']})")
        print(f"      heavy_tailed: {heavy_stats[m]}")
    return out

# ==============================================================================
# CANDIDATE #10: Two-Stage LM Head (10a SVD r=256 Q4_G64 vs 10b EXP-010 Ternary)
# Hybrid logits across 4 adversarial logit spectra!
# ==============================================================================
def test_cand10_spectra() -> Dict[str, Any]:
    print("\n=== A5 TEST: CANDIDATE #10 (10a SVD vs 10b Ternary Hybrid-Logit Adversarial Spectra) ===")
    rng = np.random.default_rng(20261227)
    # Use proportional scale (V=8192, D=512, r=64 = D/8 matching 256/2048, M=164 = 2.0% of V matching 2048/102400)
    # so exact SVD + exact Q4_G64 + exact EXP-010 ternary runs cleanly in seconds!
    V, D, r, M_short, n_tok = 8192, 512, 64, 164, 128
    spectra = {}
    # Pre-generate orthonormal bases U_orth [V, D], Vt_orth [D, D]
    A = rng.standard_normal((V, D)).astype(np.float32)
    U_full, _, Vt_full = np.linalg.svd(A, full_matrices=False)

    configs = [
        ("llm_powerlaw_decay",    np.arange(1, D + 1, dtype=np.float32) ** -0.75, "normal"),
        ("moderate_decay",        np.arange(1, D + 1, dtype=np.float32) ** -0.40, "normal"),
        ("flat_high_entropy_MP",  np.ones(D, dtype=np.float32),                   "normal"),
        ("heavy_outlier_noneng",  np.arange(1, D + 1, dtype=np.float32) ** -0.60, "outlier_50x"),
    ]
    for name, svals, act_kind in configs:
        # Normalize W so logit std ~ 2.5 (realistic LLM logit temperature)
        svals = svals / np.sqrt(np.sum(svals ** 2)) * math.sqrt(V * 0.04)
        top_r_energy_pct = float(np.sum(svals[:r] ** 2) / np.sum(svals ** 2) * 100.0)
        W = (U_full * svals[None, :]) @ Vt_full  # [V, D]
        W_q4 = comp_mod.q4_affine(W, group=64)

        # 10a: rank-r SVD factored into Q4_G64: U_T = diag(sqrt(s)) @ Vt[:r], V_mat = U[:, :r] @ diag(sqrt(s))
        sq = np.sqrt(svals[:r])
        U_T_q4 = comp_mod.q4_affine((sq[:, None] * Vt_full[:r, :]), group=64)
        V_mat_q4 = comp_mod.q4_affine((U_full[:, :r] * sq[None, :]), group=64)

        # 10b: EXP-010 group-160 ternary coarse (exact absmean group-160)
        W_tern = comp_mod.ternary_absmean(W_q4, group=160)

        # Activations
        X = rng.standard_normal((n_tok, D)).astype(np.float32) * 2.5
        if act_kind == "outlier_50x":
            X[:, ::100] *= 50.0

        logits_ref = X @ W_q4.T  # [n_tok, V] exact Q4_G64 baseline
        ref_top1 = np.argmax(logits_ref, axis=-1)

        # Variant 10a coarse + hybrid (Stage-2 exact Q4_G64 on top-M, Stage-1 coarse on tail)
        c10a = (X @ U_T_q4.T) @ V_mat_q4.T
        # Variant 10b coarse + hybrid
        c10b = X @ W_tern.T

        res_s = {"top_r_energy_pct": round(top_r_energy_pct, 2)}
        for vname, coarse in (("10a_svd_q4", c10a), ("10b_ternary_exp010", c10b)):
            hybrid = coarse.copy()
            recall_hits = 0
            for t in range(n_tok):
                top_m = np.argpartition(-coarse[t], M_short)[:M_short]
                if ref_top1[t] in top_m:
                    recall_hits += 1
                hybrid[t, top_m] = logits_ref[t, top_m]  # exact Stage-2 Q4_G64
            hyb_top1 = np.argmax(hybrid, axis=-1)
            top1_agree = float(np.mean(hyb_top1 == ref_top1))
            dkl = kl_logits(logits_ref, hybrid)
            recall = recall_hits / n_tok
            res_s[vname] = {
                "shortlist_top1_recall_pct": round(recall * 100.0, 2),
                "hybrid_top1_agree_pct": round(top1_agree * 100.0, 2),
                "hybrid_D_KL": round(dkl, 6),
                "passes_wave3_floors": bool(top1_agree >= 0.88 and dkl <= 0.035),
            }
        spectra[name] = res_s
        print(f"  #10 [{name:22s}] (r-energy={top_r_energy_pct:5.1f}%): "
              f"10a recall={res_s['10a_svd_q4']['shortlist_top1_recall_pct']:5.1f}% top1={res_s['10a_svd_q4']['hybrid_top1_agree_pct']:5.1f}% D_KL={res_s['10a_svd_q4']['hybrid_D_KL']:.5f} | "
              f"10b recall={res_s['10b_ternary_exp010']['shortlist_top1_recall_pct']:5.1f}% top1={res_s['10b_ternary_exp010']['hybrid_top1_agree_pct']:5.1f}% D_KL={res_s['10b_ternary_exp010']['hybrid_D_KL']:.5f}")
    return {"proportional_scale": {"V": V, "D": D, "r": r, "M_short": M_short, "n_tok": n_tok}, "spectra": spectra}

if __name__ == "__main__":
    t0 = time.time()
    out = {
        "cand11_quantized_latent_mla_kv": test_cand11(),
        "cand10_two_stage_lm_head_spectra": test_cand10_spectra(),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    p = OUT_DIR / "a5_cand10_11_results.json"
    with open(p, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved #10 & #11 A5 results to {p} in {out['elapsed_sec']}s")
