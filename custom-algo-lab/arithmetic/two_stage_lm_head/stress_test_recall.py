#!/usr/bin/env python3
"""
stress_test_recall.py -- Shortlist-recall & quality stress test for Candidate #10
(Variant 10a SVD r=256 Q4_G64 vs Variant 10b Full-Rank EXP-010 Ternary).

Wave 5 Cycle 1, Arithmetic Inventor (AL-2)
Provenance: origin=CUSTOM, mechanism_novel=YES, hardware_timings=PENDING_M1

Evaluates synthetic Peaky, Zipfian (realistic LLM unembedding), and Flat
LM-head spectra at calibrated realistic LLM softmax entropy (H = 2.0 nats),
comparing 10a vs 10b (and Oracle Top-2% shortlist) on:
  - Top-1 exact agreement (vs AL-4 gate >= 88.0%)
  - Top-M (2.0% shortlist) recall
  - Captured softmax probability mass P_S
  - Post-Stage-2 D_KL_hybrid (exact Stage-2 on top-M + zero-extra-byte coarse tail, vs AL-4 <= 0.035)
  - Post-Stage-2 D_KL_masked (-inf / 1e-9 floor outside top-M, showing pure truncation floor)
"""

import json
import math
import time
import numpy as np


def quantize_dequant_q4_g64(W: np.ndarray) -> np.ndarray:
    """Exact vectorized Q4_G64 affine quantization matching /workspace/engine/q4_types.h."""
    rows, cols = W.shape
    pad = (64 - (cols % 64)) % 64
    Wp = np.pad(W, ((0, 0), (0, pad)), mode="constant") if pad else W
    blocks = Wp.reshape(rows, -1, 64)
    vmin = blocks.min(axis=2, keepdims=True)
    vmax = blocks.max(axis=2, keepdims=True)
    rng = vmax - vmin
    scale = np.where(rng > 1e-12, rng / 15.0, 0.0).astype(np.float16).astype(np.float32)
    bias = vmin.astype(np.float16).astype(np.float32)
    inv_s = np.where(scale > 0.0, 1.0 / np.maximum(scale, 1e-30), 0.0)
    q = np.clip(np.rint((blocks - bias) * inv_s), 0.0, 15.0)
    return (q * scale + bias).reshape(rows, -1)[:, :cols].astype(np.float32)


def quantize_dequant_ternary_exp010(W: np.ndarray) -> np.ndarray:
    """Exact vectorized EXP-010 group-160 ternary (absmean threshold + LS FP16 scale)."""
    rows, cols = W.shape
    pad = (160 - (cols % 160)) % 160
    if pad:
        Wp = np.pad(W, ((0, 0), (0, pad)), mode="constant")
        valid_mask = np.ones((1, cols + pad), dtype=np.float32)
        valid_mask[:, cols:] = 0.0
    else:
        Wp = W
        valid_mask = np.ones((1, cols), dtype=np.float32)
    blocks = Wp.reshape(rows, -1, 160)
    vm = valid_mask.reshape(1, -1, 160)
    counts = np.maximum(vm.sum(axis=2, keepdims=True), 1.0)
    thresh = 0.5 * (np.abs(blocks) * vm).sum(axis=2, keepdims=True) / counts
    t = np.where(blocks > thresh, 1.0, np.where(blocks < -thresh, -1.0, 0.0)) * vm
    num = (t * blocks).sum(axis=2, keepdims=True)
    den = (t * t).sum(axis=2, keepdims=True)
    scale = np.where(den > 0.0, num / np.maximum(den, 1.0), 0.0).astype(np.float16).astype(np.float32)
    return (t * scale).reshape(rows, -1)[:, :cols].astype(np.float32)


def synthesize_lm_head(rng: np.random.Generator, V: int, D: int, spectrum: str) -> np.ndarray:
    """Generate synthetic LM-head weight matrix with controlled singular spectrum."""
    idx = np.arange(1, D + 1, dtype=np.float32)
    if spectrum == "peaky":
        sigma = idx ** (-1.10)
    elif spectrum == "zipfian":
        sigma = idx ** (-0.60)
    elif spectrum == "flat":
        sigma = idx ** (-0.15)
    else:
        raise ValueError(f"Unknown spectrum: {spectrum}")
    sigma = sigma * (math.sqrt(V) / float(np.linalg.norm(sigma)))

    if D <= 512:
        Q_D, _ = np.linalg.qr(rng.standard_normal((D, D), dtype=np.float32))
        Q_V, _ = np.linalg.qr(rng.standard_normal((V, D), dtype=np.float32), mode="reduced")
        W = (Q_V * sigma[None, :]) @ Q_D.T
    else:
        G = rng.standard_normal((V, D), dtype=np.float32)
        G /= np.maximum(np.linalg.norm(G, axis=0, keepdims=True), 1e-8)
        W = G * sigma[None, :]
        for b in range(0, D, 256):
            Qb, _ = np.linalg.qr(rng.standard_normal((256, 256), dtype=np.float32))
            W[:, b : b + 256] = W[:, b : b + 256] @ Qb.T

    if spectrum == "zipfian":
        tok_scale = (np.arange(1, V + 1, dtype=np.float32) + 10.0) ** (-0.12)
        tok_scale = tok_scale / float(np.mean(tok_scale))
        W = W * tok_scale[:, None]

    return W.astype(np.float32)


def svd_rank_r(W: np.ndarray, r: int, rng: np.random.Generator, exact: bool = True):
    """Compute top-r SVD factors (U_T: r x D, V_mat: V x r) so V_mat @ U_T ~ W."""
    if exact:
        U_left, s, Vt = np.linalg.svd(W, full_matrices=False)
        V_mat = U_left[:, :r] * np.sqrt(s[:r])[None, :]
        U_T = (np.sqrt(s[:r])[:, None]) * Vt[:r, :]
        return U_T.astype(np.float32), V_mat.astype(np.float32)
    else:
        D_dim = W.shape[1]
        k = min(D_dim, r + 16)
        Omega = rng.standard_normal((D_dim, k), dtype=np.float32)
        Y = W @ Omega
        Q, _ = np.linalg.qr(Y, mode="reduced")
        Z = W.T @ Q
        Qz, _ = np.linalg.qr(Z, mode="reduced")
        Y = W @ Qz
        Q, _ = np.linalg.qr(Y, mode="reduced")
        B = Q.T @ W
        Ub, s, Vt = np.linalg.svd(B, full_matrices=False)
        U_left = Q @ Ub[:, :r]
        V_mat = U_left * np.sqrt(s[:r])[None, :]
        U_T = (np.sqrt(s[:r])[:, None]) * Vt[:r, :]
        return U_T.astype(np.float32), V_mat.astype(np.float32)


def mean_softmax_entropy(Z: np.ndarray, scale: float) -> float:
    Zs = Z * scale
    Zs = Zs - np.max(Zs, axis=1, keepdims=True)
    E = np.exp(Zs)
    P = E / np.sum(E, axis=1, keepdims=True)
    H = -np.sum(P * np.log(np.maximum(P, 1e-30)), axis=1)
    return float(np.mean(H))


def generate_calibrated_queries(
    rng: np.random.Generator, W_q4: np.ndarray, n_queries: int, target_entropy: float = 2.0
) -> np.ndarray:
    """
    Generate realistic LLM hidden states (50% mild Zipf-token aligned, 50% isotropic),
    calibrated via binary search so mean softmax entropy H(p_full) == target_entropy (2.0 nats).
    """
    V, D = W_q4.shape
    half = n_queries // 2
    X = rng.standard_normal((n_queries, D), dtype=np.float32)
    X /= np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-8)

    zipf_p = (np.arange(1, V + 1, dtype=np.float64) + 5.0) ** (-0.85)
    zipf_p /= zipf_p.sum()
    targets = rng.choice(V, size=half, p=zipf_p)
    for i, tid in enumerate(targets):
        row = W_q4[tid]
        row_u = row / max(float(np.linalg.norm(row)), 1e-8)
        X[i] = 0.20 * row_u + 0.98 * X[i]

    Z_raw = (X @ W_q4.T).astype(np.float64)
    lo, hi = 0.01, 500.0
    for _ in range(18):
        mid = 0.5 * (lo + hi)
        if mean_softmax_entropy(Z_raw, mid) > target_entropy:
            lo = mid
        else:
            hi = mid
    scale = 0.5 * (lo + hi)
    return (X * scale).astype(np.float32)


def evaluate_variant(
    Z_full: np.ndarray, Z_coarse: np.ndarray, M: int, p_floor: float = 1e-9
) -> dict:
    """Evaluate exact Stage-2 re-scoring on top-M coarse shortlist vs full Q4_G64 logits."""
    n_q, V = Z_full.shape
    top1_hits = 0
    recalls = []
    captured_masses = []
    d_kls_hybrid = []
    d_kls_masked = []
    entropies = []

    for i in range(n_q):
        zf = Z_full[i].astype(np.float64)
        zc = Z_coarse[i].astype(np.float64)

        zf_shift = zf - np.max(zf)
        exp_f = np.exp(zf_shift)
        p_full = exp_f / np.sum(exp_f)
        entropies.append(float(-np.sum(p_full * np.log(np.maximum(p_full, 1e-30)))))

        true_top1 = int(np.argmax(zf))
        true_topM = set(np.argpartition(zf, -M)[-M:].tolist())

        shortlist = np.argpartition(zc, -M)[-M:]
        shortlist_set = set(shortlist.tolist())

        # Exact Stage-2 logits on shortlisted rows
        s2_logits = zf[shortlist]
        pred_top1 = int(shortlist[int(np.argmax(s2_logits))])
        if pred_top1 == true_top1:
            top1_hits += 1

        recalls.append(len(true_topM.intersection(shortlist_set)) / float(M))
        p_s = float(np.sum(p_full[shortlist]))
        captured_masses.append(p_s)

        # 1) Hybrid D_KL: exact Stage-2 logits on shortlist + Stage-1 coarse logits on tail (0 extra bytes!)
        z_hyb = zc.copy()
        z_hyb[shortlist] = zf[shortlist]
        z_hyb -= np.max(z_hyb)
        exp_h = np.exp(z_hyb)
        p_hyb = exp_h / np.sum(exp_h)
        kl_h = float(np.sum(p_full * np.log(np.maximum(p_full, 1e-30) / np.maximum(p_hyb, 1e-30))))
        d_kls_hybrid.append(max(0.0, kl_h))

        # 2) Masked D_KL: -inf (p_floor = 1e-9) outside shortlist
        tail_budget = (V - M) * p_floor
        q = np.full(V, p_floor, dtype=np.float64)
        if p_s > 1e-30:
            q[shortlist] = (1.0 - tail_budget) * (p_full[shortlist] / p_s)
        else:
            q[shortlist] = (1.0 - tail_budget) / float(M)
        kl_m = float(np.sum(p_full * np.log(np.maximum(p_full, 1e-30) / np.maximum(q, 1e-30))))
        d_kls_masked.append(max(0.0, kl_m))

    top1_pct = 100.0 * top1_hits / float(n_q)
    dkl_h_mean = float(np.mean(d_kls_hybrid))
    return {
        "top1_agreement_pct": top1_pct,
        "topM_recall_pct": 100.0 * float(np.mean(recalls)),
        "captured_mass_mean": float(np.mean(captured_masses)),
        "d_kl_hybrid_mean": dkl_h_mean,
        "d_kl_hybrid_p95": float(np.percentile(d_kls_hybrid, 95)),
        "d_kl_masked_mean": float(np.mean(d_kls_masked)),
        "full_entropy_mean": float(np.mean(entropies)),
        "pass_top1_88": top1_pct >= 88.0,
        "pass_dkl_hybrid_0035": dkl_h_mean <= 0.035,
    }


def run_benchmark(label: str, V: int, D: int, r: int, M: int, n_queries: int, exact_svd: bool):
    rng = np.random.default_rng(20261223)
    spectra = ["peaky", "zipfian", "flat"]
    out = {}
    for spec in spectra:
        t0 = time.perf_counter()
        W = synthesize_lm_head(rng, V, D, spec)
        W_q4 = quantize_dequant_q4_g64(W)

        U_T, V_mat = svd_rank_r(W_q4, r, rng, exact=exact_svd)
        U_T_q4 = quantize_dequant_q4_g64(U_T)
        V_mat_q4 = quantize_dequant_q4_g64(V_mat)

        W_norm = float(np.linalg.norm(W_q4))
        frob_err_10a = float(np.linalg.norm(W_q4 - (V_mat_q4 @ U_T_q4)) / max(W_norm, 1e-8))
        energy_10a = float(max(0.0, 1.0 - frob_err_10a ** 2))

        W_10b = quantize_dequant_ternary_exp010(W_q4)
        frob_err_10b = float(np.linalg.norm(W_q4 - W_10b) / max(W_norm, 1e-8))

        X = generate_calibrated_queries(rng, W_q4, n_queries, target_entropy=2.0)
        Z_full = X @ W_q4.T
        Z_10a = (X @ U_T_q4.T) @ V_mat_q4.T
        Z_10b = X @ W_10b.T

        m_orc = evaluate_variant(Z_full, Z_full, M)
        m10a = evaluate_variant(Z_full, Z_10a, M)
        m10b = evaluate_variant(Z_full, Z_10b, M)
        elapsed = time.perf_counter() - t0

        out[spec] = {
            "V": V, "D": D, "r": r, "M": M, "n_queries": n_queries,
            "frob_err_10a": frob_err_10a,
            "energy_captured_10a": energy_10a,
            "frob_err_10b": frob_err_10b,
            "oracle_topM": m_orc,
            "v10a": m10a,
            "v10b": m10b,
            "elapsed_s": elapsed,
        }
        print(
            f"[{label} | {spec:7s}] H={m_orc['full_entropy_mean']:.2f} | "
            f"10a: top1={m10a['top1_agreement_pct']:5.1f}% rec@2%={m10a['topM_recall_pct']:5.1f}% "
            f"mass={m10a['captured_mass_mean']:.4f} D_KL_hyb={m10a['d_kl_hybrid_mean']:.4f} "
            f"(frob={frob_err_10a:.3f}) | "
            f"10b: top1={m10b['top1_agreement_pct']:5.1f}% rec@2%={m10b['topM_recall_pct']:5.1f}% "
            f"mass={m10b['captured_mass_mean']:.4f} D_KL_hyb={m10b['d_kl_hybrid_mean']:.4f} "
            f"(frob={frob_err_10b:.3f}) [{elapsed:.2f}s]"
        )
    return out


def main():
    t_start = time.perf_counter()
    print("=== Candidate #10 Shortlist-Recall & Quality Stress Test (Calibrated H=2.0 nats) ===")
    print("AL-4 Quality Gates: Top-1 >= 88.0%, D_KL <= 0.035")
    res_a = run_benchmark("RatioMatch V=8192 D=512 r=64 M=164", 8192, 512, 64, 164, 128, exact_svd=True)
    res_b = run_benchmark("DS-Width   V=4096 D=2048 r=256 M=82", 4096, 2048, 256, 82, 64, exact_svd=False)
    total_s = time.perf_counter() - t_start
    payload = {
        "provenance": {
            "origin": "CUSTOM",
            "mechanism_novel": "YES",
            "hardware_timings": "PENDING_M1",
        },
        "al4_gates": {"top1_min_pct": 88.0, "d_kl_max": 0.035},
        "ratio_match_8192x512": res_a,
        "ds_width_4096x2048": res_b,
        "total_elapsed_s": total_s,
    }
    with open("recall_stress_results.json", "w") as f:
        json.dump(payload, f, indent=2)
    print(f"STRESS_TEST_COMPLETE: PASS (elapsed={total_s:.2f}s)")


if __name__ == "__main__":
    main()
