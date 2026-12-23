#!/usr/bin/env python3
"""Candidate #3 (Low-Rank Binary Factorization, 1.125 bpw/factor-elem, r = min(m,k)/2)
fast quality / reconstruction pre-check.  Wave 5 Module A2, Arithmetic Inventor (AL-2).

CPU-only numpy, deterministic (seed 42).  Synthetic transformer-like weight regimes on
scaled aspect ratios (no model checkpoints loaded).  Never reads
/workspace/custom-algo-lab/heldout/.

Methods (identical matrices):
  q4g64            MLX-style affine 4-bit, group 64             (4.50 bpw)
  ternary          Candidate #1 ternary, per-row group 64, absmean threshold + LS scale
  lrb_svd_sign     Candidate #3a truncated SVD -> sign-binarize factors, r = min(m,k)/2
  lrb_als_half     Candidate #3b ALS binary matrix factorization, r = min(m,k)/2
  lrb_als_budget   Candidate #3b ALS-BMF, budget-matched rank r = m*k/(m+k) (factor elems = m*k)
Binary factors: 1 bit/elem + FP16 scale per 128 contiguous factor elements = 1.125 bpw/elem.

Usage:  .venv/bin/python precheck_low_rank_binary.py [--out results.json]
"""
import argparse, json, math, os, platform, resource, sys, time
# Small matrices: multi-threaded BLAS oversubscribes and is slower here (measured).
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SEED = 42
GATES = {"dkl_max": 0.035, "top1_min": 0.88, "dppl_max": 0.03}
BIN_GROUP = 128
FP16_MAX = 65504.0
ALS_ITERS = 15
N_TOKENS = 64
VOCAB = 2048
N_SEQS = 4
OUTLIER_FRAC = 0.01
OUTLIER_GAIN = 10.0

SIM_SHAPES = [("square_1to1", 256, 256), ("ds_moe_2048to1408", 256, 176),
              ("qwen_mlp_1to3", 256, 768), ("square_512", 512, 512)]
REGIMES = ["powerlaw_a0.5", "powerlaw_a0.75", "powerlaw_a1.0", "gauss_outlier1pct"]
METHODS = ["q4g64", "ternary", "lrb_svd_sign", "lrb_als_half", "lrb_als_budget"]

# Full model dims (m = out features, k = in features), analytical accounting only.
FULL_SHAPES = [
    ("DS q", 3072, 2048), ("DS kv_a", 576, 2048), ("DS kv_b", 4096, 512), ("DS o", 2048, 2048),
    ("DS dense/shared MLP up", 2816, 2048), ("DS routed expert gate/up", 1408, 2048),
    ("DS routed expert down", 2048, 1408),
    ("Qwen q/o", 4096, 4096), ("Qwen k/v", 1024, 4096), ("Qwen gate/up", 12288, 4096),
    ("Qwen down", 4096, 12288),
]


# ----------------------------------------------------------------------------- byte budget
def ranks_for(m, k):
    return {"half": min(m, k) // 2, "budget": int(round(m * k / (m + k)))}


def factor_bits(m, k, r, group=BIN_GROUP):
    """A (m x r) grouped along r, B (r x k) grouped along k; 1 bit/elem + FP16 scale/group.
    Partial tail groups are counted as one scale each."""
    n_scales = m * math.ceil(r / group) + r * math.ceil(k / group)
    payload = r * (m + k)
    return {"payload_bits": payload, "n_scales": n_scales, "scale_bits": 16 * n_scales,
            "total_bits": payload + 16 * n_scales}


def ternary_bits(m, k, g=64):
    """Base-3 packing: 5 trits / byte (3^5 = 243 <= 256) + FP16 scale per row-group of g."""
    n_groups = m * math.ceil(k / g)
    return math.ceil(m * k / 5) * 8 + 16 * n_groups


def q4g64_bits(m, k, g=64):
    """4 bits/elem + FP16 scale + FP16 bias per group of 64."""
    return 4 * m * k + 32 * m * math.ceil(k / g)


def budget_row(name, m, k):
    rk = ranks_for(m, k)
    row = {"matrix": name, "m": m, "k": k, "orig_elems": m * k,
           "q4g64_bpw": q4g64_bits(m, k) / (m * k),
           "ternary_bpw": ternary_bits(m, k) / (m * k)}
    for mode, r in rk.items():
        fb = factor_bits(m, k, r)
        row[mode] = {"r": r, "factor_elems": r * (m + k),
                     "factor_elems_over_orig": r * (m + k) / (m * k),
                     "bpw_per_factor_elem": fb["total_bits"] / (r * (m + k)),
                     "effective_bpw": fb["total_bits"] / (m * k),
                     "bytes": fb["total_bits"] / 8,
                     "bytes_over_q4g64": fb["total_bits"] / q4g64_bits(m, k),
                     "bytes_over_ternary": fb["total_bits"] / ternary_bits(m, k)}
    # largest rank whose exact stored bits <= Q4G64 stored bits (iso-Q4 budget rank)
    r_iso = 0
    for r in range(1, min(m, k) + 1):
        if factor_bits(m, k, r)["total_bits"] <= q4g64_bits(m, k):
            r_iso = r
        else:
            break
    row["iso_q4_rank"] = r_iso
    row["iso_q4_rank_over_full_rank"] = r_iso / min(m, k)
    return row


# ----------------------------------------------------------------------------- packing
def pack_bits(signs):
    bits = (np.asarray(signs).ravel() > 0).astype(np.uint8)
    return np.packbits(bits, bitorder="little")


def unpack_bits(packed, n):
    bits = np.unpackbits(np.asarray(packed, np.uint8), bitorder="little")[:n]
    return np.where(bits > 0, 1.0, -1.0).astype(np.float32)


# ----------------------------------------------------------------------------- grouping helpers
def _groups(X, axis, g):
    X = np.moveaxis(np.asarray(X, np.float32), axis, -1)
    n = X.shape[-1]
    pad = (-n) % g
    if pad:
        X = np.concatenate([X, np.zeros(X.shape[:-1] + (pad,), np.float32)], axis=-1)
    return X.reshape(X.shape[:-1] + (X.shape[-1] // g, g)), n, pad


def _ungroups(G, axis, n, pad):
    X = G.reshape(G.shape[:-2] + (G.shape[-2] * G.shape[-1],))
    if pad:
        X = X[..., :n]
    return np.moveaxis(X, -1, axis)


def _fp16(x):
    return np.asarray(x, np.float32).astype(np.float16).astype(np.float32)


# ----------------------------------------------------------------------------- quantizers
def q4g64(W, g=64):
    """MLX affine 4-bit group-64 along K: scale=(max-min)/15, bias=min (both stored FP16)."""
    G, n, pad = _groups(W, -1, g)
    lo = G.min(-1, keepdims=True); hi = G.max(-1, keepdims=True)
    scale = _fp16((hi - lo) / 15.0); bias = _fp16(lo)
    q = np.clip(np.round((G - bias) / np.where(scale > 0, scale, 1.0)), 0, 15)
    return _ungroups(q * scale + bias, -1, n, pad)


def ternary(W, g=64):
    """Candidate #1 PTQ ternary: per-row groups of g along K.
    scale0 = mean|w| (absmean); threshold searched over c in {0.5..0.9} * scale0
    (optimal threshold), code = sign(w) if |w| > thr else 0; LS-optimal scale, stored FP16."""
    G, n, pad = _groups(W, -1, g)
    valid = np.ones_like(G)
    if pad:
        valid[..., g - pad:] = 0.0
    cnt = np.maximum(valid.sum(-1, keepdims=True), 1)
    s0 = np.sum(np.abs(G) * valid, -1, keepdims=True) / cnt
    best_err = None; best = None
    for c in (0.5, 0.6, 0.7, 0.75, 0.8, 0.9):
        Q = np.where(np.abs(G) > c * s0, np.sign(G), 0.0) * valid
        den = np.sum(Q * Q, -1, keepdims=True)
        a = np.where(den > 0, np.sum(G * Q, -1, keepdims=True) / np.maximum(den, 1), 0.0)
        err = np.sum((G - a * Q) ** 2 * valid, -1, keepdims=True)
        if best_err is None:
            best_err, best = err, (Q, a)
        else:
            take = err < best_err
            best_err = np.where(take, err, best_err)
            best = (np.where(take, Q, best[0]), np.where(take, a, best[1]))
    Q, a = best
    return _ungroups(Q * _fp16(a), -1, n, pad)


def binarize_grouped(X, axis, g=BIN_GROUP):
    """sign(X) * alpha, alpha = <x, sign(x)> / n (LS optimal) per group, alpha stored FP16.
    Returns (dequantized, signs, alpha)."""
    G, n, pad = _groups(X, axis, g)
    S = np.where(G >= 0, 1.0, -1.0).astype(np.float32)
    if pad:
        # padding sits at the END of the axis, i.e. only in the tail of the LAST group
        mask = np.ones(G.shape[-2:], np.float32); mask[-1, g - pad:] = 0.0
        S = S * mask
    # scale magnitude is stored in FP16; keep the magnitude (never overflow to inf)
    alpha = _fp16(np.abs(np.sum(G * S, -1, keepdims=True) / np.maximum(np.sum(S * S, -1, keepdims=True), 1)))
    alpha = np.minimum(alpha, FP16_MAX)
    return _ungroups(S * alpha, axis, n, pad), _ungroups(S, axis, n, pad), alpha


def binary_storage_roundtrip(X, axis, g=BIN_GROUP):
    """Binarize -> pack signs to bits + FP16 scales -> unpack -> dequantize.
    Returns (dequantized_from_storage, dequantized_direct)."""
    X = np.asarray(X, np.float32)
    Q, S, alpha = binarize_grouped(X, axis, g)
    packed = pack_bits(S)
    S2 = unpack_bits(packed, S.size).reshape(S.shape)
    if not np.array_equal(S2[S != 0], S[S != 0]):
        raise AssertionError("binary pack/unpack roundtrip mismatch")
    # re-apply the stored FP16 group scales along 'axis' (tail groups included)
    G, n, pad = _groups(S2, axis, g)
    stored_alpha = alpha.astype(np.float16).astype(np.float32)
    deq = _ungroups(G * stored_alpha, axis, n, pad)
    return deq.astype(np.float32), Q


def svd_factors(W, rmax):
    U, s, Vt = np.linalg.svd(np.asarray(W, np.float64), full_matrices=False)
    U, s, Vt = U[:, :rmax], s[:rmax], Vt[:rmax]
    return U, s, Vt


def split_svd(U, s, Vt, r):
    sq = np.sqrt(s[:r])
    A = U[:, :r] * sq[None, :]
    B = sq[:, None] * Vt[:r]
    return A, B


def balance_components(A, B):
    """Remove the per-component scale gauge (A[:, j] * c, B[j, :] / c): equalize the
    column norm of A with the row norm of B.  Product A @ B is unchanged; keeps the
    stored FP16 group scales in a representable range."""
    na = np.linalg.norm(A, axis=0); nb = np.linalg.norm(B, axis=1)
    ok = (na > 0) & (nb > 0)
    c = np.where(ok, np.sqrt(nb / np.where(na > 0, na, 1.0)), 1.0)
    return A * c[None, :], B / c[:, None]


def quant_factors(A, B):
    A, B = balance_components(np.asarray(A, np.float64), np.asarray(B, np.float64))
    Aq, _, _ = binarize_grouped(A, axis=1)
    Bq, _, _ = binarize_grouped(B, axis=1)
    return Aq, Bq


def svd_sign_binary(svd, r):
    A, B = split_svd(*svd, r)
    Aq, Bq = quant_factors(A, B)
    return (Aq @ Bq).astype(np.float32)


def _solve(G, rhs, ridge):
    lam = ridge * (np.trace(G) / G.shape[0] + 1e-30)
    return np.linalg.solve(G + lam * np.eye(G.shape[0]), rhs)


def als_bmf(W, r, svd, iters=ALS_ITERS, ridge=1e-4):
    """Alternating least squares binary matrix factorization.
    Init: SVD split + sign.  Each iteration: fix binary Bq, LS-solve real A; binarize A
    (group-128 FP16 scales); fix Aq, LS-solve real B; binarize B.  Keeps the iterate with the
    lowest reconstruction error (monotone best-so-far)."""
    W = np.asarray(W, np.float64)
    A, B = split_svd(*svd, r)
    Aq, Bq = quant_factors(A, B)
    Aq = Aq.astype(np.float64); Bq = Bq.astype(np.float64)
    best = Aq @ Bq
    best_err = np.sum((W - best) ** 2)
    for _ in range(iters):
        A = _solve(Bq @ Bq.T, Bq @ W.T, ridge).T
        Aq = quant_factors(A, Bq)[0].astype(np.float64)
        B = _solve(Aq.T @ Aq, Aq.T @ W, ridge)
        Bq = quant_factors(Aq, B)[1].astype(np.float64)
        Wh = Aq @ Bq
        err = np.sum((W - Wh) ** 2)
        if err < best_err:
            best_err, best = err, Wh
    return best.astype(np.float32)


def fp_lowrank(svd, r):
    U, s, Vt = svd
    return ((U[:, :r] * s[:r]) @ Vt[:r]).astype(np.float32)


# ----------------------------------------------------------------------------- metrics
def rel_frob(W, Wh):
    return float(np.linalg.norm(np.asarray(W, np.float64) - Wh) / np.linalg.norm(np.asarray(W, np.float64)))


def snr_db(W, Wh):
    e = rel_frob(W, Wh)
    return float(-20.0 * math.log10(max(e, 1e-30)))


def log_softmax(z):
    z = np.asarray(z, np.float64)
    z = z - z.max(-1, keepdims=True)
    return z - np.log(np.exp(z).sum(-1, keepdims=True))


def kl_ref_approx(lr, la):
    a = log_softmax(lr); b = log_softmax(la)
    return float(np.mean(np.sum(np.exp(a) * (a - b), -1)))


def top1_agreement(lr, la):
    return float(np.mean(np.argmax(lr, -1) == np.argmax(la, -1)))


def cosine_rows(a, b):
    a = np.asarray(a, np.float64).reshape(len(a), -1); b = np.asarray(b, np.float64).reshape(len(b), -1)
    num = np.sum(a * b, -1); den = np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1)
    return float(np.mean(num / np.maximum(den, 1e-30)))


def rel_l2_rows(a, b):
    a = np.asarray(a, np.float64).reshape(len(a), -1); b = np.asarray(b, np.float64).reshape(len(b), -1)
    return float(np.mean(np.linalg.norm(a - b, axis=-1) / np.maximum(np.linalg.norm(a, axis=-1), 1e-30)))


def nll(logits, targets):
    ls = log_softmax(logits)
    return float(-np.mean(ls[np.arange(len(targets)), targets]))


# ----------------------------------------------------------------------------- synthesis
def synth_weight(rng, m, k, regime):
    if regime.startswith("powerlaw_a"):
        alpha = float(regime.split("_a")[1])
        n = min(m, k)
        s = (np.arange(1, n + 1, dtype=np.float64)) ** (-alpha)
        U = np.linalg.qr(rng.standard_normal((m, n)))[0]
        V = np.linalg.qr(rng.standard_normal((k, n)))[0]
        W = (U * s) @ V.T
    elif regime == "gauss_outlier1pct":
        W = rng.standard_normal((m, k))
        n_out = max(1, int(round(OUTLIER_FRAC * k)))
        cols = rng.choice(k, n_out, replace=False)
        W[:, cols] *= OUTLIER_GAIN
    else:
        raise ValueError(regime)
    return (W / W.std()).astype(np.float32)


def heavy_tailed_acts(rng, n, k):
    """Gaussian activations with 1% outlier channels amplified x10 (fixed channel set per call)."""
    X = rng.standard_normal((n, k))
    n_out = max(1, int(round(OUTLIER_FRAC * k)))
    cols = rng.choice(k, n_out, replace=False)
    X[:, cols] *= OUTLIER_GAIN
    return X.astype(np.float32)


def apply_method(W, method, svd=None):
    m, k = W.shape
    rk = ranks_for(m, k)
    if method == "q4g64":
        return q4g64(W)
    if method == "ternary":
        return ternary(W)
    if svd is None:
        svd = svd_factors(W, max(rk.values()))
    if method == "lrb_svd_sign":
        return svd_sign_binary(svd, rk["half"])
    if method == "lrb_als_half":
        return als_bmf(W, rk["half"], svd)
    if method == "lrb_als_budget":
        return als_bmf(W, rk["budget"], svd)
    if method == "fp16":
        return W
    raise ValueError(method)


# ----------------------------------------------------------------------------- single layer
def single_layer_suite(rng):
    rows = []
    timing = {}
    for sname, m, k in SIM_SHAPES:
        for regime in REGIMES:
            W = synth_weight(rng, m, k, regime)
            X = heavy_tailed_acts(rng, 256, k)
            Y = X @ W.T
            t0 = time.perf_counter()
            svd = svd_factors(W, max(ranks_for(m, k).values()))
            timing[f"svd_{sname}"] = time.perf_counter() - t0
            rk = ranks_for(m, k)
            rec = {"shape": sname, "m": m, "k": k, "regime": regime,
                   "r_half": rk["half"], "r_budget": rk["budget"], "methods": {}}
            for meth in METHODS:
                t0 = time.perf_counter()
                Wh = apply_method(W, meth, svd)
                dt = time.perf_counter() - t0
                Yh = X @ Wh.T
                rec["methods"][meth] = {"rel_frob_err": rel_frob(W, Wh), "snr_db": snr_db(W, Wh),
                                        "out_cosine": cosine_rows(Y, Yh), "out_rel_l2": rel_l2_rows(Y, Yh),
                                        "quantize_seconds": dt}
            for mode, r in rk.items():
                Wf = fp_lowrank(svd, r)
                rec[f"fp_lowrank_{mode}_rel_frob_err"] = rel_frob(W, Wf)
            rows.append(rec)
    return rows, timing


# ----------------------------------------------------------------------------- multi-layer proxy
def rmsnorm(x, eps=1e-6):
    return x / np.sqrt(np.mean(x * x, -1, keepdims=True) + eps)


def silu(x):
    return x / (1.0 + np.exp(-x))


class Proxy:
    """Decoder-linear residual proxy.
    Attention sublayer: causal linear attention surrogate (no softmax) with q/k/v/o projections
    scaled to the target model's aspect ratios.  MLP: SwiGLU (gate/up/down).
    Pre-norm RMSNorm + residual.  Final RMSNorm + unquantized LM head (V x d)."""

    def __init__(self, rng, kind, d, n_layers, regime):
        self.kind, self.d, self.n_layers = kind, d, n_layers
        if kind == "ds":
            n_heads, hd, ff, kv_a = 4, 64, 176, 72       # DS: 16 heads x 128, ff 1408/2048, kv_lora 512+64
            n_kv = 4
        else:
            n_heads, hd, ff = 4, 64, 768                 # Qwen: 32 heads x 128, 8 KV heads, ff 12288/4096
            n_kv = 1
        self.n_heads, self.hd, self.n_kv = n_heads, hd, n_kv
        mk = lambda m, k: synth_weight(rng, m, k, regime)
        self.layers = []
        for _ in range(n_layers):
            L = {"q": mk(n_heads * hd, d), "o": mk(d, n_heads * hd)}
            if kind == "ds":
                L["kv_a"] = mk(kv_a, d)
                L["kv_b"] = mk(2 * n_kv * hd, kv_a)
            else:
                L["k"] = mk(n_kv * hd, d)
                L["v"] = mk(n_kv * hd, d)
            L["gate"] = mk(ff, d); L["up"] = mk(ff, d); L["down"] = mk(d, ff)
            self.layers.append(L)
        self.lm_head = (rng.standard_normal((VOCAB, d)) / math.sqrt(d)).astype(np.float32)

    def weight_names(self):
        return list(self.layers[0].keys())

    def quantized(self, method):
        if method == "fp16":
            return self
        p = Proxy.__new__(Proxy)
        p.__dict__.update(self.__dict__)
        p.layers = []
        for L in self.layers:
            p.layers.append({n: apply_method(W, method) for n, W in L.items()})
        return p

    def forward(self, x, depth=None):
        depth = self.n_layers if depth is None else depth
        H, hd = self.n_heads, self.hd
        T = x.shape[0]
        mask = np.tril(np.ones((T, T), np.float32))
        for L in self.layers[:depth]:
            h = rmsnorm(x)
            q = (h @ L["q"].T).reshape(T, H, hd)
            if self.kind == "ds":
                kv = h @ L["kv_a"].T @ L["kv_b"].T
                k_, v_ = np.split(kv, 2, -1)
            else:
                k_, v_ = h @ L["k"].T, h @ L["v"].T
            k_ = k_.reshape(T, self.n_kv, hd); v_ = v_.reshape(T, self.n_kv, hd)
            rep = H // self.n_kv
            k_ = np.repeat(k_, rep, 1); v_ = np.repeat(v_, rep, 1)
            q = q / np.sqrt(hd)
            att = np.einsum("thd,shd->hts", q, k_) * mask
            att = att / np.maximum(np.abs(att).sum(-1, keepdims=True), 1e-6)
            o = np.einsum("hts,shd->thd", att, v_).reshape(T, H * hd)
            x = x + o @ L["o"].T
            h = rmsnorm(x)
            x = x + (silu(h @ L["gate"].T) * (h @ L["up"].T)) @ L["down"].T
        return rmsnorm(x) @ self.lm_head.T


def logit_metrics(lr, la, targets):
    kl = kl_ref_approx(lr, la)
    nll_r, nll_a = nll(lr, targets), nll(la, targets)
    # dPPL under the reference model's own distribution (exact expectation of the NLL delta):
    #   dPPL_expected = exp(mean D_KL(p_ref || p_approx)) - 1
    # dPPL_sampled: NLL of sampled reference tokens.
    return {"dkl": kl, "top1": top1_agreement(lr, la),
            "dppl": math.exp(kl) - 1.0,
            "dppl_sampled": math.exp(nll_a - nll_r) - 1.0,
            "logit_cosine": cosine_rows(lr, la),
            "ppl_ref_sampled": math.exp(nll_r), "ppl_approx_sampled": math.exp(nll_a)}


def gates_ok(mm):
    return bool(mm["dkl"] <= GATES["dkl_max"] and mm["top1"] >= GATES["top1_min"]
                and mm["dppl"] <= GATES["dppl_max"])


def make_inputs(rng, d):
    xs, tg = [], []
    for _ in range(N_SEQS):
        xs.append(heavy_tailed_acts(rng, N_TOKENS, d))
    return xs


def sample_tokens(rng, logits):
    pr = np.exp(log_softmax(logits))
    pr = pr / pr.sum(-1, keepdims=True)
    u = rng.random((pr.shape[0], 1))
    return (np.cumsum(pr, -1) < u).sum(-1).clip(max=pr.shape[1] - 1)


def proxy_suite(rng, kind, d, n_layers, regime, depths):
    px = Proxy(rng, kind, d, n_layers, regime)
    xs = make_inputs(rng, d)
    refs = {dep: [px.forward(x, dep) for x in xs] for dep in depths}
    targets = {dep: [sample_tokens(rng, l) for l in refs[dep]] for dep in depths}
    qcache = {}
    out = {"kind": kind, "d": d, "n_layers": n_layers, "regime": regime, "depths": {}}
    for meth in METHODS:
        t0 = time.perf_counter()
        qcache[meth] = px.quantized(meth)
        tq = time.perf_counter() - t0
        for dep in depths:
            lrs, las, tgs = [], [], []
            for i, x in enumerate(xs):
                lrs.append(refs[dep][i]); las.append(qcache[meth].forward(x, dep)); tgs.append(targets[dep][i])
            mm = logit_metrics(np.concatenate(lrs), np.concatenate(las), np.concatenate(tgs))
            mm["passes_all_gates"] = gates_ok(mm)
            mm["quantize_seconds"] = tq
            out["depths"].setdefault(str(dep), {})[meth] = mm
    return out


# ----------------------------------------------------------------------------- aggregation / verdict
def mean_of(vals):
    return float(np.mean(vals))


def aggregate_single(rows):
    agg = {}
    for meth in METHODS:
        agg[meth] = {key: mean_of([r["methods"][meth][key] for r in rows])
                     for key in ("rel_frob_err", "snr_db", "out_cosine", "out_rel_l2")}
    by_regime = {}
    for regime in REGIMES:
        by_regime[regime] = {meth: {key: mean_of([r["methods"][meth][key] for r in rows if r["regime"] == regime])
                                    for key in ("rel_frob_err", "out_cosine")} for meth in METHODS}
    return agg, by_regime


def aggregate_proxy(suites, full_depth_key):
    """Pool over regimes: mean D_KL, mean top-1, mean dPPL, mean cosine at each depth."""
    res = {}
    depths = list(suites[0]["depths"].keys())
    for dep in depths:
        res[dep] = {}
        for meth in METHODS:
            ms = [s["depths"][dep][meth] for s in suites]
            res[dep][meth] = {key: mean_of([m[key] for m in ms]) for key in
                              ("dkl", "top1", "dppl", "dppl_sampled", "logit_cosine")}
            res[dep][meth]["worst_dkl"] = max(m["dkl"] for m in ms)
            res[dep][meth]["worst_top1"] = min(m["top1"] for m in ms)
            res[dep][meth]["regimes_passing"] = int(sum(m["passes_all_gates"] for m in ms))
            res[dep][meth]["n_regimes"] = len(ms)
            res[dep][meth]["passes_all_gates"] = gates_ok(res[dep][meth])
    return res


C3 = ["lrb_svd_sign", "lrb_als_half", "lrb_als_budget"]


def decide_verdict(proxy_aggs):
    """PASS TO KERNEL only if at least one Candidate #3 variant clears all three AL-4 gates
    (pooled over regimes) at full depth on BOTH the DS-27 and Qwen-36 proxies."""
    detail = {}
    passing = []
    for meth in C3:
        ok_all = True
        for pname, (agg, dep) in proxy_aggs.items():
            mm = agg[dep][meth]
            ok = gates_ok(mm) and mm["regimes_passing"] == mm["n_regimes"]
            detail[f"{pname}:{meth}"] = {"dkl": mm["dkl"], "top1": mm["top1"], "dppl": mm["dppl"],
                                         "regimes_passing": mm["regimes_passing"], "passes": ok}
            ok_all = ok_all and ok
        if ok_all:
            passing.append(meth)
    return ("PASS TO KERNEL" if passing else "KILL ON QUALITY"), passing, detail


# ----------------------------------------------------------------------------- main
def run(out_path):
    t_start = time.perf_counter()
    rng = np.random.default_rng(SEED)
    budget = {"simulated_scaled": [budget_row(n, m, k) for n, m, k in SIM_SHAPES],
              "full_model_dims_analytical": [budget_row(n, m, k) for n, m, k in FULL_SHAPES]}
    t0 = time.perf_counter()
    single, svd_timing = single_layer_suite(rng)
    t_single = time.perf_counter() - t0
    s_agg, s_by_reg = aggregate_single(single)
    t0 = time.perf_counter()
    ds = [proxy_suite(np.random.default_rng([SEED, 1, i]), "ds", 256, 27, reg, (1, 6, 27))
          for i, reg in enumerate(REGIMES)]
    t_ds = time.perf_counter() - t0
    t0 = time.perf_counter()
    qw = [proxy_suite(np.random.default_rng([SEED, 2, i]), "qwen", 256, 36, reg, (1, 6, 36))
          for i, reg in enumerate(REGIMES)]
    t_qw = time.perf_counter() - t0
    ds_agg = aggregate_proxy(ds, "27")
    qw_agg = aggregate_proxy(qw, "36")
    verdict, passing, detail = decide_verdict({"ds27": (ds_agg, "27"), "qwen36": (qw_agg, "36")})
    total = time.perf_counter() - t_start
    peak_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    killed = verdict == "KILL ON QUALITY"
    results = {
        "candidate": "#3 Low-Rank Binary Factorization (1.125 bpw per factor elem, r = min(m,k)/2)",
        "module": "Wave 5 Module A2 / Priority #3 (CONDITIONAL quality pre-check)",
        "seed": SEED, "gates": GATES, "als_iters": ALS_ITERS, "binary_scale_group": BIN_GROUP,
        "verdict": verdict, "passing_c3_variants": passing, "verdict_detail": detail,
        "provenance": {"origin": "CUSTOM", "mechanism_novel": "YES",
                       "hardware_timings": "N/A (KILLED_BEFORE_KERNEL)" if killed else "PENDING_M1"},
        "evaluation_basis": "synthetic transformer-like weights/activations (no checkpoint weights, no held-out data)",
        "dppl_definition": "dPPL = exp(mean D_KL(p_ref||p_approx)) - 1 (expected perplexity ratio under the reference distribution); dppl_sampled uses sampled reference tokens",
        "byte_budget": budget,
        "single_layer": {"aggregate_mean": s_agg, "by_regime_mean_over_shapes": s_by_reg, "per_case": single},
        "multilayer_proxy": {"ds_27layer": {"aggregate": ds_agg, "per_regime": ds},
                             "qwen_36layer": {"aggregate": qw_agg, "per_regime": qw},
                             "tokens_per_regime": N_SEQS * N_TOKENS, "vocab": VOCAB},
        "runtime": {"single_layer_seconds": t_single, "ds_proxy_seconds": t_ds, "qwen_proxy_seconds": t_qw,
                    "total_seconds": total, "peak_rss_mb": peak_mb,
                    "numpy": np.__version__, "python": sys.version.split()[0], "platform": platform.platform()},
    }
    with open(out_path, "w") as f:
        json.dump(results, f, indent=1)
    print_summary(results)
    return results


def print_summary(R):
    print("=" * 100)
    print("Candidate #3 Low-Rank Binary pre-check | seed", R["seed"], "| VERDICT:", R["verdict"])
    print("=" * 100)
    print("\n[Byte accounting, full model dims]  binary factor = 1 bit + FP16 scale / 128 elems")
    print(f"{'matrix':26s} {'m':>6s} {'k':>6s} | {'r_half':>6s} {'bpw/el':>7s} {'eff bpw':>8s} {'B/Q4':>6s} | {'r_budg':>6s} {'eff bpw':>8s} {'B/Q4':>6s} | {'tern bpw':>8s} {'isoQ4 r':>7s}")
    for b in R["byte_budget"]["full_model_dims_analytical"] + R["byte_budget"]["simulated_scaled"]:
        h, g = b["half"], b["budget"]
        print(f"{b['matrix']:26s} {b['m']:6d} {b['k']:6d} | {h['r']:6d} {h['bpw_per_factor_elem']:7.4f} {h['effective_bpw']:8.4f} {h['bytes_over_q4g64']:6.3f} | {g['r']:6d} {g['effective_bpw']:8.4f} {g['bytes_over_q4g64']:6.3f} | {b['ternary_bpw']:8.4f} {b['iso_q4_rank']:7d}")
    print("\n[Single-layer reconstruction] mean over 4 shapes x 4 regimes (256 tokens, heavy-tailed acts)")
    print(f"{'method':16s} {'rel_frob_err':>13s} {'SNR dB':>8s} {'out cos':>8s} {'out relL2':>10s}")
    for mth in METHODS:
        a = R["single_layer"]["aggregate_mean"][mth]
        print(f"{mth:16s} {a['rel_frob_err']:13.4f} {a['snr_db']:8.2f} {a['out_cosine']:8.4f} {a['out_rel_l2']:10.4f}")
    print("  per regime (rel_frob_err / out cos):")
    for reg, d in R["single_layer"]["by_regime_mean_over_shapes"].items():
        print(f"   {reg:18s} " + "  ".join(f"{m}={d[m]['rel_frob_err']:.3f}/{d[m]['out_cosine']:.3f}" for m in METHODS))
    print("  per case rel_frob_err:")
    for r in R["single_layer"]["per_case"]:
        print(f"   {r['shape']:18s} {r['regime']:18s} r=({r['r_half']},{r['r_budget']}) " +
              "  ".join(f"{m}={r['methods'][m]['rel_frob_err']:.3f}" for m in METHODS) +
              f"  fpLR_half={r['fp_lowrank_half_rel_frob_err']:.3f}")
    for pname, key in (("ds_27layer", "DS 27-layer proxy"), ("qwen_36layer", "Qwen 36-layer proxy")):
        agg = R["multilayer_proxy"][pname]["aggregate"]
        print(f"\n[Multi-layer {key}] pooled over 4 regimes x {R['multilayer_proxy']['tokens_per_regime']} tokens; gates D_KL<=0.035, top-1>=88%, dPPL<=+3%")
        print(f"{'depth':>5s} {'method':16s} {'D_KL':>9s} {'top-1':>7s} {'dPPL':>10s} {'dPPL_smp':>10s} {'logit cos':>9s} {'regimes pass':>12s}  gate")
        for dep, d in agg.items():
            for mth in METHODS:
                a = d[mth]
                print(f"{dep:>5s} {mth:16s} {a['dkl']:9.4f} {a['top1']*100:6.2f}% {a['dppl']*100:+9.2f}% {a['dppl_sampled']*100:+9.2f}% {a['logit_cosine']:9.4f} {a['regimes_passing']:>7d}/{a['n_regimes']:<4d}  {'PASS' if a['passes_all_gates'] else 'FAIL'}")
    rt = R["runtime"]
    print(f"\nruntime: total {rt['total_seconds']:.2f}s (single {rt['single_layer_seconds']:.2f}s, DS proxy {rt['ds_proxy_seconds']:.2f}s, Qwen proxy {rt['qwen_proxy_seconds']:.2f}s), peak RSS {rt['peak_rss_mb']:.0f} MB")
    print("VERDICT:", R["verdict"], "| hardware_timings:", R["provenance"]["hardware_timings"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(HERE, "results.json"))
    a = ap.parse_args()
    run(a.out)
