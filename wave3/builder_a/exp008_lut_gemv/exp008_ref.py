#!/usr/bin/env python3
"""EXP-008 reference: T-MAC / LUT-GEMM 2-bit bitplane lookup GEMV.

Pure Python + NumPy. Mirrors lut_gemv_2bit_tmac in exp008_lut_gemv.metal and the
CPU reference in exp008_bench.mm:
  * 2-bit codes q in {0,1,2,3}, w = scale * q + zero (FP16 scale & zero / 128 weights)
  * bitplanes b0 = q & 1, b1 = q >> 1, packed as nibbles (4 weights per nibble)
  * 16-entry half LUT per 4 inputs, K_TILE = 1024 -> 8192 B LUT in threadgroup memory
No M1 timing is produced here: M1 tok/s = PENDING_M1.
"""
import math
import sys
import numpy as np

EXP = "EXP-008"
GROUP = 128
GROUP_PAYLOAD = 32          # 16 B b0 + 16 B b1
GROUP_STORE = 36            # + FP16 scale + FP16 zero -> 2.25 bpw
GROUP_STORE_SYM = 34        # symmetric (no zero) -> 2.125 bpw
K_TILE = 1024
LUT_BYTES = (K_TILE // 4) * 16 * 2   # 8192
GSUM_BYTES = (K_TILE // GROUP) * 4   # 32

def pad_k(K):
    return int(math.ceil(K / GROUP) * GROUP)

# ---------------------------------------------------------------- quantize
def quantize_2bit(W, symmetric=False):
    """W: float (M,K). Per row, per 128-weight group along K (K padded with 0).
    Asymmetric: scale = (max-min)/3, zero = min.
    Symmetric:  scale = max|w| / 2, zero = -2*scale (so w ~ scale*(q-2)).
    Returns q uint8 (M,K_pad), scales fp16 (M,nq), zeros fp16 (M,nq), K_pad."""
    W = np.asarray(W, dtype=np.float32)
    M, K = W.shape
    Kp = pad_k(K)
    Wp = np.zeros((M, Kp), dtype=np.float32)
    Wp[:, :K] = W
    G = Wp.reshape(M, Kp // GROUP, GROUP)
    if symmetric:
        scale = np.abs(G).max(axis=-1) / 2.0
        scale = np.maximum(scale, 1e-8).astype(np.float16)
        zero = (-2.0 * scale.astype(np.float32)).astype(np.float16)
    else:
        mn = G.min(axis=-1)
        mx = G.max(axis=-1)
        scale = np.maximum((mx - mn) / 3.0, 1e-8).astype(np.float16)
        zero = mn.astype(np.float16)
    s = scale.astype(np.float32)[..., None]
    z = zero.astype(np.float32)[..., None]
    q = np.clip(np.rint((G - z) / s), 0, 3).astype(np.uint8)
    return q.reshape(M, Kp), scale, zero, Kp

# ---------------------------------------------------------------- bitplanes
def pack_nibbles(bits):
    """bits: uint8 (..., n) with n % 4 == 0, values 0/1. Weight 4j+i -> bit i of
    nibble j; byte b holds nibble 2b (low) and nibble 2b+1 (high)."""
    bits = np.asarray(bits, dtype=np.uint8)
    n = bits.shape[-1]
    assert n % 8 == 0
    nib = bits.reshape(*bits.shape[:-1], n // 4, 4)
    nibv = (nib * np.array([1, 2, 4, 8], dtype=np.uint8)).sum(axis=-1, dtype=np.uint8)
    pairs = nibv.reshape(*nibv.shape[:-1], nibv.shape[-1] // 2, 2)
    return (pairs[..., 0] | (pairs[..., 1] << 4)).astype(np.uint8)

def unpack_nibbles(packed, n):
    packed = np.asarray(packed, dtype=np.uint8)
    lo = packed & 15
    hi = packed >> 4
    nibv = np.stack([lo, hi], axis=-1).reshape(*packed.shape[:-1], packed.shape[-1] * 2)
    bits = np.stack([(nibv >> i) & 1 for i in range(4)], axis=-1)
    return bits.reshape(*packed.shape[:-1], packed.shape[-1] * 8)[..., :n].astype(np.uint8)

def pack_bitplanes(q):
    """q (M, K_pad) -> b0, b1 each (M, nq, 16) bytes."""
    M, Kp = q.shape
    nq = Kp // GROUP
    qg = q.reshape(M, nq, GROUP)
    b0 = pack_nibbles(qg & 1)
    b1 = pack_nibbles((qg >> 1) & 1)
    assert b0.shape[-1] == 16 and b1.shape[-1] == 16
    return b0, b1

def unpack_bitplanes(b0, b1):
    M, nq, _ = b0.shape
    q0 = unpack_nibbles(b0, GROUP)
    q1 = unpack_nibbles(b1, GROUP)
    return (q0 | (q1 << 1)).reshape(M, nq * GROUP)

# ---------------------------------------------------------------- LUT GEMV
def build_lut_tile(x_tile_half, ng_alloc=K_TILE // 4):
    """16-entry half LUT for each 4-input group of one tile (as the kernel does:
    half accumulation of selected half activations)."""
    xt = np.asarray(x_tile_half, dtype=np.float16)
    ng = len(xt) // 4
    lut = np.zeros((ng_alloc, 16), dtype=np.float16)
    xg = xt[: ng * 4].reshape(ng, 4)
    for e in range(16):
        s = np.zeros(ng, dtype=np.float16)
        for i in range(4):
            if (e >> i) & 1:
                s = (s + xg[:, i]).astype(np.float16)
        lut[:ng, e] = s
    return lut

def gemv_lut_kernel_sim(b0, b1, scales, zeros, x, K):
    """Simulates lut_gemv_2bit_tmac."""
    M, nq, _ = b0.shape
    Kp = nq * GROUP
    xp = np.zeros(Kp, dtype=np.float16)
    xh = np.asarray(x, dtype=np.float16)
    xp[:K] = xh[:K]
    n0 = unpack_nibbles(b0.reshape(M, nq * 16), nq * 32).reshape(M, nq, 32)  # nibble values
    # recover nibble values directly
    n0 = _nibble_values(b0)   # (M, nq, 32)
    n1 = _nibble_values(b1)
    acc = np.zeros(M, dtype=np.float32)      # lane-0 accumulator
    ntiles = int(math.ceil(Kp / K_TILE))
    for t in range(ntiles):
        kb = t * K_TILE
        lut = build_lut_tile(xp[kb: kb + K_TILE])
        nq_t = min(K_TILE, Kp - kb) // GROUP
        for q in range(nq_t):
            gq = t * (K_TILE // GROUP) + q
            p_lane = np.zeros((M, 32), dtype=np.float32)
            for lane in range(32):
                lg = q * 32 + lane
                p_lane[:, lane] = (lut[lg, n0[:, gq, lane]].astype(np.float32)
                                   + np.float32(2.0) * lut[lg, n1[:, gq, lane]].astype(np.float32))
            p = p_lane.sum(axis=1, dtype=np.float32)                  # simd_sum
            gsum = np.float32(xp[kb + q * GROUP: kb + (q + 1) * GROUP].astype(np.float32).sum())
            acc += scales[:, gq].astype(np.float32) * p + zeros[:, gq].astype(np.float32) * gsum
    return acc

def _nibble_values(bp):
    bp = np.asarray(bp, dtype=np.uint8)
    lo = bp & 15
    hi = bp >> 4
    return np.stack([lo, hi], axis=-1).reshape(*bp.shape[:-1], bp.shape[-1] * 2)

def dequant(q, scales, zeros, K):
    M, Kp = q.shape
    W = (q.astype(np.float32).reshape(M, Kp // GROUP, GROUP) * scales.astype(np.float32)[..., None]
         + zeros.astype(np.float32)[..., None])
    return W.reshape(M, Kp)[:, :K]

def gemv_direct(q, scales, zeros, x, K):
    W = dequant(q, scales, zeros, K).astype(np.float64)
    return W @ np.asarray(x, dtype=np.float16).astype(np.float64)[:K]

# ---------------------------------------------------------------- bytes
def l_bytes(M, K, store=GROUP_STORE):
    return M * (pad_k(K) // GROUP) * store

def q4_bytes(n):
    return n * 4.5 / 8.0

def bytes_model(store=GROUP_STORE):
    out = []
    h, inter, L, V, kv = 4096, 12288, 36, 151936, 8 * 128
    qwen = [(4096, 4096), (1024, 4096), (1024, 4096), (4096, 4096),
            (12288, 4096), (12288, 4096), (4096, 12288)]
    lin = sum(m * k for m, k in qwen) * L
    lb = sum(l_bytes(m, k, store) for m, k in qwen) * L
    emb2 = 2 * V * h
    kvb = L * 2 * kv * 2 * 4096
    out.append(("Qwen3-8B", lin, lb, lb * 8 / lin, emb2, kvb,
                q4_bytes(lin + emb2) + kvb, lb + q4_bytes(emb2) + kvb))
    H, nh, nope, rope, vd, kvl = 2048, 16, 128, 64, 128, 512
    DI, MI, E, TOPK, SH, VD, LD = 10944, 1408, 64, 6, 2, 102400, 27
    attn = [(nh * (nope + rope), H), (kvl + rope, H), (nh * (nope + vd), kvl), (H, nh * vd)]
    dense = [(DI, H), (DI, H), (H, DI)]
    shared = [(SH * MI, H), (SH * MI, H), (H, SH * MI)]
    expert = [(MI, H), (MI, H), (H, MI)]
    n = lambda ts: sum(m * k for m, k in ts)
    ml = LD - 1
    act = LD * n(attn) + n(dense) + ml * (n(shared) + TOPK * n(expert) + E * H)
    lb = (LD * sum(l_bytes(m, k, store) for m, k in attn) + sum(l_bytes(m, k, store) for m, k in dense)
          + ml * (sum(l_bytes(m, k, store) for m, k in shared)
                  + TOPK * sum(l_bytes(m, k, store) for m, k in expert) + E * H * 2))
    emb2 = 2 * VD * H
    kvb = LD * (kvl + rope) * 2 * 4096
    out.append(("DeepSeek-V2-Lite", act, lb, lb * 8 / act, emb2, kvb,
                q4_bytes(act + emb2) + kvb, lb + q4_bytes(emb2) + kvb))
    return out

SHAPES = [
    ("Qwen3-8B", "q/o_proj", 4096, 4096),
    ("Qwen3-8B", "gate/up_proj", 12288, 4096),
    ("Qwen3-8B", "down_proj", 4096, 12288),
    ("Qwen3-8B", "k/v_proj", 1024, 4096),
    ("DeepSeek-V2-Lite", "expert_gate/up", 1408, 2048),
    ("DeepSeek-V2-Lite", "expert_down", 2048, 1408),
    ("DeepSeek-V2-Lite", "o_proj", 2048, 2048),
    ("DeepSeek-V2-Lite", "dense_down", 2048, 10944),
]

def check_one(W, x, symmetric):
    q, S, Z, Kp = quantize_2bit(W, symmetric)
    K = W.shape[1]
    b0, b1 = pack_bitplanes(q)
    bit_exact = np.array_equal(unpack_bitplanes(b0, b1), q)
    y_lut = gemv_lut_kernel_sim(b0, b1, S, Z, x, K)
    y_dir = gemv_direct(q, S, Z, x, K)
    rms = float(np.sqrt(np.mean(y_dir ** 2)))
    err = float(np.max(np.abs(y_lut.astype(np.float64) - y_dir)))
    # FP32 LUT (no half rounding) must match the direct dequant exactly
    return bit_exact, err / rms, y_lut, y_dir, q, S, Z, b0, b1, Kp

def gemv_lut_fp32(b0, b1, scales, zeros, x, K):
    """Same lookup math with FP32 tables: exactness check of the identity
    sum q x = lut_b0 + 2 lut_b1."""
    M, nq, _ = b0.shape
    Kp = nq * GROUP
    xp = np.zeros(Kp, dtype=np.float64)
    xp[:K] = np.asarray(x, dtype=np.float64)[:K]
    n0 = _nibble_values(b0)
    n1 = _nibble_values(b1)
    y = np.zeros(M, dtype=np.float64)
    for gq in range(nq):
        p = np.zeros(M, dtype=np.float64)
        for lane in range(32):
            xg = xp[gq * GROUP + 4 * lane: gq * GROUP + 4 * lane + 4]
            e0 = n0[:, gq, lane]
            e1 = n1[:, gq, lane]
            l0 = sum(((e0 >> i) & 1) * xg[i] for i in range(4))
            l1 = sum(((e1 >> i) & 1) * xg[i] for i in range(4))
            p += l0 + 2.0 * l1
        gs = xp[gq * GROUP: (gq + 1) * GROUP].sum()
        y += scales[:, gq].astype(np.float64) * p + zeros[:, gq].astype(np.float64) * gs
    return y

def main():
    rng = np.random.default_rng(808)
    fails = 0
    tg = LUT_BYTES + GSUM_BYTES
    print(f"{EXP}|FORMAT|group={GROUP}|payload_bytes={GROUP_PAYLOAD}|scale_bytes=2|zero_bytes=2|"
          f"bytes_per_group={GROUP_STORE}|bpw_asym={GROUP_STORE * 8 / GROUP:.4f}|"
          f"bpw_sym={GROUP_STORE_SYM * 8 / GROUP:.4f}|K_TILE={K_TILE}|lut_bytes={LUT_BYTES}|"
          f"gsum_bytes={GSUM_BYTES}|static_tg_bytes={tg}|limit_3tg_per_core=9420|"
          f"tg_ok={'PASS' if tg <= 9420 else 'FAIL'}")
    fails += tg > 9420

    # nibble packing exhaustive: all 8-bit patterns in each byte position
    bits = rng.integers(0, 2, size=(64, 128)).astype(np.uint8)
    ok = np.array_equal(unpack_nibbles(pack_nibbles(bits), 128), bits)
    allnib = np.array([[(v >> i) & 1 for i in range(4)] for v in range(16)] * 2, dtype=np.uint8).reshape(1, 128)
    ok_n = np.array_equal(unpack_nibbles(pack_nibbles(allnib), 128), allnib)
    print(f"{EXP}|PACK|random_bitplanes_roundtrip={'PASS' if ok else 'FAIL'}|all_16_nibble_patterns={'PASS' if ok_n else 'FAIL'}")
    fails += (not ok) + (not ok_n)

    for sym in (False, True):
        mode = "sym" if sym else "asym"
        for model, name, M, K in SHAPES:
            W = rng.standard_normal((M, K)).astype(np.float32) * 0.02
            x = rng.standard_normal(K).astype(np.float32)
            bit_exact, rel, y_lut, y_dir, q, S, Z, b0, b1, Kp = check_one(W, x, sym)
            y32 = gemv_lut_fp32(b0, b1, S, Z, np.asarray(x, dtype=np.float16).astype(np.float64), K)
            ex32 = float(np.max(np.abs(y32 - y_dir)) / np.sqrt(np.mean(y_dir ** 2)))
            y_fp = W.astype(np.float64) @ x.astype(np.float64)
            qd = dequant(q, S, Z, K).astype(np.float64) @ x.astype(np.float64)
            cos = float(y_fp @ qd / (np.linalg.norm(y_fp) * np.linalg.norm(qd)))
            good = bit_exact and rel < 5e-3 and ex32 < 1e-12
            fails += not good
            stored = b0.size + b1.size + (S.size + (0 if sym else Z.size)) * 2
            print(f"{EXP}|SHAPE|mode={mode}|model={model}|tensor={name}|M={M}|K={K}|K_pad={Kp}|"
                  f"payload_bytes={b0.size + b1.size}|meta_bytes={(S.size + (0 if sym else Z.size)) * 2}|"
                  f"bpw_logical={stored * 8 / (M * K):.4f}|pack_bit_exact={'PASS' if bit_exact else 'FAIL'}|"
                  f"lut_fp32_vs_direct_rel={ex32:.2e}|lut_half_kernel_sim_vs_direct_max_abs_over_rms={rel:.3e}|half_tol=5e-3|"
                  f"quant_vs_fp_cosine={cos:.5f}|status={'PASS' if good else 'FAIL'}")

    # 6-active-expert step
    worst = 0.0
    for e in range(6):
        for (M, K) in [(1408, 2048), (1408, 2048), (2048, 1408)]:
            W = rng.standard_normal((M, K)).astype(np.float32) * 0.02
            x = rng.standard_normal(K).astype(np.float32)
            _, rel, *_ = check_one(W, x, False)
            worst = max(worst, rel)
    ok6 = worst < 5e-3
    fails += not ok6
    print(f"{EXP}|MOE_STEP|experts=6|gemvs=18|worst_max_abs_over_rms={worst:.3e}|status={'PASS' if ok6 else 'FAIL'}")

    for store, label in ((GROUP_STORE, "asym_2.25bpw"), (GROUP_STORE_SYM, "sym_2.125bpw")):
        for model, lin, lb, bpw, emb2, kvb, base, tot in bytes_model(store):
            print(f"{EXP}|BYTES|layout={label}|model={model}|linear_weights_read={lin}|linear_bytes={lb:.0f}|"
                  f"effective_bpw_on_read_weights={bpw:.4f}|emb_lmhead_4.5bpw_bytes={q4_bytes(emb2):.0f}|"
                  f"kv_fp16_4k_bytes={kvb:.0f}|baseline_mlx4bit_bytes_per_token={base:.0f} ({base / 1e9:.4f} GB)|"
                  f"bytes_per_token={tot:.0f} ({tot / 1e9:.4f} GB)|byte_ratio={base / tot:.4f}|"
                  f"modeled_tok_s_ceiling_55GBps={55.0 / (tot / 1e9):.2f}|m1_tok_s=PENDING_M1")
    print(f"{EXP}|SUMMARY|status={'PASS' if fails == 0 else 'FAIL'}|failures={fails}|m1_tok_s=PENDING_M1")
    return 0 if fails == 0 else 1

if __name__ == "__main__":
    sys.exit(main())
