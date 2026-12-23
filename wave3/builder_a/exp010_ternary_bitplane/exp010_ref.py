#!/usr/bin/env python3
"""EXP-010 reference: 1.58-bit ternary, 5 trits/byte base-3 packing, FP16 scale per 160 weights.

Pure Python + NumPy. Mirrors the layout and arithmetic of
exp010_ternary_gemv.metal (ternary_gemv_q1_58) and the CPU reference in
exp010_bench.mm. No M1 timing is produced here: M1 tok/s = PENDING_M1.
"""
import math
import sys
import numpy as np

EXP = "EXP-010"
GROUP = 160                 # weights per scale group (multiple of 5)
GROUP_BYTES = GROUP // 5    # 32 packed bytes per group
GROUP_STORE = GROUP_BYTES + 2  # + FP16 scale = 34 bytes -> 1.700 bpw
POW3 = np.array([1, 3, 9, 27, 81], dtype=np.int64)

# ---------------------------------------------------------------- packing
def pad_k(K, group=GROUP):
    return int(math.ceil(K / group) * group)

def pack_trits(T):
    """T: int array (..., K_pad) with values in {-1,0,+1}, K_pad % 5 == 0.
    Returns uint8 array (..., K_pad/5): byte = sum_i (t_i + 1) * 3^i."""
    T = np.asarray(T, dtype=np.int64)
    assert T.shape[-1] % 5 == 0
    assert np.all((T >= -1) & (T <= 1))
    d = (T + 1).reshape(*T.shape[:-1], T.shape[-1] // 5, 5)
    b = (d * POW3).sum(axis=-1)
    assert b.max() <= 242
    return b.astype(np.uint8)

def unpack_trits(P):
    """Inverse of pack_trits. Returns int8 array (..., 5*nbytes)."""
    P = np.asarray(P, dtype=np.int64)
    assert np.all(P <= 242), "invalid base-3 byte (>242)"
    digits = np.stack([(P // int(p)) % 3 for p in POW3], axis=-1)
    return (digits - 1).astype(np.int8).reshape(*P.shape[:-1], P.shape[-1] * 5)

def ternarize(W):
    """BitNet b1.58 absmean ternarization per 160-weight group along K.
    W: float (M, K). Returns (T int8 (M,K_pad), scales fp16 (M, groups), K_pad)."""
    W = np.asarray(W, dtype=np.float32)
    M, K = W.shape
    Kp = pad_k(K)
    Wp = np.zeros((M, Kp), dtype=np.float32)
    Wp[:, :K] = W
    G = Wp.reshape(M, Kp // GROUP, GROUP)
    scale = np.abs(G).mean(axis=-1)                       # absmean
    scale = np.maximum(scale, 1e-8)
    scale16 = scale.astype(np.float16)
    s = scale16.astype(np.float32)[..., None]            # use the stored FP16 scale
    T = np.clip(np.rint(G / s), -1, 1).astype(np.int8)
    return T.reshape(M, Kp), scale16, Kp

def pack_matrix(T, scales):
    return pack_trits(T), np.asarray(scales, dtype=np.float16)

# ---------------------------------------------------------------- GEMV
def dequant(T, scales, K):
    M, Kp = T.shape
    W = T.astype(np.float32).reshape(M, Kp // GROUP, GROUP) * scales.astype(np.float32)[..., None]
    return W.reshape(M, Kp)[:, :K]

def gemv_reference(T, scales, x, K):
    """Direct FP32 dequantized GEMV (float64 accumulation)."""
    W = dequant(T, scales, K).astype(np.float64)
    return W @ np.asarray(x, dtype=np.float64)[:K]

def gemv_kernel_sim(packed, scales, x, K_pad):
    """Simulates ternary_gemv_q1_58: per group, each of 32 lanes decodes its
    byte (5 trits), dots with 5 x values (FP32), multiplies by the FP16 group
    scale, accumulates FP32 over groups, then sums the 32 lane accumulators."""
    packed = np.asarray(packed, dtype=np.int64)
    M, row_bytes = packed.shape
    groups = K_pad // GROUP
    assert row_bytes == groups * 32
    xp = np.zeros(K_pad, dtype=np.float32)
    x = np.asarray(x, dtype=np.float16).astype(np.float32)   # kernel reads half x
    xp[: min(len(x), K_pad)] = x[: min(len(x), K_pad)]
    B = packed.reshape(M, groups, 32)                          # [row, group, lane]
    trits = np.stack([(B // int(p)) % 3 for p in POW3], axis=-1) - 1   # [M,g,lane,5]
    xg = xp.reshape(groups, 32, 5)                              # [g, lane, 5]
    p = np.zeros((M, groups, 32), dtype=np.float32)
    for i in range(5):
        p += trits[..., i].astype(np.float32) * xg[None, :, :, i]
    p *= scales.astype(np.float32)[:, :, None]
    lane_acc = p.sum(axis=1, dtype=np.float32)                  # per lane over groups
    return lane_acc.sum(axis=1, dtype=np.float32)

# ---------------------------------------------------------------- bytes/token
def t_bytes(M, K):
    return M * (pad_k(K) // GROUP) * GROUP_STORE

def q4_bytes(n):
    return n * 4.5 / 8.0

def bytes_model():
    out = []
    # Qwen3-8B
    h, inter, L, V, kv = 4096, 12288, 36, 151936, 8 * 128
    qwen = [("q_proj", 4096, 4096), ("k_proj", 1024, 4096), ("v_proj", 1024, 4096),
            ("o_proj", 4096, 4096), ("gate_proj", 12288, 4096), ("up_proj", 12288, 4096),
            ("down_proj", 4096, 12288)]
    lin = sum(m * k for _, m, k in qwen) * L
    stored = sum(m * pad_k(k) for _, m, k in qwen) * L
    lb = sum(t_bytes(m, k) for _, m, k in qwen) * L
    emb2 = 2 * V * h
    kvb = L * 2 * kv * 2 * 4096
    base = q4_bytes(lin + emb2) + kvb
    tot = lb + q4_bytes(emb2) + kvb
    out.append((EXP, "Qwen3-8B", lin, stored, lb, lb * 8 / lin, emb2, kvb, base, tot))
    # DeepSeek-V2-Lite (16B total / ~2.4B active), active weights per token
    H, nh, nope, rope, vd, kvl = 2048, 16, 128, 64, 128, 512
    DI, MI, E, TOPK, SH, VD, LD = 10944, 1408, 64, 6, 2, 102400, 27
    attn = [("q_proj", nh * (nope + rope), H), ("kv_a_proj", kvl + rope, H),
            ("kv_b_proj", nh * (nope + vd), kvl), ("o_proj", H, nh * vd)]
    attn_n = sum(m * k for _, m, k in attn)
    dense = [("dense_gate", DI, H), ("dense_up", DI, H), ("dense_down", H, DI)]
    shared = [("shared_gate", SH * MI, H), ("shared_up", SH * MI, H), ("shared_down", H, SH * MI)]
    expert = [("expert_gate", MI, H), ("expert_up", MI, H), ("expert_down", H, MI)]
    n = lambda ts: sum(m * k for _, m, k in ts)
    moe_layers = LD - 1
    act = LD * attn_n + n(dense) + moe_layers * (n(shared) + TOPK * n(expert) + E * H)
    lb = LD * sum(t_bytes(m, k) for _, m, k in attn) + sum(t_bytes(m, k) for _, m, k in dense) \
        + moe_layers * (sum(t_bytes(m, k) for _, m, k in shared)
                        + TOPK * sum(t_bytes(m, k) for _, m, k in expert)
                        + E * H * 2)            # router gate kept FP16
    stored = LD * sum(m * pad_k(k) for _, m, k in attn) + sum(m * pad_k(k) for _, m, k in dense) \
        + moe_layers * (sum(m * pad_k(k) for _, m, k in shared)
                        + TOPK * sum(m * pad_k(k) for _, m, k in expert))
    emb2 = 2 * VD * H
    kvb = LD * (kvl + rope) * 2 * 4096          # MLA latent cache, FP16
    base = q4_bytes(act + emb2) + kvb
    tot = lb + q4_bytes(emb2) + kvb
    out.append((EXP, "DeepSeek-V2-Lite", act, stored, lb, lb * 8 / act, emb2, kvb, base, tot))
    return out

# ---------------------------------------------------------------- tests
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

def main():
    rng = np.random.default_rng(1010)
    fails = 0
    print(f"{EXP}|FORMAT|group={GROUP}|payload_bytes={GROUP_BYTES}|scale_bytes=2|"
          f"bytes_per_group={GROUP_STORE}|bpw_stored={GROUP_STORE * 8 / GROUP:.4f}|encoding=5_trits_per_byte_base3")

    # 1. exhaustive byte-level round trip: every valid byte 0..242
    allb = np.arange(243, dtype=np.uint8)
    rt = pack_trits(unpack_trits(allb))
    ok = np.array_equal(rt, allb)
    # every trit combination
    combos = np.array(np.meshgrid(*[(-1, 0, 1)] * 5)).T.reshape(-1, 5)
    ok2 = np.array_equal(unpack_trits(pack_trits(combos)), combos)
    uniq = len(np.unique(pack_trits(combos))) == 243
    print(f"{EXP}|PACK_EXHAUSTIVE|bytes_0_242_roundtrip={'PASS' if ok else 'FAIL'}|"
          f"all_243_trit_combos_roundtrip={'PASS' if ok2 else 'FAIL'}|codes_unique={'PASS' if uniq else 'FAIL'}")
    fails += (not ok) + (not ok2) + (not uniq)

    # 2. random tensor pack/unpack bit-exact
    T = rng.integers(-1, 2, size=(37, 1600)).astype(np.int8)
    ok3 = np.array_equal(unpack_trits(pack_trits(T)), T)
    print(f"{EXP}|PACK_RANDOM|shape=37x1600|bit_exact={'PASS' if ok3 else 'FAIL'}")
    fails += not ok3

    # 3. shape tests
    for model, name, M, K in SHAPES:
        W = rng.standard_normal((M, K)).astype(np.float32) * 0.02
        x = rng.standard_normal(K).astype(np.float32)
        T, S, Kp = ternarize(W)
        packed, S = pack_matrix(T, S)
        bit_exact = np.array_equal(unpack_trits(packed), T)
        y_sim = gemv_kernel_sim(packed, S, x, Kp)
        y_ref = gemv_reference(T, S, x, K)
        # FP64 truth of ternary weights applied to the FP16-rounded x the kernel reads
        x16 = x.astype(np.float16).astype(np.float64)
        y_true = dequant(T, S, K).astype(np.float64) @ x16
        denom = np.maximum(np.abs(y_true), 1e-12)
        rel_ref = float(np.max(np.abs(y_sim - y_true) / denom))   # elementwise (near-zero rows inflate)
        max_abs = float(np.max(np.abs(y_sim - y_true)))
        nrms = max_abs / scale_y if (scale_y := float(np.sqrt(np.mean(y_true ** 2)))) > 0 else max_abs
        # ternarization quality vs original weights (diagnostic only)
        y_fp = W.astype(np.float64) @ x.astype(np.float64)
        cos = float(y_fp @ y_ref / (np.linalg.norm(y_fp) * np.linalg.norm(y_ref)))
        good = bit_exact and nrms < 1e-5
        fails += not good
        print(f"{EXP}|SHAPE|model={model}|tensor={name}|M={M}|K={K}|K_pad={Kp}|"
              f"packed_bytes={packed.size}|scale_bytes={S.size * 2}|"
              f"bpw_logical={(packed.size + S.size * 2) * 8 / (M * K):.4f}|"
              f"pack_bit_exact={'PASS' if bit_exact else 'FAIL'}|"
              f"kernel_sim_vs_dequant_max_abs={max_abs:.3e}|max_abs_over_rms={nrms:.3e}|elem_max_rel={rel_ref:.3e}|"
              f"ternary_vs_fp_cosine={cos:.4f}|status={'PASS' if good else 'FAIL'}")

    # 4. DeepSeek 6-active-expert step: gate/up (1408x2048) and down (2048x1408) x 6
    worst = 0.0
    for e in range(6):
        for (M, K) in [(1408, 2048), (1408, 2048), (2048, 1408)]:
            W = rng.standard_normal((M, K)).astype(np.float32) * 0.02
            x = rng.standard_normal(K).astype(np.float32)
            T, S, Kp = ternarize(W)
            packed, S = pack_matrix(T, S)
            y_sim = gemv_kernel_sim(packed, S, x, Kp)
            y_true = dequant(T, S, K).astype(np.float64) @ x.astype(np.float16).astype(np.float64)
            worst = max(worst, float(np.max(np.abs(y_sim - y_true)) / np.sqrt(np.mean(y_true ** 2))))
    ok6 = worst < 1e-5
    fails += not ok6
    print(f"{EXP}|MOE_STEP|experts=6|gemvs=18|worst_max_abs_over_rms={worst:.3e}|status={'PASS' if ok6 else 'FAIL'}")

    # 5. bytes/token model
    for (exp, model, lin, stored, lb, bpw, emb2, kvb, base, tot) in bytes_model():
        print(f"{exp}|BYTES|model={model}|linear_weights_read={lin}|padded_stored_weights={stored}|"
              f"linear_bytes={lb:.0f}|effective_bpw_on_read_weights={bpw:.4f}|"
              f"emb_lmhead_4.5bpw_bytes={q4_bytes(emb2):.0f}|kv_fp16_4k_bytes={kvb:.0f}|"
              f"baseline_mlx4bit_bytes_per_token={base:.0f} ({base / 1e9:.4f} GB)|"
              f"bytes_per_token={tot:.0f} ({tot / 1e9:.4f} GB)|byte_ratio={base / tot:.4f}|"
              f"modeled_tok_s_ceiling_55GBps={55.0 / (tot / 1e9):.2f}|m1_tok_s=PENDING_M1")
    print(f"{EXP}|SUMMARY|status={'PASS' if fails == 0 else 'FAIL'}|failures={fails}|m1_tok_s=PENDING_M1")
    return 0 if fails == 0 else 1

if __name__ == "__main__":
    sys.exit(main())
