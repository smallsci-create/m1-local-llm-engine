#!/usr/bin/env python3
"""
4-Stage 2-Minute (120.00 s) End-to-End Budget Allocator for Base Apple M1 (16 GB).
All M1 timings and throughputs are PROJECTED / PENDING_M1 (never measured).
Zero ranges: every cell is an exact deterministic number at explicit named scenarios
and the three required M1 memory-bandwidth sensitivity bands (67.0%, 54.0%, 43.6%).

Stages modeled:
  1. Cold Load:    mmap warm-page (0.15 s fixed metadata) vs mmap cold-SSD (fault-in active/full
                   at 1.80 GB/s) vs full sequential streaming read (2.80 GB/s).
  2. Cold Compile: Metal runtime JIT shader compilation (6.50 s) vs precompiled .metallib load (0.25 s).
  3. Prefill:      Compute-bound at 2,048 (2K) and 4,096 (4K) prompt tokens against M1 8-core GPU
                   FP16 peak 5.20 TFLOPS at explicit compute efficiency points (50.0% / 35.0% / 25.0%),
                   using exact FLOPs = 2 * active_linear_params * N_prompt + causal_attention_flops(N_prompt)
                   + ssm_prefill_flops(N_prompt).
  4. Decode:       Bandwidth-bound for 500, 1,000, 2,000, and 3,000 generated tokens at
                   67.0% (45.7275 GB/s), 54.0% (36.8550 GB/s), and 43.6% (29.7570 GB/s),
                   integrating exact KV growth across decode steps t = N_prompt .. N_prompt + N_gen - 1.

CLI flags allow plugging in real M1 measurements once hardware is available.
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ssm_vs_moe_ledger import BW_BANDS, M1_PEAK_BW_GBS, ModelSpec, build_models

BUDGET_SEC = 120.00
M1_FP16_PEAK_TFLOPS = 5.20
COMPUTE_EFF_BANDS = [
    ("50.0%", 0.500, M1_FP16_PEAK_TFLOPS * 0.500),  # 2.600 TFLOPS
    ("35.0%", 0.350, M1_FP16_PEAK_TFLOPS * 0.350),  # 1.820 TFLOPS
    ("25.0%", 0.250, M1_FP16_PEAK_TFLOPS * 0.250),  # 1.300 TFLOPS
]
# Explicit pairing of bandwidth + compute sensitivity tiers (optimistic / base / conservative)
TIER_PAIRS = [
    ("67.0% BW / 50.0% FP16", 0.670, 0.500),
    ("54.0% BW / 35.0% FP16", 0.540, 0.350),
    ("43.6% BW / 25.0% FP16", 0.436, 0.250),
]

PROMPTS = [2048, 4096]
GEN_TOKENS = [500, 1000, 2000, 3000]

# Exact per-model attention/SSM prefill FLOPs formulas (causal attention = 2 * L_attn * H_q * (d_k + d_v) * N^2 / 2)
def prefill_flops(model: ModelSpec, n_prompt: int) -> int:
    # Linear projection FLOPs: 2 * active_linear_params_excl_lm_head * n_prompt + 2 * lm_head * 1
    # Note: during prefill, LM head runs only on the last prompt token (not all N tokens).
    lm_head_params = {
        "ds_v2_lite_decomp": 102400 * 2048,
        "ds_v2_lite_mla_fp16": 102400 * 2048,
        "ds_v2_lite_mla_q4": 102400 * 2048,
        "mamba2_2.7b_fp32state": 50288 * 2560,
        "mamba2_2.7b_fp16state": 50288 * 2560,
        "lfm2_8b_a1b": 65536 * 2048,
        "granite_4_h_tiny": 100352 * 1536,
        "qwen3_8b_dense": 151936 * 4096,
    }[model.key]
    body_active = model.active_linear_params - lm_head_params
    linear_flops = 2 * body_active * n_prompt + 2 * lm_head_params

    # Causal attention FLOPs (Q@K^T + A@V) = L_attn * H_q * (d_qk + d_v) * N^2 (since 2*N^2/2 = N^2)
    attn_flops = 0
    ssm_flops = 0
    if model.key.startswith("ds_v2_lite"):
        # 27 layers, 16 heads, d_qk = 192, d_v = 128
        attn_flops = 27 * 16 * (192 + 128) * (n_prompt ** 2)
    elif model.key == "qwen3_8b_dense":
        # 36 layers, 32 heads, d_qk = 128, d_v = 128
        attn_flops = 36 * 32 * (128 + 128) * (n_prompt ** 2)
    elif model.key == "lfm2_8b_a1b":
        # 6 GQA layers, 32 heads, d_qk = 64, d_v = 64; 18 conv layers: 2 * 2048 * 3 * N
        attn_flops = 6 * 32 * (64 + 64) * (n_prompt ** 2)
        ssm_flops = 18 * 2 * 2048 * 3 * n_prompt
    elif model.key == "granite_4_h_tiny":
        # 4 GQA layers, 12 heads, d_qk = 128, d_v = 128; 36 Mamba-2 chunk-256 SSD scan: ~6 * d_inner * d_state * N
        attn_flops = 4 * 12 * (128 + 128) * (n_prompt ** 2)
        ssm_flops = 36 * 6 * 3072 * 128 * n_prompt
    elif model.key.startswith("mamba2_2.7b"):
        # 64 Mamba-2 layers, chunked SSD scan: ~6 * d_inner * d_state * N
        ssm_flops = 64 * 6 * 5120 * 128 * n_prompt

    return linear_flops + attn_flops + ssm_flops


def cold_load_sec(model: ModelSpec, mode: str, ssd_seq_gbs: float, ssd_mmap_gbs: float) -> float:
    wt_gb = model.weight_ram_bytes / 1e9
    if mode == "mmap_warm":
        # Weights already resident in macOS unified page cache; fixed metadata/header bind
        return 0.15
    elif mode == "mmap_cold":
        # Cold SSD demand-paging of full weight file (MoE touches virtually all experts over 500+ tokens)
        return wt_gb / ssd_mmap_gbs
    elif mode == "stream_seq":
        # Full sequential read from M1 1 TB SSD into unified RAM buffer
        return wt_gb / ssd_seq_gbs
    raise ValueError(f"Unknown load mode: {mode}")


def cold_compile_sec(mode: str, jit_sec: float, metallib_sec: float) -> float:
    if mode == "jit":
        return jit_sec
    elif mode == "metallib":
        return metallib_sec
    raise ValueError(f"Unknown compile mode: {mode}")


def prefill_sec(model: ModelSpec, n_prompt: int, compute_eff: float) -> float:
    flops = prefill_flops(model, n_prompt)
    achieved_flops_s = M1_FP16_PEAK_TFLOPS * compute_eff * 1e12
    return flops / achieved_flops_s


def decode_sec_and_bytes(model: ModelSpec, n_prompt: int, n_gen: int, bw_util: float) -> Tuple[float, int, float]:
    """
    Exact integrated decode bytes over n_gen tokens as context grows from n_prompt to n_prompt + n_gen - 1.
    """
    base_bytes_per_tok = model.active_weight_bytes + model.state_rw_bytes + model.overhead_bytes
    # Sum_{k=0}^{n_gen-1} (n_prompt + k + 1) = n_gen * (n_prompt + 1) + n_gen * (n_gen - 1) // 2
    kv_step_sum = n_gen * (n_prompt + 1) + (n_gen * (n_gen - 1)) // 2
    total_decode_bytes = n_gen * base_bytes_per_tok + kv_step_sum * model.kv_bytes_per_tok
    bw_bytes_s = M1_PEAK_BW_GBS * bw_util * 1e9
    sec = total_decode_bytes / bw_bytes_s
    eff_tok_s = n_gen / sec
    return sec, total_decode_bytes, eff_tok_s


def solve_breakeven_tokens(model: ModelSpec, n_prompt: int, overhead_sec: float, bw_util: float) -> float:
    """
    Exact crossover token count N_be where decode_sec(N_be) == overhead_sec (cold_load + cold_compile + prefill).
    Solves quadratic: 0.5*kv*N^2 + (base + (n_prompt + 0.5)*kv)*N - overhead_sec * BW = 0.
    """
    bw_bytes_s = M1_PEAK_BW_GBS * bw_util * 1e9
    target_bytes = overhead_sec * bw_bytes_s
    base = float(model.active_weight_bytes + model.state_rw_bytes + model.overhead_bytes)
    kv = float(model.kv_bytes_per_tok)
    if kv == 0.0:
        return target_bytes / base
    a = 0.5 * kv
    b = base + (n_prompt + 0.5) * kv
    c = -target_bytes
    disc = b * b - 4.0 * a * c
    return (-b + disc ** 0.5) / (2.0 * a)


def main() -> None:
    parser = argparse.ArgumentParser(description="4-Stage 2-Minute M1 Budget Allocator (PROJECTED / PENDING_M1)")
    parser.add_argument("--ssd-seq-gbs", type=float, default=2.80, help="M1 1TB SSD sequential read GB/s (default: 2.80)")
    parser.add_argument("--ssd-mmap-gbs", type=float, default=1.80, help="M1 1TB SSD cold mmap fault-in GB/s (default: 1.80)")
    parser.add_argument("--jit-sec", type=float, default=6.50, help="Metal runtime JIT shader compile seconds (default: 6.50)")
    parser.add_argument("--metallib-sec", type=float, default=0.25, help="Precompiled .metallib load seconds (default: 0.25)")
    parser.add_argument("--json", action="store_true", help="Emit machine-readable JSON")
    args = parser.parse_args()

    all_models = {m.key: m for m in build_models()}
    selected_keys = [
        "ds_v2_lite_decomp",
        "ds_v2_lite_mla_fp16",
        "lfm2_8b_a1b",
        "granite_4_h_tiny",
        "mamba2_2.7b_fp32state",
        "qwen3_8b_dense",
    ]
    models = [all_models[k] for k in selected_keys]

    # Named startup profiles
    startup_profiles = [
        ("Cold-Start (mmap_cold + JIT)", "mmap_cold", "jit"),
        ("Stream-Start (stream_seq + JIT)", "stream_seq", "jit"),
        ("Optimized-Cold (stream_seq + .metallib)", "stream_seq", "metallib"),
        ("Warm-Steady (mmap_warm + .metallib)", "mmap_warm", "metallib"),
    ]

    if args.json:
        out: Dict = {
            "status": "PROJECTED / PENDING_M1",
            "budget_sec": BUDGET_SEC,
            "assumptions": {
                "ssd_seq_gbs": args.ssd_seq_gbs,
                "ssd_mmap_gbs": args.ssd_mmap_gbs,
                "jit_sec": args.jit_sec,
                "metallib_sec": args.metallib_sec,
                "m1_fp16_peak_tflops": M1_FP16_PEAK_TFLOPS,
                "m1_peak_bw_gbs": M1_PEAK_BW_GBS,
            },
            "models": [],
        }
        for m in models:
            m_data: Dict = {"key": m.key, "name": m.name, "weight_ram_gb": m.weight_ram_bytes / 1e9, "runs": []}
            for p_name, l_mode, c_mode in startup_profiles:
                t_load = cold_load_sec(m, l_mode, args.ssd_seq_gbs, args.ssd_mmap_gbs)
                t_comp = cold_compile_sec(c_mode, args.jit_sec, args.metallib_sec)
                for n_prompt in PROMPTS:
                    for tier_name, bw_u, comp_u in TIER_PAIRS:
                        t_pref = prefill_sec(m, n_prompt, comp_u)
                        ovh = t_load + t_comp + t_pref
                        n_be = solve_breakeven_tokens(m, n_prompt, ovh, bw_u)
                        gen_rows = {}
                        for n_gen in GEN_TOKENS:
                            t_dec, dec_b, eff_tps = decode_sec_and_bytes(m, n_prompt, n_gen, bw_u)
                            tot = ovh + t_dec
                            stages = {"load": t_load, "compile": t_comp, "prefill": t_pref, "decode": t_dec}
                            dom = max(stages, key=lambda k: stages[k])
                            gen_rows[str(n_gen)] = {
                                "decode_sec": t_dec,
                                "eff_decode_tok_s": eff_tps,
                                "total_sec": tot,
                                "pct_of_120s": 100.0 * tot / BUDGET_SEC,
                                "fits_120s": tot <= BUDGET_SEC,
                                "dominant_stage": dom,
                                "dominant_pct_of_run": 100.0 * stages[dom] / tot,
                            }
                        m_data["runs"].append({
                            "profile": p_name,
                            "n_prompt": n_prompt,
                            "tier": tier_name,
                            "load_sec": t_load,
                            "compile_sec": t_comp,
                            "prefill_sec": t_pref,
                            "n_breakeven": n_be,
                            "gen": gen_rows,
                        })
            out["models"].append(m_data)
        print(json.dumps(out, separators=(",", ":")))
        return

    print("=== 1. STAGE 1 & 2: COLD LOAD & COLD COMPILE TIMES (PROJECTED / PENDING_M1) ===")
    print(f"Assumptions: SSD seq={args.ssd_seq_gbs:.2f} GB/s | mmap cold={args.ssd_mmap_gbs:.2f} GB/s | JIT={args.jit_sec:.2f} s | .metallib={args.metallib_sec:.2f} s")
    print(f"{'Model':22s} | {'Wt(GB)':>7s} | {'mmap_warm':>9s} | {'stream_seq':>10s} | {'mmap_cold':>9s} | {'Cold+JIT':>8s} | {'Opt+mlib':>8s} | {'Warm+mlib':>9s}")
    print("-" * 102)
    for m in models:
        lw = cold_load_sec(m, "mmap_warm", args.ssd_seq_gbs, args.ssd_mmap_gbs)
        ls = cold_load_sec(m, "stream_seq", args.ssd_seq_gbs, args.ssd_mmap_gbs)
        lc = cold_load_sec(m, "mmap_cold", args.ssd_seq_gbs, args.ssd_mmap_gbs)
        print(
            f"{m.key:22s} | {m.weight_ram_bytes/1e9:7.4f} | {lw:8.2f}s | {ls:9.2f}s | {lc:8.2f}s "
            f"| {lc+args.jit_sec:7.2f}s | {ls+args.metallib_sec:7.2f}s | {lw+args.metallib_sec:8.2f}s"
        )

    print("\n=== 2. STAGE 3: PREFILL FLOPS & TIME AT 2K & 4K (PROJECTED / PENDING_M1) ===")
    print(f"{'Model':22s} | {'2K TFLOP':>9s} | {'2K@50%':>7s} | {'2K@35%':>7s} | {'2K@25%':>7s} | {'4K TFLOP':>9s} | {'4K@50%':>7s} | {'4K@35%':>7s} | {'4K@25%':>7s}")
    print("-" * 106)
    for m in models:
        f2 = prefill_flops(m, 2048) / 1e12
        f4 = prefill_flops(m, 4096) / 1e12
        print(
            f"{m.key:22s} | {f2:9.3f} | {prefill_sec(m,2048,0.50):6.2f}s | {prefill_sec(m,2048,0.35):6.2f}s | {prefill_sec(m,2048,0.25):6.2f}s "
            f"| {f4:9.3f} | {prefill_sec(m,4096,0.50):6.2f}s | {prefill_sec(m,4096,0.35):6.2f}s | {prefill_sec(m,4096,0.25):6.2f}s"
        )

    print("\n=== 3. FULL 4-STAGE BREAKDOWN AT 54.0% BW (36.8550 GB/s) / 35.0% FP16 (1.82 TFLOPS) — COLD-START (mmap_cold + JIT) ===")
    for n_prompt in PROMPTS:
        print(f"\n--- Prompt = {n_prompt} tokens (Cold-Start: mmap_cold + JIT, 54.0% BW / 35.0% FP16) ---")
        print(
            f"{'Model':22s} | {'Load':>6s} | {'Comp':>5s} | {'Pref':>6s} | {'N_be':>7s} "
            f"| {'500t Tot(Dom)':>16s} | {'1000t Tot(Dom)':>16s} | {'2000t Tot(Dom)':>16s} | {'3000t Tot(Dom)':>16s}"
        )
        print("-" * 126)
        for m in models:
            tl = cold_load_sec(m, "mmap_cold", args.ssd_seq_gbs, args.ssd_mmap_gbs)
            tc = cold_compile_sec("jit", args.jit_sec, args.metallib_sec)
            tp = prefill_sec(m, n_prompt, 0.350)
            ovh = tl + tc + tp
            n_be = solve_breakeven_tokens(m, n_prompt, ovh, 0.540)
            cells = []
            for ng in GEN_TOKENS:
                td, _, _ = decode_sec_and_bytes(m, n_prompt, ng, 0.540)
                tot = ovh + td
                st = {"Load": tl, "Comp": tc, "Pref": tp, "Dec": td}
                dom = max(st, key=lambda k: st[k])
                cells.append(f"{tot:6.2f}s({dom})")
            print(
                f"{m.key:22s} | {tl:5.2f}s | {tc:4.2f}s | {tp:5.2f}s | {n_be:7.1f} "
                f"| {cells[0]:>16s} | {cells[1]:>16s} | {cells[2]:>16s} | {cells[3]:>16s}"
            )

    print("\n=== 4. SENSITIVITY BANDS (67.0% / 54.0% / 43.6% BW) AT 4K PROMPT — COLD-START vs WARM-STEADY (1000 & 3000 tok) ===")
    print(
        f"{'Model':22s} | {'Tier':21s} | {'Cold 1Kt':>8s} | {'Cold 3Kt':>8s} | {'Cold N_be':>9s} "
        f"| {'Warm 1Kt':>8s} | {'Warm 3Kt':>8s} | {'Warm N_be':>9s}"
    )
    print("-" * 112)
    for m in models:
        for tier_name, bw_u, comp_u in TIER_PAIRS:
            tp = prefill_sec(m, 4096, comp_u)
            ovh_c = cold_load_sec(m, "mmap_cold", args.ssd_seq_gbs, args.ssd_mmap_gbs) + args.jit_sec + tp
            ovh_w = cold_load_sec(m, "mmap_warm", args.ssd_seq_gbs, args.ssd_mmap_gbs) + args.metallib_sec + tp
            td1, _, _ = decode_sec_and_bytes(m, 4096, 1000, bw_u)
            td3, _, _ = decode_sec_and_bytes(m, 4096, 3000, bw_u)
            nbe_c = solve_breakeven_tokens(m, 4096, ovh_c, bw_u)
            nbe_w = solve_breakeven_tokens(m, 4096, ovh_w, bw_u)
            print(
                f"{m.key:22s} | {tier_name:21s} | {ovh_c+td1:7.2f}s | {ovh_c+td3:7.2f}s | {nbe_c:9.1f} "
                f"| {ovh_w+td1:7.2f}s | {ovh_w+td3:7.2f}s | {nbe_w:9.1f}"
            )

    print("\n=== 5. MARGINAL ANALYSIS AT 4K PROMPT, 54.0% BW (36.8550 GB/s): STARTUP OPT vs +10% / +25% DECODE TOK/S ===")
    print("Startup Opt A = Cold(mmap_cold+JIT) -> Opt-Cold(stream_seq+.metallib); Opt B = Cold -> Warm(mmap_warm+.metallib)")
    print(
        f"{'Model':22s} | {'Save OptA':>9s} | {'Save OptB':>9s} "
        f"| {'+10% 500t':>9s} | {'+25% 500t':>9s} | {'+10% 1Kt':>8s} | {'+25% 1Kt':>8s} "
        f"| {'+10% 2Kt':>8s} | {'+25% 2Kt':>8s} | {'+10% 3Kt':>8s} | {'+25% 3Kt':>8s}"
    )
    print("-" * 126)
    for m in models:
        lc = cold_load_sec(m, "mmap_cold", args.ssd_seq_gbs, args.ssd_mmap_gbs)
        ls = cold_load_sec(m, "stream_seq", args.ssd_seq_gbs, args.ssd_mmap_gbs)
        lw = cold_load_sec(m, "mmap_warm", args.ssd_seq_gbs, args.ssd_mmap_gbs)
        save_a = (lc + args.jit_sec) - (ls + args.metallib_sec)
        save_b = (lc + args.jit_sec) - (lw + args.metallib_sec)
        # +10% decode tok/s reduces decode_sec by 1 - 1/1.10 = 1/11; +25% reduces by 1 - 1/1.25 = 0.20
        s10 = []
        s25 = []
        for ng in GEN_TOKENS:
            td, _, _ = decode_sec_and_bytes(m, 4096, ng, 0.540)
            s10.append(td * (1.0 - 1.0 / 1.10))
            s25.append(td * (1.0 - 1.0 / 1.25))
        print(
            f"{m.key:22s} | {save_a:8.2f}s | {save_b:8.2f}s "
            f"| {s10[0]:8.2f}s | {s25[0]:8.2f}s | {s10[1]:7.2f}s | {s25[1]:7.2f}s "
            f"| {s10[2]:7.2f}s | {s25[2]:7.2f}s | {s10[3]:7.2f}s | {s25[3]:7.2f}s"
        )


if __name__ == "__main__":
    main()
