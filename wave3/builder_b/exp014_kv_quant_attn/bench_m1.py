#!/usr/bin/env python3
"""bench_m1.py - EXP-014 M1 benchmark runner (macOS Apple Silicon) + dry-run for Linux.

EXP-014 | family data-movement | builder B (Structural) | bottleneck decode
Kill: kill if < +0.3 tok/s decode at 4K, or if quantized-KV dequant overhead makes it
      slower than FP16 KV, or top-1 agreement < 92%
Pins: mlx==0.33.0, mlx-lm==0.32.2,
      mlx-community/Qwen3-8B-4bit @ 545dc4251c05440727734bcd94334791f6ab0192
      mlx-community/DeepSeek-V2-Lite-Chat-4bit-mlx @ a33a8ad64477b9ca7a65b6dc1d8c06c997f87216

Modes
  --dry-run (default on non-Darwin): prints the pre-registration header and the exact
      bytes/token table; every M1 timing is printed as PENDING_M1. No numbers are fabricated.
  --mode micro : standalone microbenchmark of the custom fused Q8/Q4 split-K Metal kernels
      (loaded from fused_kv_quant_decode.metal through mx.fast.metal_kernel) vs FP16
      mx.fast.scaled_dot_product_attention and vs mlx-lm's quantized SDPA, at 1K and 4K,
      for Qwen3-8B (GQA 32/8, D=128) and DeepSeek-V2-Lite (16 heads, qk 192, v 128) shapes.
      Also checks the custom kernels numerically against the NumPy reference.
  --mode e2e   : end-to-end mlx-lm decode following protocol.md: exact-length prompt,
      greedy, 128 generated tokens, 1 warm-up + 3 timed runs, for kv_bits=None (FP16),
      kv_bits=8 and kv_bits=4 at kv_group_size 32 and 64. Reports decode tok/s, delta vs
      FP16 KV, and greedy token agreement vs FP16 KV (the real-model top-1 check).

mlx-lm 0.32.2 fact (verified from source): generate_step converts the cache with
  maybe_quantize_kv_cache only when cache.offset >= quantized_kv_start, and
  DEFAULT_QUANTIZED_KV_START = 5000. At 4K context the default would never quantize, so
  this runner passes quantized_kv_start=0 explicitly.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.metadata as md
import math
import os
import platform
import statistics
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import kv_quant_attn as kvq  # noqa: E402

PINNED_MLX = "0.33.0"
PINNED_MLX_LM = "0.32.2"
MODELS = {
    "dense": ("mlx-community/Qwen3-8B-4bit", "545dc4251c05440727734bcd94334791f6ab0192"),
    "moe": ("mlx-community/DeepSeek-V2-Lite-Chat-4bit-mlx", "a33a8ad64477b9ca7a65b6dc1d8c06c997f87216"),
}
GEN_TOKENS = 128
WARMUP_GEN_TOKENS = 32
TIMED_RUNS = 3
NSG = 4

PROMPT_PARAGRAPHS = [
    "The history of computing is a story of successive abstractions. Early mechanical "
    "calculators automated arithmetic, stored-program machines separated the description "
    "of a computation from the hardware that executed it, and high-level languages let "
    "programmers express algorithms without managing individual registers.",
    "Memory hierarchies exist because fast storage is expensive and slow storage is cheap. "
    "Registers sit closest to the arithmetic units, caches exploit temporal and spatial "
    "locality, main memory holds the working set of running programs, and solid-state "
    "drives keep data that must survive a restart.",
    "A transformer language model processes text as a sequence of tokens. Each layer mixes "
    "information across positions through attention and transforms each position through a "
    "feed-forward network. During generation the key and value projections of earlier "
    "tokens are cached so that every new token only needs to attend to what came before.",
    "Performance engineering begins with measurement. A benchmark must fix the hardware, "
    "the software versions, the inputs, and the stopping conditions, and it must report "
    "variation across repeated runs rather than a single best result.",
    "Unified memory architectures let the processor and the graphics processor share one "
    "pool of physical memory. This removes explicit copies between devices, but it also "
    "means that both processors compete for the same memory bandwidth.",
    "Quantization stores model weights with fewer bits than the original floating-point "
    "representation. Four-bit weights with a per-group scale and bias reduce the bytes "
    "that must be read for every generated token, which matters most when decoding is "
    "limited by memory bandwidth rather than arithmetic throughput.",
]


def pkg_version(name):
    try:
        return md.version(name)
    except md.PackageNotFoundError:
        return "not-installed"


def dry_run() -> int:
    print("=== EXP-014 bench_m1.py : DRY RUN (no M1 measurement performed) ===")
    print(f"platform    : {platform.platform()} / {platform.machine()}")
    print(kvq.preregistration_header())
    print()
    print(kvq.format_bytes_table())
    print()
    print("Planned M1 measurements (protocol.md: 4096 prompt tokens, greedy, 128 generated,")
    print("1 warm-up + 3 timed runs):")
    for suite, ctxs in (("dense", (4096,)), ("moe", (1024, 4096))):
        for ctx in ctxs:
            for bits, gs in ((None, None), (8, 32), (8, 64), (4, 32), (4, 64)):
                print(f"  e2e   suite={suite:<5} ctx={ctx:<5} kv_bits={str(bits):<4} "
                      f"kv_group_size={str(gs):<4} decode_tok_s=PENDING_M1")
    for shape in ("qwen3_8b", "dsv2_lite_decompressed"):
        for ctx in (1024, 4096):
            for kern in ("fp16_sdpa", "mlx_lm_q8_sdpa", "mlx_lm_q4_sdpa",
                         "fused_kv_q8_decode_splitk", "fused_kv_q4_decode_splitk"):
                print(f"  micro shape={shape:<24} ctx={ctx:<5} kernel={kern:<26} us_per_call=PENDING_M1")
    print()
    print("STATUS: PENDING_M1")
    return 0


# ---------------------------------------------------------------------------------------
# Custom kernel loading through mx.fast.metal_kernel
# ---------------------------------------------------------------------------------------
def _extract_function_body(src: str, signature_marker: str) -> str:
    i = src.index(signature_marker)
    j = src.index("{", i)
    depth = 0
    for k in range(j, len(src)):
        if src[k] == "{":
            depth += 1
        elif src[k] == "}":
            depth -= 1
            if depth == 0:
                return src[j + 1:k]
    raise RuntimeError("unbalanced braces")


def load_kernel_sources():
    src = (HERE / "fused_kv_quant_decode.metal").read_text()
    start = src.index("#define EXP014_NEG_MAX")
    end = src.index("// ---------------------------------------------------------------------------------------\n// Kernel 1")
    # MLX prepends metal_stdlib; make the namespace explicit for the helper functions.
    header = "using namespace metal;\n" + src[start:end]
    red = _extract_function_body(src, "[[kernel]] void flash_decode_reduce(")
    # Standalone parameter names -> MLX attribute variable names.
    red = red.replace("tg_pos", "threadgroup_position_in_grid").replace("simd_lid", "thread_index_in_simdgroup")
    return header, red


class FusedQuantDecode:
    def __init__(self, mx, bits: int, dk: int, dv: int, nsg: int = NSG):
        self.mx = mx
        self.bits = bits
        header, red = load_kernel_sources()
        body = (f"exp014_splitk_body<{bits}, DK, DV, NSG>(q, k_codes, k_scales, k_biases, v_codes, "
                "v_scales, v_biases, params, params_f, part_o, part_m, part_l, "
                "threadgroup_position_in_grid, thread_position_in_threadgroup, "
                "simdgroup_index_in_threadgroup, thread_index_in_simdgroup);")
        name = f"exp014_fused_kv_q{bits}_splitk"
        self.split = mx.fast.metal_kernel(
            name=name,
            input_names=["q", "k_codes", "k_scales", "k_biases", "v_codes", "v_scales", "v_biases",
                         "params", "params_f"],
            output_names=["part_o", "part_m", "part_l"],
            source=body, header=header)
        self.reduce = mx.fast.metal_kernel(
            name="exp014_flash_decode_reduce",
            input_names=["part_o", "part_m", "part_l", "params"],
            output_names=["out"],
            source=red, header=header)
        self.tmpl = [("DK", dk), ("DV", dv), ("NSG", nsg)]
        self.dv = dv
        self.nsg = nsg

    def __call__(self, q, kp, vp, num_splits: int, scale: float):
        mx = self.mx
        hkv, s, _ = kp[0].shape
        hq = q.shape[1]
        params = mx.array([s, num_splits, hkv, hq], dtype=mx.int32)
        params_f = mx.array([scale], dtype=mx.float32)
        po, pm, pl = self.split(
            inputs=[q[0, :, 0, :], kp[0], kp[1], kp[2], vp[0], vp[1], vp[2], params, params_f],
            template=self.tmpl,
            grid=(hkv * 32, num_splits * self.nsg, 1),
            threadgroup=(32, self.nsg, 1),
            output_shapes=[(hq, num_splits, self.dv), (hq, num_splits), (hq, num_splits)],
            output_dtypes=[mx.float32, mx.float32, mx.float32])
        (out,) = self.reduce(
            inputs=[po, pm, pl, params], template=[("DV", self.dv)],
            grid=(hq * 32, 1, 1), threadgroup=(32, 1, 1),
            output_shapes=[(hq, self.dv)], output_dtypes=[mx.float16])
        return out


def to_packed_uint8(mx, x, bits, group_size):
    """mx.quantize -> kernel layout (uint8 codes; Q4 repacked from uint32 words to nibble pairs)."""
    w, sc, bi = mx.quantize(x, group_size=group_size, bits=bits)
    mx.eval(w, sc, bi)
    wn = np.array(w, copy=False).view(np.uint32)
    if bits == 8:
        codes = wn.view(np.uint8).reshape(*wn.shape[:-1], wn.shape[-1] * 4)
    elif bits == 4:
        shifts = (4 * np.arange(8, dtype=np.uint32))
        nib = ((wn[..., None] >> shifts) & 0xF).astype(np.uint8)  # [..., words, 8]
        codes_u = nib.reshape(*wn.shape[:-1], wn.shape[-1] * 8)
        codes = (codes_u[..., 0::2] | (codes_u[..., 1::2] << 4)).astype(np.uint8)
    else:
        raise ValueError(bits)
    return (mx.array(np.ascontiguousarray(codes)), sc.astype(mx.float16), bi.astype(mx.float16))


def time_calls(mx, fn, warmup=5, iters=50):
    for _ in range(warmup):
        mx.eval(fn())
    mx.synchronize()
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        mx.eval(fn())
        mx.synchronize()
        ts.append((time.perf_counter() - t0) * 1e6)
    return statistics.median(ts), statistics.fmean(ts)


def micro(args) -> int:
    import mlx.core as mx
    try:
        from mlx_lm.models.base import quantized_scaled_dot_product_attention as qsdpa
    except Exception:
        qsdpa = None
    print(kvq.preregistration_header())
    shapes = {"qwen3_8b": kvq.QWEN3_8B, "dsv2_lite_decompressed": kvq.DSV2_LITE_DECOMPRESSED}
    rng = np.random.default_rng(0)
    for sname in args.shapes:
        sh = shapes[sname]
        hq, hkv, dk, dv = sh.n_q_heads, sh.n_kv_heads, sh.qk_dim, sh.v_dim
        scale = 1.0 / math.sqrt(dk)
        kern = {8: FusedQuantDecode(mx, 8, dk, dv), 4: FusedQuantDecode(mx, 4, dk, dv)}
        for ctx in args.contexts:
            q_np = rng.standard_normal((1, hq, 1, dk)).astype(np.float32)
            k_np = rng.standard_normal((1, hkv, ctx, dk)).astype(np.float32)
            v_np = rng.standard_normal((1, hkv, ctx, dv)).astype(np.float32)
            q = mx.array(q_np).astype(mx.float16)
            k = mx.array(k_np).astype(mx.float16)
            v = mx.array(v_np).astype(mx.float16)
            ref = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale)
            mx.eval(ref)
            ref_np = np.array(ref.astype(mx.float32))[0, :, 0, :]
            med, mean = time_calls(mx, lambda: mx.fast.scaled_dot_product_attention(q, k, v, scale=scale),
                                   iters=args.iters)
            print(f"EXP014_MICRO|shape={sname}|ctx={ctx}|kernel=fp16_sdpa|us_median={med:.1f}|us_mean={mean:.1f}")
            for bits in (8, 4):
                for gs in args.group_sizes:
                    kq = mx.quantize(k, group_size=gs, bits=bits)
                    vq = mx.quantize(v, group_size=gs, bits=bits)
                    if qsdpa is not None:
                        med, mean = time_calls(mx, lambda: qsdpa(q, kq, vq, scale=scale, mask=None,
                                                                 group_size=gs, bits=bits), iters=args.iters)
                        print(f"EXP014_MICRO|shape={sname}|ctx={ctx}|kernel=mlx_lm_q{bits}_sdpa|group={gs}"
                              f"|us_median={med:.1f}|us_mean={mean:.1f}")
                    if gs != 32:
                        print(f"EXP014_MICRO|shape={sname}|ctx={ctx}|kernel=fused_kv_q{bits}_decode_splitk"
                              f"|group={gs}|status=SKIPPED (custom kernel is compiled for group_size=32)")
                        continue
                    kp = to_packed_uint8(mx, k, bits, gs)
                    vp = to_packed_uint8(mx, v, bits, gs)
                    # layout cross-check against the NumPy packer
                    pk = kvq.quantize_kv(np.array(k.astype(mx.float32))[0], bits, gs)
                    same_layout = pk.codes.shape == tuple(kp[0].shape)
                    for splits in args.splits:
                        out = kern[bits](q, kp, vp, splits, scale)
                        mx.eval(out)
                        out_np = np.array(out.astype(mx.float32))
                        kdq = kvq.dequantize(kvq.quantize_kv(np.array(k.astype(mx.float32))[0], bits, gs))
                        vdq = kvq.dequantize(kvq.quantize_kv(np.array(v.astype(mx.float32))[0], bits, gs))
                        np_ref = kvq.naive_decode_attention(q_np[0, :, 0, :], kdq, vdq, scale)
                        cos = kvq.cosine_similarity(out_np, np_ref)
                        med, mean = time_calls(mx, lambda: kern[bits](q, kp, vp, splits, scale),
                                               iters=args.iters)
                        print(f"EXP014_MICRO|shape={sname}|ctx={ctx}|kernel=fused_kv_q{bits}_decode_splitk"
                              f"|group={gs}|splits={splits}|us_median={med:.1f}|us_mean={mean:.1f}"
                              f"|cos_vs_numpy_dequant_ref={cos:.6f}|codes_shape_match={same_layout}")
            del q, k, v
            gc.collect()
    print("NOTE: microbenchmark covers one layer's decode attention; end-to-end tok/s is --mode e2e.")
    return 0


# ---------------------------------------------------------------------------------------
# End-to-end mlx-lm decode (protocol.md procedure)
# ---------------------------------------------------------------------------------------
def build_prompt_tokens(tokenizer, n_tokens):
    text = "Read the following technical notes carefully.\n\n"
    block = "\n\n".join(PROMPT_PARAGRAPHS)
    reps = 1
    while True:
        cand = text + "\n\n".join([block] * reps) + "\n\nQuestion: Summarize the notes above in detail.\nAnswer:"
        ids = tokenizer.encode(cand, add_special_tokens=False)
        if len(ids) >= n_tokens:
            return list(ids[:n_tokens])
        reps += 1


def run_generation(mx, stream_generate, model, tokenizer, prompt_ids, sampler, max_tokens, kv):
    mx.synchronize()
    t0 = time.perf_counter()
    responses = []
    t_first = None
    for resp in stream_generate(model, tokenizer, prompt_ids, max_tokens=max_tokens, sampler=sampler, **kv):
        if t_first is None:
            t_first = time.perf_counter()
        responses.append(resp)
    mx.synchronize()
    t_end = time.perf_counter()
    last = responses[-1]
    n = int(last.generation_tokens)
    win = t_end - t_first
    return {
        "prompt_tokens": int(last.prompt_tokens),
        "generation_tokens": n,
        "decode_tps": (n - 1) / win if n > 1 and win > 0 else float("nan"),
        "ttft_s": t_first - t0,
        "peak_gb": float(last.peak_memory),
        "tokens": [int(r.token) for r in responses],
    }


def measure_e2e(mx, stream_generate, model, tokenizer, sampler, prompt_ids, kv, runs):
    orig = set(tokenizer.eos_token_ids)
    tokenizer.eos_token_ids = set()
    try:
        mx.clear_cache()
        run_generation(mx, stream_generate, model, tokenizer, prompt_ids, sampler, WARMUP_GEN_TOKENS, kv)
        out = []
        for _ in range(runs):
            mx.clear_cache()
            mx.reset_peak_memory()
            out.append(run_generation(mx, stream_generate, model, tokenizer, prompt_ids, sampler,
                                      GEN_TOKENS, kv))
            gc.collect()
    finally:
        tokenizer.eos_token_ids = orig
    return out


def e2e(args) -> int:
    import mlx.core as mx
    from mlx_lm import load, stream_generate
    from mlx_lm.sample_utils import make_sampler
    print(kvq.preregistration_header())
    print(f"mlx={pkg_version('mlx')} (pinned {PINNED_MLX}) mlx-lm={pkg_version('mlx-lm')} (pinned {PINNED_MLX_LM})")
    sampler = make_sampler(temp=0.0)
    configs = [(None, None)] + [(b, g) for b in (8, 4) for g in args.group_sizes]
    suites = []
    if args.suite in ("all", "dense"):
        suites.append(("dense", (4096,)))
    if args.suite in ("all", "moe"):
        suites.append(("moe", (1024, 4096)))
    for suite, ctxs in suites:
        repo, rev = MODELS[suite]
        model, tokenizer = load(repo, revision=rev)
        mx.eval(model.parameters())
        for ctx in ctxs:
            prompt_ids = build_prompt_tokens(tokenizer, ctx)
            sha = hashlib.sha256(",".join(map(str, prompt_ids)).encode()).hexdigest()[:16]
            base_mean = None
            base_tokens = None
            for bits, gs in configs:
                kv = {} if bits is None else {"kv_bits": bits, "kv_group_size": gs,
                                              "quantized_kv_start": 0}
                res = measure_e2e(mx, stream_generate, model, tokenizer, sampler, prompt_ids, kv, args.runs)
                tps = [r["decode_tps"] for r in res]
                mean = statistics.fmean(tps)
                sd = statistics.stdev(tps) if len(tps) > 1 else 0.0
                toks = res[0]["tokens"]
                if bits is None:
                    base_mean, base_tokens = mean, toks
                agree = (sum(a == b for a, b in zip(toks, base_tokens)) / max(1, len(base_tokens)))
                prefix = 0
                for a, b in zip(toks, base_tokens):
                    if a != b:
                        break
                    prefix += 1
                delta = mean - base_mean
                ok_len = all(r["prompt_tokens"] == ctx and r["generation_tokens"] == GEN_TOKENS for r in res)
                print(f"EXP014_E2E|suite={suite}|model={repo}@{rev[:8]}|ctx={ctx}|prompt_sha={sha}"
                      f"|kv_bits={bits}|kv_group_size={gs}|runs={len(res)}|len_ok={ok_len}"
                      f"|decode_tps_mean={mean:.3f}|decode_tps_stdev={sd:.3f}"
                      f"|delta_vs_fp16kv={delta:+.3f}|greedy_token_match_vs_fp16kv={agree:.4f}"
                      f"|identical_prefix_tokens={prefix}|peak_gb={max(r['peak_gb'] for r in res):.3f}")
        del model, tokenizer
        gc.collect()
        mx.synchronize()
        mx.clear_cache()
    print("Gate decision is the Referee's; kill criteria: " + kvq.KILL_CRITERIA)
    return 0


def main():
    ap = argparse.ArgumentParser(description="EXP-014 quantized-KV fused decode attention benchmark")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--mode", choices=["micro", "e2e", "both"], default="both")
    ap.add_argument("--suite", choices=["all", "dense", "moe"], default="all")
    ap.add_argument("--shapes", nargs="+", default=["qwen3_8b", "dsv2_lite_decompressed"])
    ap.add_argument("--contexts", nargs="+", type=int, default=[1024, 4096])
    ap.add_argument("--group-sizes", nargs="+", type=int, default=[32, 64])
    ap.add_argument("--splits", nargs="+", type=int, default=[8, 16, 32])
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--runs", type=int, default=TIMED_RUNS)
    args = ap.parse_args()
    if args.dry_run or platform.system() != "Darwin":
        return dry_run()
    rc = 0
    if args.mode in ("micro", "both"):
        rc |= micro(args)
    if args.mode in ("e2e", "both"):
        rc |= e2e(args)
    return rc


if __name__ == "__main__":
    sys.exit(main())
