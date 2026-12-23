#!/usr/bin/env python3
"""Candidate #9 - Absorbed Latent MLA KV Cache: MLX/Metal benchmark for Apple M1 16 GB.

Provenance: origin = CUSTOM (custom MLX cache + DeepseekV2Attention patch; MLA absorption
algebra from DeepSeek-V2, arXiv:2405.04434). mechanism_novel = NO.

Usage
-----
  python3 bench_m1_mlx.py --dry-run                 # analytical report only (any platform)
  python3 bench_m1_mlx.py --model <path-or-repo>    # on M1 with mlx + mlx_lm installed
      [--contexts 2048 4096] [--decode-tokens 256] [--runs 10] [--warmup 2]
      [--output-mode explicit|fused] [--dtype fp16]

If mlx / mlx_lm are not importable, or the platform is not macOS (and --force is not
given), the script behaves like --dry-run: it prints a JSON report with
status = "PENDING_M1", exact analytical memory/byte deltas, and NO tok/s numbers.

On the M1 it:
  * loads DeepSeek-V2-Lite-Chat-4bit-mlx with mlx_lm,
  * BASELINE: stock mlx-lm 0.32.2 DeepseekV2Attention + KVCache (decompressed per-head KV),
  * ABSORBED: LatentMLAKVCache (post-norm c_KV [512] + post-RoPE k_R [64]) and a patched
    DeepseekV2Attention that uses standard decompressed attention for prefill (L > 1) and
    absorbed latent attention for decode (L == 1), with W_UK absorbed into q_nope and W_UV
    applied after attention ("explicit") or fused into o_proj ("fused"),
  * prefills to each context (2K, 4K) and greedily decodes >= 256 tokens, several runs,
    reporting mean/std/CoV of decode tok/s and parity (max_abs_err of logits, greedy
    token agreement) between baseline and absorbed.

Nothing in this file has been executed on an M1. All hardware timings: PENDING_M1.
"""
from __future__ import annotations

import argparse
import importlib
import json
import math
import platform
import statistics
import sys
import time
from typing import Any, Dict, List, Optional

sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from absorbed_mla import accounting, accounting_table  # noqa: E402

DEFAULT_MODEL = "mlx-community/DeepSeek-V2-Lite-Chat-4bit-mlx"
PROVENANCE = dict(
    candidate="#9 Absorbed Latent MLA KV Cache",
    origin="CUSTOM",
    origin_note="custom NumPy reference and custom MLX cache/attention patch; MLA matrix "
                "absorption algebra is from DeepSeek-V2 (arXiv:2405.04434)",
    mechanism_novel="NO",
    hardware_timings="PENDING_M1",
)


def _try_import(name: str):
    try:
        return importlib.import_module(name), None
    except Exception as e:  # noqa: BLE001
        return None, f"{type(e).__name__}: {e}"


def analytical_report() -> Dict[str, Any]:
    out = {}
    for n in (2048, 4096):
        a = accounting(n)
        out[f"ctx_{n}"] = dict(
            kv_bytes_decompressed=a["kv_bytes_decompressed"],
            kv_bytes_latent=a["kv_bytes_latent"],
            kv_bytes_saved=a["kv_bytes_saved"],
            kv_bytes_per_context_token_decompressed=a["kv_bytes_per_context_token_decompressed"],
            kv_bytes_per_context_token_latent=a["kv_bytes_per_context_token_latent"],
            kv_ratio=a["kv_ratio"],
            bytes_per_token_baseline=a["bytes_per_token_baseline"],
            bytes_per_token_absorbed=a["bytes_per_token_absorbed"],
            kv_share_baseline_pct=round(a["kv_share_baseline_pct"], 4),
            decode_speedup_cap_pct_byte_bound=round(a["decode_speedup_cap_pct"], 4),
            ceiling_tok_s_baseline_at_68_25_GBps=round(a["ceiling_tok_s_baseline_68gbs"], 4),
            ceiling_tok_s_absorbed_at_68_25_GBps=round(a["ceiling_tok_s_absorbed_68gbs"], 4),
            ceiling_note="analytical bandwidth ceilings, NOT measurements",
            absorbed_attention_flops=a["flops"]["absorbed_total"],
            absorbed_kv_loop_AI_flops_per_byte=round(a["arithmetic_intensity"]["absorbed_kv_loop"], 4),
            m1_fp16_ridge_flops_per_byte=round(a["arithmetic_intensity"]["m1_fp16_ridge"], 4),
            measured_decode_tok_s_baseline="PENDING_M1",
            measured_decode_tok_s_absorbed="PENDING_M1",
            measured_speedup="PENDING_M1",
            measured_peak_memory="PENDING_M1",
            parity_max_abs_err_logits="PENDING_M1",
        )
    return out


def dry_run(reason: str) -> int:
    report = dict(
        status="PENDING_M1",
        reason=reason,
        platform=platform.platform(),
        machine=platform.machine(),
        provenance=PROVENANCE,
        analytical=analytical_report(),
        m1_protocol=dict(
            contexts=[2048, 4096],
            decode_tokens_min=256,
            runs_required_for_promotion=">= 20 runs across >= 2 calendar days, CoV < 5% (portfolio.md A5 rules)",
            parity="max_abs_err of decode logits and greedy token agreement, baseline vs absorbed",
        ),
    )
    print(json.dumps(report, indent=2))
    print()
    print(accounting_table())
    print("\nstatus: PENDING_M1 - no hardware timing was measured or estimated.")
    return 0


# ======================================================================================
# MLX implementation (only imported/executed when mlx is available)
# ======================================================================================
def build_mlx_classes(mx, nn):
    class LatentMLAKVCache:
        """Stores c_kv [B, 1, T, d_c] (after kv_a_layernorm) and k_pe [B, 1, T, d_rope]
        (after RoPE, shared by all heads). Grows in steps of 256 like mlx-lm KVCache."""

        step = 256
        latent = True

        def __init__(self):
            self.c_kv = None
            self.k_pe = None
            self.offset = 0

        def update_and_fetch(self, c_kv, k_pe):
            prev = self.offset
            L = c_kv.shape[2]
            if self.c_kv is None or (prev + L) > self.c_kv.shape[2]:
                B = c_kv.shape[0]
                n_steps = (self.step + L - 1) // self.step
                new_c = mx.zeros((B, 1, n_steps * self.step, c_kv.shape[3]), dtype=c_kv.dtype)
                new_k = mx.zeros((B, 1, n_steps * self.step, k_pe.shape[3]), dtype=k_pe.dtype)
                if self.c_kv is not None:
                    if prev % self.step != 0:
                        self.c_kv = self.c_kv[..., :prev, :]
                        self.k_pe = self.k_pe[..., :prev, :]
                    self.c_kv = mx.concatenate([self.c_kv, new_c], axis=2)
                    self.k_pe = mx.concatenate([self.k_pe, new_k], axis=2)
                else:
                    self.c_kv, self.k_pe = new_c, new_k
            self.offset += L
            self.c_kv[..., prev:self.offset, :] = c_kv
            self.k_pe[..., prev:self.offset, :] = k_pe
            return self.c_kv[..., :self.offset, :], self.k_pe[..., :self.offset, :]

        def size(self):
            return self.offset

        def empty(self):
            return self.c_kv is None

        @property
        def state(self):
            if self.c_kv is None:
                return []
            return self.c_kv[..., :self.offset, :], self.k_pe[..., :self.offset, :]

        @state.setter
        def state(self, v):
            if v is None or len(v) == 0:
                self.c_kv, self.k_pe, self.offset = None, None, 0
            else:
                self.c_kv, self.k_pe = v
                self.offset = self.c_kv.shape[2]

        @property
        def nbytes(self):
            if self.c_kv is None:
                return 0
            return (self.c_kv[..., :self.offset, :].nbytes + self.k_pe[..., :self.offset, :].nbytes)

        def is_trimmable(self):
            return True

        def trim(self, n):
            n = min(self.offset, n)
            self.offset -= n
            return n

    return LatentMLAKVCache


def _dense_weight(mx, layer):
    """Return an fp16/bf16 dense weight [out, in] for a Linear or QuantizedLinear."""
    if hasattr(layer, "scales") and hasattr(layer, "bits"):
        kwargs = dict(group_size=layer.group_size, bits=layer.bits)
        if getattr(layer, "mode", "affine") != "affine":
            kwargs["mode"] = layer.mode
        w = mx.dequantize(layer.weight, layer.scales, getattr(layer, "biases", None), **kwargs)
        return w
    return layer.weight


def prepare_absorbed_weights(mx, attn, dtype, output_mode: str):
    """Precompute per-layer absorbed weights once (load time), in the activation dtype.

    For 4-bit checkpoints kv_b_proj / o_proj are QuantizedLinear; they are dequantized once
    here so decode never pays a per-token dequant. Stored W_UK / W_UV are then 16-bit, i.e.
    more bytes than the 4-bit kv_b they replace (see mechanism_note.md, 'quantized kv_b').
    """
    H = attn.num_heads
    dn, dv, dc = attn.qk_nope_head_dim, attn.v_head_dim, attn.kv_lora_rank
    kvb = _dense_weight(mx, attn.kv_b_proj).astype(dtype).reshape(H, dn + dv, dc)
    w_uk = mx.contiguous(kvb[:, :dn, :])          # [H, dn, dc]
    w_uv = mx.contiguous(kvb[:, dn:, :])          # [H, dv, dc]
    wo = _dense_weight(mx, attn.o_proj).astype(dtype)   # [hidden, H*dv]
    attn._abs_w_uk = w_uk
    attn._abs_w_uv = w_uv
    if output_mode == "fused":
        hidden = wo.shape[0]
        wo_h = wo.reshape(hidden, H, dv)                      # [hidden, H, dv]
        # W_O_abs[h] = W_O_h @ W_UV_h : [H, hidden, dc]
        attn._abs_w_o = mx.contiguous(mx.einsum("ohv,hvc->hoc", wo_h, w_uv))
    mx.eval(attn._abs_w_uk, attn._abs_w_uv, *([attn._abs_w_o] if output_mode == "fused" else []))


def make_absorbed_call(mx, base_mod, output_mode: str):
    sdpa = base_mod.scaled_dot_product_attention

    def absorbed_call(self, x, mask=None, cache=None):
        B, L, D = x.shape
        H = self.num_heads
        dn, dr, dv, dc = (self.qk_nope_head_dim, self.qk_rope_head_dim,
                          self.v_head_dim, self.kv_lora_rank)
        if self.q_lora_rank is None:
            q = self.q_proj(x)
        else:
            q = self.q_b_proj(self.q_a_layernorm(self.q_a_proj(x)))
        q = q.reshape(B, L, H, dn + dr).transpose(0, 2, 1, 3)
        q_nope, q_pe = mx.split(q, [dn], axis=-1)

        compressed_kv = self.kv_a_proj_with_mqa(x)
        compressed_kv, k_pe = mx.split(compressed_kv, [dc], axis=-1)
        c_kv = self.kv_a_layernorm(compressed_kv)                 # cache AFTER norm
        offset = cache.offset if cache is not None else 0
        q_pe = self.rope(q_pe, offset)
        k_pe = self.rope(k_pe.reshape(B, L, 1, dr).transpose(0, 2, 1, 3), offset)  # [B,1,L,dr]
        c_kv = c_kv.reshape(B, 1, L, dc)

        if cache is not None:
            c_all, k_all = cache.update_and_fetch(c_kv, k_pe)
        else:
            c_all, k_all = c_kv, k_pe

        if L > 1 or cache is None:
            # PREFILL: expand the latent cache and run standard decompressed attention.
            T = c_all.shape[2]
            kv = self.kv_b_proj(c_all.reshape(B, T, dc))          # still 4-bit matmul
            kv = kv.reshape(B, T, H, dn + dv).transpose(0, 2, 1, 3)
            k_nope, values = mx.split(kv, [dn], axis=-1)
            keys = mx.concatenate([k_nope, mx.broadcast_to(k_all, (B, H, T, dr))], axis=-1)
            queries = mx.concatenate([q_nope, q_pe], axis=-1)
            out = sdpa(queries, keys, values, cache=cache, scale=self.scale, mask=mask)
            out = out.transpose(0, 2, 1, 3).reshape(B, L, H * dv)
            return self.o_proj(out)

        # DECODE (L == 1): absorbed latent attention, never materializes per-head K/V.
        w_uk = self._abs_w_uk                                      # [H, dn, dc]
        q_abs = mx.einsum("bhld,hdc->bhlc", q_nope, w_uk)          # [B,H,1,dc]
        c_t = c_all[:, 0]                                          # [B,T,dc]
        k_t = k_all[:, 0]                                          # [B,T,dr]
        s = mx.einsum("bhlc,btc->bhlt", q_abs, c_t) + mx.einsum("bhlr,btr->bhlt", q_pe, k_t)
        s = s * self.scale
        if mask is not None and not isinstance(mask, str):
            s = mx.where(mask, s, mx.finfo(s.dtype).min) if mask.dtype == mx.bool_ else s + mask
        a = mx.softmax(s.astype(mx.float32), axis=-1).astype(s.dtype)
        o_lat = mx.einsum("bhlt,btc->bhlc", a, c_t)                # [B,H,1,dc]
        if output_mode == "fused":
            return mx.einsum("bhlc,hoc->blo", o_lat, self._abs_w_o)
        v = mx.einsum("bhlc,hvc->bhlv", o_lat, self._abs_w_uv)
        return self.o_proj(v.transpose(0, 2, 1, 3).reshape(B, L, H * dv))

    return absorbed_call


def _layers(model):
    m = model.model if hasattr(model, "model") else model
    return list(m.layers)


def install_absorbed(mx, nn, model, base_mod, output_mode):
    cls = type(_layers(model)[0].self_attn)
    if not hasattr(cls, "_cand09_original_call"):
        cls._cand09_original_call = cls.__call__
    dtype = _layers(model)[0].self_attn.kv_a_layernorm.weight.dtype
    for layer in _layers(model):
        prepare_absorbed_weights(mx, layer.self_attn, dtype, output_mode)
    cls.__call__ = make_absorbed_call(mx, base_mod, output_mode)
    return cls


def uninstall_absorbed(model):
    cls = type(_layers(model)[0].self_attn)
    if hasattr(cls, "_cand09_original_call"):
        cls.__call__ = cls._cand09_original_call


def make_latent_caches(model, LatentMLAKVCache):
    return [LatentMLAKVCache() for _ in _layers(model)]


def cache_nbytes(caches) -> int:
    tot = 0
    for c in caches:
        if getattr(c, "keys", None) is not None and hasattr(c, "keys_and_values"):
            k, v = c.keys_and_values()          # logical (offset-trimmed) size
            n = k.nbytes + v.nbytes
        else:
            n = getattr(c, "nbytes", 0)
        tot += n
    return int(tot)


def run_once(mx, model, prompt_ids, decode_tokens: int, caches):
    """Prefill prompt_ids, then greedy-decode decode_tokens tokens. Returns stats + traces."""
    mx.synchronize()
    t0 = time.perf_counter()
    logits = model(prompt_ids[None], cache=caches)
    y = mx.argmax(logits[:, -1, :], axis=-1)
    mx.eval(y)
    mx.synchronize()
    t_prefill = time.perf_counter() - t0
    toks, step_logits = [], []
    t1 = time.perf_counter()
    for _ in range(decode_tokens):
        logits = model(y[:, None], cache=caches)
        step_logits.append(logits[:, -1, :].astype(mx.float32))
        y = mx.argmax(logits[:, -1, :], axis=-1)
        mx.eval(y)
        toks.append(int(y.item()))
    mx.synchronize()
    t_decode = time.perf_counter() - t1
    return dict(prefill_s=t_prefill, decode_s=t_decode,
                decode_tok_s=decode_tokens / t_decode, tokens=toks,
                logits=mx.stack(step_logits, axis=1), cache_bytes=cache_nbytes(caches))


def stats(xs: List[float]) -> Dict[str, float]:
    mean = statistics.fmean(xs)
    std = statistics.stdev(xs) if len(xs) > 1 else 0.0
    return dict(n=len(xs), mean=mean, std=std, cov_pct=100.0 * std / mean if mean else float("nan"),
                min=min(xs), max=max(xs))


def bench_m1(args) -> int:
    import mlx.core as mx
    import mlx.nn as nn  # noqa: F401
    import mlx_lm
    from mlx_lm import load
    from mlx_lm.models import cache as cache_mod
    from mlx_lm.models import deepseek_v2 as ds_mod

    LatentMLAKVCache = build_mlx_classes(mx, nn)
    model, tokenizer = load(args.model)
    mx.eval(model.parameters())

    filler = tokenizer.encode(
        "The absorbed latent cache stores the normalized compressed key-value vector and the "
        "shared rotary key, and attention is computed without expanding per-head keys and values. ")
    results = dict(status="MEASURED_M1", provenance=PROVENANCE, model=args.model,
                   mlx_version=getattr(mx, "__version__", "unknown"),
                   mlx_lm_version=getattr(mlx_lm, "__version__", "unknown"),
                   output_mode=args.output_mode, decode_tokens=args.decode_tokens,
                   runs=args.runs, contexts={})

    for ctx in args.contexts:
        reps = math.ceil(ctx / len(filler))
        ids = mx.array((filler * reps)[:ctx])
        per_mode = {}
        traces = {}
        for mode in ("baseline", "absorbed"):
            if mode == "absorbed":
                install_absorbed(mx, nn, model, ds_mod, args.output_mode)
            tok_s, pref, cbytes, peak = [], [], [], []
            for r in range(args.warmup + args.runs):
                caches = (make_latent_caches(model, LatentMLAKVCache) if mode == "absorbed"
                          else cache_mod.make_prompt_cache(model))
                mx.reset_peak_memory()
                out = run_once(mx, model, ids, args.decode_tokens, caches)
                if r >= args.warmup:
                    tok_s.append(out["decode_tok_s"])
                    pref.append(out["prefill_s"])
                    cbytes.append(out["cache_bytes"])
                    peak.append(mx.get_peak_memory())
                    if mode not in traces:
                        traces[mode] = out
            per_mode[mode] = dict(decode_tok_s=stats(tok_s), prefill_s=stats(pref),
                                  kv_cache_bytes_allocated=max(cbytes),
                                  peak_memory_bytes=max(peak))
            if mode == "absorbed":
                uninstall_absorbed(model)
        lb, la = traces["baseline"]["logits"], traces["absorbed"]["logits"]
        max_abs = float(mx.max(mx.abs(lb - la)).item())
        agree = sum(int(a == b) for a, b in zip(traces["baseline"]["tokens"],
                                                traces["absorbed"]["tokens"]))
        results["contexts"][str(ctx)] = dict(
            **per_mode,
            speedup_mean=per_mode["absorbed"]["decode_tok_s"]["mean"]
            / per_mode["baseline"]["decode_tok_s"]["mean"],
            parity=dict(max_abs_err_logits=max_abs,
                        greedy_token_agreement=agree / len(traces["baseline"]["tokens"]),
                        first_divergence=next((i for i, (a, b) in enumerate(zip(
                            traces["baseline"]["tokens"], traces["absorbed"]["tokens"])) if a != b), None)),
            analytical=analytical_report()[f"ctx_{ctx}"],
        )
    print(json.dumps(results, indent=2, default=str))
    if args.json_out:
        with open(args.json_out, "w") as f:
            json.dump(results, f, indent=2, default=str)
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dry-run", action="store_true", help="print analytical PENDING_M1 report and exit")
    p.add_argument("--force", action="store_true", help="attempt MLX run even if platform is not Darwin")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--contexts", type=int, nargs="+", default=[2048, 4096])
    p.add_argument("--decode-tokens", type=int, default=256)
    p.add_argument("--runs", type=int, default=10)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--output-mode", choices=["explicit", "fused"], default="explicit")
    p.add_argument("--json-out", default=None)
    args = p.parse_args(argv)

    if args.dry_run:
        return dry_run("--dry-run requested")
    if args.decode_tokens < 256:
        print(f"warning: --decode-tokens {args.decode_tokens} < 256 violates the N >= 256 rule",
              file=sys.stderr)
    mx_mod, err_mx = _try_import("mlx.core")
    lm_mod, err_lm = _try_import("mlx_lm")
    if mx_mod is None or lm_mod is None:
        return dry_run(f"mlx/mlx_lm unavailable (mlx: {err_mx}; mlx_lm: {err_lm})")
    if platform.system() != "Darwin" and not args.force:
        return dry_run(f"platform {platform.system()} is not macOS; M1 Metal run not possible")
    return bench_m1(args)


if __name__ == "__main__":
    sys.exit(main())
