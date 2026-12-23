#!/usr/bin/env python3
"""bench_m1_mlx.py - Candidate #8 Dynamic Layer Skipping, MLX/Metal benchmark for Apple M1 16 GB.

Provenance: origin = CUSTOM | mechanism_novel = YES | hardware_timings = PENDING_M1

Modes
  --dry-run   (default on non-Darwin hosts or when mlx / mlx_lm cannot be imported):
              prints the exact analytical bytes/token table for baseline vs ~25% layer skip
              (kv_omit / kv_lightweight_proj / kv_stale_copy), for DeepSeek-V2-Lite (decompressed
              and latent/#9 KV) and Qwen3-8B at 2K and 4K. Every timing field is PENDING_M1.
  M1 run      (Darwin + mlx + mlx_lm): loads the pinned mlx-lm model, greedily decodes
              --gen-tokens tokens after an exact-length prompt, for the baseline and for the
              skip variants, and reports decode tok/s, deltas, and greedy top-1 agreement and
              D_KL against the baseline on the baseline's own token trajectory (teacher forced).

Skipping semantics on MLX
  The gate (DynamicLayerSkipGate) decides per token and layer on entry to the layer, using only
  hidden states already computed. A skipped layer returns its input unchanged (no attention, no
  FFN/MoE). KV handling per --kv-mode:
    kv_omit             the layer is not called, so its mlx-lm KVCache gets no entry for this token.
                        WARNING: mlx-lm KVCache uses its own offset as the RoPE position, so a hole
                        shifts RoPE positions of later tokens in that layer. The runner detects
                        RoPE usage and reports rope_position_hazard=true; treat kv_omit timings as
                        valid but its quality numbers as provisional until the cache stores absolute
                        positions. Byte accounting assumes a compacted cache.
    kv_lightweight_proj the layer's KV entry is computed from the layer input and appended to the
                        cache (advancing the offset, so RoPE positions stay correct); attention and
                        FFN/MoE are skipped.
    kv_stale_copy       the latest cached entry of the layer is appended again; attention and
                        FFN/MoE are skipped.
  Layer internals are accessed by attribute names used by mlx-lm 0.32.x (input_layernorm,
  self_attn, post_attention_layernorm, mlp, and for DeepSeek kv_a_proj_with_mqa / kv_b_proj /
  kv_a_layernorm / rope). If a model does not expose them, the runner falls back to kv_omit
  semantics for that mode and records the fallback.

No timing is ever invented: on hosts without MLX every timing is the string "PENDING_M1".
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
import platform
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dynamic_layer_skip as dls  # noqa: E402

MODELS = {
    "ds": ("mlx-community/DeepSeek-V2-Lite-Chat-4bit-mlx", "a33a8ad64477b9ca7a65b6dc1d8c06c997f87216"),
    "qwen": ("mlx-community/Qwen3-8B-4bit", "545dc4251c05440727734bcd94334791f6ab0192"),
}
PENDING = "PENDING_M1"


def analytical_table(dyn_pattern_file: Path | None = None) -> dict:
    table = {}
    pats = {}
    if dyn_pattern_file and dyn_pattern_file.exists():
        res = json.loads(dyn_pattern_file.read_text())
        sr = res.get("skip_rates", {})
        if "L27|cosine|kv_omit" in sr:
            pats["ds"] = sr["L27|cosine|kv_omit"]["per_layer_skip_rate"]
        if "L36|cosine|kv_omit" in sr:
            pats["qwen"] = sr["L36|cosine|kv_omit"]["per_layer_skip_rate"]
    for key, mk, pk in (("DS_decompressed_kv", lambda: dls.ds_model(False), "ds"),
                        ("DS_latent_kv_cand9", lambda: dls.ds_model(True), "ds"),
                        ("Qwen3_8B", dls.qwen_model, "qwen")):
        m = mk()
        inst = dls.LayerSkipInstrumentation(m)
        for ctx in (2048, 4096):
            b = inst.bounds_reproduction(ctx)
            row = {
                "baseline_bytes_per_token": b["baseline_bytes"],
                "static_skip_layers": len(b["skipped_layers"]),
                "static_skip_bytes_saved": b["skipped_bytes"],
                "static_skip_byte_share_saved": b["byte_share_saved"],
                "static_skip_decode_cap_byte_bound": b["decode_cap"],
                "modes_static": {},
                "measured_decode_tok_s_baseline": PENDING,
                "measured_decode_tok_s_skip": PENDING,
                "measured_speedup": PENDING,
            }
            skipped = b["skipped_layers"]
            pat = inst.static_pattern(m.n_layers, skipped)
            for mode in dls.KV_MODES:
                a = inst.account(ctx, pat, mode)
                row["modes_static"][mode] = {"bytes_per_token": a["bytes_per_token"],
                                             "byte_share_saved": a["byte_share_saved"],
                                             "decode_cap_byte_bound": a["decode_cap"]}
            if pk in pats:
                row["modes_dynamic_surrogate_pattern"] = {}
                for mode in dls.KV_MODES:
                    a = inst.account(ctx, pats[pk], mode)
                    row["modes_dynamic_surrogate_pattern"][mode] = {
                        "bytes_per_token": a["bytes_per_token"],
                        "byte_share_saved": a["byte_share_saved"],
                        "decode_cap_byte_bound": a["decode_cap"]}
            table[f"{key}@{ctx}"] = row
    return table


def mlx_available() -> tuple[bool, str]:
    if platform.system() != "Darwin":
        return False, f"host is {platform.system()} ({platform.machine()}), not macOS Apple Silicon"
    for mod in ("mlx.core", "mlx_lm"):
        try:
            importlib.import_module(mod)
        except Exception as e:  # pragma: no cover
            return False, f"cannot import {mod}: {e}"
    return True, "ok"


# ---------------------------------------------------------------------------------------------
# MLX path (only executed on an Apple Silicon Mac with mlx + mlx_lm)
# ---------------------------------------------------------------------------------------------
def _get_layers(model):
    inner = getattr(model, "model", model)
    return inner.layers


class MLXSkipController:
    """Holds the gate and per-layer wrappers' shared state."""

    def __init__(self, n_layers, gate_kind, kv_mode, target):
        self.gate = dls.DynamicLayerSkipGate(dls.GateConfig(n_layers=n_layers, gate=gate_kind,
                                                            target_skip_rate=target, calib_tokens=10**9))
        self.kv_mode = kv_mode
        self.enabled = False
        self.decode = False
        self.skipped_this_token = []
        self.fallbacks = set()
        self.rope_hazard = False
        self.skip_total = 0
        self.layer_evals = 0


def _np(x):
    import numpy as np
    import mlx.core as mx
    return np.array(x.astype(mx.float32)).reshape(-1)


def install_wrappers(model, ctrl: MLXSkipController):
    import mlx.core as mx
    import numpy as np

    layers = _get_layers(model)
    L = len(layers)
    orig = [type(l).__call__ for l in layers]

    def kv_entry_and_append(layer, x, cache):
        attn = layer.self_attn
        h = layer.input_layernorm(x)
        if hasattr(attn, "kv_a_proj_with_mqa"):
            comp = attn.kv_a_proj_with_mqa(h)
            latent, k_pe = mx.split(comp, [attn.kv_lora_rank], axis=-1)
            if getattr(cache, "latent", False):
                cache.update_and_fetch(latent, k_pe)   # absorbed latent cache (#9) style
            else:
                B, S, _ = latent.shape
                kv = attn.kv_b_proj(attn.kv_a_layernorm(latent))
                kv = kv.reshape(B, S, attn.num_heads, -1).transpose(0, 2, 1, 3)
                k_nope, v = mx.split(kv, [attn.qk_nope_head_dim], axis=-1)
                k_pe = attn.rope(k_pe.reshape(B, S, 1, -1).transpose(0, 2, 1, 3))
                k = mx.concatenate([mx.broadcast_to(k_pe, k_nope.shape), k_nope], axis=-1)
                cache.update_and_fetch(k, v)
            return True
        if hasattr(attn, "k_proj") and hasattr(attn, "v_proj"):
            B, S, _ = h.shape
            k = attn.k_proj(h).reshape(B, S, attn.n_kv_heads, -1).transpose(0, 2, 1, 3)
            v = attn.v_proj(h).reshape(B, S, attn.n_kv_heads, -1).transpose(0, 2, 1, 3)
            if hasattr(attn, "k_norm"):
                k = attn.k_norm(k)
            k = attn.rope(k, offset=cache.offset)
            cache.update_and_fetch(k, v)
            return True
        return False

    def stale_append(cache):
        try:
            ks, vs = cache.state
            if cache.offset == 0:
                return False
            cache.update_and_fetch(ks[..., cache.offset - 1: cache.offset, :],
                                   vs[..., cache.offset - 1: cache.offset, :])
            return True
        except Exception:
            return False

    def make(idx, layer):
        call = orig[idx]

        def wrapped(x, mask=None, cache=None):
            if x.shape[1] != 1 or not ctrl.decode:
                return call(layer, x, mask, cache)
            g = ctrl.gate
            h_in = _np(x[0, -1])
            if idx == 0:
                ctrl.skipped_this_token = []
                wrapped.prev_in = None
            prev = getattr(wrapped, "prev_in", None)
            if idx == 0 or prev is None:
                inc_change, inc_ang = 1.0, 1.0
            else:
                inc_change = float(np.linalg.norm(h_in - prev) / (np.linalg.norm(prev) + 1e-12))
                inc_ang = 1.0 - dls._cos(h_in, prev)
            wrapped.prev_in = h_in
            if not g.protected[idx]:
                g.update_incoming(idx, inc_change, inc_ang)
            skip = False
            if ctrl.enabled:
                sc = g.layer_scores(*_incoming_vectors(L, idx, inc_change, inc_ang))
                wrapped.scores = sc
                skip = g.decide(idx, float(sc[idx]), len(ctrl.skipped_this_token))
            ctrl.layer_evals += 1
            if not skip:
                out = call(layer, x, mask, cache)
                g.observe_execution(idx, h_in, _np(out[0, -1]))
            else:
                ctrl.skipped_this_token.append(idx)
                ctrl.skip_total += 1
                out = x
                if cache is not None and ctrl.kv_mode != "kv_omit":
                    ok = False
                    try:
                        ok = kv_entry_and_append(layer, x, cache) if ctrl.kv_mode == "kv_lightweight_proj" \
                            else stale_append(cache)
                    except Exception:
                        ok = False
                    if not ok:
                        ctrl.fallbacks.add(ctrl.kv_mode)
                elif cache is not None and ctrl.kv_mode == "kv_omit":
                    if hasattr(getattr(layer, "self_attn", None), "rope"):
                        ctrl.rope_hazard = True
            if idx == L - 1 and ctrl.enabled:
                g.end_token(ctrl.skipped_this_token, getattr(wrapped, "scores", None))
            return out

        return wrapped

    # Special methods are resolved on the class, so an instance-level __call__ would be ignored.
    # Replace each list entry with a proxy nn.Module whose class defines __call__.
    import mlx.nn as nn

    class SkipProxy(nn.Module):
        def __init__(self, inner, fn):
            super().__init__()
            self.inner = inner
            object.__setattr__(self, "_fn", fn)

        def __call__(self, *a, **kw):
            return self._fn(*a, **kw)

        def __getattr__(self, name):
            try:
                return super().__getattr__(name)
            except AttributeError:
                return getattr(self.inner, name)

    if layers and isinstance(layers[0], SkipProxy):
        layers = [l.inner for l in layers]
    proxies = [SkipProxy(l, make(i, l)) for i, l in enumerate(layers)]
    inner = getattr(model, "model", model)
    try:
        inner.layers = proxies
    except Exception:
        for i, pxy in enumerate(proxies):
            layers[i] = pxy
    return proxies


def _incoming_vectors(L, idx, c, a):
    import numpy as np
    cc = np.ones(L)
    aa = np.ones(L)
    cc[idx] = c
    aa[idx] = a
    return cc, aa


def run_m1(args) -> dict:  # pragma: no cover - M1 only
    import mlx.core as mx
    from mlx_lm import load

    name, rev = MODELS[args.model]
    model, tok = load(name, revision=rev)
    layers = _get_layers(model)
    L = len(layers)
    ids = tok.encode(args.prompt)
    while len(ids) < args.ctx:
        ids = ids + ids
    ids = ids[: args.ctx]

    def decode(skip: bool, kv_mode: str, collect_logits=None, force_tokens=None):
        from mlx_lm.models.cache import make_prompt_cache
        cache = make_prompt_cache(model)
        ctrl = MLXSkipController(L, args.gate, kv_mode, args.target)
        install_wrappers(model, ctrl)
        logits = model(mx.array(ids)[None], cache=cache)
        mx.eval(logits)
        ctrl.decode = True
        ctrl.enabled = skip
        # calibrate on prompt statistics: reuse prefill observations already stored in gate
        ctrl.gate.cfg.calib_tokens = 0
        if ctrl.gate.tau_u is None and ctrl.gate.calib_scores:
            ctrl.gate._init_threshold()
        y = int(mx.argmax(logits[0, -1]).item())
        out_tokens, out_logits = [], []
        t0 = time.perf_counter()
        for i in range(args.gen_tokens):
            inp = force_tokens[i] if force_tokens is not None else y
            lg = model(mx.array([[inp]]), cache=cache)
            mx.eval(lg)
            out_tokens.append(inp)
            out_logits.append(lg[0, -1].astype(mx.float32))
            y = int(mx.argmax(lg[0, -1]).item())
        dt = time.perf_counter() - t0
        return {"tok_s": args.gen_tokens / dt, "tokens": out_tokens,
                "logits": mx.stack(out_logits), "ctrl": ctrl}

    results = {"model": name, "revision": rev, "ctx": args.ctx, "gen_tokens": args.gen_tokens, "runs": {}}
    import numpy as np
    for rep in range(args.reps):
        base = decode(False, "kv_omit")
        results["runs"].setdefault("baseline", []).append(base["tok_s"])
        for mode in args.kv_modes:
            sk = decode(True, mode, force_tokens=base["tokens"])
            results["runs"].setdefault(f"skip_{mode}", []).append(sk["tok_s"])
            bl = np.array(base["logits"])
            sl = np.array(sk["logits"])
            agree = float(np.mean(np.argmax(bl, -1) == np.argmax(sl, -1)))
            dkl = float(np.mean(dls.kl_rows(bl, sl)))
            results.setdefault("quality", {}).setdefault(mode, []).append(
                {"top1_agreement": agree, "D_KL": dkl,
                 "skip_rate": sk["ctrl"].skip_total / max(1, sk["ctrl"].layer_evals),
                 "rope_position_hazard": sk["ctrl"].rope_hazard,
                 "fallbacks": sorted(sk["ctrl"].fallbacks)})
    return results


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--model", choices=sorted(MODELS), default="ds")
    ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--gen-tokens", type=int, default=128)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--gate", choices=("cosine", "residual_norm"), default="cosine")
    ap.add_argument("--target", type=float, default=0.25)
    ap.add_argument("--kv-modes", nargs="+", default=list(dls.KV_MODES), choices=dls.KV_MODES)
    ap.add_argument("--prompt", default="The history of computing began ")
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args()

    ok, why = mlx_available()
    report = {
        "candidate": "#8 Dynamic Layer Skipping",
        "origin": "CUSTOM",
        "mechanism_novel": "YES",
        "hardware_timings": PENDING,
        "analytical_bytes": analytical_table(HERE / "test_results.json"),
    }
    if args.dry_run or not ok:
        report["status"] = PENDING
        report["reason"] = "dry-run requested" if args.dry_run and ok else why
        report["note"] = ("Analytical byte deltas only. decode_cap_byte_bound = baseline_bytes / new_bytes - 1 "
                          "at unchanged bandwidth; it is a ceiling, not a measured speedup.")
    else:  # pragma: no cover
        report["status"] = "M1_MEASURED"
        report["hardware_timings"] = "MEASURED_M1"
        report["m1"] = run_m1(args)
    txt = json.dumps(report, indent=2)
    print(txt)
    if args.json_out:
        Path(args.json_out).write_text(txt)
    return 0


if __name__ == "__main__":
    sys.exit(main())
