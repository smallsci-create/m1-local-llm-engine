#!/usr/bin/env python3
"""
Independent Hugging Face transformers CPU parity verifier for real
mlx-community/DeepSeek-V2-Lite-Chat-4bit-mlx weights against
/workspace/engine/e2e_mla_moe_model.hpp.

Pinned Hugging Face checkpoint:
  repo_id:  mlx-community/DeepSeek-V2-Lite-Chat-4bit-mlx
  revision: a33a8ad64477b9ca7a65b6dc1d8c06c997f87216

Memory guardrails:
  - Both C++ and HF transformers runs keep weights in 4-bit (mmap'd safetensors)
    and dequantize ONE matrix or active expert at a time on the fly.
  - The two engines run sequentially in separate processes (never simultaneously).
  - Peak RSS (VmHWM) is recorded and guarded (< 11 GiB abort threshold on 13 GiB box).
"""

import argparse
import gc
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

REPO_ID = "mlx-community/DeepSeek-V2-Lite-Chat-4bit-mlx"
REVISION_SHA = "a33a8ad64477b9ca7a65b6dc1d8c06c997f87216"
DEFAULT_CKPT = "/workspace/checkpoints/DeepSeek-V2-Lite-Chat-4bit-mlx"
DEFAULT_PROMPT = "Explain in one sentence why Apple Silicon unified memory helps local LLM inference:"
RSS_GUARD_KB = 11 * 1024 * 1024  # 11 GiB hard abort (< 13 GiB available)


def read_proc_kb(key: str) -> int:
    try:
        with open("/proc/self/status", "r") as f:
            for line in f:
                if line.startswith(key):
                    return int(line.split()[1])
    except Exception:
        pass
    return 0


def check_mem_guard(tag: str) -> None:
    rss = read_proc_kb("VmRSS:")
    if rss > RSS_GUARD_KB:
        raise RuntimeError(f"ABORT: VmRSS={rss/1024:.1f} MiB exceeded {RSS_GUARD_KB/1024:.1f} MiB guard at {tag}")


def run_hf_reference(ckpt_dir: str, out_dir: str, prompt_tokens: list[int], max_new_tokens: int) -> None:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from safetensors import safe_open
    from transformers.cache_utils import DynamicCache
    from transformers.models.deepseek_v2.configuration_deepseek_v2 import DeepseekV2Config
    from transformers.models.deepseek_v2.modeling_deepseek_v2 import (
        DeepseekV2Attention,
        DeepseekV2MLP,
        DeepseekV2RMSNorm,
        DeepseekV2RotaryEmbedding,
        DeepseekV2TopkRouter,
    )

    torch.set_num_threads(min(8, os.cpu_count() or 4))
    t0 = time.perf_counter()

    with open(os.path.join(ckpt_dir, "config.json")) as f:
        raw_cfg = json.load(f)
    cfg = DeepseekV2Config(**raw_cfg)
    cfg._attn_implementation = "eager"

    with open(os.path.join(ckpt_dir, "model.safetensors.index.json")) as f:
        weight_map = json.load(f)["weight_map"]

    shard_handles = {}
    for shard_name in sorted(set(weight_map.values())):
        shard_handles[shard_name] = safe_open(os.path.join(ckpt_dir, shard_name), framework="pt", device="cpu")

    def get_tensor(name: str) -> torch.Tensor:
        return shard_handles[weight_map[name]].get_tensor(name)

    def get_slice(name: str):
        return shard_handles[weight_map[name]].get_slice(name)

    # Exact MLX Q4_G64 dequantization (OpenMP C unpacker if available, verified bit-exact vs pure NumPy LUT)
    import ctypes
    _lib_path = "/tmp/libq4dequant.so"
    _c_unpack = None
    if os.path.exists(_lib_path):
        _lib = ctypes.CDLL(_lib_path)
        _c_unpack = _lib.unpack_mlx_q4_g64
        _c_unpack.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t]
        _c_unpack.restype = None
    _LUT_NP = np.stack([np.arange(256, dtype=np.float32) % 16, np.arange(256, dtype=np.float32) // 16], axis=-1)
    _verified_unpack = [False]

    def dequant_q4_g64(w_u32: torch.Tensor, scales_f16: torch.Tensor, biases_f16: torch.Tensor) -> torch.Tensor:
        N, kw = w_u32.shape
        K = kw * 8
        w_c = w_u32.contiguous()
        s_c = scales_f16.contiguous()
        b_c = biases_f16.contiguous()
        if _c_unpack is not None:
            out = torch.empty((N, K), dtype=torch.float32)
            _c_unpack(w_c.data_ptr(), s_c.data_ptr(), b_c.data_ptr(), out.data_ptr(), N, K)
            if not _verified_unpack[0]:
                ref = (_LUT_NP[w_c.numpy().view(np.uint8)].reshape(N, K // 64, 64) * s_c.numpy().astype(np.float32)[:, :, None] + b_c.numpy().astype(np.float32)[:, :, None]).reshape(N, K)
                max_diff = float(np.max(np.abs(out.numpy() - ref)))
                assert max_diff == 0.0, f"Q4 unpacker mismatch: {max_diff}"
                _verified_unpack[0] = True
            return out
        arr = (_LUT_NP[w_c.numpy().view(np.uint8)].reshape(N, K // 64, 64) * s_c.numpy().astype(np.float32)[:, :, None] + b_c.numpy().astype(np.float32)[:, :, None]).reshape(N, K)
        return torch.from_numpy(arr)

    def dequant_embed_rows(token_ids: list[int]) -> torch.Tensor:
        sw = get_slice("model.embed_tokens.weight")
        ss = get_slice("model.embed_tokens.scales")
        sb = get_slice("model.embed_tokens.biases")
        rows = []
        for tid in token_ids:
            w = sw[tid : tid + 1]
            s = ss[tid : tid + 1]
            b = sb[tid : tid + 1]
            rows.append(dequant_q4_g64(w, s, b))
        return torch.cat(rows, dim=0)  # [seq, H]

    class OnTheFlyQ4Linear(nn.Module):
        """Drop-in nn.Linear replacement that keeps weights in 4-bit mmap and dequantizes 1 matrix on the fly."""
        def __init__(self, prefix: str, expert_idx: int | None = None, chunk_rows: int = 0):
            super().__init__()
            self.prefix = prefix
            self.expert_idx = expert_idx
            self.chunk_rows = chunk_rows

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            if self.chunk_rows > 0:
                sw = get_slice(self.prefix + ".weight")
                ss = get_slice(self.prefix + ".scales")
                sb = get_slice(self.prefix + ".biases")
                total_rows = sw.get_shape()[0]
                outs = []
                for start in range(0, total_rows, self.chunk_rows):
                    end = min(start + self.chunk_rows, total_rows)
                    w = dequant_q4_g64(sw[start:end], ss[start:end], sb[start:end])
                    outs.append(F.linear(x, w))
                    del w
                return torch.cat(outs, dim=-1)
            if self.expert_idx is not None:
                e = self.expert_idx
                w_u32 = get_slice(self.prefix + ".weight")[e]
                s_f16 = get_slice(self.prefix + ".scales")[e]
                b_f16 = get_slice(self.prefix + ".biases")[e]
                w = dequant_q4_g64(w_u32, s_f16, b_f16)
            else:
                w = dequant_q4_g64(
                    get_tensor(self.prefix + ".weight"),
                    get_tensor(self.prefix + ".scales"),
                    get_tensor(self.prefix + ".biases"),
                )
            out = F.linear(x, w)
            del w
            return out

    # Build lightweight upstream transformers layer skeletons (no huge weights materialized!)
    rotary = DeepseekV2RotaryEmbedding(cfg)
    final_norm = DeepseekV2RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
    with torch.no_grad():
        final_norm.weight.copy_(get_tensor("model.norm.weight").to(torch.float32))
    lm_head = OnTheFlyQ4Linear("lm_head", chunk_rows=8192)

    layers = []
    for l in range(cfg.num_hidden_layers):
        pfx = f"model.layers.{l}"
        in_ln = DeepseekV2RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        post_ln = DeepseekV2RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        kv_a_ln = DeepseekV2RMSNorm(cfg.kv_lora_rank, eps=cfg.rms_norm_eps)
        with torch.no_grad():
            in_ln.weight.copy_(get_tensor(f"{pfx}.input_layernorm.weight").to(torch.float32))
            post_ln.weight.copy_(get_tensor(f"{pfx}.post_attention_layernorm.weight").to(torch.float32))
            kv_a_ln.weight.copy_(get_tensor(f"{pfx}.self_attn.kv_a_layernorm.weight").to(torch.float32))

        # Instantiate genuine upstream transformers DeepseekV2Attention on meta device (no wasted random init)
        with torch.device("meta"):
            attn = DeepseekV2Attention(cfg, layer_idx=l)
        attn.q_proj = OnTheFlyQ4Linear(f"{pfx}.self_attn.q_proj")
        attn.kv_a_proj_with_mqa = OnTheFlyQ4Linear(f"{pfx}.self_attn.kv_a_proj_with_mqa")
        attn.kv_a_layernorm = kv_a_ln
        attn.kv_b_proj = OnTheFlyQ4Linear(f"{pfx}.self_attn.kv_b_proj")
        attn.o_proj = OnTheFlyQ4Linear(f"{pfx}.self_attn.o_proj")

        is_moe = l >= cfg.first_k_dense_replace
        if not is_moe:
            with torch.device("meta"):
                mlp = DeepseekV2MLP(cfg, intermediate_size=cfg.intermediate_size)
            mlp.gate_proj = OnTheFlyQ4Linear(f"{pfx}.mlp.gate_proj")
            mlp.up_proj = OnTheFlyQ4Linear(f"{pfx}.mlp.up_proj")
            mlp.down_proj = OnTheFlyQ4Linear(f"{pfx}.mlp.down_proj")
            layers.append((in_ln, attn, post_ln, False, mlp, None, None))
        else:
            router = DeepseekV2TopkRouter(cfg)
            with torch.no_grad():
                router.weight.copy_(get_tensor(f"{pfx}.mlp.gate.weight").to(torch.float32))
            with torch.device("meta"):
                shared = DeepseekV2MLP(cfg, intermediate_size=cfg.n_shared_experts * cfg.moe_intermediate_size)
            shared.gate_proj = OnTheFlyQ4Linear(f"{pfx}.mlp.shared_experts.gate_proj")
            shared.up_proj = OnTheFlyQ4Linear(f"{pfx}.mlp.shared_experts.up_proj")
            shared.down_proj = OnTheFlyQ4Linear(f"{pfx}.mlp.shared_experts.down_proj")
            layers.append((in_ln, attn, post_ln, True, None, router, shared))

    gc.collect()
    load_sec = time.perf_counter() - t0
    check_mem_guard("hf_after_init")
    print(f"[hf] initialized 27 upstream transformers layers in {load_sec:.3f}s | VmRSS={read_proc_kb('VmRSS:')/1024:.1f} MiB VmHWM={read_proc_kb('VmHWM:')/1024:.1f} MiB", file=sys.stderr)

    cache = DynamicCache(config=cfg)

    def forward_step(tok_ids: list[int], pos_start: int, record_trace: bool):
        with torch.no_grad():
            seq_len = len(tok_ids)
            hidden = dequant_embed_rows(tok_ids).unsqueeze(0)  # [1, seq_len, H]
            pos_ids = torch.arange(pos_start, pos_start + seq_len, dtype=torch.long).unsqueeze(0)
            pos_emb = rotary(hidden, pos_ids)

            # Causal mask for prefill if seq_len > 1
            if seq_len > 1:
                total_len = pos_start + seq_len
                mask = torch.full((1, 1, seq_len, total_len), float("-inf"), dtype=torch.float32)
                for i in range(seq_len):
                    mask[0, 0, i, : pos_start + i + 1] = 0.0
            else:
                mask = None

            trace = None
            if record_trace:
                trace = {
                    "embed_hidden": hidden[0, -1].numpy().copy(),
                    "layer_hidden": [],
                    "step0_experts": {},
                }

            for l, (in_ln, attn, post_ln, is_moe, dense_mlp, router, shared_mlp) in enumerate(layers):
                residual = hidden
                h_norm = in_ln(hidden)
                attn_out, _ = attn(
                    hidden_states=h_norm,
                    attention_mask=mask,
                    cache=cache,
                    position_embeddings=pos_emb,
                )
                hidden = residual + attn_out

                residual = hidden
                h_norm = post_ln(hidden)
                if not is_moe:
                    mlp_out = dense_mlp(h_norm)
                else:
                    # Genuine upstream transformers DeepseekV2TopkRouter + DeepseekV2MLP for ONLY active experts
                    _, topk_weights, topk_indices = router(h_norm)  # [seq, K]
                    # Sort last token's experts by descending weight for deterministic comparison
                    if record_trace:
                        last_w = topk_weights[-1].tolist()
                        last_i = topk_indices[-1].tolist()
                        order = sorted(range(len(last_i)), key=lambda idx: (-last_w[idx], last_i[idx]))
                        trace["step0_experts"][str(l)] = {
                            "ids": [int(last_i[idx]) for idx in order],
                            "weights": [float(last_w[idx]) for idx in order],
                        }

                    pfx = f"model.layers.{l}.mlp.switch_mlp"
                    h_flat = h_norm.reshape(-1, cfg.hidden_size)
                    routed_out = torch.zeros_like(h_flat)
                    # Evaluate ONLY the unique active experts for this step (never all 64!)
                    active_eids = sorted(set(topk_indices.reshape(-1).tolist()))
                    for eid in active_eids:
                        with torch.device("meta"):
                            exp_mlp = DeepseekV2MLP(cfg, intermediate_size=cfg.moe_intermediate_size)
                        exp_mlp.gate_proj = OnTheFlyQ4Linear(f"{pfx}.gate_proj", expert_idx=eid)
                        exp_mlp.up_proj = OnTheFlyQ4Linear(f"{pfx}.up_proj", expert_idx=eid)
                        exp_mlp.down_proj = OnTheFlyQ4Linear(f"{pfx}.down_proj", expert_idx=eid)
                        tok_mask = (topk_indices == eid)
                        tok_rows, k_cols = torch.where(tok_mask)
                        e_out = exp_mlp(h_flat[tok_rows])
                        w_sel = topk_weights[tok_rows, k_cols].unsqueeze(-1)
                        routed_out.index_add_(0, tok_rows, e_out * w_sel)
                        del exp_mlp, e_out
                    shared_out = shared_mlp(h_norm)
                    mlp_out = routed_out.reshape_as(h_norm) + shared_out

                hidden = residual + mlp_out
                if record_trace:
                    trace["layer_hidden"].append(hidden[0, -1].numpy().copy())
                check_mem_guard(f"hf_layer_{l}")

            h_final = final_norm(hidden[:, -1:, :])
            logits = lm_head(h_final)[0, 0]  # [vocab]
            if record_trace:
                trace["final_norm_hidden"] = h_final[0, 0].numpy().copy()
            return logits, trace

    t_pf0 = time.perf_counter()
    logits, trace0 = forward_step(prompt_tokens, pos_start=0, record_trace=True)
    prefill_sec = time.perf_counter() - t_pf0

    trace0["embed_hidden"].astype(np.float32).tofile(os.path.join(out_dir, "hf_embed_hidden.bin"))
    np.stack(trace0["layer_hidden"], axis=0).astype(np.float32).tofile(os.path.join(out_dir, "hf_layer_hidden.bin"))
    trace0["final_norm_hidden"].astype(np.float32).tofile(os.path.join(out_dir, "hf_final_norm_hidden.bin"))
    logits.numpy().astype(np.float32).tofile(os.path.join(out_dir, "hf_step0_logits.bin"))

    step0_argmax = int(torch.argmax(logits).item())
    gen_tokens = []
    step_experts = []
    all_logits_list = []
    t_dec0 = time.perf_counter()
    if max_new_tokens > 0:
        next_tok = step0_argmax
        gen_tokens.append(next_tok)
        step_experts.append(trace0["step0_experts"])
        all_logits_list.append(logits.numpy().astype(np.float32).copy())
        pos = len(prompt_tokens)
        for s in range(1, max_new_tokens):
            ts0 = time.perf_counter()
            logits, tr_s = forward_step([next_tok], pos_start=pos, record_trace=True)
            pos += 1
            next_tok = int(torch.argmax(logits).item())
            gen_tokens.append(next_tok)
            step_experts.append(tr_s["step0_experts"])
            all_logits_list.append(logits.numpy().astype(np.float32).copy())
            dt = time.perf_counter() - ts0
            if (s % 4) == 0 or (s + 1) == max_new_tokens:
                print(
                    f"[hf] decode step {s+1}/{max_new_tokens} tok={next_tok} dt={dt:.2f}s "
                    f"VmRSS={read_proc_kb('VmRSS:')/1024:.1f} MiB VmHWM={read_proc_kb('VmHWM:')/1024:.1f} MiB",
                    file=sys.stderr,
                )
        np.stack(all_logits_list, axis=0).astype(np.float32).tofile(os.path.join(out_dir, "hf_all_step_logits.bin"))
    decode_sec = time.perf_counter() - t_dec0

    res = {
        "repo_id": REPO_ID,
        "revision_sha": REVISION_SHA,
        "load_sec": load_sec,
        "prefill_sec": prefill_sec,
        "decode_sec": decode_sec,
        "vm_rss_kb": read_proc_kb("VmRSS:"),
        "vm_hwm_kb": read_proc_kb("VmHWM:"),
        "step0_argmax": step0_argmax,
        "generated_tokens": gen_tokens,
        "step0_experts": trace0["step0_experts"],
        "step_experts": step_experts,
    }
    with open(os.path.join(out_dir, "hf_result.json"), "w") as f:
        json.dump(res, f, indent=2)
    print(f"[hf] DONE prefill={prefill_sec:.2f}s decode={decode_sec:.2f}s peak_VmHWM={res['vm_hwm_kb']/1024:.1f} MiB", file=sys.stderr)


def rel_l2(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(b))
    if denom == 0.0:
        return float(np.linalg.norm(a - b))
    return float(np.linalg.norm(a - b) / denom)


def compare_outputs(out_dir: str, ckpt_dir: str) -> dict:
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(os.path.join(ckpt_dir, "tokenizer.json"))
    with open(os.path.join(out_dir, "cpp_result.json")) as f:
        cpp_res = json.load(f)
    with open(os.path.join(out_dir, "hf_result.json")) as f:
        hf_res = json.load(f)

    cpp_emb = np.fromfile(os.path.join(out_dir, "cpp_embed_hidden.bin"), dtype=np.float32)
    hf_emb = np.fromfile(os.path.join(out_dir, "hf_embed_hidden.bin"), dtype=np.float32)
    cpp_lh = np.fromfile(os.path.join(out_dir, "cpp_layer_hidden.bin"), dtype=np.float32).reshape(27, -1)
    hf_lh = np.fromfile(os.path.join(out_dir, "hf_layer_hidden.bin"), dtype=np.float32).reshape(27, -1)
    cpp_fn = np.fromfile(os.path.join(out_dir, "cpp_final_norm_hidden.bin"), dtype=np.float32)
    hf_fn = np.fromfile(os.path.join(out_dir, "hf_final_norm_hidden.bin"), dtype=np.float32)
    cpp_log = np.fromfile(os.path.join(out_dir, "cpp_step0_logits.bin"), dtype=np.float32)
    hf_log = np.fromfile(os.path.join(out_dir, "hf_step0_logits.bin"), dtype=np.float32)

    print("=== LAYER-BY-LAYER COMPARISON (Step 0) ===")
    print(f"  embed_tokens:  rel_l2={rel_l2(cpp_emb, hf_emb):.6e}  max_abs={float(np.max(np.abs(cpp_emb - hf_emb))):.6e}")
    layer_stats = []
    exact_layers = 0
    exact_ids = 0
    total_ids = 0
    mismatches = []
    for l in range(27):
        rl2 = rel_l2(cpp_lh[l], hf_lh[l])
        mabs = float(np.max(np.abs(cpp_lh[l] - hf_lh[l])))
        exp_str = "dense"
        if str(l) in hf_res["step0_experts"]:
            c_ids = cpp_res["step0_experts"][str(l)]["ids"]
            h_ids = hf_res["step0_experts"][str(l)]["ids"]
            total_ids += len(h_ids)
            matches = sum(1 for a, b in zip(c_ids, h_ids) if a == b)
            exact_ids += matches
            if c_ids == h_ids:
                exact_layers += 1
                exp_str = f"experts=EXACT {c_ids}"
            else:
                exp_str = f"experts=MISMATCH cpp={c_ids} hf={h_ids}"
                mismatches.append({"layer": l, "cpp": c_ids, "hf": h_ids})
        print(f"  layer {l:2d}: rel_l2={rl2:.6e}  max_abs={mabs:.6e}  {exp_str}")
        layer_stats.append({"layer": l, "rel_l2": rl2, "max_abs": mabs})

    print(f"  final_norm:    rel_l2={rel_l2(cpp_fn, hf_fn):.6e}  max_abs={float(np.max(np.abs(cpp_fn - hf_fn))):.6e}")

    log_rl2 = rel_l2(cpp_log, hf_log)
    log_mabs = float(np.max(np.abs(cpp_log - hf_log)))
    cpp_top5 = np.argsort(cpp_log)[-5:][::-1].tolist()
    hf_top5 = np.argsort(hf_log)[-5:][::-1].tolist()
    print("=== GATE 1: STEP-0 FULL-VOCAB LOGITS (102,400) ===")
    print(f"  rel_l2  = {log_rl2:.6e}  (gate <= 0.005 -> {'PASS' if log_rl2 <= 0.005 else 'FAIL'})")
    print(f"  max_abs = {log_mabs:.6e}")
    print(f"  cpp top-5: {[(i, round(float(cpp_log[i]), 5)) for i in cpp_top5]}")
    print(f"  hf  top-5: {[(i, round(float(hf_log[i]), 5)) for i in hf_top5]}")

    print("=== GATE 2: PER-LAYER TOP-K EXPERT SELECTION (26 MoE layers) ===")
    print(f"  exact layers: {exact_layers}/26  |  exact expert IDs: {exact_ids}/{total_ids}  ({'PASS' if exact_layers == 26 else 'FAIL'})")
    if mismatches:
        print(f"  mismatches: {mismatches}")

    step0_argmax_match = (int(cpp_res["step0_argmax"]) == int(hf_res["step0_argmax"]))
    print(f"  step0_argmax: cpp={cpp_res['step0_argmax']} hf={hf_res['step0_argmax']} ({'PASS' if step0_argmax_match else 'FAIL'})")

    cpp_gen = cpp_res["generated_tokens"]
    hf_gen = hf_res["generated_tokens"]
    tok_match = sum(1 for a, b in zip(cpp_gen, hf_gen) if a == b)

    per_step_metrics = []
    all_steps_exact_layers = 0
    all_steps_total_layers = 0
    all_steps_exact_ids = 0
    all_steps_total_ids = 0
    all_steps_mismatches = []

    cpp_all_p = os.path.join(out_dir, "cpp_all_step_logits.bin")
    hf_all_p = os.path.join(out_dir, "hf_all_step_logits.bin")
    if cpp_gen and hf_gen and os.path.exists(cpp_all_p) and os.path.exists(hf_all_p):
        n_steps = len(hf_gen)
        vocab = cpp_log.shape[0]
        cpp_all = np.fromfile(cpp_all_p, dtype=np.float32).reshape(n_steps, vocab)
        hf_all = np.fromfile(hf_all_p, dtype=np.float32).reshape(n_steps, vocab)
        cpp_se = cpp_res.get("step_experts", [])
        hf_se = hf_res.get("step_experts", [])
        print(f"=== GATE 3: PER-STEP DECODE PARITY ({n_steps} STEPS) ===")
        for s in range(n_steps):
            cl = cpp_all[s]
            hl = hf_all[s]
            s_rl2 = rel_l2(cl, hl)
            s_mabs = float(np.max(np.abs(cl - hl)))
            ct2 = np.argpartition(cl, -2)[-2:]
            ct2 = ct2[np.argsort(cl[ct2])[::-1]]
            ht2 = np.argpartition(hl, -2)[-2:]
            ht2 = ht2[np.argsort(hl[ht2])[::-1]]
            c_margin = float(cl[ct2[0]] - cl[ct2[1]])
            h_margin = float(hl[ht2[0]] - hl[ht2[1]])
            m_delta = abs(c_margin - h_margin)

            s_exp_layers = 0
            s_exp_total_l = 0
            s_exp_ids = 0
            s_exp_total_ids = 0
            if s < len(cpp_se) and s < len(hf_se):
                for l_str, h_obj in hf_se[s].items():
                    s_exp_total_l += 1
                    c_ids = cpp_se[s][l_str]["ids"]
                    h_ids = h_obj["ids"]
                    s_exp_total_ids += len(h_ids)
                    s_exp_ids += sum(1 for a, b in zip(c_ids, h_ids) if a == b)
                    if c_ids == h_ids:
                        s_exp_layers += 1
                    else:
                        all_steps_mismatches.append({"step": s, "layer": int(l_str), "cpp": c_ids, "hf": h_ids})
            all_steps_exact_layers += s_exp_layers
            all_steps_total_layers += s_exp_total_l
            all_steps_exact_ids += s_exp_ids
            all_steps_total_ids += s_exp_total_ids

            per_step_metrics.append({
                "step": s,
                "cpp_tok": int(ct2[0]),
                "hf_tok": int(ht2[0]),
                "tok_match": int(ct2[0]) == int(ht2[0]),
                "rel_l2": s_rl2,
                "max_abs": s_mabs,
                "cpp_top2_margin": c_margin,
                "hf_top2_margin": h_margin,
                "margin_delta": m_delta,
                "exact_moe_layers": s_exp_layers,
                "total_moe_layers": s_exp_total_l,
                "exact_expert_ids": s_exp_ids,
                "total_expert_ids": s_exp_total_ids,
            })
            print(
                f"  step {s:2d}: tok={int(ct2[0]):5d}/{int(ht2[0]):5d} rel_l2={s_rl2:.3e} max_abs={s_mabs:.3e} "
                f"margin={h_margin:.4f} (d={m_delta:.2e}) moe={s_exp_layers}/{s_exp_total_l} ({s_exp_ids}/{s_exp_total_ids})"
            )

        max_step_rl2 = max(m["rel_l2"] for m in per_step_metrics)
        mean_step_rl2 = sum(m["rel_l2"] for m in per_step_metrics) / len(per_step_metrics)
        worst_step_mabs = max(m["max_abs"] for m in per_step_metrics)
        min_margin = min(m["hf_top2_margin"] for m in per_step_metrics)
        max_margin_delta = max(m["margin_delta"] for m in per_step_metrics)
        print(f"  SUMMARY: tokens={tok_match}/{n_steps} | max_rel_l2={max_step_rl2:.3e} mean_rel_l2={mean_step_rl2:.3e} worst_max_abs={worst_step_mabs:.3e}")
        print(f"  SUMMARY: min_top2_margin={min_margin:.4f} max_margin_delta={max_margin_delta:.2e} | all-steps MoE={all_steps_exact_layers}/{all_steps_total_layers} layers ({all_steps_exact_ids}/{all_steps_total_ids} IDs)")
        print(f"  cpp decoded: {tok.decode(cpp_gen)!r}")
        print(f"  hf  decoded: {tok.decode(hf_gen)!r}")
    elif cpp_gen and hf_gen:
        print(f"=== GATE 3: GREEDY DECODE ({len(hf_gen)} TOKENS) ===")
        print(f"  exact token parity: {tok_match}/{len(hf_gen)}  ({'PASS' if tok_match == len(hf_gen) else 'FAIL'})")
        print(f"  cpp decoded: {tok.decode(cpp_gen)!r}")
        print(f"  hf  decoded: {tok.decode(hf_gen)!r}")

    print("=== MEMORY & TIMING ===")
    print(f"  C++ engine: load={cpp_res['load_sec']:.2f}s prefill={cpp_res['prefill_sec']:.2f}s decode={cpp_res['decode_sec']:.2f}s peak_VmHWM={cpp_res['vm_hwm_kb']/1024:.1f} MiB")
    print(f"  HF ref:     load={hf_res['load_sec']:.2f}s prefill={hf_res['prefill_sec']:.2f}s decode={hf_res['decode_sec']:.2f}s peak_VmHWM={hf_res['vm_hwm_kb']/1024:.1f} MiB")

    report = {
        "repo_id": REPO_ID,
        "revision_sha": REVISION_SHA,
        "step0_argmax_cpp": int(cpp_res["step0_argmax"]),
        "step0_argmax_hf": int(hf_res["step0_argmax"]),
        "step0_argmax_match": step0_argmax_match,
        "gate1_logits_rel_l2": log_rl2,
        "gate1_logits_max_abs": log_mabs,
        "gate1_pass": log_rl2 <= 0.005,
        "gate2_exact_layers": exact_layers,
        "gate2_exact_ids": exact_ids,
        "gate2_total_ids": total_ids,
        "gate2_mismatches": mismatches,
        "gate2_pass": exact_layers == 26,
        "gate3_matched_tokens": tok_match,
        "gate3_total_tokens": len(hf_gen),
        "gate3_pass": (len(hf_gen) > 0 and tok_match == len(hf_gen)),
        "all_steps_exact_moe_layers": all_steps_exact_layers,
        "all_steps_total_moe_layers": all_steps_total_layers,
        "all_steps_exact_expert_ids": all_steps_exact_ids,
        "all_steps_total_expert_ids": all_steps_total_ids,
        "all_steps_mismatches": all_steps_mismatches,
        "all_steps_max_rel_l2": max((m["rel_l2"] for m in per_step_metrics), default=log_rl2),
        "all_steps_mean_rel_l2": (sum(m["rel_l2"] for m in per_step_metrics) / len(per_step_metrics)) if per_step_metrics else log_rl2,
        "all_steps_worst_max_abs": max((m["max_abs"] for m in per_step_metrics), default=log_mabs),
        "all_steps_min_top2_margin": min((m["hf_top2_margin"] for m in per_step_metrics), default=None),
        "all_steps_max_margin_delta": max((m["margin_delta"] for m in per_step_metrics), default=None),
        "per_step_metrics": per_step_metrics,
        "cpp_peak_vmhwm_mib": cpp_res["vm_hwm_kb"] / 1024.0,
        "hf_peak_vmhwm_mib": hf_res["vm_hwm_kb"] / 1024.0,
        "cpp_timing": {"load": cpp_res["load_sec"], "prefill": cpp_res["prefill_sec"], "decode": cpp_res["decode_sec"]},
        "hf_timing": {"load": hf_res["load_sec"], "prefill": hf_res["prefill_sec"], "decode": hf_res["decode_sec"]},
        "cpp_decoded": tok.decode(cpp_gen) if cpp_gen else "",
        "hf_decoded": tok.decode(hf_gen) if hf_gen else "",
    }
    with open(os.path.join(out_dir, "parity_report.json"), "w") as f:
        json.dump(report, f, indent=2)
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=DEFAULT_CKPT)
    ap.add_argument("--out-dir", default="/tmp/dsv2_lite_parity")
    ap.add_argument("--prompt", default=DEFAULT_PROMPT)
    ap.add_argument("--max-new-tokens", type=int, default=0)
    ap.add_argument("--cpp-bin", default="/tmp/deepseek_v2_lite_cpp_runner")
    ap.add_argument("--mode", choices=["all", "hf-only", "compare-only"], default="all")
    ap.add_argument("--tokens", default="")
    ap.add_argument("--chat-template", action="store_true", help="Format --prompt via AutoTokenizer.apply_chat_template(..., add_generation_prompt=True)")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    if args.tokens:
        prompt_tokens = [int(x) for x in args.tokens.split(",") if x.strip()]
    elif args.chat_template:
        from transformers import AutoTokenizer
        atok = AutoTokenizer.from_pretrained(args.checkpoint)
        enc = atok.apply_chat_template(
            [{"role": "user", "content": args.prompt}],
            tokenize=True,
            add_generation_prompt=True,
        )
        prompt_tokens = [int(x) for x in (enc["input_ids"] if hasattr(enc, "__getitem__") and not isinstance(enc, list) else enc)]
    else:
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(os.path.join(args.checkpoint, "tokenizer.json"))
        prompt_tokens = tok.encode(args.prompt).ids
    print(f"Pinned checkpoint: {REPO_ID} @ {REVISION_SHA}", file=sys.stderr)
    print(f"Prompt ({len(prompt_tokens)} tokens): {prompt_tokens}", file=sys.stderr)

    if args.mode == "hf-only":
        run_hf_reference(args.checkpoint, args.out_dir, prompt_tokens, args.max_new_tokens)
        return
    if args.mode == "compare-only":
        compare_outputs(args.out_dir, args.checkpoint)
        return

    # Sequential execution (Guardrail #2): NEVER run C++ and HF simultaneously!
    tok_csv = ",".join(str(x) for x in prompt_tokens)
    max_seq = len(prompt_tokens) + args.max_new_tokens + 16
    print("=== [1/2] Running C++ engine subprocess ===", file=sys.stderr)
    subprocess.run(
        [
            args.cpp_bin,
            "--checkpoint", args.checkpoint,
            "--out-dir", args.out_dir,
            "--tokens", tok_csv,
            "--max-new-tokens", str(args.max_new_tokens),
            "--max-seq", str(max_seq),
        ],
        check=True,
    )
    print("=== [2/2] Running independent HF transformers reference subprocess ===", file=sys.stderr)
    subprocess.run(
        [
            sys.executable,
            __file__,
            "--mode", "hf-only",
            "--checkpoint", args.checkpoint,
            "--out-dir", args.out_dir,
            "--tokens", tok_csv,
            "--max-new-tokens", str(args.max_new_tokens),
        ],
        check=True,
    )
    compare_outputs(args.out_dir, args.checkpoint)



if __name__ == "__main__":
    main()
