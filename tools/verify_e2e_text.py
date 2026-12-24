#!/usr/bin/env python3
"""
End-to-end real-weight text generation & independent NumPy FP32 reference check
for /workspace/engine/model_runner on MLX Q4_G64 .safetensors checkpoints.
"""

import argparse
import json
import math
import os
import re
import struct
import subprocess
import sys
import tempfile
import unicodedata
from pathlib import Path
import numpy as np


# ---------------------------------------------------------------------------
# Pure-Python GPT-2 / Qwen2 ByteLevel BPE Tokenizer (reads tokenizer.json)
# ---------------------------------------------------------------------------
def bytes_to_unicode():
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


class Qwen2BPETokenizer:
    def __init__(self, tokenizer_json_path: str):
        with open(tokenizer_json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.vocab = data["model"]["vocab"]
        self.id_to_tok = {idx: tok for tok, idx in self.vocab.items()}
        for item in data.get("added_tokens", []):
            self.vocab[item["content"]] = item["id"]
            self.id_to_tok[item["id"]] = item["content"]
        merges = data["model"]["merges"]
        self.bpe_ranks = {}
        for rank, m in enumerate(merges):
            if isinstance(m, str):
                a, b = m.split(" ")
            else:
                a, b = m[0], m[1]
            self.bpe_ranks[(a, b)] = rank
        self.byte_encoder = bytes_to_unicode()
        self.byte_decoder = {v: k for k, v in self.byte_encoder.items()}
        self.cache = {}
        # Qwen2 pre-tokenizer regex (ASCII-safe equivalent for standard English text)
        self.pat = re.compile(
            r"""(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^
A-Za-z0-9]?[A-Za-z]+|[0-9]| ?[^sA-Za-z0-9]+[
]*|s*[
]+|s+(?!S)|s+"""
        )

    def _bpe(self, token: str):
        if token in self.cache:
            return self.cache[token]
        word = tuple(token)
        if len(word) <= 1:
            return word
        while True:
            pairs = {(word[i], word[i + 1]) for i in range(len(word) - 1)}
            bigram = min(pairs, key=lambda p: self.bpe_ranks.get(p, float("inf")))
            if bigram not in self.bpe_ranks:
                break
            first, second = bigram
            new_word = []
            i = 0
            while i < len(word):
                if i < len(word) - 1 and word[i] == first and word[i + 1] == second:
                    new_word.append(first + second)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            word = tuple(new_word)
            if len(word) == 1:
                break
        self.cache[token] = word
        return word

    def encode(self, text: str):
        text = unicodedata.normalize("NFC", text)
        ids = []
        for chunk in self.pat.findall(text):
            enc = "".join(self.byte_encoder[b] for b in chunk.encode("utf-8"))
            for piece in self._bpe(enc):
                ids.append(self.vocab[piece])
        return ids

    def decode(self, ids):
        toks = [self.id_to_tok.get(int(i), "") for i in ids]
        raw_bytes = bytearray()
        for t in toks:
            if t.startswith("<|") and t.endswith("|>"):
                raw_bytes.extend(t.encode("utf-8"))
            else:
                for ch in t:
                    if ch in self.byte_decoder:
                        raw_bytes.append(self.byte_decoder[ch])
                    else:
                        raw_bytes.extend(ch.encode("utf-8"))
        return raw_bytes.decode("utf-8", errors="replace")


# ---------------------------------------------------------------------------
# Independent NumPy FP32 Reference Forward Pass directly on model.safetensors
# ---------------------------------------------------------------------------
class SafetensorsNumpyReader:
    def __init__(self, path: str):
        self.path = path
        with open(path, "rb") as f:
            hdr_len = struct.unpack("<Q", f.read(8))[0]
            self.header = json.loads(f.read(hdr_len))
            self.data_offset = 8 + hdr_len

    def has(self, name: str) -> bool:
        return name in self.header

    def read(self, name: str) -> np.ndarray:
        info = self.header[name]
        dt_map = {"F16": np.float16, "F32": np.float32, "U32": np.uint32, "U8": np.uint8}
        dtype = dt_map[info["dtype"]]
        start, end = info["data_offsets"]
        with open(self.path, "rb") as f:
            f.seek(self.data_offset + start)
            buf = f.read(end - start)
        return np.frombuffer(buf, dtype=dtype).reshape(info["shape"]).copy()

    def dequant_mlx_q4_g64(self, prefix: str) -> np.ndarray:
        w_u32 = self.read(prefix + ".weight")  # [N, K/8] uint32
        scales = self.read(prefix + ".scales").astype(np.float32)  # [N, K/64]
        biases = self.read(prefix + ".biases").astype(np.float32)  # [N, K/64]
        N, kw = w_u32.shape
        K = kw * 8
        # Unpack 8 nibbles per uint32 in little-endian bit order
        shifts = np.arange(0, 32, 4, dtype=np.uint32)
        q = ((w_u32[:, :, None] >> shifts[None, None, :]) & np.uint32(0xF)).reshape(N, K).astype(np.float32)
        q_grp = q.reshape(N, K // 64, 64)
        w = q_grp * scales[:, :, None] + biases[:, :, None]
        return w.reshape(N, K)


def rmsnorm_fp32(x: np.ndarray, weight: np.ndarray, eps: float) -> np.ndarray:
    rms = np.sqrt(np.mean(x * x, dtype=np.float32) + eps)
    return (x / rms) * weight


def apply_rope_fp32(x: np.ndarray, pos: int, theta: float) -> np.ndarray:
    # x: [n_heads, head_dim]
    hd = x.shape[-1]
    half = hd // 2
    freqs = 1.0 / (theta ** (np.arange(0, half, dtype=np.float32) * 2.0 / hd))
    ang = pos * freqs
    c = np.cos(ang)
    s = np.sin(ang)
    x0 = x[:, :half]
    x1 = x[:, half:]
    out = np.empty_like(x)
    out[:, :half] = x0 * c - x1 * s
    out[:, half:] = x0 * s + x1 * c
    return out


def numpy_reference_logits(ckpt_dir: str, prompt_ids):
    with open(os.path.join(ckpt_dir, "config.json"), "r") as f:
        cfg = json.load(f)
    reader = SafetensorsNumpyReader(os.path.join(ckpt_dir, "model.safetensors"))
    n_layers = cfg["num_hidden_layers"]
    n_heads = cfg["num_attention_heads"]
    n_kv = cfg["num_key_value_heads"]
    hd = cfg["hidden_size"] // n_heads
    eps = float(cfg["rms_norm_eps"])
    theta = float(cfg["rope_theta"])
    gqa = n_heads // n_kv

    # Dequantize only prompt rows of embed_tokens
    emb_w = reader.read("model.embed_tokens.weight")
    emb_s = reader.read("model.embed_tokens.scales").astype(np.float32)
    emb_b = reader.read("model.embed_tokens.biases").astype(np.float32)
    shifts = np.arange(0, 32, 4, dtype=np.uint32)

    T = len(prompt_ids)
    H = np.empty((T, cfg["hidden_size"]), dtype=np.float32)
    for t, tid in enumerate(prompt_ids):
        row_u32 = emb_w[tid]
        q = ((row_u32[:, None] >> shifts[None, :]) & np.uint32(0xF)).reshape(-1, 64).astype(np.float32)
        H[t] = (q * emb_s[tid, :, None] + emb_b[tid, :, None]).reshape(-1)

    # Layer-by-layer forward over all T prompt positions
    for l in range(n_layers):
        pfx = f"model.layers.{l}."
        ln_in = reader.read(pfx + "input_layernorm.weight").astype(np.float32)
        ln_post = reader.read(pfx + "post_attention_layernorm.weight").astype(np.float32)
        Wq = reader.dequant_mlx_q4_g64(pfx + "self_attn.q_proj")
        Wk = reader.dequant_mlx_q4_g64(pfx + "self_attn.k_proj")
        Wv = reader.dequant_mlx_q4_g64(pfx + "self_attn.v_proj")
        Wo = reader.dequant_mlx_q4_g64(pfx + "self_attn.o_proj")
        bq = reader.read(pfx + "self_attn.q_proj.bias").astype(np.float32) if reader.has(pfx + "self_attn.q_proj.bias") else 0.0
        bk = reader.read(pfx + "self_attn.k_proj.bias").astype(np.float32) if reader.has(pfx + "self_attn.k_proj.bias") else 0.0
        bv = reader.read(pfx + "self_attn.v_proj.bias").astype(np.float32) if reader.has(pfx + "self_attn.v_proj.bias") else 0.0
        Wg = reader.dequant_mlx_q4_g64(pfx + "mlp.gate_proj")
        Wu = reader.dequant_mlx_q4_g64(pfx + "mlp.up_proj")
        Wd = reader.dequant_mlx_q4_g64(pfx + "mlp.down_proj")

        K_cache = np.empty((T, n_kv, hd), dtype=np.float32)
        V_cache = np.empty((T, n_kv, hd), dtype=np.float32)
        H_next = np.empty_like(H)
        scale = 1.0 / math.sqrt(hd)

        for t in range(T):
            xn = rmsnorm_fp32(H[t], ln_in, eps)
            q = (Wq @ xn + bq).reshape(n_heads, hd)
            k = (Wk @ xn + bk).reshape(n_kv, hd)
            v = (Wv @ xn + bv).reshape(n_kv, hd)
            q = apply_rope_fp32(q, t, theta)
            k = apply_rope_fp32(k, t, theta)
            K_cache[t] = k
            V_cache[t] = v

            ctx = np.empty((n_heads, hd), dtype=np.float32)
            for hh in range(n_heads):
                kh = hh // gqa
                scores = (K_cache[: t + 1, kh, :] @ q[hh]) * scale
                scores = scores - np.max(scores)
                probs = np.exp(scores)
                probs /= np.sum(probs)
                ctx[hh] = probs @ V_cache[: t + 1, kh, :]
            attn_out = Wo @ ctx.reshape(-1)
            h_mid = H[t] + attn_out
            xn2 = rmsnorm_fp32(h_mid, ln_post, eps)
            g = Wg @ xn2
            u = Wu @ xn2
            silu_g = g / (1.0 + np.exp(-g))
            mlp_out = Wd @ (silu_g * u)
            H_next[t] = h_mid + mlp_out
        H = H_next

    final_ln = reader.read("model.norm.weight").astype(np.float32)
    h_last = rmsnorm_fp32(H[-1], final_ln, eps)
    # Tied lm_head = embed_tokens
    W_lm = reader.dequant_mlx_q4_g64("model.embed_tokens")
    logits = W_lm @ h_last
    return logits


def run_cpp_engine(runner_bin: str, ckpt_dir: str, prompt_ids, max_new_tokens: int, kv_fmt: str, dump_logits_path: str = ""):
    cmd = [
        runner_bin,
        "--e2e-dir", ckpt_dir,
        "--prompt-ids", ",".join(str(x) for x in prompt_ids),
        "--max-new-tokens", str(max_new_tokens),
        "--kv-fmt", kv_fmt,
    ]
    if dump_logits_path:
        cmd += ["--dump-logits", dump_logits_path]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    gen_ids = []
    m1_line = ""
    for line in proc.stdout.splitlines():
        s = line.strip()
        if s.startswith("GEN_IDS="):
            gen_ids = [int(x) for x in s.split("=", 1)[1].split(",") if x]
        elif s.startswith("M1_E2E|"):
            m1_line = s
    return gen_ids, m1_line, proc.stdout


def compare_logits(ref_logits: np.ndarray, eng_logits: np.ndarray, tok: Qwen2BPETokenizer, label: str):
    diff = eng_logits - ref_logits
    max_abs = float(np.max(np.abs(diff)))
    rel_l2 = float(np.linalg.norm(diff) / np.linalg.norm(ref_logits))
    cos_sim = float(np.dot(ref_logits, eng_logits) / (np.linalg.norm(ref_logits) * np.linalg.norm(eng_logits)))
    ref_top5 = np.argsort(ref_logits)[::-1][:5].tolist()
    eng_top5 = np.argsort(eng_logits)[::-1][:5].tolist()
    print(f"\n--- Reference Logits Parity ({label}, CPU_VERIFIED) ---")
    print(f"  max_abs  = {max_abs:.6e}")
    print(f"  rel_l2   = {rel_l2:.6e}")
    print(f"  cos_sim  = {cos_sim:.8f}")
    print(f"  top1_match = {ref_top5[0] == eng_top5[0]} (ref={ref_top5[0]} {repr(tok.decode([ref_top5[0]]))}, eng={eng_top5[0]} {repr(tok.decode([eng_top5[0]]))})")
    print(f"  top5_ref   = {[(i, round(float(ref_logits[i]), 4), tok.decode([i])) for i in ref_top5]}")
    print(f"  top5_eng   = {[(i, round(float(eng_logits[i]), 4), tok.decode([i])) for i in eng_top5]}")
    print(f"  top5_exact = {ref_top5 == eng_top5}")
    return {
        "max_abs": max_abs,
        "rel_l2": rel_l2,
        "cos_sim": cos_sim,
        "top1_match": ref_top5[0] == eng_top5[0],
        "top5_exact": ref_top5 == eng_top5,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", default="/workspace/checkpoints/Qwen2.5-0.5B-Instruct-4bit")
    ap.add_argument("--runner", default="/workspace/engine/model_runner")
    ap.add_argument("--max-new-tokens", type=int, default=24)
    args = ap.parse_args()

    tok = Qwen2BPETokenizer(os.path.join(args.ckpt_dir, "tokenizer.json"))
    prompts = [
        "The capital of France is",
        "Explain in one sentence what a prime number is:",
    ]

    with tempfile.TemporaryDirectory() as tmpd:
        p1_ids = tok.encode(prompts[0])
        p2_ids = tok.encode(prompts[1])

        # Prompt 1: native Q8_G32 KV cache + logits dump
        logits_q8_path = os.path.join(tmpd, "logits_q8.bin")
        gen1_q8, m1_p1_q8, _ = run_cpp_engine(args.runner, args.ckpt_dir, p1_ids, args.max_new_tokens, "q8", logits_q8_path)
        text1_q8 = tok.decode(gen1_q8)
        print(f"[Prompt 1 | kv=Q8_G32] {prompts[0]!r}")
        print(f"  prompt_ids ({len(p1_ids)}): {p1_ids}")
        print(f"  gen_ids    ({len(gen1_q8)}): {gen1_q8}")
        print(f"  decoded    : {text1_q8!r}")
        print(f"  metrics    : {m1_p1_q8}")

        # Prompt 1: FP32 KV cache for exact apples-to-apples parity
        logits_fp32_path = os.path.join(tmpd, "logits_fp32.bin")
        gen1_fp32, m1_p1_fp32, _ = run_cpp_engine(args.runner, args.ckpt_dir, p1_ids, 1, "fp32", logits_fp32_path)

        # Prompt 2: native Q8_G32 KV cache
        gen2_q8, m1_p2_q8, _ = run_cpp_engine(args.runner, args.ckpt_dir, p2_ids, args.max_new_tokens, "q8")
        text2_q8 = tok.decode(gen2_q8)
        print(f"\n[Prompt 2 | kv=Q8_G32] {prompts[1]!r}")
        print(f"  prompt_ids ({len(p2_ids)}): {p2_ids}")
        print(f"  gen_ids    ({len(gen2_q8)}): {gen2_q8}")
        print(f"  decoded    : {text2_q8!r}")
        print(f"  metrics    : {m1_p2_q8}")

        # Independent NumPy FP32 reference forward on Prompt 1
        print("\nRunning independent NumPy FP32 reference forward on Prompt 1...")
        ref_logits = numpy_reference_logits(args.ckpt_dir, p1_ids)
        eng_q8_logits = np.fromfile(logits_q8_path, dtype=np.float32)
        eng_fp32_logits = np.fromfile(logits_fp32_path, dtype=np.float32)

        res_q8 = compare_logits(ref_logits, eng_q8_logits, tok, "C++ Engine Q8_G32 KV vs NumPy FP32 Ref")
        res_fp32 = compare_logits(ref_logits, eng_fp32_logits, tok, "C++ Engine FP32 KV vs NumPy FP32 Ref")

        if not (res_fp32["top1_match"] and res_fp32["top5_exact"] and res_fp32["rel_l2"] < 5e-3 and res_q8["top1_match"] and res_q8["cos_sim"] >= 0.99):
            print("\n[FAIL] Reference parity check did not meet thresholds!", file=sys.stderr)
            sys.exit(1)
        print("\n[PASS] End-to-end real-weight generation and NumPy FP32 reference parity VERIFIED (CPU_VERIFIED).")


if __name__ == "__main__":
    main()
