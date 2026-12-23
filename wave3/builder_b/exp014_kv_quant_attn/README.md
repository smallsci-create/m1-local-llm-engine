# EXP-014 — Quantized 4K decode KV cache + fused split-K FlashDecoding attention

| Field | Value |
|---|---|
| EXP_ID | `EXP-014` |
| Family | `data-movement` |
| Builder | `B` (Structural) |
| Bottleneck | `decode` |
| Pre-registered | yes (`/workspace/queue.tsv` row EXP-014) |
| Hypothesis | Quantize the KV cache of Qwen3-8B-4bit to 8-bit or 4-bit (mlx-lm kv_bits / QServe KV4 / KIVI-style) so the 4K KV read (~0.604 GB FP16, ~12% of bytes/token) shrinks to ~0.32 GB (Q8) or ~0.17 GB (Q4) |
| Predicted | +0.6 tok/s decode for Q8 KV, +1.0 tok/s for Q4 KV (modeled 11.2 / 11.5 vs 10.6 tok/s) |
| Kill criteria | kill if < +0.3 tok/s decode at 4K, or if quantized-KV dequant overhead makes it slower than FP16 KV, or top-1 agreement < 92% |
| Budget | 45min build / 10min run |
| source_ref | https://github.com/ml-explore/mlx-examples/pull/1075 ; https://arxiv.org/abs/2402.02750 ; https://arxiv.org/abs/2405.04532 |
| Hardware | Apple M1 8-core GPU, 32 KB threadgroup memory, SIMD width 32, 68.25 GB/s spec (~55 GB/s sustained planning value) |
| Pins | mlx==0.33.0, mlx-lm==0.32.2, mlx-community/Qwen3-8B-4bit @ 545dc4251c05440727734bcd94334791f6ab0192, mlx-community/DeepSeek-V2-Lite-Chat-4bit-mlx @ a33a8ad64477b9ca7a65b6dc1d8c06c997f87216 |
| M1 timings | **PENDING_M1** (nothing in this folder was run on an M1) |
| Gate lines | none written (Referee only); `queue.tsv` and `experiments.tsv` untouched |

## Files

| File | Purpose |
|---|---|
| `kv_quant_attn.py` | NumPy reference: exact bytes math, Q8/Q4 per-group affine quantize/dequantize with the Metal packed layout, `flash_decode_quant_attn_ref` (split-K online-softmax decode attention, GQA, D=128 and qk=192/v=128), top-1 agreement evaluator |
| `fused_kv_quant_decode.metal` | MSL: `fused_kv_q8_decode_splitk`, `fused_kv_q4_decode_splitk`, `flash_decode_reduce` |
| `_msl_syntax_check.h` | Stub MSL declarations so host clang can `-fsyntax-only` the shader on Linux |
| `bench_m1.py` | macOS runner: `--mode micro` (custom kernels vs FP16 SDPA / mlx-lm quantized SDPA), `--mode e2e` (mlx-lm decode, kv_bits None/8/4, group 32/64); `--dry-run` / non-Darwin prints header + bytes table + `PENDING_M1` |
| `test_kv_quant_attn.py` | CPU correctness suite |
| `dry_run_output.txt` | Captured `python3 bench_m1.py --dry-run` output |

## Packed layout (Python reference == Metal kernel)

- Groups of 32 consecutive elements along `head_dim` (same axis as `mx.quantize` / mlx-lm `QuantizedKVCache`).
- Q8: `uint8` codes, element d -> byte d.
- Q4: `uint8` packed pairs, element 2j -> low nibble (`byte & 0x0F`), element 2j+1 -> high nibble (`byte >> 4`).
- Per group: FP16 `scale` + FP16 `bias`; `dequant = code * scale + bias` (affine, asymmetric; a symmetric Q8_0/Q4_0 is the special case with a fixed midpoint bias).
- The kernels dequantize K and V in registers from the packed buffers; no FP16 KV is written to DRAM.

## Exact KV bytes (all layers, batch 1)

"affine" = FP16 scale + FP16 bias per group (4 B/group; what mlx-lm and these kernels store).
"scale-only" = FP16 scale only (2 B/group; symmetric block-quant style). The pre-registration's
~0.321 GB / ~0.170 GB match the **scale-only** column; the affine layout that mlx-lm actually uses is larger.

| Model / cache | ctx | FP16 | Q8 affine | Q8 scale-only | Q4 affine | Q4 scale-only | FP16/Q8 affine | FP16/Q4 affine |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen3-8B-4bit (36 L, 8 KV heads, D=128) | 1024 | 150,994,944 | 84,934,656 | 80,216,064 | 47,185,920 | 42,467,328 | 1.778 | 3.200 |
| Qwen3-8B-4bit | 4096 | 603,979,776 | 339,738,624 | 320,864,256 | 188,743,680 | 169,869,312 | 1.778 | 3.200 |
| DeepSeek-V2-Lite, decompressed per-head KV as cached by mlx-lm 0.32.2 (27 L, 16 heads, K 192 + V 128) | 1024 | 283,115,520 | 159,252,480 | 150,405,120 | 88,473,600 | 79,626,240 | 1.778 | 3.200 |
| DeepSeek-V2-Lite, decompressed | 4096 | 1,132,462,080 | 637,009,920 | 601,620,480 | 353,894,400 | 318,504,960 | 1.778 | 3.200 |
| DeepSeek-V2-Lite, MLA latent (512 + 64; hypothetical, not what mlx-lm stores) | 1024 | 31,850,496 | 17,915,904 | 16,920,576 | 9,953,280 | 8,957,952 | 1.778 | 3.200 |
| DeepSeek-V2-Lite, MLA latent | 4096 | 127,401,984 | 71,663,616 | 67,682,304 | 39,813,120 | 35,831,808 | 1.778 | 3.200 |

Per cached token: Qwen3-8B FP16 147,456 B, Q8 affine 82,944 B, Q4 affine 46,080 B.
DeepSeek-V2-Lite decompressed FP16 276,480 B/token; MLA latent FP16 31,104 B/token.

Formulas (Qwen3): FP16 = 36*2*8*ctx*128*2; Q8 affine = 36*2*8*ctx*(128*1 + 4*4);
Q4 affine = 36*2*8*ctx*(128/2 + 4*4).

### Modeled bandwidth ceilings (NOT measurements)

ceiling = 55 GB/s / (active weight bytes + KV bytes). Active weights: Qwen3 4.585 GB (implied by the
queue's 10.6 tok/s modeled baseline minus 0.604 GB KV); DeepSeek 1.35 GB (task estimate).

| Model | ctx | FP16 tok/s | Q8 tok/s | Q4 tok/s | Q8 delta | Q4 delta |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3-8B-4bit | 4096 | 10.60 | 11.17 | 11.52 | +0.57 | +0.92 |
| DeepSeek-V2-Lite decompressed | 1024 | 33.68 | 36.44 | 38.23 | +2.76 | +4.56 |
| DeepSeek-V2-Lite decompressed | 4096 | 22.16 | 27.68 | 32.28 | +5.52 | +10.12 |
| DeepSeek-V2-Lite MLA latent | 4096 | 37.23 | 38.69 | 39.57 | +1.46 | +2.35 |

These ceilings ignore dequant ALU cost, extra kernel launches and non-attention overhead.
**Measured M1 decode tok/s: PENDING_M1** for every row.

## Findings from the CPU checks (read before the M1 run)

1. **Byte savings are smaller than the hypothesis states for the affine layout.** With FP16 scale+bias
   per 32-group, Q8 cuts 4K KV by 1.78x (0.604 -> 0.340 GB) and Q4 by 3.20x (0.604 -> 0.189 GB), not ~2x / ~3.6x.
2. **mlx-lm 0.32.2 default does not quantize at 4K.** `generate_step` quantizes only when
   `cache.offset >= quantized_kv_start`, and `DEFAULT_QUANTIZED_KV_START = 5000`. `bench_m1.py` passes
   `quantized_kv_start=0`; a run that forgets it measures the FP16 baseline twice.
3. **DeepSeek-V2-Lite in mlx-lm 0.32.2 caches decompressed per-head KV** (K 192 + V 128, 16 heads),
   not the 576-element MLA latent, so its 4K FP16 KV is 1.132 GB, ~1.9x the Qwen3 KV.
4. **Q4 accuracy risk on the synthetic proxy.** Cosine vs FP16 KV at 4K on Gaussian KV: Q8 >= 0.99998,
   Q4 >= 0.9967 (bounds > 0.999 / > 0.99 met). With 8x key-channel outliers, Q4 cosine drops to 0.974
   (Qwen3) / 0.986 (DeepSeek). Synthetic-projection top-1 agreement at 4K (64 steps):
   Q8 0.938 (Qwen3) / 0.969 (DeepSeek) with outliers, 0.984 / 1.000 Gaussian;
   Q4 0.672 / 0.734 with outliers, 0.844 / 0.875 Gaussian — **below the 92% floor on the proxy**.
   The proxy uses random projections and synthetic KV, so it is not the verdict; the real-model greedy
   token agreement from `bench_m1.py --mode e2e` decides. Q4 is the configuration most at risk on quality.

## Reproduction

Linux CPU verification (this box):

```bash
cd /workspace/wave3/builder_b/exp014_kv_quant_attn && \
python3 -m py_compile kv_quant_attn.py bench_m1.py test_kv_quant_attn.py && \
python3 test_kv_quant_attn.py && \
python3 bench_m1.py --dry-run && \
clang++ -std=c++17 -fsyntax-only -Wall -Wextra -Wno-unknown-attributes \
  -DEXP014_MSL_SYNTAX_CHECK -include _msl_syntax_check.h -x c++ fused_kv_quant_decode.metal && \
echo METAL_SYNTAX_OK
```

macOS Apple M1 (pinned environment, protocol.md procedure):

```bash
python3 -m pip install "mlx==0.33.0" "mlx-lm==0.32.2" numpy && \
cd /path/to/exp014_kv_quant_attn && \
python3 bench_m1.py --mode micro 2>&1 | tee exp014_micro_m1.log && \
python3 bench_m1.py --mode e2e --suite all 2>&1 | tee exp014_e2e_m1.log
```

End-to-end protocol: exact-length prompt (1024 or 4096 tokens), greedy (`temp=0.0`), 128 generated
tokens, 1 warm-up (32 tokens) + 3 timed runs, decode tok/s = (generation_tokens - 1) / (t_end - t_first).
Each line reports `delta_vs_fp16kv` and `greedy_token_match_vs_fp16kv` (real-model top-1 check).
Apply protocol.md section 8 confounder controls (AC power, Low Power Mode off, thermal Nominal).

## Verification status

- `py_compile`: all three Python files pass.
- `test_kv_quant_attn.py`: see test output; CPU only.
- `fused_kv_quant_decode.metal`: host clang 19 `-fsyntax-only` against stub headers only. Not compiled
  with the macOS Metal compiler; the `mx.fast.metal_kernel` path in `bench_m1.py` is untested without MLX.
- No M1 measurement exists: **PENDING_M1**.
