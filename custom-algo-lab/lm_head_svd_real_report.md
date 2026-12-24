# Real-Weight `#10a` LM-Head SVD Energy Gate: Report

**Author:** Algorithm Chief (AL-0) executor
**Date:** Wednesday, Dec 23, 2026, about 9:25 PM ET (America/Detroit)
**Scope:** Owner-directed post-freeze deliverable 1 (via Pip). General algorithm discovery stays frozen. No file under `/workspace/engine/`, `/workspace/custom-algo-lab/heldout/` or `portfolio.md` was modified.
**Labels:** Every SVD number below is `CPU_VERIFIED` (exact linear algebra on the real checkpoint tensors, computed on this Linux box). The SVD energy ratio does not depend on the chip, so running it on an M1 would give the same value. No timing is claimed anywhere in this report.

---

## 0. Verdict

| Gate | Result |
|---|---|
| **`#10a` (`r=256` Q4 SVD coarse LM head), hard gate: top-256 singular-value energy `>= 85%`** | **KILL on every real LM head measured (5 of 5 tensors). Ship `#10b` (EXP-010 ternary coarse + Q4 top-2048 Stage-2).** |
| Best real top-256 energy | `0.501643` (Qwen2.5-0.5B-Instruct-4bit, tied head), which is 34.8 points short of `0.85` |
| Primary target (AL-4 hard M1 gate: real DeepSeek-V2-Lite `lm_head.weight`) | `0.320927` (MLX 4-bit) / `0.322525` (original BF16) |
| Dense ruler (Qwen3-8B-4bit `lm_head.weight`) | `0.189271` |

The kill is decisive, not marginal. On every tensor, `r=256` captures only `1.5x` to `3.0x` the energy a flat spectrum would put in 256 of `H` directions (`256/H`), and the rank needed for 85% is `0.71H` to `0.74H`. No real head here has the power-law spectrum that `#10a` needs (AL-4: `#10a` reached 100% top-1 only when `r=256` held `>= 90%` energy, and collapsed to 24.2% top-1 on flat spectra).

---

## 1. Method

### 1.1 Gate definition
From `heldout_report.md` §3.2 and `portfolio.md` row `10a`: `E(256) = sum_{i<=256} sigma_i^2 / sum_i sigma_i^2` of the real `lm_head.weight` (or `model.embed_tokens.weight` when the head is tied). `E >= 0.85` means PASS (still subject to real M4 dPPL); `E < 0.85` means KILL `#10a` and ship `#10b`.

### 1.2 Tool
`/workspace/tools/lm_head_svd_gate.py` (sha256 `39dda1f099eae70bb6717e3cfb966a111eccf1b034b9b155df7f436ebbd275f8`) reads safetensors directly with pure NumPy. It already handles tied heads: when no `lm_head.weight` exists it falls back to `model.embed_tokens.weight`, and it dequantizes MLX affine 4-bit as `code * scale + bias` per group of 64. Both local checkpoints are tied (`tie_word_embeddings: true`), use MLX affine Q4_G64, and were decoded by the script without changes.

Commands run:
```bash
cd /workspace
python3 tools/lm_head_svd_gate.py checkpoints/Qwen2.5-0.5B-Instruct-4bit
python3 tools/lm_head_svd_gate.py checkpoints/Qwen3-0.6B-4bit
```
Output lines:
```
SVD_GATE_10a|label=CPU_VERIFIED|status=FALLBACK_TO_10B|tensor=model.embed_tokens.weight|source=embed_tokens (tied)|shape=[151936, 896]|quantized=True|mode=affine|r=256|energy_ratio=0.501643|gate>=0.85
SVD_GATE_10a|label=CPU_VERIFIED|status=FALLBACK_TO_10B|tensor=model.embed_tokens.weight|source=embed_tokens (tied)|shape=[151936, 1024]|quantized=True|mode=affine|r=256|energy_ratio=0.442171|gate>=0.85
```

### 1.3 Full spectrum (all ranks, `r_85`, `r_90`, effective ranks)
A second read-only script imported the gate script's own `get_head` / `dequantize_mlx` / `load_tensor` functions, so the dequantization is identical. It then formed the smaller Gram matrix `G = W^T W` (`[H, H]`, `H <= 4096`) in **float64** and took `numpy.linalg.eigvalsh(G)`. The eigenvalues of `W^T W` are exactly `sigma_i^2`, so the cumulative energy ratios are exact up to float64 rounding. As a check, `trace(G)` matched `||W||_F^2` to a relative `<= 1.95e-16` on all five tensors. The gate script builds its Gram matrix in float32 and then casts it; its `r=256` ratios agree with the float64 values to within `2.5e-7` absolute.

Definitions used:
- `r_85` / `r_90` / `r_95` / `r_99`: the smallest rank whose cumulative energy reaches the threshold.
- Participation ratio `PR = (sum sigma_i^2)^2 / sum sigma_i^4`.
- Entropy effective rank `exp(-sum p_i ln p_i)` with `p_i = sigma_i^2 / sum sigma_j^2`.
- Stable rank `||W||_F^2 / sigma_1^2`.

### 1.4 Remote tensors without full downloads (HTTP Range)
For each remote shard: `Range: bytes=0-7` gives the header length `N`; `Range: bytes=8-(8+N-1)` gives the JSON header; then one Range request per tensor covers `8 + N + data_offsets`. Every response was HTTP `206` with a matching `Content-Range`. Only `lm_head.*` bytes were fetched: 117,964,800 B for DS-V2-Lite MLX 4-bit, 350,060,544 B for Qwen3-8B-4bit, and 419,430,400 B for DS-V2-Lite BF16. The temporary files went to `/tmp/svdg/` and were deleted afterwards.

Repo lookup results:
- `mlx-community/DeepSeek-V2-Lite-Chat-4bit-mlx`: exists, revision `a33a8ad64477b9ca7a65b6dc1d8c06c997f87216`.
- `mlx-community/DeepSeek-V2-Lite-Chat-4bit`: HTTP 401 (does not exist or is not public).
- `deepseek-ai/DeepSeek-V2-Lite-Chat`: revision `85864749cd611b4353ce1decdb286193298f64c7` (original BF16, used as the unquantized reference).
- `mlx-community/Qwen3-8B-4bit`: revision `545dc4251c05440727734bcd94334791f6ab0192`.

---

## 2. Tensors measured

| # | Model / repo | Revision or file hash | Tensor | Stored format | Dequantized shape | Tied |
|---|---|---|---|---|---|---|
| 1 | `mlx-community/Qwen2.5-0.5B-Instruct-4bit` (local `checkpoints/`) | repo `a5339a4131f135d0fdc6a5c8b5bbed2753bbe0f3`; `model.safetensors` sha256 `ddffab9cbc7bf6dde941c6724841eeca8981fcfa81ca20ff8efff1396326d153` (= HF LFS oid) | `model.embed_tokens.weight` `U32 [151936, 112]` + `scales`/`biases` BF16 `[151936, 14]` | MLX affine Q4_G64 | `[151936, 896]` | yes |
| 2 | `mlx-community/Qwen3-0.6B-4bit` (local `checkpoints/`) | repo `73e3e38d981303bc594367cd910ea6eb48349da8`; `model.safetensors` sha256 `392e8d466d56100ada00eb82031fb854297fc9e389b7d303eba3af114e87bce2` (= HF LFS oid) | `model.embed_tokens.weight` `U32 [151936, 128]` + `scales`/`biases` BF16 `[151936, 16]` | MLX affine Q4_G64 | `[151936, 1024]` | yes |
| 3 | `mlx-community/Qwen3-8B-4bit` | `545dc4251c05440727734bcd94334791f6ab0192` | `lm_head.weight` `U32 [151936, 512]` + `scales`/`biases` BF16 `[151936, 64]` | MLX affine Q4_G64 | `[151936, 4096]` | no |
| 4 | `mlx-community/DeepSeek-V2-Lite-Chat-4bit-mlx` | `a33a8ad64477b9ca7a65b6dc1d8c06c997f87216` | `lm_head.weight` `U32 [102400, 256]` + `scales`/`biases` F16 `[102400, 32]` | MLX affine Q4_G64 | `[102400, 2048]` | no |
| 5 | `deepseek-ai/DeepSeek-V2-Lite-Chat` | `85864749cd611b4353ce1decdb286193298f64c7` | `lm_head.weight` BF16 `[102400, 2048]` | BF16 (reference) | `[102400, 2048]` | no |

Remote tensor byte ranges (absolute file offsets) and sha256 of the fetched bytes:
- Qwen3-8B-4bit `model.safetensors` (4,607,835,174 B, header 103,454 B): `lm_head.scales` `103462-19551269` sha256 `6873b0118c9fdbaa3d57617fcd5b4f0bb918fa8ca9e4158e745b75988e42396b`; `lm_head.weight` `19551270-330716197` sha256 `6a576e5f880392e844a5d63189a69c66601a8231a94f06cc849bacd6fdb07a6a`; `lm_head.biases` `3630468646-3649916453` sha256 `cb6456cc169e35a92d710e3f4a453218f6bac8b4194be7e9ce7db39f86afaab1`.
- DS-V2-Lite-Chat-4bit-mlx `model-00002-of-00002.safetensors` (3,523,543,576 B, header 43,536 B): `lm_head.biases` `43544-6597143` sha256 `19422527e50628864e619a09b7a5144ad2740a15a54362ed88cf86cfde671fd3`; `lm_head.weight` `6597144-111454743` sha256 `b053b831d310027a512288d64dc2432f6c7fb054e64e5117026b4f59d4d6826d`; `lm_head.scales` `771907096-778460695` sha256 `2694cd6afb17b65bc1d83f380228817ca87fbe1242fa25e2158023e45ef3e5f3`.
- DS-V2-Lite-Chat BF16 `model-00001-of-000004.safetensors` (8,594,887,408 B, header 164,584 B): `lm_head.weight` `164592-419594991` sha256 `88c88b34303b29a6588b717c1709e7f4e54e5899bb6f92c5d3ca93ba611eb1a5`.

---

## 3. Exact results (`CPU_VERIFIED`)

### 3.1 Cumulative singular-value energy `E(r)`

| Tensor | H | E(64) | E(128) | **E(256)** | E(384) | E(512) | E(768) | E(1024) | Flat-spectrum E(256) = 256/H |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen2.5-0.5B-Instruct-4bit (tied) | 896 | 0.286051 | 0.363007 | **0.501643** | 0.627259 | 0.742299 | 0.939674 | n/a (H=896) | 0.285714 |
| Qwen3-0.6B-4bit (tied) | 1024 | 0.224533 | 0.306301 | **0.442171** | 0.561182 | 0.669139 | 0.857795 | 1.000000 | 0.250000 |
| Qwen3-8B-4bit `lm_head` | 4096 | 0.103440 | 0.135719 | **0.189271** | 0.235758 | 0.278435 | 0.356560 | 0.427930 | 0.062500 |
| DS-V2-Lite-Chat-4bit-mlx `lm_head` | 2048 | 0.157687 | 0.221644 | **0.320927** | 0.401389 | 0.471818 | 0.594664 | 0.701099 | 0.125000 |
| DS-V2-Lite-Chat BF16 `lm_head` | 2048 | 0.158748 | 0.222970 | **0.322525** | 0.403103 | 0.473558 | 0.596330 | 0.702581 | 0.125000 |

Gate-script `r=256` values (float32 Gram): 0.501643, 0.442171, 0.189271, 0.320927, 0.322525 at 6 decimals (full: `0.5016429299`, `0.4421711110`, `0.1892706495`, `0.3209268321`, `0.3225254140`).

### 3.2 Rank needed for the gate, and effective ranks

| Tensor | H | **r_85** | r_90 | r_95 | r_99 | r_85 / H | Participation ratio | Entropy effective rank | Stable rank | Top-1 energy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen2.5-0.5B-Instruct-4bit (tied) | 896 | **644** | 711 | 785 | 858 | 0.7188 | 30.9605 | 403.2402 | 5.6445 | 0.177164 |
| Qwen3-0.6B-4bit (tied) | 1024 | **757** | 833 | 916 | 993 | 0.7393 | 74.6795 | 630.4831 | 8.9462 | 0.111780 |
| Qwen3-8B-4bit `lm_head` | 4096 | **3004** | 3313 | 3654 | 3975 | 0.7334 | 279.5965 | 2911.6869 | 17.3775 | 0.057546 |
| DS-V2-Lite-Chat-4bit-mlx `lm_head` | 2048 | **1447** | 1612 | 1797 | 1975 | 0.7065 | 245.1669 | 1426.7405 | 16.9838 | 0.058880 |
| DS-V2-Lite-Chat BF16 `lm_head` | 2048 | **1444** | 1610 | 1795 | 1974 | 0.7051 | 241.5358 | 1420.3663 | 16.8413 | 0.059378 |

### 3.3 Observations
1. **Quantization does not change the answer.** DS-V2-Lite MLX 4-bit vs original BF16 differs by `0.001598` at `r=256` (0.320927 vs 0.322525) and by 3 ranks at `r_85` (1447 vs 1444). The low-rank failure belongs to the trained head, not to Q4 noise.
2. **Larger hidden size means lower top-256 energy.** `E(256)` falls from 0.50 (H=896) to 0.19 (H=4096), while `r_85/H` stays in a narrow band (`0.705` to `0.739`). The spectrum is close to flat after a few dominant directions (stable rank 5.6 to 17.4, but entropy effective rank 403 to 2912).
3. **The tied embedding caveat.** For the two tied small models the measured matrix is `model.embed_tokens.weight`, which serves as both the input embedding and the output head. The gate definition explicitly allows this ("or embed_tokens.weight when the head is tied"), and it is the matrix the engine streams as the LM head.
4. **Best-case rank-`r` error is large.** By Eckart-Young, the relative Frobenius error of the best rank-256 approximation is `sqrt(1 - E(256))`: 0.7059 (Qwen2.5-0.5B), 0.7469 (Qwen3-0.6B), 0.9004 (Qwen3-8B), 0.8241 (DS 4-bit), 0.8231 (DS BF16). Even an optimal SVD coarse head discards most of the head's energy at `r=256`.

---

## 4. Ruling for `#10a` vs `#10b`

- **`#10a`: KILL** on Qwen2.5-0.5B-Instruct-4bit, Qwen3-0.6B-4bit, Qwen3-8B-4bit and DeepSeek-V2-Lite-Chat (4-bit and BF16). The hard gate `E(256) >= 0.85` fails by 0.348 to 0.661 absolute on every real head.
- **`#10b` (EXP-010 ternary coarse head + exact Q4 top-2048 Stage-2, `47.62 MB/tok`): ship as the LM-head path.** AL-4 rated it an unconditional `CPU_VERIFIED` pass and spectrum-invariant (flat-spectrum `D_KL 0.03044`). Its incremental cap on the safe stack is `+16.12%` (2K) / `+14.55%` (4K), against `+23.05%` / `+20.80%` for `#10a`. Losing `#10a` therefore costs about 6 to 7 points of safe-stack cap (`PROJECTED, PENDING_M1`), and it removes a correctness risk.
- The `engine_host.mm --ab-lm-head-gate` hook still carries `svd_gate_min=0.85` for `c10a_svd_q4`. No engine change was made here; the recommendation is that the integrator treat `c10a` as retired on real weights.
- Not measured: no real dPPL was run, and none is needed for this gate because the SVD condition alone fails. Re-opening `#10a` would need a different head matrix (for example a separately trained low-rank head), not a re-measurement.

---

## 5. Reproduction (remote fetch outline)
```bash
# header length
curl -s -H 'Range: bytes=0-7' -o h8.bin https://huggingface.co/mlx-community/Qwen3-8B-4bit/resolve/main/model.safetensors
# header JSON, then per-tensor ranges from data_offsets (see section 2)
curl -s -H 'Range: bytes=8-<8+N-1>' ... ; curl -s -H 'Range: bytes=<start>-<end>' ...
```
The energy computation imports `get_head`, `dequantize_mlx` and `svd_energy` from `tools/lm_head_svd_gate.py`, forms `W.T @ W` in float64 and calls `numpy.linalg.eigvalsh`. Temporary downloads lived only in `/tmp/svdg/`.
