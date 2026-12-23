# SSM / Hybrid vs. MoE Transformer Byte-Ledger Comparison — Base Apple M1 (16 GB)

> **HARDWARE STATUS: `PROJECTED / PENDING_M1`**
> No physical Apple M1 machine was measured. All parameter counts and tensor dimensions are verified from live Hugging Face `config.json` and `safetensors` metadata, and all byte counts and projected tok/s are exact deterministic outputs of `/workspace/architecture/ssm_vs_moe_ledger.py` (zero ranges).

## 1. Verified Model Configs & Exact Baseline Parameters

All models evaluated at **MLX 4-bit (`4.50 bpw` exact, group-64 FP16 scale + FP16 bias)**, FP16 norms, and decimal GB (`1 GB = 1,000,000,000 B`, matching Apple's `68.25 GB/s` spec and `/workspace/custom-algo-lab/bounds.md`). Recurrent SSM/Conv state traffic counts **both read and write (`2 x state_bytes`)** per decode token; KV cache traffic counts **`(N + 1) x kv_bytes_per_tok`** (read `N` cached tokens + write 1 new token).

| Model Key | Hugging Face Repo | Total Params | Active Linear Params (incl. LM head) | Weight RAM (GB) | O(1) State RAM (MB) | O(1) State R+W / tok (MB) | O(N) KV / tok (B) |
|---|---|---:|---:|---:|---:|---:|---:|
| `ds_v2_lite_decomp` | `deepseek-ai/DeepSeek-V2-Lite-Chat` | 15,706,489,408 | 2,447,900,672 | 8.8351 | 0.000 | 0.000 | 276,480 |
| `ds_v2_lite_mla_fp16` | `deepseek-ai/DeepSeek-V2-Lite-Chat` | 15,706,489,408 | 2,447,900,672 | 8.8351 | 0.000 | 0.000 | 31,104 |
| `ds_v2_lite_mla_q4` | `deepseek-ai/DeepSeek-V2-Lite-Chat` | 15,706,489,408 | 2,447,900,672 | 8.8351 | 0.000 | 0.000 | 8,748 |
| `mamba2_2.7b_fp32state` | `state-spaces/mamba2-2.7b` | 2,702,599,680 | 2,702,090,240 | 1.5209 | 169.837 | 339.673 | 0 |
| `mamba2_2.7b_fp16state` | `state-spaces/mamba2-2.7b` | 2,702,599,680 | 2,702,090,240 | 1.5209 | 85.950 | 171.901 | 0 |
| `lfm2_8b_a1b` | `LiquidAI/LFM2-8B-A1B` | 8,339,930,560 | 1,556,197,376 | 4.6914 | 0.221 | 0.442 | 12,288 |
| `granite_4_h_tiny` | `ibm-granite/granite-4.0-h-tiny` | 6,939,037,248 | 1,461,298,176 | 3.9036 | 57.342 | 114.684 | 8,192 |
| `qwen3_8b_dense` | `Qwen/Qwen3-8B` | 8,190,735,360 | 7,568,097,280 | 4.6077 | 0.000 | 0.000 | 147,456 |

**Verified HF Architecture Details:**
- **`deepseek-ai/DeepSeek-V2-Lite-Chat`:** 27 layers (1 dense + 26 MoE, 64 routed top-6 + 2 shared), `hidden=2048`, `kv_lora_rank=512`, `qk_rope_head_dim=64`, `qk_nope_head_dim=128`, `v_head_dim=128`, 16 heads. Decompressed KV (`mlx-lm 0.32.2`) = `27 x 16 x 320 x 2 = 276,480 B/tok`; `#9` Latent MLA FP16 = `27 x 576 x 2 = 31,104 B/tok` (`8.8889x` smaller); `#9` Latent MLA Q4_0 = `8,748 B/tok` (`31.6049x` smaller).
- **`state-spaces/mamba2-2.7b`:** 64 Mamba-2 layers, `d_model=2560`, `expand=2` (`d_inner=5120`), `headdim=64` (`nheads=80`), `d_state=128`, `d_conv=4`, `ngroups=1`, `tie_embeddings=true`. O(1) state = `64 x 80 x 64 x 128 x 4 = 167,772,160 B` (FP32 h-state) + `2,064,384 B` (FP16 conv) = `169.837 MB` resident (`339.673 MB/tok` R+W). FP16 h-state sensitivity = `85.950 MB` resident (`171.901 MB/tok` R+W).
- **`LiquidAI/LFM2-8B-A1B`:** 24 layers (`18 short-conv` + `6 GQA`), 2 dense + 22 MoE (32 experts top-4), `hidden=2048`, `conv_L_cache=3`, 8 KV heads x 64 `head_dim`, tied embeddings. Verified HF safetensors total = `8,339,929,856`. O(1) conv state = `18 x 2048 x 3 x 2 = 221,184 B` (`0.221 MB`); O(N) KV = `12,288 B/tok`.
- **`ibm-granite/granite-4.0-h-tiny`:** 40 layers (`36 Mamba-2` + `4 GQA`), 40 MoE (64 experts top-6 + shared MLP), `hidden=1536`, `mamba_n_heads=48`, `mamba_d_head=64`, `mamba_d_state=128`, `mamba_d_conv=4`, 4 KV heads x 128 `head_dim`, tied embeddings. Exact parameter match to HF safetensors: `6,939,037,248 == 6,939,037,248`. O(1) state = `56.623 MB` (FP32 SSM) + `0.719 MB` (FP16 conv) = `57.342 MB` (`114.684 MB/tok` R+W); O(N) KV = `8,192 B/tok`. Note: `6.94B` total params is below the 8B class floor (speed reference).
- **`Qwen/Qwen3-8B`:** Dense 36-layer GQA ruler (`bounds.md` §2.1), `hidden=4096`, 8 KV heads x 128 `head_dim`, `147,456 B/tok` KV.

## 2. Apples-to-Apples Per-Token Byte Ledger & Projected Decode tok/s (`PROJECTED / PENDING_M1`)

Sensitivity bands on base Apple M1 (`68.25 GB/s` peak): **67.0% = `45.7275 GB/s`**, **54.0% = `36.8550 GB/s`**, **43.6% = `29.7570 GB/s`**.

### Context = 2,048 tokens (2K)

| Model | Active Weights (MB) | O(1) State R+W (MB) | O(N) KV R+W (MB) | Overhead (MB) | Exact Total (Bytes/tok) | Total (GB/tok) | 67.0% tok/s | 54.0% tok/s | 43.6% tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ds_v2_lite_decomp` | 1376.944 | 0.000 | 566.508 | 2.181 | 1,945,633,024 | **1.9456** | **23.50** | **18.94** | **15.29** |
| `ds_v2_lite_mla_fp16` | 1376.944 | 0.000 | 63.732 | 2.181 | 1,442,857,600 | **1.4429** | **31.69** | **25.54** | **20.62** |
| `ds_v2_lite_mla_q4` | 1376.944 | 0.000 | 17.925 | 2.181 | 1,397,050,156 | **1.3971** | **32.73** | **26.38** | **21.30** |
| `mamba2_2.7b_fp32state` | 1519.926 | 339.673 | 0.000 | 1.020 | 1,860,619,168 | **1.8606** | **24.58** | **19.81** | **15.99** |
| `mamba2_2.7b_fp16state` | 1519.926 | 171.901 | 0.000 | 1.020 | 1,692,847,008 | **1.6928** | **27.01** | **21.77** | **17.58** |
| `lfm2_8b_a1b` | 875.361 | 0.442 | 25.178 | 1.015 | 901,996,300 | **0.9020** | **50.70** | **40.86** | **32.99** |
| `granite_4_h_tiny` | 821.980 | 114.684 | 16.785 | 2.693 | 956,142,624 | **0.9561** | **47.82** | **38.55** | **31.12** |
| `qwen3_8b_dense` | 4257.055 | 0.000 | 302.137 | 0.619 | 4,559,810,816 | **4.5598** | **10.03** | **8.08** | **6.53** |

### Context = 4,096 tokens (4K)

| Model | Active Weights (MB) | O(1) State R+W (MB) | O(N) KV R+W (MB) | Overhead (MB) | Exact Total (Bytes/tok) | Total (GB/tok) | 67.0% tok/s | 54.0% tok/s | 43.6% tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ds_v2_lite_decomp` | 1376.944 | 0.000 | 1132.739 | 2.181 | 2,511,864,064 | **2.5119** | **18.20** | **14.67** | **11.85** |
| `ds_v2_lite_mla_fp16` | 1376.944 | 0.000 | 127.433 | 2.181 | 1,506,558,592 | **1.5066** | **30.35** | **24.46** | **19.75** |
| `ds_v2_lite_mla_q4` | 1376.944 | 0.000 | 35.841 | 2.181 | 1,414,966,060 | **1.4150** | **32.32** | **26.05** | **21.03** |
| `mamba2_2.7b_fp32state` | 1519.926 | 339.673 | 0.000 | 1.020 | 1,860,619,168 | **1.8606** | **24.58** | **19.81** | **15.99** |
| `mamba2_2.7b_fp16state` | 1519.926 | 171.901 | 0.000 | 1.020 | 1,692,847,008 | **1.6928** | **27.01** | **21.77** | **17.58** |
| `lfm2_8b_a1b` | 875.361 | 0.442 | 50.344 | 1.015 | 927,162,124 | **0.9272** | **49.32** | **39.75** | **32.09** |
| `granite_4_h_tiny` | 821.980 | 114.684 | 33.563 | 2.693 | 972,919,840 | **0.9729** | **47.00** | **37.88** | **30.59** |
| `qwen3_8b_dense` | 4257.055 | 0.000 | 604.127 | 0.619 | 4,861,800,704 | **4.8618** | **9.41** | **7.58** | **6.12** |

### Context = 8,192 tokens (8K)

| Model | Active Weights (MB) | O(1) State R+W (MB) | O(N) KV R+W (MB) | Overhead (MB) | Exact Total (Bytes/tok) | Total (GB/tok) | 67.0% tok/s | 54.0% tok/s | 43.6% tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ds_v2_lite_decomp` | 1376.944 | 0.000 | 2265.201 | 2.181 | 3,644,326,144 | **3.6443** | **12.55** | **10.11** | **8.17** |
| `ds_v2_lite_mla_fp16` | 1376.944 | 0.000 | 254.835 | 2.181 | 1,633,960,576 | **1.6340** | **27.99** | **22.56** | **18.21** |
| `ds_v2_lite_mla_q4` | 1376.944 | 0.000 | 71.672 | 2.181 | 1,450,797,868 | **1.4508** | **31.52** | **25.40** | **20.51** |
| `mamba2_2.7b_fp32state` | 1519.926 | 339.673 | 0.000 | 1.020 | 1,860,619,168 | **1.8606** | **24.58** | **19.81** | **15.99** |
| `mamba2_2.7b_fp16state` | 1519.926 | 171.901 | 0.000 | 1.020 | 1,692,847,008 | **1.6928** | **27.01** | **21.77** | **17.58** |
| `lfm2_8b_a1b` | 875.361 | 0.442 | 100.676 | 1.015 | 977,493,772 | **0.9775** | **46.78** | **37.70** | **30.44** |
| `granite_4_h_tiny` | 821.980 | 114.684 | 67.117 | 2.693 | 1,006,474,272 | **1.0065** | **45.43** | **36.62** | **29.57** |
| `qwen3_8b_dense` | 4257.055 | 0.000 | 1208.107 | 0.619 | 5,465,780,480 | **5.4658** | **8.37** | **6.74** | **5.44** |

### Context = 16,384 tokens (16K)

| Model | Active Weights (MB) | O(1) State R+W (MB) | O(N) KV R+W (MB) | Overhead (MB) | Exact Total (Bytes/tok) | Total (GB/tok) | 67.0% tok/s | 54.0% tok/s | 43.6% tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ds_v2_lite_decomp` | 1376.944 | 0.000 | 4530.125 | 2.181 | 5,909,250,304 | **5.9093** | **7.74** | **6.24** | **5.04** |
| `ds_v2_lite_mla_fp16` | 1376.944 | 0.000 | 509.639 | 2.181 | 1,888,764,544 | **1.8888** | **24.21** | **19.51** | **15.75** |
| `ds_v2_lite_mla_q4` | 1376.944 | 0.000 | 143.336 | 2.181 | 1,522,461,484 | **1.5225** | **30.04** | **24.21** | **19.55** |
| `mamba2_2.7b_fp32state` | 1519.926 | 339.673 | 0.000 | 1.020 | 1,860,619,168 | **1.8606** | **24.58** | **19.81** | **15.99** |
| `mamba2_2.7b_fp16state` | 1519.926 | 171.901 | 0.000 | 1.020 | 1,692,847,008 | **1.6928** | **27.01** | **21.77** | **17.58** |
| `lfm2_8b_a1b` | 875.361 | 0.442 | 201.339 | 1.015 | 1,078,157,068 | **1.0782** | **42.41** | **34.18** | **27.60** |
| `granite_4_h_tiny` | 821.980 | 114.684 | 134.226 | 2.693 | 1,073,583,136 | **1.0736** | **42.59** | **34.33** | **27.72** |
| `qwen3_8b_dense` | 4257.055 | 0.000 | 2416.067 | 0.619 | 6,673,740,032 | **6.6737** | **6.85** | **5.52** | **4.46** |

## 3. 16 GB Unified RAM Residency Ledger (Usable Ceiling = `11.5000 GB`, Fixed Runtime Buffer = `0.5000 GB`)

| Model | Weights (GB) | O(1) State (GB) | 2K Total RAM (GB) | 4K Total RAM (GB) | 8K Total RAM (GB) | 16K Total RAM (GB) | 16K Margin vs 11.50 GB | 16K Status |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `ds_v2_lite_decomp` | 8.8351 | 0.0000 | 9.9013 | 10.4676 | 11.6000 | **13.8649** | -2.3649 GB | **OOM / SWAP** |
| `ds_v2_lite_mla_fp16` | 8.8351 | 0.0000 | 9.3988 | 9.4625 | 9.5899 | **9.8447** | +1.6553 GB | PASS |
| `ds_v2_lite_mla_q4` | 8.8351 | 0.0000 | 9.3530 | 9.3709 | 9.4068 | **9.4784** | +2.0216 GB | PASS |
| `mamba2_2.7b_fp32state` | 1.5209 | 0.1698 | 2.1908 | 2.1908 | 2.1908 | **2.1908** | +9.3092 GB | PASS |
| `mamba2_2.7b_fp16state` | 1.5209 | 0.0860 | 2.1069 | 2.1069 | 2.1069 | **2.1069** | +9.3931 GB | PASS |
| `lfm2_8b_a1b` | 4.6914 | 0.0002 | 5.2167 | 5.2419 | 5.2922 | **5.3929** | +6.1071 GB | PASS |
| `granite_4_h_tiny` | 3.9036 | 0.0573 | 4.4777 | 4.4945 | 4.5280 | **4.5951** | +6.9049 GB | PASS |
| `qwen3_8b_dense` | 4.6077 | 0.0000 | 5.4097 | 5.7117 | 6.3157 | **7.5237** | +3.9763 GB | PASS |

> **Critical RAM Finding:** `DeepSeek-V2-Lite` with default `mlx-lm 0.32.2` decompressed KV **exceeds the 11.5000 GB usable M1 RAM ceiling at 8K (`11.6000 GB`, `-0.1000 GB`) and fails badly at 16K (`13.8649 GB`, `-2.3649 GB`)**. Adopting Candidate `#9` Absorbed Latent MLA FP16 drops 16K residency to **`9.8447 GB` (`+1.6553 GB` margin)**, and `#9` + Q4_0 KV drops it to **`9.4784 GB` (`+2.0216 GB` margin)**.

## 4. Exact O(1) Recurrent State vs. O(N) KV-Cache Crossover Analysis

| Comparison | Exact Crossover Context $N_{\text{cross}}$ | Interpretation |
|---|---:|---|
| Within `lfm2_8b_a1b` (KV R+W vs Conv State R+W) | `35.00 tokens` | Conv state is only `0.442 MB/tok`, so 6 GQA layers dominate state traffic immediately, yet stay small (`50.344 MB` at 4K). |
| Within `granite_4_h_tiny` (KV R+W vs Mamba-2 State R+W) | `13,998.50 tokens` | 36 Mamba-2 layers read+write `114.684 MB/tok` (FP32); 4 GQA layers do not exceed SSM state traffic until ~14K context. |
| `granite_4_h_tiny` overtakes `lfm2_8b_a1b` | `15,267.32 tokens` | `LFM2-8B-A1B` is faster at 2K, 4K, and 8K because short-conv avoids Granite's `114.684 MB/tok` Mamba-2 state tax; Granite wins above 15.3K. |
| `mamba2_2.7b_fp32state` overtakes `ds_v2_lite_decomp` | `1,740.51 tokens` | Decompressed MLA KV (`276,480 B/tok`) collapses DeepSeek-V2-Lite below pure Mamba-2 2.7B before 2K context. |
| `mamba2_2.7b_fp32state` overtakes `ds_v2_lite_mla_fp16` | `15,479.12 tokens` | Candidate `#9` Latent MLA keeps 16B-A2.4B faster than pure dense 2.7B Mamba-2 all the way to 15.5K context. |
| `mamba2_2.7b_fp32state` overtakes `lfm2_8b_a1b` | `80,060.93 tokens` | Hybrid Conv-MoE beats pure dense Mamba-2 2.7B across the entire 2K–64K local operating regime. |
| `mamba2_2.7b_fp32state` overtakes `granite_4_h_tiny` | `112,457.73 tokens` | Hybrid Mamba2-MoE beats pure dense Mamba-2 2.7B until >112K context. |

## 5. Pre-Registered EXP Specs (Ready for Day-1 Apple M1 Execution)

> Existing `/workspace/queue.tsv` occupies `EXP-001` through `EXP-024` (`queue.tsv` untouched). The specs below reserve `EXP-025` through `EXP-030` and cross-reference `EXP-002`, `EXP-003`, `EXP-014`, and Candidate `#9` (`/workspace/custom-algo-lab/structure/cand09_absorbed_mla/`). All M1 measurement fields are initialized to `PENDING_M1`.

### EXP-025 — DeepSeek-V2-Lite `#9` Latent MLA FP16 vs. Decompressed KV Context Sweep (2K/4K/8K/16K)
- **Pinned Model / Harness:** `mlx-community/DeepSeek-V2-Lite-Chat-4bit-mlx` + `cand09_absorbed_mla/bench_m1_mlx.py`
- **Exact Command:** `python3 /workspace/custom-algo-lab/structure/cand09_absorbed_mla/bench_m1_mlx.py --contexts 2048,4096,8192,16384 --gen-tokens 500 --mode both --out /workspace/architecture/exp025_m1.json`
- **Metrics to Record:** Decode tok/s (2K/4K/8K/16K), peak RSS & Metal wired GB, achieved GB/s, greedy token-exact match vs. decompressed.
- **Pass / Fail Gate:** PASS if 4K decode speedup >= +45% (projected +66.7%), 16K peak RAM <= 10.5 GB (no swap), and 100% greedy algebraic equivalence.
- **M1 Result Slot:** `PENDING_M1` (Projected 4K: `30.35 / 24.46 / 19.75 tok/s` at 67%/54%/43.6%)

### EXP-026 — DeepSeek-V2-Lite `#9` Latent MLA + Q4_0 Quantized Latent KV (2K/4K/8K/16K)
- **Pinned Model / Harness:** `mlx-community/DeepSeek-V2-Lite-Chat-4bit-mlx` + `#9` LatentMLAKVCache (`kv_bits=4, group_size=64`)
- **Exact Command:** `python3 /workspace/custom-algo-lab/structure/cand09_absorbed_mla/bench_m1_mlx.py --contexts 2048,4096,8192,16384 --kv-bits 4 --eval-m4-floor --out /workspace/architecture/exp026_m1.json`
- **Metrics to Record:** Decode tok/s (2K/4K/8K/16K), 16K KV RAM (target 0.143 GB), WikiText-2 4K dPPL vs. FP16 latent KV.
- **Pass / Fail Gate:** PASS if 16K decode speedup >= +15% over FP16 latent (projected +24.1%) AND M4 quality floor holds (`dPPL <= +3.0%`).
- **M1 Result Slot:** `PENDING_M1` (Projected 16K: `30.04 / 24.21 / 19.55 tok/s` at 67%/54%/43.6%)

### EXP-027 — Hybrid Conv-MoE `LiquidAI/LFM2-8B-A1B` 4-Bit Context Sweep (2K/4K/8K/16K) [extends EXP-002]
- **Pinned Model / Harness:** `LiquidAI/LFM2-8B-A1B` quantized to MLX 4-bit (4.50 bpw, group-64)
- **Exact Command:** `python3 -m mlx_lm.benchmark --model LiquidAI/LFM2-8B-A1B-4bit --prompt-tokens 2048,4096,8192,16384 --generation-tokens 500 --record-memory /workspace/architecture/exp027_m1.json`
- **Metrics to Record:** Prefill tok/s, decode tok/s (2K/4K/8K/16K), peak RAM (projected 5.24 GB @ 4K), 4K M4 quality eval.
- **Pass / Fail Gate:** PASS if 4K decode >= 35.0 tok/s (projected `49.32 / 39.75 / 32.09 tok/s`), 16K peak RAM <= 6.0 GB, and M4 quality floor passes.
- **M1 Result Slot:** `PENDING_M1` (Projected 4K: `49.32 / 39.75 / 32.09 tok/s` at 67%/54%/43.6%)

### EXP-028 — Hybrid Mamba2-MoE `ibm-granite/granite-4.0-h-tiny` FP32 vs. FP16 SSM State Sweep [extends EXP-003]
- **Pinned Model / Harness:** `ibm-granite/granite-4.0-h-tiny` (4-bit weights, FP32 vs. FP16 Mamba-2 h-state)
- **Exact Command:** `llama-bench -m granite-4.0-h-tiny-Q4_0.gguf -p 2048,4096,8192,16384 -n 500 -ngl 99 -o json > /workspace/architecture/exp028_m1.json`
- **Metrics to Record:** Decode tok/s at 2K/4K/8K/16K, measured bandwidth tax of 36-layer Mamba-2 state, 16K crossover vs. `EXP-027` (`LFM2-8B-A1B`).
- **Pass / Fail Gate:** PASS if 4K decode >= 32.0 tok/s (projected `47.00 / 37.88 / 30.59 tok/s`) and 16K throughput degradation vs. 2K is <= 15%.
- **M1 Result Slot:** `PENDING_M1` (Projected 4K: `47.00 / 37.88 / 30.59 tok/s` at 67%/54%/43.6%)

### EXP-029 — Pure SSM `state-spaces/mamba2-2.7b` 4-Bit O(1) Context-Invariance Ruler (2K/4K/8K/16K)
- **Pinned Model / Harness:** `state-spaces/mamba2-2.7b` (Q4_0 / MLX 4-bit, FP32 & FP16 h-state)
- **Exact Command:** `llama-bench -m mamba2-2.7b-Q4_0.gguf -p 2048,4096,8192,16384 -n 500 -ngl 99 -o json > /workspace/architecture/exp029_m1.json`
- **Metrics to Record:** Decode tok/s slope across 2K->16K (target ~0.0% drift), peak RAM (projected 2.19 GB), crossover check vs. `EXP-025` at 16K.
- **Pass / Fail Gate:** PASS if 16K decode tok/s is within 2.0% of 2K decode tok/s and peak RAM stays constant within +/-25 MB.
- **M1 Result Slot:** `PENDING_M1` (Projected 2K-16K flat: `24.58 / 19.81 / 15.99 tok/s` FP32 state)

### EXP-030 — 4-Stage 2-Minute End-to-End Cold-Start vs. Warm-Steady Calibration Profiler
- **Pinned Model / Harness:** `LFM2-8B-A1B`, `DeepSeek-V2-Lite (#9)`, `Granite-4.0-H-Tiny`, `Qwen3-8B` (4-bit)
- **Exact Command:** `sudo purge && python3 /workspace/architecture/budget_2min.py --ssd-seq-gbs <MEAS> --ssd-mmap-gbs <MEAS> --jit-sec <MEAS> --metallib-sec <MEAS>`
- **Metrics to Record:** Wall-clock seconds for Stage 1 (Cold Load), Stage 2 (Metal JIT vs `.metallib`), Stage 3 (2K/4K Prefill), Stage 4 (500/1K/2K/3K Decode).
- **Pass / Fail Gate:** PASS if `LFM2-8B-A1B` completes 4K prompt + 3,000 generated tokens in <= 120.00 s end-to-end and `.metallib` cuts Stage 2 by >= 5.0 s.
- **M1 Result Slot:** `PENDING_M1` (Projected `LFM2` 4K+3Kt Cold: `75.78 / 92.70 / 113.72 s`)
