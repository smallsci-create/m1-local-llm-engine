# Custom Multi-Token (M >= 3) Packed-Ternary Symmetric Split-(3+2) LUT GEMM (`TLUT-M3+`)

**Lane:** Wave 5 Module A2 — Arithmetic Family Prototype (Priority #1)  
**Target Hardware:** Apple7 M1 16 GB (Metal 2.4, <= 32 KB threadgroup memory; <= 16 KB for 2x occupancy; **zero M3+/M5 features**)  
**Directory:** `/workspace/custom-algo-lab/arithmetic/bit_serial_ternary_gemm/`

---

## Provenance

```yaml
origin: CUSTOM
mechanism_novel: YES
target_arch: Apple7 M1 (Metal 2.4, no M3+/M5 features)
hardware_timings: PENDING_M1
```

---

## 1. Mechanism Overview & Solving the MLX #3852 `M >= 3` Cliff

### Why MLX #3852 Hits a Cliff at `M >= 3`
On Apple Silicon, low-bit (2-bit / ternary) linear layers typically switch dispatch at `M >= 3` (speculative decoding verification, batched decode) from a bandwidth-bound `qmv` GEMV kernel to either:
1. **Tiled `qmm` (`simdgroup_matrix` FP16 GEMM):** Dequantizes low-bit weights into FP16 threadgroup tiles and pads `M` up to `BM = 32` or `64`, wasting `87–91%` of matrix lanes at `M = 3..4` while paying full dequantization + TG write/barrier/read latency and register pressure.
2. **Naive per-token LUT:** A full 5-trit LUT (`3^5 = 243` FP16 entries) over a 160-weight group (32 chunks) consumes `32 × 243 × 2 B = 15,552 B` per token — at `M = 3`, that is **`46,656 B > 32,768 B`**, exceeding Apple7 M1's hard 32 KB threadgroup memory limit.

### Our Custom Mechanism: Sign-Symmetric Split-(3+2) Base-3 LUT (`TLUT-M3+`)
1. **Exact 1.70 bpw stored weight layout (matching `bounds.md`):**
   - 5 trits `{-1, 0, +1}` per byte in base-3 (`3^5 = 243 <= 255`), `group_size = 160` weights = 32 B payload + 1 FP16 scale = **34 B / 160 weights = 1.7000 bpw unpadded** (`<= 1.7386 bpw` on DeepSeek-V2-Lite shapes, `1.7208 bpw` weighted on Qwen3-8B decoder linears).
2. **Division-free Split-(3+2) decode:**
   - Every 5-trit byte `b in [0, 242]` is split into a 3-trit high code `b_hi in [0, 26]` and 2-trit low code `b_lo in [0, 8]` using **zero integer divisions**:
     `b_hi = (b * 57u) >> 9;` (verified exact `floor(b / 9)` for all `0..242`) and `b_lo = b - b_hi * 9u;`.
3. **Sign-symmetry + bank-skewed TG layout:**
   - Because `dot(-t, x) = -dot(t, x)`, the 3-trit table folds from 27 → **14** FP16 entries (`idx > 13 => -lut3[26 - idx]`) and the 2-trit table folds from 9 → **5** FP16 entries (`idx > 4 => -lut2[8 - idx]`).
   - Combined per `(token, chunk)`: `14 + 5 + 3 pad = 22 halfs = 44 bytes = 11 four-byte banks`. Since `gcd(11, 32) = 1`, all 16 chunks hit **distinct Apple7 TG memory banks** (zero stride bank conflicts).
4. **Two-path dispatch & weight-once reuse:**
   - **Path A (`M = 1, 2`):** `ternary_gemv_m1m2` — register-only branchless GEMV (`0 B` TG memory), division-free `(v * 171u) >> 9` base-3 decode, 1 simdgroup/row.
   - **Path B (`M >= 3`):** `ternary_lut_gemm_m4` (`M = 3..4`), `ternary_lut_gemm_m8` (`M = 5..8`), `ternary_lut_gemm_m16` (`M >= 9`, tiled in M-slabs of 16 via `grid.y`).
   - Each 160-weight group is processed in 2 sub-tiles of `BK_SUB = 80` weights (`16` chunks). All 256 threads (8 simdgroups) cooperatively build `bm × 16 <= 256` LUT entry sets (<= 1 entry set/thread, 11 FP32 add/subs, 0 multiplies). Each simdgroup then owns **2 output rows** (`BN = 16` rows/TG, 16 lanes/row): each lane loads & decodes **1 weight byte ONCE** and reuses `(u3, s3, u2, s2)` across all `bm` tokens, scaling once per 160-weight group and reducing via 4-step `simd_shuffle_xor`.

---

## 2. Exact Threadgroup Memory Budget (Apple7 M1 <= 32,768 B Limit)

Formula: `TG_bytes = BM_CAP × 16 chunks × 22 halfs × 2 B = BM_CAP × 704 B`.

| Batch `M` | Active Path | Kernel Entry Point | `BM_CAP` | Active LUT Bytes | Static TG Allocated | % of 32 KB M1 Limit | <= 16 KB (2x Occ)? |
|---:|---|---|---:|---:|---:|---:|---|
| 1 | Path A (Reg-GEMV) | `ternary_gemv_m1m2` | 0 | 0 B | **0 B** | 0.0% | YES |
| 2 | Path A (Reg-GEMV) | `ternary_gemv_m1m2` | 0 | 0 B | **0 B** | 0.0% | YES |
| 3 | Path B (`TLUT-M3+`) | `ternary_lut_gemm_m4` | 4 | 2,112 B | **2,816 B** (2.75 KB) | 8.6% | YES |
| 4 | Path B (`TLUT-M3+`) | `ternary_lut_gemm_m4` | 4 | 2,816 B | **2,816 B** (2.75 KB) | 8.6% | YES |
| 8 | Path B (`TLUT-M3+`) | `ternary_lut_gemm_m8` | 8 | 5,632 B | **5,632 B** (5.50 KB) | 17.2% | YES |
| 16 | Path B (`TLUT-M3+`) | `ternary_lut_gemm_m16` | 16 | 11,264 B | **11,264 B** (11.00 KB) | 34.4% | YES |

---

## 3. Weight Byte Accounting vs. `bounds.md`

| Model | Linear Shape (`N × K`) | `K_pad` | Weight Bytes | Effective `bpw` | `bounds.md` Target |
|---|---|---:|---:|---:|---:|
| DeepSeek-V2-Lite | `moe_gate_up` (`1408 × 2048`) | 2080 | 622,336 B | **1.7266** | <= 1.74 |
| DeepSeek-V2-Lite | `moe_down` (`2048 × 1408`) | 1440 | 626,688 B | **1.7386** | <= 1.74 |
| DeepSeek-V2-Lite | `attn_o_proj` (`2048 × 2048`) | 2080 | 905,216 B | **1.7266** | <= 1.74 |
| DeepSeek-V2-Lite | `dense_gate_up` (`10944 × 2048`) | 2080 | 4,837,248 B | **1.7266** | <= 1.74 |
| DeepSeek-V2-Lite | `dense_down` (`2048 × 10944`) | 11040 | 4,804,608 B | **1.7149** | <= 1.74 |
| Qwen3-8B | `attn_q_o` (`4096 × 4096`) | 4160 | 3,620,864 B | **1.7266** | <= 1.73 |
| Qwen3-8B | `ffn_gate_up` (`12288 × 4096`) | 4160 | 10,862,592 B | **1.7266** | <= 1.73 |
| Qwen3-8B | `ffn_down` (`4096 × 12288`) | 12320 | 10,723,328 B | **1.7044** | <= 1.73 |
| **Qwen3-8B (weighted)** | All 7 decoder linears/layer | — | 41,500,800 B/layer | **1.7208** | **1.7208** (exact match) |

---

## 4. Copy-Pasteable Apple M1 Run Command

Run on macOS Apple M1 (reports `cold_compile_ms` separately from warm GPU `median_ms` and `effective_gb_s` as structured JSON):

```bash
cd /workspace/custom-algo-lab/arithmetic/bit_serial_ternary_gemm && clang++ -std=c++17 -O3 -fobjc-arc -Wall -Wextra -framework Metal -framework Foundation run_m1_bench.mm -o run_m1_bench && ./run_m1_bench ternary_lut_gemm.metal
```

---

## 5. Hardware Timings (`PENDING_M1`)

Zero hardware numbers are fabricated. All Apple M1 timings remain `PENDING_M1` until executed on the target M1 machine:

| Model | Shape (`N × K`) | `cold_compile_ms` | `M=1` | `M=2` | `M=3` | `M=4` | `M=8` | `M=16` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| DeepSeek-V2-Lite | `1408 × 2048` | `PENDING_M1` | `PENDING_M1` | `PENDING_M1` | `PENDING_M1` | `PENDING_M1` | `PENDING_M1` | `PENDING_M1` |
| DeepSeek-V2-Lite | `2048 × 1408` | `PENDING_M1` | `PENDING_M1` | `PENDING_M1` | `PENDING_M1` | `PENDING_M1` | `PENDING_M1` | `PENDING_M1` |
| DeepSeek-V2-Lite | `2048 × 2048` | `PENDING_M1` | `PENDING_M1` | `PENDING_M1` | `PENDING_M1` | `PENDING_M1` | `PENDING_M1` | `PENDING_M1` |
| DeepSeek-V2-Lite | `10944 × 2048` | `PENDING_M1` | `PENDING_M1` | `PENDING_M1` | `PENDING_M1` | `PENDING_M1` | `PENDING_M1` | `PENDING_M1` |
| DeepSeek-V2-Lite | `2048 × 10944` | `PENDING_M1` | `PENDING_M1` | `PENDING_M1` | `PENDING_M1` | `PENDING_M1` | `PENDING_M1` | `PENDING_M1` |
| Qwen3-8B | `4096 × 4096` | `PENDING_M1` | `PENDING_M1` | `PENDING_M1` | `PENDING_M1` | `PENDING_M1` | `PENDING_M1` | `PENDING_M1` |
| Qwen3-8B | `12288 × 4096` | `PENDING_M1` | `PENDING_M1` | `PENDING_M1` | `PENDING_M1` | `PENDING_M1` | `PENDING_M1` | `PENDING_M1` |
| Qwen3-8B | `4096 × 12288` | `PENDING_M1` | `PENDING_M1` | `PENDING_M1` | `PENDING_M1` | `PENDING_M1` | `PENDING_M1` | `PENDING_M1` |

---

## 6. Linux Verification Results (`./check_static.sh`)

Executed on Linux (`clang++ 19.1.7`) with exit code `0`:
- **CPU reference suite (`test_cpu_ref.cpp`, `-Wall -Wextra -Werror`):** `pass=94 fail=0`
  - Division-free base-3 split `(b * 57) >> 9` & div3 `(b * 171) >> 9` (0..242): `0 errors`
  - Pack/unpack roundtrip (13 aligned/unaligned `K` × 5 patterns): `0 mismatches`
  - Byte accounting & TG budget: max DS `1.7386 bpw <= 1.74`, Qwen weighted `1.7208 bpw`, max TG `11,264 B <= 16,384 B <= 32,768 B`
  - Multi-token TLUT GEMM accuracy (`M = 1, 2, 3, 4, 5, 8, 16, 17`, unaligned `N/K`, adversarial all-0/+1/-1/outlier, DS/Qwen `K = 1408, 2048, 4096`): worst FP32-LUT `abs_err = 4.77e-07`, worst FP16-LUT `abs_err = 2.39e-03` (all pass `atol <= 1e-2, rtol <= 1e-2`)
  - Absmean ternary quantize+pack+unpack (`K=2048` Gaussian): `cos_sim = 0.8885`
- **MSL syntax check (`ternary_lut_gemm.metal`):** `PASS (0 warnings)`
- **Objective-C++ syntax check (`run_m1_bench.mm`):** `PASS (0 warnings)`
