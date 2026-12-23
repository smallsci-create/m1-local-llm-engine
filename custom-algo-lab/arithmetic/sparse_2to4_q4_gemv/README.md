# Custom 2:4 Structured Sparse Q4G64 Metal GEMV (3.50 bpw)

Wave 5 Module A2, **AL-2 Priority #2**. Target: Apple7 M1 (metal2.4), decoder linears of DeepSeek-V2-Lite and Qwen3-8B.
A1 status of mechanism #2: SURVIVE (bounds.md §4.2). Caps: DS 16.8% / 12.5%, Qwen 23.5% / 21.7% (2K / 4K).

## Mechanism

M1 has **no hardware 2:4 sparse support**, so the only speed lever is **fewer weight bytes** (decode GEMV is bandwidth-bound), provided the ALU/gather overhead stays small.

**28-byte block = 64 original weights = 16 groups of 4** (`Sparse2to4Q4G64Block`, `static_assert(sizeof == 28)`):

| offset | field | content | bits / original weight |
|---|---|---|---|
| 0..1 | FP16 `scale` | MLX Q4G64 affine scale | 0.5 (with bias) |
| 2..3 | FP16 `bias` | MLX Q4G64 affine bias | |
| 4..11 | `idx[8]` | 16 groups x 4 bits; nibble `g` = `idx0 \| (idx1 << 2)`, `0 <= idx0 < idx1 <= 3`; low nibble of `idx[g/2]` = even `g` | 1.0 |
| 12..27 | `qs[16]` | 32 kept 4-bit values; `qs[g]` holds both kept values of group `g` (low nibble = value at `idx0`, high = value at `idx1`) | 2.0 |
| | **total** | **28 B / 64** | **3.50 bpw exactly** |

Because `qs[g]` holds exactly one group's pair, a group costs one byte load of values plus a 4-bit index nibble.

**Semantics.** Kept weight `w = scale*q + bias` (q in 0..15, same affine convention as `engine/q4_types.h` `Q4G64Block`); pruned weight is **exactly 0** (the bias is *not* applied to pruned positions, so `acc_x` sums `x` only at kept positions). Packer: keep the 2 largest `|w|` per group of 4 (ties -> lower index), then MLX-style affine Q4 over the 32 kept values (`scale=(max-min)/15`, `bias=min`), stored as FP16. Scale/bias are per 64 **original** weights (pinned 3.50 bpw layout; the 3.25 bpw alternative in bounds.md is not used).

**Factored FMA.** Per 64-weight block: `acc_q = Σ q·x[idx]`, `acc_x = Σ x[idx]` over the 32 kept values, then one `row_acc += scale*acc_q + bias*acc_x` (= `fma(scale, acc_q, bias*acc_x)`). No per-weight dequantization.

**Branchless gather.** `idx0 = meta & 3`, `idx1 = (meta >> 2) & 3`; the 4 activations of the group are read as a `float4` from threadgroup memory and the two kept ones are picked by a 2-level `select` tree (`s24_sel4`). No data-dependent branch, no divergence. No atomics, no shuffles inside the K loop; one `simd_sum` per row at the end.

**Kernel structure.** Threadgroup `(32, 4)` = 4 simdgroups, one output row per simdgroup (4 rows/TG), `grid = (ceil(M/4), 1, Mb)`. `x` (FP16) is staged into threadgroup memory in K-tiles; all 4 rows of the TG reuse it. Each lane owns whole blocks (`j = lane, lane+32, ...`), so adjacent lanes read adjacent 28-byte blocks. Tail rows are clamped to row 0 for loads (uniform control flow, barriers never skipped). `K` not a multiple of 64 is zero-padded to `Kp` (weights and `x`).

| kernel | use | threadgroup memory |
|---|---|---|
| `sparse_2to4_q4_gemv_f16` | primary decode, M = 1 | 4096 floats = **16384 B** (tile = 64 blocks x 64 weights) |
| `sparse_2to4_q4_gemm_mb4_f16` | optional small batch Mb = 1..4 (grid.z = batch row) | 4 x 1024 floats = **16384 B** (tile = 16 blocks per row) |

Both are 16 KB <= 32 KB Apple7 limit. (A 4096-float tile per batch row x 4 rows would be 64 KB, hence the smaller tile in the batch kernel.) The batch kernel re-reads weights per batch row; it is a correctness path, not a tuned GEMM.

## Byte accounting vs dense Q4G64 and bounds.md

| format | bytes / 64 original weights | bpw | vs Q4G64 |
|---|---|---|---|
| Dense MLX Q4G64 (`Q4G64Block`) | 36 (32 payload + 2 scale + 2 bias) | 4.50 | — |
| **2:4 sparse Q4G64 (this)** | **28** (16 kept + 8 index + 4 scale/bias) | **3.50** | **ratio 0.7778, −22.22%** |

bounds.md §4.2 pins exactly this: 2.0 + 1.0 + 0.5 = 3.50 bpw, 22.2222% fewer linear bytes, caps DS 16.8% / 12.5% and Qwen 23.5% / 21.7%. These caps assume unchanged achieved bandwidth; the extra index-gather ALU work could eat part of the gain, which only an M1 run can show.

Per-shape weight bytes (from the CPU test / harness, K padded to a multiple of 64):

| model | shape (M x K) | sparse bytes | dense Q4G64 bytes | saved |
|---|---|---|---|---|
| DeepSeek-V2-Lite | 2048x1408 | 1,261,568 | 1,622,016 | 22.22% |
| DeepSeek-V2-Lite | 1408x2048 | 1,261,568 | 1,622,016 | 22.22% |
| DeepSeek-V2-Lite | 2048x2048 | 1,835,008 | 2,359,296 | 22.22% |
| DeepSeek-V2-Lite | 2048x10944 | 9,805,824 | 12,607,488 | 22.22% |
| Qwen3-8B | 4096x4096 | 7,340,032 | 9,437,184 | 22.22% |
| Qwen3-8B | 4096x12288 | 22,020,096 | 28,311,552 | 22.22% |
| Qwen3-8B | 12288x4096 | 22,020,096 | 28,311,552 | 22.22% |

**Quality caveat (not tested here):** the tests use synthetic Gaussian weights. Whether magnitude 2:4 pruning of real decoder weights keeps dPPL / D_KL within the A5 limits is unmeasured and belongs to the quality gate; 2:4 on already-4-bit weights is lossy.

## Files

| file | purpose |
|---|---|
| `sparse_2to4_q4.h` | block struct, packer (2:4 + affine Q4), dequantizer, dense / naive / factored CPU references, invariant checker |
| `sparse_2to4_q4_gemv.metal` | Apple7 M1 kernels (M=1 and Mb<=4) |
| `run_m1_bench.mm` | macOS M1 host harness: cold-compile timer, correctness vs CPU, byte accounting, warm timing |
| `test_cpu_ref.cpp` | Linux CPU correctness & byte-accounting suite |
| `check_static.sh` | runs the CPU suite + static MSL / ObjC++ syntax checks + TG-memory budget check |
| `_verify_stubs/msl_shim_ext.h` | Linux-only shim extension (adds `float4`, `uint3`, `fma`) on top of Builder A's read-only `msl_shim.h` |
| `cpu_test_output_linux.txt`, `static_check_output_linux.txt` | captured Linux outputs |

## Run on the M1 (one command; cold compile reported separately)

```bash
cd /workspace/custom-algo-lab/arithmetic/sparse_2to4_q4_gemv && clang++ -std=c++17 -O3 -fobjc-arc -Wall -Wextra -framework Metal -framework Foundation run_m1_bench.mm -o run_m1_bench && ./run_m1_bench sparse_2to4_q4_gemv.metal | tee m1_bench_output.txt
```

Output lines: `S24Q4|COLD_COMPILE|library_ms=..|pipeline_ms=..|total_ms=..` (first compile in the process; the OS shader cache can warm it), `S24Q4|PIPELINE|...staticThreadgroupMemoryLength` (expect 16384), `S24Q4|BYTES|...`, `S24Q4|CHECK|...` (atol 1e-2, rtol 1e-2 vs CPU factored and dense-dequant references, shapes of both models, Mb = 1..4), `S24Q4|WARM_TIMING|...gpu_ms_per_dispatch`. `--quick` uses 5 timing iterations; `--iters N` sets them. The harness does not run a dense Q4 baseline, so speedup vs dense stays `PENDING_M1`. Note: `newLibraryWithSource` compile time includes pipeline creation only in `total_ms`; cold compile is separate from warm dispatch.

Linux check: `./check_static.sh`

## Linux CPU test & static check results (this box, 2026-12-23)

- `test_cpu_ref`: **86 passed, 0 failed** (`RESULT pass=86 fail=0`).
- `sizeof(Sparse2to4Q4G64Block) = 28` → 3.5000 bpw; components 16 + 8 + 4 B = 2.00 + 1.00 + 0.50 bpw.
- 2:4 invariant (exactly one canonical pair `0 <= i0 < i1 <= 3` per group of 4) holds in every group of all 7 model shapes (up to 12.6 M groups per shape); stored indices equal the top-2 |w| selection; pruned positions dequantize to exactly 0.
- Factored-FMA vs dense dequantized reference (FP64), model shapes:
  - FP32 activations: max abs error **3.927e-06**, max rel error **5.503e-04** (rel. measured where |ref| > 1e-3).
  - FP16 activations: max abs error **3.883e-06**, max rel error **2.340e-04**.
  - naive sparse vs dense: max abs 2.641e-07.
  - Pass criterion used: `|a-b| <= atol + rtol*|ref|` with atol = rtol = 1e-5 (FP32) and 1e-2 (FP16). Absolute errors are all below 1e-5; the largest *relative* error (5.5e-4) occurs on near-zero outputs and is a summation-order effect.
- Edge cases passed: all-zero weights, negative scale / negative bias overrides, activations x1e3 and x1e-3, unaligned K = 100 and 10946, K = 4, M = 1, M = 17, constant weights, ties, large dynamic range; small-batch Mb = 1..4.
- Kept-value reconstruction error <= 0.5000 x scale.
- Static: MSL syntax check PASS (0 warnings); ObjC++ harness syntax check PASS (0 warnings); TG memory 16384 B / 16384 B <= 32768 B; `STATIC_CHECK_OVERALL: PASS`.
- Not run: anything on the Apple M1 (no Metal runtime on this Linux box). The Metal kernels are syntax-checked only, not executed or validated against the CPU on a GPU.

## Provenance

```text
origin = CUSTOM
mechanism_novel = YES
hardware_timings = PENDING_M1
```

| metric | value |
|---|---|
| cold-compile time (M1) | PENDING_M1 |
| warm GPU ms / dispatch, all shapes | PENDING_M1 |
| effective GB/s | PENDING_M1 |
| speedup vs dense MLX Q4G64 GEMV | PENDING_M1 |
| decode tok/s | PENDING_M1 |

No EXP was registered and `queue.tsv` was not modified. `/workspace/custom-algo-lab/heldout/` was not accessed.
