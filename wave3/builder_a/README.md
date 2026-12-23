# Wave 3 Builder A (Algebraic) — EXP-010 and EXP-008 prototypes

Two pre-registered decode-bandwidth experiments from `/workspace/queue.tsv` (both routed to Builder A).
Status of both: prototype built, CPU reference verified on this Linux box, **M1 run PENDING_M1**.
No M1 tok/s has been measured; nothing here writes gate lines (that is the Referee's job).

| ID | family | bottleneck | format | effective bpw (stored) | kill criteria (queue.tsv) | status |
|---|---|---|---|---|---|---|
| EXP-010 | bit-level | decode | ternary {-1,0,+1}, 5 trits/byte base-3, FP16 scale / 160 weights | 34 B / 160 = 1.700 bpw (1.70–1.74 bpw per tensor incl. K padding) | kill if < +3 tok/s decode at 4K, or if dPPL > +3% vs 4-bit baseline (quality kill takes precedence) | PENDING_M1 |
| EXP-008 | lookup/LUT | decode | 2-bit T-MAC bitplane LUT GEMV, FP16 scale + zero / 128 weights | 36 B / 128 = 2.25 bpw (symmetric 34 B = 2.125 bpw) | kill if < +2 tok/s decode at 4K, or if the LUT kernel's effective DRAM bandwidth is < 80% of the MLX 4-bit GEMV bandwidth | PENDING_M1 |

## EXP-010 — ternary_gemv_q1_58
- Byte = d0 + 3 d1 + 9 d2 + 27 d3 + 81 d4, d = t + 1, byte in 0..242. Group = 160 weights = 32 B = 8 uint32; one simdgroup (32 lanes) per output row, lane l loads byte l of each group (coalesced), decodes 5 trits branchlessly (/3 and multiply-subtract), FP32 accumulation, `simd_sum`. No threadgroup memory.
- K is padded to a multiple of 160 with zero trits (x zero-padded): 4096→4160, 12288→12320, 2048→2080, 1408→1440, 10944→11040.
- The bench also has an FP16 GEMV baseline with the same launch geometry for a kernel-bandwidth comparison.

## EXP-008 — lut_gemv_2bit_tmac
- q in {0..3}, w = scale·q + zero. Bitplanes b0 (LSB) and b1 (MSB) packed as nibbles: 16 B per plane per 128-weight group.
- Threadgroup builds `lut[256][16]` half = 8192 B for a K_TILE of 1024 inputs, plus 8 float group sums (32 B) = **8224 B static threadgroup memory**, under the 9.2 KiB (9420 B) 3-threadgroups/core threshold. The bench prints `staticThreadgroupMemoryLength` and checks it.
- 8 simdgroups (256 threads) per threadgroup, one output row each; lane l looks up nibble l of each group: `lut[g][n0] + 2·lut[g][n1]`; `simd_sum`; lane 0 adds scale·p + zero·Σx.
- Symmetric mode is stored as zero = −2·scale; the 2.125 bpw figure assumes a layout that drops the zero (not separately implemented).
- K padded to a multiple of 128 (only DeepSeek dense down_proj, K=10944→11008). The kernel's K argument is K_pad.

## Bytes/token (4K context, FP16 KV; embeddings + lm_head kept at MLX 4-bit = 4.5 bpw)

Assumptions: Qwen3-8B = 36 layers, h 4096, inter 12288, 8 KV heads × 128, vocab 151936 (same as hf1_forager/baseline_math.py; MLX 4-bit baseline 5.2111 GB/token).
DeepSeek-V2-Lite = 27 layers (1 dense + 26 MoE), MLA (q 3072×2048, kv_a 576×2048, kv_b 4096×512, o 2048×2048), dense MLP 10944, 64 routed experts top-6 + 2 shared experts of 1408, vocab 102400; active linear weights read per token 2,241,593,344; router kept FP16; MLA KV = 27 × 576 × 2 B × 4096.

| EXP | model | linear bytes | bpw on read weights | bytes/token | MLX 4-bit baseline | ratio | modeled ceiling @55 GB/s |
|---|---|---|---|---|---|---|---|
| EXP-010 | Qwen3-8B | 1,494,024,192 | 1.7208 | 2.7981 GB | 5.2111 GB | 1.862× | 19.66 tok/s |
| EXP-010 | DeepSeek-V2-Lite | 493,554,304 | 1.7614 | 0.8569 GB | 1.6242 GB | 1.896× | 64.19 tok/s |
| EXP-008 asym | Qwen3-8B | 1,953,497,088 | 2.2500 | 3.2576 GB | 5.2111 GB | 1.600× | 16.88 tok/s |
| EXP-008 asym | DeepSeek-V2-Lite | 636,342,272 | 2.2710 | 0.9997 GB | 1.6242 GB | 1.625× | 55.02 tok/s |
| EXP-008 sym | Qwen3-8B | 1,844,969,472 | 2.1250 | 3.1491 GB | 5.2111 GB | 1.655× | 17.47 tok/s |
| EXP-008 sym | DeepSeek-V2-Lite | 601,368,576 | 2.1462 | 0.9647 GB | 1.6242 GB | 1.684× | 57.01 tok/s |

"modeled ceiling" = 55 GB/s ÷ bytes/token, a roofline bound, **not** a measurement. M1 tok/s = PENDING_M1.
EXP-010 Qwen math: 1,494,024,192 + 700,121,088 (emb+lm_head) + 603,979,776 (KV) = 2,798,125,056 B.
The queue's ~2.82 GB estimate assumed a flat 1.75 bpw; this packing gives 2.798 GB.

Quality caveat: the tests here use random Gaussian weights with naive ternarization / 2-bit quantization (cosine vs FP32 output ≈ 0.88–0.91). The dPPL kill criteria need real checkpoints on the M1 and are not evaluated here.

## macOS M1 build & run
```bash
cd /workspace/wave3/builder_a/exp010_ternary_bitplane   # or copy the folder to the Mac
clang++ -std=c++17 -O3 -fobjc-arc -Wall -Wextra -framework Metal -framework Foundation exp010_bench.mm -o exp010_bench
./exp010_bench exp010_ternary_gemv.metal            # add --quick for a shorter timing run
python3 exp010_ref.py

cd /workspace/wave3/builder_a/exp008_lut_gemv
clang++ -std=c++17 -O3 -fobjc-arc -Wall -Wextra -framework Metal -framework Foundation exp008_bench.mm -o exp008_bench
./exp008_bench exp008_lut_gemv.metal
python3 exp008_ref.py
```
Bench output lines: `EXP-0xx|DEVICE`, `|PIPELINE` (staticThreadgroupMemoryLength, maxTotalThreadsPerThreadgroup, threadExecutionWidth), `|FORMAT`, `|CORRECTNESS`, `|KERNEL_TIMING`, `|MOE_STEP` (6-expert looped, and fused gate+up of 6 experts = 16896×2048), `|SUMMARY`.
The KERNEL_TIMING lines are kernel-only GPU times for whatever device runs them; model tok/s stays PENDING_M1.
EXP-008's 80%-of-MLX-4-bit-bandwidth kill check needs a separate MLX 4-bit GEMV bandwidth measurement on the M1; the bench's FP16 baseline is only a proxy.

## Verification on this box (Linux, clang 19.1.7, numpy 2.5.5)
`/workspace/m1_instrumentation/_verify/` (msl_shim.h, stubs/) does not exist on this box, so equivalent shims were written under `_verify_stubs/` (msl_shim.h, Foundation/Foundation.h, Metal/Metal.h). `/workspace/m1_instrumentation/` was not modified.
```bash
cd /workspace/wave3/builder_a && bash check_static.sh
python3 exp010_ternary_bitplane/exp010_ref.py
python3 exp008_lut_gemv/exp008_ref.py
```
Results (exit codes):
- `bash check_static.sh` -> exit 0: py_compile PASS; both .metal PASS (0 warnings); both .mm PASS (0 warnings). Output: `static_check_output_linux.txt`.
- `python3 -m py_compile` on both refs -> exit 0.
- `python3 exp010_ternary_bitplane/exp010_ref.py` -> exit 0, `EXP-010|SUMMARY|status=PASS|failures=0`. Exhaustive pack/unpack of all 243 codes bit-exact; 8 shapes PASS; kernel-sim vs FP64 dequant max|err|/rms 3.3e-7..6.3e-7; 6-expert MoE step (18 GEMVs) worst 5.1e-7. Full output: `exp010_ternary_bitplane/exp010_ref_output_linux.txt`.
- `python3 exp008_lut_gemv/exp008_ref.py` -> exit 0, `EXP-008|SUMMARY|status=PASS|failures=0`. Bitplane pack roundtrip PASS; FP32 LUT math vs direct dequant exact (0.00e+00) on all 16 shape/mode runs; half-LUT kernel simulation vs direct max|err|/rms 2.0e-3..3.4e-3 (tolerance 5e-3, FP16 table rounding); 6-expert step worst 2.35e-3. Full output: `exp008_lut_gemv/exp008_ref_output_linux.txt`.
- The .mm runners were only syntax-checked (no Metal runtime on Linux); they have not been executed. GPU-vs-CPU results are PENDING_M1.
