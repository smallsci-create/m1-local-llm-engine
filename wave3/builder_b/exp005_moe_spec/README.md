# EXP-005 — MoE-Spec verification-time expert budgeting (Builder B, Structural)

| Field | Value |
|---|---|
| EXP_ID | EXP-005 |
| Family | conditional/routing |
| Builder | B |
| Bottleneck | decode |
| Hypothesis | MoE-Spec verification-time expert budgeting on an MoE target with speculative draft tokens (K verified in parallel): cap the union of routed experts loaded across K draft tokens at C = ceil(1.4*k) using top-score/frequency union budgeting, avoiding the 2.45-2.9x expert-union DRAM byte blow-up that turns naive MoE speculation into a slowdown on Apple M1. |
| Kill criteria (queue.tsv, verbatim) | kill if MoE-Spec speedup over the non-speculative MoE target is < 1.10x at 4K, or if budgeted verification changes greedy output beyond the M4 fidelity floor |
| Budget | 45min build / 10min run |
| Source ref | https://arxiv.org/abs/2602.16052 |
| Hardware | Apple7 M1, 8-core GPU, 32 KB threadgroup memory, SIMD width 32, 68.25 GB/s spec, ~55 GB/s sustained |
| Pinned ruler | mlx==0.33.0, mlx-lm==0.32.2, mlx-community/DeepSeek-V2-Lite-Chat-4bit-mlx @ a33a8ad64477b9ca7a65b6dc1d8c06c997f87216 |
| M1 timings | **PENDING_M1** (no M1 measurement has been run; nothing below is a measured tok/s) |

## Files
- `moe_spec_budget.py` — bytes/token + expert-union roofline math; budgeting algorithm (prob_sum, frequency, position_priority, position_priority_frequency; substitute / truncate coverage); kernel-equivalent `compact_dispatch`; greedy and stochastic speculative verification; NumPy SwiGLU MoE reference comparing (a) sequential K=1, (b) naive K-token verification, (c) C-capped MoE-Spec verification.
- `moe_spec_router.metal` — Apple7 MSL kernel `moe_spec_budget_dispatch`: fused router probabilities, natural top-k, union scoring, C-budget selection, constrained re-routing + renormalization, expert-major prefix-sum dispatch table. One threadgroup of 256 threads per MoE layer; K<=8, E<=256, k<=16, C<=32. Threadgroup memory = **28,448 B < 32,768 B**.
- `_msl_syntax_check.h` — MSL stand-ins so the kernel can be syntax-checked with clang++ on Linux.
- `bench_m1.py` — macOS runner; `--dry-run` (automatic on non-Darwin) prints header, math, `STATUS: PENDING_M1`.
- `test_moe_spec.py` — CPU correctness suite (unittest).

## Algorithm notes
- Window convention: position 0 = anchor token (last committed token). Its output predicts the next committed token, so it must be exact for greedy speculative decoding to stay lossless at the anchor. Positions 1..K-1 hold drafts.
- **position_priority** (default): the anchor's natural top-k experts are placed in the budget first (C >= k), the remaining C-k slots go to the highest aggregate-probability experts of the naive union. Plain probability-sum ranking (paper eq. 5) can drop an anchor expert; the test suite documents this.
- If the naive union already fits in C, the selected set is the naive union, so verification is identical to naive.
- substitute: each position takes its top-k experts inside the budget; truncate: missing experts are dropped.
- DeepSeek-V2-Lite uses softmax routing with norm_topk_prob=false (raw probabilities as weights); Ling-mini-2.0 uses sigmoid routing with norm_topk_prob=true and routed_scaling_factor 2.5 (selection-only expert bias supported).
- Budgeting is applied per layer from that layer's router outputs of the current forward, so it is causal within the forward pass; positions 1..K-1 are lossy, position 0 is exact.

## Bytes/token math (modeled; exact parameter counts from the HF configs, 4.5 bpw, FP16 KV @ 4K)
```
EXP-005 | family=conditional/routing | builder=B | bottleneck=decode
kill_criteria: kill if MoE-Spec speedup over the non-speculative MoE target is < 1.10x at 4K, or if budgeted verification changes greedy output beyond the M4 fidelity floor
== DeepSeek-V2-Lite 16B-A2.4B: E=64 routed, k=6, C=ceil(1.4*6)=9, MoE layers=26 (+1 dense)
   total params (incl. embedding) = 15.706 B; one routed expert = 8.651 M params = 4.866 MB @ 4.5 bpw
   always-read params/forward (lm_head + attn + shared + routers + dense) = 1.102 B = 0.6198 GB; routed @K=1 = 1.350 B; FP16 KV @4K = 127.4 MB
   bytes/token K=1 = 1.5063 GB -> modeled ceiling @55 GB/s = 36.5 tok/s | measured non-spec tok/s: PENDING_M1
   K | E[U] unif | E[U] loc | naive bytes GB (unif/loc) | naive blow-up (unif/loc) | MoE-Spec<=C bytes GB | MoE-Spec blow-up
   2 |    11.44 |   10.13 | 2.1943 / 2.0286 | 1.457x / 1.347x | 1.8859 | 1.252x
   3 |    16.37 |   13.96 | 2.8177 / 2.5137 | 1.871x / 1.669x | 1.8859 | 1.252x
   4 |    20.83 |   17.52 | 3.3827 / 2.9642 | 2.246x / 1.968x | 1.8859 | 1.252x
   5 |    24.88 |   20.83 | 3.8947 / 3.3827 | 2.586x / 2.246x | 1.8859 | 1.252x
   6 |    28.55 |   23.90 | 4.3588 / 3.7714 | 2.894x / 2.504x | 1.8859 | 1.252x
   8 |    34.88 |   29.41 | 5.1604 / 4.4678 | 3.426x / 2.966x | 1.8859 | 1.252x
   modeled effective speedup vs non-spec MoE (tau / (byte_blowup + 0.05*(K-1) draft cost)); MODELED, not measured:
   K | alpha | tau | naive unif | naive loc | MoE-Spec cap | MoE-Spec cap (loc) | dense-like upper
   2 | 0.6 | 1.600 | 1.062x | 1.146x | 1.229x | 1.229x | 1.524x
   2 | 0.7 | 1.700 | 1.128x | 1.217x | 1.306x | 1.306x | 1.619x
   2 | 0.8 | 1.800 | 1.195x | 1.289x | 1.383x | 1.383x | 1.714x
   3 | 0.6 | 1.960 | 0.995x | 1.108x | 1.450x | 1.450x | 1.782x
   3 | 0.7 | 2.190 | 1.111x | 1.238x | 1.620x | 1.620x | 1.991x
   3 | 0.8 | 2.440 | 1.238x | 1.380x | 1.805x | 1.805x | 2.218x
   4 | 0.6 | 2.176 | 0.908x | 1.027x | 1.552x | 1.552x | 1.892x
   4 | 0.7 | 2.533 | 1.057x | 1.196x | 1.807x | 1.807x | 2.203x
   4 | 0.8 | 2.952 | 1.232x | 1.394x | 2.106x | 2.106x | 2.567x
   5 | 0.6 | 2.306 | 0.828x | 0.943x | 1.588x | 1.588x | 1.921x
   5 | 0.7 | 2.773 | 0.996x | 1.134x | 1.910x | 1.910x | 2.311x
   5 | 0.8 | 3.362 | 1.207x | 1.375x | 2.315x | 2.315x | 2.801x
   6 | 0.6 | 2.383 | 0.758x | 0.866x | 1.587x | 1.587x | 1.907x
   6 | 0.7 | 2.941 | 0.936x | 1.068x | 1.958x | 1.958x | 2.353x
   6 | 0.8 | 3.689 | 1.174x | 1.340x | 2.456x | 2.456x | 2.951x
   8 | 0.6 | 2.458 | 0.651x | 0.741x | 1.534x | 1.534x | 1.821x
   8 | 0.7 | 3.141 | 0.832x | 0.947x | 1.961x | 1.961x | 2.327x
   8 | 0.8 | 4.161 | 1.102x | 1.255x | 2.598x | 2.598x | 3.082x
   M1 measured tok/s (non-spec / naive spec / MoE-Spec): PENDING_M1 / PENDING_M1 / PENDING_M1

== inclusionAI/Ling-mini-2.0 16B-A1.4B: E=256 routed, k=8, C=ceil(1.4*8)=12, MoE layers=19 (+1 dense)
   total params (incl. embedding) = 16.256 B; one routed expert = 3.146 M params = 1.769 MB @ 4.5 bpw
   always-read params/forward (lm_head + attn + shared + routers + dense) = 0.633 B = 0.3560 GB; routed @K=1 = 0.478 B; FP16 KV @4K = 167.8 MB
   bytes/token K=1 = 0.7927 GB -> modeled ceiling @55 GB/s = 69.4 tok/s | measured non-spec tok/s: PENDING_M1
   K | E[U] unif | E[U] loc | naive bytes GB (unif/loc) | naive blow-up (unif/loc) | MoE-Spec<=C bytes GB | MoE-Spec blow-up
   2 |    15.75 |   13.84 | 1.0533 / 0.9889 | 1.329x / 1.247x | 0.9272 | 1.170x
   3 |    23.26 |   19.53 | 1.3057 / 1.1805 | 1.647x / 1.489x | 0.9272 | 1.170x
   4 |    30.53 |   25.10 | 1.5502 / 1.3676 | 1.956x / 1.725x | 0.9272 | 1.170x
   5 |    37.58 |   30.53 | 1.7871 / 1.5502 | 2.254x / 1.956x | 0.9272 | 1.170x
   6 |    44.40 |   35.84 | 2.0166 / 1.7286 | 2.544x / 2.181x | 0.9272 | 1.170x
   8 |    57.42 |   46.08 | 2.4543 / 2.0728 | 3.096x / 2.615x | 0.9272 | 1.170x
   modeled effective speedup vs non-spec MoE (tau / (byte_blowup + 0.05*(K-1) draft cost)); MODELED, not measured:
   K | alpha | tau | naive unif | naive loc | MoE-Spec cap | MoE-Spec cap (loc) | dense-like upper
   2 | 0.6 | 1.600 | 1.161x | 1.233x | 1.312x | 1.312x | 1.524x
   2 | 0.7 | 1.700 | 1.233x | 1.310x | 1.394x | 1.394x | 1.619x
   2 | 0.8 | 1.800 | 1.306x | 1.387x | 1.476x | 1.476x | 1.714x
   3 | 0.6 | 1.960 | 1.122x | 1.233x | 1.544x | 1.544x | 1.782x
   3 | 0.7 | 2.190 | 1.254x | 1.378x | 1.725x | 1.725x | 1.991x
   3 | 0.8 | 2.440 | 1.397x | 1.535x | 1.922x | 1.922x | 2.218x
   4 | 0.6 | 2.176 | 1.033x | 1.160x | 1.649x | 1.649x | 1.892x
   4 | 0.7 | 2.533 | 1.203x | 1.351x | 1.919x | 1.919x | 2.203x
   4 | 0.8 | 2.952 | 1.402x | 1.574x | 2.237x | 2.237x | 2.567x
   5 | 0.6 | 2.306 | 0.939x | 1.070x | 1.683x | 1.683x | 1.921x
   5 | 0.7 | 2.773 | 1.130x | 1.287x | 2.025x | 2.025x | 2.311x
   5 | 0.8 | 3.362 | 1.370x | 1.560x | 2.454x | 2.454x | 2.801x
   6 | 0.6 | 2.383 | 0.853x | 0.981x | 1.679x | 1.679x | 1.907x
   6 | 0.7 | 2.941 | 1.053x | 1.210x | 2.072x | 2.072x | 2.353x
   6 | 0.8 | 3.689 | 1.321x | 1.518x | 2.599x | 2.599x | 2.951x
   8 | 0.6 | 2.458 | 0.713x | 0.829x | 1.617x | 1.617x | 1.821x
   8 | 0.7 | 3.141 | 0.912x | 1.059x | 2.067x | 2.067x | 2.327x
   8 | 0.8 | 4.161 | 1.208x | 1.404x | 2.738x | 2.738x | 3.082x
   M1 measured tok/s (non-spec / naive spec / MoE-Spec): PENDING_M1 / PENDING_M1 / PENDING_M1
```

Notes on the math:
- DeepSeek-V2-Lite: one routed expert = 3*2048*1408 = 8.651 M params = 4.866 MB at 4.5 bpw. Always-read part per forward = 1.102 B params (lm_head, MLA attention, 2 shared experts, routers, 1 dense layer). Modeled non-spec ceiling at 55 GB/s is 36.5 tok/s; the Wave 2 survey figure is 18.3 tok/s at 4K, so the ceiling is optimistic (it assumes 100% of 55 GB/s).
- Ling-mini-2.0: shape-derived FP16 KV at 4K is 167.8 MB (20 layers x 2 x 4 KV heads x 128 x 2 B x 4096). EXP-001 in queue.tsv lists 47 MB; this prototype uses the config-derived value. Ling bytes/token here = 0.793 GB (queue: ~0.88 GB incl. overhead).
- The hypothesis text cites a 2.45-2.9x byte blow-up. Under uniform routing the modeled whole-forward blow-up reaches 2.59x (DeepSeek, K=5) and 2.54x (Ling, K=6); the expert-count ratio E[U]/k is larger (3.5x-4.7x).
- Speedups are MODELED ceilings: tau / (byte_blowup + 0.05*(K-1)), bandwidth-bound, no kernel overheads. Budgeted verification is charged the full C experts (upper bound).

## CPU diagnostic worth flagging (not an M4 verdict)
On a randomly initialized tiny 3-layer MoE LM (CPU), naive greedy speculation reproduces the non-speculative greedy output exactly, but C=ceil(1.4k) budgeted verification changes later-position outputs heavily on that random model (greedy token match ~0.24 for the DeepSeek shape and ~0.02 for the Ling shape over 96 tokens; per-position draft-argmax agreement ~0.91 and ~0.44). Random experts are not representative of trained MoEs, but the fidelity half of the kill criterion must be measured on the real checkpoint on the M1.

## Reproduction
Linux CPU verification:
```
cd /workspace/wave3/builder_b/exp005_moe_spec
python3 -m py_compile moe_spec_budget.py bench_m1.py test_moe_spec.py
python3 test_moe_spec.py
python3 bench_m1.py --dry-run
clang++ -std=c++17 -fsyntax-only -Wall -Wextra -Wno-unknown-attributes -x c++ moe_spec_router.metal
```

macOS Apple M1:
```
cd /workspace/wave3/builder_b/exp005_moe_spec
python3 -m venv .venv && source .venv/bin/activate
pip install "mlx==0.33.0" "mlx-lm==0.32.2" numpy
python3 test_moe_spec.py
python3 bench_m1.py --runs 3 --gen-tokens 128 --gamma 3 --scoring position_priority --policy substitute
```
The M1 run checks the Metal kernel against the NumPy reference, measures greedy non-speculative decode at 4K, and runs 4K self-speculative decoding (prompt-lookup n-gram drafter, gamma=3 -> K=4) as naive MoE speculation and as MoE-Spec with C=9. The MoE routing is changed by a runtime monkeypatch of `DeepseekV2MoE.__call__` (package files are not modified); the budgeting decision currently round-trips router probabilities through NumPy, so the M1 tok/s of the patched path includes that overhead. The fused Metal kernel is compiled and checked but is not yet wired into the patched forward.
