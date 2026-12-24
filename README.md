# m1-local-llm-engine

Standalone, zero-dependency C++17 / Objective-C++ / Apple7 Metal LLM decode engine targeting **60–100 tokens/sec** at 4K context on a base **Apple M1 (16 GB RAM)**.

## Current Status (`CI_MEASURED_M1`, virtualized `macos-15` `VirtualMac2,1`)

- **Matches `mlx-lm`'s warm speed (not yet faster):** across 5 warm alternating pairs, wall-clock medians are **96.40 vs 93.48 tok/s (+3.1%)** on `Qwen2.5-0.5B-Instruct-4bit` and **74.13 vs 78.72 tok/s (-5.8%)** on `Qwen3-0.6B-4bit` (heavily overlapping ranges — statistical ties).
- **Exact parity vs `mlx-lm` in `float32`:** `200/200` greedy tokens match across both models and both prompts, and full-vocab step-0 logit `rel_l2` passes `<= 0.005` on both (`2.493e-3` on Qwen2.5, `1.300e-3` on Qwen3; `50/50` teacher-forced steps `<= 0.005`).
- **VM ceiling:** the 1 GiB streaming probe (`m1_bandwidth_probe`) sustains `41.56 GB/s` GPU on `VirtualMac2,1`, and `macos-15` caps GPU-wireable RAM at `4.50 GiB` — so bare-metal speed, `Qwen3-8B`, and MoE models (`DeepSeek-V2-Lite`) cannot be measured on CI.

## Help Test on a Physical 16 GB Apple Silicon Mac

Have an M1 (especially a base **2020 M1 16 GB** MacBook Air/Pro or Mac mini) or another Apple Silicon Mac? We'd love real bare-metal numbers!

```bash
git clone https://github.com/smallsci-create/m1-local-llm-engine.git
cd m1-local-llm-engine
./tools/bench_bare_metal_mac.sh --download-missing
```

This builds the engine in an isolated directory, runs the 1 GiB Metal bandwidth probe, benchmarks `Qwen2.5-0.5B-Instruct-4bit` and `Qwen3-0.6B-4bit` warm alternating against `mlx-lm` (pass `--models qwen25-0.5b,qwen3-0.6b,qwen3-8b` if you want to include `Qwen3-8B-4bit`), and writes `bare_metal_report.md` and `bare_metal_report.json`.

Paste the generated `bare_metal_report.md` into the open **Call for Bare-Metal Apple Silicon Benchmarks** issue!
