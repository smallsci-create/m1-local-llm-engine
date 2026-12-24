# EXPERIENCE.md: evidence-gated lessons for the M1 local LLM engine

Each entry has four lines: what failed, the evidence, the rule, and the test that enforces it. Entries are append-only. `experience-ci/check_experience.py` fails if an existing entry is changed or deleted.

## 1. `ternary_160` pipeline-name typo

- **What failed:** `engine_host.mm` looked up the Metal pipeline `"ternary_g160_gemv_f16"`, but the kernel in `ternary_gemv_apple7.metal` is `ternary_160_gemv_f16`. On M1 CI the A/B hook died with `ERROR: Kernel function 'ternary_g160_gemv_f16' not found`.
- **Evidence:** GitHub Actions Run 51464983764 at commit `a14bbab194ca5725d8d43aa321334da54b952b29`, log `ci_results/run_51464983764/CI_MEASURED_M1-engine-51464983764/logs/09b_ternary_vs_q4.txt`. Fixed in commit `6c8d53efa37d0c8d3e19e93cb88cd259c2eb95c5`; Run 51466169935 then emitted the `ternary_vs_q4` lines (`ci_results/run_51466169935/CI_MEASURED_M1-engine-51466169935/logs/09b_ternary_vs_q4.txt`).
- **Rule:** Every pipeline name passed to `make_pipeline` must exactly match a `kernel void` declared in `engine/*.metal`. `ternary_g160` is only an A/B variant label, never a kernel name.
- **Enforced by:** `python3 experience-ci/check_experience.py` (rule R1: host pipeline names vs declared kernels), plus the M1 CI step "(b) M1 CI A/B hooks" in `.github/workflows/m1-ci.yml`, which fails on `RAN_FAIL`.

## 2. Naive per-group Q8 KV on real outlier channels

- **What failed:** The native symmetric per-32 `Q8_G32` KV cache broke real-weight logit parity on Qwen2.5-0.5B-Instruct-4bit: step-0 `rel_l2 = 1.166300e-01` (top-5 not exact) vs the NumPy FP32 reference, while FP32 KV gave `rel_l2 = 1.800456e-03`. A K/V ablation put the damage on quantized K (`Q8_K+FP32_V` `rel_l2 = 1.148198e-01` on Qwen2.5-0.5B and `5.794121e-02` on Qwen3-0.6B). At 50 tokens, Q8 KV fell into a repetition loop ("It is the capital of France." repeated) that FP32 KV did not.
- **Evidence:** Commit `e9ee013255d7e0c4ebdcbca29d78853a5e5e70af` (added the CPU E2E loop and `tools/verify_e2e_text.py`). Local box logs (not CI runs): `/home/box/.cursor/projects/workspace/terminals/458832.txt` (Q8 vs FP32 KV parity, exit 1), `575885.txt` (K/V ablation), `575883.txt` (FP32 KV, 50 tok) and `575884.txt` (Q8 KV, 50 tok). The switch to an FP32 KV Metal baseline landed in commit `b06047ab0fdae70d162be70bae3bfc77e81dbfbc`.
- **Rule:** No KV quantizer ships, or becomes the default, on synthetic-only tests. It must pass real-checkpoint Qwen2.5/Qwen3 parity against FP32/FP16 KV, including outlier channels, and be A/B'd against plain FP16 KV. The follow-up `OUTLIER_SAFE_KV` is uncommitted and unreviewed by this rule; it is not promoted here.
- **Enforced by:** `python3 experience-ci/check_experience.py` (rule R2: Metal E2E must keep FP32 KV as its default; it warns that the CPU `model_runner` still defaults to `--kv-fmt q8`). Only partly enforceable today: the real-weight outlier-channel regression test is not in CI yet (gap).

## 3. FP16/BF16 mlx-lm reference behind the logit miss

- **What failed:** Step-0 logit parity against mlx-lm's default dtype missed the `<= 0.005` bar: `rel_l2 = 5.904111e-03` vs the float16 default on Qwen2.5-0.5B-Instruct-4bit, and `1.407988e-02` vs the bfloat16 default on Qwen3-0.6B-4bit (whose default greedy decode split 1/50 at step 1 on a bf16 tie, 18.5 vs 18.5). Against mlx-lm cast to float32, the same Metal logits passed at `2.492832e-03` and `1.300269e-03`.
- **Evidence:** GitHub Actions Run 51485162701 at commit `9c4b6a2a217bdc67143ffe15b1ed2bbbe4fcfc2e`, logs `ci_results/run_51485162701/CI_MEASURED_M1-engine-51485162701/logs/09c_metal_f32_qwen25_05b.txt` and `09d_metal_f32_qwen3_06b.txt` (mlx 0.33.0, mlx-lm 0.32.2 per `09e_mlx_versions.txt`). `CI_MEASURED_M1`, virtualized macos-15.
- **Rule:** Logit-parity gates against mlx-lm use an mlx-lm reference cast to float32, with the logits dtype verified as float32. Default fp16/bf16 mlx-lm logits are diagnostic only.
- **Enforced by:** `python3 experience-ci/check_experience.py` (rule R3: CI step (b2) in `.github/workflows/m1-ci.yml` must run `tools/verify_mlx_f32_diag.py`, and that script must cast to float32 and check `verified_f32`), plus the (b2) step itself.

## 4. `#10a` rank-256 SVD LM head killed on real weights

- **What failed:** `#10a` (`r=256` Q4 SVD coarse LM head) needs top-256 singular-value energy `>= 85%`. On real LM heads it reached only Qwen2.5-0.5B `50.16%`, Qwen3-0.6B `44.22%`, Qwen3-8B `18.93%`, and DeepSeek-V2-Lite-Chat `32.09%` (4-bit) / `32.25%` (BF16).
- **Evidence:** `custom-algo-lab/lm_head_svd_real_report.md` (§0 verdict and §3 table; `CPU_VERIFIED`, `SVD_GATE_10a ... status=FALLBACK_TO_10B`), computed with `tools/lm_head_svd_gate.py`. The ruling was also recorded in the uncommitted `custom-algo-lab/portfolio.md`, which was reverted to its committed version at about 10:41 PM ET on Dec 23 during this task. The report itself is untracked and not yet committed. No commit SHA or CI run ID exists for this kill.
- **Rule:** `#10a` stays killed on real weights. It must not be claimed as passing, revived, or listed as the LM-head path unless a new real-weight measurement shows `E(256) >= 0.85`. `#10b` is the fallback, and it is still unverified on real weights.
- **Enforced by:** `python3 experience-ci/check_experience.py` (rule R4: the kill report must exist with its KILL verdict and all five energies below 0.85, and it warns when a Markdown doc still calls `#10a` "not killed" or a real-weight pass).

## 5. Uncommitted edits reverted by test cleanup in /workspace

- **What failed:** While testing `check_experience.py`, a throwaway `/tmp` clone failed and its cleanup (`git checkout -q -- .`) ran in `/workspace` at ~10:41 PM ET on Dec 23, 2026, reverting 15 tracked files with uncommitted edits from other agents (`engine/` 9 files, `tools/bench_bare_metal_mac.sh`, `custom-algo-lab/{bounds,heldout_report,portfolio}.md`, `listening-post/ledger.tsv`, `local-ai-news/community-feed.md`) back to `dfc36ae`.
- **Evidence:** Local incident on `main @ dfc36ae` during `EXPERIENCE.md` validation (Dec 23, 2026 ~10:41 PM ET); SHA-256 search across `/workspace`, `/tmp`, `/home/box`, `/cursor`, and `/mnt` confirmed zero surviving backups on disk.
- **Rule:** Agents must never revert, reset, or overwrite tracked changes they did not make; any test that mutates or resets git state must run inside a verified temporary directory (`pwd` != `/workspace`) with `set -e` enabled before any git command.
- **Enforced by:** `python3 experience-ci/check_experience.py` (rule R5: rejects `git checkout -- .` / `git reset --hard` in repo test/CI scripts, plus append-only + SHA-256 lock on `EXPERIENCE.md`).
