# Wave 3 ("Sideways Search") — Survivors & Gate Log

**Referee:** Referee (sole authority for `GATE S<n>` lines, kill enforcement, and `survivors.md`)
**Operating Context:** 4K (4096 tokens) fixed across Wave 3
**Experiment Cap:** 0 / 60 used
**Kill Budget:** 45 min build / 10 min run per experiment
**Harness Status:** HOLD — awaiting Wave 2 M1 `/workspace/m1_instrumentation/protocol.md` (to be reused verbatim in `harness.md`) and verified Wave 2 baseline tok/s reproduction on the Apple M1 16 GB.

## Hard Rules Enforced
1. **Pre-registration required:** Every experiment must exist in `queue.tsv` before execution. Unregistered runs are rejected.
2. **Correctness before speed:** Correctness is checked first. A `FAIL` records `tok/s` in `experiments.tsv` for diagnostics, never counts toward wins or survivors.
3. **Kill budget:** Any experiment exceeding 45 min build or 10 min run is killed by the Referee and logged in `experiments.tsv`.
4. **Bottleneck routing:** FLOP-only wins (e.g., algebraic/transform-domain prefill wins) route to Wave 2 M2 and never count as decode wins.
5. **Append-only ledger:** Every win, loss, fail, and kill is appended to `/workspace/wave3/experiments.tsv`; no rows are deleted or overwritten.

## Gate Log
*(No `GATE S<n>` lines written yet. Wave 3 starts only after `harness.md` reproduces the Wave 2 M1 baseline tok/s.)*

## Survivors
*(None yet.)*
