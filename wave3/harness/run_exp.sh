#!/usr/bin/env bash
# run_exp.sh - Wave 3 ("Sideways Search") experiment wrapper (Referee-owned).
# Portable across macOS (Apple M1) and Linux.
#
#   1. Checks pre-registration in queue.tsv BEFORE any build (unregistered -> exit 3, no row).
#   2. Enforces the 45-min (2700 s) build kill budget when --build-cmd is given.
#   3. Enforces the 10-min (600 s) run kill budget around harness.py.
#   4. On a budget overrun, appends a KILL row via harness.py --log-kill and exits 4.
#   5. Otherwise runs harness.py with the measured --build-min and all forwarded args.
#
# Usage:
#   run_exp.sh --exp-id EXP-006 --mode kernel --plugin plugin.py [--build-cmd "make"] [harness args...]
#   run_exp.sh --exp-id EXP-006 --mode kernel --dry-run [--tsv-path /tmp/scratch.tsv]
#
# Wrapper-only options: --build-cmd CMD, --build-budget-s N (default 2700),
#                       --run-budget-s N (default 600). Budgets can only be lowered
#                       below the Referee limits, never raised.
set -u

HERE="$(cd "$(dirname "$0")" && pwd)"
HARNESS="$HERE/harness.py"
QUEUE="/workspace/queue.tsv"
TSV=""
EXP_ID=""
BUILD_CMD=""
BUILD_BUDGET_S=2700
RUN_BUDGET_S=600
DRY_RUN=0
MODE=""
FWD=()

die() { echo "ERROR|run_exp.sh|$*" >&2; exit 5; }

while [ $# -gt 0 ]; do
  case "$1" in
    --exp-id) EXP_ID="${2:-}"; FWD+=("$1" "$2"); shift 2 ;;
    --exp-id=*) EXP_ID="${1#*=}"; FWD+=("$1"); shift ;;
    --queue) QUEUE="${2:-}"; FWD+=("$1" "$2"); shift 2 ;;
    --tsv-path) TSV="${2:-}"; FWD+=("$1" "$2"); shift 2 ;;
    --mode) MODE="${2:-}"; FWD+=("$1" "$2"); shift 2 ;;
    --dry-run) DRY_RUN=1; FWD+=("$1"); shift ;;
    --build-cmd) BUILD_CMD="${2:-}"; shift 2 ;;
    --build-cmd=*) BUILD_CMD="${1#*=}"; shift ;;
    --build-budget-s) BUILD_BUDGET_S="${2:-}"; shift 2 ;;
    --run-budget-s) RUN_BUDGET_S="${2:-}"; shift 2 ;;
    --) shift; while [ $# -gt 0 ]; do FWD+=("$1"); shift; done ;;
    *) FWD+=("$1"); shift ;;
  esac
done

[ -n "$EXP_ID" ] || die "--exp-id is required"
command -v python3 >/dev/null 2>&1 || die "python3 not found"
[ -f "$HARNESS" ] || die "harness not found: $HARNESS"

case "$BUILD_BUDGET_S" in ''|*[!0-9]*) die "--build-budget-s must be an integer" ;; esac
case "$RUN_BUDGET_S" in ''|*[!0-9]*) die "--run-budget-s must be an integer" ;; esac
[ "$BUILD_BUDGET_S" -le 2700 ] || die "build budget cannot exceed the Referee limit of 2700 s"
[ "$RUN_BUDGET_S" -le 600 ] || die "run budget cannot exceed the Referee limit of 600 s"

if [ "$DRY_RUN" -eq 1 ] && [ -z "$TSV" ]; then
  TSV="${TMPDIR:-/tmp}/wave3_harness_dryrun/experiments.tsv"
  FWD+=("--tsv-path" "$TSV")
fi
[ -n "$TSV" ] || TSV="/workspace/wave3/experiments.tsv"

# ---- 1. pre-registration (before building) ----
python3 "$HARNESS" --check-registration "$EXP_ID" --queue "$QUEUE"
rc=$?
if [ $rc -ne 0 ]; then
  echo "REJECTED|$EXP_ID|run_exp.sh stops before build (rc=$rc)" >&2
  exit $rc
fi

# ---- portable timeout: timeout / gtimeout / python3 fallback (stock macOS has neither) ----
run_with_timeout() {
  local secs="$1"; shift
  if command -v timeout >/dev/null 2>&1; then
    timeout -k 10 "$secs" "$@"; return $?
  elif command -v gtimeout >/dev/null 2>&1; then
    gtimeout -k 10 "$secs" "$@"; return $?
  else
    python3 - "$secs" "$@" <<'PYEOF'
import os, signal, subprocess, sys
secs = float(sys.argv[1]); cmd = sys.argv[2:]
p = subprocess.Popen(cmd, start_new_session=True)
try:
    rc = p.wait(timeout=secs)
    sys.exit(rc if rc >= 0 else 128 - rc)
except subprocess.TimeoutExpired:
    try:
        os.killpg(p.pid, signal.SIGTERM)
        p.wait(timeout=10)
    except Exception:
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except Exception:
            pass
    sys.exit(124)
PYEOF
  fi
}

now_s() { python3 -c 'import time; print("%.3f" % time.time())'; }
mins() { python3 -c 'import sys; print("%.3f" % ((float(sys.argv[2]) - float(sys.argv[1])) / 60.0))' "$1" "$2"; }

log_kill() {
  local reason="$1" bmin="$2" rmin="$3"
  local extra=()
  [ "$DRY_RUN" -eq 1 ] && extra+=("--dry-run")
  [ -n "$MODE" ] && extra+=("--mode" "$MODE")
  python3 "$HARNESS" --log-kill --exp-id "$EXP_ID" --queue "$QUEUE" --tsv-path "$TSV" \
    --kill-reason "$reason" --build-min "$bmin" --run-min "$rmin" "${extra[@]}"
}

# ---- 2. build (45-min budget) ----
BUILD_MIN="0.000"
if [ -n "$BUILD_CMD" ]; then
  b0=$(now_s)
  echo "BUILD|$EXP_ID|budget_s=$BUILD_BUDGET_S|cmd=$BUILD_CMD"
  run_with_timeout "$BUILD_BUDGET_S" bash -c "$BUILD_CMD"
  brc=$?
  b1=$(now_s)
  BUILD_MIN=$(mins "$b0" "$b1")
  if [ $brc -eq 124 ] || [ $brc -eq 137 ]; then
    echo "KILL|$EXP_ID|build exceeded ${BUILD_BUDGET_S}s (build_min=$BUILD_MIN)"
    log_kill "build exceeded ${BUILD_BUDGET_S} s budget (45 min)" "$BUILD_MIN" "0.000"
    exit 4
  elif [ $brc -ne 0 ]; then
    echo "BUILD_FAILED|$EXP_ID|rc=$brc|build_min=$BUILD_MIN (not a budget kill; no ledger row; fix and rerun)" >&2
    exit 5
  fi
  echo "BUILD_OK|$EXP_ID|build_min=$BUILD_MIN"
fi

# ---- 3. run (10-min budget) ----
r0=$(now_s)
run_with_timeout "$RUN_BUDGET_S" python3 "$HARNESS" --build-min "$BUILD_MIN" "${FWD[@]}"
rrc=$?
r1=$(now_s)
RUN_MIN=$(mins "$r0" "$r1")
if [ $rrc -eq 124 ] || [ $rrc -eq 137 ]; then
  echo "KILL|$EXP_ID|run exceeded ${RUN_BUDGET_S}s (run_min=$RUN_MIN)"
  log_kill "run exceeded ${RUN_BUDGET_S} s budget (10 min)" "$BUILD_MIN" "$RUN_MIN"
  exit 4
fi
exit $rrc
