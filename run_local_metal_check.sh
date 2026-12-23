#!/usr/bin/env bash
# =============================================================================
# run_local_metal_check.sh - Local Apple Silicon (M1/M2/M3/M4) Metal shader
# compile + correctness check for the engine under <repo>/engine/.
#
# Standalone: builds everything into a scratch directory (default: mktemp under
# $TMPDIR), so nothing is written into engine/ and checked-in binaries are not
# overwritten.
#
# Steps:
#   1. Detect chip (sysctl -n machdep.cpu.brand_string, hw.model, Metal device).
#   2. CPU builds: cpu_ref_test, model_runner  -> run  [CPU_VERIFIED]
#   3. Linux-only MSL syntax check via metal_syntax_stub.h [CPU_VERIFIED syntax]
#   4. macOS: compile every engine/*.metal with
#        xcrun -sdk macosx metal -std=metal3.0 -O2 -Wall -Werror -c  -> .air
#      link with xcrun -sdk macosx metallib -> apple7_engine.metallib
#      (fails on any shader compile/link error or warning)
#   5. macOS: build engine_host.mm (Objective-C++ Metal host) and run it:
#      runtime shader compile, GPU-vs-CPU correctness, NaN-poison variable-K
#      checks, simdgroup-reduction kernels exercised.
#   6. One-block report separating shader correctness (valid on M1/M2/M3/M4)
#      from the M1 timing baseline (valid only on bare-metal base M1).
#
# Provenance tags:
#   CPU_VERIFIED    CPU compile/run (no GPU)
#   CI_MEASURED_M1  Metal run on the virtualized GitHub-hosted macos-14 runner
#                   (GITHUB_ACTIONS=true)
#   MEASURED_M1     Metal run on bare-metal base Apple M1 (timing baseline valid)
#   MEASURED_M2/M3/M4 / MEASURED_APPLE_SILICON
#                   Metal run on another bare-metal Apple Silicon chip
#                   (correctness valid; NOT an M1 timing baseline)
#   PENDING_M1      Metal path not executed on Apple Silicon
#
# Usage: bash run_local_metal_check.sh [--scratch DIR]
# Exit: 0 all executed checks passed; 1 a check failed; 2 setup error.
# =============================================================================
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
if [ -d "$SCRIPT_DIR/engine" ]; then
  ROOT="$SCRIPT_DIR"; ENGINE="$SCRIPT_DIR/engine"
elif [ -f "$SCRIPT_DIR/engine_host.mm" ]; then
  ENGINE="$SCRIPT_DIR"; ROOT="$(dirname "$SCRIPT_DIR")"
else
  echo "ERROR: cannot locate engine/ next to or inside $SCRIPT_DIR" >&2; exit 2
fi

SCRATCH=""
while [ $# -gt 0 ]; do
  case "$1" in
    --scratch) SCRATCH="$2"; shift 2 ;;
    -h|--help) sed -n '2,36p' "$0"; exit 0 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done
if [ -z "$SCRATCH" ]; then
  SCRATCH="$(mktemp -d "${TMPDIR:-/tmp}/local_metal_check.XXXXXX")" || exit 2
else
  mkdir -p "$SCRATCH" || exit 2
fi
LOGS="$SCRATCH/logs"; mkdir -p "$LOGS" "$SCRATCH/air"

# Snapshot engine sources so concurrent edits cannot change files mid-build.
SRC="$SCRATCH/src"; mkdir -p "$SRC"
cp -p "$ENGINE"/*.metal "$ENGINE"/*.h "$ENGINE"/*.hpp "$ENGINE"/*.cpp "$ENGINE"/*.mm "$SRC"/ 2>/dev/null
[ -f "$ENGINE/Makefile" ] && cp -p "$ENGINE/Makefile" "$SRC"/

OS="$(uname -s)"
ARCH="$(uname -m)"
CHIP="n/a"; HWMODEL="n/a"
if [ "$OS" = "Darwin" ]; then
  CHIP="$(sysctl -n machdep.cpu.brand_string 2>/dev/null || echo unknown)"
  HWMODEL="$(sysctl -n hw.model 2>/dev/null || echo unknown)"
fi

# ---- provenance --------------------------------------------------------------
CHIP_FAMILY="none"
case "$CHIP" in
  "Apple M1"|"Apple M1 Pro"|"Apple M1 Max"|"Apple M1 Ultra") CHIP_FAMILY="M1_VARIANT" ;;
  Apple\ M2*) CHIP_FAMILY="M2" ;;
  Apple\ M3*) CHIP_FAMILY="M3" ;;
  Apple\ M4*) CHIP_FAMILY="M4" ;;
  Apple*)     CHIP_FAMILY="APPLE_SILICON" ;;
esac
BASE_M1=NO
[ "$CHIP" = "Apple M1" ] && BASE_M1=YES

if [ "$OS" != "Darwin" ]; then
  GPU_TAG="PENDING_M1"
elif [ "${GITHUB_ACTIONS:-}" = "true" ]; then
  GPU_TAG="CI_MEASURED_M1"
elif [ "$BASE_M1" = "YES" ]; then
  GPU_TAG="MEASURED_M1"
elif [ "$CHIP_FAMILY" = "none" ]; then
  GPU_TAG="PENDING_M1"
else
  GPU_TAG="MEASURED_${CHIP_FAMILY}"
fi

# ---- result holders ----------------------------------------------------------
CPU_TEST_STATUS="NOT_RUN"; CPU_TEST_RESULT=""
MODEL_RUNNER_STATUS="NOT_RUN"
SYNTAX_STATUS="N/A"
SHADER_COMPILE_STATUS="PENDING_M1"; SHADER_COUNT=0; SHADER_WARN=0
HOST_BUILD_STATUS="PENDING_M1"; HOST_RUN_STATUS="PENDING_M1"
HOST_PASS=0; HOST_FAIL=0; HOST_NAN=0
METAL_DEVICE="n/a"
OVERALL=0

echo "== run_local_metal_check =="
echo "engine:   $ENGINE"
echo "scratch:  $SCRATCH"
echo "os/arch:  $OS $ARCH"
echo "chip:     $CHIP (hw.model=$HWMODEL, family=$CHIP_FAMILY)"
echo

# ---- 2. CPU builds ------------------------------------------------------------
cd "$SRC" || exit 2
CXX="${CXX:-clang++}"
command -v "$CXX" >/dev/null 2>&1 || CXX=g++

echo "-- [CPU_VERIFIED] build cpu_ref_test"
if "$CXX" -std=c++17 -O2 -Wall -Wextra -Werror cpu_ref_test.cpp -o "$SCRATCH/cpu_ref_test" -lm >"$LOGS/build_cpu_ref_test.txt" 2>&1; then
  "$SCRATCH/cpu_ref_test" >"$LOGS/cpu_ref_test.txt" 2>&1
  rc=$?
  CPU_TEST_RESULT="$(grep -E 'Result: [0-9]+ / [0-9]+ tests PASSED' "$LOGS/cpu_ref_test.txt" | tail -n1 | sed 's/^ *//')"
  if [ $rc -eq 0 ]; then CPU_TEST_STATUS="PASS"; else CPU_TEST_STATUS="FAIL(rc=$rc)"; OVERALL=1; fi
else
  CPU_TEST_STATUS="BUILD_FAIL"; OVERALL=1
fi
echo "   $CPU_TEST_STATUS  $CPU_TEST_RESULT"

echo "-- [CPU_VERIFIED] build model_runner"
if "$CXX" -std=c++17 -O2 -Wall -Wextra -Werror model_runner.cpp -o "$SCRATCH/model_runner" -lm >"$LOGS/build_model_runner.txt" 2>&1; then
  "$SCRATCH/model_runner" >"$LOGS/model_runner.txt" 2>&1
  rc=$?
  if [ $rc -eq 0 ]; then MODEL_RUNNER_STATUS="PASS"; else MODEL_RUNNER_STATUS="FAIL(rc=$rc)"; OVERALL=1; fi
else
  MODEL_RUNNER_STATUS="BUILD_FAIL"; OVERALL=1
fi
echo "   $MODEL_RUNNER_STATUS"

shopt -s nullglob
METAL_SRCS=( "$SRC"/*.metal )
shopt -u nullglob
SHADER_COUNT=${#METAL_SRCS[@]}

# ---- 3/4. shaders -------------------------------------------------------------
if [ "$OS" = "Darwin" ]; then
  echo "-- [$GPU_TAG] offline Metal compile of $SHADER_COUNT shader(s) (-Wall -Werror)"
  SHADER_COMPILE_STATUS="PASS"
  AIRS=()
  for f in "${METAL_SRCS[@]}"; do
    b="$(basename "$f" .metal)"
    if xcrun -sdk macosx metal -std=metal3.0 -O2 -Wall -Werror -c "$f" -o "$SCRATCH/air/$b.air" >"$LOGS/metal_$b.txt" 2>&1; then
      if grep -qi 'warning' "$LOGS/metal_$b.txt"; then
        SHADER_WARN=$((SHADER_WARN+1)); SHADER_COMPILE_STATUS="FAIL(warning in $b)"
      fi
      AIRS+=( "$SCRATCH/air/$b.air" )
      echo "   compiled: $b.metal"
    else
      SHADER_COMPILE_STATUS="FAIL($b)"; echo "   COMPILE FAILED: $b.metal (see $LOGS/metal_$b.txt)"
    fi
    sed 's/^/      /' "$LOGS/metal_$b.txt"
  done
  if [ "$SHADER_COUNT" -eq 0 ]; then SHADER_COMPILE_STATUS="FAIL(no .metal files)"; fi
  if [ "$SHADER_COMPILE_STATUS" = "PASS" ]; then
    if xcrun -sdk macosx metallib "${AIRS[@]}" -o "$SCRATCH/apple7_engine.metallib" >"$LOGS/metallib.txt" 2>&1; then
      if grep -qi 'warning' "$LOGS/metallib.txt"; then SHADER_WARN=$((SHADER_WARN+1)); SHADER_COMPILE_STATUS="FAIL(link warning)"; fi
    else
      SHADER_COMPILE_STATUS="FAIL(metallib link)"
    fi
    sed 's/^/      /' "$LOGS/metallib.txt"
  fi
  [ "$SHADER_COMPILE_STATUS" = "PASS" ] || OVERALL=1

  # ---- 5. engine_host -----------------------------------------------------------
  echo "-- [$GPU_TAG] build engine_host.mm"
  if clang++ -std=c++17 -O3 -fobjc-arc -Wall -Wextra -framework Metal -framework Foundation \
       engine_host.mm -o "$SCRATCH/engine_host" >"$LOGS/build_engine_host.txt" 2>&1; then
    HOST_BUILD_STATUS="PASS"
    echo "-- [$GPU_TAG] run engine_host (runtime shader compile, GPU-vs-CPU correctness, NaN checks)"
    # engine_host reads ./*.metal relative to the working directory.
    "$SCRATCH/engine_host" >"$LOGS/engine_host.txt" 2>&1
    rc=$?
    METAL_DEVICE="$(grep -m1 'GPU Device' "$LOGS/engine_host.txt" | sed 's/.*: *//')"
    HOST_PASS="$(grep -c '\[PASS\]' "$LOGS/engine_host.txt")"
    HOST_FAIL="$(grep -c '\[FAIL\]' "$LOGS/engine_host.txt")"
    HOST_NAN="$(grep -ciE '(^|[^a-z])(nan|inf)([^a-z]|$)' "$LOGS/engine_host.txt")"
    if [ $rc -eq 0 ] && grep -q 'ALL PASSED' "$LOGS/engine_host.txt" && [ "$HOST_FAIL" -eq 0 ] && [ "$HOST_NAN" -eq 0 ]; then
      HOST_RUN_STATUS="PASS"
    else
      HOST_RUN_STATUS="FAIL(rc=$rc)"; OVERALL=1
    fi
    cat "$LOGS/engine_host.txt"
  else
    HOST_BUILD_STATUS="BUILD_FAIL"; HOST_RUN_STATUS="NOT_RUN"; OVERALL=1
    sed 's/^/      /' "$LOGS/build_engine_host.txt"
  fi
else
  echo "-- [CPU_VERIFIED syntax only] MSL static syntax check via metal_syntax_stub.h"
  if [ -f metal_syntax_stub.h ]; then
    SYNTAX_STATUS="PASS"
    for f in "${METAL_SRCS[@]}"; do
      b="$(basename "$f")"
      if sed -e 's/#include <metal_stdlib>//' -e 's/\[\[[^]]*\]\]//g' "$f" | \
         "$CXX" -x c++ -std=c++17 -fsyntax-only -Wall -Wextra -Werror -Wno-sometimes-uninitialized -I. -include metal_syntax_stub.h - >"$LOGS/syntax_$b.txt" 2>&1; then
        echo "   syntax OK: $b"
      else
        SYNTAX_STATUS="FAIL($b)"; echo "   syntax FAIL: $b"; sed 's/^/      /' "$LOGS/syntax_$b.txt"
      fi
    done
    [ "$SYNTAX_STATUS" = "PASS" ] || OVERALL=1
  else
    SYNTAX_STATUS="SKIPPED(no metal_syntax_stub.h)"
  fi
fi

# ---- 6. report ----------------------------------------------------------------
if [ "$OS" = "Darwin" ] && [ "$HOST_RUN_STATUS" = "PASS" ] && [ "$SHADER_COMPILE_STATUS" = "PASS" ]; then
  CORRECTNESS="PASS [$GPU_TAG] - shader correctness valid on M1/M2/M3/M4"
elif [ "$OS" = "Darwin" ]; then
  CORRECTNESS="FAIL [$GPU_TAG]"
else
  CORRECTNESS="PENDING_M1 - Metal not executed (non-macOS host); Linux MSL syntax check: $SYNTAX_STATUS [CPU_VERIFIED syntax only]"
fi

if [ "$GPU_TAG" = "MEASURED_M1" ] && [ "$HOST_RUN_STATUS" = "PASS" ]; then
  TIMING="MEASURED_M1 - bare-metal base Apple M1; timing lines in $LOGS/engine_host.txt are a valid M1 baseline"
elif [ "$GPU_TAG" = "CI_MEASURED_M1" ]; then
  TIMING="CI_MEASURED_M1 only - virtualized GitHub macos-14 runner; NOT a bare-metal M1 baseline (baseline PENDING_M1)"
elif [ "$OS" = "Darwin" ] && [ "$CHIP_FAMILY" != "none" ]; then
  TIMING="$GPU_TAG - correctness valid, but NOT an M1 timing baseline (M1 baseline PENDING_M1)"
else
  TIMING="PENDING_M1 - no Apple Silicon Metal execution on this host"
fi

RESULT_WORD=PASS; [ $OVERALL -eq 0 ] || RESULT_WORD=FAIL

echo
echo "=================================================================="
echo " LOCAL METAL CHECK REPORT"
echo "=================================================================="
echo " host                 : $OS $ARCH | chip: $CHIP | hw.model: $HWMODEL"
echo " metal device         : $METAL_DEVICE"
echo " gpu provenance tag   : $GPU_TAG"
echo " cpu_ref_test         : $CPU_TEST_STATUS  ${CPU_TEST_RESULT}  [CPU_VERIFIED]"
echo " model_runner         : $MODEL_RUNNER_STATUS  [CPU_VERIFIED]"
echo " shaders found        : $SHADER_COUNT"
echo " offline metal compile: $SHADER_COMPILE_STATUS (warnings in $SHADER_WARN file(s))"
echo " linux MSL syntax     : $SYNTAX_STATUS"
echo " engine_host build    : $HOST_BUILD_STATUS"
echo " engine_host run      : $HOST_RUN_STATUS (PASS lines=$HOST_PASS, FAIL lines=$HOST_FAIL, NaN/Inf lines=$HOST_NAN)"
echo "------------------------------------------------------------------"
echo " SHADER CORRECTNESS   : $CORRECTNESS"
echo " M1 TIMING BASELINE   : $TIMING"
echo " OVERALL              : $RESULT_WORD"
echo " logs                 : $LOGS"
echo "=================================================================="

exit $OVERALL
