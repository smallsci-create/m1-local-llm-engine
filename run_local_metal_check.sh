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
#   Cycle 1 additions:
#   - Also compiles the standalone Cycle 1 shaders (#10 two_stage_lm_head_apple7.metal,
#     #11 mla_quant_latent_apple7.metal under custom-algo-lab/) when they are not yet
#     present in engine/ (-I engine for q4_types.h; kept out of the engine metallib).
#   - Runs the M1 CI A/B hooks with the exact engine_host flags (MKE-5 Cycle 1):
#       $BUILD_DIR/engine_host --ab-ternary-vs-q4   #1  ternary_g160 vs q4_g64 vs mxfp4_g32
#       $BUILD_DIR/engine_host --ab-mla-kv          #11 c11_q4_g64 / c11_mxfp4_g32 / c11_q8_g64 vs #9 c9_fp16_ref (4K)
#       $BUILD_DIR/engine_host --ab-lm-head-gate    #10a c10a_svd_q4 (svd_gate_min=0.85) vs #10b c10b_ternary_exp010
#       $BUILD_DIR/engine_host --m1-ci-ab           all three
#     Captures the M1_CI_AB|hook=...|variant=...|bytes=...|us=... lines and prints them
#     in the report. A hook passes only if it exits 0 and prints its expected variants.
#     On non-macOS hosts the flags are only confirmed present in the source and the
#     A/B results are PENDING_M1.
#   - Optional --check-svd <model_dir>: 10a real lm_head.weight (or tied
#     embed_tokens.weight) top-256 SVD energy >= 85% gate via tools/lm_head_svd_gate.py.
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
# Usage: bash run_local_metal_check.sh [--scratch DIR] [--check-svd MODEL_DIR]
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
SVD_DIR=""
while [ $# -gt 0 ]; do
  case "$1" in
    --scratch) SCRATCH="$2"; shift 2 ;;
    --check-svd) [ $# -ge 2 ] || { echo "--check-svd needs MODEL_DIR" >&2; exit 2; }; SVD_DIR="$2"; shift 2 ;;
    --check-svd=*) SVD_DIR="${1#*=}"; shift ;;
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
C1_STATUS="NOT_CHECKED"; C1_CHECKED=0
AB_TERNARY_STATUS="NOT_RUN"; AB_KV11_STATUS="NOT_RUN"; AB_LMHEAD_STATUS="NOT_RUN"; AB_ALL_STATUS="NOT_RUN"
AB_LINES_FILE=""
SVD_STATUS="NOT_REQUESTED"; SVD_LINE=""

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

# ---- Cycle 1 standalone #10/#11 shaders (only if not yet in engine/) ------------
C1_LIST=(
  "two_stage_lm_head_apple7.metal|$ROOT/custom-algo-lab/arithmetic/two_stage_lm_head/two_stage_lm_head_apple7.metal"
  "mla_quant_latent_apple7.metal|$ROOT/custom-algo-lab/structure/cand11_quantized_latent_mla_kv/mla_quant_latent_apple7.metal"
)
mkdir -p "$SCRATCH/air_c1" "$SCRATCH/c1"
cp -p "$ENGINE/q4_types.h" "$ENGINE/metal_syntax_stub.h" "$SCRATCH/c1"/ 2>/dev/null
C1_STATUS="PASS"
for pair in "${C1_LIST[@]}"; do
  name="${pair%%|*}"; src="${pair#*|}"; b="${name%.metal}"
  if [ -f "$ENGINE/$name" ]; then
    echo "-- Cycle 1 $name: present in engine/ (covered by the engine/*.metal checks above)"
    continue
  fi
  if [ ! -f "$src" ]; then
    echo "-- Cycle 1 $name: not in engine/ and standalone copy not found ($src)"
    continue
  fi
  C1_CHECKED=$((C1_CHECKED+1))
  cp -p "$src" "$SCRATCH/c1/$name"
  if [ "$OS" = "Darwin" ]; then
    echo "-- [$GPU_TAG] offline Metal compile of standalone Cycle 1 $name (-Wall -Werror)"
    if xcrun -sdk macosx metal -std=metal3.0 -O2 -Wall -Werror -I "$ENGINE" -c "$src" -o "$SCRATCH/air_c1/$b.air" >"$LOGS/metal_c1_$b.txt" 2>&1 \
       && ! grep -qi 'warning' "$LOGS/metal_c1_$b.txt" \
       && xcrun -sdk macosx metallib "$SCRATCH/air_c1/$b.air" -o "$SCRATCH/air_c1/$b.metallib" >>"$LOGS/metal_c1_$b.txt" 2>&1; then
      echo "   compiled OK (standalone): $name"
    else
      C1_STATUS="FAIL($name)"; OVERALL=1; echo "   COMPILE FAILED (standalone): $name"
    fi
    sed 's/^/      /' "$LOGS/metal_c1_$b.txt"
  else
    if sed -e 's/#include <metal_stdlib>//' -e 's/\[\[[^]]*\]\]//g' "$SCRATCH/c1/$name" | \
       "$CXX" -x c++ -std=c++17 -fsyntax-only -Wall -Wextra -Werror -Wno-sometimes-uninitialized -I "$SCRATCH/c1" -include metal_syntax_stub.h - >"$LOGS/syntax_c1_$b.txt" 2>&1; then
      echo "-- [CPU_VERIFIED syntax only] standalone Cycle 1 $name: syntax OK"
    else
      C1_STATUS="FAIL($name)"; OVERALL=1; echo "-- standalone Cycle 1 $name: syntax FAIL"; sed 's/^/      /' "$LOGS/syntax_c1_$b.txt"
    fi
  fi
done
[ "$C1_CHECKED" -eq 0 ] && [ "$C1_STATUS" = "PASS" ] && C1_STATUS="ALL_IN_ENGINE_OR_ABSENT"

# ---- Cycle 1 M1 CI A/B hooks (exact engine_host flags, MKE-5) --------------------
# BUILD_DIR is the scratch directory that holds the freshly built engine_host.
BUILD_DIR="$SCRATCH"
AB_LINES_FILE="$LOGS/M1_CI_AB_lines.txt"; : > "$AB_LINES_FILE"
ab_flag_in_source() { grep -qF -- "\"$1\"" "$SRC/engine_host.mm"; }
run_ab() {  # $1 name, $2 flag, $3... expected hook:variant ; prints status on last line
  local name="$1" flag="$2"; shift 2
  local out="$LOGS/ab_${name}.txt"
  if ! ab_flag_in_source "$flag"; then
    echo "   AB_CHECK|name=$name|flag=$flag|status=NOT_WIRED"
    echo "NOT_WIRED (engine_host.mm does not accept $flag)"; return 0
  fi
  ( cd "$SRC" && "$BUILD_DIR/engine_host" "$flag" ) >"$out" 2>&1
  local rc=$?
  sed 's/^/      /' "$out"
  grep '^M1_CI_AB|' "$out" | sed "s/^/$flag: /" >> "$AB_LINES_FILE"
  local missing="" hv
  for hv in "$@"; do
    grep -qF -- "M1_CI_AB|hook=${hv%%:*}|variant=${hv#*:}|" "$out" || missing="$missing ${hv}"
  done
  local n; n="$(grep -c '^M1_CI_AB|' "$out" || true)"
  local bad; bad="$(grep -ciE '\[FAIL\]|(^|[^a-z])(nan|inf)([^a-z]|$)' "$out" || true)"
  if [ "$rc" -eq 0 ] && [ -z "$missing" ] && [ "$bad" -eq 0 ]; then
    echo "   AB_CHECK|name=$name|flag=$flag|status=RAN_PASS|m1_ci_ab_lines=$n"
    echo "RAN_PASS [$GPU_TAG] ($flag, $n M1_CI_AB lines)"
  else
    echo "   AB_CHECK|name=$name|flag=$flag|status=RAN_FAIL|rc=$rc|missing_variants=${missing:-none}|fail_or_nan_lines=$bad"
    echo "RAN_FAIL(rc=$rc, missing:${missing:-none})"; OVERALL=1
  fi
}
if [ "$OS" = "Darwin" ] && [ "$HOST_BUILD_STATUS" = "PASS" ]; then
  echo "-- [$GPU_TAG] M1 CI A/B hooks via $BUILD_DIR/engine_host (us/gbs lines are $GPU_TAG)"
  AB_TERNARY_STATUS="$(run_ab ternary_vs_q4 --ab-ternary-vs-q4 \
      ternary_vs_q4:q4_g64 ternary_vs_q4:mxfp4_g32 ternary_vs_q4:ternary_g160 | tail -n1)"
  AB_KV11_STATUS="$(run_ab mla_kv_4k --ab-mla-kv \
      mla_kv_4k:c11_q4_g64 mla_kv_4k:c11_mxfp4_g32 mla_kv_4k:c11_q8_g64 mla_kv_4k:c9_fp16_ref | tail -n1)"
  AB_LMHEAD_STATUS="$(run_ab lm_head_gate --ab-lm-head-gate \
      lm_head_gate:c10a_svd_q4 lm_head_gate:c10b_ternary_exp010 | tail -n1)"
  AB_ALL_STATUS="$(run_ab m1_ci_ab_all --m1-ci-ab \
      ternary_vs_q4:q4_g64 ternary_vs_q4:mxfp4_g32 ternary_vs_q4:ternary_g160 \
      mla_kv_4k:c11_q4_g64 mla_kv_4k:c11_mxfp4_g32 mla_kv_4k:c11_q8_g64 mla_kv_4k:c9_fp16_ref \
      lm_head_gate:c10a_svd_q4 lm_head_gate:c10b_ternary_exp010 | tail -n1)"
  # run_ab executes in a command-substitution subshell, so propagate failures here.
  for st in "$AB_TERNARY_STATUS" "$AB_KV11_STATUS" "$AB_LMHEAD_STATUS" "$AB_ALL_STATUS"; do
    case "$st" in RAN_FAIL*|NOT_WIRED*) OVERALL=1 ;; esac
  done
elif [ "$OS" = "Darwin" ]; then
  AB_TERNARY_STATUS="NOT_RUN (engine_host build failed)"; AB_KV11_STATUS="$AB_TERNARY_STATUS"
  AB_LMHEAD_STATUS="$AB_TERNARY_STATUS"; AB_ALL_STATUS="$AB_TERNARY_STATUS"
else
  present=""; missing=""
  for fl in --ab-ternary-vs-q4 --ab-mla-kv --ab-lm-head-gate --m1-ci-ab; do
    if ab_flag_in_source "$fl"; then present="$present $fl"; else missing="$missing $fl"; fi
  done
  echo "-- [PENDING_M1] M1 CI A/B hooks: Metal host cannot run on $OS; flags present in engine_host.mm:${present:- none}"
  [ -n "$missing" ] && echo "   WARNING: flags missing from engine_host.mm:$missing"
  src_note="flags in source:${present:- none}"
  [ -n "$missing" ] && src_note="MISSING flags:$missing"
  AB_TERNARY_STATUS="PENDING_M1 (needs Apple Silicon Metal host; $src_note)"
  AB_KV11_STATUS="$AB_TERNARY_STATUS"; AB_LMHEAD_STATUS="$AB_TERNARY_STATUS"; AB_ALL_STATUS="$AB_TERNARY_STATUS"
fi

# ---- Optional 10a SVD energy gate ---------------------------------------------
if [ -n "$SVD_DIR" ]; then
  if [ -f "$ROOT/tools/lm_head_svd_gate.py" ]; then
    svd_label="CPU_VERIFIED"
    [ "$OS" = "Darwin" ] && svd_label="$GPU_TAG"
    echo "-- [$svd_label compute on checkpoint] 10a lm_head top-256 SVD energy >= 85% gate: $SVD_DIR"
    python3 "$ROOT/tools/lm_head_svd_gate.py" "$SVD_DIR" --label "$svd_label" --json-out "$LOGS/svd_gate_10a.json" >"$LOGS/svd_gate_10a.txt" 2>&1
    SVD_LINE="$(grep -m1 '^SVD_GATE_10a|' "$LOGS/svd_gate_10a.txt" || true)"
    SVD_STATUS="$(printf '%s' "$SVD_LINE" | sed -n 's/.*|status=\([^|]*\)|.*/\1/p')"
    [ -n "$SVD_STATUS" ] || SVD_STATUS="ERROR"
    sed 's/^/      /' "$LOGS/svd_gate_10a.txt"
  else
    SVD_STATUS="SKIPPED(tools/lm_head_svd_gate.py missing)"
  fi
fi

# ---- 6. report ----------------------------------------------------------------
if [ "$OS" = "Darwin" ] && [ "$HOST_RUN_STATUS" = "PASS" ] && [ "$SHADER_COMPILE_STATUS" = "PASS" ] && [[ "$C1_STATUS" != FAIL* ]]; then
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
echo " cycle1 #10/#11 stdalone: $C1_STATUS (standalone shaders checked: $C1_CHECKED)"
echo " A/B #1 ternary vs Q4/MXFP4      : $AB_TERNARY_STATUS"
echo " A/B #11 q4 vs q8 vs #9 FP16: $AB_KV11_STATUS"
echo " A/B #10a SVD vs #10b ternary LM : $AB_LMHEAD_STATUS"
echo " A/B --m1-ci-ab (all three)      : $AB_ALL_STATUS"
if [ -s "$AB_LINES_FILE" ]; then
  echo " M1_CI_AB lines (timings tagged $GPU_TAG; M1 baseline valid only on bare-metal base M1):"
  sed 's/^/   /' "$AB_LINES_FILE"
else
  echo " M1_CI_AB lines       : none captured (A/B execution PENDING_M1 on this host)"
fi
echo " 10a SVD energy gate  : $SVD_STATUS ${SVD_LINE}"
echo "------------------------------------------------------------------"
echo " SHADER CORRECTNESS   : $CORRECTNESS"
echo " M1 TIMING BASELINE   : $TIMING"
echo " OVERALL              : $RESULT_WORD"
echo " logs                 : $LOGS"
echo "=================================================================="

exit $OVERALL
