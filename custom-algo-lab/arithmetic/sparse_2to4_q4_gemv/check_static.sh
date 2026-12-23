#!/bin/bash
# Linux checks for the custom 2:4 sparse Q4G64 GEMV prototype (syntax + CPU correctness only;
# there is no Metal runtime on Linux). Does not modify any file outside this directory.
set -u
cd "$(dirname "$0")"
S=/workspace/wave3/builder_a/_verify_stubs     # read-only reuse of Builder A Linux stubs
OBJC_INC=/usr/lib/gcc/x86_64-linux-gnu/14/include
fail=0
TMP=$(mktemp -d); trap 'rm -rf "$TMP"' EXIT

echo "== CPU correctness & byte-accounting suite"
if clang++ -std=c++17 -O2 -Wall -Wextra test_cpu_ref.cpp -o "$TMP/test_cpu_ref" > "$TMP/log" 2>&1; then
  cat "$TMP/log"
  if "$TMP/test_cpu_ref" > cpu_test_output_linux.txt 2>&1; then
    grep -E '^(RESULT|SUMMARY)' cpu_test_output_linux.txt; echo "cpu tests: PASS"
  else
    grep -E 'FAIL|RESULT' cpu_test_output_linux.txt; echo "cpu tests: FAIL"; fail=1
  fi
else
  echo "cpu test build: FAIL"; cat "$TMP/log"; fail=1
fi

echo "== MSL syntax check (clang++ -fsyntax-only, Builder A msl_shim.h + local float4/uint3 extension)"
sed -E '/#include <metal_stdlib>/d; s/^using namespace metal;$//; s/\bthreadgroup\b([[:space:]]+[A-Za-z_])/ADDR_TG\1/g; s/([0-9]\.[0-9]*([eE][-+]?[0-9]+)?)h\b/half(\1)/g; s/\b([0-9]+)h\b/half(\1)/g' sparse_2to4_q4_gemv.metal > "$TMP/k.metal"
if clang++ -x c++ -std=c++17 -fsyntax-only -Wall -Wextra -Wno-unknown-attributes -I"$S" -include _verify_stubs/msl_shim_ext.h "$TMP/k.metal" > "$TMP/log" 2>&1; then
  echo "sparse_2to4_q4_gemv.metal: PASS ($(grep -c 'warning:' "$TMP/log") warnings)"; cat "$TMP/log"
else
  echo "sparse_2to4_q4_gemv.metal: FAIL"; cat "$TMP/log"; fail=1
fi

echo "== threadgroup memory budget (<= 32768 B on Apple7)"
python3 - <<'PY' || fail=1
import re
src = open("sparse_2to4_q4_gemv.metal").read()
def const(n):
    m = re.search(r"constant constexpr uint " + n + r"\s*=\s*(\d+)u", src)
    return int(m.group(1))
tile = const("S24_TILE_FLOATS"); mb = const("S24_MAX_MB"); tilemb = const("S24_TILE_FLOATS_MB")
a, b = tile * 4, mb * tilemb * 4
print(f"gemv_f16 threadgroup memory = {a} B; gemm_mb4_f16 threadgroup memory = {b} B; limit = 32768 B")
ok = a <= 32768 and b <= 32768
print("tg memory budget:", "PASS" if ok else "FAIL")
raise SystemExit(0 if ok else 1)
PY

echo "== forbidden-feature scan (no M3+/M5-only constructs)"
if grep -nE 'simdgroup_matrix|bfloat|mesh_|tensor' sparse_2to4_q4_gemv.metal | grep -vE '^[0-9]+:[[:space:]]*//'; then echo "feature scan: FAIL"; fail=1; else echo "feature scan: PASS"; fi

echo "== Objective-C++ syntax check (clang++ -fsyntax-only, Builder A Foundation/Metal stubs)"
if clang++ -fobjc-runtime=gnustep-2.0 -x objective-c++ -std=c++17 -fobjc-arc -fsyntax-only -Wall -Wextra -I"$S" -I"$OBJC_INC" run_m1_bench.mm > "$TMP/log" 2>&1; then
  echo "run_m1_bench.mm: PASS ($(grep -c 'warning:' "$TMP/log") warnings)"; cat "$TMP/log"
else
  echo "run_m1_bench.mm: FAIL"; cat "$TMP/log"; fail=1
fi

echo "STATIC_CHECK_OVERALL: $([ $fail -eq 0 ] && echo PASS || echo FAIL)"
exit $fail
