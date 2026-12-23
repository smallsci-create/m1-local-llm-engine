#!/bin/bash
# Self-contained Linux verification:
#  1. Compiles and runs test_cpu_ref.cpp (correctness, bpw, TG budget, adversarial cases)
#  2. Static-checks ternary_lut_gemm.metal (pure Apple MSL 2.4)
#  3. Static-checks run_m1_bench.mm (Objective-C++ Metal host harness)
set -u
cd "$(dirname "$0")"
S=_verify_stubs
OBJC_INC=/usr/lib/gcc/x86_64-linux-gnu/14/include
fail=0
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT

echo "== 1. CPU reference test suite (clang++ -std=c++17 -O2 -Wall -Wextra -Werror)"
if clang++ -std=c++17 -O2 -Wall -Wextra -Werror test_cpu_ref.cpp -o "$TMP/test_cpu_ref" && "$TMP/test_cpu_ref"; then
  echo "test_cpu_ref: PASS"
else
  echo "test_cpu_ref: FAIL"
  fail=1
fi

echo "== 2. MSL syntax check (clang++ -fsyntax-only, local msl_shim.h)"
sed -E '/#include <metal_stdlib>/d; s/^using namespace metal;$//; s/\bthreadgroup\b([[:space:]]+(const[[:space:]]+)?[A-Za-z_])/ADDR_TG\1/g' ternary_lut_gemm.metal > "$TMP/k.metal"
if clang++ -x c++ -std=c++17 -fsyntax-only -Wall -Wextra -Wno-unknown-attributes -include "$S/msl_shim.h" "$TMP/k.metal" > "$TMP/msl.log" 2>&1; then
  echo "ternary_lut_gemm.metal: PASS ($(grep -c warning: "$TMP/msl.log") warnings)"
  cat "$TMP/msl.log"
else
  echo "ternary_lut_gemm.metal: FAIL"
  cat "$TMP/msl.log"
  fail=1
fi

echo "== 3. Objective-C++ syntax check (clang++ -fsyntax-only, local Foundation/Metal stubs)"
if clang++ -fobjc-runtime=gnustep-2.0 -x objective-c++ -std=c++17 -fobjc-arc -fsyntax-only -Wall -Wextra -I"$S" -I"$OBJC_INC" run_m1_bench.mm > "$TMP/mm.log" 2>&1; then
  echo "run_m1_bench.mm: PASS ($(grep -c warning: "$TMP/mm.log") warnings)"
  cat "$TMP/mm.log"
else
  echo "run_m1_bench.mm: FAIL"
  cat "$TMP/mm.log"
  fail=1
fi

echo "CHECK_STATIC_OVERALL: $([ $fail -eq 0 ] && echo PASS || echo FAIL)"
exit $fail
