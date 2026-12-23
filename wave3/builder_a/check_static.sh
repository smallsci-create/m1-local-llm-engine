#!/bin/bash
# Linux static checks for Builder A Wave 3 prototypes (syntax only; no Metal runtime on Linux).
# The .metal sources are never modified: a temporary preprocessed copy is checked.
set -u
cd "$(dirname "$0")"
S=_verify_stubs
OBJC_INC=/usr/lib/gcc/x86_64-linux-gnu/14/include
fail=0
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT

echo "== py_compile"
python3 -m py_compile exp010_ternary_bitplane/exp010_ref.py exp008_lut_gemv/exp008_ref.py && echo "py_compile: PASS" || { echo "py_compile: FAIL"; fail=1; }

echo "== MSL syntax check (clang++ -fsyntax-only, local msl_shim.h)"
for f in exp010_ternary_bitplane/exp010_ternary_gemv.metal exp008_lut_gemv/exp008_lut_gemv.metal; do
  sed -E '/#include <metal_stdlib>/d; s/^using namespace metal;$//; s/\bthreadgroup\b([[:space:]]+[A-Za-z_])/ADDR_TG\1/g; s/([0-9]\.[0-9]*([eE][-+]?[0-9]+)?)h\b/half(\1)/g; s/\b([0-9]+)h\b/half(\1)/g' "$f" > "$TMP/k.metal"
  if clang++ -x c++ -std=c++17 -fsyntax-only -Wall -Wextra -Wno-unknown-attributes -include "$S/msl_shim.h" "$TMP/k.metal" > "$TMP/log" 2>&1; then
    echo "$f: PASS ($(grep -c warning: "$TMP/log") warnings)"; cat "$TMP/log"
  else
    echo "$f: FAIL"; cat "$TMP/log"; fail=1
  fi
done

echo "== Objective-C++ syntax check (clang++ -fsyntax-only, local Foundation/Metal stubs)"
for f in exp010_ternary_bitplane/exp010_bench.mm exp008_lut_gemv/exp008_bench.mm; do
  if clang++ -fobjc-runtime=gnustep-2.0 -x objective-c++ -std=c++17 -fobjc-arc -fsyntax-only -Wall -Wextra -I"$S" -I"$OBJC_INC" "$f" > "$TMP/log" 2>&1; then
    echo "$f: PASS ($(grep -c warning: "$TMP/log") warnings)"; cat "$TMP/log"
  else
    echo "$f: FAIL"; cat "$TMP/log"; fail=1
  fi
done
echo "STATIC_CHECK_OVERALL: $([ $fail -eq 0 ] && echo PASS || echo FAIL)"
exit $fail
