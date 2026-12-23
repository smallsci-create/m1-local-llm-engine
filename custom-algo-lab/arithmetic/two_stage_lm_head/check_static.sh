#!/bin/bash
# check_static.sh -- Linux static & CPU verification for Candidate #10 (Two-Stage LM Head)
# Wave 5 Cycle 1, Arithmetic Inventor (AL-2)
# Syntax check is CPU_VERIFIED only; all M1 GPU timings are PENDING_M1.
set -u
cd "$(dirname "$0")"

ENGINE_INC=/workspace/engine
STUB_INC=/workspace/wave3/builder_a/_verify_stubs
OBJC_INC=/usr/lib/gcc/x86_64-linux-gnu/14/include
fail=0
TMP=$(mktemp -d); trap 'rm -rf "$TMP"' EXIT

echo "== 1. CPU reference & byte-accounting unit tests (clang++ -std=c++17 -O2 -Wall -Wextra -Werror)"
if clang++ -std=c++17 -O2 -Wall -Wextra -Werror -I"$ENGINE_INC" test_cpu_ref.cpp -o "$TMP/test_cpu_ref" > "$TMP/log" 2>&1; then
  if "$TMP/test_cpu_ref" > cpu_test_output_linux.txt 2>&1; then
    cat cpu_test_output_linux.txt
    echo "cpu tests: PASS"
  else
    cat cpu_test_output_linux.txt
    echo "cpu tests: FAIL"; fail=1
  fi
else
  echo "cpu test build: FAIL"; cat "$TMP/log"; fail=1
fi

echo "== 2. Apple7 MSL syntax check against /workspace/engine/metal_syntax_stub.h"
sed -e 's/#include <metal_stdlib>//' -e 's/\[\[[^]]*\]\]//g' two_stage_lm_head_apple7.metal > "$TMP/k.metal"
if clang++ -x c++ -std=c++17 -fsyntax-only -Wall -Wextra -Werror -Wno-sometimes-uninitialized -I"$ENGINE_INC" -include "$ENGINE_INC/metal_syntax_stub.h" "$TMP/k.metal" > "$TMP/log" 2>&1; then
  echo "two_stage_lm_head_apple7.metal: PASS ($(grep -c 'warning:' "$TMP/log") warnings)"
else
  echo "two_stage_lm_head_apple7.metal: FAIL"; cat "$TMP/log"; fail=1
fi

echo "== 3. Apple7 threadgroup memory budget (<= 32,768 B) & forbidden-feature scan"
python3 - <<'PY' || fail=1
import re
src = open("two_stage_lm_head_apple7.metal").read()
def c(name):
    m = re.search(r"constant constexpr uint " + name + r"\s*=\s*(\d+)u", src)
    return int(m.group(1))
max_d, max_r, max_kpad, tile_v, simds = c("LM10_MAX_D"), c("LM10_MAX_R"), c("LM10_MAX_KPAD"), c("LM10_TILE_V"), c("LM10_TG_SIMDS")
budgets = {
    "lm_head_10a_stage1_u_q4g64": max_d * 4,
    "lm_head_10a_stage1_v_q4g64": max_r * 4,
    "lm_head_10b_stage1_ternary_exp010": max_kpad * 4,
    "lm_head_stage2_q4g64_indexed": max_d * 4,
    "lm_head_coarse_tile_topk_pass1": tile_v * 4 + tile_v * 4 + simds * 8,
}
ok = True
for k, b in budgets.items():
    print(f"  {k}: {b} B (<= 32768 B: {'PASS' if b <= 32768 else 'FAIL'})")
    if b > 32768:
        ok = False
raise SystemExit(0 if ok else 1)
PY
if grep -nE 'simdgroup_matrix|bfloat|mesh_|tensor' two_stage_lm_head_apple7.metal | grep -vE '^[0-9]+:[[:space:]]*//'; then
  echo "forbidden-feature scan: FAIL"; fail=1
else
  echo "forbidden-feature scan: PASS (zero M3+/M5 features)"
fi

echo "== 4. Objective-C++ M1 host harness syntax check"
if clang++ -fobjc-runtime=gnustep-2.0 -x objective-c++ -std=c++17 -fobjc-arc -fsyntax-only -Wall -Wextra -I"$ENGINE_INC" -I"$STUB_INC" -I"$OBJC_INC" run_m1_bench.mm > "$TMP/log" 2>&1; then
  echo "run_m1_bench.mm: PASS ($(grep -c 'warning:' "$TMP/log") warnings)"
else
  echo "run_m1_bench.mm: FAIL"; cat "$TMP/log"; fail=1
fi

echo "== 5. Shortlist-recall & quality stress test (10a vs 10b across peaky/zipfian/flat)"
if python3 stress_test_recall.py; then
  echo "stress test: PASS"
else
  echo "stress test: FAIL"; fail=1
fi

echo "CHECK_STATIC_OVERALL: $([ $fail -eq 0 ] && echo PASS || echo FAIL)"
exit $fail
