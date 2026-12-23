#!/bin/bash
# run_m1_gate.sh - Wave 2 Syllabus (W2-EBE) coordinated M1 gate run (five numbers).
#
#   1+2. m1_bandwidth_probe : M1_GATE|MEMORY (GPU-wireable memory) and M1_GATE|BANDWIDTH
#   3.   m1_decode_baseline : M1_GATE|DECODE_BASELINE|role=dense_8b_4k   (Qwen3-8B-4bit @ 4K)
#   4.   m1_decode_baseline : M1_GATE|DECODE_BASELINE|role=moe_16b_a2.4b_1k and role=moe_16b_a2.4b_4k
#   5.   m1_tq1_floor.sh    : M1_GATE|TQ1_0_FLOOR (llama.cpp b13542, TQ1_0, tg128 @ depth 4096)
#
# Run from the directory containing the kit files:  bash run_m1_gate.sh
# Steps run strictly one after another. A failing step is recorded and the next step still runs.
set -uo pipefail

KIT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$KIT_DIR" || exit 1
LOG_DIR="$KIT_DIR/logs"
mkdir -p "$LOG_DIR"
STAMP="$(date +%Y%m%d-%H%M%S)"
SUMMARY="$LOG_DIR/m1_gate_summary_$STAMP.txt"

echo "=== W2-EBE M1 gate coordinated run ($STAMP) ==="
echo "kit dir: $KIT_DIR"

echo
echo "##### Step A: memory probe + streaming bandwidth (m1_bandwidth_probe) #####"
if clang++ -std=c++17 -O3 -fobjc-arc -Wall -Wextra -framework Metal -framework Foundation \
     m1_bandwidth_probe.mm -o m1_bandwidth_probe 2>&1 | tee "$LOG_DIR/m1_bandwidth_build_$STAMP.log"; then
  ./m1_bandwidth_probe 2>&1 | tee "$LOG_DIR/m1_bandwidth_probe_$STAMP.log"
else
  echo "M1_GATE|BANDWIDTH|status=ERROR|reason=build_failed"
fi

echo
echo "##### cooldown 60 s #####"
sleep 60

echo
echo "##### Step B: dense 8B 4-bit @4K + MoE 16B-A2.4B @1K/@4K (m1_decode_baseline --suite all) #####"
if [ ! -d .venv ]; then
  python3 -m venv .venv || echo "ERROR: venv creation failed"
fi
# shellcheck disable=SC1091
if [ -f .venv/bin/activate ]; then
  . .venv/bin/activate
  python -m pip install --quiet --upgrade pip
  python -m pip install --quiet "mlx==0.33.0" "mlx-lm==0.32.2" || echo "ERROR: pinned pip install failed"
  python m1_decode_baseline.py --suite all 2>&1 | tee "$LOG_DIR/m1_decode_baseline_$STAMP.log"
  deactivate
else
  echo "M1_GATE|DECODE_BASELINE|role=none|status=ERROR|reason=venv_missing"
fi

echo
echo "##### cooldown 60 s #####"
sleep 60

echo
echo "##### Step C: TQ1_0 floor (m1_tq1_floor.sh) #####"
bash m1_tq1_floor.sh 2>&1 | tee "$LOG_DIR/m1_tq1_floor_$STAMP.log"

echo
echo "##### M1 gate summary lines #####"
{
  grep -h "^M1_GATE|" "$LOG_DIR/m1_bandwidth_probe_$STAMP.log" 2>/dev/null
  grep -h "^M1_GATE|DECODE_BASELINE|role=" "$LOG_DIR/m1_decode_baseline_$STAMP.log" 2>/dev/null | awk '!seen[$0]++'
  grep -h "^M1_GATE|TQ1_0_FLOOR" "$LOG_DIR/m1_tq1_floor_$STAMP.log" 2>/dev/null
} | tee "$SUMMARY"
echo
echo "summary saved to $SUMMARY"
