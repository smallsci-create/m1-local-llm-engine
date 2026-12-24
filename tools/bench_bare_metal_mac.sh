#!/usr/bin/env bash
# =============================================================================
# bench_bare_metal_mac.sh - turnkey bare-metal Apple Silicon benchmark harness
#
# Runs on a physical 16 GB Apple Silicon Mac (base M1 baseline, or M2/M3/M4):
#   1. captures chip / hw.model / hv_vmm_present / RAM / iogpu.wired_limit_mb /
#      sw_vers / thermal state (before + after) and derives a strict provenance tag
#   2. builds engine_host, model_runner, m1_bandwidth_probe and offline-compiles
#      every engine/*.metal shader (-Wall -Werror) in an isolated build dir
#   3. runs the 1 GiB bandwidth + GPU-wireable RAM probe
#   4. runs warm alternating speed + parity vs mlx-lm for Qwen2.5-0.5B-Instruct-4bit
#      and Qwen3-0.6B-4bit (plus Qwen3-8B-4bit / DeepSeek-V2-Lite if present)
#   5. emits <out-dir>/bare_metal_report.json and <out-dir>/bare_metal_report.md
#
# Provenance: CI_MEASURED_M1 / CI_MEASURED_APPLE_SILICON (virtualized),
#             MEASURED_M1 (bare-metal base Apple M1 only), MEASURED_<CHIP> (other
#             bare-metal Apple Silicon). Never fabricates an unrun metric.
# The repository tree is never written to; all outputs go under --out-dir.
# Compatible with macOS /bin/bash 3.2 (no associative arrays, no ${var,,}).
# =============================================================================
set -euo pipefail

SCRIPT_PATH="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/$(basename "${BASH_SOURCE[0]}")"
REPO_ROOT="$(cd "$(dirname "$SCRIPT_PATH")/.." && pwd)"

OUT_DIR=""
MODELS_ARG=""
CKPT_DIR="$REPO_ROOT/checkpoints"
QWEN3_8B_DIR=""
DEEPSEEK_DIR=""
DOWNLOAD_MISSING=0
TOKENS=200
WARMUP=1
RUNS=5
SKIP_MLX=0
SKIP_PROBE=0
SKIP_BUILD=0
MOCK_FLAG=0
PROBE_SECONDS=30
PROBE_WARMUP=3
PYTHON_BIN="${PYTHON_BIN:-python3}"

usage() {
  cat <<'EOF'
Usage: bench_bare_metal_mac.sh [options]

  --out-dir DIR           Output directory (default: ./bare_metal_bench_<YYYYmmdd_HHMMSS>)
  --models LIST           Comma list of: qwen25-0.5b, qwen3-0.6b, qwen3-8b, deepseek-v2-lite, all
                          (default: qwen25-0.5b,qwen3-0.6b; qwen3-8b / deepseek-v2-lite are
                          auto-added when their dir is passed or found locally)
  --checkpoints-dir DIR   Local checkpoint root (default: <repo>/checkpoints)
  --qwen3-8b-dir DIR      Explicit Qwen3-8B-4bit MLX checkpoint dir
  --deepseek-dir DIR      Explicit DeepSeek-V2-Lite-Chat-4bit MLX checkpoint dir
  --download-missing      Download missing HF MLX checkpoints into <--checkpoints-dir>
                          (uses HF_TOKEN from env if set; never hardcoded)
  --tokens N              Decode tokens for the configurable-length parity run (default: 200).
                          Note: tools/verify_e2e_metal_vs_mlx.py itself is fixed at 50 tokens.
  --warmup N              engine_host --warmup-runs for the configurable parity run (default: 1)
  --runs N                Warm alternating Metal<->mlx-lm pairs (default: 5)
  --probe-seconds N       Bandwidth probe timed seconds (default: 30, the M1 gate default)
  --probe-warmup N        Bandwidth probe warm-up seconds (default: 3)
  --skip-mlx              Skip mlx-lm comparison (engine_host speed + probe still run)
  --skip-probe            Skip the bandwidth / wireable probe
  --skip-build            Reuse binaries already present in <out-dir>/build
  --mock                  Mark this run as a MOCK DRY RUN (also BENCH_MOCK_MODE=1). Mock mode is
                          also forced when the macOS host backstop fails (no
                          /System/Library/CoreServices/SystemVersion.plist, sw_vers product name
                          not macOS / Mac OS X, or empty hw.model). Mock runs stamp
                          MOCK_<provenance> in EVERY file under the output dir, write
                          "mock": true, and fail (exit 3) if any bare provenance tag remains.
  -h, --help              Show this help
EOF
}

die() { echo "ERROR: $*" >&2; exit 2; }
need_val() { [ "$2" -ge 2 ] || die "$1 requires a value"; }
is_uint() { [[ "$1" =~ ^[0-9]+$ ]]; }

while [ $# -gt 0 ]; do
  case "$1" in
    --out-dir)          need_val "$1" $#; OUT_DIR="$2"; shift 2 ;;
    --models)           need_val "$1" $#; MODELS_ARG="$2"; shift 2 ;;
    --checkpoints-dir)  need_val "$1" $#; CKPT_DIR="$2"; shift 2 ;;
    --qwen3-8b-dir)     need_val "$1" $#; QWEN3_8B_DIR="$2"; shift 2 ;;
    --deepseek-dir)     need_val "$1" $#; DEEPSEEK_DIR="$2"; shift 2 ;;
    --download-missing) DOWNLOAD_MISSING=1; shift ;;
    --tokens)           need_val "$1" $#; TOKENS="$2"; shift 2 ;;
    --warmup)           need_val "$1" $#; WARMUP="$2"; shift 2 ;;
    --runs)             need_val "$1" $#; RUNS="$2"; shift 2 ;;
    --probe-seconds)    need_val "$1" $#; PROBE_SECONDS="$2"; shift 2 ;;
    --probe-warmup)     need_val "$1" $#; PROBE_WARMUP="$2"; shift 2 ;;
    --skip-mlx)         SKIP_MLX=1; shift ;;
    --skip-probe)       SKIP_PROBE=1; shift ;;
    --skip-build)       SKIP_BUILD=1; shift ;;
    --mock)             MOCK_FLAG=1; shift ;;
    -h|--help)          usage; exit 0 ;;
    *)                  usage >&2; die "unknown option: $1" ;;
  esac
done

for v in TOKENS WARMUP RUNS PROBE_SECONDS PROBE_WARMUP; do
  is_uint "${!v}" || die "$v must be a non-negative integer (got '${!v}')"
done
[ "$TOKENS" -ge 1 ] || die "--tokens must be >= 1"
[ "$RUNS" -ge 1 ] || die "--runs must be >= 1"

OS_NAME="$(uname -s)"
if [ "$OS_NAME" != "Darwin" ]; then
  die "this harness targets macOS on Apple Silicon (uname -s = $OS_NAME)"
fi

# ------------------------------------------------------------ mock detection --
# Mock mode: explicit --mock, BENCH_MOCK_MODE=1, or the macOS host backstop below.
# (No PATH-based uname/sysctl checks: Homebrew/Nix Macs may shadow system tools.)
MOCK=0
MOCK_REASONS=""
add_reason() { MOCK=1; MOCK_REASONS="${MOCK_REASONS:+$MOCK_REASONS,}$1"; }
[ "$MOCK_FLAG" = "1" ] && add_reason "flag"
[ "${BENCH_MOCK_MODE:-}" = "1" ] && add_reason "env"

TS="$(date +%Y%m%d_%H%M%S)"
[ -n "$OUT_DIR" ] || OUT_DIR="./bare_metal_bench_$TS"
mkdir -p "$OUT_DIR"
OUT_DIR="$(cd "$OUT_DIR" && pwd)"
BUILD_DIR="$OUT_DIR/build"
LOG_DIR="$OUT_DIR/logs"
mkdir -p "$BUILD_DIR" "$LOG_DIR" "$OUT_DIR/raw"
mkdir -p "$CKPT_DIR"
CKPT_DIR="$(cd "$CKPT_DIR" && pwd)"

log() { echo "[bench] $*" | tee -a "$OUT_DIR/harness.log" >&2; }


# ---------------------------------------------------------------- telemetry --
sysctl_get() { sysctl -n "$1" 2>/dev/null || true; }
CHIP="$(sysctl_get machdep.cpu.brand_string)"
HW_MODEL="$(sysctl_get hw.model)"
HV_VMM="$(sysctl_get kern.hv_vmm_present)"
MEM_BYTES="$(sysctl_get hw.memsize)"
WIRED_RAW="$(sysctl iogpu.wired_limit_mb 2>/dev/null || true)"
if [ -n "$WIRED_RAW" ]; then WIRED_LIMIT="$WIRED_RAW"; else WIRED_LIMIT="unset/unavailable"; fi
SW_PRODUCT="$(sw_vers -productName 2>/dev/null || true)"
SW_VERSION="$(sw_vers -productVersion 2>/dev/null || true)"
SW_BUILD="$(sw_vers -buildVersion 2>/dev/null || true)"
MEM_GIB=""
if is_uint "${MEM_BYTES:-x}"; then MEM_GIB="$(awk -v b="$MEM_BYTES" 'BEGIN{printf "%.2f", b/1073741824}')"; fi

# macOS host backstop: a genuine macOS host has the SystemVersion plist, reports
# sw_vers product name macOS / Mac OS X, and a non-empty hw.model. If any check
# fails (e.g. PATH-injected mock binaries on Linux), force mock mode so that no
# bare MEASURED_* / CI_MEASURED_* tag can be emitted.
BACKSTOP_FAIL=""
[ -f /System/Library/CoreServices/SystemVersion.plist ] || BACKSTOP_FAIL="no_SystemVersion.plist"
case "$SW_PRODUCT" in
  macOS|"Mac OS X") ;;
  *) BACKSTOP_FAIL="${BACKSTOP_FAIL:+$BACKSTOP_FAIL,}sw_vers_productName='$SW_PRODUCT'" ;;
esac
[ -n "$HW_MODEL" ] || BACKSTOP_FAIL="${BACKSTOP_FAIL:+$BACKSTOP_FAIL,}empty_hw.model"
[ -n "$BACKSTOP_FAIL" ] && add_reason "non_macos_host_backstop($BACKSTOP_FAIL)"
MOCK_REASON="null"
[ "$MOCK" = "1" ] && MOCK_REASON="$MOCK_REASONS"


thermal_snapshot() { # never fails
  local t b
  t="$(pmset -g therm 2>/dev/null || true)"
  b="$(pmset -g batt 2>/dev/null || true)"
  [ -n "$t" ] || t="unavailable"
  [ -n "$b" ] || b="unavailable"
  printf 'pmset -g therm:\n%s\npmset -g batt:\n%s\n' "$t" "$b"
}
THERMAL_BEFORE="$(thermal_snapshot)"
printf '%s\n' "$THERMAL_BEFORE" > "$OUT_DIR/raw/thermal_before.txt"

# --------------------------------------------------------------- provenance --
VIRTUALIZED=0
VIRT_REASONS=""
case "$HW_MODEL" in VirtualMac*) VIRTUALIZED=1; VIRT_REASONS="hw.model=$HW_MODEL" ;; esac
if [ "${HV_VMM:-0}" = "1" ]; then VIRTUALIZED=1; VIRT_REASONS="${VIRT_REASONS:+$VIRT_REASONS, }kern.hv_vmm_present=1"; fi
if [ "${GITHUB_ACTIONS:-}" = "true" ]; then VIRTUALIZED=1; VIRT_REASONS="${VIRT_REASONS:+$VIRT_REASONS, }GITHUB_ACTIONS=true"; fi

CHIP_KEY="UNKNOWN"
case "$CHIP" in
  "Apple M1") CHIP_KEY="M1" ;;
  "Apple M1 Pro") CHIP_KEY="M1_PRO" ;;
  "Apple M1 Max") CHIP_KEY="M1_MAX" ;;
  "Apple M1 Ultra") CHIP_KEY="M1_ULTRA" ;;
  "Apple M"*)
    rest="${CHIP#Apple M}"; gen="${rest%% *}"; tier="${rest#"$gen"}"; tier="${tier# }"
    CHIP_KEY="M${gen}"
    if [ -n "$tier" ]; then CHIP_KEY="${CHIP_KEY}_$(echo "$tier" | tr 'a-z ' 'A-Z_')"; fi ;;
  *) CHIP_KEY="UNKNOWN" ;;
esac

if [ "$VIRTUALIZED" = "1" ]; then
  if [ "$CHIP_KEY" = "M1" ]; then PROVENANCE="CI_MEASURED_M1"; else PROVENANCE="CI_MEASURED_APPLE_SILICON"; fi
  PROV_NOTE="Virtualized Apple Silicon runner ($VIRT_REASONS); NOT a bare-metal MEASURED_M1 baseline."
elif [ "$CHIP_KEY" = "M1" ]; then
  PROVENANCE="MEASURED_M1"
  PROV_NOTE="Bare-metal base Apple M1: this is the MEASURED_M1 baseline."
else
  PROVENANCE="MEASURED_${CHIP_KEY}"
  PROV_NOTE="Bare-metal ${CHIP:-unknown chip}: timings are valid for this chip only; only bare-metal base Apple M1 counts as the MEASURED_M1 baseline."
fi
UNDERLYING_PROVENANCE="$PROVENANCE"
if [ "$MOCK" = "1" ]; then
  PROVENANCE="MOCK_$PROVENANCE"
  PROV_NOTE="MOCK DRY RUN - NOT REAL HARDWARE DATA. $(printf '%s' "$PROV_NOTE" | sed -E 's/(^|[^A-Z0-9_])((CI_)?MEASURED_)/\1MOCK_\2/g')"
  echo "[MOCK DRY RUN] mock mode active ($MOCK_REASON): NOT real hardware data; provenance will be prefixed MOCK_ in every output file." >&2
fi
log "chip='$CHIP' hw.model='$HW_MODEL' hv_vmm_present='${HV_VMM:-n/a}' -> provenance=$PROVENANCE"
log "mock=$MOCK mock_reason=$MOCK_REASON"

# -------------------------------------------------------------- checkpoints --
model_repo() {
  case "$1" in
    qwen25-0.5b) echo "mlx-community/Qwen2.5-0.5B-Instruct-4bit" ;;
    qwen3-0.6b) echo "mlx-community/Qwen3-0.6B-4bit" ;;
    qwen3-8b) echo "mlx-community/Qwen3-8B-4bit" ;;
    deepseek-v2-lite) echo "mlx-community/DeepSeek-V2-Lite-Chat-4bit-mlx" ;;
  esac
}
model_dirname() {
  case "$1" in
    qwen25-0.5b) echo "Qwen2.5-0.5B-Instruct-4bit" ;;
    qwen3-0.6b) echo "Qwen3-0.6B-4bit" ;;
    qwen3-8b) echo "Qwen3-8B-4bit" ;;
    deepseek-v2-lite) echo "DeepSeek-V2-Lite-Chat-4bit-mlx" ;;
  esac
}
is_ckpt() { [ -n "${1:-}" ] && [ -f "$1/config.json" ] && ls "$1"/*.safetensors >/dev/null 2>&1; }

find_ckpt() { # prints dir or nothing
  local key="$1" d repo cache snap base
  d="$(model_dirname "$key")"; repo="$(model_repo "$key")"
  case "$key" in
    qwen3-8b) if is_ckpt "$QWEN3_8B_DIR"; then echo "$QWEN3_8B_DIR"; return 0; fi ;;
    deepseek-v2-lite) if is_ckpt "$DEEPSEEK_DIR"; then echo "$DEEPSEEK_DIR"; return 0; fi ;;
  esac
  for base in "$CKPT_DIR" "$HOME/models"; do
    if is_ckpt "$base/$d"; then echo "$base/$d"; return 0; fi
  done
  for cache in "${HF_HOME:+$HF_HOME/hub}" "$HOME/.cache/huggingface/hub"; do
    [ -n "$cache" ] || continue
    for snap in "$cache/models--${repo//\//--}/snapshots/"*; do
      if is_ckpt "$snap"; then echo "$snap"; return 0; fi
    done
  done
  return 0
}

download_ckpt() { # $1 key -> prints dir on success
  local key="$1" repo dst base f
  repo="$(model_repo "$key")"; dst="$CKPT_DIR/$(model_dirname "$key")"
  mkdir -p "$dst"
  base="https://huggingface.co/$repo/resolve/main"
  if command -v hf >/dev/null 2>&1; then
    hf download "$repo" --local-dir "$dst" >>"$LOG_DIR/download_$key.log" 2>&1 || true
  elif command -v huggingface-cli >/dev/null 2>&1; then
    huggingface-cli download "$repo" --local-dir "$dst" >>"$LOG_DIR/download_$key.log" 2>&1 || true
  fi
  if ! is_ckpt "$dst"; then
    for f in config.json tokenizer.json tokenizer_config.json vocab.json merges.txt special_tokens_map.json added_tokens.json model.safetensors.index.json model.safetensors; do
      if [ ! -f "$dst/$f" ]; then
        if [ -n "${HF_TOKEN:-}" ]; then
          curl -fL --retry 3 -sS -H "Authorization: Bearer ${HF_TOKEN}" "$base/$f" -o "$dst/$f.tmp" >>"$LOG_DIR/download_$key.log" 2>&1 \
            && mv "$dst/$f.tmp" "$dst/$f" || rm -f "$dst/$f.tmp"
        else
          curl -fL --retry 3 -sS "$base/$f" -o "$dst/$f.tmp" >>"$LOG_DIR/download_$key.log" 2>&1 \
            && mv "$dst/$f.tmp" "$dst/$f" || rm -f "$dst/$f.tmp"
        fi
      fi
    done
  fi
  if is_ckpt "$dst"; then echo "$dst"; fi
  return 0
}

# model selection
SELECTED=""
add_sel() { case ",$SELECTED," in *",$1,"*) ;; *) SELECTED="${SELECTED:+$SELECTED,}$1" ;; esac; }
if [ -z "$MODELS_ARG" ]; then
  add_sel qwen25-0.5b; add_sel qwen3-0.6b
  for k in qwen3-8b deepseek-v2-lite; do
    if [ -n "$(find_ckpt "$k")" ]; then add_sel "$k"; fi
  done
elif [ "$MODELS_ARG" = "all" ]; then
  SELECTED="qwen25-0.5b,qwen3-0.6b,qwen3-8b,deepseek-v2-lite"
else
  SELECTED="$MODELS_ARG"
fi
IFS=',' read -r -a SEL_ARR <<< "$SELECTED"
for k in "${SEL_ARR[@]}"; do
  [ -n "$(model_repo "$k")" ] || die "unknown model key '$k' (use qwen25-0.5b,qwen3-0.6b,qwen3-8b,deepseek-v2-lite,all)"
done
log "models: $SELECTED"

# -------------------------------------------------------------------- build --
ENGINE_SRC="$REPO_ROOT/engine"
PROBE_SRC="$REPO_ROOT/m1_instrumentation/m1_bandwidth_probe.mm"
[ -d "$ENGINE_SRC" ] || die "engine dir not found: $ENGINE_SRC"
# Copy engine sources into the isolated build dir so runtime .metal compilation
# (engine_host reads ./*.metal relative to cwd) never writes into the repo.
ENGINE_RUN="$BUILD_DIR/engine"
mkdir -p "$ENGINE_RUN"
for f in "$ENGINE_SRC"/*.metal "$ENGINE_SRC"/*.h "$ENGINE_SRC"/*.hpp "$ENGINE_SRC"/*.mm "$ENGINE_SRC"/*.cpp; do
  [ -f "$f" ] && cp "$f" "$ENGINE_RUN"/
done

BUILD_STATUS="OK"; BUILD_NOTES=""
SHADERS_TOTAL=0; SHADERS_OK=0; SHADER_WARNINGS=0
HOST_BIN="$BUILD_DIR/engine_host"; CPU_BIN="$BUILD_DIR/model_runner"; PROBE_BIN="$BUILD_DIR/m1_bandwidth_probe"

record_build() { # name rc logfile
  if [ "$2" -ne 0 ]; then BUILD_STATUS="FAIL"; BUILD_NOTES="${BUILD_NOTES:+$BUILD_NOTES; }$1 failed (rc=$2)"
    log "BUILD FAIL: $1 (rc=$2), see $3"
  else log "build ok: $1"; fi
}

if [ "$SKIP_BUILD" = "1" ] && [ -x "$HOST_BIN" ]; then
  log "--skip-build: reusing binaries in $BUILD_DIR"
  for f in "$ENGINE_RUN"/*.metal; do [ -f "$f" ] && SHADERS_TOTAL=$((SHADERS_TOTAL + 1)); done
else
  rc=0
  clang++ -std=c++17 -O3 -fobjc-arc -Wall -Wextra -framework Metal -framework Foundation \
    "$ENGINE_RUN/engine_host.mm" -o "$HOST_BIN" >"$LOG_DIR/build_engine_host.log" 2>&1 || rc=$?
  record_build "engine_host" "$rc" "$LOG_DIR/build_engine_host.log"

  rc=0
  clang++ -std=c++17 -O2 -Wall -Wextra "$ENGINE_RUN/model_runner.cpp" -o "$CPU_BIN" -lm \
    >"$LOG_DIR/build_model_runner.log" 2>&1 || rc=$?
  record_build "model_runner" "$rc" "$LOG_DIR/build_model_runner.log"

  if [ "$SKIP_PROBE" = "0" ]; then
    rc=0
    if [ -f "$PROBE_SRC" ]; then
      clang++ -std=c++17 -O3 -fobjc-arc -Wall -Wextra -framework Metal -framework Foundation \
        "$PROBE_SRC" -o "$PROBE_BIN" >"$LOG_DIR/build_probe.log" 2>&1 || rc=$?
    else rc=127; echo "probe source missing: $PROBE_SRC" > "$LOG_DIR/build_probe.log"; fi
    record_build "m1_bandwidth_probe" "$rc" "$LOG_DIR/build_probe.log"
  fi

  AIRS=()
  for f in "$ENGINE_RUN"/*.metal; do
    [ -f "$f" ] || continue
    SHADERS_TOTAL=$((SHADERS_TOTAL + 1))
    name="$(basename "$f" .metal)"; rc=0
    ( cd "$ENGINE_RUN" && xcrun -sdk macosx metal -std=metal3.0 -O2 -Wall -Werror -c "$name.metal" -o "$BUILD_DIR/$name.air" ) \
      >"$LOG_DIR/shader_$name.log" 2>&1 || rc=$?
    if [ "$rc" -eq 0 ]; then SHADERS_OK=$((SHADERS_OK + 1)); AIRS+=("$BUILD_DIR/$name.air"); fi
    if grep -qi 'warning' "$LOG_DIR/shader_$name.log" 2>/dev/null; then SHADER_WARNINGS=$((SHADER_WARNINGS + 1)); fi
    record_build "shader $name" "$rc" "$LOG_DIR/shader_$name.log"
  done
  if [ "${#AIRS[@]}" -gt 0 ] && [ "$SHADERS_OK" -eq "$SHADERS_TOTAL" ]; then
    rc=0
    xcrun -sdk macosx metallib "${AIRS[@]}" -o "$BUILD_DIR/apple7_engine.metallib" \
      >"$LOG_DIR/metallib.log" 2>&1 || rc=$?
    record_build "metallib" "$rc" "$LOG_DIR/metallib.log"
  fi
fi
if [ ! -x "$HOST_BIN" ] || [ ! -x "$CPU_BIN" ]; then
  BUILD_STATUS="FAIL"; BUILD_NOTES="${BUILD_NOTES:+$BUILD_NOTES; }engine_host or model_runner binary missing"
fi

# -------------------------------------------------------------------- probe --
PROBE_STATUS="SKIPPED"
if [ "$SKIP_PROBE" = "1" ]; then
  PROBE_STATUS="SKIPPED_BY_FLAG"
elif [ ! -x "$PROBE_BIN" ]; then
  PROBE_STATUS="SKIPPED_BUILD_FAILED"
else
  rc=0
  "$PROBE_BIN" --mib 1024 --warmup "$PROBE_WARMUP" --seconds "$PROBE_SECONDS" \
    >"$OUT_DIR/raw/bandwidth_probe.txt" 2>&1 || rc=$?
  if [ "$rc" -eq 0 ]; then PROBE_STATUS="OK"; else PROBE_STATUS="FAIL_RC_$rc"; fi
  log "bandwidth probe: $PROBE_STATUS"
fi

# ------------------------------------------------------ structured A/B JSON --
AB_STATUS="SKIPPED_BUILD_FAILED"; BL_STATUS="SKIPPED_BUILD_FAILED"
if [ -x "$HOST_BIN" ]; then
  rc=0; ( cd "$ENGINE_RUN" && "$HOST_BIN" --m1-ci-ab --json ) >"$OUT_DIR/raw/m1_ci_ab.json" 2>"$LOG_DIR/m1_ci_ab.err" || rc=$?
  if [ "$rc" -eq 0 ]; then AB_STATUS="OK"; else AB_STATUS="FAIL_RC_$rc"; fi
  rc=0; ( cd "$ENGINE_RUN" && "$HOST_BIN" --bench-layer --ctx 4096 --kv-fmt q4 --lm-mode 10a --active-k 3 --json ) \
    >"$OUT_DIR/raw/bench_layer.json" 2>"$LOG_DIR/bench_layer.err" || rc=$?
  if [ "$rc" -eq 0 ]; then BL_STATUS="OK"; else BL_STATUS="FAIL_RC_$rc"; fi
fi

# ---------------------------------------------------- configurable parity ----
# Standalone helper (written into the out dir, not the repo) for N-token greedy
# parity + step-0 logit comparison vs mlx-lm with configurable --tokens.
HELPER="$BUILD_DIR/parity_tokens.py"
cat > "$HELPER" <<'PYEOF'
#!/usr/bin/env python3
"""N-token greedy parity: engine_host (Metal) vs mlx-lm, plus step-0 full-vocab logits.
Emits PARITY_N|... and LOGIT_N|... lines. Gate: step-0 rel_l2 <= 0.005 (same as
tools/verify_e2e_metal_vs_mlx.py) and exact greedy match == N."""
import argparse, subprocess, sys, tempfile, os
import numpy as np
import mlx.core as mx
from mlx_lm import load as mlx_load
from mlx_lm.models.cache import make_prompt_cache

LIMIT = 0.005

def mlx_greedy(model, ids, n):
    cache = make_prompt_cache(model)
    lg = model(mx.array([ids], dtype=mx.int32), cache=cache)[0, -1, :].astype(mx.float32)
    mx.eval(lg)
    step0 = np.array(lg, dtype=np.float32)
    out = [int(mx.argmax(lg).item())]
    for _ in range(n - 1):
        lg = model(mx.array([[out[-1]]], dtype=mx.int32), cache=cache)[0, -1, :].astype(mx.float32)
        mx.eval(lg)
        out.append(int(mx.argmax(lg).item()))
    return out, step0

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", required=True)
    ap.add_argument("--model-name", required=True)
    ap.add_argument("--host-bin", required=True)
    ap.add_argument("--engine-dir", required=True)
    ap.add_argument("--tokens", type=int, default=200)
    ap.add_argument("--warmup-runs", type=int, default=1)
    a = ap.parse_args()
    model, tok = mlx_load(a.ckpt_dir)
    worst_rel = 0.0
    all_ok = True
    with tempfile.TemporaryDirectory() as td:
        for label, prompt in [("prompt1", "The capital of France is"),
                              ("prompt2", "Explain in one sentence what a prime number is:")]:
            ids = tok.encode(prompt, add_special_tokens=False)
            x_ids, x_l0 = mlx_greedy(model, ids, a.tokens)
            dump = os.path.join(td, label + ".bin")
            cmd = [a.host_bin, "--e2e-dir", a.ckpt_dir, "--prompt-ids", ",".join(map(str, ids)),
                   "--max-new-tokens", str(a.tokens), "--warmup-runs", str(a.warmup_runs),
                   "--dump-logits", dump]
            p = subprocess.run(cmd, cwd=a.engine_dir, capture_output=True, text=True)
            if p.returncode != 0:
                print("PARITY_N|model=%s|run=%s|status=ENGINE_FAIL|rc=%d" % (a.model_name, label, p.returncode))
                print(p.stderr[-2000:], file=sys.stderr)
                all_ok = False
                continue
            m_ids, m_line = [], ""
            for line in p.stdout.splitlines():
                s = line.strip()
                if s.startswith("GEN_IDS="):
                    m_ids = [int(v) for v in s.split("=", 1)[1].split(",") if v]
                elif s.startswith("M1_E2E_METAL|"):
                    m_line = s
            n = min(len(x_ids), len(m_ids))
            matches = sum(1 for i in range(n) if x_ids[i] == m_ids[i])
            first_div = next((i for i in range(n) if x_ids[i] != m_ids[i]), None)
            ok = (matches == a.tokens and len(m_ids) == a.tokens)
            all_ok = all_ok and ok
            print("  [%s] mlx-lm : %r" % (label, tok.decode(x_ids)))
            print("  [%s] metal  : %r" % (label, tok.decode(m_ids)))
            print("  [%s] metal metrics: %s" % (label, m_line))
            print("PARITY_N|model=%s|run=%s|matches=%d|total=%d|metal_len=%d|first_div=%s|status=%s" % (
                a.model_name, label, matches, a.tokens, len(m_ids),
                first_div if first_div is not None else "NONE", "PASS" if ok else "MISS"))
            m_l0 = np.fromfile(dump, dtype=np.float32) if os.path.exists(dump) else np.zeros(0, dtype=np.float32)
            if m_l0.size != x_l0.size or not np.all(np.isfinite(m_l0)):
                print("LOGIT_N|model=%s|run=%s|status=FAIL_SIZE_OR_NONFINITE|metal_size=%d|mlx_size=%d" % (
                    a.model_name, label, m_l0.size, x_l0.size))
                all_ok = False
                continue
            d = m_l0 - x_l0
            rel = float(np.linalg.norm(d) / np.linalg.norm(x_l0))
            mx_abs = float(np.max(np.abs(d)))
            worst_rel = max(worst_rel, rel)
            lok = rel <= LIMIT
            all_ok = all_ok and lok
            print("LOGIT_N|model=%s|run=%s|rel_l2=%.6e|max_abs=%.6e|limit=%s|status=%s" % (
                a.model_name, label, rel, mx_abs, LIMIT, "PASS" if lok else "MISS"))
    print("PARITY_N_SUMMARY|model=%s|tokens=%d|worst_rel_l2=%.6e|status=%s" % (
        a.model_name, a.tokens, worst_rel, "PASS" if all_ok else "MISS"))
    return 0 if all_ok else 1

if __name__ == "__main__":
    sys.exit(main())
PYEOF

# mlx-lm-only baseline (used for DeepSeek-V2-Lite, whose MoE+MLA E2E path is not
# wired into engine_host --e2e-dir yet).
MLX_ONLY="$BUILD_DIR/mlx_only_baseline.py"
cat > "$MLX_ONLY" <<'PYEOF'
#!/usr/bin/env python3
"""mlx-lm-only greedy baseline: prints decoded text and MLX_ONLY|... timing line."""
import argparse, statistics, time
import mlx.core as mx
from mlx_lm import load as mlx_load
from mlx_lm.models.cache import make_prompt_cache

def gen(model, ids, n):
    cache = make_prompt_cache(model)
    t0 = time.perf_counter()
    lg = model(mx.array([ids], dtype=mx.int32), cache=cache)[0, -1, :]
    mx.eval(lg)
    prefill = time.perf_counter() - t0
    out = [int(mx.argmax(lg).item())]
    t1 = time.perf_counter()
    for _ in range(n - 1):
        lg = model(mx.array([[out[-1]]], dtype=mx.int32), cache=cache)[0, -1, :]
        mx.eval(lg)
        out.append(int(mx.argmax(lg).item()))
    dec = time.perf_counter() - t1
    return out, prefill, max(n - 1, 1) / max(dec, 1e-9)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", required=True)
    ap.add_argument("--model-name", required=True)
    ap.add_argument("--tokens", type=int, default=200)
    ap.add_argument("--runs", type=int, default=5)
    a = ap.parse_args()
    model, tok = mlx_load(a.ckpt_dir)
    prompt = "Explain in one sentence what a prime number is:"
    ids = tok.encode(prompt, add_special_tokens=False)
    out, _, _ = gen(model, ids, a.tokens)
    print("  mlx-lm decoded (%d tok): %r" % (a.tokens, tok.decode(out)))
    gen(model, ids, min(16, a.tokens))
    tps, pf = [], []
    for _ in range(a.runs):
        _, p, t = gen(model, ids, a.tokens)
        tps.append(t); pf.append(len(ids) / max(p, 1e-9))
    print("MLX_ONLY|model=%s|tokens=%d|runs=%d|mlx_decode_med=%.2f|mlx_decode_min=%.2f|mlx_decode_max=%.2f|mlx_prefill_med=%.2f" % (
        a.model_name, a.tokens, a.runs, statistics.median(tps), min(tps), max(tps), statistics.median(pf)))

if __name__ == "__main__":
    main()
PYEOF

MLX_OK=0
MLX_NOTE=""
if [ "$SKIP_MLX" = "1" ]; then
  MLX_NOTE="--skip-mlx given"
elif "$PYTHON_BIN" -c 'import mlx.core, mlx_lm, numpy' >/dev/null 2>&1; then
  MLX_OK=1
else
  MLX_NOTE="mlx-lm / mlx / numpy not importable by $PYTHON_BIN"
fi
log "mlx-lm available: $MLX_OK ${MLX_NOTE:+($MLX_NOTE)}"

VERIFY="$REPO_ROOT/tools/verify_e2e_metal_vs_mlx.py"
MANIFEST="$OUT_DIR/raw/models_manifest.tsv"
: > "$MANIFEST"

for key in "${SEL_ARR[@]}"; do
  name="$(model_dirname "$key")"
  ckpt="$(find_ckpt "$key")"
  if [ -z "$ckpt" ] && [ "$DOWNLOAD_MISSING" = "1" ]; then
    log "downloading $(model_repo "$key") ..."
    ckpt="$(download_ckpt "$key")"
  fi
  if [ -z "$ckpt" ]; then
    printf '%s\t%s\t\tSKIPPED_NOT_PRESENT\tcheckpoint not found locally\n' "$key" "$name" >> "$MANIFEST"
    log "$key: SKIPPED_NOT_PRESENT"
    continue
  fi
  ckpt="$(cd "$ckpt" && pwd)"

  if [ "$key" = "deepseek-v2-lite" ]; then
    # MoE + absorbed MLA E2E is not yet wired into engine_host --e2e-dir: mlx-lm baseline only.
    st="MLX_ONLY_ENGINE_MOE_MLA_NOT_WIRED"
    if [ "$MLX_OK" = "1" ]; then
      rc=0
      "$PYTHON_BIN" "$MLX_ONLY" --ckpt-dir "$ckpt" --model-name "$name" --tokens "$TOKENS" --runs "$RUNS" \
        >"$LOG_DIR/${key}_mlx_only.txt" 2>&1 || rc=$?
      if [ "$rc" -ne 0 ]; then st="MLX_ONLY_FAIL_RC_$rc"; fi
    else
      st="SKIPPED_MLX_UNAVAILABLE"
    fi
    printf '%s\t%s\t%s\t%s\tMoE+MLA Metal E2E path not yet wired into engine_host CLI; mlx-lm baseline only; --bench-layer JSON captured separately\n' \
      "$key" "$name" "$ckpt" "$st" >> "$MANIFEST"
    log "$key: $st"
    continue
  fi

  if [ ! -x "$HOST_BIN" ] || [ ! -x "$CPU_BIN" ]; then
    printf '%s\t%s\t%s\tSKIPPED_BUILD_FAILED\tengine_host or model_runner not built\n' "$key" "$name" "$ckpt" >> "$MANIFEST"
    log "$key: SKIPPED_BUILD_FAILED"
    continue
  fi

  if [ "$MLX_OK" = "1" ] && [ -f "$VERIFY" ]; then
    rc=0
    "$PYTHON_BIN" "$VERIFY" --ckpt-dir "$ckpt" --model-name "$name" --host-bin "$HOST_BIN" \
      --cpu-bin "$CPU_BIN" --engine-dir "$ENGINE_RUN" --alt-pairs "$RUNS" \
      >"$LOG_DIR/${key}_verify50.txt" 2>&1 || rc=$?
    rc2=0
    "$PYTHON_BIN" "$HELPER" --ckpt-dir "$ckpt" --model-name "$name" --host-bin "$HOST_BIN" \
      --engine-dir "$ENGINE_RUN" --tokens "$TOKENS" --warmup-runs "$WARMUP" \
      >"$LOG_DIR/${key}_parity${TOKENS}.txt" 2>&1 || rc2=$?
    printf '%s\t%s\t%s\tRAN\tverify_rc=%s parity_n_rc=%s\n' "$key" "$name" "$ckpt" "$rc" "$rc2" >> "$MANIFEST"
    log "$key: verify(50 tok) rc=$rc, parity(${TOKENS} tok) rc=$rc2"
  else
    # engine-only speed: warm runs of engine_host --e2e-dir on the real checkpoint, fixed token-id prompt
    rc=0
    : > "$LOG_DIR/${key}_engine_only.txt"
    r=0
    while [ "$r" -lt "$RUNS" ]; do
      ( cd "$ENGINE_RUN" && "$HOST_BIN" --e2e-dir "$ckpt" --prompt-ids 785,6722,315,9625,374 \
          --max-new-tokens "$TOKENS" --warmup-runs "$WARMUP" ) >>"$LOG_DIR/${key}_engine_only.txt" 2>&1 || rc=1
      r=$((r + 1))
    done
    est="ENGINE_ONLY"; [ "$rc" -eq 0 ] || est="ENGINE_ONLY_FAIL"
    printf '%s\t%s\t%s\t%s\tmlx skipped: %s; engine_rc=%s\n' "$key" "$name" "$ckpt" "$est" \
      "${MLX_NOTE:-verify script missing}" "$rc" >> "$MANIFEST"
    log "$key: $est rc=$rc"
  fi
done

THERMAL_AFTER="$(thermal_snapshot)"
printf '%s\n' "$THERMAL_AFTER" > "$OUT_DIR/raw/thermal_after.txt"

# ------------------------------------------------------------ report build --
REPORT_RC=0
PROVENANCE="$PROVENANCE" PROV_NOTE="$PROV_NOTE" CHIP="$CHIP" HW_MODEL="$HW_MODEL" HV_VMM="${HV_VMM:-}" \
MEM_BYTES="${MEM_BYTES:-}" MEM_GIB="$MEM_GIB" WIRED_LIMIT="$WIRED_LIMIT" \
SW_PRODUCT="$SW_PRODUCT" SW_VERSION="$SW_VERSION" SW_BUILD="$SW_BUILD" \
VIRTUALIZED="$VIRTUALIZED" OUT_DIR="$OUT_DIR" BUILD_STATUS="$BUILD_STATUS" \
BUILD_NOTES="$BUILD_NOTES" SHADERS_TOTAL="$SHADERS_TOTAL" SHADERS_OK="$SHADERS_OK" \
SHADER_WARNINGS="$SHADER_WARNINGS" PROBE_STATUS="$PROBE_STATUS" AB_STATUS="$AB_STATUS" BL_STATUS="$BL_STATUS" \
TOKENS="$TOKENS" RUNS="$RUNS" WARMUP="$WARMUP" MLX_OK="$MLX_OK" MLX_NOTE="$MLX_NOTE" \
THERMAL_BEFORE="$THERMAL_BEFORE" THERMAL_AFTER="$THERMAL_AFTER" REPO_ROOT="$REPO_ROOT" \
MOCK="$MOCK" MOCK_REASON="$MOCK_REASON" \
"$PYTHON_BIN" - <<'PYEOF' || REPORT_RC=$?
import json, os, re, datetime

E = os.environ
OUT = E["OUT_DIR"]; RAW = os.path.join(OUT, "raw"); LOGS = os.path.join(OUT, "logs")
PROV = E["PROVENANCE"]
BT = chr(96)

def rd(p):
    try:
        with open(p, errors="replace") as f:
            return f.read()
    except OSError:
        return ""

def kv(line):
    d = {}
    for part in line.strip().split("|")[1:]:
        if "=" in part:
            k, v = part.split("=", 1)
            d[k.strip()] = v.strip()
    return d

def num(x):
    if x is None:
        return None
    try:
        s = str(x)
        f = float(s)
        if "." not in s and "e" not in s.lower():
            return int(f)
        return f
    except (TypeError, ValueError):
        return None

def find_line(txt, prefix):
    for l in txt.splitlines():
        if l.strip().startswith(prefix):
            return l.strip()
    return ""

def load_json_loose(p):
    t = rd(p)
    for o, c in (("{", "}"), ("[", "]")):
        i = t.find(o); j = t.rfind(c)
        if i >= 0 and j > i:
            try:
                return json.loads(t[i:j + 1])
            except ValueError:
                pass
    return None

def median(a):
    if not a:
        return None
    s = sorted(a); n = len(s)
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2.0

def e2e_lines(txt):
    out = []
    for l in txt.splitlines():
        s = l.strip()
        if "M1_E2E_METAL|" in s:
            out.append(kv(s[s.index("M1_E2E_METAL|"):]))
    return out

def prefill_samples(txt):
    pf = []
    for d in e2e_lines(txt):
        pt, pm = num(d.get("prompt_tokens")), num(d.get("prefill_wall_ms"))
        if pt and pm:
            pf.append(round(pt / (pm / 1000.0), 2))
    return pf

# probe
probe = {"status": E["PROBE_STATUS"], "provenance": PROV}
ptxt = rd(os.path.join(RAW, "bandwidth_probe.txt"))
if ptxt:
    mem = find_line(ptxt, "M1_GATE|MEMORY|"); bw = find_line(ptxt, "M1_GATE|BANDWIDTH|")
    probe["memory_line"] = mem or None
    probe["bandwidth_line"] = bw or None
    if mem:
        m = kv(mem)
        probe["memory_status"] = m.get("status")
        for k in ["recommended_max_ws_gib", "wireable_probed_gib", "probe_cap_gib", "chunks_ok"]:
            probe[k] = num(m.get(k))
        probe["stop_reason"] = m.get("stop_reason")
    if bw:
        b = kv(bw)
        probe["bandwidth_status"] = b.get("status")
        for k in ["buf_mib", "warmup_s", "timed_s", "sustained_gbps", "gpu_sustained_gbps", "mean_gbps",
                  "stdev_gbps", "min_gbps", "max_gbps", "cv_pct"]:
            probe[k] = num(b.get(k))
        probe["checksum"] = b.get("checksum")
        probe["thermal_start"] = b.get("thermal_start")
        probe["thermal_end"] = b.get("thermal_end")

ab = {"m1_ci_ab_status": E["AB_STATUS"], "m1_ci_ab_json": load_json_loose(os.path.join(RAW, "m1_ci_ab.json")),
      "bench_layer_status": E["BL_STATUS"], "bench_layer_json": load_json_loose(os.path.join(RAW, "bench_layer.json")),
      "provenance": PROV}

TOK = int(E["TOKENS"])
NK = "parity_%dtok" % TOK
models = []
overall_fail = E["BUILD_STATUS"] != "OK"
if probe["status"].startswith("FAIL"):
    overall_fail = True

for row in rd(os.path.join(RAW, "models_manifest.tsv")).splitlines():
    if not row.strip():
        continue
    key, name, ckpt, status, note = (row.split("\t") + ["", "", "", "", ""])[:5]
    m = {"key": key, "name": name, "checkpoint_dir": ckpt or None, "status": status, "note": note,
         "provenance": PROV}
    if status.startswith("SKIPPED"):
        models.append(m); continue

    if key == "deepseek-v2-lite":
        t = rd(os.path.join(LOGS, key + "_mlx_only.txt"))
        l = find_line(t, "MLX_ONLY|")
        if l:
            d = kv(l)
            m["mlx_only"] = dict((k, num(d.get(k))) for k in ["tokens", "runs", "mlx_decode_med", "mlx_decode_min",
                                                               "mlx_decode_max", "mlx_prefill_med"])
        m["engine_parity"] = "PENDING_M1 (MoE+MLA E2E not wired into engine_host)"
        if "FAIL" in status:
            overall_fail = True
        models.append(m); continue

    if status.startswith("ENGINE_ONLY"):
        t = rd(os.path.join(LOGS, key + "_engine_only.txt"))
        g, w = [], []
        for d in e2e_lines(t):
            if num(d.get("gpu_tok_s")) is not None: g.append(num(d["gpu_tok_s"]))
            if num(d.get("wall_tok_s")) is not None: w.append(num(d["wall_tok_s"]))
        m["engine_only_speed"] = {"runs": len(g), "tokens": TOK, "metal_gpu_tok_s_median": median(g),
                                  "metal_wall_tok_s_median": median(w),
                                  "metal_prefill_wall_tok_s_median": median(prefill_samples(t)),
                                  "note": "fixed token-id prompt; parity vs mlx-lm not run"}
        m["parity"] = "SKIPPED (mlx-lm unavailable or --skip-mlx)"
        if "FAIL" in status:
            overall_fail = True
        models.append(m); continue

    # RAN: 50-token verify script + N-token parity helper
    t50 = rd(os.path.join(LOGS, "%s_verify50.txt" % key))
    tn = rd(os.path.join(LOGS, "%s_parity%d.txt" % (key, TOK)))
    vrc = re.search(r"verify_rc=(\d+)", note); prc = re.search(r"parity_n_rc=(\d+)", note)
    m["verify50_rc"] = int(vrc.group(1)) if vrc else None
    m["parity_n_rc"] = int(prc.group(1)) if prc else None

    p50 = []
    for l in t50.splitlines():
        if l.strip().startswith("PARITY_LINE|"):
            d = kv(l)
            p50.append({"run": d.get("run"), "matches": num(d.get("matches")), "total": num(d.get("total")),
                        "first_div": d.get("first_div")})
    m["parity_50tok_verify_script"] = p50

    lg = {}
    l = find_line(t50, "LOGIT_DIAG|")
    if l:
        d = kv(l)
        lg = {"mlx_dtype": d.get("mlx_dtype"), "metal_vs_mlx_rel_l2": num(d.get("metal_vs_mlx")),
              "metal_vs_mlx_status": d.get("metal_vs_mlx_status"), "metal_vs_cpu_rel_l2": num(d.get("metal_vs_cpu")),
              "mlx_vs_cpu_rel_l2": num(d.get("mlx_vs_cpu")), "gate": "step-0 full-vocab rel_l2 <= 0.005"}
    mm = re.search(r"\[Metal vs mlx-lm\s*\][^\n]*?max_abs=([0-9.eE+-]+)", t50)
    if mm:
        lg["metal_vs_mlx_max_abs"] = num(mm.group(1))
    m["logit_diag_step0"] = lg or None

    sp = {}
    l = find_line(t50, "SPEED_SUMMARY|")
    if l:
        d = kv(l)
        sp = dict((k, num(d.get(k))) for k in ["pairs", "metal_gpu_med", "metal_gpu_min", "metal_gpu_max",
                                                "metal_wall_med", "mlx_med", "mlx_min", "mlx_max",
                                                "delta_gpu_pct", "delta_wall_pct"])
        sp["tokens_per_trial"] = 50
        pf = prefill_samples(t50)
        if pf:
            sp["metal_prefill_wall_tok_s_samples"] = pf
            sp["metal_prefill_wall_tok_s_median"] = median(pf)
    m["speed_alternating_50tok"] = sp or None

    pn, ln = [], []
    for l in tn.splitlines():
        s = l.strip()
        if s.startswith("PARITY_N|"):
            d = kv(s)
            pn.append({"run": d.get("run"), "matches": num(d.get("matches")), "total": num(d.get("total")),
                       "first_div": d.get("first_div"), "status": d.get("status")})
        elif s.startswith("LOGIT_N|"):
            d = kv(s)
            ln.append({"run": d.get("run"), "rel_l2": num(d.get("rel_l2")), "max_abs": num(d.get("max_abs")),
                       "status": d.get("status")})
    ns = find_line(tn, "PARITY_N_SUMMARY|")
    blk = {"runs": pn, "step0_logits": ln, "summary_status": kv(ns).get("status") if ns else None}
    pf = prefill_samples(tn)
    if pf:
        blk["metal_prefill_wall_tok_s_samples"] = pf
    m[NK] = blk

    ok50 = bool(p50) and all(p["matches"] is not None and p["matches"] == p["total"] for p in p50)
    oklog = bool(lg) and str(lg.get("metal_vs_mlx_status", "")).startswith("PASS")
    okn = bool(ns) and kv(ns).get("status") == "PASS"
    ok = ok50 and oklog and okn and m["verify50_rc"] == 0 and m["parity_n_rc"] == 0
    m["verdict"] = "PASS" if ok else "FAIL"
    if not ok:
        overall_fail = True
    models.append(m)

IS_MOCK = E.get("MOCK") == "1"
report = {
    "report": "bare_metal_bench",
    "mock": IS_MOCK,
    "mock_reason": (E.get("MOCK_REASON") or None) if IS_MOCK else None,
    "provenance": PROV,
    "provenance_note": E["PROV_NOTE"],
    "generated_at_local": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
    "repo_root": E["REPO_ROOT"],
    "system": {
        "chip": E["CHIP"] or None, "hw_model": E["HW_MODEL"] or None,
        "kern_hv_vmm_present": E["HV_VMM"] or None, "virtualized": E["VIRTUALIZED"] == "1",
        "hw_memsize_bytes": num(E["MEM_BYTES"]), "physical_ram_gib": num(E["MEM_GIB"]),
        "iogpu_wired_limit_mb": E["WIRED_LIMIT"],
        "macos": " ".join(x for x in [E["SW_PRODUCT"], E["SW_VERSION"], E["SW_BUILD"]] if x) or None,
    },
    "thermal": {"before": E["THERMAL_BEFORE"], "after": E["THERMAL_AFTER"]},
    "build": {"status": E["BUILD_STATUS"], "notes": E["BUILD_NOTES"] or None,
              "shaders_total": num(E["SHADERS_TOTAL"]), "shaders_compiled_ok": num(E["SHADERS_OK"]),
              "shader_logs_with_warnings": num(E["SHADER_WARNINGS"]),
              "flags": "shaders: xcrun -sdk macosx metal -std=metal3.0 -O2 -Wall -Werror; host: clang++ -std=c++17 -O3 -fobjc-arc -Wall -Wextra -framework Metal -framework Foundation"},
    "bandwidth_probe": probe,
    "engine_structured": ab,
    "settings": {"tokens": TOK, "warmup_runs": int(E["WARMUP"]), "alternating_pairs": int(E["RUNS"]),
                 "mlx_available": E["MLX_OK"] == "1", "mlx_note": E["MLX_NOTE"] or None,
                 "verify_script_fixed_tokens": 50},
    "models": models,
    "overall": "FAIL" if overall_fail else "PASS",
}
with open(os.path.join(OUT, "bare_metal_report.json"), "w") as f:
    json.dump(report, f, indent=2)

def fmt(x):
    return "n/a" if x is None else str(x)
def code(x):
    return BT + str(x) + BT
FENCE = BT * 3

S = report["system"]
L = []
if IS_MOCK:
    L += ["> **MOCK DRY RUN — NOT REAL HARDWARE DATA.** All provenance tags are prefixed with %s and must never be cited as real Apple Silicon measurements." % code("MOCK_"),
          "",
          "> Mock reason: %s" % code(report["mock_reason"]), ""]
L += ["# Bare-Metal Apple Silicon Benchmark Report - %s" % code(PROV), "",
     "- Provenance: **%s** - %s" % (PROV, E["PROV_NOTE"]),
     "- Generated: %s" % report["generated_at_local"],
     "- Overall: **%s**" % report["overall"], "",
     "## System", "", "| Field | Value |", "|---|---|",
     "| Chip (%s) | %s |" % (code("machdep.cpu.brand_string"), fmt(S["chip"])),
     "| %s | %s |" % (code("hw.model"), fmt(S["hw_model"])),
     "| %s | %s |" % (code("kern.hv_vmm_present"), fmt(S["kern_hv_vmm_present"])),
     "| Virtualized | %s |" % S["virtualized"],
     "| Physical RAM | %s GiB (%s bytes) |" % (fmt(S["physical_ram_gib"]), fmt(S["hw_memsize_bytes"])),
     "| %s | %s |" % (code("iogpu.wired_limit_mb"), S["iogpu_wired_limit_mb"]),
     "| macOS | %s |" % fmt(S["macos"]), "",
     "## Build", "",
     "- Status: **%s**; shaders compiled %s: %s/%s; shader logs containing warnings: %s" % (
         report["build"]["status"], code("-Wall -Werror"), fmt(report["build"]["shaders_compiled_ok"]),
         fmt(report["build"]["shaders_total"]), fmt(report["build"]["shader_logs_with_warnings"]))]
if report["build"]["notes"]:
    L.append("- Notes: %s" % report["build"]["notes"])
L += ["", "## Bandwidth & GPU-wireable probe (%s)" % code(PROV), ""]
if probe.get("bandwidth_line") or probe.get("memory_line"):
    L += ["| Metric | Value |", "|---|---|",
          "| Status | %s |" % probe["status"],
          "| Buffer | %s MiB |" % fmt(probe.get("buf_mib")),
          "| Sustained wall-clock | %s GB/s |" % fmt(probe.get("sustained_gbps")),
          "| Sustained GPU-timestamp | %s GB/s |" % fmt(probe.get("gpu_sustained_gbps")),
          "| Per-sample min / max | %s / %s GB/s |" % (fmt(probe.get("min_gbps")), fmt(probe.get("max_gbps"))),
          "| recommendedMaxWorkingSetSize | %s GiB |" % fmt(probe.get("recommended_max_ws_gib")),
          "| GPU-wireable probed | %s GiB |" % fmt(probe.get("wireable_probed_gib")),
          "| Checksum | %s |" % fmt(probe.get("checksum"))]
else:
    L.append("- %s" % probe["status"])
L += ["", "## Models", "",
      "| Model | Status | 50-tok greedy match (verify script) | %d-tok greedy match | step-0 rel_l2 Metal vs mlx-lm (gate <= 0.005) | step-0 max_abs | Metal GPU tok/s (median, 50 tok) | Metal wall tok/s | mlx-lm tok/s | Delta GPU %% | Verdict |" % TOK,
      "|---|---|---|---|---|---|---|---|---|---|---|"]
for m in models:
    st = m["status"]
    if st.startswith("SKIPPED"):
        L.append("| %s | %s | - | - | - | - | - | - | - | - | %s |" % (m["name"], st, st)); continue
    if m["key"] == "deepseek-v2-lite":
        mo = m.get("mlx_only") or {}
        L.append("| %s | %s | PENDING_M1 | PENDING_M1 | PENDING_M1 | - | - | - | %s (mlx-lm only) | - | mlx-lm baseline only |" % (
            m["name"], st, fmt(mo.get("mlx_decode_med")))); continue
    if st.startswith("ENGINE_ONLY"):
        eo = m.get("engine_only_speed") or {}
        L.append("| %s | %s | SKIPPED | SKIPPED | SKIPPED | - | %s | %s | - | - | speed only |" % (
            m["name"], st, fmt(eo.get("metal_gpu_tok_s_median")), fmt(eo.get("metal_wall_tok_s_median")))); continue
    p50 = m.get("parity_50tok_verify_script") or []
    s50 = ", ".join("%s/%s" % (fmt(p["matches"]), fmt(p["total"])) for p in p50) or "n/a"
    pn = (m.get(NK) or {}).get("runs") or []
    sn = ", ".join("%s/%s" % (fmt(p["matches"]), fmt(p["total"])) for p in pn) or "n/a"
    lg = m.get("logit_diag_step0") or {}
    sp = m.get("speed_alternating_50tok") or {}
    L.append("| %s | %s | %s | %s | %s (%s) | %s | %s | %s | %s | %s | %s |" % (
        m["name"], st, s50, sn, fmt(lg.get("metal_vs_mlx_rel_l2")), fmt(lg.get("metal_vs_mlx_status")),
        fmt(lg.get("metal_vs_mlx_max_abs")), fmt(sp.get("metal_gpu_med")), fmt(sp.get("metal_wall_med")),
        fmt(sp.get("mlx_med")), fmt(sp.get("delta_gpu_pct")), m.get("verdict")))
notes = ["- %s: %s" % (m["name"], m["note"]) for m in models if m.get("note")]
if notes:
    L += ["", "Notes:", ""] + notes
L += ["", "## Engine structured outputs", "",
      "- %s: %s (raw/m1_ci_ab.json)" % (code("engine_host --m1-ci-ab --json"), ab["m1_ci_ab_status"]),
      "- %s: %s (raw/bench_layer.json)" % (code("engine_host --bench-layer --ctx 4096 --kv-fmt q4 --lm-mode 10a --active-k 3 --json"), ab["bench_layer_status"]),
      "", "## Thermal", "", "Before:", "", FENCE, report["thermal"]["before"], FENCE, "", "After:", "",
      FENCE, report["thermal"]["after"], FENCE, "",
      "All timings above carry provenance %s. Metrics that were not run are labeled SKIPPED_* or PENDING_M1; nothing is estimated." % code(PROV),
      ""]
with open(os.path.join(OUT, "bare_metal_report.md"), "w") as f:
    f.write("\n".join(L))
print("report: %s overall=%s provenance=%s" % (os.path.join(OUT, "bare_metal_report.json"), report["overall"], PROV))
PYEOF

# ------------------------------------------------- mock rewrite + zero-bare gate --
MOCK_GATE_RC=0
if [ "$MOCK" = "1" ]; then
  OUT_DIR="$OUT_DIR" "$PYTHON_BIN" - <<'PYEOF' || MOCK_GATE_RC=$?
import os, re, sys
OUT = os.environ["OUT_DIR"]
# A bare tag is (CI_)?MEASURED_... not already prefixed by MOCK_. Token boundary on the
# left excludes [A-Z0-9_], so MOCK_MEASURED_ and MOCK_CI_MEASURED_ are never re-prefixed.
BARE = re.compile(rb"(?<![A-Z0-9_])((?:CI_)?MEASURED_[A-Z0-9_]+)")
rewritten = []
skipped_binary = []
before = []
for root, dirs, files in os.walk(OUT):
    for fn in files:
        fp = os.path.join(root, fn)
        if os.path.islink(fp) or not os.path.isfile(fp):
            continue
        with open(fp, "rb") as f:
            hits = BARE.findall(f.read())
        if hits:
            before.append((os.path.relpath(fp, OUT), len(hits), sorted(set(h.decode("ascii", "replace") for h in hits))))
print("[MOCK DRY RUN] before rewrite: %d file(s) contained bare provenance tags" % len(before))
for rel, n, tags in sorted(before):
    print("[MOCK DRY RUN]   before %s: %d hit(s): %s" % (rel, n, ",".join(tags)))
for root, dirs, files in os.walk(OUT):
    for fn in files:
        fp = os.path.join(root, fn)
        if os.path.islink(fp) or not os.path.isfile(fp):
            continue
        with open(fp, "rb") as f:
            data = f.read()
        if b"\x00" in data:
            # Binary (compiled executable / .air / .metallib): cannot insert bytes without
            # breaking the file, so overwrite "MEAS" -> "MOCK" in place (same length):
            # CI_MEASURED_X -> CI_MOCKURED_X, MEASURED_X -> MOCKURED_X. Neither matches the gate.
            skipped_binary.append(os.path.relpath(fp, OUT))
            new, n = BARE.subn(lambda m: m.group(1).replace(b"MEAS", b"MOCK", 1), data)
            if n:
                assert len(new) == len(data)
                with open(fp, "wb") as f:
                    f.write(new)
                rewritten.append((os.path.relpath(fp, OUT) + " [binary, in-place MEAS->MOCK]", n))
            continue
        new, n = BARE.subn(rb"MOCK_\1", data)
        if n:
            with open(fp, "wb") as f:
                f.write(new)
            rewritten.append((os.path.relpath(fp, OUT), n))
print("[MOCK DRY RUN] rewrite: %d file(s) had bare provenance tags prefixed with MOCK_" % len(rewritten))
for rel, n in sorted(rewritten):
    print("[MOCK DRY RUN]   rewritten %s (%d tag(s))" % (rel, n))

bad = []
scanned = 0
for root, dirs, files in os.walk(OUT):
    for fn in files:
        fp = os.path.join(root, fn)
        if os.path.islink(fp) or not os.path.isfile(fp):
            continue
        scanned += 1
        with open(fp, "rb") as f:
            data = f.read()
        hits = BARE.findall(data)
        if hits:
            bad.append((os.path.relpath(fp, OUT), len(hits), sorted(set(h.decode("ascii", "replace") for h in hits))))
gate_path = os.path.join(OUT, "mock_gate.txt")
with open(gate_path, "w") as g:
    g.write("MOCK zero-bare-provenance-tag gate\n")
    g.write("files_scanned=%d\n" % scanned)
    g.write("binary_files_scanned=%d (binaries neutralized in place as MOCKURED_)\n" % len(skipped_binary))
    g.write("pattern=bare provenance tag regex, see tools/bench_bare_metal_mac.sh (token must not be prefixed by MOCK_)\n")
    if bad:
        g.write("result=FAIL\n")
        for rel, n, tags in bad:
            g.write("  %s: %d hit(s): %s\n" % (rel, n, ",".join(tags)))
    else:
        g.write("result=PASS (zero bare provenance tags in any file under OUT_DIR)\n")
if bad:
    print("[MOCK DRY RUN] GATE FAIL: bare provenance tags remain:", file=sys.stderr)
    for rel, n, tags in bad:
        print("  %s: %d hit(s): %s" % (rel, n, ",".join(tags)), file=sys.stderr)
    sys.exit(3)
print("[MOCK DRY RUN] GATE PASS: %d files scanned under %s, zero bare provenance tags" % (scanned, OUT))
PYEOF
  # Also gate the console-visible report summary lines.
fi
if [ "$MOCK_GATE_RC" -ne 0 ] && [ "$REPORT_RC" -eq 0 ]; then REPORT_RC="$MOCK_GATE_RC"; fi

echo
echo "==================== bare-metal benchmark summary ===================="
if [ "$MOCK" = "1" ]; then echo "[MOCK DRY RUN] NOT REAL HARDWARE DATA (reason: $MOCK_REASON)"; fi
echo "provenance : $PROVENANCE"
if [ "$MOCK" = "1" ] && [ "$MOCK_GATE_RC" -ne 0 ]; then echo "[MOCK DRY RUN] GATE FAILED (rc=$MOCK_GATE_RC)"; fi
echo "out dir    : $OUT_DIR"
echo "report     : $OUT_DIR/bare_metal_report.md  |  $OUT_DIR/bare_metal_report.json"
if [ -f "$OUT_DIR/bare_metal_report.md" ]; then sed -n '1,12p' "$OUT_DIR/bare_metal_report.md"; fi
echo "======================================================================"
exit "$REPORT_RC"
