#!/bin/bash
# m1_tq1_floor.sh - Wave 2 Syllabus (W2-EBE) M1 gate, number 5: sub-4-bit floor (llama.cpp TQ1_0, Metal).
#
# Pins (verified 2026-12-23):
#   llama.cpp tag b13542 = commit 8f504eec6c21bf13002fb32ffde8996deb14744f
#     = merge commit of PR #35093 "metal: add TQ1_0 ternary matmul support"
#       (merged 2026-12-20T06:42:55Z = 2026-12-20 01:42:55 AM ET)
#   model: brunopio/Llama3-8B-1.58-100B-tokens-GGUF @ d0edcae1715f2be182b9885a9d8ef8209f2d74d9
#     file Llama3-8B-1.58-100B-tokens-TQ1_0.gguf (2,207,544,064 bytes, ungated)
#     sha256 83282fd9a6871536d773758d8c9b7d54f299122405a0f4a396e6bd60c581d337
#     GGUF header: general.file_type = 36 (MOSTLY_TQ1_0); 224 tensors of type TQ1_0 (ggml type 34)
#     llama.cpp b13542 defines LLAMA_FTYPE_MOSTLY_TQ1_0 = 36 and GGML_TYPE_TQ1_0 = 34.
#     Model context_length = 8192, so depth 4096 + 128 generated fits.
#
# Benchmark: llama-bench text generation of 128 tokens at depth 4096 (-p 0 -n 128 -d 4096),
# all layers on the Metal GPU (-ngl 99), 3 repetitions (-r 3), default warm-up enabled.
#
# Usage: bash m1_tq1_floor.sh
set -uo pipefail

LLAMA_TAG="b13542"
LLAMA_COMMIT="8f504eec6c21bf13002fb32ffde8996deb14744f"
MODEL_REPO="brunopio/Llama3-8B-1.58-100B-tokens-GGUF"
MODEL_REV="d0edcae1715f2be182b9885a9d8ef8209f2d74d9"
MODEL_FILE="Llama3-8B-1.58-100B-tokens-TQ1_0.gguf"
MODEL_SHA256="83282fd9a6871536d773758d8c9b7d54f299122405a0f4a396e6bd60c581d337"
MODEL_BYTES="2207544064"
DEPTH=4096
NGEN=128
REPS=3

WORK="${M1_GATE_DIR:-$HOME/m1_instrumentation}"
SRC="$WORK/llama.cpp-$LLAMA_TAG"
MODEL_DIR="$WORK/models"
MODEL_PATH="$MODEL_DIR/$MODEL_FILE"
JSON_OUT="$WORK/m1_tq1_floor.json"

fail() {
  echo "ERROR: $*" >&2
  echo "M1_GATE|TQ1_0_FLOOR|status=ERROR|reason=$*"
  exit 1
}

mkdir -p "$WORK" "$MODEL_DIR" || fail "cannot create $WORK"
cd "$WORK" || fail "cannot cd $WORK"

echo "=== m1_tq1_floor (W2-EBE M1 gate instrumentation) ==="
echo "macOS                          : $(sw_vers -productVersion 2>/dev/null || echo unknown) ($(sw_vers -buildVersion 2>/dev/null || echo unknown))"
echo "hw.model                       : $(sysctl -n hw.model 2>/dev/null || echo unknown)"
echo "chip                           : $(sysctl -n machdep.cpu.brand_string 2>/dev/null || echo unknown)"
echo "llama.cpp pin                  : $LLAMA_TAG ($LLAMA_COMMIT)"
echo "model pin                      : $MODEL_REPO@$MODEL_REV/$MODEL_FILE"

command -v git >/dev/null 2>&1 || fail "git not found (install Xcode Command Line Tools: xcode-select --install)"
command -v cmake >/dev/null 2>&1 || fail "cmake not found (install with: brew install cmake)"
command -v curl >/dev/null 2>&1 || fail "curl not found"
PY="$(command -v python3 || true)"

# ---- 1. pinned llama.cpp source ----
if [ ! -d "$SRC/.git" ]; then
  git clone --quiet --depth 1 --branch "$LLAMA_TAG" https://github.com/ggml-org/llama.cpp "$SRC" || fail "git clone failed"
fi
HAVE="$(git -C "$SRC" rev-parse HEAD)"
[ "$HAVE" = "$LLAMA_COMMIT" ] || fail "llama.cpp checkout is $HAVE, expected $LLAMA_COMMIT"
echo "llama.cpp checkout             : $HAVE (OK)"

# ---- 2. build llama-bench with Metal ----
BIN="$SRC/build/bin/llama-bench"
if [ ! -x "$BIN" ]; then
  cmake -S "$SRC" -B "$SRC/build" -DGGML_METAL=ON -DCMAKE_BUILD_TYPE=Release >"$WORK/m1_tq1_cmake.log" 2>&1 || { tail -20 "$WORK/m1_tq1_cmake.log"; fail "cmake configure failed (see m1_tq1_cmake.log)"; }
  cmake --build "$SRC/build" --target llama-bench -j "$(sysctl -n hw.ncpu)" >"$WORK/m1_tq1_build.log" 2>&1 || { tail -20 "$WORK/m1_tq1_build.log"; fail "build failed (see m1_tq1_build.log)"; }
fi
[ -x "$BIN" ] || fail "llama-bench binary not found at $BIN"
echo "llama-bench                    : $BIN"

# ---- 3. pinned model download ----
if [ ! -f "$MODEL_PATH" ] || [ "$(stat -f %z "$MODEL_PATH")" != "$MODEL_BYTES" ]; then
  echo "downloading $MODEL_FILE (~2.21 GB) ..."
  curl -L --fail --retry 3 -o "$MODEL_PATH.part" \
    "https://huggingface.co/$MODEL_REPO/resolve/$MODEL_REV/$MODEL_FILE" || fail "model download failed"
  mv "$MODEL_PATH.part" "$MODEL_PATH"
fi
SIZE="$(stat -f %z "$MODEL_PATH")"
SHA="$(shasum -a 256 "$MODEL_PATH" | awk '{print $1}')"
echo "model size                     : $SIZE bytes (expected $MODEL_BYTES)"
echo "model sha256                   : $SHA"
[ "$SHA" = "$MODEL_SHA256" ] || fail "model sha256 mismatch"
echo "GGUF type                      : TQ1_0 (general.file_type 36 = MOSTLY_TQ1_0, verified from header)"

# ---- 4. benchmark: tg128 at depth 4096 ----
echo
echo "--- llama-bench: -p 0 -n $NGEN -d $DEPTH -ngl 99 -r $REPS (warm-up enabled) ---"
"$BIN" -m "$MODEL_PATH" -p 0 -n "$NGEN" -d "$DEPTH" -ngl 99 -r "$REPS" -o json >"$JSON_OUT" 2>"$WORK/m1_tq1_bench.stderr"
RC=$?
cat "$WORK/m1_tq1_bench.stderr" >&2
cat "$JSON_OUT"
[ $RC -eq 0 ] || fail "llama-bench exited with $RC"

# ---- 5. standardized line ----
if [ -n "$PY" ]; then
  "$PY" - "$JSON_OUT" "$LLAMA_TAG" "$LLAMA_COMMIT" "$MODEL_REPO" "$MODEL_REV" "$MODEL_FILE" "$DEPTH" "$NGEN" "$REPS" <<'PYEOF'
import json, sys
path, tag, commit, repo, rev, fname, depth, ngen, reps = sys.argv[1:10]
rows = json.load(open(path))
row = None
for r in rows:
    if int(r.get("n_gen", 0)) == int(ngen) and int(r.get("n_prompt", 0)) == 0 and int(r.get("n_depth", 0)) == int(depth):
        row = r
if row is None:
    print("M1_GATE|TQ1_0_FLOOR|status=PARSE_ERROR|reason=no_tg_row")
    sys.exit(2)
samples = row.get("samples_ts", [])
status = "OK" if len(samples) == int(reps) else "REPS_MISMATCH"
gpu = str(row.get("gpu_info", "unknown")).replace("|", "/")
backends = str(row.get("backends", "unknown")).replace("|", "/")
s = ",".join("%.2f" % float(x) for x in samples)
print(
    "M1_GATE|TQ1_0_FLOOR|status=%s|llama_cpp=%s@%s|build_commit=%s"
    "|model=%s@%s|file=%s|quant=TQ1_0|test=tg%s@d%s|depth=%s|n_gen=%s|reps=%d"
    "|ngl=%s|backends=%s|gpu=%s"
    "|tg_tps_mean=%.2f|tg_tps_stddev=%.2f|samples_ts=%s"
    "|model_size_bytes=%s|model_n_params=%s"
    % (status, tag, commit[:12], row.get("build_commit", "unknown"),
       repo, rev, fname, ngen, depth, depth, ngen, len(samples),
       row.get("n_gpu_layers", "?"), backends, gpu,
       float(row["avg_ts"]), float(row["stddev_ts"]), s,
       row.get("model_size", "?"), row.get("model_n_params", "?"))
)
PYEOF
else
  echo "python3 not found: read avg_ts / stddev_ts from $JSON_OUT manually"
  echo "M1_GATE|TQ1_0_FLOOR|status=NO_PYTHON|llama_cpp=$LLAMA_TAG@$LLAMA_COMMIT|model=$MODEL_REPO@$MODEL_REV|file=$MODEL_FILE|see=$JSON_OUT"
fi
