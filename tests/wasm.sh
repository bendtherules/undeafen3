#!/usr/bin/env bash
# Parity test for the WebAssembly build (wasm/build.sh threads) in Node.js.
#
# Needs: node 18+, ffmpeg, the WASM build in wasm/dist/, an exported weight
# file (UNDEAFEN3_WEIGHTS or weights/undeafen3_fp32.bin) and, for the native
# comparison, the native engine (UNDEAFEN3_BIN or build/undeafen3).
# Generates a 20-second tone-plus-noise clip and checks:
#   1. WASM output length is N - 1440 and correlates >= 0.99999 with native
#      --threads 1 (byte-identical is not expected: the native build uses FMA);
#   2. WASM --threads 1/2/3 (pthreads build) are byte-identical;
#   3. streaming in odd-sized chunks, --block 17 and Float32 input are
#      byte-identical to one process() call;
#   4. --atten-db 12 correlates >= 0.99999 with native --atten-db 12;
#   5. a pool of 3 engines sharing one weight copy (createUndeafen3Pool) and
#      3 parallel workers give byte-identical outputs to one engine;
#   6. the opt-in relaxed-SIMD build (if this Node supports relaxed SIMD) has
#      the same length and corr >= 0.99999 vs native;
#   7. the streaming WAV reader and resampler (tests/wasm-audio.mjs).
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_dir="$(cd -- "$script_dir/.." && pwd)"
BIN="${UNDEAFEN3_BIN:-$repo_dir/build/undeafen3}"
WEIGHTS="${UNDEAFEN3_WEIGHTS:-$repo_dir/weights/undeafen3_fp32.bin}"
RUN="$repo_dir/wasm/node/run.mjs"
CMP="$repo_dir/wasm/node/compare.mjs"

fail() { echo "FAIL: $*" >&2; exit 1; }
pass() { echo "ok: $*"; }

command -v node >/dev/null 2>&1 || fail "node not found"
command -v ffmpeg >/dev/null 2>&1 || fail "ffmpeg not found"
[ -f "$repo_dir/wasm/dist/undeafen3.wasm" ] || fail "WASM build missing (run wasm/build.sh threads)"
[ -f "$WEIGHTS" ] || fail "weights not found: $WEIGHTS"

TMP="$(mktemp -d "${TMPDIR:-/tmp}/undeafen3-wasm.XXXXXX")"
trap 'rm -rf -- "$TMP"' EXIT

# 20 s = 960000 samples -> 958560 output samples.
ffmpeg -nostdin -v error -y \
  -f lavfi -i "aevalsrc='0.3*sin(2*PI*(200+150*sin(2*PI*0.7*t))*t)*(0.5+0.5*sin(2*PI*3*t))':s=48000:d=20" \
  -f lavfi -i "anoisesrc=color=pink:sample_rate=48000:duration=20:amplitude=0.08:seed=11" \
  -filter_complex "[0:a][1:a]amix=inputs=2:duration=shortest:normalize=0" \
  -ac 1 -ar 48000 -f s16le "$TMP/in.s16"
expect=$((960000 - 1440))

node "$RUN" "$TMP/in.s16" "$TMP/w1.s16" "$WEIGHTS" 2> "$TMP/w1.log"
[ "$(($(wc -c < "$TMP/w1.s16")/2))" = "$expect" ] || fail "WASM output length is not N-1440"
pass "WASM output is N-1440 samples ($(cat "$TMP/w1.log"))"

if [ -x "$BIN" ]; then
  "$BIN" "$WEIGHTS" --threads 1 < "$TMP/in.s16" > "$TMP/n1.s16" 2>/dev/null
  node "$CMP" "$TMP/n1.s16" "$TMP/w1.s16" || fail "WASM vs native --threads 1"
  pass "WASM matches native --threads 1 (corr >= 0.99999, same length)"
  "$BIN" "$WEIGHTS" --threads 1 --atten-db 12 < "$TMP/in.s16" > "$TMP/n12.s16" 2>/dev/null
  node "$RUN" "$TMP/in.s16" "$TMP/w12.s16" "$WEIGHTS" --atten-db 12 2>/dev/null
  node "$CMP" "$TMP/n12.s16" "$TMP/w12.s16" || fail "WASM vs native --atten-db 12"
  pass "WASM --atten-db 12 matches native"
else
  echo "skip: native engine not found at $BIN (native comparison)"
fi

if [ -f "$repo_dir/wasm/dist/undeafen3-mt.wasm" ]; then
  for t in 2 3; do
    node "$RUN" "$TMP/in.s16" "$TMP/w$t.s16" "$WEIGHTS" --threads "$t" 2>/dev/null
    node "$CMP" --identical "$TMP/w1.s16" "$TMP/w$t.s16" >/dev/null || fail "WASM --threads $t differs"
  done
  pass "WASM --threads 1/2/3 byte-identical"
else
  echo "skip: pthreads build not found (wasm/build.sh threads)"
fi

node "$RUN" "$TMP/in.s16" "$TMP/wc.s16" "$WEIGHTS" --chunk 12345 2>/dev/null
node "$CMP" --identical "$TMP/w1.s16" "$TMP/wc.s16" >/dev/null || fail "chunked streaming differs"
node "$RUN" "$TMP/in.s16" "$TMP/wb.s16" "$WEIGHTS" --block 17 2>/dev/null
node "$CMP" --identical "$TMP/w1.s16" "$TMP/wb.s16" >/dev/null || fail "--block 17 differs"
node "$RUN" "$TMP/in.s16" "$TMP/wf.s16" "$WEIGHTS" --float 2>/dev/null
node "$CMP" --identical "$TMP/w1.s16" "$TMP/wf.s16" >/dev/null || fail "Float32 input differs"
pass "streaming chunks, --block 17 and Float32 input byte-identical"

MULTI="$repo_dir/wasm/bench/multi.mjs"
if [ -f "$repo_dir/wasm/dist/undeafen3-mt.wasm" ]; then
  node "$MULTI" "$TMP/in.s16" "$WEIGHTS" --files 3 --mode pool --out "$TMP/wp.s16" >/dev/null || fail "pool outputs differ"
  node "$CMP" --identical "$TMP/w1.s16" "$TMP/wp.s16" >/dev/null || fail "pool output differs from one engine"
  node "$MULTI" "$TMP/in.s16" "$WEIGHTS" --files 3 --out "$TMP/wm.s16" >/dev/null || fail "parallel worker outputs differ"
  node "$CMP" --identical "$TMP/w1.s16" "$TMP/wm.s16" >/dev/null || fail "parallel worker output differs from one engine"
  pass "pool (shared weights) and parallel workers byte-identical to one engine"
fi

if [ -f "$repo_dir/wasm/dist/undeafen3-relaxed.wasm" ] && \
   node -e "import('$repo_dir/wasm/lib/undeafen3.mjs').then((m) => process.exit(m.relaxedSimdSupported() ? 0 : 1))"; then
  node "$RUN" "$TMP/in.s16" "$TMP/wr.s16" "$WEIGHTS" --simd relaxed 2>/dev/null
  if [ -x "$BIN" ]; then
    node "$CMP" "$TMP/n1.s16" "$TMP/wr.s16" || fail "relaxed-SIMD build vs native"
    pass "relaxed-SIMD build matches native --threads 1 (corr >= 0.99999, same length)"
  fi
  for t in 2 3; do
    node "$RUN" "$TMP/in.s16" "$TMP/wr$t.s16" "$WEIGHTS" --simd relaxed --threads "$t" 2>/dev/null
    node "$CMP" --identical "$TMP/wr.s16" "$TMP/wr$t.s16" >/dev/null || fail "relaxed --threads $t differs"
  done
  pass "relaxed-SIMD --threads 1/2/3 byte-identical"
else
  echo "skip: relaxed-SIMD build or runtime support missing"
fi

node "$script_dir/wasm-audio.mjs" || fail "audio helpers"
echo "all wasm tests passed"
