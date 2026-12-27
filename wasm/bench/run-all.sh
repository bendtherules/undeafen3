#!/usr/bin/env bash
# Benchmark matrix: undeafen3 WebAssembly (Node.js and headless Chromium) vs
# the native CLI and, optionally, an older undeafen3 WASM build and the
# upstream DeepFilterNet Rust/tract WASM build.
#
#   wasm/bench/run-all.sh IN.s16 WEIGHTS.bin OUTDIR
#
# IN.s16: headerless s16le 48 kHz mono speech (a few minutes). Results go to
# OUTDIR/results.tsv (one line per configuration: median x realtime over REPS
# runs, all runs, peak RSS of the largest process, parity vs native
# --threads 1) and are printed.
#
# Environment (all optional except NATIVE):
#   NATIVE=build/undeafen3      native CLI (reference output: --threads 1)
#   NATIVE_V3=...               a second native build (e.g. -march=x86-64-v3)
#   BASE_TREE=...               an older undeafen3 WASM release tree (dist/, lib/,
#                               node/) for before/after rows
#   LIBDF_GLUE=...              upstream DeepFilterNet wasm-pack output (df.js, df_bg.wasm)
#   CHROMIUM=/usr/bin/chromium  set CHROMIUM= (empty) to skip browser runs
#   REPS=3                      runs per configuration (median reported)
#   CPUS1=2-5                   CPU set for single-file runs (one CCD, 4 CPUs)
#   CPUS8=0-7                   CPU set for 8 parallel files
#   CPUS16=0-15                 CPU set for 16 parallel files
#   ONLY=regex                  run only configurations whose name matches
set -uo pipefail

here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd -- "$here/../.." && pwd)"
[ $# -eq 3 ] || { echo "usage: $0 IN.s16 WEIGHTS.bin OUTDIR" >&2; exit 2; }
IN="$(realpath "$1")"; W="$(realpath "$2")"; OUT="$3"
mkdir -p "$OUT"; OUT="$(realpath "$OUT")"
NATIVE="${NATIVE:-$repo/build/undeafen3}"
REPS="${REPS:-3}"; CPUS1="${CPUS1:-2-5}"; CPUS8="${CPUS8:-0-7}"; CPUS16="${CPUS16:-0-15}"
CHROMIUM="${CHROMIUM-/usr/bin/chromium}"
ONLY="${ONLY:-.}"
DIST="$repo/wasm/dist"
CMP="$repo/wasm/node/compare.mjs"
RES="$OUT/results.tsv"
audio_s=$(( $(stat -c %s "$IN") / 96000 ))
[ -x "$NATIVE" ] || { echo "native CLI not found: $NATIVE (make)" >&2; exit 1; }
printf 'config\tcpus\tx_median\tx_runs\tpeak_rss_mb\tparity_vs_native_t1\n' > "$RES"

# Reference: native --threads 1.
"$NATIVE" "$W" --threads 1 < "$IN" > "$OUT/ref.s16" 2>/dev/null

median() { tr ' ' '\n' | grep -v '^$' | sort -n | awk '{a[NR]=$1} END{print a[int((NR+1)/2)]}'; }
# compare.mjs exits 1 below corr 0.99999 (chunked baselines); keep its line anyway.
parity() { if [ -s "$1" ]; then node "$CMP" "$OUT/ref.s16" "$1" | sed 's/^len /len=/'; else echo "n/a"; fi; }

# run NAME CPUS OUTFILE -- CMD... : CMD prints x realtime on its last line as
# x=NUMBER (see the wrappers below). Records median, runs, peak RSS, parity.
run() {
  local name=$1 cpus=$2 outf=$3; shift 4
  [[ $name =~ $ONLY ]] || return 0
  local xs="" rss=0
  for _ in $(seq "$REPS"); do
    # The wrappers are exported shell functions, run by a pinned bash.
    local log; log=$( { /usr/bin/time -f 'RSSKB=%M' taskset -c "$cpus" bash -c '"$@"' _ "$@"; } 2>&1 )
    xs="$xs $(echo "$log" | grep -o 'x=[0-9.]*' | tail -1 | cut -d= -f2)"
    local r; r=$(echo "$log" | grep -o 'RSSKB=[0-9]*' | tail -1 | cut -d= -f2)
    [ -n "$r" ] && [ "$r" -gt "$rss" ] && rss=$r
  done
  local p; p=$(parity "$outf")
  printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$name" "$cpus" "$(echo "$xs" | median)" "${xs# }" "$((rss / 1024))" "$p" | tee -a "$RES"
}

# Wrappers that end with a line containing x=<x realtime>.
nat() { local bin=$1 t=$2 o=$3; "$bin" "$W" --threads "$t" < "$IN" > "$o" 2> "$o.log"; grep -o 'x=[0-9.]*' "$o.log"; }
natpar() {  # N independent native processes (--threads 1), aggregate x
  local bin=$1 n=$2 o=$3 t0 t1; t0=$(date +%s.%N)
  for i in $(seq "$n"); do "$bin" "$W" --threads 1 < "$IN" > "$o.$i" 2>/dev/null & done; wait
  t1=$(date +%s.%N); cp "$o.1" "$o"; rm -f "$o".[0-9]*
  awk -v a="$audio_s" -v n="$n" -v t0="$t0" -v t1="$t1" 'BEGIN { printf "x=%.1f\n", a * n / (t1 - t0) }'
}
wasm1() {  # wasm1 DIST THREADS OUT [SIMD]
  local dist=$1 t=$2 o=$3 simd=${4:-standard}
  node "$repo/wasm/node/run.mjs" "$IN" "$o" "$W" --threads "$t" --dist "$dist" --simd "$simd" 2>&1 | sed 's/x_process=/x=/'
}
multi() { local dist=$1 n=$2 mode=$3 o=$4; node "$here/multi.mjs" "$IN" "$W" --files "$n" --mode "$mode" --dist "$dist" --out "$o" | sed 's/x_aggregate=/x=/'; }
libdf() { local n=$1 o=$2; node "$here/libdf.mjs" --glue "$LIBDF_GLUE" "$IN" "$o" --workers "$n" --lead-in 2 2>&1 | sed 's/x_process=/x=/'; }

export IN W OUT repo here audio_s LIBDF_GLUE="${LIBDF_GLUE:-}" BASE_TREE="${BASE_TREE:-}"
export -f nat natpar wasm1 multi libdf

echo "== Node.js $(node --version), input $audio_s s, $REPS runs each"
for t in 1 3; do run "native t$t" "$CPUS1" "$OUT/nat$t.s16" -- nat "$NATIVE" "$t" "$OUT/nat$t.s16"; done
if [ -n "${NATIVE_V3:-}" ]; then
  for t in 1 3; do run "native-v3 t$t" "$CPUS1" "$OUT/natv3_$t.s16" -- nat "$NATIVE_V3" "$t" "$OUT/natv3_$t.s16"; done
fi
run "native 8 procs x t1" "$CPUS8" "$OUT/natp8.s16" -- natpar "$NATIVE" 8 "$OUT/natp8.s16"
run "native 16 procs x t1" "$CPUS16" "$OUT/natp16.s16" -- natpar "$NATIVE" 16 "$OUT/natp16.s16"
if [ -n "${LIBDF_GLUE:-}" ]; then
  run "libdf 1 worker" "$CPUS1" "$OUT/ld1.s16" -- libdf 1 "$OUT/ld1.s16"
  run "libdf 4 workers chunked" "$CPUS1" "$OUT/ld4.s16" -- libdf 4 "$OUT/ld4.s16"
  run "libdf 8 workers chunked" "$CPUS8" "$OUT/ld8.s16" -- libdf 8 "$OUT/ld8.s16"
fi
if [ -n "${BASE_TREE:-}" ]; then
  basew() { local t=$1 o=$2; node "$BASE_TREE/node/run.mjs" "$IN" "$o" "$W" --threads "$t" 2>&1 | sed 's/x_process=/x=/'; }
  basem() { local n=$1 o=$2; node "$here/multi.mjs" "$IN" "$W" --files "$n" --dist "$BASE_TREE/dist" \
    --lib "$BASE_TREE/lib/undeafen3.mjs" --out "$o" | sed 's/x_aggregate=/x=/'; }
  export -f basew basem
  for t in 1 2 3; do run "base wasm t$t" "$CPUS1" "$OUT/base$t.s16" -- basew "$t" "$OUT/base$t.s16"; done
  run "base wasm 8 workers" "$CPUS8" "$OUT/basem8.s16" -- basem 8 "$OUT/basem8.s16"
fi
for t in 1 2 3; do run "wasm t$t" "$CPUS1" "$OUT/w$t.s16" -- wasm1 "$DIST" "$t" "$OUT/w$t.s16"; done
for t in 1 3; do run "wasm relaxed t$t" "$CPUS1" "$OUT/wr$t.s16" -- wasm1 "$DIST" "$t" "$OUT/wr$t.s16" relaxed; done
run "wasm 8 workers" "$CPUS8" "$OUT/wm8.s16" -- multi "$DIST" 8 workers "$OUT/wm8.s16"
run "wasm pool 8" "$CPUS8" "$OUT/wp8.s16" -- multi "$DIST" 8 pool "$OUT/wp8.s16"
run "wasm 16 workers" "$CPUS16" "$OUT/wm16.s16" -- multi "$DIST" 16 workers "$OUT/wm16.s16"
run "wasm pool 16" "$CPUS16" "$OUT/wp16.s16" -- multi "$DIST" 16 pool "$OUT/wp16.s16"

if [ -n "$CHROMIUM" ] && [ -x "$CHROMIUM" ]; then
  echo "== $("$CHROMIUM" --version 2>/dev/null)"
  ln -sf "$IN" "$OUT/in.s16"; ln -sf "$W" "$OUT/w.bin"
  port=$((8200 + RANDOM % 500))
  args=(--data "$OUT" --port "$port"); [ -n "${LIBDF_GLUE:-}" ] && args+=(--libdf "$LIBDF_GLUE")
  # The page loads builds from /<dist>/ under wasm/: expose BASE_TREE there.
  [ -n "${BASE_TREE:-}" ] && ln -sfn "$(realpath "$BASE_TREE")" "$DIST/.base"
  node "$here/server.mjs" "${args[@]}" > "$OUT/server.log" 2>&1 &
  srv=$!
  sleep 0.5
  browser() {  # browser NAME CPUS CFG [DIST LIB]
    [[ $1 =~ $ONLY ]] || return 0
    local url="http://127.0.0.1:$port/bench/browser.html?in=in.s16&w=w.bin&reps=$REPS&cfg=$3&dist=${4:-dist}&lib=${5:-lib/undeafen3.mjs}"
    local out; out=$(taskset -c "$2" node "$here/chromium.mjs" "$url" | grep -v '^JSON')
    echo "$out" | grep -E "^(u3|libdf)" | while read -r line; do
      printf 'chromium %s\t%s\t%s\t\t\t%s\n' "$1" "$2" "$(echo "$line" | grep -o 'x=[0-9.]*' | cut -d= -f2)" \
        "sha=$(echo "$line" | grep -o 'sha=[0-9a-f]*' | cut -d= -f2)" | tee -a "$RES"
    done
  }
  browser "wasm t1" "$CPUS1" "u3:1:1"
  browser "wasm t3" "$CPUS1" "u3:3:1"
  browser "wasm 8 files" "$CPUS8" "u3:1:8"
  if [ -n "${BASE_TREE:-}" ]; then
    browser "base wasm t1" "$CPUS1" "u3:1:1" "dist/.base/dist" "dist/.base/lib/undeafen3.mjs"
    browser "base wasm t3" "$CPUS1" "u3:3:1" "dist/.base/dist" "dist/.base/lib/undeafen3.mjs"
  fi
  if [ -n "${LIBDF_GLUE:-}" ]; then
    browser "libdf 1 worker" "$CPUS1" "libdf:1:2"
    browser "libdf 4 workers chunked" "$CPUS1" "libdf:4:2"
    browser "libdf 8 workers chunked" "$CPUS8" "libdf:8:2"
  fi
  kill "$srv"
  rm -f "$DIST/.base"
  echo "Node output sha256 for comparison with the chromium rows:"
  for f in w1 ld1 ld4 ld8 base1; do [ -s "$OUT/$f.s16" ] && echo "  $f $(sha256sum < "$OUT/$f.s16" | cut -c1-64)"; done
fi
echo "results: $RES"
