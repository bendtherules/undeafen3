#!/usr/bin/env bash
# Build the undeafen3 WebAssembly module with Emscripten.
#
#   wasm/build.sh            single-threaded SIMD128 build  -> wasm/dist/undeafen3.{mjs,wasm}
#   wasm/build.sh threads    adds the pthreads build        -> wasm/dist/undeafen3-mt.{mjs,wasm}
#   wasm/build.sh relaxed    opt-in relaxed-SIMD (FMA) builds -> wasm/dist/undeafen3{,-mt}-relaxed.{mjs,wasm}
#   wasm/build.sh dist       all four builds + the release tree -> wasm/dist/undeafen3-wasm/
#
# Needs emcc on PATH (source emsdk_env.sh first, or set EMSDK to the emsdk
# directory). Output is a MODULARIZE'd ES module that runs in browsers, Web
# Workers and Node.js; wasm/lib/undeafen3.mjs is the public API on top of it.
# Environment: OUT_DIR=... writes the builds elsewhere; EXTRA_CXXFLAGS='...'
# adds compiler flags (experiments, e.g. EXTRA_CXXFLAGS='-DWASM_GEMV_RB=3').
set -euo pipefail

here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd -- "$here/.." && pwd)"
out="${OUT_DIR:-$here/dist}"
mode="${1:-single}"

if ! command -v emcc >/dev/null 2>&1; then
  if [ -n "${EMSDK:-}" ] && [ -f "$EMSDK/emsdk_env.sh" ]; then
    # shellcheck disable=SC1091
    source "$EMSDK/emsdk_env.sh" >/dev/null
  else
    echo "emcc not found: source emsdk_env.sh or set EMSDK=/path/to/emsdk" >&2
    exit 1
  fi
fi

mkdir -p "$out"

# Same math flags as the native build. WebAssembly SIMD128 has no fused
# multiply-add, so -ffp-contract=fast has no effect and every multiply and add
# is rounded separately (deterministic on every browser and CPU).
CXXFLAGS=(-O3 -msimd128 -std=c++17 -fno-math-errno -fno-trapping-math -ffp-contract=fast
  -I"$repo/src" -I"$repo/third_party/pocketfft" -Wno-unused-function)
read -r -a extra <<< "${EXTRA_CXXFLAGS:-}"
CXXFLAGS+=("${extra[@]}")

EXPORTS='_malloc,_free,_u3_create,_u3_model_create,_u3_model_destroy,_u3_create_from,_u3_push_s16,_u3_push_f32,_u3_flush,_u3_push_s16_async,_u3_push_f32_async,_u3_flush_async,_u3_wait,_u3_busy,_u3_reset,_u3_out_ptr,_u3_out_len,_u3_out_clear,_u3_model_seconds,_u3_threads,_u3_destroy,_u3_prof'
LDFLAGS=(-sMODULARIZE=1 -sEXPORT_ES6=1 -sEXPORT_NAME=createUndeafen3Module
  -sENVIRONMENT=web,worker,node -sALLOW_MEMORY_GROWTH=1 -sINITIAL_MEMORY=64MB
  -sMAXIMUM_MEMORY=2GB -sFILESYSTEM=0 -sSTACK_SIZE=1MB
  "-sEXPORTED_FUNCTIONS=$EXPORTS" -sEXPORTED_RUNTIME_METHODS=wasmMemory
  -sINCOMING_MODULE_JS_API=print,printErr,locateFile,wasmBinary,instantiateWasm,mainScriptUrlOrBlob)

# single NAME [flags...]: single-threaded build -> $out/NAME.{mjs,wasm}
build_single() {
  local name=$1; shift
  echo "emcc: single-threaded $* -> $out/$name.mjs"
  em++ "${CXXFLAGS[@]}" "$@" "$here/src/undeafen3_wasm.cpp" "${LDFLAGS[@]}" -o "$out/$name.mjs"
}

# threads NAME [flags...]: pthreads build -> $out/NAME.{mjs,wasm}
build_threads() {
  local name=$1; shift
  # Worker pool created up front so threads start without returning to the
  # event loop: 2 by default (one engine with --threads 3 uses a DF-decoder
  # helper and an encoder stage thread); the JS loader passes u3PoolSize for
  # multi-stream pools. Needs SharedArrayBuffer (COOP/COEP) in browsers.
  # Memory growth with pthreads only slows JS heap-view access, which the
  # glue does once per push; fixed memory measured the same speed.
  echo "emcc: pthreads $* -> $out/$name.mjs"
  em++ "${CXXFLAGS[@]}" "$@" -pthread "$here/src/undeafen3_wasm.cpp" "${LDFLAGS[@]}" \
    -pthread '-sPTHREAD_POOL_SIZE=(Module["u3PoolSize"]||2)' -sINITIAL_MEMORY=96MB \
    -Wno-pthreads-mem-growth -o "$out/$name.mjs"
}

# Relaxed SIMD: f32x4.relaxed_madd in the hand-written kernels. Fused on CPUs
# with FMA (output can differ by CPU), faster on Apple Silicon, slower on AMD
# Zen 5 (which has separate add pipes). Opt-in from the JS API.
build_relaxed() {
  build_single undeafen3-relaxed -mrelaxed-simd
  build_threads undeafen3-mt-relaxed -mrelaxed-simd
}

case "$mode" in
  single) build_single undeafen3 ;;
  threads) build_single undeafen3; build_threads undeafen3-mt ;;
  relaxed) build_relaxed ;;
  dist)
    build_single undeafen3
    build_threads undeafen3-mt
    build_relaxed
    tree="$out/undeafen3-wasm"
    rm -rf "$tree"
    mkdir -p "$tree/dist" "$tree/lib" "$tree/demo" "$tree/node" "$tree/bench"
    for n in undeafen3 undeafen3-mt undeafen3-relaxed undeafen3-mt-relaxed; do
      cp "$out/$n.mjs" "$out/$n.wasm" "$tree/dist/"
    done
    cp "$here"/lib/*.mjs "$tree/lib/"
    cp "$here"/demo/* "$tree/demo/"
    cp "$here"/node/*.mjs "$tree/node/"
    cp "$here"/bench/*.mjs "$here"/bench/*.html "$here"/bench/README.md "$tree/bench/"
    cp "$here/serve.py" "$here/README.md" "$tree/"
    cp "$repo/LICENSE" "$repo/NOTICE" "$tree/"
    echo "release tree: $tree"
    ;;
  *) echo "usage: $0 [single|threads|relaxed|dist]" >&2; exit 2 ;;
esac
