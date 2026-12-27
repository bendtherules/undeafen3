# undeafen3 for WebAssembly

The undeafen3 engine (`src/undeafen3.cpp`) compiled with Emscripten to
WebAssembly SIMD128, with a small ES module API, a static browser demo and
Node.js tools. See the [WebAssembly / browser section of the main
README](https://github.com/bendtherules/undeafen3#webassembly--browser) for
build steps, the API, performance and limitations.

```
dist/undeafen3.{mjs,wasm}                single-threaded build (any modern browser, Node 18+)
dist/undeafen3-mt.{mjs,wasm}             pthreads build (needs SharedArrayBuffer: COOP/COEP)
dist/undeafen3{,-mt}-relaxed.{mjs,wasm}  opt-in relaxed-SIMD (FMA) builds, simd: 'relaxed'
lib/undeafen3.mjs                        API: createUndeafen3() -> process/push/flush,
                                         createUndeafen3Pool() -> several files, one weight copy
lib/audio.mjs                            streaming WAV reader + resampler (long files in chunks)
lib/wav.mjs                              16-bit WAV writer used by the demo
demo/                                    index.html + app.mjs (page) + worker.mjs (engine pool in a Web Worker)
node/run.mjs                             IN.s16 OUT.s16 WEIGHTS.bin runner for tests and benchmarks
node/compare.mjs                         s16 parity checker (length, identical samples, corr, SNR)
bench/                                   benchmark and profiling scripts (see bench/README.md)
serve.py                                 static server with COOP/COEP headers for the threaded build
```

Serve the directory that contains `dist/`, `lib/` and `demo/`, then open
`/demo/`:

```bash
python3 serve.py                 # http://127.0.0.1:8000/demo/ (threads available)
python3 -m http.server 8000      # also works, single-threaded only
```

No model weights are included. Load a `DFN3RT01` file exported by
`scripts/export_weights.py` through the page, or pass `?weights=URL`.
