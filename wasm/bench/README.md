# WebAssembly benchmarks

Scripts behind the WebAssembly numbers in the main README. Nothing here is
needed to use undeafen3. Input files are headerless s16le 48 kHz mono
(`ffmpeg -i in.m4a -ac 1 -ar 48000 -f s16le in.s16`). No audio or weights are
included.

| script | what it does |
|---|---|
| `run-all.sh IN.s16 W.bin OUTDIR` | the whole matrix: native CLI, undeafen3 WASM (1/2/3 threads, relaxed, 8/16 files), optional older release and upstream DeepFilterNet WASM, in Node and headless Chromium; median of `REPS` runs, peak RSS, parity vs native `--threads 1` |
| `factory.mjs JOBS.tsv W.bin [--streams N] [--threads T]` | end to end like the CLI's factory mode: ffmpeg decode, engine, 24 kHz FLAC, peak RSS of the process tree (the main README tables) |
| `profile.mjs IN.s16 W.bin [--native BIN]` | per-section time of the 1-thread WASM build, next to native `UNDEAFEN3_PROF=1` |
| `multi.mjs IN.s16 W.bin --files N [--mode workers\|pool]` | N files at once: one worker per file (own instance) or one pool (one instance, one weight copy) |
| `libdf.mjs --glue DIR IN.s16 OUT.s16 [--workers N] [--lead-in S]` | the upstream DeepFilterNet Rust/tract WASM build (wasm-pack, `df_process_frame`): one worker = one exact stream; N workers = the usual chunked scheme (one chunk per worker, each after the first with S seconds of discarded lead-in) |
| `server.mjs --data DIR [--libdf DIR]` | static server with COOP/COEP for the browser runs |
| `browser.html` + `browser.mjs` + `browser-worker.mjs` | the browser benchmark page (`?in=&w=&cfg=u3:T:N,libdf:N:L&reps=`) |
| `chromium.mjs URL` | runs the page in headless Chromium over the DevTools protocol (no npm dependencies) |
| `demo-check.mjs URL FILE...` | drives the demo page end to end and prints output hashes and Chromium's peak RSS |
| `cdp.mjs` | the shared DevTools-protocol helper |

Typical use (pin to one CCD on a two-CCD Ryzen for single-file runs):

```bash
make && make wasm
NATIVE=build/undeafen3 BASE_TREE=/path/to/older/undeafen3-wasm LIBDF_GLUE=/path/to/pkg \
  wasm/bench/run-all.sh speech.s16 weights.bin /tmp/u3bench
taskset -c 2-5 node wasm/bench/profile.mjs speech.s16 weights.bin --native build/undeafen3
```

Notes:

- `x` is audio seconds per wall second of processing, excluding module
  start-up and weight loading (about 20-40 ms), including the JS glue.
- Node pinned to a single CPU (`taskset -c N`) occasionally hung in a V8
  wait; pin to two or more CPUs.
- Upstream DeepFilterNet WASM: give it the same input scaling (x / 32767);
  the script writes its output with the same 1440-sample delay trim and
  int16 conversion as the CLI so outputs compare sample by sample.
