# undeafen3

A **very fast** standalone C++17 streaming runtime for the stock FP32
**DeepFilterNet3** speech enhancement model. CPU-only, with no Python or ML
runtime dependencies.

It also runs in web browsers and Node.js as WebAssembly, with a small
JavaScript API and a static demo page; audio is processed on the device. See
[WebAssembly / browser](#webassembly--browser).

## Performance

Measured on the stock FP32 weights. **Speed** is audio duration divided by wall
time (x realtime), end to end including decode and FLAC encode. **RAM** is the
peak resident memory of the whole process tree, including `ffmpeg`. The test
set is 8 speech recordings (1-2 hours each, 12.0 h total), 48 kHz mono in and
24 kHz FLAC out, attenuation limit 100 dB. **Same as official** means identical
output length and >= 0.99999 correlation with the official Rust CLI's streaming
output; the official CLI on the Ryzen machine is the reference (`-`).

### AMD Ryzen 9 9950X (16 cores)

<table>
  <thead>
    <tr>
      <th rowspan="2" align="left">Engine</th>
      <th colspan="2" align="center">8 files at once</th>
      <th colspan="2" align="center">1 file (2 h)</th>
      <th rowspan="2" align="center">Same as official</th>
    </tr>
    <tr>
      <th align="right">Speed</th>
      <th align="right">RAM</th>
      <th align="right">Speed</th>
      <th align="right">RAM</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="left"><code>CPU</code> Official CLI<br><small>Rust, tract · baseline</small></td>
      <td align="right">151.7×</td>
      <td align="right">16.3 GB</td>
      <td align="right">44.3×</td>
      <td align="right">2.68 GB</td>
      <td align="center">—</td>
    </tr>
    <tr>
      <td align="left"><code>CPU</code> Official CLI<br><small>tract 0.23</small></td>
      <td align="right">183.9×</td>
      <td align="right">16.4 GB</td>
      <td align="right">61.9×</td>
      <td align="right">2.69 GB</td>
      <td align="center">yes</td>
    </tr>
    <tr>
      <td align="left"><code>CPU</code> deep-filter-rt<br><small>Rust crate</small></td>
      <td align="right">209.4×</td>
      <td align="right">1.43 GB</td>
      <td align="right">66.5×</td>
      <td align="right">177 MB</td>
      <td align="center">no</td>
    </tr>
    <tr>
      <td align="left"><code>CPU</code> ONNX Runtime<br><small>blocked graphs</small></td>
      <td align="right">509.3×</td>
      <td align="right">2.38 GB</td>
      <td align="right">123.5×</td>
      <td align="right">297 MB</td>
      <td align="center">yes</td>
    </tr>
    <tr>
      <td align="left"><code>CPU</code> <strong>undeafen3</strong></td>
      <td align="right"><strong>936.5×</strong></td>
      <td align="right"><strong>1.20 GB</strong></td>
      <td align="right"><strong>413.9×</strong></td>
      <td align="right"><strong>188 MB</strong></td>
      <td align="center"><strong>yes</strong></td>
    </tr>
  </tbody>
</table>

### Apple M4 Max (14 cores)

<table>
  <thead>
    <tr>
      <th rowspan="2" align="left">Engine</th>
      <th colspan="2" align="center">8 files at once</th>
      <th colspan="2" align="center">1 file (2 h)</th>
      <th rowspan="2" align="center">Same as official</th>
    </tr>
    <tr>
      <th align="right">Speed</th>
      <th align="right">RAM</th>
      <th align="right">Speed</th>
      <th align="right">RAM</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="left"><code>GPU</code> Official PyTorch<br><small>MPS, 30 s chunks · baseline</small></td>
      <td align="right">231.4×</td>
      <td align="right">6.68 GB</td>
      <td align="right">82.4×</td>
      <td align="right">1.06 GB</td>
      <td align="center">no</td>
    </tr>
    <tr>
      <td align="left"><code>GPU</code> DeepFilterNet-mlx<br><small>Hybrid, 60 s chunks</small></td>
      <td align="right">554.6×</td>
      <td align="right">1.97 GB</td>
      <td align="right">146.9×</td>
      <td align="right">331 MB</td>
      <td align="center">no</td>
    </tr>
    <tr>
      <td align="left"><code>GPU</code> DeepFilterNet-mlx<br><small>MLX, 60 s chunks</small></td>
      <td align="right">539.1×</td>
      <td align="right">1.82 GB</td>
      <td align="right">145.5×</td>
      <td align="right">332 MB</td>
      <td align="center">no</td>
    </tr>
    <tr>
      <td align="left"><code>GPU</code> mlx-audio<br><small>60 s chunks</small></td>
      <td align="right">143.5×</td>
      <td align="right">7.27 GB</td>
      <td align="right">52.8×</td>
      <td align="right">1.17 GB</td>
      <td align="center">no</td>
    </tr>
    <tr>
      <td align="left"><code>GPU</code> speech-swift<br><small>MLX</small></td>
      <td align="right">188.1×</td>
      <td align="right">18.3 GB</td>
      <td align="right">53.3×</td>
      <td align="right">4.49 GB</td>
      <td align="center">no</td>
    </tr>
    <tr>
      <td align="left"><code>CPU</code> <strong>undeafen3</strong></td>
      <td align="right"><strong>1177.0×</strong></td>
      <td align="right"><strong>727 MB</strong></td>
      <td align="right"><strong>559.4×</strong></td>
      <td align="right"><strong>135 MB</strong></td>
      <td align="center"><strong>yes</strong></td>
    </tr>
  </tbody>
</table>

`CPU` / `GPU` marks the hardware an engine runs on; `GPU` includes engines
that use the GPU together with the CPU (DeepFilterNet-mlx Hybrid). `undeafen3`
itself always runs on the CPU; on macOS it uses Accelerate's matrix routines
in the CPU cluster (AMX), never Metal.

### Best settings (now the defaults)

| Workload | Settings | Linux x86-64 (Ryzen 9950X) | macOS arm64 (M4 Max) |
|---|---|---|---|
| One file | single-file mode defaults: `--threads 3 --block 64` | restrict the engine to 4 CPUs on one CCD/CCX, e.g. `taskset -c 2,3,4,5` (`ENGINE_CPUS=2,3,4,5`); 413.9x | no pinning; 559.4x |
| Many files | factory mode defaults: `--streams 8 --threads 2 --block 64` | restrict to physical cores without SMT, e.g. `taskset -c 0-15`; 936.5x | no pinning; 1177.0x |

Pinning is a performance hint only; the same CPUs are not required. On other
CPUs pick 4 hardware threads that share an L3 (one CCD/CCX) for single-file
mode, and all physical cores (no SMT siblings) for factory mode. All thread
counts produce byte-identical output, so `--threads 1` is a valid fallback.

## Overview

`undeafen3` is a very fast CPU implementation of DeepFilterNet3: in our
measurements it runs at hundreds of times realtime for one file and well over a
thousand times realtime for eight files at once, while using a fraction of the
memory of the common runtimes (see [Performance](#performance) above).

`undeafen3` reads raw 48 kHz mono 16-bit PCM on stdin and writes enhanced audio
in the same format on stdout, in fixed-size blocks. It has no Python or ML
runtime dependencies: the only external pieces are a C++17 compiler, the
exported DeepFilterNet3 weight file, and `ffmpeg` for the convenience wrapper
and batch mode.

- Engine: single translation unit (`src/undeafen3.cpp`) plus the header-only
  pocketfft FFT (`third_party/pocketfft/`).
- Streaming: memory is `O(block)` plus the weight set, independent of audio
  length.
- Modes: raw stdin/stdout, a one-file `ffmpeg` wrapper (any input format ->
  FLAC or WAV), and a multi-file factory mode that loads and shares the weights
  once across worker threads.
- Defaults: single file uses the 3-thread pipeline (`--threads 3`); factory
  mode uses 8 streams x 2 threads (`--streams 8 --threads 2`). Both are the
  best-performing settings we measured and can be overridden on the command
  line.
- Platform support: Linux x86-64 and macOS arm64 builds are described below,
  plus a WebAssembly build for browsers and Node.js.

## Install from a release

Prebuilt binaries are attached to [GitHub
Releases](https://github.com/bendtherules/undeafen3/releases) (Linux x86-64,
macOS arm64, and from v0.2.0 a `-wasm.tar.gz` with the WebAssembly build and
demo), together with SHA-256 checksums. Extract the archive and put
`undeafen3` on your `PATH`, or pass it with `--bin`. Prebuilt binaries are not
committed to the repository; the exported weight file is not bundled and is
built with `scripts/export_weights.py` (see below).

## Model and weights

This repository contains **no model weights**. It runs the stock FP32
DeepFilterNet3 weights from the upstream [DeepFilterNet
project](https://github.com/Rikorose/DeepFilterNet), converted to a flat
binary file by `scripts/export_weights.py`.

The upstream package is required only to run the exporter, not to build or run
the engine. The exporter:

1. loads the pretrained DeepFilterNet3 model through upstream's
   `df.enhance.init_df` (which may download the checkpoint to upstream's cache
   on first use),
2. folds each eval-mode `BatchNorm` into the preceding convolution
   (`W' = W * s`, `b' = beta - mean * s`),
3. repacks tensors for channels-last inference and writes the `DFN3RT01`
   binary format.

Nothing is pruned or quantized. The result is about 8.5 MB (2,133,871 floats
across 68 tensors). The exported file is a derived copy of the upstream
weights and remains subject to the upstream DeepFilterNet license; see
[NOTICE](NOTICE).

### Exporting the weights

```bash
# Example: a virtualenv with the exporter's dependencies
python3 -m venv .venv
.venv/bin/pip install torch numpy deepfilternet
.venv/bin/python scripts/export_weights.py weights/undeafen3_fp32.bin
```

The exporter was written against DeepFilterNet 0.5.x and accepts a newer
upstream as well. Pass `--model-dir DIR` to use a local upstream checkpoint
directory instead of the default pretrained model. The wrapper, Makefile test
target and engine examples all look for `weights/undeafen3_fp32.bin` by
default; `weights/` is git-ignored.

## Build

```bash
make
```

This produces `build/undeafen3`. The Makefile selects platform flags
automatically:

- **Linux x86-64:** `g++ -O3 -march=native ... -lpthread`
- **macOS arm64:** `clang++ -O3 -mcpu=native -DUSE_ACCELERATE -DUSE_ACC_GEMV ...
  -framework Accelerate` (batched GEMMs and GRU GEMVs use Accelerate/AMX)

The native CPU flag means the binary is tuned for the machine it is built on.
For a binary that runs on a wider range of CPUs, override the architecture
flags, e.g. `make ARCH_FLAGS=-march=x86-64-v3` (Linux, AVX2 or newer) or
`make ARCH_FLAGS=-mcpu=apple-m1` (macOS arm64). To build with a different
compiler, run `make CXX=...`; set `CXXFLAGS` to replace the optimization flags
entirely.

Equivalent manual compile commands:

```bash
# Linux x86-64
g++ -O3 -march=native -std=c++17 -fno-math-errno -fno-trapping-math \
    -ffp-contract=fast -Isrc -Ithird_party/pocketfft \
    src/undeafen3.cpp -o build/undeafen3 -lpthread

# macOS arm64 (Apple Silicon)
clang++ -O3 -mcpu=native -std=c++17 -fno-math-errno -fno-trapping-math \
    -ffp-contract=fast -Isrc -Ithird_party/pocketfft \
    -DUSE_ACCELERATE -DUSE_ACC_GEMV \
    src/undeafen3.cpp -o build/undeafen3 -framework Accelerate
```

## Usage

### One-file wrapper: `scripts/undeafen3.sh`

```bash
# defaults: --threads 3, --block 64, --atten-db 100, --out-rate 24000
scripts/undeafen3.sh noisy.m4a clean.flac

# resize, limit attenuation to 12 dB, override workers
scripts/undeafen3.sh --out-rate 48000 --atten-db 12 --threads 1 noisy.wav clean.wav

# Linux: pin the engine to 4 CPUs of one CCD (single-file best practice)
ENGINE_CPUS=2,3,4,5 scripts/undeafen3.sh noisy.m4a clean.flac
```

The wrapper decodes any `ffmpeg`-supported input to mono 48 kHz s16le, pipes it
through the engine, and encodes FLAC (`.flac`) or 16-bit PCM WAV (`.wav`) at the
requested output rate. Video streams are ignored (`-vn`). It writes to a
temporary file next to the destination and renames it on success; on failure no
output is left behind.

| Option | Default | Meaning |
|---|---|---|
| `--bin PATH` | `build/undeafen3` | Engine binary (`UNDEAFEN3_BIN` overrides the default) |
| `--weights PATH` | `weights/undeafen3_fp32.bin` | Exported weight file (`UNDEAFEN3_WEIGHTS` overrides the default) |
| `--atten-db DB` | `100` | Attenuation limit in dB (`100` disables mixing, values below `0.01` behave like `0`) |
| `--out-rate HZ` | `24000` | Output sample rate |
| `--threads N` | `3` | `1`, `2` or `3` engine threads |
| `--block N` | `64` | Hops per processing block (1 hop = 10 ms) |
| `--` | | Pass remaining arguments verbatim to the engine |
| `-h`, `--help` | | Print usage |

Environment variables `UNDEAFEN3_BIN`, `UNDEAFEN3_WEIGHTS`, `ATTEN_DB`,
`OUT_RATE`, `THREADS` and `ENGINE_CPUS` provide defaults. On Linux,
`ENGINE_CPUS=0,1` wraps only the engine process in `taskset -c 0,1` (requiring
`taskset`); this is optional and is not applied on other platforms.

Output length is `N - 1440` samples at 48 kHz (before resampling), where `N` is
the input length in samples; see [Processing details](#processing-details).

### Raw engine

```bash
# raw pipe; defaults to --threads 3 --block 64 --atten-db 100
build/undeafen3 weights/undeafen3_fp32.bin < in.s16 > out.s16

# the same file with one thread (byte-identical output)
build/undeafen3 weights/undeafen3_fp32.bin --threads 1 < in.s16 > out.s16
```

Input and output are headerless signed 16-bit little-endian mono PCM at 48 kHz.
The engine logs one summary line to stderr (`STAGES samples=... model_dsp=...
total=... x=...`).

```
undeafen3 WEIGHTS.bin [--block N] [--threads 1|2|3] [--atten-db DB]
undeafen3 WEIGHTS.bin --factory JOBS.tsv [--streams N] [--threads 1|2]
           [--out-rate HZ] [--lockstep] [--pool N]
```

| Option | Default | Meaning |
|---|---|---|
| `--block N` | `64` | Hops per block (one hop = 480 input samples = 10 ms). 64 is the recommended value; other sizes change memory/latency only and produce the same output. |
| `--threads N` | `3` single-file, `2` factory | `1`: single-threaded; `2`: encoder-DF/decoder work on a helper thread; `3`: additionally pipelines blocks across two engine states (single-file mode only). Factory mode accepts `1` or `2`. All modes produce byte-identical output. |
| `--atten-db DB` | `100` | Maximum attenuation in dB; `>= 100` disables attenuation mixing. Lower values mix back some of the noisy signal with weight `10^(-db/20)`. |
| `--factory FILE` | | Batch mode job list, one `INPUT<TAB>OUTPUT` per line (see below). |
| `--streams N` | `8` | Factory worker threads, each with its own engine state; all share one copy of the weights. Also the number of files processed concurrently. |
| `--out-rate HZ` | `24000` | Output sample rate written by factory-mode `ffmpeg` encoding. |
| `--lockstep` | off | Experimental factory scheduler that advances all streams in lockstep with a shared thread pool. Slower than the default in our measurements; kept for reference. |
| `--pool N` | `--streams` | Worker pool size used with `--lockstep`. |

### Choosing options

- **Single file:** defaults (`--threads 3 --block 64`) are the fastest. For the
  best result on Linux, keep the process on 4 hardware threads within one CCD/CCX
  (`ENGINE_CPUS=2,3,4,5` or `taskset -c 2,3,4,5`). Without pinning it still
  works, just a little slower. On memory-constrained machines use `--threads 1`
  or `2` (lower peak memory, same output).
- **Many files:** use factory mode (`--factory jobs.tsv`) with its defaults
  (`--streams 8 --threads 2`). Tune `--streams` to your CPU: roughly one stream
  per two hardware threads. On a 16-core/32-thread Ryzen, `8 x 2` with the
  process restricted to the 16 physical cores (`taskset -c 0-15`) is fastest;
  `--streams 4 --threads 2` suits a smaller 4-8 core machine. `--streams 1
  --threads 3` is valid but single-file mode is better for one job.
- **Attenuation:** `--atten-db 100` is the model's full output. Lower values
  (e.g. `6` or `12`) are useful when you want a gentler noise reduction.
- **Sample rate:** the model always runs at 48 kHz mono; the wrapper decodes to
  48 kHz and resamples the output to `--out-rate` (default 24 kHz). If you
  need 48 kHz output, pass `--out-rate 48000`.

### Factory (batch) mode

```bash
# jobs.tsv: one INPUT<TAB>OUTPUT line per file
printf '%s\t%s\n' in1.m4a out1.flac in2.m4a out2.flac > jobs.tsv
build/undeafen3 weights/undeafen3_fp32.bin --factory jobs.tsv   # 8 streams x 2 threads
```

Each job is processed by an internal `ffmpeg` decode -> engine -> `ffmpeg` FLAC
encode pipeline (so `ffmpeg` must be on `PATH`). `INPUT` can be any format
`ffmpeg` decodes; `OUTPUT` should end in `.flac`. Results are written via a
temp file and rename, and the worker logs one `[ok]` or `[fail]` line per job.
Failed jobs leave no output file and do not stop the remaining jobs; the
process exits non-zero if any job failed. The engine does not skip existing
outputs: filter your job list first if you want resume/skip-present behaviour.
`--lockstep` is an alternative experimental scheduler for the same job list;
the default factory scheduler is the recommended batch mode.

### Engine environment variables

- `UNDEAFEN3_PIN=1` (Linux, `--threads >= 2`): pin the main and helper threads
  to the first two CPUs of the process's allowed CPU set. Useful with
  `taskset` when a single process owns those CPUs.
- `UNDEAFEN3_PROF=1`: print accumulated per-section timings to stderr; most
  meaningful with `--threads 1`.
- The legacy names `DFN3RT_PIN` and `DFN3RT_PROF` are still accepted for the
  two variables above.

Note: `UNDEAFEN3_PIN` is enabled by the *presence* of the variable; any value,
including `0`, turns pinning on. Leave it unset to keep the process's normal
CPU affinity.

## WebAssembly / browser

The same engine source compiles with [Emscripten](https://emscripten.org) to
WebAssembly SIMD128. The `wasm/` directory adds a push/pull C API around the
engine, an ES module API for browsers, Web Workers and Node.js, a static demo
page and a Node.js runner. No `ffmpeg` is involved: the demo decodes audio with
the browser's WebAudio decoder.

```
wasm/build.sh                    Emscripten build (single | threads | dist)
wasm/src/undeafen3_wasm.cpp      C API (includes src/undeafen3.cpp, no main)
wasm/lib/undeafen3.mjs           JS API: createUndeafen3(), process(), push()/flush()
wasm/lib/wav.mjs                 16-bit WAV writer used by the demo
wasm/demo/                       index.html, app.mjs (page), worker.mjs (engine in a Web Worker)
wasm/node/run.mjs                IN.s16 OUT.s16 WEIGHTS.bin runner (tests, benchmarks)
wasm/node/compare.mjs            s16 parity checker (length, identical samples, correlation)
wasm/serve.py                    static server with COOP/COEP headers (threaded build)
```

### Building the WebAssembly module

```bash
# once: install the Emscripten SDK anywhere outside the repo
git clone https://github.com/emscripten-core/emsdk.git ~/emsdk
~/emsdk/emsdk install latest && ~/emsdk/emsdk activate latest
source ~/emsdk/emsdk_env.sh

make wasm          # = wasm/build.sh dist
```

`wasm/build.sh single` builds `wasm/dist/undeafen3.{mjs,wasm}` (single
thread); `threads` adds the pthreads build `wasm/dist/undeafen3-mt.{mjs,wasm}`;
`dist` builds both and assembles the static release tree
`wasm/dist/undeafen3-wasm/` (`dist/ lib/ demo/ node/ serve.py`). The build was
tested with Emscripten 7.0.5. The flags are `-O3 -msimd128` plus the native
build's math flags. The module is a `MODULARIZE`d ES module for
`web,worker,node`, has a growable heap and no filesystem, and is about 250 KB of
`.wasm` per build.

On WebAssembly the engine uses dedicated SIMD128 kernels for the block GEMMs
(2 x 16 register tiles) and the GRU recurrence (the same packed vertical GEMV
layout as the AVX-512 path). WebAssembly has no fused multiply-add, so every
product and sum is rounded separately. The output is therefore the same on
every browser and CPU, and identical for all thread counts, block sizes and
input chunkings.

### JavaScript API

```js
import { createUndeafen3, outputLength } from './lib/undeafen3.mjs';

const weights = await (await fetch('undeafen3_fp32.bin')).arrayBuffer();  // or a File
const e = await createUndeafen3({ weights, attenDb: 100, block: 64, threads: 1 });

// whole clip: 48 kHz mono Int16Array (scaled by 1/32767 like the CLI) or
// Float32Array (1.0 = full scale, used as-is)
const out = e.process(samples, { onProgress: (done, total) => {} });  // Int16Array
// out.length === outputLength(samples.length) === max(N - 1440, 0)

// streaming: push any chunk sizes, output arrives in whole blocks
e.reset();
for (const chunk of chunks) sink(e.push(chunk));   // Int16Array, often empty
sink(e.flush());                                   // rest, incl. zero-filled partial hop

e.modelSeconds();  // time spent in the model since reset()
e.destroy();
```

| Option | Default | Meaning |
|---|---|---|
| `weights` | required | `ArrayBuffer`/typed array with a `DFN3RT01` file from `scripts/export_weights.py` |
| `attenDb` | `100` | Same as `--atten-db` |
| `block` | `64` | Same as `--block` (hops per block); latency/memory only, output unchanged |
| `threads` | `1` | `1`, `2` or `3`, same meaning as the CLI's `--threads`; `> 1` loads the pthreads build and falls back to `1` (reported in `e.threads`) when `SharedArrayBuffer` is unavailable |
| `moduleUrl`, `moduleArgs` | | Override the Emscripten glue URL or pass module options (`locateFile`, `wasmBinary`, ...) |

Semantics match the CLI's single-file mode: the first 1440 samples are dropped,
a trailing partial hop is zero-filled, and output is `trunc(x * 32767)`
saturated to 16 bits. One engine handles one stream at a time; create several
engines for parallel streams. Engines from the same build share one module
instance and heap; a threaded engine created while another threaded engine
is alive gets its own instance and pthread pool. Invalid, truncated or incomplete weight files
reject the `createUndeafen3()` promise with an error. The helpers
`threadsSupported()`, `outputLength()`, `SAMPLE_RATE`, `DELAY_SAMPLES` and
`HOP_SAMPLES` are exported too.

### Demo page

`wasm/demo/index.html` is a static page with no runtime build step:

1. Load weights: pick the exported weight file, or add `?weights=URL` to the
   page address. No weights are hosted; a cross-origin URL must send CORS
   headers.
2. Pick an audio file. The browser decodes it (`decodeAudioData`) and an
   `OfflineAudioContext` downmixes it to mono and resamples it to 48 kHz.
3. A module Web Worker runs the engine, showing progress and speed (x realtime).
4. Compare the original (A, the 48 kHz mono signal the engine saw) with the
   enhanced output (B) using an A/B switch that keeps the position, and
   download the result as a 16-bit 48 kHz mono WAV.

Serve the directory that contains `dist/`, `lib/` and `demo/` (the extracted
release archive, or `wasm/` after `make wasm`) and open `/demo/`:

```bash
cd wasm && python3 serve.py      # http://127.0.0.1:8000/demo/  (1-3 threads)
cd wasm && python3 -m http.server 8000 --bind 127.0.0.1   # works, 1 thread only
```

The threaded build needs `SharedArrayBuffer`, which browsers only expose on
cross-origin isolated pages. The server must send:

```
Cross-Origin-Opener-Policy: same-origin
Cross-Origin-Embedder-Policy: require-corp
```

`serve.py` sends these headers, plus `.mjs`/`.wasm` MIME types. On a plain server the
demo detects the missing isolation and uses one thread. Static hosts that
cannot set headers (for example GitHub Pages) therefore run single-threaded.

### Node.js runner

```bash
node wasm/node/run.mjs in.s16 out.s16 weights/undeafen3_fp32.bin [--threads 1|2|3] \
     [--block 64] [--atten-db 100] [--chunk SAMPLES] [--float]
node wasm/node/compare.mjs native.s16 out.s16      # length, identical samples, corr, SNR
make wasm-test                                     # parity test vs build/undeafen3
```

`run.mjs` uses the CLI's raw format (headerless s16le, 48 kHz mono), so its
output can be compared directly with `build/undeafen3 --threads 1`.

### WebAssembly performance

Measured on a 120 s clip on an **AMD Ryzen 9 9950X** in Node.js 24 (V8) and
headless Chromium 156. All runs were restricted to four SMT hardware threads
(`taskset -c 28-31`) while an unrelated heavy job used the paired physical cores. Absolute
numbers are therefore lower than on an idle machine (compare the native
single-file 413.9x above), but all rows were measured back to back
under the same conditions (native and Node.js: median of three runs; Chromium:
mean of two). Native rows are the CLI `x=` figure; Node rows include
reading the file, compiling the module and loading the weights; Chromium rows
are the demo's processing time (decoding excluded).

| Build | 1 thread | 2 threads | 3 threads |
|---|---|---|---|
| native, `-march=native` (AVX-512 + FMA) | 80.2x | 111.6x | 167.9x |
| native, `-march=x86-64-v3` (AVX2 + FMA, release binary) | 46.5x | 64.2x | 106.6x |
| **WebAssembly SIMD128, Node.js 24** | **47.7x** | **60.8x** | **90.3x** |
| **WebAssembly SIMD128, headless Chromium 156** | **48.1x** | | **96.5x** |

On one thread the WebAssembly build matches the portable native AVX2 binary
and reaches about 60% of the AVX-512 build; with three threads it reaches about
85% and 55% of them. Peak heap is 64 MB single-threaded and 96 MB threaded.

**Parity** (same 120 s clip, against native `--threads 1`): identical length
(`N - 1440`), Pearson correlation 0.99999998 (SNR 74 dB), at most 1 LSB
difference on 0.016% of samples. The two native builds differ from each other
by a similar amount (kernel order). Output is not byte-identical to native
because native uses fused multiply-add, but it is byte-identical across WASM thread
counts, block sizes, chunked streaming and Int16 vs Float32 input.
`--atten-db 12` gives correlation > 0.99999999. In the browser demo, Chromium
converts 16-bit WAV samples to float asymmetrically (`/32767` for positive
samples, `/32768` for negative ones), which shifts the result by up to 1 LSB
(correlation 0.99999975).

### Browser requirements

- WebAssembly SIMD128 and module Web Workers: Chrome/Edge 91+, Firefox 114+,
  Safari 16.4+.
- Threads (2 or 3): additionally a cross-origin isolated page
  (`SharedArrayBuffer`). The worker starts up to 3 extra pthread workers.
- Tested in headless Chromium 156 (threaded and single-threaded) and Node.js
  24. Firefox and Safari have not been tested.

### WebAssembly limitations

- The demo decodes the whole file in memory. Decoding goes through the
  browser's `decodeAudioData`, so supported formats depend on the browser, and
  a decoded hour of 48 kHz mono audio is about 0.7 GB per copy. Very long files
  can exhaust tab memory. The API itself streams with `O(block)` memory, so
  long-form use should feed `push()` from a streaming decoder.
- The demo outputs 48 kHz 16-bit mono WAV only; there is no FLAC encoder or
  resampler in the browser path.
- No weights are distributed; users must load an exported weight file.
- Results can differ from the CLI by 1 LSB because of FMA on native and
  browser-specific float decoding; length and alignment are identical.
- The heap is capped at 1 GB (the engine needs about 64-96 MB).
- A relaxed-SIMD build (`f32x4.relaxed_madd`) was about 5% faster, but it is
  not exact: whether the multiply-add is fused depends on the CPU, so output
  could vary between machines. It is not shipped.

## Design notes and learnings

The full optimization log, negative results and measurement lessons for both
machines are in [LEARNINGS.md](LEARNINGS.md). In short: block-batched inference
with an explicit streaming state, BN-folded stock FP32 weights, a packed
AVX-512 GRU GEMV on x86-64 and Accelerate/AMX on Apple Silicon; three threads
with a two-state pipeline for one file, and 8 shared-weight streams x 2 threads
for batches; thread count never changes the arithmetic order, so output is
byte-identical across settings.

## Processing details

The engine evaluates the DeepFilterNet3 network over blocks of `T` hops (10 ms
each). Layers whose time kernel is 1 run as batched operations over the block;
the five GRU recurrences (one encoder, two ERB decoder, two deep-filter decoder)
step frame by frame. All cross-block state is explicit:

- STFT/ISTFT overlap (960-point FFT, 480-sample hop, sqrt-Hann window),
- ERB mean-normalization and unit-normalization EMAs (`alpha = 0.99`),
- two-frame input history for `erb_conv0` and `df_conv0`,
- four-frame `c0` history for the deep-filter `df_convp` pathway,
- GRU hidden states,
- the four-frame noisy-spectrum delay line used by mask and deep filtering.

Alignment matches the upstream streaming implementation: network step `k`
consumes feature frame `k`; its mask and deep-filter coefficients enhance
spectrum frame `k - 2`, and the order-5 deep filter reads noisy frames
`k - 4 ... k`. Because of this, the first 1440 output samples (one STFT hop
plus two hops of model lookahead) are dropped, and a trailing partial hop that
does not fill 480 samples is emitted as zeros. For an input of `N` samples the
output is therefore `max(N - 1440, 0)` samples.

Input samples are scaled by `1/32767`; output samples are quantized with
`trunc(x * 32767)` and saturated to the 16-bit range. `--atten-db` sets an
attenuation limit: below 100 dB the enhanced spectrum is mixed with the noisy
spectrum with weight `10^(-db/20)`, matching upstream's limit behaviour.

On x86-64 builds where the compiler enables AVX-512, the GRU recurrence uses a
packed vertical GEMV; on macOS arm64, Accelerate's `cblas_sgemm`/`cblas_sgemv`
are used when `USE_ACCELERATE` is defined; WebAssembly builds (`-msimd128`)
use SIMD128 GEMM tiles and the same packed GEMV layout. Other targets use
portable register-tiled kernels. `--threads 2` and `--threads 3` change only the
schedule, not the arithmetic order, so their output is byte-identical to
`--threads 1`.

## Tests

```bash
make test
# or, with custom locations:
UNDEAFEN3_WEIGHTS=/path/to/undeafen3_fp32.bin bash tests/smoke.sh
```

`tests/smoke.sh` generates a 3-second tone-plus-noise clip and checks:

1. wrapper output is 16-bit, 24 kHz, mono FLAC with the exact expected length
   (71,280 samples = 142,560 bytes) and non-silent content;
2. wrapper output is 16-bit, 48 kHz, mono WAV at `--atten-db 6` with the exact
   expected length (142,560 samples);
3. raw stdin/stdout output is 142,560 samples at 48 kHz for `--threads 1`, `2`
   and `3`, and all three are byte-identical;
4. factory mode with two jobs produces output identical to the single-file path.

No weights or audio fixtures are committed; the test uses the exported weights
you provide and `ffmpeg`'s built-in signal generators.

`make wasm-test` (`tests/wasm.sh`, after `make` and `make wasm`) runs the
WebAssembly build in Node.js on a generated 20-second clip and checks: length
`N - 1440` and correlation >= 0.99999 against native `--threads 1` (also at
`--atten-db 12`), byte-identical output for WASM `--threads 1/2/3`, and
byte-identical output for chunked streaming, `--block 17` and Float32 input.

## Weight file format

Little-endian, written by `scripts/export_weights.py` and read by the engine:

```
magic         8 bytes   "DFN3RT01"
tensor_count  u32
repeat tensor_count times:
  name_len    u16
  name        name_len bytes (ASCII)
  numel       u32
  data        numel * f32
```

Tensor names mirror the upstream module paths (`enc.erb_conv0.w`,
`enc.df_fc_emb`, `df.df_convp.dw`, `erb_widths`, ...). The engine checks every
required tensor name and element count at startup and exits with an error if
one is missing or the wrong size.

## Repository layout

```
Makefile
README.md
LICENSE                         MIT license for this project
LEARNINGS.md                    optimization log, negative results, measurement notes
NOTICE                          DeepFilterNet and pocketfft attribution
src/undeafen3.cpp               engine (single C++17 file)
third_party/pocketfft/          header-only pocketfft (BSD-3-Clause)
scripts/export_weights.py       upstream DeepFilterNet3 -> DFN3RT01 exporter
scripts/undeafen3.sh            one-file ffmpeg wrapper (FLAC/WAV)
tests/smoke.sh                  tiny end-to-end checks
tests/wasm.sh                   WebAssembly parity checks (Node.js)
wasm/                           WebAssembly build, JS API, browser demo, Node runner
```

Prebuilt binaries are distributed through GitHub Releases, not tracked in the
repository.

## Limitations

- Runs DeepFilterNet3 only (48 kHz model; the raw interface requires 48 kHz
  mono input). Other DeepFilterNet generations and sample rates are not
  supported.
- Natively the engine is a process-level tool, not a library; there is no
  public C/C++ API. The WebAssembly build has a small JavaScript API (see
  [WebAssembly limitations](#webassembly-limitations)).
- RMS-silence skipping found in some upstream streaming paths is not modelled;
  with the stock model's default thresholds it does not trigger.
- The build produces a native binary by default; use `ARCH_FLAGS` for a more
  portable build. No model weights are distributed here.

## License and attribution

The engine source in this repository is released under the [MIT
License](LICENSE). See [NOTICE](NOTICE) for third-party attribution:

- **DeepFilterNet** (model architecture, streaming behaviour, and the
  pretrained DeepFilterNet3 weights produced by the exporter): Copyright (c)
  2021 Hendrik Schröter, dual-licensed MIT / Apache-2.0. No DeepFilterNet
  source code or weights are bundled in this repository.
- **pocketfft** (`third_party/pocketfft/pocketfft_hdronly.hpp`): BSD-3-Clause;
  the full notice is retained in the header.
