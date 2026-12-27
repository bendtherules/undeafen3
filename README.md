# undeafen3

A single-file C++17 streaming runtime for the stock FP32 **DeepFilterNet3** speech
enhancement model.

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
- Threads: `--threads 1`, `2` or `3`; all three produce byte-identical output.
- Platform support: Linux x86-64 and macOS arm64 builds are described below.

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
To build with a different compiler, run `make CXX=...`; to override the CPU
flag, pass `ARCH_FLAGS=...`. Set `CXXFLAGS` to replace the optimization flags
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
scripts/undeafen3.sh noisy.m4a clean.flac --threads 2
scripts/undeafen3.sh --out-rate 48000 --atten-db 12 noisy.wav clean.wav
```

The wrapper decodes any `ffmpeg`-supported input to mono 48 kHz s16le, pipes it
through the engine, and encodes FLAC (`.flac`) or 16-bit PCM WAV (`.wav`) at the
requested output rate. It writes to a temporary file next to the output and
renames it on success.

| Option | Default | Meaning |
|---|---|---|
| `--bin PATH` | `build/undeafen3` | Engine binary |
| `--weights PATH` | `weights/undeafen3_fp32.bin` | Exported weight file |
| `--atten-db DB` | `100` | Attenuation limit in dB (`100` disables mixing, values below `0.01` behave like `0`) |
| `--out-rate HZ` | `24000` | Output sample rate |
| `--threads N` | engine default (`1`) | `1`, `2` or `3` |
| `--block N` | engine default (`64`) | Hops per processing block |
| `--` | | Pass remaining arguments verbatim to the engine |

Environment variables `UNDEAFEN3_BIN`, `UNDEAFEN3_WEIGHTS`, `ATTEN_DB` and
`OUT_RATE` provide the same defaults. On Linux, `ENGINE_CPUS=0,1` wraps only
the engine process in `taskset -c 0,1`.

Output length is `N - 1440` samples at 48 kHz (before resampling), where `N`
is the input length in samples; see [Processing details](#processing-details).

### Raw engine

```bash
build/undeafen3 weights/undeafen3_fp32.bin --threads 2 < in.s16 > out.s16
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
| `--block N` | `64` | Hops per block (one hop = 480 input samples = 10 ms) |
| `--threads N` | `1` | `1`: single-threaded; `2`: encoder-DF/decoder work on a helper thread; `3`: additionally pipelines blocks across two engine states (single-file mode only) |
| `--atten-db DB` | `100` | Maximum attenuation in dB; `>= 100` disables attenuation mixing |
| `--factory FILE` | | Batch mode job list, one `INPUT<TAB>OUTPUT` per line |
| `--streams N` | `1` | Factory worker threads (one engine state each, shared weights) |
| `--out-rate HZ` | `24000` | Factory-mode output sample rate |
| `--lockstep` | off | Experimental factory scheduler that advances streams in lockstep |
| `--pool N` | `--streams` | Worker pool size for `--lockstep` |

#### Factory (batch) mode

```bash
# jobs.tsv: one INPUT<TAB>OUTPUT line per file
build/undeafen3 weights/undeafen3_fp32.bin --factory jobs.tsv --streams 4 --threads 1
```

Each job is processed by an internal `ffmpeg` decode -> engine -> `ffmpeg` FLAC
encode pipeline (so `ffmpeg` must be on `PATH`). Output paths should end in
`.flac`; results are written via a temp file and rename, and the worker logs
one `[ok]` or `[fail]` line per job. Failed jobs leave no output file and do
not stop the remaining jobs; the process exits non-zero if any job failed.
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
are used when `USE_ACCELERATE` is defined. Other targets use portable
register-tiled kernels. `--threads 2` and `--threads 3` change only the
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
NOTICE                          DeepFilterNet and pocketfft attribution
src/undeafen3.cpp               engine (single C++17 file)
third_party/pocketfft/          header-only pocketfft (BSD-3-Clause)
scripts/export_weights.py       upstream DeepFilterNet3 -> DFN3RT01 exporter
scripts/undeafen3.sh            one-file ffmpeg wrapper (FLAC/WAV)
tests/smoke.sh                  tiny end-to-end checks
```

## Limitations

- Runs DeepFilterNet3 only (48 kHz model; the raw interface requires 48 kHz
  mono input). Other DeepFilterNet generations and sample rates are not
  supported.
- The engine is a process-level tool, not a library; there is no C API.
- RMS-silence skipping found in some upstream streaming paths is not modelled;
  with the stock model's default thresholds it does not trigger.
- The build produces a native binary; no prebuilt binaries or model weights are
  distributed here.

## License and attribution

The engine source in this repository is released under the [MIT
License](LICENSE). See [NOTICE](NOTICE) for third-party attribution:

- **DeepFilterNet** (model architecture, streaming behaviour, and the
  pretrained DeepFilterNet3 weights produced by the exporter): Copyright (c)
  2021 Hendrik Schröter, dual-licensed MIT / Apache-2.0. No DeepFilterNet
  source code or weights are bundled in this repository.
- **pocketfft** (`third_party/pocketfft/pocketfft_hdronly.hpp`): BSD-3-Clause;
  the full notice is retained in the header.
