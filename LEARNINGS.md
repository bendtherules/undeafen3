# Design notes and learnings

What made `undeafen3` fast on Linux x86-64 and macOS arm64, what did not, and
what we would try next. Numbers are from the machines in the [Performance
table](README.md#performance): an AMD Ryzen 9 9950X (16 cores, 2 CCDs, SMT) and
an Apple M4 Max (10 performance + 4 efficiency cores). They are measurements,
not guarantees for other CPUs.

## Streaming formulation

- The model always runs at 48 kHz mono. The network step `k` consumes feature
  frame `k`; its mask and deep-filter coefficients enhance spectrum frame
  `k - 2`, and the order-5 deep filter reads noisy frames `k - 4 ... k`. This
  matches the upstream streaming implementation. The first 1440 output samples
  (one hop + two hops of lookahead) are dropped and a trailing partial hop is
  emitted as zeros, so output length is `max(N - 1440, 0)`.
- All cross-block state is explicit: STFT overlap, ERB feature EMAs, input
  histories for `erb_conv0`/`df_conv0`, the four-frame `c0` history for
  `df_convp`, GRU hidden states, and the noisy-spectrum delay line. The engine
  processes fixed blocks of `T` hops (default 64 hops = 0.64 s), so memory is
  `O(block) + weights` no matter how long the input is.
- Layers whose time kernel is 1 are batched over the whole block; only the five
  GRU recurrences step frame by frame. Turning the serial 10 ms recurrence into
  batched work was the biggest structural win. The block size is a trade-off:
  larger blocks amortize dispatch more but increase per-block scratch and
  latency; 64 hops was the best balance in our tests.

## Weight preparation (no numeric shortcuts)

The engine runs the **stock FP32** DeepFilterNet3 weights. Nothing is pruned or
quantized. The exporter only:

- folds each eval-mode `BatchNorm` into the preceding convolution
  (`W' = W * s`, `b' = beta - mean * s`),
- converts to a channels-last layout and prepacks matrices once at load for the
  kernels the target machine uses,
- writes a flat binary (`DFN3RT01`) whose tensor names and sizes are validated
  at startup.

Folding and repacking change no model capacity and preserve the FP32 values up
to the folded arithmetic; they remove per-step normalization work and memory
indirection from the inner loops.

## Kernels that helped

### x86-64 (Ryzen 9950X)

- **Register-tiled GEMMs** with compile-time widths for the block-batched
  convolutions and projections; AVX-512 is available when compiled for it
  (`-march=native` or a suitable `ARCH_FLAGS`).
- **Packed vertical GEMV for the GRU step.** Each GRU step is a matrix-vector
  product against a 256- or 512-wide state. Packing weight rows so lanes hold
  output units avoids horizontal reductions and keeps the recurrence
  arithmetic sequential and bit-reproducible. This was the single most
  important kernel change for the GRU-bound part.
- **Frequency-vectorized deep-filter convolution (`df_convp`)** instead of a
  scalar per-frequency loop.
- **Polynomial approximations** for sigmoid/tanh/exp in the gate updates,
  evaluated on vectors rather than scalars.
- **pocketfft** for the 960-point STFT/ISTFT, with in-place scratch buffers
  reused across blocks.

### macOS arm64 (M4 Max)

- **Apple Accelerate** (`cblas_sgemm` / `cblas_sgemv`) for the batched matrix
  work and GRU GEMV. On Apple Silicon these calls execute on the CPU cluster's
  matrix coprocessor (AMX), which is fast and stays on the CPU.
- Keep operations batched over the block before calling Accelerate; small
  per-frame calls do not amortize the call overhead.
- The batching/GEMM split (`df_convp` via Accelerate GEMMs) is the fastest
  variant on the Mac. A custom portable NEON packed-GEMV path was slower than
  Accelerate and was not used.

## Threading and CPU topology

- **`--threads 2`** moves the encoder-DF/decoder branch to a persistent helper
  thread. **`--threads 3`** (the single-file default) additionally pipelines
  blocks: two engine states alternate, and a stage thread reads, STFTs and
  encodes block `b+1` while block `b` decodes on the other state. Threads are
  created once and reused; there is no per-block thread creation.
- Thread count changes only the schedule, not the arithmetic order, so
  `--threads 1`, `2` and `3` produce byte-identical output. That property is
  intentional and tested.
- **Ryzen 9950X has two CCDs** (cores 0-7 and 8-15; SMT siblings 16-31). The
  GRU recurrence synchronizes its threads every step; if the threads sit on
  different CCDs that becomes cross-CCD cache-line ping-pong. Restricting the
  single-file pipeline to four hardware threads on one CCD (for example
  `taskset -c 2,3,4,5`) gave about 414x realtime versus about 252x when the
  same three engine threads were spread across both CCDs.
- **Factory mode** (the multi-file default) runs one process with 8 streams x
  2 threads, all sharing one copy of the weights. On the Ryzen this is fastest
  restricted to the 16 physical cores (`taskset -c 0-15`), at about 936x
  aggregate for 8 files. Using the SMT siblings (cpus 16-31) for the aggregate
  was slower and is not recommended.
- On the M4 Max, 8 concurrent jobs x 2 threads with no pinning reached about
  1177x aggregate for 8 files. No affinity tuning was needed.
- **Pinning is optional and machine-specific.** Do not hard-code one machine's
  CPU list in the default path; document it as a tuning hint instead.
- **Pitfall:** if a parent thread is pinned to a single CPU before it spawns
  `ffmpeg` children, the children inherit that one-CPU affinity and the whole
  pipeline collapses onto one core. Pin the engine process as a whole (via
  `taskset`), not just its main thread, when using factory mode; or keep the
  engine's own `UNDEAFEN3_PIN` off unless you understand the affinity mask it
  pins to. The wrapper's `ENGINE_CPUS` exists for the safe form (taskset around
  the engine only).

## What did not help (negative results)

- **Lockstep joint-GRU scheduler.** Advancing all factory streams in lockstep
  with one shared thread pool and batched recurrent GEMVs was intended to
  reuse weights across streams, but barrier synchronization per 10 ms step and
  scheduling overhead made it slower than independent streams. It remains an
  experimental `--lockstep` flag; the default factory scheduler is faster.
- **Portable NEON packed GEMV on Apple Silicon** was slower than Accelerate's
  AMX-backed calls. Use the platform BLAS when available.
- **Replacing the Mac deep-filter loop with the x86-style frequency-vectorized
  loop** was slower on the M4 Max; Accelerate GEMMs won there.
- **SMT for throughput.** On the Ryzen, 8 files x 2 threads on 16 physical
  cores beat configurations that pulled in SMT siblings.
- **GPU offload for the whole model.** The GRU recurrence is a serial chain of
  10 ms steps; per-step GPU dispatch dominates and makes a full-GPU path far
  slower than the CPU path. Chunked GPU/MPS pipelines also reset model state
  at block boundaries, so their output does not match the streaming reference.
- **CPU + GPU overlap (Metal for encoder convolutions one block ahead)** was
  considered but not implemented. Only block-batched encoder/GEMM work could
  plausibly move, it is a modest fraction of runtime, cross-device sync every
  block adds cost, and it would have to prove the same output parity. Expected
  gain is small and workload-dependent, so the CPU-only path remains the
  supported one.

## Correctness and measurement lessons

- **Compare against a streaming reference, not a chunked pipeline.** Chunked
  engines reset STFT/GRU state every chunk and introduce seams or length
  differences. Our parity rule is: identical sample count and Pearson
  correlation >= 0.99999 against the reference CLI's streaming output
  (typically ~90 dB SNR, i.e. at the 16-bit rounding floor).
- **Keep the arithmetic order fixed across schedules** (threads, pipelining,
  factory workers). It makes output validation deterministic and lets users
  tune parallelism without changing results.
- **Measure end to end and measure memory as a tree.** Speed includes decoding
  the input and encoding the output (the wrapper's `ffmpeg` stages); RAM is the
  peak resident memory of the whole process tree, not just the engine process.
  Report both 8-file aggregate and single-file (2 h) numbers: startup and I/O
  dominate short clips and hide kernel differences, while aggregate runs expose
  memory-bandwidth and topology effects.
- **Do not overlap timed runs with other work** on the same machine, and put
  parity checks on spare CPUs. Short files overstate speed; a 60 s clip can
  finish before the first scheduling artifact settles. Use long files (minutes
  to hours) and check per-file rates as well as totals.
- **Native vs portable builds.** `-march=native` and `-mcpu=native` give the
  best machine-specific result but tie the binary to the build CPU's features.
  The release binaries are built for a wider target (`x86-64-v3` on Linux,
  `apple-m1` on macOS arm64) and pass the same smoke tests.

## WebAssembly (Emscripten, SIMD128)

Measured in Node.js 24 and headless Chromium 156 on the Ryzen 9950X, with the
runs restricted to four SMT hardware threads while another job used the paired
physical cores, so the absolute numbers are low. Every comparison below was run back
to back under the same conditions.

- **Compile, don't rewrite.** The single-file C++17 engine and pocketfft
  compiled with `em++ -O3 -msimd128` unchanged apart from an `UNDEAFEN3_NO_MAIN`
  guard and an in-memory weight parser. A C wrapper (`wasm/src`) includes the
  engine source as one translation unit and adds a push/pull session API. The
  first build ran at 30x realtime on one thread with correct output, so no
  language switch was needed.
- **Register pressure decides the GEMM tile.** V8 maps WASM `v128` values onto
  16 xmm registers on x86-64 and keeps a scratch register, so the native 8x32
  tile (64 accumulators) and 12-accumulator tiles spilled. Explicit SIMD128
  tiles with 8-9 accumulators were fastest; 2 rows x 16 columns won (45x vs 37x
  for 6x8 and 30x for the auto-vectorized native tile).
- **Packed vertical GEMV for the GRU in WASM too.** Using the AVX-512 path's
  `[48][256][16]` weight layout with 2 row-blocks (8 `v128` accumulators) per
  pass removed the horizontal reductions of the portable kernel. It also puts
  each output in the same order as the AVX-512 path (bias, then `k = 0..255`).
- **Tiling never changes the result.** Every output is the bias or an existing
  value plus the products in `k` order, so tile shape and vector width only
  change speed. WASM has no FMA: `-ffp-contract=fast` and `off` produced
  identical output, and the result does not depend on the browser or CPU.
- **Relaxed SIMD is not exact.** `f32x4.relaxed_madd` was about 5% faster
  (51.7x vs 49.5x), but it may or may not fuse depending on the CPU, so the
  same file could give different results on different machines. It is not
  shipped.
- **Threads map well.** The engine's `std::thread`/mutex/condvar helpers run
  unchanged on Emscripten pthreads (`PTHREAD_POOL_SIZE=3`). The `--threads 3`
  two-state pipeline was reimplemented for push-based input (block `b+1`
  encodes while block `b` decodes; output lags one block until `flush()`).
  1/2/3 threads gave 48x/61x/90x in Node, and output stayed byte-identical
  across thread counts.
- **Result vs native:** one WASM thread matched the native `x86-64-v3` (AVX2 +
  FMA) build (47.7x vs 46.5x) because its GRU GEMV is the packed vertical one,
  and reached about 60% of the AVX-512 build. The AVX2 native path could adopt
  the packed vertical GEMV as well (see ideas below).
- **Parity:** output is not byte-identical to native (native uses FMA and a
  different GRU order on AVX2), but it has the same length, correlation
  0.99999998 and at most 1 LSB difference, like the gap between the two native
  builds. Even the first WASM build, which still used the portable kernels,
  differed from a native SSE2 build without FMA (same kernels) by 1 LSB on
  about 0.01% of samples (libm and compiler differences), so bit-exactness
  across toolchains was not pursued.
- **Browser input conversion is not uniform.** Chromium decodes 16-bit PCM as
  `s/32767` for positive samples and `s/32768` for negative ones. An attempt to
  undo a symmetric `/32768` mapping made things worse. The demo now passes the
  decoder's floats through unchanged and documents the 1 LSB effect.
- **ffmpeg vs browser decoding** of the same compressed file differs in gain
  (ffmpeg's stereo-to-mono downmix gave about -3.6 dB here) and in
  resampling. The model is not gain-invariant, so compare engines on PCM
  input, not on files decoded by different tools.
- **Cross-origin isolation is the cost of threads.** `SharedArrayBuffer` needs
  COOP/COEP headers, which static hosts such as GitHub Pages cannot set. The
  API falls back to the single-threaded module when isolation is missing.

## Ideas not tried yet

- Metal offload of block-batched encoder GEMMs, one block ahead, with a parity
  gate on all outputs.
- Runtime CPU dispatch in one binary (AVX-512 / AVX2 / scalar kernels) instead
  of compile-time selection, so one Linux build is fast on both newer and older
  x86-64 CPUs.
- Further GRU GEMV tuning (weight layout/prefetch depth) on the second CCD and
  on lower-core-count ARM machines.
- Direct WAV/FLAC reading without `ffmpeg` pipes for single-file use, trading
  code size for slightly lower startup overhead.
- Use the packed vertical GRU GEMV on AVX2 (`x86-64-v3`) builds; on WASM the
  same layout beat the horizontal-reduction kernel.
- WebAssembly: a streaming decoder in the demo for very long files, a
  `coi-serviceworker` style shim so static hosts can offer threads, and
  testing on Firefox and Safari.
