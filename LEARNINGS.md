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
  for 6x8 and 30x for the auto-vectorized native tile). (These comparisons
  predate the allocation-alignment fix below, which moved results by up to
  10% between builds; a re-check after the fix confirmed 2x16.)
- **Packed vertical GEMV for the GRU in WASM too.** Using the AVX-512 path's
  `[48][256][16]` weight layout with 2 row-blocks (8 `v128` accumulators) per
  pass removed the horizontal reductions of the portable kernel. It also puts
  each output in the same order as the AVX-512 path (bias, then `k = 0..255`).
- **Tiling never changes the result.** Every output is the bias or an existing
  value plus the products in `k` order, so tile shape and vector width only
  change speed. WASM has no FMA: `-ffp-contract=fast` and `off` produced
  identical output, and the result does not depend on the browser or CPU.
- **Relaxed SIMD is not exact.** `f32x4.relaxed_madd` may or may not fuse
  depending on the CPU, so the same file could give different results on
  different machines. In v0.2.0 it was not shipped; v0.3.0 ships it as an
  opt-in build (see below).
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

## WebAssembly v0.3.0: profiling and optimisation

Measured on the same Ryzen 9950X, now idle, in Node.js 24: single-file runs
pinned to `taskset -c 2-5` (one CCD), on a 191 s speech clip. A/B comparisons
alternate the two builds run by run (median of 5), because the host drifted
by up to 10% over minutes. Every change below except relaxed SIMD keeps the
WASM output **byte-identical to v0.2.0's WASM build**. Native output did not
change: the new code is behind `__wasm_simd128__` / `__EMSCRIPTEN__`, and native
builds were checked byte for byte against v0.2.0.

**Where WASM loses** (1 thread, `wasm/bench/profile.mjs` vs native
`UNDEAFEN3_PROF=1`, before the work below): everything GEMM-shaped was 2.4-2.9x
slower than native AVX-512, the GRU recurrence 1.5x, STFT 1.7x. The reason is
visible in V8's machine code (`node --print-wasm-code`): V8 does not fold
loads into arithmetic, and SIMD128 has no FMA, so every 4-wide multiply-add is
three uops (load, `vmulps`, `vaddps`). Zen 5 has two FP multiply and two FP add
pipes, so the arithmetic peak is 8 MACs/cycle at 128 bits (AVX-512 FMA: 32);
the pointwise-conv GEMM already ran at about 92% of that peak and the GRU input
projection at 77%.

What helped (1-thread time on the 191 s clip; v0.2.0: 2.26 s, 84.7x):

- **Pack the GRU input-projection weights into 16-column strips** (`[48][256][16]`
  instead of the K-major `[256][768]`). The 3 KB row stride put all 256 rows of
  a strip into 4 of the 64 L1 sets, so every tile pass reloaded them from L2.
  562 -> 451 ms (33 -> 41 GMAC/s, 92% of the mul+add peak).
- **`df_convp` register-tiled**: c0 transposed with 4x4 SIMD shuffles, then
  per frame, group and 8 bins the group's 5 output channels stay in 10 `v128`
  accumulators across the 160 taps (the generic loop kept 96-bin accumulator
  arrays in memory). 205 -> 95 ms.
- **GRU GEMV k-loop unrolled 4x**: per-k integer address uops fell, 668 ->
  618 ms. 2x or 8x was worse.
- **Batched STFT**: pocketfft's real FFT is templated on the element type, so
  a 4-float vector type runs the identical FFTPACK sequence on 4 frames at
  once (bit-identical per lane because WASM has no FMA). 67 -> 42 ms.
- **Mask output conv vectorized across bins** (a 64-term sequential scalar
  dot product per output was latency-bound; now 4 bins per vector with the
  same per-lane order) and the two 3x3 convs with 8 accumulators instead of a
  16-vector array that spilled: erb decoder 166 -> 139 ms, df_conv0 3x3 50 ->
  38 ms.
- **64-byte aligned allocations.** Emscripten's `malloc` only guarantees 8-byte
  alignment, so `std::vector<float>` weights and scratch sat at 8 mod 16
  depending on allocation history, and a quarter of their `v128` loads split a
  cache line. The same source ran at 93x or 102x depending on where the GRU
  weights landed (recurrence 796 vs 617 ms). A global `operator new` with
  `aligned_alloc(64)` in the WASM wrapper fixed it for every allocator
  (dlmalloc, emmalloc and mimalloc then all ran at 102x).
- **Threads**: brief spinning before sleeping on the condition variable in the
  helper/stage handoff (an Atomics.wait/notify wake costs tens of
  microseconds, several times per block): +3.5% at 3 threads, +2% at 2. One
  shared DF-decoder thread for both pipelined engines instead of one per
  engine: neutral to +1.5%, and one pthread fewer.

Result: 1 thread 84.7x -> 102x, 2 threads 104x -> 127x, 3 threads 198x -> about
240x in Node (Chromium is the same within noise).

What did not help:

- **Explicit SIMD for the activations** (sigmoid/tanh/exp, GRU gates): clang
  already auto-vectorized those loops with the same operations; no change.
- **Unrolling the GEMM tile's k loop** (2x or 4x) or making the weight stride
  a compile-time constant: V8 spilled the unrolled tiles, 25-75% slower; the
  constant stride alone changed nothing.
- **Other tile shapes after the alignment fix**: GEMM 1x16 (-20%) and 3x16
  (-29%, spills); GEMV 3 row-blocks or 8x unroll: -1%.
- **Rewriting the depthwise frequency convs** with per-channel-vector taps in
  registers: no change (they are small).
- **Build flags**: `-O2` (-1%), `-flto` (0%, one translation unit anyway),
  mimalloc/emmalloc once allocations are aligned (0%), fixed memory without
  `ALLOW_MEMORY_GROWTH` (0% single and threaded: growth only slows JS heap
  views, which the glue touches once per push). Zero-copy heap views for
  push/pull were not added: all JS glue (copies, int16 conversion) is 0.4% of
  the time.
- **A 4th pipeline thread**: lending the encoder stage the idle helper of the
  engine it encodes (so up to 4 threads work) was 3% slower. The pipeline is
  already balanced (each of the 3 threads is busy about 0.73 s of a 0.79 s
  run); what it loses is contention: kernels run 8% slower with 3 busy cores
  even as independent processes, and about 25% slower inside the pipeline.
- **Relaxed SIMD on Zen 5**: `f32x4.relaxed_madd` (FMA) was 6% *slower* in V8:
  Zen 5 executes separate multiplies and adds on four pipes, but FMA only on
  two, and FMA has the longer latency. On an Apple M4 Max in Node it is 19-22%
  *faster* (1 thread 79x -> 94x, 3 threads 194x -> 237x), so it ships as an
  opt-in build (`simd: 'relaxed'`) with feature detection and fallback. Its
  output was identical on the Ryzen and the M4 (both fuse) and has the same
  parity with native as the standard build (corr 0.99999998).

Multi-file throughput (factory-like):

- One Web Worker / Node worker per file, each with its own instance, compiled
  module shared: 8 files on one CCD 559x (v0.2.0) -> about 650x.
- **A pool** (`createUndeafen3Pool`): one pthreads instance, one copy of the
  weights, one runner thread per file, driven from a single JS thread with
  `pushAsync`/`collect` and a non-blocking `busy()` so no file waits for the
  slowest. The first version waited for all engines after every chunk (5%
  lost) and copied the big weights into every session before sharing them,
  which fragmented the heap (287 MB for 8 sessions; now 166 MB).
- **Sharing weights is not free inside one CCD.** At 8 files on 8 cores of one
  CCD the pool was about 7% slower than private weight copies (613x vs 660x,
  same pool code with sharing disabled), while at 16 files on both CCDs it was
  12-20% faster (940x vs 790-850x): 16 private copies (about 140 MB) overflow
  both L3s and the shared copy fits. The pool shares (it also saves about
  8.5 MB per file); separate workers remain a good choice up to one CCD.

### WebAssembly: not done, and what is left

Measured per machine (engine-only, 191 s clip): on the Ryzen 9950X WASM
reaches 59% (1 thread), 75% (3 threads) and 79% (8 files) of native AVX-512;
on the M4 Max 27%, 37% and 55% of native Accelerate (relaxed SIMD: 32%, 45%,
65%). End to end on the 12 h test set the M4 Max reached 31% (8 files) and
30% (1 file).

- **Exhausted on Zen 5 / V8 (standard SIMD128):** the GEMMs run at about 92%
  of the mul+add peak and the GRU recurrence is uop-bound (no load folding in
  V8). Allocator, `-O2`/`-flto`, fixed memory, zero-copy heap views (glue is
  0.3%) and a 4th pipeline thread were measured and gave nothing.
- **Apple Silicon is not exhausted:**
  - ARM-specific tiles. V8 has 32 vector registers on arm64, so larger GEMM
    tiles and 4 GEMV row-blocks are possible. Never swept; likely +10-20%;
    output byte-identical.
  - Fewer end-to-end streams than cores, leaving room for `ffmpeg`. End to end
    was 366x against 572x engine-only for 8 files.
  - Relaxed SIMD as the default on ARM (+18-22%). Browsers have no reliable
    CPU-architecture API, so this needs a load-time micro-benchmark, and the
    output then depends on the machine (corr gate still passes).
- **Other skipped knobs** (expected gain; parity):
  - `--threads 2` GEMM row split: about +20% at 2 threads; byte-identical.
  - Block-size sweep in WASM: ±5%; byte-identical.
  - Optional private weight copies in the pool: +7% within one CCD, at the cost
    of 8.5 MB per file; byte-identical.
  - `wasm-opt -O4 --converge` on top of emcc's `-O3`: < 2%, not measured;
    byte-identical.
  - Firefox / Safari tile tuning: unknown, untested; byte-identical.
  - Streaming decode of compressed formats (WebCodecs plus a demuxer): memory
    only; no parity change.
  - A COOP/COEP service-worker shim so static hosts get threads: 2.4x for those
    users; byte-identical.
  - Compiled-module caching: startup only.
  - WebGPU: probably no gain. The GRU is a serial chain of 10 ms steps; only
    the encoder GEMMs (about 35% of the time) could move, with a sync every
    block. It would never be byte-identical.
  - fp16 / int8 / pruning / silence skipping: excluded, because they change
    the numerics.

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
- WebAssembly: streaming decoders for compressed formats in the demo (WAV is
  streamed since v0.3.0; MP3/AAC/Opus still go through `decodeAudioData` in one
  piece), a `coi-serviceworker` style shim so static hosts can offer threads,
  and testing on Firefox and Safari.
- WebAssembly: split the block GEMMs by rows across the 2-thread mode's two
  threads (rows are independent, so the result would not change) to balance
  `--threads 2`, which only reaches 1.25x of one thread.
