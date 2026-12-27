// undeafen3 WebAssembly API (ES module). Works in browsers, Web Workers and
// Node.js 18+. Loads ../dist/undeafen3.mjs (single-threaded) or
// ../dist/undeafen3-mt.mjs (pthreads; needs SharedArrayBuffer, i.e. a
// cross-origin isolated page in browsers), or their -relaxed variants.
//
//   import { createUndeafen3, createUndeafen3Pool } from './lib/undeafen3.mjs';
//   const e = await createUndeafen3({ weights: arrayBuffer });  // DFN3RT01 file
//   const out = e.process(int16OrFloat32At48kMono);              // Int16Array
//
//   // streaming
//   e.reset();
//   for (const chunk of chunks) sink(e.push(chunk));  // Int16Array, possibly empty
//   sink(e.flush());
//   e.destroy();
//
//   // several files at once, one copy of the weights (pthreads build)
//   const pool = await createUndeafen3Pool({ weights, size: 4 });
//   const outs = pool.processAll([a, b, c, d]);       // Int16Array[]
//   pool.destroy();

/** Model sample rate: input must be 48 kHz mono. */
export const SAMPLE_RATE = 48000;
/** Samples dropped at the start of every stream (one STFT hop + two hops lookahead). */
export const DELAY_SAMPLES = 1440;
/** Samples per model hop (10 ms). */
export const HOP_SAMPLES = 480;

/**
 * Output length in samples for a whole stream of n input samples.
 * Example: outputLength(144000) === 142560; outputLength(1000) === 0.
 */
export function outputLength(n) {
  return Math.max(n - DELAY_SAMPLES, 0);
}

/** True when the pthreads build can run here (SharedArrayBuffer + isolation in browsers). */
export function threadsSupported() {
  if (typeof SharedArrayBuffer === 'undefined') return false;
  // Browsers expose SharedArrayBuffer only on cross-origin isolated pages;
  // Node.js always has it.
  if (typeof globalThis.crossOriginIsolated === 'boolean') return globalThis.crossOriginIsolated;
  return true;
}

// Minimal modules for feature detection: () -> v128 using i8x16.popcnt
// (SIMD128) and i8x16.relaxed_swizzle (relaxed SIMD).
const SIMD_TEST = [0, 97, 115, 109, 1, 0, 0, 0, 1, 5, 1, 96, 0, 1, 123, 3, 2, 1, 0, 10, 10, 1, 8, 0, 65, 0, 253, 15,
  253, 98, 11];
const RELAXED_TEST = [0, 97, 115, 109, 1, 0, 0, 0, 1, 5, 1, 96, 0, 1, 123, 3, 2, 1, 0, 10, 15, 1, 13, 0, 65, 1, 253,
  15, 65, 2, 253, 15, 253, 128, 2, 11];
const validates = (bytes) => {
  try { return WebAssembly.validate(new Uint8Array(bytes)); } catch { return false; }
};

/** True when WebAssembly SIMD128 is available (needed by every build). */
export function simdSupported() {
  return validates(SIMD_TEST);
}

/**
 * True when relaxed SIMD is available (Chrome/Edge 114+, Node 20+; not
 * Firefox or Safari at the time of writing). Needed for simd: 'relaxed'.
 */
export function relaxedSimdSupported() {
  return validates(RELAXED_TEST);
}

// Input is copied into the wasm heap in chunks of this many samples (10 s;
// also the most one pushAsync() call takes).
const CHUNK = 48000 * 10;

/**
 * Resolve threads/simd against what the runtime supports and pick the glue URL.
 * Returns { threads, simd, url }.
 */
function pickBuild(opts, threadsWanted) {
  if (!simdSupported()) throw new Error('undeafen3 needs WebAssembly SIMD128 (Chrome 91+, Firefox 89+, Safari 16.4+, Node 16.4+)');
  let threads = Math.max(1, Math.min(3, threadsWanted | 0));
  if (threads > 1 && !threadsSupported()) threads = 1;
  const simd = opts.simd === 'relaxed' && relaxedSimdSupported() ? 'relaxed' : 'standard';
  const name = (threads > 1 || opts._pool ? 'undeafen3-mt' : 'undeafen3') + (simd === 'relaxed' ? '-relaxed' : '');
  const url = String(opts.moduleUrl ?? new URL(`../dist/${name}.mjs`, import.meta.url));
  return { threads, simd, url };
}

/** View the weights option as bytes and check the DFN3RT01 magic. */
function weightBytes(weights) {
  if (!weights) throw new TypeError('createUndeafen3: `weights` (ArrayBuffer) is required');
  const wbytes = weights instanceof ArrayBuffer || (typeof SharedArrayBuffer !== 'undefined' && weights instanceof SharedArrayBuffer)
    ? new Uint8Array(weights)
    : new Uint8Array(weights.buffer, weights.byteOffset, weights.byteLength);
  const magic = String.fromCharCode(...wbytes.subarray(0, 8));
  if (magic !== 'DFN3RT01') throw new Error('weights: not a DFN3RT01 file (export it with scripts/export_weights.py)');
  return wbytes;
}

/**
 * Create an engine.
 *
 * @param {object} opts
 * @param {ArrayBuffer|ArrayBufferView} opts.weights  DFN3RT01 weight file
 *   (from scripts/export_weights.py). Required.
 * @param {number} [opts.attenDb=100]  attenuation limit in dB, as the CLI's
 *   --atten-db (>= 100 disables mixing).
 * @param {number} [opts.block=64]  hops per block; changes latency/memory only.
 * @param {number} [opts.threads=1]  1, 2 or 3. Values > 1 load the pthreads
 *   build; if threads are not available (no SharedArrayBuffer / not
 *   cross-origin isolated) it falls back to 1 and sets `e.threads` to 1.
 * @param {'standard'|'relaxed'} [opts.simd='standard']  'relaxed' loads the
 *   relaxed-SIMD build (fused multiply-add in the matrix kernels): faster on
 *   Apple Silicon (about +20% in Node on an M4 Max), slower on AMD Zen 5, and
 *   its output can differ slightly between CPUs (it matches native to the
 *   same parity as the standard build). Falls back to 'standard' when relaxed
 *   SIMD is unavailable; `e.simd` says which build runs.
 * @param {string|URL} [opts.moduleUrl]  override the Emscripten glue module
 *   URL (default: ../dist/undeafen3[-mt][-relaxed].mjs next to this file).
 * @param {object} [opts.moduleArgs]  extra Emscripten module arguments
 *   (e.g. { locateFile, wasmBinary, instantiateWasm }).
 * @returns {Promise<Undeafen3>}
 * @throws if the weight file is not a valid DFN3RT01 file, or without SIMD128.
 *
 * Example:
 *   const e = await createUndeafen3({ weights, attenDb: 12, threads: 3 });
 */
export async function createUndeafen3(opts = {}) {
  const { attenDb = 100, block = 64, moduleArgs = {} } = opts;
  const wbytes = weightBytes(opts.weights);
  const { threads, simd, url } = pickBuild(opts, opts.threads ?? 1);
  const shareable = Object.keys(moduleArgs).length === 0;
  const inst = await getInstance(url, threads > 1, shareable, moduleArgs);
  inst.errors.length = 0;
  try {
    const model = createModel(inst, wbytes);
    let e;
    try {
      e = new Undeafen3(inst, model, { attenDb, block, threads, simd });
    } finally {
      inst.mod._u3_model_destroy(model);
    }
    inst.live++;
    if (threads > 1) inst.threadedLive++;
    return e;
  } catch (err) {
    // A rejected weight file may have aborted the module: never reuse it.
    if (instances.get(url) === inst) instances.delete(url);
    throw err;
  }
}

/**
 * Create a pool of `size` engines in ONE module instance that share one copy
 * of the weights, for processing several files at once. With the pthreads
 * build (SharedArrayBuffer available) every engine runs on its own thread(s);
 * without it the pool still works but processes the files one after another.
 * Call it from a Web Worker in browsers: processAll() blocks while it waits.
 *
 * @param {object} opts  as createUndeafen3 (weights, attenDb, block, simd,
 *   moduleUrl, moduleArgs), plus:
 * @param {number} opts.size  number of engines (files processed at once).
 * @param {number} [opts.threads=1]  threads per engine (1 is best for
 *   throughput when size >= number of cores).
 * @returns {Promise<Undeafen3Pool>}
 *
 * Example:
 *   const pool = await createUndeafen3Pool({ weights, size: 8 });
 *   const [y0, y1] = pool.processAll([x0, x1]);
 */
export async function createUndeafen3Pool(opts = {}) {
  const { attenDb = 100, block = 64, moduleArgs = {} } = opts;
  const size = Math.max(1, opts.size | 0);
  const wbytes = weightBytes(opts.weights);
  const parallel = threadsSupported();
  const { threads, simd, url } = pickBuild({ ...opts, _pool: parallel }, opts.threads ?? 1);
  // Threads per engine: an async runner plus (threads - 1) engine helpers.
  const inst = await getInstance(url, parallel, false, parallel ? { u3PoolSize: size * threads, ...moduleArgs } : moduleArgs);
  const model = createModel(inst, wbytes);
  try {
    const engines = [];
    for (let i = 0; i < size; i++) engines.push(new Undeafen3(inst, model, { attenDb, block, threads, simd }));
    return new Undeafen3Pool(inst, engines, parallel);
  } finally {
    inst.mod._u3_model_destroy(model);
  }
}

/** Copy the weight bytes into the heap and parse them; returns a model handle. */
function createModel(inst, wbytes) {
  const mod = inst.mod;
  const wptr = mod._malloc(wbytes.byteLength);
  new Uint8Array(mod.wasmMemory.buffer).set(wbytes, wptr);
  let m = 0;
  try {
    m = mod._u3_model_create(wptr, wbytes.byteLength);
  } catch (err) {
    // The engine exits (aborting the module) when a tensor is missing or
    // has the wrong size; surface its stderr message.
    throw new Error(`weights rejected: ${inst.errors.join(' ') || err}`);
  } finally {
    mod._free(wptr);
  }
  if (!m) throw new Error('weights: truncated or malformed DFN3RT01 file');
  return m;
}

// One Emscripten module instance per glue URL, shared by the engines created
// from it (each engine is a separate session in that instance's heap, with
// its own state). A threaded instance pre-starts 2 pthread workers, enough
// for one engine with 2-3 threads; while such an engine is alive, another
// threaded engine gets a fresh instance so the pools never run dry. Pools
// always get their own instance (sized for their threads).
const instances = new Map();

/**
 * Module instance for `url`: the cached one when shareable (no custom
 * moduleArgs and, for threaded builds, no live threaded engine), else a new one.
 */
async function getInstance(url, threaded, shareable, moduleArgs) {
  const cached = instances.get(url);
  if (shareable && cached && !(threaded && cached.threadedLive > 0)) return cached;
  const { default: factory } = await import(/* @vite-ignore */ url);
  const inst = { mod: null, errors: [], live: 0, threadedLive: 0 };
  inst.mod = await factory({ printErr: (s) => inst.errors.push(s), ...moduleArgs });
  if (shareable && !cached) instances.set(url, inst);
  return inst;
}

/**
 * One engine: one stream at a time, with its own state. Engines created from
 * the same build share a module instance (see getInstance); engines of one
 * pool also share the weights.
 */
export class Undeafen3 {
  /** @private use createUndeafen3() or createUndeafen3Pool() */
  constructor(inst, model, { attenDb, block, threads, simd }) {
    const mod = inst.mod;
    this._inst = inst;
    this._m = mod;
    let h = 0;
    try {
      h = mod._u3_create_from(model, block | 0, +attenDb, threads);
    } catch (err) {
      throw new Error(`engine creation failed: ${inst.errors.join(' ') || err}`);
    }
    this._h = h;
    this._buf = mod._malloc(CHUNK * 4);
    this._pending = false;
    this._in = 0;
    /** Attenuation limit in dB. */
    this.attenDb = +attenDb;
    /** Hops per block. */
    this.block = block | 0;
    /** Engine threads actually in use (1 if the threaded build was unavailable). */
    this.threads = mod._u3_threads(h);
    /** 'standard' or 'relaxed': the SIMD build in use. */
    this.simd = simd;
  }

  _alive() {
    if (!this._h) throw new Error('undeafen3: engine destroyed');
    if (this._pending) throw new Error('undeafen3: an async call is pending; call collect() first');
  }

  /** Move pending engine output into a new Int16Array. */
  _pull() {
    const m = this._m;
    const n = Number(m._u3_out_len(this._h));
    const out = new Int16Array(n);
    if (n) {
      const p = m._u3_out_ptr(this._h);
      out.set(new Int16Array(m.wasmMemory.buffer, p, n));
      m._u3_out_clear(this._h);
    }
    return out;
  }

  /** Copy up to CHUNK samples of x into the heap staging buffer. */
  _stage(c) {
    const buf = this._m.wasmMemory.buffer;
    if (c instanceof Float32Array) new Float32Array(buf, this._buf, c.length).set(c);
    else new Int16Array(buf, this._buf, c.length).set(c);
  }

  /**
   * Feed 48 kHz mono samples and return the output that became available.
   * Int16Array input uses the CLI's scaling (x / 32767). Float32Array input
   * is used as-is (1.0 = full scale, no clamping or 16-bit rounding).
   * Output arrives in whole blocks (block * 480 samples), so it is often empty.
   * @param {Int16Array|Float32Array} x
   * @returns {Int16Array}
   * @throws after flush() until reset().
   */
  push(x) {
    this._alive();
    if (!(x instanceof Int16Array || x instanceof Float32Array)) {
      throw new TypeError('push: expected Int16Array or Float32Array');
    }
    const m = this._m;
    const f32 = x instanceof Float32Array;
    const parts = [];
    for (let i = 0; i < x.length; i += CHUNK) {
      const c = x.subarray(i, Math.min(x.length, i + CHUNK));
      this._stage(c);
      const rc = f32 ? m._u3_push_f32(this._h, this._buf, c.length) : m._u3_push_s16(this._h, this._buf, c.length);
      if (rc !== 0) throw new Error('push: stream already flushed; call reset() first');
      parts.push(this._pull());
    }
    this._in += x.length;
    return concat(parts);
  }

  /**
   * End the stream: process the remaining samples and return the last output
   * (the trailing partial hop is zeros). Total output over the stream is
   * outputLength(total input).
   * @returns {Int16Array}
   */
  flush() {
    this._alive();
    this._m._u3_flush(this._h);
    return this._pull();
  }

  /**
   * Pool engines only: start push(x) on this engine's own thread and return
   * at once; collect() waits and returns the output. x may hold at most
   * 480000 samples (10 s). Lets one thread keep several engines busy.
   * @param {Int16Array|Float32Array} x
   */
  pushAsync(x) {
    this._alive();
    if (!this._async) throw new Error('pushAsync: only for engines from createUndeafen3Pool()');
    if (x.length > CHUNK) throw new RangeError(`pushAsync: at most ${CHUNK} samples per call`);
    this._stage(x);
    if (x instanceof Float32Array) this._m._u3_push_f32_async(this._h, this._buf, x.length);
    else this._m._u3_push_s16_async(this._h, this._buf, x.length);
    this._in += x.length;
    this._pending = true;
  }

  /** Pool engines only: start flush() on this engine's thread; collect() returns the output. */
  flushAsync() {
    this._alive();
    if (!this._async) throw new Error('flushAsync: only for engines from createUndeafen3Pool()');
    this._m._u3_flush_async(this._h);
    this._pending = true;
  }

  /** True while a pushAsync()/flushAsync() is still running (never blocks). */
  busy() {
    return this._pending && this._m._u3_busy(this._h) === 1;
  }

  /**
   * Wait for the pending pushAsync()/flushAsync() and return its output
   * (empty if nothing is pending).
   * @returns {Int16Array}
   * @throws if the push came after flush() without reset().
   */
  collect() {
    if (!this._h) throw new Error('undeafen3: engine destroyed');
    if (!this._pending) return new Int16Array(0);
    const rc = this._m._u3_wait(this._h);
    this._pending = false;
    if (rc !== 0) throw new Error('push: stream already flushed; call reset() first');
    return this._pull();
  }

  /** Start a new stream (clears all model state and pending output). */
  reset() {
    this._alive();
    this._m._u3_reset(this._h);
    this._in = 0;
  }

  /**
   * Enhance a whole clip: reset, push, flush.
   * @param {Int16Array|Float32Array} x  48 kHz mono
   * @param {object} [o]
   * @param {(done: number, total: number) => void} [o.onProgress]  called
   *   after every chunk with input samples processed so far.
   * @param {number} [o.chunk=480000]  input samples per push (10 s).
   * @returns {Int16Array} outputLength(x.length) samples
   */
  process(x, { onProgress, chunk = 480000 } = {}) {
    this.reset();
    const out = new Int16Array(outputLength(x.length));
    let w = 0;
    for (let i = 0; i < x.length; i += chunk) {
      const o = this.push(x.subarray(i, Math.min(x.length, i + chunk)));
      out.set(o, w);
      w += o.length;
      if (onProgress) onProgress(Math.min(x.length, i + chunk), x.length);
    }
    const o = this.flush();
    out.set(o, w);
    w += o.length;
    if (w !== out.length) throw new Error(`internal: output length ${w} != ${out.length}`);
    return out;
  }

  /** Seconds spent inside the model (STFT .. ISTFT) since the last reset. */
  modelSeconds() {
    if (!this._h) throw new Error('undeafen3: engine destroyed');
    return this._m._u3_model_seconds(this._h);
  }

  /**
   * Free the engine (its state and helper threads; the threads return to the
   * module's pool). The object cannot be used afterwards. The shared module
   * instance stays loaded for later engines.
   */
  destroy() {
    if (!this._h) return;
    if (this._pending) this.collect();
    this._m._u3_destroy(this._h);
    this._m._free(this._buf);
    this._h = 0;
    this._inst.live--;
    if (this.threads > 1) this._inst.threadedLive--;
  }
}

/**
 * Several engines in one module instance sharing one copy of the weights
 * (see createUndeafen3Pool). `engines[i]` can be driven directly with
 * pushAsync()/flushAsync()/collect() for streaming input; processAll() is
 * the whole-array convenience.
 */
export class Undeafen3Pool {
  /** @private use createUndeafen3Pool() */
  constructor(inst, engines, parallel) {
    this._inst = inst;
    /** @type {Undeafen3[]} */
    this.engines = engines;
    for (const e of engines) e._async = true;
    /** True when the engines run in parallel (pthreads build). */
    this.parallel = parallel;
    /** Pool size (files processed at once). */
    this.size = engines.length;
  }

  /**
   * Enhance several whole clips, up to `size` at a time, each on its own
   * engine and thread. Returns one Int16Array per input (outputLength(n)
   * samples each), identical to createUndeafen3().process() on each input.
   * @param {(Int16Array|Float32Array)[]} inputs  48 kHz mono clips
   * @param {object} [o]
   * @param {(done: number, total: number) => void} [o.onProgress]  input
   *   samples done so far over all inputs.
   * @param {number} [o.chunk=480000]  samples per push (max 480000).
   * @returns {Int16Array[]}
   */
  processAll(inputs, { onProgress, chunk = CHUNK } = {}) {
    chunk = Math.min(CHUNK, Math.max(HOP_SAMPLES, chunk | 0));
    const outs = inputs.map((x) => new Int16Array(outputLength(x.length)));
    const total = inputs.reduce((s, x) => s + x.length, 0);
    let done = 0;
    let next = 0;
    let seq = 0;
    // Active jobs: { e, x, i (input index), off (pushed), w (written), flushed, t (start order) }
    const jobs = [];
    const take = (e) => {
      if (next >= inputs.length) return null;
      e.reset();
      return { e, x: inputs[next], i: next++, off: 0, w: 0, flushed: false, t: 0 };
    };
    // Start the job's next step: a chunk, or the flush after the last chunk.
    const start = (j) => {
      if (j.off < j.x.length) {
        const c = j.x.subarray(j.off, Math.min(j.x.length, j.off + chunk));
        j.e.pushAsync(c);
        j.off += c.length;
        done += c.length;
      } else {
        j.e.flushAsync();
        j.flushed = true;
      }
      j.t = seq++;
    };
    // Collect a finished step; returns the job to keep running (or null).
    const finish = (j) => {
      const o = j.e.collect();
      outs[j.i].set(o, j.w);
      j.w += o.length;
      if (!j.flushed) { start(j); return j; }
      if (j.w !== outs[j.i].length) throw new Error(`internal: output length ${j.w} != ${outs[j.i].length}`);
      const n = take(j.e);
      if (n) start(n);
      return n;
    };
    for (const e of this.engines) {
      const j = take(e);
      if (j) { start(j); jobs.push(j); }
    }
    // No barrier between engines: refill every engine that has finished; if
    // none has, block on the one that started its step first.
    while (jobs.length) {
      let any = false;
      for (let k = jobs.length - 1; k >= 0; k--) {
        if (jobs[k].e.busy()) continue;
        any = true;
        const n = finish(jobs[k]);
        if (n) jobs[k] = n; else jobs.splice(k, 1);
      }
      if (!any) {
        let k = 0;
        for (let q = 1; q < jobs.length; q++) if (jobs[q].t < jobs[k].t) k = q;
        const n = finish(jobs[k]);
        if (n) jobs[k] = n; else jobs.splice(k, 1);
      }
      if (onProgress) onProgress(done, total);
    }
    return outs;
  }

  /** Free all engines (the module instance is released with them). */
  destroy() {
    for (const e of this.engines) e.destroy();
    this.engines = [];
  }
}

/** Concatenate Int16Arrays (returns the only part as-is). */
function concat(parts) {
  if (parts.length === 1) return parts[0];
  let n = 0;
  for (const p of parts) n += p.length;
  const r = new Int16Array(n);
  let o = 0;
  for (const p of parts) { r.set(p, o); o += p.length; }
  return r;
}
