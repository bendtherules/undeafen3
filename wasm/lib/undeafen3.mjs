// undeafen3 WebAssembly API (ES module). Works in browsers, Web Workers and
// Node.js 18+. Loads ../dist/undeafen3.mjs (single-threaded) or
// ../dist/undeafen3-mt.mjs (pthreads; needs SharedArrayBuffer, i.e. a
// cross-origin isolated page in browsers).
//
//   import { createUndeafen3 } from './lib/undeafen3.mjs';
//   const e = await createUndeafen3({ weights: arrayBuffer });  // DFN3RT01 file
//   const out = e.process(int16OrFloat32At48kMono);              // Int16Array
//
//   // streaming
//   e.reset();
//   for (const chunk of chunks) sink(e.push(chunk));  // Int16Array, possibly empty
//   sink(e.flush());
//   e.destroy();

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

// Input is copied into the wasm heap in chunks of this many samples.
const CHUNK = 48000 * 4;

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
 * @param {string|URL} [opts.moduleUrl]  override the Emscripten glue module
 *   URL (default: ../dist/undeafen3.mjs or ../dist/undeafen3-mt.mjs next to
 *   this file).
 * @param {object} [opts.moduleArgs]  extra Emscripten module arguments
 *   (e.g. { locateFile, wasmBinary }).
 * @returns {Promise<Undeafen3>}
 * @throws if the weight file is not a valid DFN3RT01 file.
 *
 * Example:
 *   const e = await createUndeafen3({ weights, attenDb: 12, threads: 3 });
 */
export async function createUndeafen3(opts = {}) {
  const { weights, attenDb = 100, block = 64, moduleArgs = {} } = opts;
  if (!weights) throw new TypeError('createUndeafen3: `weights` (ArrayBuffer) is required');
  const wbytes = weights instanceof ArrayBuffer
    ? new Uint8Array(weights)
    : new Uint8Array(weights.buffer, weights.byteOffset, weights.byteLength);
  const magic = String.fromCharCode(...wbytes.subarray(0, 8));
  if (magic !== 'DFN3RT01') throw new Error('weights: not a DFN3RT01 file (export it with scripts/export_weights.py)');
  let threads = Math.max(1, Math.min(3, (opts.threads ?? 1) | 0));
  if (threads > 1 && !threadsSupported()) threads = 1;
  const url = String(opts.moduleUrl ??
    new URL(threads > 1 ? '../dist/undeafen3-mt.mjs' : '../dist/undeafen3.mjs', import.meta.url));
  const shareable = Object.keys(moduleArgs).length === 0;
  const inst = await getInstance(url, threads > 1, shareable, moduleArgs);
  inst.errors.length = 0;
  try {
    const e = new Undeafen3(inst, wbytes, { attenDb, block, threads });
    inst.live++;
    if (threads > 1) inst.threadedLive++;
    return e;
  } catch (err) {
    // A rejected weight file may have aborted the module: never reuse it.
    if (instances.get(url) === inst) instances.delete(url);
    throw err;
  }
}

// One Emscripten module instance per glue URL, shared by the engines created
// from it (each engine is a separate session with its own weights and state
// in that instance's heap). A threaded instance pre-starts 3 pthread workers,
// enough for one engine with 2-3 threads; while such an engine is alive,
// another threaded engine gets a fresh instance so the pools never run dry.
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
 * One engine: one stream at a time, with its own weights and state. Engines
 * created from the same build share a module instance (see getInstance).
 */
export class Undeafen3 {
  /** @private use createUndeafen3() */
  constructor(inst, wbytes, { attenDb, block, threads }) {
    const mod = inst.mod;
    const errors = inst.errors;
    this._inst = inst;
    this._m = mod;
    const wptr = mod._malloc(wbytes.byteLength);
    this._u8().set(wbytes, wptr);
    let h = 0;
    try {
      h = mod._u3_create(wptr, wbytes.byteLength, block | 0, +attenDb, threads);
    } catch (err) {
      // The engine exits (aborting the module) when a tensor is missing or
      // has the wrong size; surface its stderr message.
      throw new Error(`weights rejected: ${errors.join(' ') || err}`);
    } finally {
      mod._free(wptr);
    }
    if (!h) throw new Error('weights: truncated or malformed DFN3RT01 file');
    this._h = h;
    this._buf = mod._malloc(CHUNK * 4);
    this._in = 0;
    /** Attenuation limit in dB. */
    this.attenDb = +attenDb;
    /** Hops per block. */
    this.block = block | 0;
    /** Engine threads actually in use (1 if the threaded build was unavailable). */
    this.threads = mod._u3_threads(h);
  }

  _u8() { return new Uint8Array(this._m.wasmMemory.buffer); }

  _alive() {
    if (!this._h) throw new Error('undeafen3: engine destroyed');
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
      const buf = m.wasmMemory.buffer;
      if (f32) new Float32Array(buf, this._buf, c.length).set(c);
      else new Int16Array(buf, this._buf, c.length).set(c);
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
    this._alive();
    return this._m._u3_model_seconds(this._h);
  }

  /**
   * Free the engine (its weights, state and helper threads; the threads
   * return to the module's pool). The object cannot be used afterwards.
   * The shared module instance stays loaded for later engines.
   */
  destroy() {
    if (!this._h) return;
    this._m._u3_destroy(this._h);
    this._m._free(this._buf);
    this._h = 0;
    this._inst.live--;
    if (this.threads > 1) this._inst.threadedLive--;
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
