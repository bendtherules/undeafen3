// undeafen3 demo Web Worker (module worker). Hosts an engine pool: one module
// instance and one copy of the weights for `streams` files processed at once
// (createUndeafen3Pool), each file in its own slot. The page streams each
// file in chunks, so memory stays bounded however long the file is.
//
// Messages in:
//   { type: 'init', weights: ArrayBuffer, streams, threads, attenDb, block, simd }
//   { type: 'start', slot }                       new stream in `slot`
//   { type: 'chunk', slot, samples }              Int16Array or Float32Array, 48 kHz mono, <= 10 s
//   { type: 'end', slot }                         end of the stream in `slot`
// Messages out:
//   { type: 'ready', streams, threads, simd, parallel, loadMs }
//   { type: 'out', slot, output: Int16Array, final }   one per chunk / end
//   { type: 'error', slot?, message }
//
// A chunk runs on its slot's own thread (pushAsync) and the worker returns to
// its message loop at once, so all slots work in parallel; finished slots are
// collected by a short polling loop. The page keeps at most one chunk per slot
// in flight. The decoder's samples are used as-is: Int16Array with the CLI's
// scaling (x / 32767), Float32Array with 1.0 = full scale.
import { createUndeafen3Pool } from '../lib/undeafen3.mjs';

let pool = null;
const slots = [];  // { pending: boolean, final: boolean }
let polling = false;

/** Collect slot `i`'s finished call and post its output to the page. */
function deliver(i) {
  const s = slots[i];
  const output = pool.engines[i].collect();
  s.pending = false;
  self.postMessage({ type: 'out', slot: i, output, final: s.final }, [output.buffer]);
}

/** Poll every pending slot until none is left (non-blocking busy() checks). */
function poll() {
  let left = false;
  for (let i = 0; i < slots.length; i++) {
    if (!slots[i].pending) continue;
    if (pool.engines[i].busy()) left = true;
    else {
      try { deliver(i); } catch (err) { slots[i].pending = false; self.postMessage({ type: 'error', slot: i, message: String(err.message || err) }); }
    }
  }
  polling = left;
  if (left) setTimeout(poll, 1);
}

self.onmessage = async (ev) => {
  const msg = ev.data;
  try {
    if (msg.type === 'init') {
      const t0 = performance.now();
      if (pool) pool.destroy();
      pool = null;
      pool = await createUndeafen3Pool({ weights: msg.weights, size: msg.streams, threads: msg.threads,
        attenDb: msg.attenDb, block: msg.block, simd: msg.simd });
      slots.length = 0;
      for (let i = 0; i < pool.size; i++) slots.push({ pending: false, final: false });
      const e = pool.engines[0];
      self.postMessage({ type: 'ready', streams: pool.size, threads: e.threads, simd: e.simd,
        parallel: pool.parallel, loadMs: performance.now() - t0 });
      return;
    }
    if (!pool) throw new Error('engine not initialised');
    const i = msg.slot, e = pool.engines[i], s = slots[i];
    // At most one call per slot is in flight; a new one waits for the last.
    if (s.pending) deliver(i);
    if (msg.type === 'start') {
      e.reset();
      s.final = false;
    } else if (msg.type === 'chunk') {
      s.final = false;
      e.pushAsync(msg.samples);
      s.pending = true;
    } else if (msg.type === 'end') {
      s.final = true;
      e.flushAsync();
      s.pending = true;
    }
    if (s.pending && !polling) { polling = true; setTimeout(poll, 0); }
  } catch (err) {
    self.postMessage({ type: 'error', slot: msg.slot, message: String(err && err.message || err) });
  }
};
