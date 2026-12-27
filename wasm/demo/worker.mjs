// undeafen3 demo Web Worker (module worker). Owns one engine and processes
// 48 kHz mono Float32 audio sent from the page, reporting progress.
//
// Messages in:
//   { type: 'init', weights: ArrayBuffer, threads, attenDb, block }
//   { type: 'process', id, samples: Float32Array }
// Messages out:
//   { type: 'ready', threads, loadMs }
//   { type: 'progress', id, done, total, elapsedMs }
//   { type: 'done', id, output: Int16Array, elapsedMs, modelSeconds }
//   { type: 'error', id?, message }
import { createUndeafen3 } from '../lib/undeafen3.mjs';

let engine = null;
let cfg = null;

self.onmessage = async (ev) => {
  const msg = ev.data;
  try {
    if (msg.type === 'init') {
      const t0 = performance.now();
      // Re-create when the options change (attenuation/block/threads are
      // fixed per engine).
      if (engine) engine.destroy();
      engine = null;
      cfg = { threads: msg.threads, attenDb: msg.attenDb, block: msg.block };
      engine = await createUndeafen3({ weights: msg.weights, ...cfg });
      self.postMessage({ type: 'ready', threads: engine.threads, loadMs: performance.now() - t0 });
    } else if (msg.type === 'process') {
      if (!engine) throw new Error('engine not initialised');
      const x = msg.samples;
      const t0 = performance.now();
      // The decoder's floats are used as-is (1.0 = full scale). Browsers differ
      // in how they map 16-bit PCM to float (Chrome: s / 32767 for s >= 0,
      // s / 32768 below), so output can differ from the CLI by +-1 LSB on a
      // fraction of samples.
      let last = 0;
      const out = engine.process(x, {
        chunk: 48000 * 2,
        onProgress: (done, total) => {
          const now = performance.now();
          if (now - last > 100 || done === total) {
            last = now;
            self.postMessage({ type: 'progress', id: msg.id, done, total, elapsedMs: now - t0 });
          }
        },
      });
      const elapsedMs = performance.now() - t0;
      self.postMessage({ type: 'done', id: msg.id, output: out, elapsedMs, modelSeconds: engine.modelSeconds() },
        [out.buffer]);
    }
  } catch (err) {
    self.postMessage({ type: 'error', id: msg.id, message: String(err && err.message || err) });
  }
};
