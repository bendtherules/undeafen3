#!/usr/bin/env node
// Baseline runner: the upstream DeepFilterNet Rust/tract WebAssembly build
// (wasm-pack, `df_create_default` / `df_process_frame` API, weights baked in,
// runtime parameters aligned with the native CLI). Not part of undeafen3; it
// exists only so the benchmark compares against the usual way of running
// DeepFilterNet3 in a browser.
//
//   node wasm/bench/libdf.mjs --glue DIR IN.s16 OUT.s16 [--workers N]
//        [--lead-in SECONDS] [--atten-db DB]
//
// DIR holds the wasm-bindgen glue `df.js` and `df_bg.wasm` (--target web).
// IN/OUT are headerless s16le 48 kHz mono. The module is compiled once and the
// compiled WebAssembly.Module is shared by every worker (each worker still
// instantiates its own memory and weights), as a browser app would do.
//
// --workers 1 (default) runs the whole file as one stream on one worker thread:
// exact streaming. --workers N > 1 reproduces the usual chunked web scheme:
// the file is split into N equal chunks (whole 480-sample frames), one per
// worker, and every chunk after the first is prefixed with --lead-in seconds
// (default 2) of preceding audio that is processed with a fresh model state
// and then discarded. This is not exact streaming: each seam restarts the
// model state, so the output differs from a single stream near the seams.
//
// Output follows the undeafen3/native CLI convention so files compare sample
// by sample: input scaled by 1/32767, the first 1440 samples (the model's
// delay) dropped, output = max(N - 1440, 0) samples, trunc(x * 32767)
// saturated. The trailing partial frame is emitted as zeros, like the native
// CLI (the web app passes it through, which only touches the last < 10 ms).
//
// Prints one line to stderr:
//   LIBDF samples=... workers=... lead_in=...s load=...s process=...s x_process=...
import { readFile, writeFile } from 'node:fs/promises';
import { Worker, isMainThread, parentPort, workerData } from 'node:worker_threads';
import { pathToFileURL } from 'node:url';
import path from 'node:path';

const FRAME = 480;
const DELAY = 1440;

if (!isMainThread) {
  // Worker: init the glue with the shared module, process one chunk.
  const { glueUrl, module, atten } = workerData;
  const glue = await import(glueUrl);
  glue.initSync({ module });
  parentPort.postMessage({ type: 'ready' });
  parentPort.on('message', ({ pcm }) => {
    const t0 = performance.now();
    const h = glue.df_create_default(atten);
    const input = new Float32Array(pcm);
    const frames = Math.floor(input.length / FRAME);
    const out = new Float32Array(frames * FRAME);
    for (let f = 0; f < frames; f++) {
      const s = f * FRAME;
      out.set(glue.df_process_frame(h, input.subarray(s, s + FRAME)).subarray(0, FRAME), s);
    }
    glue.df_free(h);
    parentPort.postMessage({ type: 'result', buf: out.buffer, ms: performance.now() - t0 }, [out.buffer]);
  });
} else {
  await main();
}

/** Parse arguments, run the chunks on the worker pool, write OUT. */
async function main() {
  const args = process.argv.slice(2);
  const pos = [];
  const opt = { glue: '', workers: 1, leadIn: 2, attenDb: 100 };
  for (let i = 0; i < args.length; i++) {
    const a = args[i];
    if (a === '--glue') opt.glue = args[++i];
    else if (a === '--workers') opt.workers = Math.max(1, +args[++i] | 0);
    else if (a === '--lead-in') opt.leadIn = +args[++i];
    else if (a === '--atten-db') opt.attenDb = +args[++i];
    else pos.push(a);
  }
  if (pos.length !== 2 || !opt.glue) {
    console.error('usage: libdf.mjs --glue DIR IN.s16 OUT.s16 [--workers N] [--lead-in S] [--atten-db DB]');
    process.exit(2);
  }
  const [inPath, outPath] = pos;
  const t0 = performance.now();
  const inBuf = await readFile(inPath);
  const n = inBuf.length >> 1;
  const pcm = new Int16Array(n);
  new Uint8Array(pcm.buffer).set(inBuf.subarray(0, n * 2));
  const x = Float32Array.from(pcm, (v) => v / 32767);

  const module = await WebAssembly.compile(await readFile(path.join(opt.glue, 'df_bg.wasm')));
  const glueUrl = pathToFileURL(path.resolve(opt.glue, 'df.js')).href;
  const chunks = planChunks(n, opt.workers, opt.leadIn);
  const workers = await Promise.all(chunks.map(() => new Promise((res, rej) => {
    const w = new Worker(new URL(import.meta.url), { workerData: { glueUrl, module, atten: opt.attenDb } });
    w.once('message', () => res(w));
    w.once('error', rej);
  })));
  const tLoad = performance.now();

  // Run every chunk at once (one per worker) and stitch the kept regions.
  const total = Math.floor(n / FRAME) * FRAME;
  const y = new Float32Array(total);
  const ms = await Promise.all(chunks.map((c, i) => new Promise((res) => {
    const w = workers[i];
    w.once('message', ({ buf, ms }) => {
      y.set(new Float32Array(buf).subarray(c.lead, c.lead + (c.end - c.start)), c.start);
      res(ms);
    });
    const slice = x.slice(c.start - c.lead, c.end);
    w.postMessage({ pcm: slice.buffer }, [slice.buffer]);
  })));
  const tProc = performance.now();
  await Promise.all(workers.map((w) => w.terminate()));

  const out = new Int16Array(Math.max(n - DELAY, 0));
  for (let i = 0; i < out.length; i++) {
    const j = i + DELAY;
    if (j >= total) break;  // trailing partial frame stays zero
    out[i] = Math.min(32767, Math.max(-32768, Math.trunc(y[j] * 32767)));
  }
  await writeFile(outPath, new Uint8Array(out.buffer));
  const audio = n / 48000;
  const proc = (tProc - tLoad) / 1000;
  console.error(`LIBDF samples=${n} out=${out.length} workers=${chunks.length} lead_in=${opt.leadIn}s ` +
    `load=${((tLoad - t0) / 1000).toFixed(2)}s process=${proc.toFixed(2)}s ` +
    `slowest_chunk=${(Math.max(...ms) / 1000).toFixed(2)}s x_process=${(audio / proc).toFixed(1)} ` +
    `rss=${(process.memoryUsage().rss / 2 ** 20).toFixed(0)}MB`);
}

/**
 * Split n samples into `lanes` chunks of whole frames, the scheme of the
 * chunked web app: chunk i covers [start, end) and carries `lead` samples of
 * preceding context (0 for the first chunk).
 * Example: planChunks(960000, 2, 2) -> [{start:0,end:480000,lead:0},
 *   {start:480000,end:960000,lead:96000}]
 */
function planChunks(n, lanes, leadInSeconds) {
  const total = Math.floor(n / FRAME) * FRAME;
  const count = Math.min(lanes, Math.max(1, Math.ceil(total / FRAME)));
  const per = Math.ceil(total / count / FRAME) * FRAME;
  const leadIn = Math.round(leadInSeconds * 48000);
  const chunks = [];
  for (let i = 0; i < count; i++) {
    const start = i * per;
    if (start >= total) break;
    chunks.push({ start, end: Math.min(start + per, total), lead: i === 0 ? 0 : Math.min(leadIn, start) });
  }
  return chunks;
}
