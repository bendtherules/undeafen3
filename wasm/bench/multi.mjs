#!/usr/bin/env node
// Multi-file throughput for the undeafen3 WebAssembly build (factory-like).
//
//   node wasm/bench/multi.mjs IN.s16 WEIGHTS.bin --files N [--threads T]
//        [--mode workers|pool] [--out OUT.s16] [--chunk SAMPLES] [--dist DIR]
//        [--lib FILE] [--simd standard|relaxed]
//
// --mode workers (default): N independent streams of the same input at once,
// one Node worker thread per stream (the Node equivalent of one Web Worker
// per file). The .wasm is compiled once and the compiled WebAssembly.Module
// is shared by all workers; each worker instantiates it with its own memory,
// weights and engine. --threads 2|3 uses the pthreads build in every worker.
// --mode pool: one pthreads instance, N engines sharing one weight copy
// (createUndeafen3Pool), driven from the main thread.
// --dist/--lib: builds and JS API to use (e.g. an older release tree).
// Each stream feeds the input through push() in --chunk pieces (default 10 s),
// so memory per stream is bounded by the chunk, not the file.
// All N outputs must be byte-identical (exit 1 otherwise); --out writes one.
//
// Prints:
//   MULTI files=N threads=T wall=...s x_aggregate=... x_per_file_median=... rss=...MB
import { readFile, writeFile } from 'node:fs/promises';
import { Worker, isMainThread, parentPort, workerData } from 'node:worker_threads';
import { createHash } from 'node:crypto';

if (!isMainThread) {
  const { libUrl, module, weights, threads, chunk, pcm } = workerData;
  const { createUndeafen3 } = await import(libUrl);
  // Instantiate the shared compiled module instead of fetching/compiling.
  const instantiateWasm = (imports, done) => {
    WebAssembly.instantiate(module, imports).then((inst) => done(inst, module));
    return {};
  };
  const moduleUrl = new URL(threads > 1 ? 'undeafen3-mt.mjs' : 'undeafen3.mjs', workerData.dist).href;
  const e = await createUndeafen3({ weights, threads, moduleUrl, moduleArgs: { instantiateWasm } });
  parentPort.postMessage({ type: 'ready' });
  parentPort.once('message', () => {
    const x = new Int16Array(pcm);
    const t0 = performance.now();
    const h = createHash('sha256');
    let first = null;
    const parts = [];
    e.reset();
    for (let i = 0; i < x.length; i += chunk) {
      const o = e.push(x.subarray(i, i + chunk));
      h.update(o);
      if (workerData.keep) parts.push(o);
    }
    const o = e.flush();
    h.update(o);
    if (workerData.keep) parts.push(o);
    const ms = performance.now() - t0;
    if (workerData.keep) {
      const n = parts.reduce((s, p) => s + p.length, 0);
      first = new Int16Array(n);
      let w = 0;
      for (const p of parts) { first.set(p, w); w += p.length; }
    }
    parentPort.postMessage({ type: 'done', ms, sha: h.digest('hex'), out: first, threads: e.threads });
  });
} else {
  await main();
}

/**
 * --mode pool: one pthreads module instance, N engines sharing one copy of
 * the weights (createUndeafen3Pool), driven from this thread with
 * pushAsync/collect. Prints the same MULTI line.
 */
async function runPool(opt, inBuf, n, weights) {
  const { createUndeafen3Pool } = await import('../lib/undeafen3.mjs');
  const pcm = new Int16Array(n);
  new Uint8Array(pcm.buffer).set(inBuf.subarray(0, n * 2));
  const name = opt.simd === 'relaxed' ? 'undeafen3-mt-relaxed.mjs' : 'undeafen3-mt.mjs';
  const pool = await createUndeafen3Pool({ weights, size: opt.files, threads: opt.threads, simd: opt.simd,
    moduleUrl: new URL(name, opt.dist).href });
  const t0 = performance.now();
  const outs = pool.processAll(Array.from({ length: opt.files }, () => pcm), { chunk: Math.min(opt.chunk, 192000) });
  const wall = (performance.now() - t0) / 1000;
  const rss = process.memoryUsage().rss / 2 ** 20;
  const shas = outs.map((o) => createHash('sha256').update(o).digest('hex'));
  const same = shas.every((s) => s === shas[0]);
  if (opt.out) await writeFile(opt.out, new Uint8Array(outs[0].buffer));
  const audio = n / 48000;
  console.log(`MULTI mode=pool files=${opt.files} threads=${pool.engines[0].threads} parallel=${pool.parallel} ` +
    `wall=${wall.toFixed(2)}s x_aggregate=${(audio * opt.files / wall).toFixed(1)} identical=${same} ` +
    `sha=${shas[0].slice(0, 12)} rss=${rss.toFixed(0)}MB heap=${(pool.engines[0]._m.wasmMemory.buffer.byteLength / 2 ** 20).toFixed(0)}MB`);
  pool.destroy();
  process.exit(same ? 0 : 1);
}

/** Parse args, start N workers, release them together, report throughput. */
async function main() {
  const args = process.argv.slice(2);
  const pos = [];
  const opt = { files: 1, threads: 1, out: '', chunk: 480000, mode: 'workers', simd: 'standard',
    dist: new URL('../dist/', import.meta.url).href };
  for (let i = 0; i < args.length; i++) {
    const a = args[i];
    if (a === '--files') opt.files = Math.max(1, +args[++i] | 0);
    else if (a === '--threads') opt.threads = +args[++i] | 0;
    else if (a === '--out') opt.out = args[++i];
    else if (a === '--chunk') opt.chunk = +args[++i] | 0;
    else if (a === '--mode') opt.mode = args[++i];
    else if (a === '--lib') opt.lib = new URL(args[++i], 'file://' + process.cwd() + '/').href;
    else if (a === '--simd') opt.simd = args[++i];
    else if (a === '--dist') opt.dist = new URL(args[++i].replace(/\/?$/, '/'), 'file://' + process.cwd() + '/').href;
    else pos.push(a);
  }
  if (pos.length !== 2) {
    console.error('usage: multi.mjs IN.s16 WEIGHTS.bin --files N [--threads T] [--out OUT.s16] [--chunk N]');
    process.exit(2);
  }
  const [inPath, wPath] = pos;
  const inBuf = await readFile(inPath);
  const n = inBuf.length >> 1;
  if (opt.mode === 'pool') return runPool(opt, inBuf, n, await readFile(wPath));
  // One SharedArrayBuffer for the input: every worker reads the same pages.
  const pcm = new SharedArrayBuffer(n * 2);
  new Uint8Array(pcm).set(inBuf.subarray(0, n * 2));
  const weights = new Uint8Array(await readFile(wPath));
  const wasmName = opt.threads > 1 ? 'undeafen3-mt.wasm' : 'undeafen3.wasm';
  const module = await WebAssembly.compile(await readFile(new URL(wasmName, opt.dist)));
  const libUrl = opt.lib || new URL('../lib/undeafen3.mjs', import.meta.url).href;
  const dist = opt.dist;
  const workers = await Promise.all(Array.from({ length: opt.files }, (_, i) => new Promise((res, rej) => {
    const w = new Worker(new URL(import.meta.url), {
      workerData: { libUrl, module, weights, threads: opt.threads, chunk: opt.chunk, pcm, keep: i === 0 && !!opt.out, dist },
    });
    w.once('message', () => res(w));
    w.once('error', rej);
  })));
  const t0 = performance.now();
  const results = await Promise.all(workers.map((w) => new Promise((res, rej) => {
    w.once('message', res);
    w.once('error', rej);
    w.postMessage('go');
  })));
  const wall = (performance.now() - t0) / 1000;
  const rss = process.memoryUsage().rss / 2 ** 20;
  await Promise.all(workers.map((w) => w.terminate()));
  const audio = n / 48000;
  const per = results.map((r) => audio / (r.ms / 1000)).sort((a, b) => a - b);
  const same = results.every((r) => r.sha === results[0].sha);
  if (opt.out && results[0].out) {
    const o = results[0].out;
    await writeFile(opt.out, new Uint8Array(o.buffer, o.byteOffset, o.byteLength));
  }
  console.log(`MULTI files=${opt.files} threads=${results[0].threads} wall=${wall.toFixed(2)}s ` +
    `x_aggregate=${(audio * opt.files / wall).toFixed(1)} x_per_file_median=${per[per.length >> 1].toFixed(1)} ` +
    `x_per_file_min=${per[0].toFixed(1)} identical=${same} sha=${results[0].sha.slice(0, 12)} rss=${rss.toFixed(0)}MB`);
  process.exit(same ? 0 : 1);
}
