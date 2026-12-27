#!/usr/bin/env node
// End-to-end batch runner for the WebAssembly build, mirroring the native
// CLI's factory mode so both can be measured on the same test set:
//
//   node wasm/bench/factory.mjs JOBS.tsv WEIGHTS.bin [--streams 8] [--threads 1]
//        [--simd standard|relaxed] [--out-rate 24000] [--dist DIR]
//
// JOBS.tsv holds one INPUT<TAB>OUTPUT line per file (as `undeafen3 --factory`).
// Up to --streams files run at once, each on its own Node worker thread with
// its own engine (--threads per engine): ffmpeg decodes the input to 48 kHz
// mono s16le, the engine streams it in 10 s chunks, and ffmpeg encodes the
// result to FLAC at --out-rate. Prints one line per file and a summary with
// the aggregate speed (total audio / wall time) and the peak resident memory
// of the whole process tree (Node, its threads and every ffmpeg child),
// sampled every 200 ms with `ps` (Linux and macOS).
import { Worker, isMainThread, parentPort, workerData } from 'node:worker_threads';
import { spawn, execFileSync } from 'node:child_process';
import { readFileSync, renameSync, rmSync } from 'node:fs';
import path from 'node:path';
import { pathToFileURL } from 'node:url';

if (!isMainThread) {
  const { weights, threads, simd, dist, outRate } = workerData;
  const { createUndeafen3 } = await import('../lib/undeafen3.mjs');
  const name = (threads > 1 ? 'undeafen3-mt' : 'undeafen3') + (simd === 'relaxed' ? '-relaxed' : '');
  const e = await createUndeafen3({ weights, threads, simd,
    moduleUrl: dist ? pathToFileURL(path.resolve(dist, `${name}.mjs`)).href : undefined });
  parentPort.on('message', async ({ inp, out }) => {
    const t0 = performance.now();
    const tmp = out.replace(/\.flac$/, '') + '.tmp.flac';
    try {
      const dec = spawn('ffmpeg', ['-v', 'error', '-nostdin', '-i', inp, '-ac', '1', '-ar', '48000', '-f', 's16le', '-'],
        { stdio: ['ignore', 'pipe', 'inherit'] });
      const enc = spawn('ffmpeg', ['-v', 'error', '-nostdin', '-y', '-f', 's16le', '-ar', '48000', '-ac', '1', '-i', '-',
        '-ar', String(outRate), '-c:a', 'flac', tmp], { stdio: ['pipe', 'ignore', 'inherit'] });
      const encDone = new Promise((r) => enc.on('close', r));
      const write = (o) => (o.length && !enc.stdin.write(Buffer.from(o.buffer, o.byteOffset, o.byteLength))
        ? new Promise((r) => enc.stdin.once('drain', r)) : null);
      e.reset();
      const buf = new Int16Array(480000);
      let fill = 0, n = 0, carry = null;
      for await (let b of dec.stdout) {
        if (carry) { b = Buffer.concat([carry, b]); carry = null; }
        if (b.length & 1) { carry = b.subarray(b.length - 1); b = b.subarray(0, b.length - 1); }
        const s = new Int16Array(b.buffer.slice(b.byteOffset, b.byteOffset + b.length));
        for (let i = 0; i < s.length;) {
          const k = Math.min(s.length - i, buf.length - fill);
          buf.set(s.subarray(i, i + k), fill);
          fill += k; i += k;
          if (fill === buf.length) { n += fill; await write(e.push(buf)); fill = 0; }
        }
      }
      n += fill;
      if (fill) await write(e.push(buf.subarray(0, fill)));
      await write(e.flush());
      enc.stdin.end();
      const [drc, erc] = [await new Promise((r) => (dec.exitCode !== null ? r(dec.exitCode) : dec.on('close', r))), await encDone];
      if (drc !== 0 || erc !== 0 || n === 0) throw new Error(`ffmpeg failed (decode ${drc}, encode ${erc})`);
      renameSync(tmp, out);
      parentPort.postMessage({ ok: true, inp, samples: n, ms: performance.now() - t0 });
    } catch (err) {
      rmSync(tmp, { force: true });
      parentPort.postMessage({ ok: false, inp, samples: 0, ms: performance.now() - t0, error: String(err.message || err) });
    }
  });
  parentPort.postMessage({ ready: true });
} else {
  await main();
}

/** Total RSS (MB) of this process and all its descendants, via ps. */
function treeRss() {
  const rows = execFileSync('ps', ['-A', '-o', 'pid=,ppid=,rss='], { encoding: 'utf8' }).trim().split('\n')
    .map((l) => l.trim().split(/\s+/).map(Number));
  const kids = new Map();
  for (const [p, pp] of rows) { if (!kids.has(pp)) kids.set(pp, []); kids.get(pp).push(p); }
  const rss = new Map(rows.map(([p, , r]) => [p, r]));
  let kb = 0;
  const stack = [process.pid];
  while (stack.length) { const p = stack.pop(); kb += rss.get(p) ?? 0; stack.push(...(kids.get(p) ?? [])); }
  return kb / 1024;
}

async function main() {
  const args = process.argv.slice(2);
  const pos = [];
  const opt = { streams: 8, threads: 1, simd: 'standard', outRate: 24000, dist: '' };
  for (let i = 0; i < args.length; i++) {
    const a = args[i];
    if (a === '--streams') opt.streams = Math.max(1, +args[++i] | 0);
    else if (a === '--threads') opt.threads = +args[++i] | 0;
    else if (a === '--simd') opt.simd = args[++i];
    else if (a === '--out-rate') opt.outRate = +args[++i] | 0;
    else if (a === '--dist') opt.dist = args[++i];
    else pos.push(a);
  }
  if (pos.length !== 2) {
    console.error('usage: factory.mjs JOBS.tsv WEIGHTS.bin [--streams N] [--threads T] [--simd S] [--out-rate R] [--dist DIR]');
    process.exit(2);
  }
  const jobs = readFileSync(pos[0], 'utf8').split('\n').map((l) => l.replace(/\r$/, '').split('\t'))
    .filter((p) => p.length >= 2 && p[0]).map(([inp, out]) => ({ inp, out }));
  const weights = new Uint8Array(readFileSync(pos[1]));
  let peak = 0;
  const timer = setInterval(() => { peak = Math.max(peak, treeRss()); }, 200);
  const t0 = performance.now();
  const n = Math.min(opt.streams, jobs.length);
  const workers = await Promise.all(Array.from({ length: n }, () => new Promise((res, rej) => {
    const w = new Worker(new URL(import.meta.url), { workerData: { weights, threads: opt.threads, simd: opt.simd,
      dist: opt.dist, outRate: opt.outRate } });
    w.once('message', () => res(w));
    w.once('error', rej);
  })));
  let next = 0, failed = 0, total = 0;
  await Promise.all(workers.map((w) => (async () => {
    while (next < jobs.length) {
      const j = jobs[next++];
      const r = await new Promise((res) => { w.once('message', res); w.postMessage(j); });
      const s = r.samples / 48000;
      total += s;
      if (!r.ok) failed++;
      console.error(`[${r.ok ? 'ok' : 'fail'}] ${j.inp} (${s.toFixed(0)}s audio in ${(r.ms / 1000).toFixed(1)}s, ` +
        `${(s / (r.ms / 1000)).toFixed(0)}x)${r.ok ? '' : ' ' + r.error}`);
    }
  })()));
  const wall = (performance.now() - t0) / 1000;
  clearInterval(timer);
  peak = Math.max(peak, treeRss());
  await Promise.all(workers.map((w) => w.terminate()));
  console.log(`FACTORY files=${jobs.length} streams=${n} threads=${opt.threads} simd=${opt.simd} audio=${total.toFixed(0)}s ` +
    `wall=${wall.toFixed(1)}s x=${(total / wall).toFixed(1)} peak_tree_rss=${peak.toFixed(0)}MB failed=${failed}`);
  process.exit(failed ? 1 : 0);
}
