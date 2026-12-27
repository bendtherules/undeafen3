#!/usr/bin/env node
// Node.js runner for the undeafen3 WebAssembly build (testing and parity).
//
//   node wasm/node/run.mjs IN.s16 OUT.s16 WEIGHTS.bin [--threads 1|2|3]
//        [--block 64] [--atten-db 100] [--chunk SAMPLES] [--float] [--dist DIR]
//        [--simd standard|relaxed]
//
// IN/OUT are headerless s16le 48 kHz mono, like the native CLI's stdin/stdout,
// so OUT can be compared byte for byte with `undeafen3 WEIGHTS < IN > OUT`.
// --chunk N streams the input through push() in N-sample pieces (default:
// one process() call over the whole file); --float feeds Float32 samples
// (x / 32767) instead of Int16. --dist DIR loads the Emscripten builds from
// DIR instead of ../dist (to compare builds); --simd relaxed uses the opt-in
// relaxed-SIMD build. Prints one line to stderr:
//   WASM samples=... threads=... model=...s total=...s x=...
import { readFile, writeFile } from 'node:fs/promises';
import path from 'node:path';
import { pathToFileURL } from 'node:url';
import { createUndeafen3 } from '../lib/undeafen3.mjs';

const args = process.argv.slice(2);
const pos = [];
const opt = { threads: 1, block: 64, attenDb: 100, chunk: 0, float: false, simd: 'standard', dist: '' };
for (let i = 0; i < args.length; i++) {
  const a = args[i];
  if (a === '--threads') opt.threads = +args[++i];
  else if (a === '--block') opt.block = +args[++i];
  else if (a === '--atten-db') opt.attenDb = +args[++i];
  else if (a === '--chunk') opt.chunk = +args[++i];
  else if (a === '--float') opt.float = true;
  else if (a === '--dist') opt.dist = args[++i];
  else if (a === '--simd') opt.simd = args[++i];
  else pos.push(a);
}
if (pos.length !== 3) {
  console.error('usage: run.mjs IN.s16 OUT.s16 WEIGHTS.bin [--threads N] [--block N] [--atten-db DB] [--chunk N] [--float]' +
    ' [--dist DIR] [--simd standard|relaxed]');
  process.exit(2);
}
const [inPath, outPath, wPath] = pos;

const t0 = performance.now();
const [inBuf, wBuf] = await Promise.all([readFile(inPath), readFile(wPath)]);
// Copy into an aligned Int16Array (Buffer offsets may be odd).
const pcm = new Int16Array(inBuf.length >> 1);
new Uint8Array(pcm.buffer).set(inBuf.subarray(0, pcm.length * 2));
// --dist DIR: use the builds in DIR instead of ../dist (A/B benchmarks).
const name = (opt.threads > 1 ? 'undeafen3-mt' : 'undeafen3') + (opt.simd === 'relaxed' ? '-relaxed' : '');
const moduleUrl = opt.dist ? pathToFileURL(path.resolve(opt.dist, `${name}.mjs`)).href : undefined;
const e = await createUndeafen3({ weights: wBuf, threads: opt.threads, block: opt.block, attenDb: opt.attenDb,
  simd: opt.simd, moduleUrl });
const tLoad = performance.now();

const input = opt.float ? Float32Array.from(pcm, (v) => v / 32767) : pcm;
let out;
if (opt.chunk > 0) {
  // Streaming path: arbitrary chunk sizes must give the same output.
  e.reset();
  const parts = [];
  for (let i = 0; i < input.length; i += opt.chunk) parts.push(e.push(input.subarray(i, i + opt.chunk)));
  parts.push(e.flush());
  out = new Int16Array(parts.reduce((n, p) => n + p.length, 0));
  let o = 0;
  for (const p of parts) { out.set(p, o); o += p.length; }
} else {
  out = e.process(input);
}
const tProc = performance.now();
await writeFile(outPath, new Uint8Array(out.buffer, out.byteOffset, out.byteLength));
const tot = (performance.now() - t0) / 1000;
const proc = (tProc - tLoad) / 1000;
const audio = pcm.length / 48000;
console.error(`WASM samples=${pcm.length} out=${out.length} threads=${e.threads} load=${((tLoad - t0) / 1000).toFixed(2)}s ` +
  `process=${proc.toFixed(2)}s model=${e.modelSeconds().toFixed(2)}s total=${tot.toFixed(2)}s ` +
  `x_process=${(audio / proc).toFixed(1)} x_total=${(audio / tot).toFixed(1)}`);
e.destroy();
process.exit(0);
