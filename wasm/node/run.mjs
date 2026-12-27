#!/usr/bin/env node
// Node.js runner for the undeafen3 WebAssembly build (testing and parity).
//
//   node wasm/node/run.mjs IN.s16 OUT.s16 WEIGHTS.bin [--threads 1|2|3]
//        [--block 64] [--atten-db 100] [--chunk SAMPLES] [--float]
//
// IN/OUT are headerless s16le 48 kHz mono, like the native CLI's stdin/stdout,
// so OUT can be compared byte for byte with `undeafen3 WEIGHTS < IN > OUT`.
// --chunk N streams the input through push() in N-sample pieces (default:
// one process() call over the whole file); --float feeds Float32 samples
// (x / 32767) instead of Int16. Prints one STAGES-style line to stderr:
//   WASM samples=... threads=... model=...s total=...s x=...
import { readFile, writeFile } from 'node:fs/promises';
import { createUndeafen3 } from '../lib/undeafen3.mjs';

const args = process.argv.slice(2);
const pos = [];
const opt = { threads: 1, block: 64, attenDb: 100, chunk: 0, float: false };
for (let i = 0; i < args.length; i++) {
  const a = args[i];
  if (a === '--threads') opt.threads = +args[++i];
  else if (a === '--block') opt.block = +args[++i];
  else if (a === '--atten-db') opt.attenDb = +args[++i];
  else if (a === '--chunk') opt.chunk = +args[++i];
  else if (a === '--float') opt.float = true;
  else pos.push(a);
}
if (pos.length !== 3) {
  console.error('usage: run.mjs IN.s16 OUT.s16 WEIGHTS.bin [--threads N] [--block N] [--atten-db DB] [--chunk N] [--float]');
  process.exit(2);
}
const [inPath, outPath, wPath] = pos;

const t0 = performance.now();
const [inBuf, wBuf] = await Promise.all([readFile(inPath), readFile(wPath)]);
// Copy into an aligned Int16Array (Buffer offsets may be odd).
const pcm = new Int16Array(inBuf.length >> 1);
new Uint8Array(pcm.buffer).set(inBuf.subarray(0, pcm.length * 2));
const e = await createUndeafen3({ weights: wBuf, threads: opt.threads, block: opt.block, attenDb: opt.attenDb });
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
