#!/usr/bin/env node
// Per-section profile of the undeafen3 WebAssembly build (one thread), in the
// same sections as the native `UNDEAFEN3_PROF=1 undeafen3 W --threads 1`.
//
//   node wasm/bench/profile.mjs IN.s16 WEIGHTS.bin [--dist DIR] [--native BIN]
//
// --native BIN also runs the native engine with UNDEAFEN3_PROF=1 --threads 1
// on the same input and prints both columns side by side. "glue" is the
// wall time of push()/flush() outside the engine's model timer (JS copies,
// int16 conversion, output quantization); "other" is model time outside the
// listed sections.
import { readFile } from 'node:fs/promises';
import { spawnSync } from 'node:child_process';
import { pathToFileURL } from 'node:url';
import { createUndeafen3 } from '../lib/undeafen3.mjs';

const NAMES = ['feat', 'enc_conv', 'enc_gru', 'erb_gru', 'erb_conv', 'df_dec', 'df_rest', 'apply', 'stft',
  'dfr_skip', 'dfr_out', 'dfr_tanh', 'dfr_convp', 'dfr_pw', 'gru_inproj', 'gru_rec', 'dfc0_dw', 'dfc0_pw',
  'dfc1', 'fc_emb', 'erb_enc'];
// Rows: [label, section ids summed, indent]. Top-level sections partition the
// model time; indented rows are subsections of the row above them.
const ROWS = [
  ['stft (analysis+synthesis)', [8], 0],
  ['features (ERB, unit norm)', [0], 0],
  ['encoder convs', [1], 0],
  ['  erb_conv0..3', [20], 1], ['  df_conv0 3x3', [16], 1], ['  df_conv0 pointwise', [17], 1],
  ['  df_conv1', [18], 1], ['  df_fc_emb', [19], 1],
  ['enc GRU (lin_in, 1 layer, lin_out)', [2], 0],
  ['erb GRU (lin_in, 2 layers, lin_out)', [3], 0],
  ['erb decoder convs + mask', [4], 0],
  ['df decoder', [5], 0],
  ['  df_skip', [9], 1], ['  df_out', [10], 1], ['  tanh', [11], 1], ['  df_convp', [12], 1],
  ['apply mask + deep filter', [7], 0],
  ['all GRUs: input projection', [14], 2], ['all GRUs: recurrence', [15], 2],
];

const args = process.argv.slice(2);
const pos = [];
let dist = null, native = null;
for (let i = 0; i < args.length; i++) {
  if (args[i] === '--dist') dist = args[++i];
  else if (args[i] === '--native') native = args[++i];
  else pos.push(args[i]);
}
if (pos.length !== 2) { console.error('usage: profile.mjs IN.s16 WEIGHTS.bin [--dist DIR] [--native BIN]'); process.exit(2); }
const [inPath, wPath] = pos;
const inBuf = await readFile(inPath);
const pcm = new Int16Array(inBuf.length >> 1);
new Uint8Array(pcm.buffer).set(inBuf.subarray(0, pcm.length * 2));
const audio = pcm.length / 48000;

const moduleUrl = dist ? pathToFileURL(`${dist.replace(/\/$/, '')}/undeafen3.mjs`).href : undefined;
const e = await createUndeafen3({ weights: await readFile(wPath), threads: 1, moduleUrl });
e.process(pcm.subarray(0, 48000 * 5));  // warm up (tier-up) before timing
e._m._u3_prof(-1);
const t0 = performance.now();
e.process(pcm);
const wall = (performance.now() - t0) / 1000;
const model = e.modelSeconds();
const w = NAMES.map((_, i) => e._m._u3_prof(i));
w.glue = wall - model;
w.model = model;
w.wall = wall;

let n = null;
if (native) {
  const r = spawnSync(native, [wPath, '--threads', '1'], { input: inBuf, env: { ...process.env, UNDEAFEN3_PROF: '1' },
    maxBuffer: inBuf.length * 2 });
  const err = r.stderr.toString();
  n = NAMES.map((nm) => +(err.match(new RegExp(`PROF ${nm}\\s+([0-9.]+)`))?.[1] ?? 0));
  const st = err.match(/model_dsp=([0-9.]+) total=([0-9.]+)/);
  n.wall = +st[2];
  n.model = n.wall;
  n.glue = 0;
}
const sum = (v, ids) => ids.reduce((s, i) => s + v[i], 0);
const top = (v) => [0, 1, 2, 3, 4, 5, 7, 8].reduce((s, i) => s + v[i], 0);
const fmt = (s, tot) => `${(s * 1000).toFixed(0).padStart(6)} ms ${(100 * s / tot).toFixed(1).padStart(5)}%`;
console.log(`input ${audio.toFixed(1)} s; WASM wall ${wall.toFixed(2)} s (${(audio / wall).toFixed(1)}x)` +
  (n ? `; native wall ${n.wall.toFixed(2)} s (${(audio / n.wall).toFixed(1)}x)` : ''));
console.log(`${'section'.padEnd(38)}${'WASM'.padStart(16)}${n ? 'native'.padStart(18) + 'ratio'.padStart(8) : ''}`);
for (const [label, ids] of ROWS) {
  const a = sum(w, ids), b = n ? sum(n, ids) : 0;
  console.log(`${label.padEnd(38)}${fmt(a, wall)}${n ? '  ' + fmt(b, n.wall) + (b > 0 ? (a / b).toFixed(2).padStart(7) + 'x' : '') : ''}`);
}
const other = (v) => v.model - top(v);
console.log(`${'other model time'.padEnd(38)}${fmt(other(w), wall)}${n ? '  ' + fmt(Math.max(0, other(n)), n.wall) : ''}`);
console.log(`${'glue (JS copies, int16 in/out)'.padEnd(38)}${fmt(w.glue, wall)}`);
process.exit(0);
