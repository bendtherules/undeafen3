#!/usr/bin/env node
// Compare two headerless s16le files (parity checks for the WASM build).
//
//   node wasm/node/compare.mjs A.s16 B.s16 [--min-corr 0.99999] [--identical]
//
// Prints lengths, identical-sample count, max |A-B|, Pearson correlation and
// SNR of A against A-B. Exits 1 if the lengths differ, if the correlation is
// below --min-corr, or (with --identical) if any sample differs.
// Example output:
//   len 1438560 1438560 identical=false same=1438306 maxabs=1 corr=0.999999987 snr_db=76.0
import { readFile } from 'node:fs/promises';

const args = process.argv.slice(2);
let minCorr = 0.99999;
let needIdentical = false;
const files = [];
for (let i = 0; i < args.length; i++) {
  if (args[i] === '--min-corr') minCorr = +args[++i];
  else if (args[i] === '--identical') needIdentical = true;
  else files.push(args[i]);
}
if (files.length !== 2) {
  console.error('usage: compare.mjs A.s16 B.s16 [--min-corr X] [--identical]');
  process.exit(2);
}
const load = async (p) => {
  const b = await readFile(p);
  const x = new Int16Array(b.length >> 1);
  new Uint8Array(x.buffer).set(b.subarray(0, x.length * 2));
  return x;
};
const [a, b] = await Promise.all(files.map(load));
const n = Math.min(a.length, b.length);
let same = 0, maxabs = 0, sa = 0, sb = 0, saa = 0, sbb = 0, sab = 0, sdd = 0;
for (let i = 0; i < n; i++) {
  const x = a[i], y = b[i], d = x - y;
  if (d === 0) same++;
  if (Math.abs(d) > maxabs) maxabs = Math.abs(d);
  sa += x; sb += y; saa += x * x; sbb += y * y; sab += x * y; sdd += d * d;
}
const cov = sab / n - (sa / n) * (sb / n);
const va = saa / n - (sa / n) ** 2, vb = sbb / n - (sb / n) ** 2;
// Two silent inputs correlate perfectly when identical.
const corr = va > 0 && vb > 0 ? cov / Math.sqrt(va * vb) : (same === n ? 1 : 0);
const snr = 10 * Math.log10(saa / Math.max(sdd, 1e-30));
const identical = a.length === b.length && same === n;
console.log(`len ${a.length} ${b.length} identical=${identical} same=${same} maxabs=${maxabs} ` +
  `corr=${corr.toFixed(9)} snr_db=${sdd === 0 ? 'inf' : snr.toFixed(1)}`);
const ok = a.length === b.length && corr >= minCorr && (!needIdentical || identical);
process.exit(ok ? 0 : 1);
