// Checks for wasm/lib/audio.mjs (run by tests/wasm.sh; no arguments needed).
//   1. readWavMono48k passes a 16-bit 48 kHz mono WAV through as the exact
//      Int16 samples, whatever the chunk size;
//   2. the resampler is chunk-size invariant, has the documented length and
//      reproduces a 1 kHz sine (44.1 kHz -> 48 kHz) to better than 1e-3;
//   3. a stereo 24-bit WAV is downmixed to (L+R)/2.
// Exits 1 on the first failure.
import { readWavMono48k, Resampler, resampledLength, parseWavHeader } from '../wasm/lib/audio.mjs';

const fail = (m) => { console.error('FAIL: ' + m); process.exit(1); };

/** A RIFF/WAVE file as a Blob: integer PCM, interleaved frames from `frame(i, c)`. */
function wav(frames, channels, rate, bits, frame) {
  const bps = bits / 8, data = frames * channels * bps;
  const b = new DataView(new ArrayBuffer(44 + data));
  const tag = (o, s) => { for (let i = 0; i < 4; i++) b.setUint8(o + i, s.charCodeAt(i)); };
  tag(0, 'RIFF'); b.setUint32(4, 36 + data, true); tag(8, 'WAVE'); tag(12, 'fmt ');
  b.setUint32(16, 16, true); b.setUint16(20, 1, true); b.setUint16(22, channels, true);
  b.setUint32(24, rate, true); b.setUint32(28, rate * channels * bps, true);
  b.setUint16(32, channels * bps, true); b.setUint16(34, bits, true); tag(36, 'data'); b.setUint32(40, data, true);
  for (let i = 0, o = 44; i < frames; i++)
    for (let c = 0; c < channels; c++, o += bps) {
      const v = frame(i, c);
      if (bits === 16) b.setInt16(o, v, true);
      else { b.setUint8(o, v & 255); b.setUint8(o + 1, (v >> 8) & 255); b.setInt8(o + 2, v >> 16); }
    }
  return new Blob([b.buffer]);
}
const collect = async (it) => { const parts = []; for await (const p of it) parts.push(p); return parts; };
const cat = (parts, T) => { const n = parts.reduce((s, p) => s + p.length, 0); const r = new T(n); let o = 0; for (const p of parts) { r.set(p, o); o += p.length; } return r; };

// 1. pass-through
const N = 100000;
const s16 = (i) => ((i * 7919) % 65536) - 32768;
const f1 = wav(N, 1, 48000, 16, s16);
for (const chunk of [4800, 33333, 480000]) {
  const parts = await collect(readWavMono48k(f1, { chunk }));
  if (!parts.every((p) => p instanceof Int16Array)) fail('16-bit mono 48 kHz WAV is not passed through as Int16Array');
  const y = cat(parts, Int16Array);
  if (y.length !== N || !y.every((v, i) => v === s16(i))) fail(`pass-through differs (chunk ${chunk})`);
}
console.log('ok: 16-bit mono 48 kHz WAV is passed through exactly');

// 2. resampler
const fin = 44100, M = fin * 5;
const x = Float32Array.from({ length: M }, (_, i) => 0.5 * Math.sin(2 * Math.PI * 1000 * i / fin));
const rs = (cs) => { const r = new Resampler(fin, 48000); const p = []; for (let i = 0; i < M; i += cs) p.push(r.process(x.subarray(i, i + cs))); p.push(r.flush()); return cat(p, Float32Array); };
const a = rs(44100), b = rs(1234);
if (a.length !== resampledLength(M, fin)) fail(`resampled length ${a.length} != ${resampledLength(M, fin)}`);
if (a.length !== b.length || !a.every((v, i) => v === b[i])) fail('resampler output depends on chunk size');
let err = 0;
for (let n = 2000; n < a.length - 2000; n++) err = Math.max(err, Math.abs(a[n] - 0.5 * Math.sin(2 * Math.PI * 1000 * n / 48000)));
if (err > 1e-3) fail(`resampler error ${err}`);
console.log(`ok: resampler is chunk-invariant, length ceil(N*48000/rate), sine error ${err.toExponential(1)}`);

// 3. stereo 24-bit downmix at 48 kHz (no resampling): (L+R)/2
const f3 = wav(1000, 2, 48000, 24, (i, c) => (c ? -1 : 1) * i * 1000 + c * 4096);
const h = parseWavHeader(new Uint8Array(await f3.slice(0, 44).arrayBuffer()), f3.size);
if (!h || h.bits !== 24 || h.channels !== 2) fail('24-bit stereo header not parsed');
const y3 = cat(await collect(readWavMono48k(f3)), Float32Array);
if (y3.length !== 1000 || !y3.every((v, i) => Math.abs(v - (4096 / 8388608) / 2) < 1e-9)) fail('stereo downmix is not (L+R)/2');
console.log('ok: 24-bit stereo WAV is downmixed to (L+R)/2');
