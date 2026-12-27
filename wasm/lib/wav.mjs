// Minimal WAV helpers for the undeafen3 demo (no dependencies; browser + Node).

/**
 * Encode mono 16-bit PCM samples as a RIFF/WAVE file.
 * @param {Int16Array} samples
 * @param {number} [rate=48000]
 * @returns {Uint8Array} complete .wav bytes (44-byte header + data)
 * Example: encodeWav16(new Int16Array(48000)).length === 96044
 */
export function encodeWav16(samples, rate = 48000) {
  const data = samples.length * 2;
  const buf = new ArrayBuffer(44 + data);
  const v = new DataView(buf);
  const tag = (o, s) => { for (let i = 0; i < 4; i++) v.setUint8(o + i, s.charCodeAt(i)); };
  tag(0, 'RIFF'); v.setUint32(4, 36 + data, true); tag(8, 'WAVE');
  tag(12, 'fmt '); v.setUint32(16, 16, true);
  v.setUint16(20, 1, true);          // PCM
  v.setUint16(22, 1, true);          // mono
  v.setUint32(24, rate, true);
  v.setUint32(28, rate * 2, true);   // byte rate
  v.setUint16(32, 2, true);          // block align
  v.setUint16(34, 16, true);         // bits per sample
  tag(36, 'data'); v.setUint32(40, data, true);
  // WAV is little-endian; copy sample by sample so big-endian hosts work too.
  for (let i = 0; i < samples.length; i++) v.setInt16(44 + 2 * i, samples[i], true);
  return new Uint8Array(buf);
}

/**
 * Just the 44-byte header of a mono 16-bit WAV with `n` samples, for building
 * a long WAV from chunks: new Blob([wavHeader16(n), ...int16Chunks]).
 * (Int16Array chunks are in the platform's byte order, little-endian in
 * every current browser.)
 * @param {number} n  number of samples
 * @param {number} [rate=48000]
 * @returns {Uint8Array}
 * Example: wavHeader16(48000).length === 44
 */
export function wavHeader16(n, rate = 48000) {
  const data = n * 2;
  const v = new DataView(new ArrayBuffer(44));
  const tag = (o, s) => { for (let i = 0; i < 4; i++) v.setUint8(o + i, s.charCodeAt(i)); };
  tag(0, 'RIFF'); v.setUint32(4, 36 + data, true); tag(8, 'WAVE');
  tag(12, 'fmt '); v.setUint32(16, 16, true);
  v.setUint16(20, 1, true); v.setUint16(22, 1, true);
  v.setUint32(24, rate, true); v.setUint32(28, rate * 2, true);
  v.setUint16(32, 2, true); v.setUint16(34, 16, true);
  tag(36, 'data'); v.setUint32(40, data, true);
  return new Uint8Array(v.buffer);
}

/**
 * WebAudio float samples in [-1, 1] to Int16 (round to nearest, saturating),
 * used to play back the original in the same format as the enhanced output.
 * Scales negatives by 32768 and positives by 32767, the inverse of Chrome's
 * 16-bit decoding, so a 16-bit source round-trips exactly there (other
 * browsers may be off by one LSB on loud samples, which is inaudible).
 * @param {Float32Array} x
 * @returns {Int16Array}
 * Example: floatToInt16(Float32Array.of(-1, 0.5, 1)) -> [-32768, 16384, 32767]
 */
export function floatToInt16(x) {
  const out = new Int16Array(x.length);
  for (let i = 0; i < x.length; i++) {
    const v = Math.round(x[i] * (x[i] < 0 ? 32768 : 32767));
    out[i] = v > 32767 ? 32767 : v < -32768 ? -32768 : v;
  }
  return out;
}
