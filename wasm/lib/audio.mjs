// Streaming audio input helpers for undeafen3 (no dependencies; browsers and
// Node.js 18+). They let the demo feed long files to the engine in chunks
// with bounded memory instead of decoding the whole file at once.
//
//   for await (const x of readWavMono48k(file)) engine.push(x);
//
// readWavMono48k reads a RIFF/WAVE Blob/File slice by slice: 16-bit mono
// 48 kHz files are passed through as Int16Array (exactly what the CLI reads
// from s16le, so the output matches the CLI), anything else (8/16/24/32-bit
// integer or 32/64-bit float PCM, any channel count and sample rate) is
// downmixed to mono ((L+R+...)/n) and resampled to 48 kHz as Float32Array.

/**
 * Parse a RIFF/WAVE header from the first bytes of a file.
 * @param {Uint8Array} b  at least the bytes up to the start of the data chunk
 * @param {number} fileSize  total file size (for streamed WAVs whose data
 *   size field is 0 or 0xFFFFFFFF)
 * @returns {{format: 'int'|'float', bits: number, channels: number, rate: number,
 *   dataOffset: number, dataBytes: number} | null}  null if not a supported WAV
 * Example: parseWavHeader(bytes, f.size) -> { format: 'int', bits: 16, channels: 2,
 *   rate: 44100, dataOffset: 44, dataBytes: 10584000 }
 */
export function parseWavHeader(b, fileSize) {
  const v = new DataView(b.buffer, b.byteOffset, b.byteLength);
  const tag = (o) => String.fromCharCode(b[o], b[o + 1], b[o + 2], b[o + 3]);
  if (b.length < 12 || tag(0) !== 'RIFF' || tag(8) !== 'WAVE') return null;
  let fmt = null;
  for (let o = 12; o + 8 <= b.length;) {
    const id = tag(o), size = v.getUint32(o + 4, true);
    const body = o + 8;
    if (id === 'fmt ' && body + 16 <= b.length) {
      let code = v.getUint16(body, true);
      const channels = v.getUint16(body + 2, true);
      const rate = v.getUint32(body + 4, true);
      const bits = v.getUint16(body + 14, true);
      // WAVE_FORMAT_EXTENSIBLE: the real format code starts the SubFormat GUID.
      if (code === 0xfffe && size >= 40 && body + 26 <= b.length) code = v.getUint16(body + 24, true);
      if (code === 1 && [8, 16, 24, 32].includes(bits)) fmt = { format: 'int', bits, channels, rate };
      else if (code === 3 && (bits === 32 || bits === 64)) fmt = { format: 'float', bits, channels, rate };
      else return null;
      if (!channels || !rate) return null;
    } else if (id === 'data') {
      if (!fmt) return null;
      const avail = Math.max(0, fileSize - body);
      const dataBytes = size === 0 || size === 0xffffffff || size > avail ? avail : size;
      return { ...fmt, dataOffset: body, dataBytes };
    }
    o = body + size + (size & 1);  // chunks are word aligned
  }
  return null;
}

/**
 * Interleaved PCM bytes -> mono Float32 (mean of the channels), full scale
 * 1.0 = 2^(bits-1) for integer formats (8-bit is unsigned, offset 128).
 */
function toMonoFloat(bytes, h) {
  const v = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const bps = h.bits / 8, ch = h.channels, frames = Math.floor(bytes.byteLength / (bps * ch));
  const out = new Float32Array(frames);
  const read = h.format === 'float'
    ? (h.bits === 32 ? (o) => v.getFloat32(o, true) : (o) => v.getFloat64(o, true))
    : h.bits === 16 ? (o) => v.getInt16(o, true) / 32768
      : h.bits === 24 ? (o) => ((v.getUint8(o) | (v.getUint8(o + 1) << 8) | (v.getInt8(o + 2) << 16)) / 8388608)
        : h.bits === 32 ? (o) => v.getInt32(o, true) / 2147483648
          : (o) => (v.getUint8(o) - 128) / 128;
  for (let i = 0, o = 0; i < frames; i++) {
    let s = 0;
    for (let c = 0; c < ch; c++, o += bps) s += read(o);
    out[i] = s / ch;
  }
  return out;
}

/**
 * Stream a WAV Blob/File as 48 kHz mono chunks (see the module comment).
 * @param {Blob} file
 * @param {object} [o]
 * @param {number} [o.chunk=480000]  approximate output samples per chunk (10 s)
 * @yields {Int16Array|Float32Array}
 * @throws if the file is not a supported WAV (check with probeWav first)
 */
export async function* readWavMono48k(file, { chunk = 480000 } = {}) {
  const h = await probeWav(file);
  if (!h) throw new Error('not a supported WAV file');
  const frameBytes = (h.bits / 8) * h.channels;
  const passthrough = h.format === 'int' && h.bits === 16 && h.channels === 1 && h.rate === 48000;
  const rs = !passthrough && h.rate !== 48000 ? new Resampler(h.rate, 48000) : null;
  const inFrames = Math.max(1, Math.round(chunk * h.rate / 48000));
  const end = h.dataOffset + h.dataBytes - (h.dataBytes % frameBytes);
  for (let off = h.dataOffset; off < end;) {
    const next = Math.min(end, off + inFrames * frameBytes);
    const bytes = new Uint8Array(await file.slice(off, next).arrayBuffer());
    off = next;
    if (passthrough) {
      // Copy into an aligned buffer (the slice offset is aligned anyway).
      const x = new Int16Array(bytes.byteLength >> 1);
      new Uint8Array(x.buffer).set(bytes);
      yield x;
    } else {
      const mono = toMonoFloat(bytes, h);
      const y = rs ? rs.process(mono) : mono;
      if (y.length) yield y;
    }
  }
  if (rs) {
    const tail = rs.flush();
    if (tail.length) yield tail;
  }
}

/**
 * Header of a WAV Blob/File, or null if it is not a supported WAV.
 * Reads at most the first 1 MiB.
 * @param {Blob} file
 */
export async function probeWav(file) {
  const head = new Uint8Array(await file.slice(0, Math.min(file.size, 1 << 20)).arrayBuffer());
  return parseWavHeader(head, file.size);
}

/** Number of 48 kHz output samples for `n` input samples at `rate` (as Resampler emits). */
export function resampledLength(n, rate) {
  if (rate === 48000) return n;
  const g = gcd(48000, rate);
  const L = 48000 / g, M = rate / g;
  return Math.ceil((n * L) / M);
}

function gcd(a, b) { while (b) [a, b] = [b, a % b]; return a; }

/**
 * Streaming polyphase windowed-sinc resampler (Kaiser, beta 8, 16 zero
 * crossings per side at the narrower of the two bandwidths, cutoff at 95%
 * of the lower Nyquist). Output sample n is the input interpolated at time
 * n * inRate / outRate, so it adds no delay; feed chunks with process() and
 * call flush() once at the end. Total output = ceil(Nin * outRate / inRate).
 * Example: const r = new Resampler(44100, 48000); y = [...r.process(a), ...r.flush()]
 */
export class Resampler {
  constructor(inRate, outRate) {
    const g = gcd(outRate, inRate);
    this.L = outRate / g;  // output phases per input step
    this.M = inRate / g;   // input samples per L outputs
    const ratio = Math.min(1, outRate / inRate);  // < 1 when downsampling
    const cutoff = 0.95 * ratio;                    // fraction of input Nyquist
    this.H = Math.ceil(16 / ratio);                 // taps per side (input samples)
    const H = this.H, L = this.L;
    // h[p][k], k = 0..2H-1, tap for input sample i - H + 1 + k at phase p/L.
    this.h = new Float32Array(L * 2 * H);
    const i0 = (x) => { let s = 1, t = 1; for (let k = 1; k < 30; k++) { t *= (x / 2 / k) ** 2; s += t; } return s; };
    const beta = 8, norm = i0(beta);
    for (let p = 0; p < L; p++) {
      let sum = 0;
      for (let k = 0; k < 2 * H; k++) {
        const t = (k - H + 1) - p / L;  // distance from the output instant, in input samples
        const x = t * cutoff;
        const sinc = x === 0 ? 1 : Math.sin(Math.PI * x) / (Math.PI * x);
        const w = Math.abs(t) >= H ? 0 : i0(beta * Math.sqrt(1 - (t / H) ** 2)) / norm;
        const c = cutoff * sinc * w;
        this.h[p * 2 * H + k] = c;
        sum += c;
      }
      // Unity DC gain per phase.
      for (let k = 0; k < 2 * H; k++) this.h[p * 2 * H + k] /= sum;
    }
    // History: H - 1 zeros before the first sample.
    this.buf = new Float32Array(H - 1);
    this.base = -(H - 1);  // input index of buf[0]
    this.n = 0;            // next output index
    this.nin = 0;          // input samples seen
  }

  /** Emit every output whose taps are covered by the input received so far. */
  _run(final) {
    const { L, M, H, h } = this;
    const have = this.base + this.buf.length;  // input index one past the last sample
    const total = final ? Math.ceil((this.nin * L) / M) : Infinity;
    const out = [];
    for (;;) {
      if (this.n >= total) break;
      const num = this.n * M;
      const i = Math.floor(num / L), p = num - i * L;
      if (!final && i + H >= have) break;  // needs x[i - H + 1 .. i + H]
      let s = 0;
      const row = p * 2 * H;
      for (let k = 0; k < 2 * H; k++) {
        const j = i - H + 1 + k - this.base;
        if (j >= 0 && j < this.buf.length) s += this.buf[j] * h[row + k];
      }
      out.push(s);
      this.n++;
    }
    // Drop history no longer needed (keep from the next output's first tap).
    const keepFrom = Math.floor((this.n * M) / L) - H + 1;
    const drop = Math.max(0, Math.min(this.buf.length, keepFrom - this.base));
    if (drop) { this.buf = this.buf.slice(drop); this.base += drop; }
    return Float32Array.from(out);
  }

  /** Feed input samples; returns the output samples now available. */
  process(x) {
    const b = new Float32Array(this.buf.length + x.length);
    b.set(this.buf);
    b.set(x, this.buf.length);
    this.buf = b;
    this.nin += x.length;
    return this._run(false);
  }

  /** End of input: returns the remaining output (input padded with zeros). */
  flush() {
    return this._run(true);
  }
}
