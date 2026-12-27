// undeafen3 browser demo (page side). Streams audio files to an engine pool in
// a module Web Worker (worker.mjs), shows live speed, and offers A/B playback
// and 16-bit WAV downloads. No build step; serve the release directory
// statically (with COOP/COEP headers for threads, see serve.py).
//
// Memory stays bounded for long WAV files: they are read, downmixed and
// resampled 10 s at a time (lib/audio.mjs), at most one chunk per file is in
// the worker, and results are kept as Blob parts (which browsers may page to
// disk) rather than one big array. Other formats go through decodeAudioData,
// which needs the whole decoded file in memory.
import { floatToInt16, wavHeader16 } from '../lib/wav.mjs';
import { threadsSupported, relaxedSimdSupported, outputLength } from '../lib/undeafen3.mjs';
import { probeWav, readWavMono48k, resampledLength } from '../lib/audio.mjs';

const $ = (id) => document.getElementById(id);
const ui = {
  weightsFile: $('weights-file'), weightsStatus: $('weights-status'),
  atten: $('atten'), threads: $('threads'), threadsNote: $('threads-note'), block: $('block'),
  parallel: $('parallel'), simd: $('simd'), simdNote: $('simd-note'),
  audioFile: $('audio-file'), audioStatus: $('audio-status'), jobs: $('jobs'),
  result: $('step-result'), abName: $('ab-name'), a: $('player-a'), b: $('player-b'), abToggle: $('ab-toggle'),
};
const CHUNK = 480000;  // 10 s at 48 kHz: one worker message

const worker = new Worker(new URL('./worker.mjs', import.meta.url), { type: 'module' });
let weights = null;        // ArrayBuffer of the DFN3RT01 file
let engineKey = '';        // options the worker's pool was created with
let ready = null;          // { promise, settle } for the current init
const waiters = new Map(); // slot -> resolve(output) for the chunk in flight
let urls = [];             // object URLs to revoke on the next run

// ------------------------------------------------------------------ setup
const mt = threadsSupported();
if (mt) {
  ui.threads.value = '3';
  ui.threadsNote.textContent = 'cross-origin isolated: threads available';
} else {
  for (const o of ui.threads.options) if (o.value !== '1') o.disabled = true;
  for (const o of ui.parallel.options) if (o.value !== 'auto' && o.value !== '1') o.disabled = true;
  ui.threads.value = '1';
  ui.threadsNote.textContent = 'threads need COOP/COEP headers (see README)';
}
if (!relaxedSimdSupported()) {
  ui.simd.options[1].disabled = true;
  ui.simdNote.textContent = 'relaxed SIMD is not available in this browser';
}

function setStatus(el, text, kind = '') {
  el.textContent = text;
  el.className = 'status' + (kind ? ' ' + kind : '');
}

worker.onmessage = (ev) => {
  const m = ev.data;
  if (m.type === 'ready' || (m.type === 'error' && m.slot === undefined)) {
    if (ready) ready.settle(m);
    return;
  }
  const w = waiters.get(m.slot);
  if (!w) return;
  waiters.delete(m.slot);
  if (m.type === 'out') w.resolve(m.output);
  else w.reject(new Error(m.message));
};
worker.onerror = (ev) => {
  setStatus(ui.audioStatus, `Worker failed to start: ${ev.message || 'unknown error'}`, 'err');
};

/** Pool options for `nfiles` files from the form. */
function options(nfiles) {
  const cores = navigator.hardwareConcurrency || 4;
  let streams = ui.parallel.value === 'auto' ? Math.min(nfiles, Math.max(1, cores - 1), 8) : Number(ui.parallel.value);
  if (!mt) streams = 1;
  streams = Math.max(1, Math.min(streams, nfiles));
  return {
    streams,
    threads: streams > 1 ? 1 : Number(ui.threads.value) || 1,
    attenDb: Math.min(100, Math.max(0, Number(ui.atten.value) || 0)),
    block: Math.max(1, Math.min(512, Number(ui.block.value) | 0 || 64)),
    simd: ui.simd.value,
  };
}

/** (Re)create the worker's pool if the weights or options changed. */
function ensureEngine(o) {
  const key = JSON.stringify(o);
  if (ready && key === engineKey) return ready.promise;
  engineKey = key;
  let settle;
  const promise = new Promise((resolve, reject) => {
    settle = (m) => (m.type === 'ready' ? resolve(m) : reject(new Error(m.message)));
  });
  ready = { promise, settle };
  const w = weights.slice(0);  // the page keeps its copy for re-initialisation
  worker.postMessage({ type: 'init', weights: w, ...o }, [w]);
  promise.catch(() => { engineKey = ''; ready = null; });
  return promise;
}

async function setWeights(buf, label) {
  const magic = new TextDecoder().decode(new Uint8Array(buf, 0, Math.min(8, buf.byteLength)));
  if (magic !== 'DFN3RT01') {
    setStatus(ui.weightsStatus, `${label}: not a DFN3RT01 weight file.`, 'err');
    return;
  }
  weights = buf;
  engineKey = '';
  ready = null;
  setStatus(ui.weightsStatus, `Loading ${label} (${(buf.byteLength / 1e6).toFixed(1)} MB)…`);
  try {
    const m = await ensureEngine(options(1));
    setStatus(ui.weightsStatus,
      `Loaded ${label}: ${(buf.byteLength / 1e6).toFixed(1)} MB, engine ready in ${m.loadMs.toFixed(0)} ms ` +
      `(${m.threads} thread${m.threads > 1 ? 's' : ''}, ${m.simd} SIMD).`, 'ok');
    ui.audioFile.disabled = false;
  } catch (err) {
    weights = null;
    setStatus(ui.weightsStatus, `${label}: ${err.message}`, 'err');
  }
}

ui.weightsFile.addEventListener('change', async () => {
  const f = ui.weightsFile.files[0];
  if (f) await setWeights(await f.arrayBuffer(), f.name);
});

const qp = new URLSearchParams(location.search).get('weights');
if (qp) {
  setStatus(ui.weightsStatus, `Fetching ${qp}…`);
  fetch(qp).then((r) => {
    if (!r.ok) throw new Error(`HTTP ${r.status}`);
    return r.arrayBuffer();
  }).then((b) => setWeights(b, qp.split('/').pop() || 'weights'))
    .catch((err) => setStatus(ui.weightsStatus, `Could not fetch ${qp}: ${err.message} ` +
      '(the server must allow this origin via CORS)', 'err'));
}

// ------------------------------------------------------------------ audio
/**
 * Decode a non-WAV file to 48 kHz mono Float32 in one piece. decodeAudioData
 * on a 48 kHz context resamples; an OfflineAudioContext with one output
 * channel downmixes (speaker rules: stereo -> (L+R)/2).
 */
async function decodeToMono48k(arrayBuffer) {
  const probe = new OfflineAudioContext(1, 1, 48000);
  const decoded = await probe.decodeAudioData(arrayBuffer);
  if (decoded.numberOfChannels === 1 && decoded.sampleRate === 48000) return decoded.getChannelData(0);
  const len = Math.ceil(decoded.duration * 48000);
  const ctx = new OfflineAudioContext(1, len, 48000);
  const src = ctx.createBufferSource();
  src.buffer = decoded;
  src.connect(ctx.destination);
  src.start();
  const r = await ctx.startRendering();
  return r.getChannelData(0);
}

/**
 * A file as 48 kHz mono chunks: { total (samples), streamed, chunks (async
 * iterator of Int16Array | Float32Array, each <= 10 s, freshly allocated) }.
 */
async function openSource(file) {
  const h = await probeWav(file);
  if (h) {
    const frames = Math.floor(h.dataBytes / ((h.bits / 8) * h.channels));
    return { total: resampledLength(frames, h.rate), streamed: true, chunks: readWavMono48k(file, { chunk: CHUNK }) };
  }
  const mono = await decodeToMono48k(await file.arrayBuffer());
  async function* gen() {
    for (let i = 0; i < mono.length; i += CHUNK) yield mono.slice(i, i + CHUNK);
  }
  return { total: mono.length, streamed: false, chunks: gen() };
}

/** Int16 chunks collected as Blob parts, folded into a Blob every ~32 MB. */
class Int16Parts {
  constructor() { this.blobs = []; this.cur = []; this.curBytes = 0; this.n = 0; }
  add(x) {
    this.cur.push(x);
    this.n += x.length;
    this.curBytes += x.byteLength;
    if (this.curBytes > 32 << 20) { this.blobs.push(new Blob(this.cur)); this.cur = []; this.curBytes = 0; }
  }
  /** A 48 kHz mono 16-bit WAV of everything added. */
  wav() { return new Blob([wavHeader16(this.n), ...this.blobs, ...this.cur], { type: 'audio/wav' }); }
}

/** Send one message for `slot` and resolve with the worker's output for it. */
function request(slot, msg, transfer = []) {
  return new Promise((resolve, reject) => {
    waiters.set(slot, { resolve, reject });
    worker.postMessage({ slot, ...msg }, transfer);
  });
}

const fmtTime = (s) => (s >= 3600 ? `${Math.floor(s / 3600)} h ${Math.floor((s % 3600) / 60)} min`
  : s >= 60 ? `${Math.floor(s / 60)} min ${(s % 60).toFixed(0)} s` : `${s.toFixed(1)} s`);

/** One row in the jobs list. */
function jobRow(file) {
  const li = document.createElement('li');
  li.innerHTML = '<div class="job-head"><span class="job-name"></span><span class="job-info"></span></div>' +
    '<div class="progress"><div></div></div><div class="job-actions"></div>';
  li.querySelector('.job-name').textContent = file.name;
  ui.jobs.append(li);
  return {
    info: (t) => { li.querySelector('.job-info').textContent = t; },
    bar: (f) => { li.querySelector('.progress div').style.width = `${(100 * f).toFixed(1)}%`; },
    actions: li.querySelector('.job-actions'),
    li,
  };
}

/**
 * Process one file on pool slot `slot`, streaming it chunk by chunk (the next
 * chunk is read while the current one is processed). `stats` accumulates the
 * audio seconds done over all files for the aggregate speed.
 */
async function runJob(file, slot, row, stats) {
  row.info('reading…');
  const src = await openSource(file);
  const it = src.chunks[Symbol.asyncIterator]();
  const A = new Int16Parts(), B = new Int16Parts();
  const t0 = performance.now();
  let fed = 0;
  worker.postMessage({ type: 'start', slot });  // no reply; messages stay in order
  let next = it.next();
  for (;;) {
    const { value, done } = await next;
    if (done) break;
    next = it.next();  // read ahead while this chunk is processed
    A.add(value instanceof Int16Array ? value.slice() : floatToInt16(value));
    const n = value.length;  // the buffer is transferred to the worker below
    fed += n;
    const out = await request(slot, { type: 'chunk', samples: value }, [value.buffer]);
    B.add(out);
    stats.done += n;
    const secs = (performance.now() - t0) / 1000;
    row.bar(src.total ? Math.min(1, fed / src.total) : 0);
    row.info(`${fmtTime(fed / 48000)} · ${(fed / 48000 / secs).toFixed(1)}× realtime`);
    stats.update();
  }
  B.add(await request(slot, { type: 'end' }));
  const secs = (performance.now() - t0) / 1000;
  if (B.n !== outputLength(fed)) throw new Error(`internal: output length ${B.n} != ${outputLength(fed)}`);
  row.bar(1);
  row.info(`${fmtTime(fed / 48000)} in ${secs.toFixed(1)} s · ${(fed / 48000 / secs).toFixed(1)}× realtime` +
    (src.streamed ? '' : ' (decoded in one piece)'));
  const aUrl = URL.createObjectURL(A.wav());
  const bUrl = URL.createObjectURL(B.wav());
  urls.push(aUrl, bUrl);
  const dl = document.createElement('a');
  dl.className = 'button';
  dl.href = bUrl;
  dl.download = file.name.replace(/\.[^.]+$/, '') + '-undeafen3.wav';
  dl.textContent = 'Download WAV';
  const ab = document.createElement('button');
  ab.type = 'button';
  ab.textContent = 'Listen A/B';
  ab.addEventListener('click', () => showAB(file.name, aUrl, bUrl));
  row.actions.append(ab, dl);
  return { aUrl, bUrl };
}

function showAB(name, aUrl, bUrl) {
  ui.a.src = aUrl;
  ui.b.src = bUrl;
  ui.abName.textContent = name;
  ui.result.hidden = false;
}

ui.audioFile.addEventListener('change', async () => {
  const files = [...ui.audioFile.files];
  if (!files.length || !weights) return;
  ui.audioFile.disabled = true;
  ui.jobs.replaceChildren();
  ui.result.hidden = true;
  for (const u of urls) URL.revokeObjectURL(u);
  urls = [];
  try {
    const o = options(files.length);
    setStatus(ui.audioStatus, 'Starting engine…');
    const eng = await ensureEngine(o);
    const t0 = performance.now();
    const stats = {
      done: 0,
      update() {
        const secs = (performance.now() - t0) / 1000;
        setStatus(ui.audioStatus, `${files.length > 1 ? `${eng.streams} files at once · ` : ''}` +
          `${eng.threads} thread${eng.threads > 1 ? 's' : ''} per file · ${eng.simd} SIMD · ` +
          `${(this.done / 48000 / secs).toFixed(1)}× realtime overall`);
      },
    };
    const rows = files.map(jobRow);
    let nextFile = 0;
    let first = null;
    // One lane per pool slot, each taking the next file when it finishes.
    const lane = async (slot) => {
      while (nextFile < files.length) {
        const i = nextFile++;
        try {
          const r = await runJob(files[i], slot, rows[i], stats);
          if (!first) { first = r; showAB(files[i].name, r.aUrl, r.bUrl); }
        } catch (err) {
          rows[i].info(`failed: ${err.message}`);
        }
      }
    };
    await Promise.all(Array.from({ length: eng.streams }, (_, s) => lane(s)));
    const secs = (performance.now() - t0) / 1000;
    setStatus(ui.audioStatus, `Done: ${files.length} file${files.length > 1 ? 's' : ''}, ` +
      `${fmtTime(stats.done / 48000)} of audio in ${secs.toFixed(1)} s ` +
      `(${(stats.done / 48000 / secs).toFixed(1)}× realtime overall).`, 'ok');
  } catch (err) {
    setStatus(ui.audioStatus, `Failed: ${err.message}`, 'err');
  } finally {
    ui.audioFile.disabled = !weights;
    ui.audioFile.value = '';
  }
});

// ------------------------------------------------------------------ A/B
ui.abToggle.addEventListener('click', () => {
  const { a, b } = ui;
  const from = !a.paused ? a : !b.paused ? b : null;
  const to = from === a ? b : a;
  const t = from ? from.currentTime : (a.currentTime || 0);
  if (from) from.pause();
  to.currentTime = Math.min(t, to.duration || t);
  to.play();
  ui.abToggle.textContent = `Now playing ${to === a ? 'A (original)' : 'B (enhanced)'} · click to switch`;
});
for (const [el, other] of [[ui.a, ui.b], [ui.b, ui.a]]) el.addEventListener('play', () => other.pause());
