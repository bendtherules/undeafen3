// undeafen3 browser demo (page side). Decodes audio with WebAudio, runs the
// engine in a module Web Worker (worker.mjs) and offers A/B playback and a
// 16-bit WAV download. No build step; serve the release directory statically.
import { encodeWav16, floatToInt16 } from '../lib/wav.mjs';
import { threadsSupported } from '../lib/undeafen3.mjs';

const $ = (id) => document.getElementById(id);
const ui = {
  weightsFile: $('weights-file'), weightsStatus: $('weights-status'),
  atten: $('atten'), threads: $('threads'), threadsNote: $('threads-note'), block: $('block'),
  audioFile: $('audio-file'), audioStatus: $('audio-status'),
  progress: $('progress'), bar: $('bar'), stats: $('stats'),
  result: $('step-result'), a: $('player-a'), b: $('player-b'),
  abToggle: $('ab-toggle'), download: $('download'),
};

const worker = new Worker(new URL('./worker.mjs', import.meta.url), { type: 'module' });
let weights = null;        // ArrayBuffer of the DFN3RT01 file
let engineKey = '';        // options the worker's engine was created with
let ready = null;          // Promise resolved when the worker engine is ready
let pending = new Map();   // id -> { resolve, reject, onProgress }
let nextId = 1;
let urls = [];             // object URLs to revoke on the next run

// ------------------------------------------------------------------ setup
const mt = threadsSupported();
if (mt) {
  ui.threads.value = '3';
  ui.threadsNote.textContent = 'cross-origin isolated: threads available';
} else {
  for (const o of ui.threads.options) if (o.value !== '1') o.disabled = true;
  ui.threads.value = '1';
  ui.threadsNote.textContent = 'threads need COOP/COEP headers (see README)';
}

function setStatus(el, text, kind = '') {
  el.textContent = text;
  el.className = 'status' + (kind ? ' ' + kind : '');
}

worker.onmessage = (ev) => {
  const m = ev.data;
  if (m.type === 'ready' || (m.type === 'error' && m.id === undefined)) {
    const r = ready;
    if (r && r.settle) r.settle(m);
    return;
  }
  const p = pending.get(m.id);
  if (!p) return;
  if (m.type === 'progress') p.onProgress(m);
  else if (m.type === 'done') { pending.delete(m.id); p.resolve(m); }
  else if (m.type === 'error') { pending.delete(m.id); p.reject(new Error(m.message)); }
};
worker.onerror = (ev) => {
  setStatus(ui.audioStatus, `Worker failed to start: ${ev.message || 'unknown error'}`, 'err');
};

/** Current engine options from the form. */
function options() {
  return {
    attenDb: Math.min(100, Math.max(0, Number(ui.atten.value) || 0)),
    threads: Number(ui.threads.value) || 1,
    block: Math.max(1, Math.min(512, Number(ui.block.value) | 0 || 64)),
  };
}

/** (Re)create the worker's engine if the weights or options changed. */
function ensureEngine() {
  const o = options();
  const key = JSON.stringify(o);
  if (ready && key === engineKey) return ready.promise;
  engineKey = key;
  let settle;
  const promise = new Promise((resolve, reject) => {
    settle = (m) => (m.type === 'ready' ? resolve(m) : reject(new Error(m.message)));
  });
  ready = { promise, settle };
  // Send a copy so the page keeps its weights for later re-initialisation.
  const w = weights.slice(0);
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
    const m = await ensureEngine();
    setStatus(ui.weightsStatus,
      `Loaded ${label}: ${(buf.byteLength / 1e6).toFixed(1)} MB, engine ready in ${m.loadMs.toFixed(0)} ms ` +
      `(${m.threads} thread${m.threads > 1 ? 's' : ''}).`, 'ok');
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
 * Decode any browser-supported file to 48 kHz mono Float32.
 * decodeAudioData on a 48 kHz context resamples; an OfflineAudioContext
 * with one output channel downmixes (speaker rules: stereo -> (L+R)/2).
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

function runEngine(samples, onProgress) {
  const id = nextId++;
  return new Promise((resolve, reject) => {
    pending.set(id, { resolve, reject, onProgress });
    worker.postMessage({ type: 'process', id, samples }, [samples.buffer]);
  });
}

function showStats(rows) {
  ui.stats.replaceChildren();
  for (const [k, v] of rows) {
    const dt = document.createElement('dt'); dt.textContent = k;
    const dd = document.createElement('dd'); dd.textContent = v;
    ui.stats.append(dt, dd);
  }
  ui.stats.hidden = false;
}

const fmtTime = (s) => (s >= 60 ? `${Math.floor(s / 60)} min ${(s % 60).toFixed(0)} s` : `${s.toFixed(1)} s`);

ui.audioFile.addEventListener('change', async () => {
  const f = ui.audioFile.files[0];
  if (!f || !weights) return;
  ui.audioFile.disabled = true;
  ui.result.hidden = true;
  ui.stats.hidden = true;
  for (const u of urls) URL.revokeObjectURL(u);
  urls = [];
  try {
    setStatus(ui.audioStatus, `Decoding ${f.name}…`);
    const t0 = performance.now();
    const mono = await decodeToMono48k(await f.arrayBuffer());
    const decodeMs = performance.now() - t0;
    const seconds = mono.length / 48000;
    // A: the exact 48 kHz mono signal the engine sees, for aligned A/B.
    const aUrl = URL.createObjectURL(new Blob([encodeWav16(floatToInt16(mono))], { type: 'audio/wav' }));
    urls.push(aUrl);
    const eng = await ensureEngine();
    ui.progress.hidden = false;
    ui.bar.style.width = '0%';
    const samples = new Float32Array(mono);  // copy: transferred to the worker
    const res = await runEngine(samples, (m) => {
      const frac = m.done / m.total;
      ui.bar.style.width = `${(100 * frac).toFixed(1)}%`;
      const x = (m.done / 48000) / (m.elapsedMs / 1000);
      setStatus(ui.audioStatus, `Processing… ${(100 * frac).toFixed(0)}% · ${x.toFixed(1)}× realtime`);
    });
    const x = seconds / (res.elapsedMs / 1000);
    setStatus(ui.audioStatus, `Done: ${f.name}`, 'ok');
    showStats([
      ['Duration', fmtTime(seconds)],
      ['Processing', `${(res.elapsedMs / 1000).toFixed(2)} s`],
      ['Speed', `${x.toFixed(1)}× realtime`],
      ['Decode + resample', `${(decodeMs / 1000).toFixed(2)} s (browser)`],
      ['Threads', String(eng.threads)],
      ['Output', `${res.output.length} samples, 48 kHz mono 16-bit`],
    ]);
    const bUrl = URL.createObjectURL(new Blob([encodeWav16(res.output)], { type: 'audio/wav' }));
    urls.push(bUrl);
    ui.a.src = aUrl;
    ui.b.src = bUrl;
    ui.download.href = bUrl;
    ui.download.download = f.name.replace(/\.[^.]+$/, '') + '-undeafen3.wav';
    ui.result.hidden = false;
  } catch (err) {
    setStatus(ui.audioStatus, `Failed: ${err.message}`, 'err');
  } finally {
    ui.progress.hidden = true;
    ui.audioFile.disabled = !weights;
    ui.audioFile.value = '';
  }
});

// Option changes apply on the next run: ensureEngine() compares them with the
// options the worker's engine was created with and re-creates it if needed.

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
