// Browser benchmark page script (wasm/bench/browser.html), driven by
// wasm/bench/chromium.mjs or opened by hand from wasm/bench/server.mjs.
//
// Query parameters:
//   in=NAME     input .s16 under /data/ (48 kHz mono s16le, headerless)
//   w=NAME      DFN3RT01 weight file under /data/
//   cfg=LIST    comma-separated runs, each one of
//                 u3:T:N      undeafen3, T engine threads, N files at once
//                 libdf:N[:L] baseline libDF build, N workers, L s lead-in (2)
//   reps=R      repeats per run (median reported; default 3)
//   dist=PATH   undeafen3 build directory under / (default dist)
//   lib=PATH    undeafen3 JS API under / (default lib/undeafen3.mjs)
// Results go to window.__bench (array) and the page; window.__benchDone = true.
const q = new URLSearchParams(location.search);
const IN = q.get('in') ?? 'main.s16';
const W = q.get('w') ?? 'w.bin';
const CFG = (q.get('cfg') ?? 'u3:1:1,u3:3:1').split(',');
const REPS = +(q.get('reps') ?? 3);
const DIST = new URL(`/${q.get('dist') ?? 'dist'}/`, location.href);
const LIB = new URL(`/${q.get('lib') ?? 'lib/undeafen3.mjs'}`, location.href).href;
const out = document.getElementById('out');
const log = (s) => { out.textContent += s + '\n'; console.log(s); };

window.__bench = [];
const fetchBuf = async (u) => { const r = await fetch(u); if (!r.ok) throw new Error(`${u}: ${r.status}`); return r.arrayBuffer(); };

/** Start a worker and send it an init message; resolves on 'ready'. */
function startWorker(init) {
  const w = new Worker(new URL('./browser-worker.mjs', import.meta.url), { type: 'module' });
  return new Promise((res, rej) => {
    w.onmessage = (e) => (e.data.type === 'ready' ? res({ w, info: e.data }) : rej(new Error(e.data.message)));
    w.onerror = (e) => rej(new Error(e.message));
    w.postMessage(init);
  });
}
/** Send 'go' to a worker; resolves with its 'done' message. */
function go(w, msg = {}, transfer = []) {
  return new Promise((res, rej) => {
    w.onmessage = (e) => (e.data.type === 'done' ? res(e.data) : rej(new Error(e.data.message)));
    w.postMessage({ go: true, ...msg }, transfer);
  });
}
const median = (a) => [...a].sort((x, y) => x - y)[a.length >> 1];
const hex = async (buf) => [...new Uint8Array(await crypto.subtle.digest('SHA-256', buf))]
  .map((b) => b.toString(16).padStart(2, '0')).join('');

async function main() {
  log(`crossOriginIsolated=${crossOriginIsolated} hardwareConcurrency=${navigator.hardwareConcurrency} ua=${navigator.userAgent}`);
  const [inBuf, wBuf] = await Promise.all([fetchBuf(`/data/${IN}`), fetchBuf(`/data/${W}`)]);
  const n = inBuf.byteLength >> 1;
  const audio = n / 48000;
  const pcm = new SharedArrayBuffer(n * 2);
  new Uint8Array(pcm).set(new Uint8Array(inBuf));
  const weights = new Uint8Array(wBuf);
  const mods = {};
  const mod = async (url) => (mods[url] ??= await WebAssembly.compileStreaming(fetch(url)));
  log(`input ${IN}: ${audio.toFixed(1)} s`);

  for (const spec of CFG) {
    const [kind, a, b] = spec.split(':');
    const xs = [];
    let sha = '', threads = 0, extra = '';
    for (let r = 0; r < REPS; r++) {
      if (kind === 'u3') {
        const T = +a, N = +(b ?? 1);
        const name = T > 1 ? 'undeafen3-mt' : 'undeafen3';
        const module = await mod(new URL(`${name}.wasm`, DIST).href);
        const init = { kind: 'u3', module, moduleUrl: new URL(`${name}.mjs`, DIST).href,
          libUrl: LIB, weights, threads: T, chunk: 480000, pcm };
        const ws = await Promise.all(Array.from({ length: N }, () => startWorker(init)));
        threads = ws[0].info.threads;
        const t0 = performance.now();
        const res = await Promise.all(ws.map(({ w }) => go(w)));
        const wall = (performance.now() - t0) / 1000;
        ws.forEach(({ w }) => w.terminate());
        if (!res.every((x) => x.sha === res[0].sha)) throw new Error(`${spec}: outputs differ`);
        sha = res[0].sha;
        xs.push(audio * N / wall);
        extra = `per_file_median=${median(res.map((x) => audio / (x.ms / 1000))).toFixed(1)}`;
      } else if (kind === 'libdf') {
        const N = +a, lead = Math.round(+(b ?? 2) * 48000);
        const module = await mod('/libdf/df_bg.wasm');
        const ws = await Promise.all(Array.from({ length: N }, () =>
          startWorker({ kind: 'libdf', module, glueUrl: new URL('/libdf/df.js', location.href).href, atten: 100 })));
        // Same chunk plan as wasm/bench/libdf.mjs (one chunk per worker).
        const total = Math.floor(n / 480) * 480;
        const per = Math.ceil(total / N / 480) * 480;
        const x = new Int16Array(pcm);
        const y = new Float32Array(total);
        const t0 = performance.now();
        await Promise.all(ws.map(({ w }, i) => {
          const start = i * per, end = Math.min(start + per, total), ld = i === 0 ? 0 : Math.min(lead, start);
          const s = new Float32Array(end - start + ld);
          for (let k = 0; k < s.length; k++) s[k] = x[start - ld + k] / 32767;
          return go(w, { pcm: s.buffer }, [s.buffer]).then((d) => y.set(new Float32Array(d.buf).subarray(ld, ld + end - start), start));
        }));
        const wall = (performance.now() - t0) / 1000;
        ws.forEach(({ w }) => w.terminate());
        const o = new Int16Array(Math.max(n - 1440, 0));
        for (let k = 0; k < o.length && k + 1440 < total; k++) o[k] = Math.min(32767, Math.max(-32768, Math.trunc(y[k + 1440] * 32767)));
        sha = await hex(o);
        xs.push(audio / wall);
        extra = `lead_in=${lead / 48000}s`;
      }
    }
    const rec = { spec, x_median: +median(xs).toFixed(1), xs: xs.map((v) => +v.toFixed(1)), threads, sha, extra };
    window.__bench.push(rec);
    log(`${spec.padEnd(12)} x=${rec.x_median} (${rec.xs.join(', ')}) ${extra} sha=${sha.slice(0, 12)}`);
  }
}

main().catch((e) => log('ERROR ' + (e?.stack ?? e))).finally(() => { window.__benchDone = true; });
