// Web Worker for the browser benchmark (wasm/bench/browser.html).
//
// in : { kind: 'u3', module, moduleUrl, libUrl, weights, threads, chunk, pcm }
//      { kind: 'libdf', module, glueUrl, atten }
//      then { go: true, pcm? } to start (timing starts at 'go').
// out: { type: 'ready', threads? }, then
//      { type: 'done', ms, sha }            (u3: sha256 of the Int16 output)
//      { type: 'done', ms, buf }            (libdf: Float32 output, transferred)
//      { type: 'error', message }
let job = null;

self.onmessage = async (ev) => {
  const m = ev.data;
  try {
    if (!m.go) { job = await init(m); return; }
    await job(m);
  } catch (err) {
    self.postMessage({ type: 'error', message: String(err?.stack ?? err) });
  }
};

/** Prepare one job and return its run function; posts 'ready'. */
async function init(m) {
  if (m.kind === 'u3') {
    const { createUndeafen3 } = await import(m.libUrl);
    const instantiateWasm = (imports, done) => {
      WebAssembly.instantiate(m.module, imports).then((inst) => done(inst, m.module));
      return {};
    };
    const e = await createUndeafen3({ weights: m.weights, threads: m.threads, moduleUrl: m.moduleUrl,
      moduleArgs: { instantiateWasm, mainScriptUrlOrBlob: m.moduleUrl } });
    self.postMessage({ type: 'ready', threads: e.threads });
    return async () => {
      const x = new Int16Array(m.pcm);
      const t0 = performance.now();
      const parts = [];
      e.reset();
      for (let i = 0; i < x.length; i += m.chunk) parts.push(e.push(x.subarray(i, i + m.chunk)));
      parts.push(e.flush());
      const ms = performance.now() - t0;
      const n = parts.reduce((s, p) => s + p.length, 0);
      const out = new Int16Array(n);
      let w = 0;
      for (const p of parts) { out.set(p, w); w += p.length; }
      const sha = [...new Uint8Array(await crypto.subtle.digest('SHA-256', out))]
        .map((b) => b.toString(16).padStart(2, '0')).join('');
      self.postMessage({ type: 'done', ms, sha, n });
    };
  }
  const glue = await import(m.glueUrl);
  glue.initSync({ module: m.module });
  self.postMessage({ type: 'ready' });
  return async ({ pcm }) => {
    const t0 = performance.now();
    const h = glue.df_create_default(m.atten);
    const input = new Float32Array(pcm);
    const frames = Math.floor(input.length / 480);
    const out = new Float32Array(frames * 480);
    for (let f = 0; f < frames; f++) {
      const s = f * 480;
      out.set(glue.df_process_frame(h, input.subarray(s, s + 480)).subarray(0, 480), s);
    }
    glue.df_free(h);
    self.postMessage({ type: 'done', ms: performance.now() - t0, buf: out.buffer }, [out.buffer]);
  };
}
