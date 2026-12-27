#!/usr/bin/env node
// Drive the browser demo (wasm/demo/) in headless Chromium: load weights,
// pick options, select audio files, wait for the results and print, per file,
// the SHA-256 of the enhanced 16-bit samples (WAV header excluded) and the
// speed shown by the page. Samples the RSS of the whole Chromium process tree
// while it runs (Linux /proc) to check that long files stay bounded.
//
//   node wasm/bench/demo-check.mjs URL FILE... [--threads T] [--parallel N|auto]
//        [--simd standard|relaxed] [--save DIR] [--timeout-s 3600]
//
// URL: the demo page with ?weights=..., served by wasm/bench/server.mjs.
// --save DIR writes each enhanced output as DIR/<name>.s16 (headerless).
import { readFileSync, writeFileSync, readdirSync } from 'node:fs';
import path from 'node:path';
import { launch } from './cdp.mjs';

const args = process.argv.slice(2);
const opt = { threads: '3', parallel: 'auto', simd: 'standard', save: '', timeoutS: 3600 };
const pos = [];
for (let i = 0; i < args.length; i++) {
  const a = args[i];
  if (a === '--threads') opt.threads = args[++i];
  else if (a === '--parallel') opt.parallel = args[++i];
  else if (a === '--simd') opt.simd = args[++i];
  else if (a === '--save') opt.save = args[++i];
  else if (a === '--timeout-s') opt.timeoutS = +args[++i];
  else pos.push(a);
}
const [url, ...files] = pos;
if (!url || !files.length) { console.error('usage: demo-check.mjs URL FILE... [options]'); process.exit(2); }

/** Total RSS (MB) of a process and all its descendants (Linux). */
function treeRss(root) {
  const kids = new Map();
  for (const p of readdirSync('/proc').filter((d) => /^\d+$/.test(d))) {
    try {
      const st = readFileSync(`/proc/${p}/stat`, 'utf8');
      const ppid = +st.slice(st.lastIndexOf(')') + 2).split(' ')[1];
      if (!kids.has(ppid)) kids.set(ppid, []);
      kids.get(ppid).push(+p);
    } catch { /* exited */ }
  }
  let kb = 0;
  const stack = [root];
  while (stack.length) {
    const p = stack.pop();
    try { kb += +(readFileSync(`/proc/${p}/status`, 'utf8').match(/VmRSS:\s+(\d+)/)?.[1] ?? 0); } catch { /* exited */ }
    stack.push(...(kids.get(p) ?? []));
  }
  return kb / 1024;
}

const b = await launch();
try {
  await b.goto(url);
  await b.until(`/ok|err/.test(document.getElementById('weights-status').className)`, 60000);
  console.log('weights:', await b.ev(`document.getElementById('weights-status').textContent`));
  console.log('crossOriginIsolated:', await b.ev('crossOriginIsolated'));
  const set = (id, v) => b.ev(`(() => { const e = document.getElementById('${id}'); e.value = '${v}'; e.dispatchEvent(new Event('change')); return e.value; })()`);
  console.log('threads', await set('threads', opt.threads), 'parallel', await set('parallel', opt.parallel), 'simd', await set('simd', opt.simd));
  const doc = await b.send('DOM.getDocument');
  const q = await b.send('DOM.querySelector', { nodeId: doc.result.root.nodeId, selector: '#audio-file' });
  const base = treeRss(b.pid);
  let peak = base;
  const timer = setInterval(() => { peak = Math.max(peak, treeRss(b.pid)); }, 500);
  const t0 = Date.now();
  await b.send('DOM.setFileInputFiles', { nodeId: q.result.nodeId, files: files.map((f) => path.resolve(f)) });
  await b.until(`/ok|err/.test(document.getElementById('audio-status').className) && !document.getElementById('audio-file').disabled`, opt.timeoutS * 1000);
  clearInterval(timer);
  console.log('status:', await b.ev(`document.getElementById('audio-status').textContent`));
  console.log(`wall ${((Date.now() - t0) / 1000).toFixed(1)} s, Chromium RSS before ${base.toFixed(0)} MB, peak ${peak.toFixed(0)} MB`);
  const rows = await b.ev(`[...document.querySelectorAll('#jobs li')].map((li) => ({
    name: li.querySelector('.job-name').textContent, info: li.querySelector('.job-info').textContent,
    href: li.querySelector('a.button')?.href ?? null }))`);
  for (const r of rows) {
    if (!r.href) { console.log(`${r.name}: ${r.info} (no output)`); continue; }
    const res = await b.ev(`(async () => {
      const buf = await (await fetch(${JSON.stringify(r.href)})).arrayBuffer();
      const pcm = new Uint8Array(buf, 44);
      const h = [...new Uint8Array(await crypto.subtle.digest('SHA-256', pcm))].map((x) => x.toString(16).padStart(2, '0')).join('');
      let b64 = '';
      if (${JSON.stringify(!!opt.save)}) { for (let i = 0; i < pcm.length; i += 0x8000) b64 += String.fromCharCode(...pcm.subarray(i, i + 0x8000)); b64 = btoa(b64); }
      return { sha: h, samples: pcm.length / 2, b64 };
    })()`);
    console.log(`${r.name}: samples=${res.samples} sha=${res.sha} | ${r.info}`);
    if (opt.save) writeFileSync(path.join(opt.save, r.name.replace(/\.[^.]+$/, '') + '.s16'), Buffer.from(res.b64, 'base64'));
  }
} finally {
  b.close();
}
process.exit(0);
