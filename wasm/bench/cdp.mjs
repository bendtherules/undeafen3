// Minimal headless-Chromium driver over the DevTools protocol (no npm
// dependencies; Node 22+ for the global WebSocket). Used by chromium.mjs
// (benchmark page) and demo-check.mjs (demo smoke test).
//
//   const b = await launch({ bin: '/usr/bin/chromium' });
//   await b.goto(url); const v = await b.ev('1 + 1'); b.close();
import { spawn } from 'node:child_process';
import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import path from 'node:path';

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

/**
 * Start headless Chromium with a fresh profile and attach to a new tab.
 * Adds --no-sandbox (needed as root). Returns { send(method, params),
 * ev(expr) -> value (awaits promises), goto(url), until(expr, ms), pid, close() }.
 */
export async function launch({ bin = '/usr/bin/chromium', flags = [] } = {}) {
  const profile = mkdtempSync(path.join(process.env.TMPDIR ?? tmpdir(), 'u3-chromium-'));
  const port = 9300 + Math.floor(Math.random() * 500);
  const proc = spawn(bin, ['--headless=new', '--no-sandbox', '--disable-gpu', '--disable-dev-shm-usage',
    '--disable-crashpad', '--disable-breakpad', '--no-first-run', '--no-default-browser-check',
    `--remote-debugging-port=${port}`, `--user-data-dir=${profile}`, ...flags, 'about:blank'],
  { stdio: ['ignore', 'ignore', 'pipe'] });
  let stderr = '';
  proc.stderr.on('data', (d) => { stderr += d; });
  const close = () => { proc.kill('SIGKILL'); try { rmSync(profile, { recursive: true, force: true }); } catch {} };
  let tgt = null;
  for (let i = 0; i < 100 && !tgt; i++) {
    try { tgt = await (await fetch(`http://127.0.0.1:${port}/json/new?about:blank`, { method: 'PUT' })).json(); }
    catch { await sleep(100); }
  }
  if (!tgt) { close(); throw new Error('Chromium did not start: ' + stderr.slice(-2000)); }
  const ws = new WebSocket(tgt.webSocketDebuggerUrl);
  await new Promise((r, j) => { ws.onopen = r; ws.onerror = j; });
  let id = 0;
  const waiters = new Map();
  ws.onmessage = (e) => {
    const m = JSON.parse(e.data);
    if (m.id && waiters.has(m.id)) { waiters.get(m.id)(m); waiters.delete(m.id); }
    else if (m.method === 'Runtime.exceptionThrown') console.error('[exception]', JSON.stringify(m.params.exceptionDetails).slice(0, 800));
    else if (m.method === 'Runtime.consoleAPICalled' && m.params.type === 'error') {
      console.error('[console.error]', m.params.args.map((a) => a.value ?? a.description).join(' ').slice(0, 800));
    }
  };
  const send = (method, params = {}) => new Promise((res) => {
    const i = ++id;
    waiters.set(i, res);
    ws.send(JSON.stringify({ id: i, method, params }));
  });
  const ev = async (expression) => {
    const r = await send('Runtime.evaluate', { expression, awaitPromise: true, returnByValue: true });
    if (r.result?.exceptionDetails) throw new Error('page: ' + JSON.stringify(r.result.exceptionDetails).slice(0, 500));
    return r.result?.result?.value;
  };
  // Poll `expr` until truthy; an exception (e.g. element not there yet) counts as false.
  const until = async (expr, ms) => {
    const t0 = Date.now();
    for (;;) {
      if (await ev(expr).catch(() => false)) return;
      if (Date.now() - t0 > ms) throw new Error('timeout waiting for ' + expr);
      await sleep(250);
    }
  };
  await send('Runtime.enable');
  await send('Page.enable');
  const goto = async (url) => {
    await send('Page.navigate', { url });
    // about:blank is already "complete": wait for the new document.
    await until(`location.href !== 'about:blank' && document.readyState === 'complete'`, 30000);
  };
  return { send, ev, goto, until, pid: proc.pid, close: () => { ws.close(); close(); } };
}
