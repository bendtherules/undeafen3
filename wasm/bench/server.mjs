#!/usr/bin/env node
// Static server for the browser benchmark, with the COOP/COEP headers that
// enable SharedArrayBuffer (threads).
//
//   node wasm/bench/server.mjs --data DIR [--libdf DIR] [--port 8123]
//
//   /            -> wasm/ of this repo (dist/, lib/, bench/, demo/)
//   /data/NAME   -> files in --data (input .s16 and the weight file)
//   /libdf/NAME  -> the baseline glue directory (df.js, df_bg.wasm), optional
import { createServer } from 'node:http';
import { createReadStream, statSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const args = process.argv.slice(2);
const opt = { data: '', libdf: '', port: 8123 };
for (let i = 0; i < args.length; i++) {
  if (args[i] === '--data') opt.data = path.resolve(args[++i]);
  else if (args[i] === '--libdf') opt.libdf = path.resolve(args[++i]);
  else if (args[i] === '--port') opt.port = +args[++i];
}
const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const types = { '.mjs': 'text/javascript', '.js': 'text/javascript', '.wasm': 'application/wasm',
  '.html': 'text/html', '.css': 'text/css', '.json': 'application/json' };

/** Map a URL path to a file under one of the roots, or null. */
function resolve(p) {
  const routes = [['/data/', opt.data], ['/libdf/', opt.libdf], ['/', root]];
  for (const [prefix, dir] of routes) {
    if (!dir || !p.startsWith(prefix)) continue;
    const f = path.join(dir, decodeURIComponent(p.slice(prefix.length)));
    if (!f.startsWith(dir)) return null;  // no ../ escapes
    return f;
  }
  return null;
}

createServer((req, res) => {
  let f = resolve(new URL(req.url, 'http://x').pathname);
  let st = null;
  try { st = f && statSync(f); } catch { st = null; }
  if (st && st.isDirectory()) {  // /demo/ -> /demo/index.html
    f = path.join(f, 'index.html');
    try { st = statSync(f); } catch { st = null; }
  }
  if (!st || !st.isFile()) { res.writeHead(404); res.end('not found'); return; }
  res.writeHead(200, {
    'Content-Type': types[path.extname(f)] ?? 'application/octet-stream',
    'Content-Length': st.size,
    'Cross-Origin-Opener-Policy': 'same-origin',
    'Cross-Origin-Embedder-Policy': 'require-corp',
    'Cross-Origin-Resource-Policy': 'same-origin',
    'Cache-Control': 'no-store',
  });
  createReadStream(f).pipe(res);
}).listen(opt.port, '127.0.0.1', () => console.log(`bench server http://127.0.0.1:${opt.port}/`));
