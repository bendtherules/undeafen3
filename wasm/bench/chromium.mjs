#!/usr/bin/env node
// Run the browser benchmark page in headless Chromium (no npm dependencies).
//
//   node wasm/bench/chromium.mjs URL [--chromium /usr/bin/chromium] [--timeout-s 1800]
//
// URL is a wasm/bench/browser.html URL on wasm/bench/server.mjs. Prints the
// page log and one `JSON [...]` line with the results. Pass extra Chromium
// flags after `--`. Run the whole command under `taskset -c ...` to pin the
// browser's threads.
import { launch } from './cdp.mjs';

const args = process.argv.slice(2);
let url = '', bin = '/usr/bin/chromium', timeoutS = 1800;
const flags = [];
for (let i = 0; i < args.length; i++) {
  if (args[i] === '--chromium') bin = args[++i];
  else if (args[i] === '--timeout-s') timeoutS = +args[++i];
  else if (args[i] === '--') { flags.push(...args.slice(i + 1)); break; }
  else url = args[i];
}
if (!url) { console.error('usage: chromium.mjs URL [--chromium BIN] [--timeout-s S] [-- flags]'); process.exit(2); }

const b = await launch({ bin, flags });
try {
  await b.goto(url);
  await b.until('window.__benchDone === true', timeoutS * 1000);
  console.log(await b.ev(`document.getElementById('out').textContent`));
  console.log('JSON ' + JSON.stringify(await b.ev('window.__bench')));
} finally {
  b.close();
}
process.exit(0);
