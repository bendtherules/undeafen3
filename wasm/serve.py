#!/usr/bin/env python3
"""Static file server for the undeafen3 WebAssembly demo.

Serves the current directory (or --dir) with the headers the demo needs:

- Cross-Origin-Opener-Policy: same-origin and
  Cross-Origin-Embedder-Policy: require-corp, which make the page
  cross-origin isolated so SharedArrayBuffer (and therefore the pthreads
  build, --threads 2/3) is available;
- correct MIME types for .mjs (text/javascript) and .wasm (application/wasm).

Usage (from the release directory or wasm/ in the repo):
    python3 serve.py            # http://localhost:8000/demo/
    python3 serve.py --port 9000 --bind 127.0.0.1

Plain `python3 -m http.server` also works, but only with 1 thread.
"""
import argparse
import functools
import http.server


class Handler(http.server.SimpleHTTPRequestHandler):
    extensions_map = {
        **http.server.SimpleHTTPRequestHandler.extensions_map,
        ".mjs": "text/javascript",
        ".js": "text/javascript",
        ".wasm": "application/wasm",
    }

    def end_headers(self):
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--bind", default="127.0.0.1")
    ap.add_argument("--dir", default=".")
    a = ap.parse_args()
    handler = functools.partial(Handler, directory=a.dir)
    with http.server.ThreadingHTTPServer((a.bind, a.port), handler) as httpd:
        print(f"serving {a.dir} on http://{a.bind}:{a.port}/demo/ (COOP/COEP enabled)")
        httpd.serve_forever()


if __name__ == "__main__":
    main()
