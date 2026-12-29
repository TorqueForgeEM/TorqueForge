"""Local test server (this computer only):  python serve.py [port]  ->  http://127.0.0.1:8791"""
import functools, http.server, sys
PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8791
class H(http.server.SimpleHTTPRequestHandler):
    extensions_map = {**http.server.SimpleHTTPRequestHandler.extensions_map, ".wasm": "application/wasm", ".mjs": "text/javascript", ".js": "text/javascript"}
    def end_headers(self):
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")  # shared memory between the workers
        self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
        self.send_header("Cache-Control", "no-cache"); super().end_headers()
    def do_POST(self):  # results of a test run -> out/browser_<name>.json (only from the page itself)
        name = "".join(c for c in self.path.strip("/") if c.isalnum() or c == "_")
        n = int(self.headers.get("Content-Length", 0))
        ok = self.headers.get("Origin") == f"http://127.0.0.1:{PORT}" and n < 5_000_000
        if ok:
            open(f"out/browser_{name}.json", "wb").write(self.rfile.read(n))
        self.send_response(204 if ok else 403); self.end_headers()
    def log_message(self, *a): pass
http.server.ThreadingHTTPServer.request_queue_size = 64  # eight workers ask at the same time
http.server.ThreadingHTTPServer(("127.0.0.1", PORT), functools.partial(H, directory="web")).serve_forever()
