"""
serve_dashboard.py - watch a run WITHOUT reaching the coordinator.

The coordinator rewrites run_dir/state.json every 2 s on the shared filesystem.
Run this anywhere that sees that folder (visu01, or your workstation if the
cluster home is mounted there) and open http://localhost:8080/ :

    python swarm/serve_dashboard.py --run-dir runs/r1 [--port 8080]

(Read-only: the in-flight +/- buttons need the live coordinator dashboard.)
"""
import argparse
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--host", default="127.0.0.1")
    args = ap.parse_args()
    state = os.path.join(args.run_dir, "state.json")
    html = os.path.join(HERE, "dashboard.html")

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            path = self.path.split("?")[0]
            if path in ("/", "/index.html"):
                body, ctype = open(html, "rb").read(), "text/html; charset=utf-8"
            elif path == "/api/state":
                try:
                    body, ctype = open(state, "rb").read(), "application/json"
                except FileNotFoundError:
                    self.send_response(503); self.end_headers(); return
            elif path == "/api/set":
                body, ctype = b'{"ok":false,"reason":"read-only viewer"}', "application/json"
            else:
                self.send_response(404); self.end_headers(); return
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

    print(f"dashboard of {args.run_dir}: http://{args.host}:{args.port}/")
    ThreadingHTTPServer((args.host, args.port), H).serve_forever()


if __name__ == "__main__":
    main()
