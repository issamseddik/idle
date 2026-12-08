"""
serve_dashboard.py - the dashboard (3 pages) WITHOUT reaching the coordinator.

The coordinator rewrites run_dir/state.json every 2 s on the shared filesystem.
Run this on visu01 (or anywhere that sees that folder):

    python swarm/serve_dashboard.py --run-dir runs/r1 [--port 8080]

then, on your computer:  ssh -N -L 8080:127.0.0.1:8080 iseddik@factoryia
and open the URL it prints (with ?key=... to use the Control page).

On visu01 the Slurm commands exist, so this viewer also serves the "Free GPUs"
page and EXECUTES the Control page's actions when the coordinator cannot.
"""
import argparse
import json
import os
import socket
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from control import Control, dashboard_url  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--no-execute", action="store_true", help="never run Slurm commands from this viewer")
    args = ap.parse_args()
    os.makedirs(args.run_dir, exist_ok=True)
    state = os.path.join(args.run_dir, "state.json")
    html = os.path.join(HERE, "dashboard.html")
    ctl = Control(args.run_dir, who="viewer", execute=not args.no_execute)

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, body, ctype="application/json"):
            if isinstance(body, (dict, list)):
                body = json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _route(self, method):
            u = urlparse(self.path)
            q = parse_qs(u.query)
            body = self.rfile.read(int(self.headers.get("Content-Length") or 0)) if method == "POST" else b""
            if u.path in ("/", "/index.html"):
                return self._send(200, open(html, "rb").read(), "text/html; charset=utf-8")
            if u.path == "/api/state":
                try:
                    return self._send(200, open(state, "rb").read())
                except FileNotFoundError:
                    return self._send(503, {"error": "no state.json yet (coordinator not started?)"})
            if u.path == "/api/set":
                return self._send(501, {"error": "in-flight control needs the coordinator's own dashboard"})
            r = ctl.api(method, u.path, q, self.headers, body)
            if r is not None:
                return self._send(*r)
            return self._send(404, b"not found", "text/plain")

        def do_GET(self):
            self._route("GET")

        def do_POST(self):
            self._route("POST")

    srv = ThreadingHTTPServer((args.host, args.port), H)
    print(f"dashboard of {args.run_dir} on {socket.gethostname()}:")
    print(f"  {dashboard_url(args.host, srv.server_address[1], ctl.key)}")
    print(f"  (keep the ?key=... private: it allows starting/stopping jobs; Slurm actions "
          f"{'enabled' if ctl.slurm_ok and not args.no_execute else 'disabled'} here)")
    srv.serve_forever()


if __name__ == "__main__":
    main()
