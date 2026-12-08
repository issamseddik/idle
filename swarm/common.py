"""
common.py - wire format, tiny RPC, network simulator, small helpers.

Same ideas as the course (brick 0 / 5 / 8):
  * messages = [8 B total len][4 B header len][JSON header][raw tensor bytes]
    -> no pickle on the network, ever;
  * one request per TCP connection (simple, robust to dying peers);
  * NetSim to make the cluster LAN behave like a home internet uplink.
"""
from __future__ import annotations

import json
import os
import socket
import socketserver
import struct
import threading
import time

import torch

_DTYPES = {str(t).replace("torch.", ""): t for t in
           (torch.float32, torch.float16, torch.bfloat16, torch.int64, torch.int32,
            torch.int16, torch.uint8, torch.bool)}


# --------------------------------------------------------------------------- #
# wire format
# --------------------------------------------------------------------------- #
def pack(meta: dict, tensors: dict | None = None) -> list[bytes]:
    """Returns a list of byte chunks (avoids one extra 16 MiB copy per message)."""
    specs, blobs = [], []
    for name, t in (tensors or {}).items():
        if t is None:
            continue
        t = t.detach().contiguous().cpu()
        if t.dtype == torch.bool:
            t = t.to(torch.uint8)
        raw = t.reshape(-1).view(torch.uint8).numpy().tobytes() if t.numel() else b""
        specs.append({"name": name, "dtype": str(t.dtype).replace("torch.", ""),
                      "shape": list(t.shape), "nbytes": len(raw)})
        blobs.append(raw)
    header = json.dumps({"meta": meta, "tensors": specs}).encode()
    body_len = 4 + len(header) + sum(len(b) for b in blobs)
    return [struct.pack("!QI", body_len, len(header)), header, *blobs]


def unpack(body: memoryview):
    (hlen,) = struct.unpack("!I", body[:4])
    header = json.loads(bytes(body[4:4 + hlen]))
    off, tensors = 4 + hlen, {}
    for s in header["tensors"]:
        n = s["nbytes"]
        dt = _DTYPES[s["dtype"]]
        if n:
            t = torch.frombuffer(body[off:off + n], dtype=torch.uint8).view(dt).reshape(s["shape"])
        else:
            t = torch.empty(s["shape"], dtype=dt)
        tensors[s["name"]] = t
        off += n
    return header["meta"], tensors


def _recv_exact(sock: socket.socket, n: int) -> memoryview:
    buf = bytearray(n)
    view = memoryview(buf)
    got = 0
    while got < n:
        k = sock.recv_into(view[got:], min(n - got, 1 << 22))
        if k == 0:
            raise ConnectionError("peer closed the connection")
        got += k
    return view


def send_msg(sock, meta, tensors=None, netsim: "NetSim | None" = None) -> int:
    chunks = pack(meta, tensors)
    nbytes = sum(len(c) for c in chunks)
    if netsim is not None:
        netsim.delay(nbytes)
    for c in chunks:
        sock.sendall(c)
    return nbytes


def recv_msg(sock):
    (n,) = struct.unpack("!Q", bytes(_recv_exact(sock, 8)))
    return unpack(_recv_exact(sock, n))


# --------------------------------------------------------------------------- #
# RPC: one request per connection
# --------------------------------------------------------------------------- #
class RpcError(RuntimeError):
    pass


def _tune(s: socket.socket):
    s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    for opt in (socket.SO_SNDBUF, socket.SO_RCVBUF):
        try:
            s.setsockopt(socket.SOL_SOCKET, opt, 8 << 20)
        except OSError:
            pass


def rpc(addr: str, meta: dict, tensors=None, netsim=None, timeout: float = 120.0):
    """Returns (meta, tensors, bytes_sent, bytes_received)."""
    host, port = addr.rsplit(":", 1)
    with socket.create_connection((host, int(port)), timeout=timeout) as s:
        _tune(s)
        sent = send_msg(s, meta, tensors, netsim)
        rmeta, rt = recv_msg(s)
    recv = sum(t.numel() * t.element_size() for t in rt.values())
    if rmeta.get("error"):
        raise RpcError(rmeta["error"])
    return rmeta, rt, sent, recv


def serve(port: int, handler_fn, netsim=None, host: str = "0.0.0.0"):
    """Threaded TCP server; handler_fn(meta, tensors) -> (meta, tensors)."""

    class H(socketserver.BaseRequestHandler):
        def handle(self):
            try:
                _tune(self.request)
                meta, tensors = recv_msg(self.request)
                try:
                    rmeta, rtensors = handler_fn(meta, tensors)
                except Exception as e:                     # report, don't crash the server
                    import traceback
                    traceback.print_exc()
                    rmeta, rtensors = {"error": f"{type(e).__name__}: {e}"}, None
                send_msg(self.request, rmeta, rtensors, netsim)
            except (ConnectionError, OSError):
                pass

    class Server(socketserver.ThreadingTCPServer):
        daemon_threads = True
        allow_reuse_address = True
        request_queue_size = 256

    srv = Server((host, port), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, srv.server_address[1]


# --------------------------------------------------------------------------- #
# NetSim (course brick 0): one node's uplink
# --------------------------------------------------------------------------- #
class NetSim:
    def __init__(self, latency_ms: float = 0.0, bandwidth_mbps: float | None = None):
        self.latency = latency_ms / 1000.0
        self.bps = None if not bandwidth_mbps else bandwidth_mbps * 1e6
        self.lock = threading.Lock()

    def delay(self, nbytes: int):
        if self.bps:
            with self.lock:
                time.sleep(nbytes * 8 / self.bps)
        if self.latency:
            time.sleep(self.latency)


def maybe_netsim(latency_ms, mbps):
    return NetSim(latency_ms, mbps) if (latency_ms or mbps) else None


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def my_host() -> str:
    """Name other cluster nodes can reach us at (compute nodes resolve each other)."""
    return os.environ.get("SWARM_HOST") or socket.gethostname()


def read_coord_addr(run_dir: str, wait: float = 0.0) -> str | None:
    path = os.path.join(run_dir, "coord.addr")
    t0 = time.time()
    while True:
        try:
            with open(path) as f:
                a = f.read().strip()
            if a:
                return a
        except FileNotFoundError:
            pass
        if time.time() - t0 >= wait:
            return None
        time.sleep(2.0)


def human_bytes(n: float) -> str:
    for unit in ("B", "KiB", "MiB", "GiB"):
        if abs(n) < 1024:
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} TiB"


def atomic_write_json(path: str, obj):
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(obj, f)
    os.replace(tmp, path)
