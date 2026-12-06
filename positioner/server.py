# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy"]
# ///
"""Live mic-positioning helper.

Captures the mic and the default sink's monitor (what the speakers are being fed),
computes 100 ms band levels, and streams them to a local web page over SSE.
Can also play a steady pink-noise test signal through the speakers.

    uv run positioner/server.py            -> http://127.0.0.1:8765
"""
import argparse
import atexit
import json
import queue
import re
import subprocess
import threading
import time
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

SR = 48000
BLOCK = 4800  # 100 ms
HERE = Path(__file__).resolve().parent
SNAP_FILE = HERE.parent / "recordings" / "positions.jsonl"
OCT_CENTERS = [125, 250, 500, 1000, 2000, 4000, 8000]
WIN = np.hanning(BLOCK)
FREQS = np.fft.rfftfreq(BLOCK, 1 / SR)
NORM = 2.0 / (BLOCK * np.sum(WIN**2))
MAIN_BAND = (FREQS >= 150) & (FREQS < 6000)  # voice band; drops fan rumble
OCT_MASKS = [(FREQS >= c / 2**0.5) & (FREQS < c * 2**0.5) for c in OCT_CENTERS]

procs: list[subprocess.Popen] = []
clients: set[queue.Queue] = set()
clients_lock = threading.Lock()
state = {"vol_db": 0.0, "vol_pct": 0, "noise": False, "noise_db": -20.0, "ref_last": None}


def pdb(p):
    return float(10 * np.log10(max(p, 1e-14)))


def analyse(x):
    spec = np.abs(np.fft.rfft(x * WIN)) ** 2 * NORM
    return pdb(spec[MAIN_BAND].sum()), [pdb(spec[m].sum()) for m in OCT_MASKS]


def default_names():
    sink = subprocess.run(["pactl", "get-default-sink"], capture_output=True, text=True).stdout.strip()
    src = subprocess.run(["pactl", "get-default-source"], capture_output=True, text=True).stdout.strip()
    return src, sink


def parec(device):
    p = subprocess.Popen(["parec", "--raw", "--format=float32le", f"--rate={SR}", "--channels=1",
                          "--latency-msec=20", "-d", device], stdout=subprocess.PIPE)
    procs.append(p)
    return p


def read_blocks(p):
    n = BLOCK * 4
    while True:
        buf = p.stdout.read(n)
        if not buf or len(buf) < n:
            return
        yield np.frombuffer(buf, "<f4").astype(np.float64)


def broadcast(msg):
    data = json.dumps(msg)
    with clients_lock:
        for q in list(clients):
            try:
                q.put_nowait(data)
            except queue.Full:
                pass


def ref_loop(device):
    for x in read_blocks(parec(device)):
        state["ref_last"] = analyse(x)


def mic_loop(device):
    t0 = time.monotonic()
    for x in read_blocks(parec(device)):
        mic, mic_b = analyse(x)
        ref, ref_b = state["ref_last"] or (-140.0, [-140.0] * len(OCT_CENTERS))
        broadcast({
            "t": round(time.monotonic() - t0, 2),
            "mic": round(mic, 2), "ref": round(ref, 2),
            "micB": [round(v, 2) for v in mic_b], "refB": [round(v, 2) for v in ref_b],
            "peak": round(20 * np.log10(max(np.max(np.abs(x)), 1e-9)), 1),
            "vol": state["vol_db"], "volPct": state["vol_pct"],
            "noise": state["noise"], "noiseDb": state["noise_db"],
        })


def vol_loop():
    while True:
        out = subprocess.run(["pactl", "get-sink-volume", "@DEFAULT_SINK@"],
                             capture_output=True, text=True).stdout
        m = re.search(r"(\d+)%\s*/\s*(-?[\d.]+|-inf) dB", out)
        if m:
            state["vol_pct"] = int(m.group(1))
            state["vol_db"] = -120.0 if m.group(2) == "-inf" else float(m.group(2))
        time.sleep(0.5)


class Noise:
    """Seamless looping pink noise piped into pacat (default sink)."""

    def __init__(self):
        n = SR * 10
        spec = np.fft.rfft(np.random.default_rng(1).standard_normal(n))
        f = np.fft.rfftfreq(n, 1 / SR)
        spec[1:] /= np.sqrt(f[1:])
        spec[f < 40] = 0
        x = np.fft.irfft(spec, n)  # periodic -> loops without a click
        self.unit = x / np.sqrt(np.mean(x**2))
        self.proc = None
        self.lock = threading.Lock()

    def set(self, on, level_db):
        with self.lock:
            state["noise_db"] = level_db
            if self.proc:
                self.proc.kill()
                self.proc = None
            state["noise"] = on
            if on:
                self.proc = subprocess.Popen(
                    ["pacat", "--raw", "--format=float32le", f"--rate={SR}", "--channels=1",
                     "--latency-msec=50", "--client-name=EchoCancel positioner",
                     "--stream-name=pink noise"], stdin=subprocess.PIPE)
                procs.append(self.proc)
                data = (self.unit * 10 ** (level_db / 20)).astype("<f4").tobytes()
                threading.Thread(target=self._feed, args=(self.proc, data), daemon=True).start()

    @staticmethod
    def _feed(p, data):
        try:
            while p.poll() is None:
                p.stdin.write(data)
                p.stdin.flush()
        except (BrokenPipeError, ValueError, OSError):
            pass


noise = Noise()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, body, ctype="application/json"):
        b = body.encode() if isinstance(body, str) else body
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def _json_body(self):
        n = int(self.headers.get("Content-Length", 0))
        return json.loads(self.rfile.read(n) or b"{}")

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            self._send(200, (HERE / "index.html").read_bytes(), "text/html; charset=utf-8")
        elif self.path == "/snapshots":
            rows = []
            if SNAP_FILE.exists():
                rows = [json.loads(l) for l in SNAP_FILE.read_text().splitlines() if l.strip()]
            self._send(200, json.dumps(rows))
        elif self.path == "/events":
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            q = queue.Queue(maxsize=100)
            with clients_lock:
                clients.add(q)
            try:
                hello = {"bands": OCT_CENTERS}
                self.wfile.write(f"event: hello\ndata: {json.dumps(hello)}\n\n".encode())
                while True:
                    self.wfile.write(f"data: {q.get()}\n\n".encode())
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass
            finally:
                with clients_lock:
                    clients.discard(q)
        else:
            self._send(404, "{}")

    def do_POST(self):
        body = self._json_body()
        if self.path == "/noise":
            noise.set(bool(body.get("on")), float(body.get("level_db", state["noise_db"])))
            self._send(200, json.dumps({"noise": state["noise"], "noiseDb": state["noise_db"]}))
        elif self.path == "/snapshots":
            body["saved_at"] = datetime.now().isoformat(timespec="seconds")
            SNAP_FILE.parent.mkdir(parents=True, exist_ok=True)
            with SNAP_FILE.open("a") as f:
                f.write(json.dumps(body) + "\n")
            self._send(200, json.dumps(body))
        elif self.path == "/snapshots/clear":
            if SNAP_FILE.exists():
                SNAP_FILE.rename(SNAP_FILE.with_suffix(f".{int(time.time())}.bak"))
            self._send(200, "[]")
        else:
            self._send(404, "{}")


def cleanup():
    for p in procs:
        if p.poll() is None:
            p.kill()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--source", help="mic source (default: default source)")
    ap.add_argument("--sink", help="speaker sink (default: default sink)")
    a = ap.parse_args()
    src, sink = default_names()
    src, sink = a.source or src, a.sink or sink
    print(f"mic : {src}\nref : {sink}.monitor")
    atexit.register(cleanup)
    for fn, arg in ((mic_loop, src), (ref_loop, sink + ".monitor"), (vol_loop, None)):
        threading.Thread(target=fn, args=(arg,) if arg else (), daemon=True).start()
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), Handler)
    srv.daemon_threads = True
    print(f"open http://127.0.0.1:{a.port}")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        noise.set(False, state["noise_db"])
        cleanup()


if __name__ == "__main__":
    main()
