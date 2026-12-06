# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy"]
# ///
"""Live AEC monitor: raw mic vs echo-cancelled mic vs speaker reference.

Needs the AEC instance running:   aec/run.sh
Then:                             uv run aec/live.py   -> http://127.0.0.1:8766

Streams 100 ms band levels (150 Hz-6 kHz) of all three over SSE. POST /record {on, label}
writes float32 WAVs of the three streams to recordings/aec/<stamp>-<label>-{mic,aec,ref}.wav
(streams are not sample-aligned across files: align offline by cross-correlation).
"""
import argparse
import atexit
import signal
import sys
import json
import queue
import re
import struct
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
REC_DIR = HERE.parent / "recordings" / "aec"
WIN = np.hanning(BLOCK)
FREQS = np.fft.rfftfreq(BLOCK, 1 / SR)
NORM = 2.0 / (BLOCK * np.sum(WIN**2))
BAND = (FREQS >= 150) & (FREQS < 6000)

procs: list[subprocess.Popen] = []
clients: set[queue.Queue] = set()
clients_lock = threading.Lock()
last = {"aec": None, "ref": None}
state = {"vol_db": 0.0, "vol_pct": 0}


class Recorder:
    def __init__(self):
        self.lock = threading.Lock()
        self.files = None
        self.label = None
        self.t0 = None

    def start(self, label):
        with self.lock:
            self._close()
            REC_DIR.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
            self.label = f"{stamp}-{label}" if label else stamp
            self.files = {k: open(REC_DIR / f"{self.label}-{k}.wav", "wb") for k in ("mic", "aec", "ref")}
            for f in self.files.values():
                f.write(b"\0" * 44)  # header patched on close
            self.t0 = time.monotonic()

    def write(self, key, x):
        with self.lock:
            if self.files:
                self.files[key].write(x.astype("<f4").tobytes())

    def _close(self):
        if not self.files:
            return
        for k, f in self.files.items():
            n = f.tell() - 44
            ch = CHANNELS[k]
            f.seek(0)
            f.write(b"RIFF" + struct.pack("<I", 36 + n) + b"WAVEfmt " +
                    struct.pack("<IHHIIHH", 16, 3, ch, SR, SR * 4 * ch, 4 * ch, 32) + b"data" + struct.pack("<I", n))
            f.close()
        self.files = None

    def stop(self):
        with self.lock:
            name = self.label
            self._close()
            return name

    def status(self):
        return {"rec": self.files is not None, "label": self.label,
                "secs": round(time.monotonic() - self.t0, 1) if self.files else 0}


rec = Recorder()


def pdb(p):
    return float(10 * np.log10(max(p, 1e-14)))


def level(x):
    spec = np.abs(np.fft.rfft(x * WIN)) ** 2 * NORM
    return pdb(spec[BAND].sum())


CHANNELS = {"mic": 1, "aec": 1, "ref": 2}  # ref stays stereo: the two speakers are separate echo paths


def parec(device, ch=1):
    p = subprocess.Popen(["parec", "--raw", "--format=float32le", f"--rate={SR}", f"--channels={ch}",
                          "--latency-msec=20", "-d", device], stdout=subprocess.PIPE)
    procs.append(p)
    return p


def blocks(p, ch=1):
    n = BLOCK * 4 * ch
    while True:
        buf = p.stdout.read(n)
        if not buf or len(buf) < n:
            return
        x = np.frombuffer(buf, "<f4").astype(np.float64)
        yield x if ch == 1 else x.reshape(BLOCK, ch)


def side_loop(key, device):
    ch = CHANNELS[key]
    for x in blocks(parec(device, ch), ch):
        rec.write(key, x)  # interleaved
        x = x if ch == 1 else x.mean(axis=1)
        last[key] = (level(x), float(np.max(np.abs(x))))


def broadcast(msg):
    data = json.dumps(msg)
    with clients_lock:
        for q in list(clients):
            try:
                q.put_nowait(data)
            except queue.Full:
                pass


def mic_loop(device):
    t0 = time.monotonic()
    for x in blocks(parec(device)):
        rec.write("mic", x)
        aec = last["aec"] or (-140.0, 0.0)
        ref = last["ref"] or (-140.0, 0.0)
        broadcast({
            "t": round(time.monotonic() - t0, 2),
            "mic": round(level(x), 2), "aec": round(aec[0], 2), "ref": round(ref[0], 2),
            "peak": round(20 * np.log10(max(np.max(np.abs(x)), 1e-9)), 1),
            "vol": state["vol_db"], "volPct": state["vol_pct"], **rec.status(),
        })


def vol_loop(sink):
    while True:
        out = subprocess.run(["pactl", "get-sink-volume", sink], capture_output=True, text=True).stdout
        m = re.search(r"(\d+)%\s*/\s*(-?[\d.]+|-inf) dB", out)
        if m:
            state["vol_pct"] = int(m.group(1))
            state["vol_db"] = -120.0 if m.group(2) == "-inf" else float(m.group(2))
        time.sleep(0.5)


TAKE_RE = re.compile(r"[\w.-]+")
WAV_RE = re.compile(r"[\w.-]+-(mic|aec|ref)\.wav")
HOP = 2400  # 50 ms envelope


def list_takes():
    if not REC_DIR.exists():
        return []
    names = sorted({f.name[:-8] for f in REC_DIR.glob("*-mic.wav")}, reverse=True)
    if rec.files:
        names = [n for n in names if n != rec.label]
    names = [n for n in names if not n.startswith("synthetic")]
    # takes with offline-processed variants first (that's what we compare), newest first within each group
    return sorted(names, key=lambda n: not (REC_DIR / "variants" / n).is_dir())


def take_tracks(name):
    """Ordered {track: path}: mic, aec (live), ref, then offline variants, then helper tracks."""
    t = {k: REC_DIR / f"{name}-{k}.wav" for k in ("mic", "aec", "ref", "truth")}
    t = {k: v for k, v in t.items() if v.exists()}
    vdir = REC_DIR / "variants" / name
    if vdir.is_dir():
        for f in sorted(vdir.glob("*.wav")):
            t[f.stem] = f
    return t


def read_wav(path):
    """Float32 WAV -> mono float64 (multichannel is averaged)."""
    ch = int.from_bytes(Path(path).read_bytes()[22:24], "little")
    x = np.fromfile(path, "<f4", offset=44).astype(np.float64)
    return x if ch == 1 else x[: len(x) // ch * ch].reshape(-1, ch).mean(axis=1)


def envelope(x):
    n = len(x) // HOP
    fr = x[: n * HOP].reshape(n, HOP) * np.hanning(HOP)
    spec = np.abs(np.fft.rfft(fr, axis=1)) ** 2
    f = np.fft.rfftfreq(HOP, 1 / SR)
    p = spec[:, (f >= 150) & (f < 6000)].sum(1) * 2.0 / (HOP * np.sum(np.hanning(HOP) ** 2))
    return np.round(10 * np.log10(np.maximum(p, 1e-14)), 1).tolist()


def lag_of(x, y, max_lag=SR // 2):
    """Samples by which x is delayed relative to y (x[n] ~ y[n - lag])."""
    n = min(len(x), len(y), SR * 30)
    nfft = 1 << (2 * n - 1).bit_length()
    c = np.fft.irfft(np.fft.rfft(x[:n], nfft) * np.conj(np.fft.rfft(y[:n], nfft)), nfft)
    c = np.concatenate([c[-max_lag:], c[: max_lag + 1]])
    return int(np.argmax(np.abs(c)) - max_lag)


_cache = {}


def _track_info(name, k, p, mic):
    """Envelope + lag of one track, cached on disk next to the variants (keyed by file mtime/size)."""
    cdir = REC_DIR / "variants" / name / ".cache"
    cdir.mkdir(parents=True, exist_ok=True)
    st = p.stat()
    cf = cdir / f"{k}.json"
    if cf.exists():
        c = json.loads(cf.read_text())
        if c.get("mtime") == st.st_mtime and c.get("size") == st.st_size:
            return c
    x = read_wav(p)
    lag = 0 if k in ("mic", "ref") else lag_of(x, mic())
    if k == "ref":
        lag = lag_of(mic(), x)  # info only: acoustic delay
    c = {"mtime": st.st_mtime, "size": st.st_size, "lag": lag, "env": envelope(x)}
    cf.write_text(json.dumps(c))
    return c


def analyse_take(name):
    paths = take_tracks(name)
    key = (name, tuple(sorted((k, p.stat().st_mtime) for k, p in paths.items())))
    if key in _cache:
        return _cache[key]
    m = {}
    mic = lambda: m.setdefault("x", read_wav(paths["mic"]))
    info = {k: _track_info(name, k, p, mic) for k, p in paths.items()}
    out = {"name": name, "sr": SR, "hop": HOP, "tracks": list(paths),
           "lag": {k: v["lag"] for k, v in info.items()}, "env": {k: v["env"] for k, v in info.items()}}
    _cache[key] = out
    return out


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

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            self._send(200, (HERE / "live.html").read_bytes(), "text/html; charset=utf-8")
        elif self.path == "/events":
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            q = queue.Queue(maxsize=100)
            with clients_lock:
                clients.add(q)
            try:
                while True:
                    self.wfile.write(f"data: {q.get()}\n\n".encode())
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass
            finally:
                with clients_lock:
                    clients.discard(q)
        elif self.path == "/takes":
            self._send(200, json.dumps(list_takes()))
        elif self.path.startswith("/take/"):
            name = self.path[6:]
            if not TAKE_RE.fullmatch(name):
                return self._send(404, "{}")
            self._send(200, json.dumps(analyse_take(name)))
        elif self.path.startswith("/wav/"):
            parts = self.path[5:].split("/")
            if len(parts) != 2 or not all(TAKE_RE.fullmatch(q) for q in parts):
                return self._send(404, "{}")
            f = take_tracks(parts[0]).get(parts[1])
            if not f:
                return self._send(404, "{}")
            self._send(200, f.read_bytes(), "audio/wav")
        else:
            self._send(404, "{}")

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(n) or b"{}")
        if self.path == "/record":
            if body.get("on"):
                label = re.sub(r"[^\w.-]+", "_", str(body.get("label", "")).strip())[:40]
                rec.start(label)
                self._send(200, json.dumps(rec.status()))
            else:
                self._send(200, json.dumps({"saved": rec.stop(), "dir": str(REC_DIR)}))
        else:
            self._send(404, "{}")


def cleanup():
    rec.stop()
    for p in procs:
        if p.poll() is None:
            p.kill()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8766)
    ap.add_argument("--mic", default="alsa_input.usb-HP__Inc_HyperX_SoloCast_2_C1W6271NX9-00.analog-stereo")
    ap.add_argument("--aec", default="echocancel_mic")
    ap.add_argument("--sink", default="alsa_output.pci-0000_0c_00.4.analog-stereo")
    ap.add_argument("--player-only", action="store_true", help="serve the take player only: no capture streams")
    a = ap.parse_args()
    if a.player_only:
        srv = ThreadingHTTPServer(("127.0.0.1", a.port), Handler)
        srv.daemon_threads = True
        print(f"player only, open http://127.0.0.1:{a.port}")
        try:
            srv.serve_forever()
        except KeyboardInterrupt:
            pass
        return
    if a.aec not in subprocess.run(["pactl", "list", "short", "sources"], capture_output=True, text=True).stdout:
        raise SystemExit(f"source {a.aec!r} not found - start the AEC first: aec/run.sh")
    atexit.register(cleanup)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))  # kill -> atexit cleanup (stops the parec children)
    for fn, args in ((mic_loop, (a.mic,)), (side_loop, ("aec", a.aec)),
                     (side_loop, ("ref", a.sink + ".monitor")), (vol_loop, (a.sink,))):
        threading.Thread(target=fn, args=args, daemon=True).start()
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), Handler)
    srv.daemon_threads = True
    print(f"mic {a.mic}\naec {a.aec}\nref {a.sink}.monitor\nopen http://127.0.0.1:{a.port}")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        cleanup()


if __name__ == "__main__":
    main()
