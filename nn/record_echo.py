# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy"]
# ///
"""Unattended real-echo recording: play varied audio through the speakers, record mic + reference aligned.

    pipewire -c aec/capture3.conf &          # aligned 3-ch source "echocancel_capture3"
    uv run nn/record_echo.py --hours 3 --max-vol 30

Plays random segments (music / speech / music+speech / sound effects / silence) from local corpora,
changes the speaker volume between segments (never above --max-vol %, restored at the end), and records
the aligned capture continuously into 10-min chunks:
    recordings/echo/<session>/chunk-NNN.wav      3 ch float32: mic, ref L, ref R (ref = pre-volume monitor)
    recordings/echo/<session>/events.jsonl       per segment: start/end sample, type, sources, sink volume
"""
import argparse
import json
import random
import re
import struct
import subprocess
import threading
import time
from datetime import datetime
from pathlib import Path

import numpy as np

SR = 48000
ROOT = Path(__file__).resolve().parents[1]
SINK = "alsa_output.pci-0000_0c_00.4.analog-stereo"
SRC = "echocancel_capture3"
DATA = Path("/mnt/DataShare/Datasets/echocancel")
CHUNK_S = 600


class ShardPool:
    """Random clips from an int16 shard (speech / noise), used for speech + sound-effect playback."""

    def __init__(self, name):
        self.name = name
        self.idx = np.load(DATA / "shards" / f"{name}.idx.npy")
        self.data = np.memmap(DATA / "shards" / f"{name}.bin", dtype="<i2", mode="r")

    def clip(self, secs):
        s, n = self.idx[random.randrange(len(self.idx))]
        take = min(n, int(secs * SR))
        off = random.randrange(0, n - take + 1)
        x = np.asarray(self.data[s + off: s + off + take], np.float32) / 32768
        return np.stack([x, x], 1), f"shards/{self.name}#{s + off}"


_shards = {}


def pools():
    p = {"music": sorted((DATA / "raw" / "fma_small").rglob("*.mp3"))}
    for k, name in (("speech", "speech"), ("sfx", "noise")):
        if (DATA / "shards" / f"{name}.idx.npy").exists():
            if name not in _shards:
                _shards[name] = ShardPool(name)
            p[k] = _shards[name]
    return {k: v for k, v in p.items() if v}


def decode(path, secs, stereo=True):
    """Random excerpt via ffmpeg -> float32 (n, 2) at 48 kHz."""
    try:
        dur = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
                                   capture_output=True, text=True, timeout=20).stdout.strip() or 0)
    except Exception:
        return None
    start = random.uniform(0, max(0.0, dur - secs)) if dur > secs else 0.0
    out = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{start:.2f}", "-t", f"{secs:.2f}", "-i", str(path),
                          "-ac", "2", "-ar", str(SR), "-f", "f32le", "-"], capture_output=True, timeout=60).stdout
    x = np.frombuffer(out, "<f4").reshape(-1, 2).astype(np.float32)
    return x if len(x) > SR else None


def loud(x, target_db):
    rms = np.sqrt(np.mean(x**2) + 1e-12)
    return x * (10 ** (target_db / 20) / rms)


def make_segment(pl):
    """Returns (stereo float32 audio, metadata)."""
    kinds = [("music", 0.35), ("speech", 0.2), ("music+speech", 0.2), ("sfx", 0.1), ("sfx+music", 0.07), ("silence", 0.08)]
    kinds = [(k, w) for k, w in kinds if all(c in pl for c in k.split("+")) or k == "silence"]
    kind = random.choices([k for k, _ in kinds], [w for _, w in kinds])[0]
    secs = random.uniform(15, 50)
    if kind == "silence":
        return np.zeros((int(random.uniform(5, 15) * SR), 2), np.float32), {"kind": kind, "src": []}
    parts, srcs = [], []
    for c in kind.split("+"):
        acc, n = [], 0
        while secs * SR - n >= SR:  # speech/sfx clips are short: concatenate several (stop when < 1 s is left)
            if c == "music":
                f = random.choice(pl[c])
                x = decode(f, secs - n / SR)
                if x is None:
                    continue
                f = f.relative_to(DATA)
            else:
                x, f = pl[c].clip(secs - n / SR)
            if c != "music":
                x = x * random.uniform(0.3, 1.0) if random.random() < 0.3 else x
                pan = random.uniform(-0.6, 0.6)  # pan mono-ish clips like game audio / voice chat
                x = x * np.array([1 - max(pan, 0), 1 + min(pan, 0)], np.float32)
                x = np.concatenate([x, np.zeros((int(random.uniform(0, 1.5) * SR), 2), np.float32)])
            acc.append(x); n += len(x); srcs.append(str(f))
        if not acc:
            continue
        y = np.concatenate(acc)[: int(secs * SR)]
        parts.append(loud(y, random.uniform(-24, -16) if c == "music" else random.uniform(-26, -18)))
    n = min(len(p) for p in parts)
    y = sum(p[:n] for p in parts)
    y = y / max(1.0, float(np.max(np.abs(y))) / 0.95)
    fade = int(0.05 * SR)
    y[:fade] *= np.linspace(0, 1, fade)[:, None]; y[-fade:] *= np.linspace(1, 0, fade)[:, None]
    return y.astype(np.float32), {"kind": kind, "src": srcs}


def sink_vol():
    out = subprocess.run(["pactl", "get-sink-volume", SINK], capture_output=True, text=True).stdout
    m = re.search(r"(\d+)%\s*/\s*(-?[\d.]+|-inf) dB", out)
    return int(m.group(1)), (-120.0 if m.group(2) == "-inf" else float(m.group(2)))


class Recorder(threading.Thread):
    def __init__(self, outdir):
        super().__init__(daemon=True)
        self.outdir, self.n, self.stop = outdir, 0, threading.Event()
        self.proc = subprocess.Popen(["parec", "--raw", "--format=float32le", f"--rate={SR}", "--channels=3",
                                      "--latency-msec=200", "-d", SRC], stdout=subprocess.PIPE)

    def run(self):
        per = CHUNK_S * SR
        f, k, written = None, 0, 0
        while not self.stop.is_set():
            buf = self.proc.stdout.read(4800 * 12)
            if not buf:
                break
            if f is None or written >= per:
                if f: self._close(f, written)
                f = open(self.outdir / f"chunk-{k:03d}.wav", "wb"); f.write(b"\0" * 44); k += 1; written = 0
            f.write(buf); n = len(buf) // 12; written += n; self.n += n
        if f: self._close(f, written)

    @staticmethod
    def _close(f, frames):
        n = frames * 12
        f.seek(0)
        f.write(b"RIFF" + struct.pack("<I", 36 + n) + b"WAVEfmt " + struct.pack("<IHHIIHH", 16, 3, 3, SR, SR * 12, 12, 32)
                + b"data" + struct.pack("<I", n))
        f.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hours", type=float, default=3.0)
    ap.add_argument("--max-vol", type=int, default=30, help="never set the sink above this %%")
    ap.add_argument("--min-vol", type=int, default=12)
    a = ap.parse_args()
    if SRC not in subprocess.run(["pactl", "list", "short", "sources"], capture_output=True, text=True).stdout:
        raise SystemExit("start the aligned capture first: pipewire -c aec/capture3.conf")
    orig_pct, _ = sink_vol()
    cap = min(a.max_vol, orig_pct)
    session = datetime.now().strftime("%Y%m%d-%H%M%S")
    outdir = ROOT / "recordings" / "echo" / session
    outdir.mkdir(parents=True)
    rec = Recorder(outdir); rec.start()
    ev = open(outdir / "events.jsonl", "a")
    t_end = time.time() + a.hours * 3600
    print(f"session {session}: {a.hours} h, volume {a.min_vol}-{cap} % (restores {orig_pct} %)", flush=True)
    try:
        while time.time() < t_end:
            pl = pools()
            y, meta = make_segment(pl)
            pct = random.choice([cap, cap, random.randint(a.min_vol, cap), random.randint(a.min_vol, cap)])
            subprocess.run(["pactl", "set-sink-volume", SINK, f"{min(pct, cap)}%"], check=True)
            time.sleep(0.2)
            meta.update(start=rec.n, vol_pct=sink_vol()[0], vol_db=sink_vol()[1], secs=round(len(y) / SR, 2))
            subprocess.run(["pacat", "--raw", "--format=float32le", f"--rate={SR}", "--channels=2", "-d", SINK,
                            "--client-name=EchoCancel recorder"], input=y.tobytes(), check=True)
            meta["end"] = rec.n
            ev.write(json.dumps(meta) + "\n"); ev.flush()
            print(f"{(rec.n / SR) / 60:6.1f} min  {meta['kind']:13} vol {meta['vol_pct']} %", flush=True)
    finally:
        subprocess.run(["pactl", "set-sink-volume", SINK, f"{orig_pct}%"])
        time.sleep(1.0)
        rec.stop.set(); rec.proc.kill(); rec.join(timeout=5)
        ev.close()
        print(f"done: {rec.n / SR / 3600:.2f} h recorded, volume restored to {orig_pct} %", flush=True)


if __name__ == "__main__":
    main()
