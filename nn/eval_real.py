"""Evaluate checkpoints on REAL recordings from this room.

    uv run python eval_real.py runs/preA/ckpt-0010000.pt [more ckpts ...] [--dtln]

1. Held-out real echo (last 20 min of each session in recordings/echo, never trained on): echo removed per
   octave (ERLE) for the Voice and Clean heads, on fixed 6 s crops (speaker audio only, nobody talking).
2. The real double-talk take 20261205-121613: music-only removal, voice-only change, double-talk change.
"""
import argparse
import random
import sys
from pathlib import Path

import numpy as np
import torch

import aecnet as A
from sim import SR, RealEcho

OCT = [125, 250, 500, 1000, 2000, 4000, 8000]
ROOT = Path(__file__).resolve().parent
REC = ROOT.parent / "recordings" / "aec"


def bands(x):
    s = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2
    f = np.fft.rfftfreq(len(x), 1 / SR)
    return np.array([10 * np.log10(s[(f >= c / 2**0.5) & (f < c * 2**0.5)].sum() + 1e-20) for c in OCT])


def load(ckpt, dev):
    m = A.AecNet().to(dev).eval()
    st = torch.load(ckpt, map_location=dev, weights_only=False)
    m.load_state_dict(st["ema"], strict=False)
    return m


@torch.no_grad()
def run(m, mic, ref, dev):
    out, _, _ = m(torch.from_numpy(mic)[None].to(dev), torch.from_numpy(ref)[None].to(dev))
    return {h: m.stft.inverse(out[h][0])[0, :len(mic)].cpu().numpy() for h in out}


def rd(p):
    raw = Path(p).read_bytes()
    ch = int.from_bytes(raw[22:24], "little")
    x = np.frombuffer(raw[44:], "<f4").astype(np.float32)
    return x.reshape(-1, ch) if ch > 1 else x[:, None]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpts", nargs="+")
    ap.add_argument("--crops", type=int, default=24)
    a = ap.parse_args()
    dev = torch.device("cuda")
    val = RealEcho(6 * SR, "val")
    rng = random.Random(0)
    crops = [val.crop(rng) for _ in range(a.crops)] if len(val) else []
    crops = [c for c in crops if c is not None]
    print(f"held-out real echo: {len(crops)} crops x 6 s from {len(val)} segments")
    take = "20261205-121613"
    tm = rd(REC / f"{take}-mic.wav")[:, 0]
    tr = rd(REC / f"{take}-ref.wav")
    tr = tr if tr.shape[1] == 2 else np.repeat(tr, 2, 1)
    n = min(len(tm), len(tr))
    tm, tr = tm[:n], (tr[:n].T * 10 ** (-31.37 / 20)).astype(np.float32).copy()
    S = lambda x, t0, t1: x[int(t0 * SR):int(t1 * SR)]
    hdr = " ".join(f"{c:>5}" for c in OCT)
    print(f"\n{'model':34} {'head':5} | real echo removed (dB) {hdr} | take: music removed {hdr} | voice-only | double-talk")
    for ck in a.ckpts:
        m = load(ck, dev)
        name = Path(ck).parent.name + "/" + Path(ck).stem.replace("ckpt-", "")
        res = {h: [] for h in ("voice", "clean")}
        for mic, ref in crops:
            y = run(m, mic, ref, dev)
            for h in y:
                res[h].append(bands(mic[SR:]) - bands(y[h][SR:]))
        y = run(m, tm, tr, dev)
        for h in ("voice", "clean"):
            er = np.mean(res[h], 0) if res[h] else np.full(len(OCT), np.nan)
            mus = bands(S(tm, 14, 40)) - bands(S(y[h], 14, 40))
            vo = bands(S(y[h], 48, 53.5)) - bands(S(tm, 48, 53.5))
            dt = bands(S(y[h], 59, 64.5)) - bands(S(tm, 59, 64.5))
            print(f"{name:34} {h:5} | {' ' * 23}" + " ".join(f"{v:5.1f}" for v in er) +
                  " | " + " " * 20 + " ".join(f"{v:5.1f}" for v in mus) +
                  f" | {np.mean(vo[1:6]):+5.1f} | " + " ".join(f"{v:+5.1f}" for v in dt[1:7]), flush=True)


if __name__ == "__main__":
    main()
