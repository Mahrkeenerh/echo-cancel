"""Double-talk scoring on the synthetic take (user's real voice clip mixed into real music echo; clean voice known).

    uv run python eval_dt.py runs/preB/ckpt-0070000.pt [...] [--head voice]

Prints echo removed per octave (music-only parts), voice level change per octave during double-talk, and the
residual vs. the clean voice (gain-compensated; lower = cleaner). DTLN-aec is scored as a reference line.
"""
import argparse
from pathlib import Path

import numpy as np
import torch

import aecnet as A

SR = 48000
REC = Path(__file__).resolve().parents[1] / "recordings" / "aec"
OCT = [250, 500, 1000, 2000, 4000, 8000]
VW = [(10.3, 16.2), (19.3, 25.2)]
EW = [(3, 9.5), (17, 18.8), (26, 27.8)]


def rd(p):
    raw = Path(p).read_bytes()
    ch = int.from_bytes(raw[22:24], "little")
    x = np.frombuffer(raw[44:], "<f4").astype(np.float32)
    return x.reshape(-1, ch) if ch > 1 else x[:, None]


def bdb(x):
    s = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2
    f = np.fft.rfftfreq(len(x), 1 / SR)
    return np.array([10 * np.log10(s[(f >= c / 2**0.5) & (f < c * 2**0.5)].sum() + 1e-20) for c in OCT])


S = lambda x, a, b: x[int(a * SR):int(b * SR)]


def score(y, mic, truth, name):
    tb = bdb(np.concatenate([S(truth, *w) for w in VW]))
    eb = bdb(np.concatenate([S(mic, *w) for w in EW]))
    er = eb - bdb(np.concatenate([S(y, *w) for w in EW]))
    vc = bdb(np.concatenate([S(y, *w) for w in VW])) - tb
    yv = np.concatenate([S(y, *w) for w in VW])
    tv = np.concatenate([S(truth, *w) for w in VW])
    g = np.dot(yv, tv) / np.dot(tv, tv)
    err = 10 * np.log10(np.sum((yv - g * tv) ** 2) / np.sum((g * tv) ** 2))
    print(f"{name:28} echo removed " + " ".join(f"{v:5.1f}" for v in er) +
          " | voice change in DT " + " ".join(f"{v:+5.1f}" for v in vc) + f" | residual vs clean voice {err:6.1f} dB", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpts", nargs="*")
    ap.add_argument("--head", default="voice")
    a = ap.parse_args()
    mic = rd(REC / "synthetic-dt-mic.wav")[:, 0]
    truth = rd(REC / "synthetic-dt-truth.wav")[:, 0]
    ref = rd(REC / "synthetic-dt-ref.wav")
    ref = np.repeat(ref, 2, 1) if ref.shape[1] == 1 else ref
    n = min(len(mic), len(ref))
    mic, truth = mic[:n], truth[:n]
    ref = (ref[:n].T * 10 ** (-31.37 / 20)).astype(np.float32).copy()
    print(f"{'':28} octaves {OCT}")
    dev = torch.device("cuda")
    for ck in a.ckpts:
        m = A.AecNet().to(dev).eval()
        m.load_state_dict(torch.load(ck, map_location=dev, weights_only=False)["ema"], strict=False)
        with torch.no_grad():
            out, _, _ = m(torch.from_numpy(mic)[None].to(dev), torch.from_numpy(ref)[None].to(dev), heads=(a.head,))
        y = m.stft.inverse(out[a.head][0])[0, :n].cpu().numpy()
        score(y, mic, truth, f"{Path(ck).parent.name}/{Path(ck).stem[5:]} {a.head}")
    d = REC / "variants" / "synthetic-dt" / "old" / "dtln512.wav"
    d = d if d.exists() else REC / "variants" / "synthetic-dt" / "dtln512.wav"
    if d.exists():
        y = rd(d)[:, 0]
        c = np.fft.irfft(np.fft.rfft(y[:n], 1 << 22) * np.conj(np.fft.rfft(mic, 1 << 22)), 1 << 22)
        L = int(np.argmax(np.abs(np.concatenate([c[-12000:], c[:12001]])))) - 12000
        y = y[L:] if L > 0 else np.concatenate([np.zeros(-L), y])
        score(np.pad(y, (0, max(0, n - len(y))))[:n], mic, truth, "dtln512 (reference)")


if __name__ == "__main__":
    main()
