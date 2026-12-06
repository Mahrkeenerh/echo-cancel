# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy", "scipy"]
# ///
"""Sweep AEC3 configs offline on a recorded take.

    uv run aec/offline/sweep.py 20261205-121613 --music 12.5 40.5 --voice 47.5 54

Builds a synthetic double-talk take (voice-only segment mixed into the music-only segment ->
clean voice known exactly), runs every variant on it and on the real take, prints metrics and
writes the outputs as extra tracks the live page player shows:
recordings/aec/variants/<take>/<variant>.wav
"""
import argparse
import subprocess
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parents[2]
REC = ROOT / "recordings" / "aec"
TOOL = Path(__file__).resolve().parent / "aec3_offline"
SR = 48000

DN = ["dn.snr=10", "dn.trigger=4", "dn.enr=0.5"]          # enter "near-end dominant" state much easier
HF = ["nt.hf.et=0.3", "nt.hf.es=0.4"]                     # high bands as transparent as low bands
SOFT = ["nt.lf.et=0.6", "nt.lf.es=0.8", "nt.hf.et=0.4", "nt.hf.es=0.6"]
VARIANTS = {
    "default": [],
    "linear": None,                       # linear filter only (no suppressor), 16 kHz
    "nearend": DN,
    "hf-transp": HF,
    "nearend+hf": DN + HF,
    "soft": SOFT,
    "soft+nearend": SOFT + DN,
}


def rd(p):
    return np.fromfile(p, "<f4", offset=44).astype(np.float64)


def wr(p, x, sr=SR):
    x = np.asarray(x, "<f4")
    n = x.nbytes
    hdr = (b"RIFF" + (36 + n).to_bytes(4, "little") + b"WAVEfmt " + (16).to_bytes(4, "little")
           + (3).to_bytes(2, "little") + (1).to_bytes(2, "little") + sr.to_bytes(4, "little")
           + (sr * 4).to_bytes(4, "little") + (4).to_bytes(2, "little") + (32).to_bytes(2, "little")
           + b"data" + n.to_bytes(4, "little"))
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(hdr + x.tobytes())


def lag_of(x, y, max_lag=SR // 2):
    n = min(len(x), len(y), SR * 30)
    nfft = 1 << (2 * n - 1).bit_length()
    c = np.fft.irfft(np.fft.rfft(x[:n], nfft) * np.conj(np.fft.rfft(y[:n], nfft)), nfft)
    c = np.concatenate([c[-max_lag:], c[: max_lag + 1]])
    return int(np.argmax(np.abs(c)) - max_lag)


def run(mic_p, ref_p, name, args, tmp):
    out, lin = tmp / f"{name}.out.wav", tmp / f"{name}.lin.wav"
    subprocess.run([str(TOOL), str(mic_p), str(ref_p), str(out), str(lin), *(args or [])], check=True)
    if args is None:  # linear: 16 kHz -> 48 kHz
        y = resample_poly(rd(lin), 3, 1)
    else:
        y = rd(out)
    return y


OCT = [250, 500, 1000, 2000, 4000, 8000]


def band_db(x, sr=SR):
    spec = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2
    f = np.fft.rfftfreq(len(x), 1 / sr)
    return np.array([10 * np.log10(spec[(f >= c / 2**0.5) & (f < c * 2**0.5)].sum() + 1e-20) for c in OCT])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("take")
    ap.add_argument("--music", type=float, nargs=2, required=True)
    ap.add_argument("--voice", type=float, nargs=2, required=True)
    a = ap.parse_args()

    mic, ref = rd(REC / f"{a.take}-mic.wav"), rd(REC / f"{a.take}-ref.wav")
    s = lambda x, t0, t1: x[int(t0 * SR): int(t1 * SR)]
    m_mus, r_mus, v = s(mic, *a.music), s(ref, *a.music), s(mic, *a.voice)
    # synthetic double-talk: voice at 10 s and 19 s into the music
    truth = np.zeros_like(m_mus)
    starts = [10.0, 19.0]
    for t in starts:
        i = int(t * SR)
        truth[i: i + len(v)] += v[: len(truth) - i]
    syn = "synthetic-dt"
    wr(REC / f"{syn}-mic.wav", m_mus + truth)
    wr(REC / f"{syn}-ref.wav", r_mus)
    wr(REC / f"{syn}-truth.wav", truth)
    wr(REC / f"{syn}-music.wav", m_mus)
    tmp = REC / "variants" / ".tmp"
    tmp.mkdir(parents=True, exist_ok=True)

    vd = len(v) / SR
    voice_win = [(t + 0.3, t + vd - 0.3) for t in starts]
    echo_win = [(3.0, 9.5), (17.0, 18.8)]
    print(f"synthetic take: {len(truth)/SR:.1f} s, voice at {starts}, {vd:.1f} s each\n")
    print(f"{'variant':14} {'ERLE':>6} {'resid':>6} | voice change in double-talk per octave (dB)")
    print(f"{'':14} {'dB':>6} {'dBFS':>6} | " + " ".join(f"{c:>6}" for c in OCT))
    tv = np.concatenate([s(truth, *w) for w in voice_win])
    tb = band_db(tv)
    for name, args in VARIANTS.items():
        # music only -> echo reduction; music + voice -> voice change
        y_mus = run(REC / f"{syn}-music.wav", REC / f"{syn}-ref.wav", name + ".mus", args, tmp)
        y_dt = run(REC / f"{syn}-mic.wav", REC / f"{syn}-ref.wav", name + ".dt", args, tmp)
        lag = lag_of(y_dt, m_mus + truth)
        y_mus, y_dt = y_mus[max(lag, 0):], y_dt[max(lag, 0):]
        e_in = np.concatenate([s(m_mus, *w) for w in echo_win])
        e_out = np.concatenate([s(y_mus, *w) for w in echo_win])
        bp = lambda x: band_db(x)[:5]  # 250..4k
        p = lambda x: 10 * np.log10(np.sum(10 ** (bp(x) / 10)) / len(x))
        erle = p(e_in) - p(e_out)
        resid = 10 * np.log10(np.mean(e_out**2) + 1e-20)
        yv = np.concatenate([s(y_dt, *w) for w in voice_win])
        d = band_db(yv) - tb
        print(f"{name:14} {erle:6.1f} {resid:6.1f} | " + " ".join(f"{x:+6.1f}" for x in d))
        wr(REC / "variants" / syn / f"{name}.wav", y_dt)
        # real take
        y_real = run(REC / f"{a.take}-mic.wav", REC / f"{a.take}-ref.wav", name + ".real", args, tmp)
        wr(REC / "variants" / a.take / f"{name}.wav", y_real)
    for f in tmp.iterdir():
        f.unlink()
    tmp.rmdir()
    print("\n(music-only echo in: 250 Hz–4 kHz band; voice change: + = residual echo on top, − = voice cut)")


if __name__ == "__main__":
    main()
