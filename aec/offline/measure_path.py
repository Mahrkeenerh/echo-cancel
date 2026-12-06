# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy", "scipy"]
# ///
"""Measure the speaker -> mic path: sweeps (L, R, both; each twice) + steady pink noise.

    uv run aec/offline/measure_path.py [--level -20]     (~45 s, plays through the speakers)

Records the mic and the stereo sink monitor (the reference) in parallel and reports:
  - impulse response delay/length per speaker (deconvolved against the *recorded* reference),
  - harmonic distortion (Farina: harmonics land at negative time in the deconvolution),
  - repeatability between the two identical sweeps (time variance / clock jitter),
  - coherence ref -> mic with steady pink noise (no dynamics in the signal itself).
Raw audio -> recordings/path/<stamp>-{mic,ref,stim}.wav
"""
import argparse
import subprocess
import threading
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.signal import coherence, fftconvolve

SR = 48000
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "recordings" / "path"
MIC = "alsa_input.usb-HP__Inc_HyperX_SoloCast_2_C1W6271NX9-00.analog-stereo"
SINK = "alsa_output.pci-0000_0c_00.4.analog-stereo"
F1, F2, T = 40.0, 20000.0, 5.0


def ess():
    t = np.arange(int(T * SR)) / SR
    k = np.log(F2 / F1)
    x = np.sin(2 * np.pi * F1 * T / k * (np.exp(t * k / T) - 1))
    fade = int(0.02 * SR)
    x[:fade] *= np.linspace(0, 1, fade)
    x[-fade:] *= np.linspace(1, 0, fade)
    inv = x[::-1] * np.exp(-t * k / T)  # amplitude-compensated inverse filter
    inv /= np.max(np.abs(fftconvolve(x, inv)))
    return x, inv


def pink(n, seed=0):
    spec = np.fft.rfft(np.random.default_rng(seed).standard_normal(n))
    f = np.fft.rfftfreq(n, 1 / SR)
    spec[1:] /= np.sqrt(f[1:])
    spec[f < 40] = 0
    x = np.fft.irfft(spec, n)
    return x / np.sqrt(np.mean(x**2))


def wr(p, x):
    x = np.asarray(x, "<f4")
    ch = 1 if x.ndim == 1 else x.shape[1]
    n = x.nbytes
    hdr = (b"RIFF" + (36 + n).to_bytes(4, "little") + b"WAVEfmt " + (16).to_bytes(4, "little")
           + (3).to_bytes(2, "little") + ch.to_bytes(2, "little") + SR.to_bytes(4, "little")
           + (SR * 4 * ch).to_bytes(4, "little") + (4 * ch).to_bytes(2, "little") + (32).to_bytes(2, "little")
           + b"data" + n.to_bytes(4, "little"))
    p.write_bytes(hdr + x.tobytes())


def record(dev, ch, out, stop):
    p = subprocess.Popen(["parec", "--raw", "--format=float32le", f"--rate={SR}", f"--channels={ch}",
                          "--latency-msec=10", "-d", dev], stdout=subprocess.PIPE)
    while not stop.is_set():
        out.append(p.stdout.read(4800 * 4 * ch))
    p.kill()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--level", type=float, default=-20.0, help="stimulus RMS-ish level, dBFS")
    a = ap.parse_args()
    g = 10 ** (a.level / 20)
    x, inv = ess()
    gap = np.zeros(int(1.5 * SR))
    z = np.zeros_like(x)
    segs, plan = [], []
    for name, l, r in [("L", 1, 0), ("R", 0, 1), ("both", 1, 1)]:
        for rep in range(2):
            plan.append((f"sweep-{name}-{rep}", sum(len(s) for s in segs)))
            segs.append(np.stack([x * l, x * r], 1) * g * 1.4)
            segs.append(np.stack([gap, gap], 1))
    pn = pink(int(8 * SR)) * g
    plan.append(("pink-both", sum(len(s) for s in segs)))
    segs.append(np.stack([pn, pn], 1))
    segs.append(np.stack([gap, gap], 1))
    stim = np.concatenate([np.zeros((SR, 2))] + segs)
    for i in range(len(plan)):
        plan[i] = (plan[i][0], plan[i][1] + SR)

    mic_buf, ref_buf, stop = [], [], threading.Event()
    th = [threading.Thread(target=record, args=(MIC, 1, mic_buf, stop)),
          threading.Thread(target=record, args=(SINK + ".monitor", 2, ref_buf, stop))]
    for t in th:
        t.start()
    time.sleep(0.5)
    print(f"playing {len(stim)/SR:.0f} s of sweeps + pink noise at {a.level} dBFS …")
    subprocess.run(["pacat", "--raw", "--format=float32le", f"--rate={SR}", "--channels=2",
                    "--client-name=EchoCancel path", "-d", SINK], input=stim.astype("<f4").tobytes(), check=True)
    time.sleep(1.0)
    stop.set()
    for t in th:
        t.join()
    mic = np.frombuffer(b"".join(mic_buf), "<f4").astype(float)
    ref = np.frombuffer(b"".join(ref_buf), "<f4").astype(float)
    ref = ref[: len(ref) // 2 * 2].reshape(-1, 2)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    OUT.mkdir(parents=True, exist_ok=True)
    wr(OUT / f"{stamp}-mic.wav", mic)
    wr(OUT / f"{stamp}-ref.wav", ref)
    wr(OUT / f"{stamp}-stim.wav", stim)
    analyse(mic, ref, stim, plan, inv, len(x))


def analyse(mic, ref, stim, plan, inv, nx):
    # locate stimulus in the reference (monitor), then mic relative to the reference
    refm = ref.mean(1)
    stm = stim.mean(1)
    n = min(len(refm), SR * 20)
    c = fftconvolve(refm[:n], stm[: SR * 10][::-1], "full")
    off_ref = int(np.argmax(np.abs(c)) - (SR * 10 - 1))
    print(f"\nreference starts {off_ref/SR:.3f} s into its recording")
    irs = {}
    print(f"\n{'segment':14} {'delay*ms':>8} {'peak dB':>8} {'THD2 dB':>8} {'THD3 dB':>8} {'IR >50ms':>9}")
    for name, s0 in plan:
        if not name.startswith("sweep"):
            continue
        i0 = off_ref + s0
        seg_m = mic[i0 - SR // 2: i0 + nx + SR]  # mic relative to the reference's timeline
        # deconvolve the mic with the inverse sweep
        h = fftconvolve(seg_m, inv)
        lin0 = nx - 1 + SR // 2  # index where zero-lag would be
        lo = lin0 - SR // 4  # streams start at different times: search +-250 ms (harmonics sit >0.5 s earlier)
        k = lo + np.argmax(np.abs(h[lo: lin0 + SR // 4]))
        delay = (k - lin0) / SR * 1000
        peak = 20 * np.log10(np.abs(h[k]) + 1e-12)
        ir = h[k - 200: k + int(0.5 * SR)]
        e = np.cumsum(ir[::-1] ** 2)[::-1]
        tail = 10 * np.log10(e[200 + int(0.05 * SR)] / e[0])
        # harmonic impulses at -T*ln(n)/ln(F2/F1)
        def harm(nh):
            dt = T * np.log(nh) / np.log(F2 / F1)
            j = int(k - dt * SR)
            w = h[j - 400: j + 2400]
            return 10 * np.log10(np.sum(w**2) / np.sum(h[k - 400: k + 2400] ** 2) + 1e-20)
        print(f"{name:14} {delay:8.2f} {peak:8.1f} {harm(2):8.1f} {harm(3):8.1f} {tail:9.1f}")
        irs[name] = h[k - 2000: k + int(0.4 * SR)]
    print("(*delay includes the unknown start offset between the two recordings: compare rows, not absolutes)")
    print("\nrepeatability (same sweep twice): residual after subtracting the 2 IRs, dB rel. IR energy")
    for spk in ("L", "R", "both"):
        a, b = irs[f"sweep-{spk}-0"], irs[f"sweep-{spk}-1"]
        m = min(len(a), len(b))
        # sub-sample shift via cross-correlation of the early part
        A, B = np.fft.rfft(a[:m]), np.fft.rfft(b[:m])
        xc = np.fft.irfft(A * np.conj(B), m)
        sh = int(np.argmax(xc)); sh = sh - m if sh > m // 2 else sh
        res = 10 * np.log10(np.sum((a[:m] - b[:m]) ** 2) / np.sum(a[:m] ** 2))
        print(f"  {spk:5} shift {sh:+d} samples, residual {res:6.1f} dB (lower = more stable; -20 dB ~ 20 dB max ERLE)")
    # coherence with steady pink noise
    name, s0 = plan[-1]
    i0 = off_ref + s0 + SR
    m_ = mic[i0: i0 + 6 * SR]
    r_ = ref[i0: i0 + 6 * SR].mean(1)
    f, C = coherence(r_, m_, SR, nperseg=8192)
    print("\npink noise coherence ref -> mic (ERLE max = -10log(1-C)):")
    for lo, hi in [(150, 300), (300, 600), (600, 1200), (1200, 2500), (2500, 5000), (5000, 8000)]:
        cc = C[(f >= lo) & (f < hi)].mean()
        print(f"  {lo:5}-{hi:<5} C={cc:.3f}  {-10*np.log10(1-cc+1e-9):5.1f} dB")


if __name__ == "__main__":
    main()
