# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy"]
# ///
"""Quick mic sanity check: noise floor, voice level, speaker-echo level.

One continuous recording, phases cued by beeps through the speakers:
  1 beep  -> stay QUIET            (noise floor)
  2 beeps -> TALK normally         (gaming voice, callouts, laugh)
  3 beeps -> stay QUIET, pink noise plays through the speakers (echo pickup)
  long beep -> done

Usage: uv run scripts/mic_check.py [--source NODE] [--noise-db -20] [--label name]
"""
import argparse
import subprocess
import sys
import time
import wave
from datetime import datetime
from pathlib import Path

import numpy as np

SR = 48000
PHASE_S = 8.0
MARGIN_S = 0.75  # trimmed from each phase edge (cue/reaction slop)
ROOT = Path(__file__).resolve().parent.parent


def write_wav(path, x):
    x = np.clip(x, -1, 1)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((x * 32767).astype("<i2").tobytes())


def read_wav(path):
    with wave.open(str(path), "rb") as w:
        n, ch, sw = w.getnframes(), w.getnchannels(), w.getsampwidth()
        raw = w.readframes(n)
    if sw == 4:
        x = np.frombuffer(raw, "<i4").astype(np.float64) / 2**31
    elif sw == 2:
        x = np.frombuffer(raw, "<i2").astype(np.float64) / 2**15
    else:
        sys.exit(f"unexpected sample width {sw}")
    return x.reshape(-1, ch)


def beeps(k, long=False):
    t = np.arange(int(SR * (0.6 if long else 0.12))) / SR
    tone = 0.3 * np.sin(2 * np.pi * 880 * t) * np.hanning(len(t))
    gap = np.zeros(int(SR * 0.1))
    return np.concatenate([np.concatenate([tone, gap]) for _ in range(k)])


def pink_noise(seconds, rms_db, seed=0):
    n = int(SR * seconds)
    spec = np.fft.rfft(np.random.default_rng(seed).standard_normal(n))
    f = np.fft.rfftfreq(n, 1 / SR)
    spec[1:] /= np.sqrt(f[1:])
    spec[f < 40] = 0  # don't push the woofers below 40 Hz
    x = np.fft.irfft(spec, n)
    x *= 10 ** (rms_db / 20) / np.sqrt(np.mean(x**2))
    fade = int(0.05 * SR)
    x[:fade] *= np.linspace(0, 1, fade)
    x[-fade:] *= np.linspace(1, 0, fade)
    return x


def db(x):
    return 20 * np.log10(max(x, 1e-12))


def rms(x):
    return np.sqrt(np.mean(x**2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default=None, help="PipeWire source node (default: default source)")
    ap.add_argument("--noise-db", type=float, default=-20.0, help="pink noise RMS dBFS before sink volume")
    ap.add_argument("--label", default="")
    a = ap.parse_args()

    out = ROOT / "recordings" / "mic_check"
    out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S") + (f"-{a.label}" if a.label else "")
    rec_path = out / f"{stamp}.wav"
    tmp = out / ".cues"
    tmp.mkdir(exist_ok=True)
    for k in (1, 2, 3):
        write_wav(tmp / f"b{k}.wav", beeps(k))
    write_wav(tmp / "end.wav", beeps(1, long=True))
    write_wav(tmp / "noise.wav", pink_noise(PHASE_S, a.noise_db))

    cmd = ["pw-record", "--rate", str(SR), "--format", "s32", "--channels", "2"]
    if a.source:
        cmd += ["--target", a.source]
    rec = subprocess.Popen(cmd + [str(rec_path)])
    t0 = time.monotonic()
    time.sleep(0.5)

    def play(name):
        subprocess.run(["pw-play", str(tmp / name)], check=True)

    marks = {}
    for phase, cue in (("silence", "b1.wav"), ("voice", "b2.wav"), ("echo", "b3.wav")):
        print(f">>> {phase.upper()}", flush=True)
        play(cue)
        time.sleep(0.4)
        start = time.monotonic() - t0
        if phase == "echo":
            play("noise.wav")
        else:
            time.sleep(PHASE_S)
        marks[phase] = (start, time.monotonic() - t0)
    play("end.wav")
    time.sleep(0.3)
    rec.terminate()
    rec.wait()

    x = read_wav(rec_path)
    print(f"\nsaved {rec_path}  ({x.shape[0] / SR:.1f}s, {x.shape[1]}ch)")
    if x.shape[1] == 2:
        diff = db(rms(x[:, 0] - x[:, 1])) - db(rms(x[:, 0]))
        print(f"L/R difference: {diff:.1f} dB rel. L  (very negative = mono mic duplicated)")
    m = x[:, 0]
    print(f"overall peak: {db(np.max(np.abs(m))):.1f} dBFS"
          + ("   <-- CLIPPING" if np.max(np.abs(m)) > 0.99 else ""))

    res = {}
    for phase, (s, e) in marks.items():
        seg = m[int((s + MARGIN_S) * SR): int((e - MARGIN_S) * SR)]
        # 50 ms frame RMS -> robust level stats
        fr = seg[: len(seg) // 2400 * 2400].reshape(-1, 2400)
        frms = np.sqrt(np.mean(fr**2, axis=1))
        res[phase] = dict(rms=db(rms(seg)), p95=db(np.percentile(frms, 95)),
                          peak=db(np.max(np.abs(seg))))
        r = res[phase]
        print(f"  {phase:8s} RMS {r['rms']:6.1f}  loud-frames(p95) {r['p95']:6.1f}  peak {r['peak']:6.1f} dBFS")

    v, e, n = res["voice"], res["echo"], res["silence"]
    print(f"\nvoice over noise floor : {v['p95'] - n['rms']:5.1f} dB")
    print(f"echo over noise floor  : {e['rms'] - n['rms']:5.1f} dB")
    print(f"voice-to-echo (p95 vs RMS): {v['p95'] - e['rms']:5.1f} dB   <- position metric (higher = better)")


if __name__ == "__main__":
    main()
