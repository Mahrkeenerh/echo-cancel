# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy"]
# ///
"""Record mic + speaker reference while the user plays music at low / mid / high volume.

Cues (through the speakers):
  1 beep  -> music at LOW   (should already be playing)
  2 beeps -> switch to MID
  3 beeps -> switch to HIGH
  long beep -> done
Each segment is SEG_S long; only the middle (after SETTLE_S, before END_PAD_S) is analysed.
The sink volume is polled so we know what level was actually used.

Usage: uv run scripts/music_levels.py [--lead 8] [--seg 15] [--label name]
"""
import argparse
import re
import subprocess
import threading
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from mic_check import SR, beeps, db, read_wav, rms, write_wav

ROOT = Path(__file__).resolve().parent.parent
SETTLE_S = 5.0   # time to reach the knob / volume slider after the cue
END_PAD_S = 1.5  # ignore right before the next cue


def sink_volume_db():
    out = subprocess.run(["pactl", "get-sink-volume", "@DEFAULT_SINK@"],
                         capture_output=True, text=True).stdout
    m = re.search(r"(\d+)%\s*/\s*(-?[\d.]+|-inf) dB", out)
    return (int(m.group(1)), float(m.group(2)) if m.group(2) != "-inf" else -120.0) if m else (None, None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lead", type=float, default=8.0)
    ap.add_argument("--seg", type=float, default=15.0)
    ap.add_argument("--label", default="")
    a = ap.parse_args()

    out = ROOT / "recordings" / "music_levels"
    out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S") + (f"-{a.label}" if a.label else "")
    mic_p, ref_p = out / f"{stamp}-mic.wav", out / f"{stamp}-ref.wav"
    cues = out / ".cues"
    cues.mkdir(exist_ok=True)
    for k in (1, 2, 3):
        write_wav(cues / f"b{k}.wav", beeps(k))
    write_wav(cues / "end.wav", beeps(1, long=True))

    base = ["pw-record", "--rate", str(SR), "--format", "s32", "--channels", "2"]
    mic = subprocess.Popen(base + [str(mic_p)])
    ref = subprocess.Popen(base + ["-P", "{ stream.capture.sink=true }", str(ref_p)])
    t0 = time.monotonic()

    vols, stop = [], threading.Event()

    def poll():
        while not stop.is_set():
            vols.append((time.monotonic() - t0, *sink_volume_db()))
            time.sleep(0.25)

    threading.Thread(target=poll, daemon=True).start()

    print(f"lead-in {a.lead:.0f}s - start music at LOW now", flush=True)
    time.sleep(a.lead)
    marks = {}
    for name, cue in (("low", "b1.wav"), ("mid", "b2.wav"), ("high", "b3.wav")):
        print(f">>> {name.upper()}", flush=True)
        start = time.monotonic() - t0
        subprocess.run(["pw-play", str(cues / cue)], check=True)
        time.sleep(max(0.0, a.seg - (time.monotonic() - t0 - start)))
        marks[name] = (start, time.monotonic() - t0)
    subprocess.run(["pw-play", str(cues / "end.wav")], check=True)
    time.sleep(0.3)
    stop.set()
    for p in (mic, ref):
        p.terminate()
        p.wait()

    m = read_wav(mic_p)[:, 0]
    r = read_wav(ref_p).mean(axis=1)
    print(f"\nsaved {mic_p.name} / {ref_p.name}")
    print(f"{'seg':5s} {'vol%':>5s} {'voldB':>6s} {'ref RMS':>8s} {'mic RMS':>8s} {'mic p95':>8s} "
          f"{'mic peak':>8s} {'coupling':>9s}")
    for name, (s, e) in marks.items():
        a0, a1 = s + SETTLE_S, e - END_PAD_S
        i0, i1 = int(a0 * SR), int(a1 * SR)
        ms, rs = m[i0:i1], r[i0:i1]
        fr = ms[: len(ms) // 2400 * 2400].reshape(-1, 2400)
        p95 = db(np.percentile(np.sqrt(np.mean(fr**2, axis=1)), 95))
        vv = [v for t, v, _ in vols if a0 <= t <= a1 and v is not None]
        vd = [d for t, _, d in vols if a0 <= t <= a1 and d is not None]
        vtxt = f"{min(vv)}-{max(vv)}" if vv and min(vv) != max(vv) else (str(vv[0]) if vv else "?")
        # coupling = mic level relative to the (pre-volume) reference
        print(f"{name:5s} {vtxt:>5s} {np.mean(vd) if vd else float('nan'):6.1f} {db(rms(rs)):8.1f} "
              f"{db(rms(ms)):8.1f} {p95:8.1f} {db(np.max(np.abs(ms))):8.1f} "
              f"{db(rms(ms)) - db(rms(rs)):9.1f}")


if __name__ == "__main__":
    main()
