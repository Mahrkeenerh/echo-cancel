"""'All' mode: adaptive removal of steady tones (fan/PSU hum, coil whine), everything else passes untouched.

Detection (every 1 s, causal, last 8 s of audio): narrow spectral peaks (>= 10 dB above the local spectral
median, 40 Hz - 16 kHz) that are present in >= 80 % of the 1-s sub-spectra with a stable level (std < 3 dB).
Removal: a narrow IIR notch per active tone (bandwidth 2-8 Hz), cross-faded over 50 ms when the tone set changes.
Zero look-ahead; the notches add only their own (tiny) group delay.

    uv run python dehum.py <take>        -> recordings/aec/variants/<take>/all-dehum.wav  (+ prints tones)
"""
import sys
from pathlib import Path

import numpy as np
from scipy.signal import iirnotch, lfilter, lfilter_zi

SR = 48000
NSEG = 16384  # 2.9 Hz resolution


class Dehum:
    def __init__(self, hist_s=8.0, thr_db=10.0, persist=0.8, std_db=3.0, fmin=40.0, fmax=16000.0):
        self.hist = np.zeros(0)
        self.hist_n = int(hist_s * SR)
        self.thr, self.persist, self.std = thr_db, persist, std_db
        self.f = np.fft.rfftfreq(NSEG, 1 / SR)
        self.band = (self.f >= fmin) & (self.f <= fmax)
        self.win = np.hanning(NSEG)
        self.subspecs = []  # last 8 one-second spectra (dB)
        self.tones = {}     # bin -> [b, a, zi]
        self.log = []

    def _spec(self, x):
        n = len(x) // (NSEG // 2) - 1
        if n < 1:
            return None
        P = np.mean([np.abs(np.fft.rfft(x[i * NSEG // 2: i * NSEG // 2 + NSEG] * self.win)) ** 2 for i in range(n)], 0)
        return 10 * np.log10(P + 1e-20)

    def _detect(self):
        if len(self.subspecs) < 4:
            return set()
        S = np.array(self.subspecs)  # [k, F]
        found = []
        for s in S:
            med = np.array([np.median(s[max(0, i - 40): i + 40]) for i in range(0, len(s))]) if False else None
        # local median via sliding window on the mean spectrum (cheap approximation)
        mean = S.mean(0)
        k = 41
        pad = np.pad(mean, k // 2, mode="edge")
        from numpy.lib.stride_tricks import sliding_window_view
        locmed = np.median(sliding_window_view(pad, k), axis=1)
        cand = np.where(self.band & (mean - locmed > self.thr))[0]
        cand = [i for i in cand if mean[i] == mean[max(0, i - 3): i + 4].max()]
        for i in cand:
            above = S[:, i] - locmed[i] > self.thr * 0.7
            if above.mean() >= self.persist and S[:, i].std() < self.std and mean[i] > -110:
                found.append(i)
        return set(found)

    def process(self, x):
        """Process a block (1 s recommended). Returns filtered block."""
        self.hist = np.concatenate([self.hist, x])[-self.hist_n:]
        sp = self._spec(x)
        if sp is not None:
            self.subspecs = (self.subspecs + [sp])[-int(self.hist_n / SR):]
        want = self._detect()
        old = dict(self.tones)
        for i in want - set(old):
            f0 = self.f[i]
            bw = float(np.clip(f0 / 400, 2.0, 8.0))
            b, a = iirnotch(f0, f0 / bw, SR)
            self.tones[i] = [b, a, lfilter_zi(b, a) * 0.0]
        for i in set(old) - want:
            del self.tones[i]
        if want != set(old):
            self.log.append((round(len(self.log) + 1), sorted(round(self.f[i], 1) for i in want)))

        def run(tones, y, keep_state):
            for i, (b, a, zi) in tones.items():
                y, zf = lfilter(b, a, y, zi=zi)
                if keep_state:
                    tones[i][2] = zf
            return y

        y_new = run(self.tones, x.copy(), True)
        if old.keys() != self.tones.keys():
            y_old = run({i: [v[0], v[1], v[2]] for i, v in old.items()}, x.copy(), False)
            n = min(len(x), int(0.05 * SR))
            r = np.ones(len(x)); r[:n] = np.linspace(0, 1, n)
            return y_old * (1 - r) + y_new * r
        return y_new


def main():
    take = sys.argv[1]
    rec = Path(__file__).resolve().parents[1] / "recordings" / "aec"
    raw = (rec / f"{take}-mic.wav").read_bytes()
    ch = int.from_bytes(raw[22:24], "little")
    x = np.frombuffer(raw[44:], "<f4").astype(np.float64)
    x = x if ch == 1 else x.reshape(-1, ch)[:, 0]
    d = Dehum()
    out = np.concatenate([d.process(x[i: i + SR]) for i in range(0, len(x), SR)])
    sec = 0
    for i in range(0, len(x), SR):
        pass
    print(f"{take}: tone-set changes: {len(d.log)}; final tones (Hz): {sorted(round(d.f[i], 1) for i in d.tones)}")
    for j, (_, t) in enumerate(d.log[:12]):
        print(f"   change {j + 1}: {t}")
    o = out.astype("<f4")
    n = o.nbytes
    hdr = (b"RIFF" + (36 + n).to_bytes(4, "little") + b"WAVEfmt " + (16).to_bytes(4, "little") + (3).to_bytes(2, "little")
           + (1).to_bytes(2, "little") + SR.to_bytes(4, "little") + (SR * 4).to_bytes(4, "little") + (4).to_bytes(2, "little")
           + (32).to_bytes(2, "little") + b"data" + n.to_bytes(4, "little"))
    p = rec / "variants" / take / "all-dehum.wav"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(hdr + o.tobytes())


if __name__ == "__main__":
    main()
