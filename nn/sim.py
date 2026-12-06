"""Training data: shard sampling (CPU workers) + on-the-fly acoustic simulation (GPU).

Mixture (all at 48 kHz, absolute levels similar to the real setup):
    mic = voice + echo + noise
    voice = near-end speech * h_mouth                    (target of the Voice head)
    noise = room noise * h_room + stationary mic floor    (Clean head target = voice + noise)
    echo  = speaker path(ref)                             (removed by both heads)
    ref   = far-end stereo signal *after* the sink volume (model input; what the monitor gives * volume)

Speaker path mimics the measured setup: two satellites (L/R, own RIRs, ~1-2 ms apart) + a separate
mono subwoofer branch below ~80-150 Hz with its own extra delay/gain (wireless sub), mild soft-clip
nonlinearity, long reverberant RIRs (RT60 0.25-0.9 s), and a slowly wandering fractional delay
(+-0..8 samples, the time variance that defeats linear AEC).
"""
from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import Dataset

SR = 48000
SHARDS = Path("/mnt/DataShare/Datasets/echocancel/shards")


class Shard:
    def __init__(self, name):
        self.idx = np.load(SHARDS / f"{name}.idx.npy")
        ch = 2 if name.startswith("music") else 1  # music shards are stereo
        self.ch = ch
        self.data = np.memmap(SHARDS / f"{name}.bin", dtype="<i2", mode="r").reshape(-1, ch)
        self.hours = self.data.shape[0] / SR / 3600

    def crop(self, n, rng):
        """Random n-frame excerpt (concatenating clips with short gaps if needed) -> float32 [n, ch]."""
        out, have = [], 0
        while have < n:
            s, L = self.idx[rng.randrange(len(self.idx))]
            take = min(L, n - have)
            off = rng.randrange(0, L - take + 1)
            out.append(np.asarray(self.data[s + off: s + off + take], dtype=np.float32) / 32768)
            have += take
            if have < n and rng.random() < 0.5:
                g = min(n - have, rng.randrange(SR // 10, SR))
                out.append(np.zeros((g, self.ch), np.float32)); have += g
        return np.concatenate(out)[:n]


ECHO_DIR = Path(__file__).resolve().parents[1] / "recordings" / "echo"
CHUNK = 600 * SR


class RealEcho:
    """Real speaker->mic echo from unattended sessions (recordings/echo/<session>/chunk-*.wav, 3 ch:
    mic, ref L, ref R; aligned). Returns (mic_echo [n], ref_post_volume [2, n]).
    split='train' uses everything except the last `val_min` minutes of each session; 'val' only those."""

    def __init__(self, n, split="train", val_min=20.0):
        self.n, self.segs = n, []
        for sess in sorted(ECHO_DIR.glob("*/events.jsonl")):
            d = sess.parent
            ev = [json.loads(l) for l in sess.read_text().splitlines() if l.strip()]
            chunks = sorted(d.glob("chunk-*.wav"))
            if not ev or not chunks:
                continue
            done = sum((c.stat().st_size - 44) // 12 for c in chunks[:-1])  # last chunk may still be written
            total = done if len(chunks) > 1 else 0
            cut = max(0, ev[-1]["end"] - int(val_min * 60 * SR))
            for e in ev:
                if e["kind"] == "silence" or e["end"] - e["start"] < n + SR:
                    continue
                if e["end"] > total:  # not fully flushed to a closed chunk yet
                    continue
                is_val = e["start"] >= cut
                if (split == "val") == is_val:
                    self.segs.append((d, e["start"], e["end"], e["vol_db"]))
        self.w = np.array([e - s for _, s, e, _ in self.segs], dtype=np.float64)
        self.w = self.w / self.w.sum() if len(self.w) else self.w
        self._mm = {}

    def __len__(self):
        return len(self.segs)

    def _chunk(self, d, k):
        key = (d, k)
        if key not in self._mm:
            self._mm[key] = np.memmap(d / f"chunk-{k:03d}.wav", dtype="<f4", mode="r", offset=44).reshape(-1, 3)
        return self._mm[key]

    def crop(self, rng):
        for _ in range(20):
            d, s, e, vol = self.segs[int(np.searchsorted(np.cumsum(self.w), rng.random()))]
            st = rng.randrange(s + SR // 2, e - self.n)  # skip the segment fade-in
            k = st // CHUNK
            if (st + self.n) // CHUNK != k:
                continue
            x = np.asarray(self._chunk(d, k)[st - k * CHUNK: st - k * CHUNK + self.n], np.float32)
            g = 10 ** (vol / 20)
            return x[:, 0].copy(), (x[:, 1:].T * g).copy()
        return None


class MixSource(Dataset):
    """Yields raw ingredients; the GPU simulator does the acoustics."""

    def __init__(self, seconds=3.0, steps=10**9, seed=0, split="train", names=None, p_real=0.0):
        self.names = names or {"speech": "speech", "noise": "noise", "music": "music"}
        self.n = int(seconds * SR)
        self.steps, self.seed, self.split = steps, seed, split
        self.p_real = p_real
        self.sh = None
        self.real = None
        self._real_t = 0.0

    def _open(self):
        self.sh = {k: Shard(v) for k, v in self.names.items()}
        self._real_t = 0.0  # loaded on first __getitem__

    def __len__(self):
        return self.steps

    def __getitem__(self, i):
        if self.sh is None:
            self._open()
        rng = random.Random((self.seed, i, self.split).__hash__())
        n, sh = self.n, self.sh
        voice = sh["speech"].crop(n, rng)[:, 0]
        # Near-end sounds. Clean mode keeps only EXTRA, transient sounds (clicks, taps, handling, other people
        # talking); constant background (fans, hum, room tone, music playing in the room) is removed like echo.
        nk = rng.choices(["noise", "music", "speech"], [0.78, 0.10, 0.12])[0]
        if nk == "noise":
            noise, keep = self._noise(sh["noise"], n, rng, want=None)
        elif nk == "music":
            noise, keep = sh["music"].crop(n, rng).mean(1), 0.0
        else:
            noise, keep = sh["speech"].crop(n, rng)[:, 0], 1.0
        # constant background bed under everything (removed by both heads)
        bg = self._noise(sh["noise"], n, rng, want=0.0)[0] if rng.random() < 0.6 else np.zeros(n, np.float32)
        # far end: >= 60 % contains speech (teammates), the case that needs the reference most
        kind = rng.choices(["music", "speech", "sfx", "music+speech", "music+sfx", "speech+sfx"],
                           [0.25, 0.30, 0.08, 0.20, 0.07, 0.10])[0]
        far = np.zeros((n, 2), np.float32)
        for k in kind.split("+"):
            if k == "music":
                x = sh["music"].crop(n, rng)
            else:
                m = (sh["speech"] if k == "speech" else sh["noise"]).crop(n, rng)[:, 0]
                pan = rng.uniform(-0.7, 0.7)
                x = np.stack([m * (1 - max(pan, 0)), m * (1 + min(pan, 0))], 1)
            x = x / (np.sqrt(np.mean(x**2)) + 1e-5) * 10 ** (rng.uniform(-6, 0) / 20)
            far += x
        rmic, rref, is_real = np.zeros(n, np.float32), np.zeros((2, n), np.float32), 0.0
        if self.p_real > 0 and time.time() - self._real_t > 600:  # pick up newly closed session chunks
            self._real_t = time.time()
            r = RealEcho(self.n, "train")
            self.real = r if len(r) else None
        if self.real is not None and rng.random() < self.p_real:
            r = self.real.crop(rng)
            if r is not None:
                rmic, rref = r
                is_real = 1.0
        return (torch.from_numpy(voice), torch.from_numpy(noise), torch.tensor(keep), torch.from_numpy(bg),
                torch.from_numpy(far.T.copy()), torch.from_numpy(rmic), torch.from_numpy(rref), torch.tensor(is_real))

    @staticmethod
    def spread(x):
        f = x[: len(x) // 960 * 960].reshape(-1, 960)
        e = 10 * np.log10((f**2).mean(1) + 1e-10)
        return np.percentile(e, 95) - np.percentile(e, 50)

    def _noise(self, shard, n, rng, want=None):
        """Noise crop classified by level spread: < 5 dB -> stationary (keep=0), > 10 dB -> transient (keep=1).
        want=0/1 forces a class (re-draws), None accepts either clear class."""
        for _ in range(40):
            x = shard.crop(n, rng)[:, 0]
            sp = self.spread(x)
            k = 0.0 if sp < 5 else (1.0 if sp > 10 else None)
            if k is not None and (want is None or k == want):
                return x, k
        return x, (0.0 if want is None else want)


# ----------------------------------------------------------------------------------------------
# GPU acoustics
# ----------------------------------------------------------------------------------------------
def fftconv(x, h):
    """x [B, N], h [B, L] -> [B, N] (causal, truncated)."""
    n = x.shape[-1] + h.shape[-1]
    nf = 1 << (n - 1).bit_length()
    y = torch.fft.irfft(torch.fft.rfft(x, nf) * torch.fft.rfft(h, nf), nf)
    return y[..., : x.shape[-1]]


def u(B, lo, hi, dev):
    return torch.rand(B, device=dev) * (hi - lo) + lo


def rms_db(x):
    return 10 * torch.log10(x.pow(2).flatten(1).mean(1) + 1e-12)


def set_db(x, db):
    g = 10 ** ((db - rms_db(x)) / 20)
    return x * g.view(-1, *([1] * (x.dim() - 1)))


def band_noise(B, n, dev, cut_lo=None, cut_hi=None):
    w = torch.randn(B, n, device=dev)
    if cut_lo is None and cut_hi is None:
        return w
    W = torch.fft.rfft(w)
    f = torch.fft.rfftfreq(n, 1 / SR, device=dev)
    m = torch.ones_like(f)
    if cut_lo is not None:
        m = m * (f >= cut_lo)
    if cut_hi is not None:
        m = m * (f < cut_hi)
    return torch.fft.irfft(W * m, n)


def synth_rir(B, dev, rt60_lo, rt60_hi, length, delay_lo_ms, delay_hi_ms, drr_lo, drr_hi):
    """Direct path + sparse early reflections + frequency-dependent exponential noise tail."""
    t = torch.arange(length, device=dev) / SR
    rt = u(B, rt60_lo, rt60_hi, dev)
    d0 = (u(B, delay_lo_ms, delay_hi_ms, dev) * SR / 1000).long()
    h = torch.zeros(B, length, device=dev)
    # tail: 4 bands with RT60 falling towards high frequencies
    tail = torch.zeros(B, length, device=dev)
    edges = [(None, 500), (500, 2000), (2000, 6000), (6000, None)]
    for j, (lo, hi) in enumerate(edges):
        rtj = rt * (1.15 - 0.15 * j * u(B, 0.8, 1.6, dev))
        env = torch.exp(-6.9 * t[None] / rtj[:, None])  # -60 dB at RT60
        tail += band_noise(B, length, dev, lo, hi) * env * 10 ** (u(B, -3, 3, dev)[:, None] / 20)
    onset = (d0 + (u(B, 1, 6, dev) * SR / 1000).long())
    ramp = torch.clamp((torch.arange(length, device=dev)[None] - onset[:, None]) / (0.004 * SR), 0, 1)
    tail = tail * ramp
    tail = tail / (tail.pow(2).sum(1, keepdim=True).sqrt() + 1e-9)
    # direct + early reflections
    direct = torch.zeros(B, length, device=dev)
    direct[torch.arange(B), d0.clamp(max=length - 1)] = 1.0
    for _ in range(6):
        dd = (d0 + (u(B, 1, 25, dev) * SR / 1000).long()).clamp(max=length - 1)
        direct[torch.arange(B), dd] += u(B, -0.6, 0.6, dev)
    drr = u(B, drr_lo, drr_hi, dev)  # direct-to-reverberant ratio, dB
    h = direct / (direct.pow(2).sum(1, keepdim=True).sqrt() + 1e-9) + tail * 10 ** (-drr[:, None] / 20)
    return h


def frac_delay_wander(x, max_samples, dev):
    """Slowly time-varying fractional delay (random walk, 0.2-5 Hz) via linear interpolation. x [B, N]."""
    B, N = x.shape
    if max_samples <= 0:
        return x
    k = 64  # control points every k*... samples
    ctrl = torch.randn(B, N // 2400 + 2, device=dev).cumsum(1)  # control every 50 ms
    ctrl = ctrl - ctrl.mean(1, keepdim=True)
    ctrl = ctrl / (ctrl.abs().amax(1, keepdim=True) + 1e-6) * (torch.rand(B, 1, device=dev) * max_samples)
    d = F.interpolate(ctrl[:, None], size=N, mode="linear", align_corners=True)[:, 0]
    pos = torch.arange(N, device=dev)[None].float() - d
    i0 = pos.floor().clamp(0, N - 2)
    fr = (pos - i0).clamp(0, 1)
    i0 = i0.long()
    return x.gather(1, i0) * (1 - fr) + x.gather(1, i0 + 1) * fr


def lowpass(x, fc):
    """Brick-ish lowpass per batch item: x [B, N], fc [B]."""
    X = torch.fft.rfft(x)
    f = torch.fft.rfftfreq(x.shape[-1], 1 / SR, device=x.device)
    m = 1 / (1 + (f[None] / fc[:, None]) ** 8)  # ~48 dB/oct Butterworth magnitude
    return torch.fft.irfft(X * m, x.shape[-1])


@torch.no_grad()
def simulate(voice, noise, keep, bg, far, p=None, real=None):
    """voice/noise [B,N], far [B,2,N] on GPU -> dict(mic, ref, voice, noise, echo).
    real = (mic_echo [B,N], ref [B,2,N], is_real [B]): items with is_real=1 use the recorded echo + reference
    (from this room) instead of the simulated speaker path; a random common gain (+-6 dB) plus +-3 dB echo-only
    jitter (speaker knob) is applied."""
    dev = voice.device
    B, N = voice.shape
    p = p or {}
    pad = SR  # simulate with 1 s pre-roll so reverb tails/onsets are steady, then cut
    far = F.pad(far, (pad, 0))
    # ---- far end / reference (post-volume level, like monitor * sink gain) ----
    ref = set_db(far, u(B, -62, -30, dev))
    # ---- speaker path ----
    drive = 10 ** (u(B, 0, 12, dev) / 20)  # soft clip amount
    use_nl = (torch.rand(B, device=dev) < 0.7).float().view(B, 1, 1)
    peak = ref.abs().flatten(1).amax(1).view(B, 1, 1) + 1e-6
    xn = ref / peak
    xn = use_nl * torch.tanh(xn * drive.view(B, 1, 1)) / drive.view(B, 1, 1) + (1 - use_nl) * xn
    xn = xn * peak
    fc = u(B, 80, 150, dev)
    low = lowpass(xn.mean(1), fc)
    hiL, hiR = xn[:, 0] - low, xn[:, 1] - low
    L = int(0.9 * SR)
    hL = synth_rir(B, dev, 0.25, 0.9, L, 1.5, 12, -3, 10)
    hR = synth_rir(B, dev, 0.25, 0.9, L, 1.5, 12, -3, 10)
    hS = synth_rir(B, dev, 0.25, 0.9, L, 3, 45, -6, 6)  # sub: extra (wireless) latency
    sub_g = 10 ** (u(B, -8, 6, dev) / 20).view(B, 1)
    echo = fftconv(hiL, hL) + fftconv(hiR, hR) + sub_g * fftconv(low, hS)
    echo = frac_delay_wander(echo, p.get("wander", 8.0), dev)
    echo = echo[:, pad:]
    ref = ref[..., pad:]
    # absolute echo level at the mic (real: ~-55..-25 dBFS for game/music at 10-30 % volume); its ratio to the
    # reference level then varies widely too, the net sees both levels
    echo = set_db(echo, u(B, -62, -22, dev))
    # couple the reference level to the echo like the real room (measured: echo ~ ref_post_volume + 15..25 dB)
    ref = set_db(ref, rms_db(echo) - u(B, p.get("ref_lo", 10.0), p.get("ref_hi", 30.0), dev))
    # ---- near end ----
    hM = synth_rir(B, dev, 0.25, 0.9, L, 0.8, 2.5, 4, 16)  # mouth 30-80 cm: strong direct path
    v = fftconv(F.pad(voice, (pad, 0)), hM)[:, pad:]
    v = set_db(v, u(B, -42, -16, dev))
    hN = synth_rir(B, dev, 0.25, 0.9, L, 0.8, 8, -2, 12)
    nz = fftconv(F.pad(noise, (pad, 0)), hN)[:, pad:]
    nz = set_db(nz, u(B, -75, -30, dev))
    hB = synth_rir(B, dev, 0.25, 0.9, L, 1.0, 10, -4, 8)
    bgn = fftconv(F.pad(bg, (pad, 0)), hB)[:, pad:]
    bgn = set_db(bgn, u(B, -80, -50, dev)) * (bg.abs().amax(1, keepdim=True) > 0).float()
    floor = band_noise(B, N, dev, 20, None)
    tilt = torch.fft.rfftfreq(N, 1 / SR, device=dev).clamp_min(20)
    floor = torch.fft.irfft(torch.fft.rfft(floor) * (tilt[None] / 1000) ** (-u(B, 0.5, 1.2, dev)[:, None] / 2), N)
    floor = set_db(floor, u(B, -88, -66, dev))
    if real is not None and float(real[2].sum()) > 0:
        rm, rr, isr = real
        gcom = 10 ** (u(B, -6, 6, dev) / 20)
        gech = gcom * 10 ** (u(B, -3, 3, dev) / 20)
        m = isr.view(B, 1)
        echo = m * rm * gech.view(B, 1) + (1 - m) * echo
        ref = m.view(B, 1, 1) * rr * gcom.view(B, 1, 1) + (1 - m.view(B, 1, 1)) * ref
    # ---- scenarios ----
    r = torch.rand(B, device=dev)
    has_voice = (r >= 0.22).float().view(B, 1)                    # 22 % echo/noise only
    has_echo = ((r < 0.22) | (r >= 0.32)).float().view(B, 1)       # 10 % voice without echo
    has_noise = (torch.rand(B, device=dev) < 0.5).float().view(B, 1)
    # gaps in the voice (pauses between phrases)
    g = (torch.rand(B, N // 4800 + 1, device=dev) > 0.15).float()
    g = F.interpolate(g[:, None], size=N, mode="linear")[:, 0]
    v = v * has_voice * g
    echo = echo * has_echo
    ref = ref * has_echo.view(B, 1, 1)
    k = keep.view(B, 1).float()
    nkeep = nz * has_noise * k                     # extra / transient sounds: kept by the Clean head
    ndrop = nz * has_noise * (1 - k) + bgn + floor  # constant background: removed by both heads
    noise_t = nkeep + ndrop
    mic = v + echo + noise_t
    s = (mic.abs().amax(1) / 0.98).clamp_min(1.0).view(B, 1)
    return {"mic": mic / s, "ref": ref / s.view(B, 1, 1), "voice": v / s, "noise": noise_t / s,
            "noise_keep": nkeep / s, "echo": echo / s}
