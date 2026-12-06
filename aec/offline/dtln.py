# /// script
# requires-python = ">=3.10,<3.13"
# dependencies = ["numpy", "scipy", "ai-edge-litert"]
# ///
"""Run pretrained DTLN-aec (MIT, third_party/DTLN-aec) on a recorded take.

    uv run aec/offline/dtln.py <take> [--size 512] [--gain-db 0] [--input mic|<variant>]

Model is 16 kHz (mic + loopback/reference). Output is upsampled to 48 kHz and saved as
recordings/aec/variants/<take>/dtln<size>[-<input>].wav for the live-page player.
--input lets the model run on another track (e.g. the AEC3 linear output) instead of the raw mic.
"""
import argparse
from pathlib import Path

import numpy as np
from ai_edge_litert.interpreter import Interpreter
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parents[2]
REC = ROOT / "recordings" / "aec"
MODELS = ROOT / "third_party" / "DTLN-aec" / "pretrained_models"
BL, BS = 512, 128


def rd(p):
    raw = Path(p).read_bytes()
    ch = int.from_bytes(raw[22:24], "little")
    sr = int.from_bytes(raw[24:28], "little")
    x = np.frombuffer(raw[44:], "<f4").astype(np.float64)
    x = x if ch == 1 else x[: len(x) // ch * ch].reshape(-1, ch).mean(1)
    return x, sr


def wr(p, x, sr):
    x = np.asarray(x, "<f4")
    n = x.nbytes
    hdr = (b"RIFF" + (36 + n).to_bytes(4, "little") + b"WAVEfmt " + (16).to_bytes(4, "little")
           + (3).to_bytes(2, "little") + (1).to_bytes(2, "little") + sr.to_bytes(4, "little")
           + (sr * 4).to_bytes(4, "little") + (4).to_bytes(2, "little") + (32).to_bytes(2, "little")
           + b"data" + n.to_bytes(4, "little"))
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(hdr + x.tobytes())


def to16(x, sr):
    return resample_poly(x, 1, sr // 16000) if sr != 16000 else x


def dtln(mic, lpb, size):
    i1 = Interpreter(model_path=str(MODELS / f"dtln_aec_{size}_1.tflite"))
    i2 = Interpreter(model_path=str(MODELS / f"dtln_aec_{size}_2.tflite"))
    i1.allocate_tensors(); i2.allocate_tensors()
    d1, o1, d2, o2 = i1.get_input_details(), i1.get_output_details(), i2.get_input_details(), i2.get_output_details()
    s1 = np.zeros(d1[1]["shape"], np.float32)
    s2 = np.zeros(d2[1]["shape"], np.float32)
    n = min(len(mic), len(lpb))
    out = np.zeros(n)
    ib, il, ob = np.zeros(BL, np.float32), np.zeros(BL, np.float32), np.zeros(BL, np.float32)
    for k in range((n - (BL - BS)) // BS):
        ib[:-BS] = ib[BS:]; ib[-BS:] = mic[k * BS:(k + 1) * BS]
        il[:-BS] = il[BS:]; il[-BS:] = lpb[k * BS:(k + 1) * BS]
        F = np.fft.rfft(ib).astype(np.complex64)
        i1.set_tensor(d1[0]["index"], np.abs(F).reshape(1, 1, -1).astype(np.float32))
        i1.set_tensor(d1[2]["index"], np.abs(np.fft.rfft(il)).reshape(1, 1, -1).astype(np.float32))
        i1.set_tensor(d1[1]["index"], s1)
        i1.invoke()
        mask = i1.get_tensor(o1[0]["index"]); s1 = i1.get_tensor(o1[1]["index"])
        est = np.fft.irfft(F * mask).reshape(1, 1, -1).astype(np.float32)
        i2.set_tensor(d2[1]["index"], s2)
        i2.set_tensor(d2[0]["index"], est)
        i2.set_tensor(d2[2]["index"], il.reshape(1, 1, -1).astype(np.float32))
        i2.invoke()
        blk = i2.get_tensor(o2[0]["index"]); s2 = i2.get_tensor(o2[1]["index"])
        ob[:-BS] = ob[BS:]; ob[-BS:] = 0
        ob += np.squeeze(blk)
        out[k * BS:(k + 1) * BS] = ob[:BS]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("take")
    ap.add_argument("--size", default="512", choices=["128", "256", "512"])
    ap.add_argument("--gain-db", type=float, default=0.0, help="pre-gain on mic (model trained on louder audio)")
    ap.add_argument("--input", default="mic", help="mic, or a variant name to use as the near-end input")
    a = ap.parse_args()
    if a.input == "mic":
        mic, sr = rd(REC / f"{a.take}-mic.wav")
    else:
        mic, sr = rd(REC / "variants" / a.take / f"{a.input}.wav")
    ref, rsr = rd(REC / f"{a.take}-ref.wav")
    g = 10 ** (a.gain_db / 20)
    y = dtln(to16(mic, sr) * g, to16(ref, rsr), a.size) / g
    y48 = resample_poly(y, 3, 1)
    name = f"dtln{a.size}" + (f"-on-{a.input}" if a.input != "mic" else "") + (f"-g{a.gain_db:+.0f}" if a.gain_db else "")
    wr(REC / "variants" / a.take / f"{name}.wav", y48, 48000)
    print(f"wrote variants/{a.take}/{name}.wav  ({len(y)/16000:.1f} s)")


if __name__ == "__main__":
    main()
