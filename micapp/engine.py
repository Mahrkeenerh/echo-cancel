"""Torch-free real-time engine: numpy STFT + ONNX Runtime streaming AecNet (Voice head).

Feed 480-sample (10 ms @ 48 kHz) blocks: mic [480] + speaker reference [2, 480] -> 480 cleaned samples.
Output lags input by one hop (10 ms) + the model's 10 ms frame = 20 ms algorithmic latency.
The state layout must match nn/stream.py (which exports the model and imports this file).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

SR, NFFT, HOP = 48000, 960, 480
NFREQ = NFFT // 2 + 1
NB_ERB, NB_DF, DF_ORDER, REF_DIM = 32, 96, 5, 3 * 32 + 2 * 96
MODEL = Path(__file__).resolve().parent / "models" / "aecnet-voice.onnx"

STATE = {
    "s_mean": (NB_ERB,),
    "s_unit": (NB_DF,),
    "s_fe": (1, 2, NB_ERB),
    "s_fs": (2, 2, NB_DF),
    "s_er": (3, 2, NB_ERB),
    "s_dr": (3, 2, NB_DF),
    "s_c0": (64, DF_ORDER - 1, NB_DF),
    "s_k": (31, 256),
    "s_v": (31, 256),
    "s_rf": (31, REF_DIM),
    "s_h_enc": (1, 256),
    "s_h_erb": (2, 256),
    "s_h_df": (2, 256),
    "s_spec": (DF_ORDER - 1, NB_DF, 2),
}


def init_state():
    s = {k: np.zeros(v, np.float32) for k, v in STATE.items()}
    s["s_mean"][:] = np.linspace(-60, -90, NB_ERB, dtype=np.float32)
    s["s_unit"][:] = np.linspace(0.001, 0.0001, NB_DF, dtype=np.float32)
    return s


def vorbis_window(n=NFFT):
    i = np.arange(n, dtype=np.float64)
    s = np.sin(0.5 * np.pi * (i + 0.5) / (n // 2))
    return np.sin(0.5 * np.pi * s * s).astype(np.float32)


class Framer:
    def __init__(self, ch):
        self.win = vorbis_window()
        self.buf = np.zeros((ch, HOP), np.float32)

    def __call__(self, x):  # [ch, HOP] -> [ch, F, 2]
        fr = np.concatenate([self.buf, x], 1) * self.win
        self.buf = x.copy()
        Z = np.fft.rfft(fr, axis=-1) / NFFT
        return np.stack([Z.real, Z.imag], -1).astype(np.float32)


class Synth:
    def __init__(self):
        self.win = vorbis_window()
        self.tail = np.zeros(HOP, np.float32)

    def __call__(self, Y):  # [F, 2] -> HOP samples
        y = np.fft.irfft((Y[:, 0] + 1j * Y[:, 1]) * NFFT, n=NFFT).astype(np.float32) * self.win
        out = y[:HOP] + self.tail
        self.tail = y[HOP:].copy()
        return out


class Runner:
    """mic [HOP] + ref [2, HOP] -> HOP cleaned samples (delayed by one hop)."""

    def __init__(self, path=MODEL, threads=1):
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        so.enable_cpu_mem_arena = False
        so.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.sess = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
        self.reset()

    def reset(self):
        self.state = init_state()
        self.fm, self.fr, self.syn = Framer(1), Framer(2), Synth()

    def __call__(self, mic, ref):
        X, R = self.fm(mic[None])[0], self.fr(ref)
        outs = self.sess.run(None, {"X": X, "R": R, **self.state})
        self.state = dict(zip(STATE, outs[1:]))
        return self.syn(outs[0])
