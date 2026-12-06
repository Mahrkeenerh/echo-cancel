"""Streaming (frame-by-frame) AecNet, Voice head only, real-valued -> ONNX-exportable.

One call = one 10 ms hop. The STFT / iSTFT stay outside (numpy, see `Runner`), the graph gets the complex
spectra as [.., F, 2] real/imag and carries every piece of temporal context as explicit state tensors:

    conv histories (time kernels 3 / 5), feature EMAs, 3 GRU hiddens, the 32-frame reference attention window,
    the deep-filter spectrum history.

    uv run python stream.py verify runs/preV/ckpt-0040000.pt     # streaming == batch model?
    uv run python stream.py export runs/preV/ckpt-0040000.pt     # -> export/aecnet-voice.onnx
    uv run python stream.py bench  export/aecnet-voice.onnx      # CPU time per hop, RAM
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn

import aecnet as A
from aecnet import NB_DF, NB_ERB, DF_ORDER, NFFT, HOP, NFREQ, NORM_ALPHA, REF_DIM

ROOT = Path(__file__).resolve().parent
EXPORT = ROOT / "export"
EMB = A.CONV_CH * NB_ERB // 4  # 512

# name -> shape (batch-free; batch 1 is implicit)
STATE = {
    "s_mean": (NB_ERB,),                 # ERB mean EMA
    "s_unit": (NB_DF,),                  # unit-norm EMA
    "s_fe": (1, 2, NB_ERB),              # erb_conv0 input history (2 frames)
    "s_fs": (2, 2, NB_DF),               # df_conv0 input history
    "s_er": (3, 2, NB_ERB),              # ref_erb_conv input history
    "s_dr": (3, 2, NB_DF),               # ref_df_conv input history
    "s_c0": (A.CONV_CH, DF_ORDER - 1, NB_DF),  # df_convp input history (4 frames)
    "s_k": (31, 256),                    # attention keys, frames t-31..t-1
    "s_v": (31, 256),
    "s_rf": (31, REF_DIM),               # raw reference features (for the aligned channels)
    "s_h_enc": (1, 256),
    "s_h_erb": (2, 256),
    "s_h_df": (2, 256),
    "s_spec": (DF_ORDER - 1, NB_DF, 2),  # mic spectrum history for deep filtering
}


def init_state(dtype=np.float32):
    s = {k: np.zeros(v, dtype) for k, v in STATE.items()}
    s["s_mean"][:] = np.linspace(-60, -90, NB_ERB)
    s["s_unit"][:] = np.linspace(0.001, 0.0001, NB_DF)
    return s


def nopad(seq: nn.Sequential, x: Tensor) -> Tensor:
    """Run a Conv2dNormAct-like Sequential without its leading causal ConstantPad2d (history is in x)."""
    mods = list(seq)
    if isinstance(mods[0], nn.ConstantPad2d):
        mods = mods[1:]
    for m in mods:
        x = m(x)
    return x


class StreamAecNet(nn.Module):
    def __init__(self, m: A.AecNet):
        super().__init__()
        self.m = m
        self.register_buffer("erb_fb", m.feat.erb_fb.clone())
        self.register_buffer("erb_inv", m.erb_inv.clone())

    def edb(self, Z):  # Z [..., F, 2] -> [..., E]
        return 10 * torch.log10((Z[..., 0] ** 2 + Z[..., 1] ** 2) @ self.erb_fb + 1e-10)

    @staticmethod
    def lodb(Z):
        return 10 * torch.log10(Z[..., :NB_DF, 0] ** 2 + Z[..., :NB_DF, 1] ** 2 + 1e-10)

    def gru(self, g: A.SqueezedGRU_S, x: Tensor, h: Tensor):
        y, h = g.gru(g.linear_in(x), h.unsqueeze(1))
        return g.linear_out(y), h.squeeze(1)

    def forward(self, X, R, s_mean, s_unit, s_fe, s_fs, s_er, s_dr, s_c0, s_k, s_v, s_rf, s_h_enc, s_h_erb, s_h_df,
                s_spec):
        """X [F,2] mic spectrum, R [2,F,2] reference spectra -> Y [F,2] enhanced, new states (same order)."""
        m, enc, rb, a = self.m, self.m.enc, self.m.ref, NORM_ALPHA
        # ---- features
        edb = self.edb(X)  # [E]
        s_mean = a * s_mean + (1 - a) * edb
        fe = ((edb - s_mean) / 40.0).view(1, 1, 1, NB_ERB)
        c = X[:NB_DF]  # [DF, 2]
        s_unit = a * s_unit + (1 - a) * torch.sqrt(c[:, 0] ** 2 + c[:, 1] ** 2)
        fs = (c / torch.sqrt(s_unit.clamp_min(1e-12))[:, None]).t().reshape(1, 2, 1, NB_DF)
        to = lambda d: (d + 70.0) / 30.0
        rL, rR = self.edb(R[0]), self.edb(R[1])
        loL, loR = self.lodb(R[0]), self.lodb(R[1])
        rf = torch.cat([to(rL), to(rR), to(edb), to(loL), to(loR)], -1)  # [REF_DIM]
        mlo = self.lodb(X)
        # ---- mic query (ERB conv stack without reference)
        fe3 = torch.cat([s_fe.unsqueeze(0), fe], 2)  # [1,1,3,E]
        e0m = nopad(enc.erb_conv0, fe3)
        e3q = enc.erb_conv3(enc.erb_conv2(enc.erb_conv1(e0m)))
        mic_q = e3q.permute(0, 2, 3, 1).flatten(1)  # [1, 512]
        # ---- reference branch, one frame
        r = rb.ref_mlp(rf.unsqueeze(0))  # [1,256]
        q = rb.q(torch.cat([mic_q, rf.unsqueeze(0)], -1)).view(rb.h, rb.d)
        K = torch.cat([s_k, rb.k(r)], 0).view(rb.hist, rb.h, rb.d)  # [L,h,d], L-1 = now
        V = torch.cat([s_v, rb.v(r)], 0).view(rb.hist, rb.h, rb.d)
        att = (torch.einsum("hd,lhd->hl", q, K) / math.sqrt(rb.d) + rb.lag_bias).softmax(-1)
        av = torch.einsum("hl,lhd->hd", att, V).reshape(1, -1)
        inj = rb.out(torch.cat([av, rb.cur(r)], -1))  # [1,512]
        RF = torch.cat([s_rf, rf.unsqueeze(0)], 0)  # [L, K]
        al = (att.mean(0) @ RF) * 30.0 - 70.0  # [K] dB
        aL, aR = al[:NB_ERB], al[NB_ERB:2 * NB_ERB]
        qL, qR = al[3 * NB_ERB:3 * NB_ERB + NB_DF], al[3 * NB_ERB + NB_DF:]
        er = torch.stack([(aL - s_mean) / 40, (aR - s_mean) / 40, (edb - torch.maximum(aL, aR)) / 40], 0)
        lo = torch.maximum(qL, qR)
        dr = torch.stack([(qL - mlo) / 40, (qR - mlo) / 40, (lo + 70) / 30], 0)
        er, dr = er.clamp(-3, 3).view(1, 3, 1, NB_ERB), dr.clamp(-3, 3).view(1, 3, 1, NB_DF)
        # ---- encoder
        er3 = torch.cat([s_er.unsqueeze(0), er], 2)
        dr3 = torch.cat([s_dr.unsqueeze(0), dr], 2)
        fs3 = torch.cat([s_fs.unsqueeze(0), fs], 2)
        e0 = e0m + nopad(enc.ref_erb_conv, er3)
        e1 = enc.erb_conv1(e0)
        e2 = enc.erb_conv2(e1)
        e3 = enc.erb_conv3(e2)
        c0 = nopad(enc.df_conv0, fs3) + nopad(enc.ref_df_conv, dr3)  # [1,64,1,DF/1]
        c1 = enc.df_conv1(c0)
        cemb = enc.df_fc_emb(c1.permute(0, 2, 3, 1).flatten(2))  # [1,1,512]
        emb = e3.permute(0, 2, 3, 1).flatten(2) + cemb + inj.unsqueeze(1)
        emb, h_enc = self.gru(enc.emb_gru, emb, s_h_enc)
        # ---- ERB decoder (voice)
        d = m.erb_dec
        de, h_erb = self.gru(d.emb_gru, emb, s_h_erb)
        de = de.view(1, 1, 8, -1).permute(0, 3, 1, 2)
        t3 = d.convt3(d.conv3p(e3) + de)
        t2 = d.convt2(d.conv2p(e2) + t3)
        p1, p0 = d.conv1p(e1) + t2, d.conv0p(e0)
        mask = d.conv0_out(p0 + d.convt1(p1)).view(NB_ERB)
        # ---- DF decoder (voice)
        f = m.df_dec
        cg, h_df = self.gru(f.df_gru, emb, s_h_df)
        cg = cg + f.df_skip(emb)
        c05 = torch.cat([s_c0.unsqueeze(0), c0], 2)  # [1,64,5,DF]
        co = f.df_out(cg).view(NB_DF, DF_ORDER * 2) + nopad(f.df_convp, c05).view(DF_ORDER * 2, NB_DF).t()
        co = co.view(NB_DF, DF_ORDER, 2)  # [DF, O, 2]
        S = torch.cat([s_spec, c.unsqueeze(0)], 0)  # [O, DF, 2], O-1 = now
        ur, ui = S[..., 0].t(), S[..., 1].t()  # [DF, O]
        cr, ci = co[..., 0], co[..., 1]
        yd = torch.stack([(ur * cr - ui * ci).sum(-1), (ur * ci + ui * cr).sum(-1)], -1)  # [DF, 2]
        g = mask @ self.erb_inv  # [F]
        Y = torch.cat([yd, X[NB_DF:] * g[NB_DF:, None]], 0)
        # ---- new states
        return (Y, s_mean, s_unit, fe3[0, :, 1:], fs3[0, :, 1:], er3[0, :, 1:], dr3[0, :, 1:], c05[0, :, 1:],
                K.view(rb.hist, -1)[1:], V.view(rb.hist, -1)[1:], RF[1:], h_enc, h_erb, h_df, S[1:])


def load(ck) -> A.AecNet:
    m = A.AecNet().eval()
    m.load_state_dict(torch.load(ck, map_location="cpu", weights_only=False)["ema"], strict=False)
    return m


class Framer:
    """numpy STFT framing for one channel set (matches aecnet.Stft)."""

    def __init__(self, ch):
        self.win = A.vorbis_window().numpy().astype(np.float32)
        self.buf = np.zeros((ch, HOP), np.float32)

    def __call__(self, x):  # x [ch, HOP] -> [ch, F, 2]
        fr = np.concatenate([self.buf, x], 1) * self.win
        self.buf = x
        Z = np.fft.rfft(fr, axis=-1) / NFFT
        return np.stack([Z.real, Z.imag], -1).astype(np.float32)


class Synth:
    def __init__(self):
        self.win = A.vorbis_window().numpy().astype(np.float32)
        self.tail = np.zeros(HOP, np.float32)

    def __call__(self, Y):  # Y [F, 2] -> HOP samples (lag: one hop)
        y = np.fft.irfft((Y[:, 0] + 1j * Y[:, 1]) * NFFT, n=NFFT).astype(np.float32) * self.win
        out = y[:HOP] + self.tail
        self.tail = y[HOP:].copy()
        return out


class Runner:
    """Feed HOP-sample blocks of mic [HOP] + ref [2, HOP]; returns HOP output samples, delayed by HOP."""

    def __init__(self, path=EXPORT / "aecnet-voice.onnx", threads=1):
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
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


def stream_torch(sm: StreamAecNet, mic: np.ndarray, ref: np.ndarray) -> np.ndarray:
    st = {k: torch.from_numpy(v) for k, v in init_state().items()}
    fm, fr, syn = Framer(1), Framer(2), Synth()
    out = []
    with torch.no_grad():
        for i in range(0, len(mic) - HOP + 1, HOP):
            X, R = fm(mic[None, i:i + HOP])[0], fr(ref[:, i:i + HOP])
            o = sm(torch.from_numpy(X), torch.from_numpy(R), **st)
            st = dict(zip(STATE, o[1:]))
            out.append(syn(o[0].numpy()))
    return np.concatenate(out)[HOP:]  # drop the one-hop synthesis lag -> aligned with input


def test_signal(sec=8.0):
    """A real slice of the double-talk take (mic + scaled stereo ref)."""
    import eval_dt as E
    mic = E.rd(E.REC / "synthetic-dt-mic.wav")[:, 0]
    ref = E.rd(E.REC / "synthetic-dt-ref.wav")
    ref = np.repeat(ref, 2, 1) if ref.shape[1] == 1 else ref
    n = int(sec * A.SR)
    a = int(8 * A.SR)
    return mic[a:a + n].copy(), (ref[a:a + n].T * 10 ** (-31.37 / 20)).astype(np.float32).copy()


def verify(ck):
    m = load(ck)
    mic, ref = test_signal()
    with torch.no_grad():
        out, _, _ = m(torch.from_numpy(mic)[None], torch.from_numpy(ref)[None], heads=("voice",))
        yb = m.stft.inverse(out["voice"][0])[0].numpy()
    ys = stream_torch(StreamAecNet(m).eval(), mic, ref)
    n = min(len(yb), len(ys)) - NFFT
    d = yb[:n] - ys[:n]
    print(f"batch vs stream (torch): max |diff| {np.abs(d).max():.2e}, rel err "
          f"{10 * np.log10((d**2).sum() / (yb[:n]**2).sum()):.1f} dB, out rms {yb[:n].std():.2e}")
    onx = EXPORT / "aecnet-voice.onnx"
    if onx.exists():
        r = Runner(onx)
        yo = np.concatenate([r(mic[i:i + HOP], ref[:, i:i + HOP]) for i in range(0, len(mic) - HOP + 1, HOP)])[HOP:]
        d = yb[:n] - yo[:n]
        print(f"batch vs stream (onnx):  max |diff| {np.abs(d).max():.2e}, rel err "
              f"{10 * np.log10((d**2).sum() / (yb[:n]**2).sum()):.1f} dB")


def export(ck):
    EXPORT.mkdir(exist_ok=True)
    sm = StreamAecNet(load(ck)).eval()
    st = {k: torch.from_numpy(v) for k, v in init_state().items()}
    X, R = torch.zeros(NFREQ, 2), torch.zeros(2, NFREQ, 2)
    names = list(STATE)
    path = EXPORT / "aecnet-voice.onnx"
    with torch.no_grad():
        torch.onnx.export(sm, (X, R, *st.values()), str(path), input_names=["X", "R", *names],
                          output_names=["Y", *[n + "_out" for n in names]], opset_version=17, dynamo=False)
    import onnx
    print(f"exported {path} ({path.stat().st_size / 1e6:.1f} MB), params in graph "
          f"{sum(np.prod(t.dims) for t in onnx.load(str(path)).graph.initializer) / 1e6:.2f} M")


def bench(path, sec=60.0, threads=1):
    import resource
    import os
    rss = lambda: int(open(f"/proc/{os.getpid()}/status").read().split("VmRSS:")[1].split()[0]) / 1024
    r0 = rss()
    r = Runner(path, threads)
    r1 = rss()
    mic, ref = test_signal(8.0)
    n = int(sec * A.SR) // HOP
    ts = []
    c0 = time.process_time()
    w0 = time.perf_counter()
    for i in range(n):
        j = (i * HOP) % (len(mic) - HOP)
        t = time.perf_counter()
        r(mic[j:j + HOP], ref[:, j:j + HOP])
        ts.append(time.perf_counter() - t)
    wall, cpu = time.perf_counter() - w0, time.process_time() - c0
    ts = np.array(ts) * 1e3
    print(f"threads={threads}: per 10 ms hop: mean {ts.mean():.2f} ms, p50 {np.median(ts):.2f}, p99 "
          f"{np.percentile(ts, 99):.2f}, max {ts.max():.2f} | CPU {100 * cpu / sec:.1f} % of one core "
          f"(real-time factor {wall / sec:.3f}) | RSS: python+numpy {r0:.0f} MB, +onnx session {r1 - r0:.0f} MB, "
          f"peak {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024:.0f} MB")


if __name__ == "__main__":
    cmd, arg = sys.argv[1], sys.argv[2]
    {"verify": verify, "export": export, "bench": lambda p: [bench(p, threads=t) for t in (1, 2)]}[cmd](arg)
