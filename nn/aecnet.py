"""AecNet: DeepFilterNet3 + stereo far-end reference branch + delay-attention alignment + Voice/Clean heads.

48 kHz, 960/480 vorbis STFT (DFN3 framing), zero lookahead -> 20 ms algorithmic latency.
Layer names of the DFN3 parts match the original checkpoint, so `load_dfn3()` initialises them from
DeepFilterNet3 (MIT/Apache-2.0, third_party/DeepFilterNet). New parts are zero-initialised where they
feed into the DFN3 path, so an untouched AecNet starts out as plain DFN3 (with lookahead 0).

Building blocks (Conv2dNormAct, GroupedLinearEinsum, SqueezedGRU_S, DF op, ERB filterbank) are
re-implemented here from DeepFilterNet's df/modules.py + df/multiframe.py (same maths and parameter
layout) to avoid the df package's libdf/torchaudio dependencies.
"""
from __future__ import annotations

import math
from functools import partial
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.nn import init

SR, NFFT, HOP = 48000, 960, 480
NFREQ = NFFT // 2 + 1
NB_ERB, NB_DF, DF_ORDER = 32, 96, 5
CONV_CH, EMB_HID, DF_HID = 64, 256, 256
NORM_ALPHA = 0.99  # libDF calc_norm_alpha(48000, 480, tau=1) -> 0.990
ROOT = Path(__file__).resolve().parent


# ----------------------------------------------------------------------------------------------
# DSP: STFT / ERB / features (match libDF)
# ----------------------------------------------------------------------------------------------
def vorbis_window(n=NFFT):
    i = torch.arange(n, dtype=torch.float64)
    s = torch.sin(0.5 * math.pi * (i + 0.5) / (n // 2))
    return torch.sin(0.5 * math.pi * s * s).float()


def erb_widths(sr=SR, nfft=NFFT, nb=NB_ERB, min_nb=2):
    f2e = lambda f: 9.265 * math.log1p(f / (24.7 * 9.265))
    e2f = lambda e: 24.7 * 9.265 * (math.exp(e / 9.265) - 1)
    lo, hi, fw = f2e(0), f2e(sr / 2), sr / nfft
    step = (hi - lo) / nb
    w, prev, over = [], 0, 0
    for i in range(1, nb + 1):
        fb = int(round(e2f(lo + i * step) / fw))
        n = fb - prev - over
        if n < min_nb:
            over, n = min_nb - n, min_nb
        else:
            over = 0
        w.append(n)
        prev = fb
    w[-1] += 1
    w[-1] -= sum(w) - (nfft // 2 + 1)
    return np.array(w)


def erb_fb(widths, inverse=False):
    n = int(widths.sum())
    fb = torch.zeros(n, len(widths))
    b = 0
    for i, w in enumerate(widths):
        fb[b:b + w, i] = 1
        b += w
    if inverse:
        return fb.t()  # [E, F]
    return fb / fb.sum(0)  # [F, E], band mean


class Stft(nn.Module):
    """libDF-compatible analysis/synthesis (analysis scaled by 1/NFFT)."""

    def __init__(self):
        super().__init__()
        self.register_buffer("win", vorbis_window(), persistent=False)

    def forward(self, x: Tensor) -> Tensor:
        # x [..., S] -> complex [..., T, F], frame t covers samples [t*HOP - HOP, t*HOP + HOP)
        x = F.pad(x, (NFFT - HOP, 0))
        fr = x.unfold(-1, NFFT, HOP)
        return torch.fft.rfft(fr * self.win, dim=-1) / NFFT

    def inverse(self, X: Tensor) -> Tensor:
        y = torch.fft.irfft(X * NFFT, n=NFFT, dim=-1) * self.win  # [..., T, NFFT]
        lead = y.shape[:-2]
        T = y.shape[-2]
        y = y.reshape(-1, T, NFFT).transpose(1, 2)  # [N, NFFT, T]
        out = F.fold(y, (1, (T + 1) * HOP), kernel_size=(1, NFFT), stride=(1, HOP))
        out = out.reshape(*lead, -1)[..., NFFT - HOP:]  # drop analysis pad
        return out


def ema(x: Tensor, init: Tensor, alpha=NORM_ALPHA) -> Tensor:
    """Causal exponential mean over time: s_t = a*s_{t-1} + (1-a)*x_t, s_{-1}=init. x [B, T, K]."""
    B, T, K = x.shape
    k = (1 - alpha) * alpha ** torch.arange(T, device=x.device, dtype=x.dtype)  # [T]
    # s_t = sum_{j<=t} k[t-j] x_j + a^{t+1} init  (FFT convolution, exact)
    n = 1 << (2 * T - 1).bit_length()
    X = torch.fft.rfft(x.transpose(1, 2), n)
    Kf = torch.fft.rfft(k, n)
    s = torch.fft.irfft(X * Kf, n)[..., :T].transpose(1, 2)
    decay = alpha ** torch.arange(1, T + 1, device=x.device, dtype=x.dtype)
    return s + decay[None, :, None] * init.view(1, 1, K)


class Features(nn.Module):
    """DFN features for the mic + level-preserving features for the reference."""

    def __init__(self):
        super().__init__()
        w = erb_widths()
        self.register_buffer("erb_fb", erb_fb(w), persistent=False)
        self.register_buffer("erb_inv", erb_fb(w, inverse=True), persistent=False)
        self.register_buffer("mean_init", torch.linspace(-60, -90, NB_ERB), persistent=False)
        self.register_buffer("unit_init", torch.linspace(0.001, 0.0001, NB_DF), persistent=False)

    def erb_db(self, X: Tensor) -> Tensor:
        return 10 * torch.log10((X.real**2 + X.imag**2) @ self.erb_fb + 1e-10)

    def mic(self, X: Tensor):
        """X [B, T, F] complex -> feat_erb [B,1,T,E], feat_spec [B,2,T,DF]"""
        edb = self.erb_db(X)
        mean = ema(edb, self.mean_init)
        e = (edb - mean) / 40.0
        c = X[..., :NB_DF]
        s = ema(c.abs(), self.unit_init)
        c = c / s.clamp_min(1e-12).sqrt()
        return e.unsqueeze(1), torch.stack([c.real, c.imag], 1), edb, mean

    def ref(self, R: Tensor, X: Tensor) -> Tensor:
        """R [B, 2, T, F] complex reference (post-volume), X mic -> [B, T, D] fixed-scale log features."""
        to = lambda d: (d + 70.0) / 30.0
        rL, rR = self.erb_db(R[:, 0]), self.erb_db(R[:, 1])
        m = self.erb_db(X)
        lo = lambda Z: 10 * torch.log10(Z[..., :NB_DF].abs() ** 2 + 1e-10)
        return torch.cat([to(rL), to(rR), to(m), to(lo(R[:, 0])), to(lo(R[:, 1]))], -1)


REF_DIM = 3 * NB_ERB + 2 * NB_DF


# ----------------------------------------------------------------------------------------------
# DFN building blocks (same parameter layout as df/modules.py)
# ----------------------------------------------------------------------------------------------
class Conv2dNormAct(nn.Sequential):
    def __init__(self, in_ch, out_ch, kernel_size, fstride=1, bias=True, separable=False,
                 activation_layer=nn.ReLU):
        ks = (kernel_size, kernel_size) if isinstance(kernel_size, int) else tuple(kernel_size)
        fpad = ks[1] // 2
        layers = []
        if ks[0] - 1 > 0:
            layers.append(nn.ConstantPad2d((0, 0, ks[0] - 1, 0), 0.0))
        groups = math.gcd(in_ch, out_ch) if separable else 1  # as in DFN: 1x1 stays grouped, no pointwise
        if groups == 1 or max(ks) == 1:
            separable = False
        layers.append(nn.Conv2d(in_ch, out_ch, ks, padding=(0, fpad), stride=(1, fstride), groups=groups, bias=bias))
        if separable:
            layers.append(nn.Conv2d(out_ch, out_ch, 1, bias=False))
        layers.append(nn.BatchNorm2d(out_ch))
        if activation_layer is not None:
            layers.append(activation_layer())
        super().__init__(*layers)


class ConvTranspose2dNormAct(nn.Sequential):
    def __init__(self, in_ch, out_ch, kernel_size, fstride=1, bias=True, separable=False):
        ks = (kernel_size, kernel_size) if isinstance(kernel_size, int) else tuple(kernel_size)
        fpad = ks[1] // 2
        layers = []
        if ks[0] - 1 > 0:
            layers.append(nn.ConstantPad2d((0, 0, ks[0] - 1, 0), 0.0))
        groups = math.gcd(in_ch, out_ch) if separable else 1
        if groups == 1:
            separable = False
        layers.append(nn.ConvTranspose2d(in_ch, out_ch, ks, padding=(ks[0] - 1, fpad), output_padding=(0, fpad),
                                         stride=(1, fstride), groups=groups, bias=bias))
        if separable:
            layers.append(nn.Conv2d(out_ch, out_ch, 1, bias=False))
        layers.append(nn.BatchNorm2d(out_ch))
        layers.append(nn.ReLU())
        super().__init__(*layers)


class GroupedLinearEinsum(nn.Module):
    def __init__(self, input_size, hidden_size, groups=1):
        super().__init__()
        self.groups, self.ws = groups, input_size // groups
        self.weight = nn.Parameter(torch.zeros(groups, input_size // groups, hidden_size // groups))
        init.kaiming_uniform_(self.weight, a=math.sqrt(5))

    def forward(self, x):
        b, t, _ = x.shape
        x = x.view(b, t, self.groups, self.ws)
        return torch.einsum("btgi,gih->btgh", x, self.weight).flatten(2, 3)


class SqueezedGRU_S(nn.Module):
    def __init__(self, input_size, hidden_size, output_size=None, num_layers=1, linear_groups=8,
                 gru_skip_op=None, linear_act_layer=nn.Identity):
        super().__init__()
        self.linear_in = nn.Sequential(GroupedLinearEinsum(input_size, hidden_size, linear_groups), linear_act_layer())
        self.gru = nn.GRU(hidden_size, hidden_size, num_layers=num_layers, batch_first=True)
        self.gru_skip = gru_skip_op() if gru_skip_op is not None else None
        self.linear_out = (nn.Sequential(GroupedLinearEinsum(hidden_size, output_size, linear_groups), linear_act_layer())
                           if output_size is not None else nn.Identity())

    def forward(self, x, h=None):
        y, h = self.gru(self.linear_in(x), h)
        y = self.linear_out(y)
        if self.gru_skip is not None:
            y = y + self.gru_skip(x)
        return y, h


def df_op(spec: Tensor, coefs: Tensor) -> Tensor:
    """Deep filtering, lookahead 0. spec [B,T,F] complex, coefs [B,O,T,NB_DF] complex -> filtered [B,T,NB_DF]."""
    s = F.pad(spec[..., :NB_DF].transpose(1, 2), (DF_ORDER - 1, 0))  # [B, Fdf, T+O-1]
    u = s.unfold(-1, DF_ORDER, 1)  # [B, Fdf, T, O]
    return torch.einsum("bftk,bktf->btf", u, coefs)


# ----------------------------------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------------------------------
RELU = partial(nn.ReLU, inplace=True)


class Encoder(nn.Module):
    """DFN3 encoder (same names) + reference injection before the embedding GRU."""

    def __init__(self):
        super().__init__()
        conv = partial(Conv2dNormAct, in_ch=CONV_CH, out_ch=CONV_CH, kernel_size=(1, 3), bias=False, separable=True)
        self.erb_conv0 = Conv2dNormAct(1, CONV_CH, (3, 3), bias=False, separable=True)
        self.erb_conv1 = conv(fstride=2)
        self.erb_conv2 = conv(fstride=2)
        self.erb_conv3 = conv(fstride=1)
        self.df_conv0 = Conv2dNormAct(2, CONV_CH, (3, 3), bias=False, separable=True)
        self.df_conv1 = conv(fstride=2)
        self.emb_dim = CONV_CH * NB_ERB // 4  # 512
        self.df_fc_emb = nn.Sequential(GroupedLinearEinsum(CONV_CH * NB_DF // 2, self.emb_dim, groups=32), RELU())
        self.emb_gru = SqueezedGRU_S(self.emb_dim, EMB_HID, output_size=self.emb_dim, num_layers=1,
                                     linear_groups=16, linear_act_layer=RELU)
        self.lsnr_fc = nn.Sequential(nn.Linear(self.emb_dim, 1), nn.Sigmoid())
        # aligned-reference channels (3 per band), zero-initialised -> starts as plain DFN3
        self.ref_erb_conv = nn.Sequential(nn.ConstantPad2d((0, 0, 2, 0), 0.0), nn.Conv2d(3, CONV_CH, (3, 3), padding=(0, 1)))
        self.ref_df_conv = nn.Sequential(nn.ConstantPad2d((0, 0, 2, 0), 0.0), nn.Conv2d(3, CONV_CH, (3, 3), padding=(0, 1)))
        for m in (self.ref_erb_conv[1], self.ref_df_conv[1]):
            nn.init.zeros_(m.weight); nn.init.zeros_(m.bias)

    def forward(self, feat_erb, feat_spec, ref_inj, erb_ref, df_ref):
        e0 = self.erb_conv0(feat_erb) + self.ref_erb_conv(erb_ref)
        e1 = self.erb_conv1(e0)
        e2 = self.erb_conv2(e1)
        e3 = self.erb_conv3(e2)
        c0 = self.df_conv0(feat_spec) + self.ref_df_conv(df_ref)
        c1 = self.df_conv1(c0)
        cemb = self.df_fc_emb(c1.permute(0, 2, 3, 1).flatten(2))
        emb = e3.permute(0, 2, 3, 1).flatten(2) + cemb + ref_inj
        emb, _ = self.emb_gru(emb)
        return e0, e1, e2, e3, emb, c0


class ErbDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        d = CONV_CH * NB_ERB // 4
        self.emb_gru = SqueezedGRU_S(d, EMB_HID, output_size=d, num_layers=2, linear_groups=16, linear_act_layer=RELU)
        conv = partial(Conv2dNormAct, bias=False, separable=True)
        tconv = partial(ConvTranspose2dNormAct, kernel_size=(1, 3), bias=False, separable=True)
        self.conv3p = conv(CONV_CH, CONV_CH, kernel_size=1)
        self.convt3 = conv(CONV_CH, CONV_CH, kernel_size=(1, 3))
        self.conv2p = conv(CONV_CH, CONV_CH, kernel_size=1)
        self.convt2 = tconv(CONV_CH, CONV_CH, fstride=2)
        self.conv1p = conv(CONV_CH, CONV_CH, kernel_size=1)
        self.convt1 = tconv(CONV_CH, CONV_CH, fstride=2)
        self.conv0p = conv(CONV_CH, CONV_CH, kernel_size=1)
        self.conv0_out = conv(CONV_CH, 1, kernel_size=(1, 3), activation_layer=nn.Sigmoid)
        # Clean-mode copies of the last stage (Voice mode keeps the DFN3 names)
        self.convt1_clean = tconv(CONV_CH, CONV_CH, fstride=2)
        self.conv0_out_clean = conv(CONV_CH, 1, kernel_size=(1, 3), activation_layer=nn.Sigmoid)

    def forward(self, emb, e3, e2, e1, e0, heads=("voice", "clean")):
        b, _, t, f8 = e3.shape
        emb, _ = self.emb_gru(emb)
        emb = emb.view(b, t, f8, -1).permute(0, 3, 1, 2)
        e3 = self.convt3(self.conv3p(e3) + emb)
        e2 = self.convt2(self.conv2p(e2) + e3)
        p1, p0 = self.conv1p(e1) + e2, self.conv0p(e0)
        out = {}
        if "voice" in heads:
            out["voice"] = self.conv0_out(p0 + self.convt1(p1)).squeeze(1)  # [B, T, E]
        if "clean" in heads:
            out["clean"] = self.conv0_out_clean(p0 + self.convt1_clean(p1)).squeeze(1)
        return out


class DfDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        d = CONV_CH * NB_ERB // 4
        self.df_convp = Conv2dNormAct(CONV_CH, DF_ORDER * 2, (5, 1), bias=False, separable=True)
        self.df_gru = SqueezedGRU_S(d, DF_HID, num_layers=2, linear_groups=8, linear_act_layer=RELU)
        self.df_skip = GroupedLinearEinsum(d, DF_HID, groups=16)
        self.df_out = nn.Sequential(GroupedLinearEinsum(DF_HID, NB_DF * DF_ORDER * 2, groups=16), nn.Tanh())
        self.df_fc_a = nn.Sequential(nn.Linear(DF_HID, 1), nn.Sigmoid())  # unused, kept for checkpoint compat
        self.df_convp_clean = Conv2dNormAct(CONV_CH, DF_ORDER * 2, (5, 1), bias=False, separable=True)
        self.df_out_clean = nn.Sequential(GroupedLinearEinsum(DF_HID, NB_DF * DF_ORDER * 2, groups=16), nn.Tanh())

    def forward(self, emb, c0, heads=("voice", "clean")):
        b, t, _ = emb.shape
        c, _ = self.df_gru(emb)
        c = c + self.df_skip(emb)
        out = {}
        for h in heads:
            convp, lin = (self.df_convp, self.df_out) if h == "voice" else (self.df_convp_clean, self.df_out_clean)
            x = lin(c).view(b, t, NB_DF, DF_ORDER * 2) + convp(c0).permute(0, 2, 3, 1)
            x = x.view(b, t, NB_DF, DF_ORDER, 2).permute(0, 3, 1, 2, 4)  # [B, O, T, F, 2]
            out[h] = torch.view_as_complex(x.float().contiguous())
        return out


class RefBranch(nn.Module):
    """Frame MLP on reference features + causal multi-head delay attention over `hist` frames.

    Query from the mic embedding (pre-GRU encoder output), keys/values from reference frames
    t-hist+1..t. Each head can lock onto a different lag (satellites vs wireless sub, reflections).
    """

    def __init__(self, hist=32, d=64, heads=4):
        super().__init__()
        self.hist, self.d, self.h = hist, d, heads
        self.ref_mlp = nn.Sequential(nn.Linear(REF_DIM, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU())
        self.q = nn.Linear(CONV_CH * NB_ERB // 4 + REF_DIM, d * heads)
        self.k = nn.Linear(256, d * heads)
        self.v = nn.Linear(256, d * heads)
        self.lag_bias = nn.Parameter(torch.zeros(heads, hist))
        self.cur = nn.Linear(256, 256)
        self.out = nn.Sequential(nn.Linear(d * heads + 256, 256), nn.ReLU(), nn.Linear(256, CONV_CH * NB_ERB // 4))
        nn.init.zeros_(self.out[-1].weight)  # start as plain DFN3
        nn.init.zeros_(self.out[-1].bias)
        self.aux = nn.Linear(d * heads + 256, NB_ERB)  # auxiliary: echo log-ERB at the mic

    def forward(self, ref_feat, mic_q):
        B, T, _ = ref_feat.shape
        r = self.ref_mlp(ref_feat)  # [B, T, 256]
        q = self.q(torch.cat([mic_q, ref_feat], -1)).view(B, T, self.h, self.d)
        k = F.pad(self.k(r), (0, 0, self.hist - 1, 0)).unfold(1, self.hist, 1)  # [B, T, d*h, hist]
        v = F.pad(self.v(r), (0, 0, self.hist - 1, 0)).unfold(1, self.hist, 1)
        k = k.view(B, T, self.h, self.d, self.hist)
        v = v.view(B, T, self.h, self.d, self.hist)
        att = torch.einsum("bthd,bthdl->bthl", q, k) / math.sqrt(self.d) + self.lag_bias
        att = att.softmax(-1)  # lag index: hist-1 = current frame
        a = torch.einsum("bthl,bthdl->bthd", att, v).flatten(2)
        h = torch.cat([a, self.cur(r)], -1)
        # soft-aligned raw reference features (head-averaged lag weights)
        hist = F.pad(ref_feat, (0, 0, self.hist - 1, 0)).unfold(1, self.hist, 1)  # [B, T, K, L]
        aligned = torch.einsum("btkl,btl->btk", hist, att.mean(2))
        return self.out(h), att, aligned, self.aux(h)


class AecNet(nn.Module):
    def __init__(self, hist=32):
        super().__init__()
        self.stft = Stft()
        self.feat = Features()
        self.enc = Encoder()
        self.ref = RefBranch(hist=hist)
        self.erb_dec = ErbDecoder()  # shared trunk; per-mode last stage (Voice = DFN3 names, Clean = *_clean)
        self.df_dec = DfDecoder()
        self.register_buffer("erb_inv", erb_fb(erb_widths(), inverse=True), persistent=False)

    def forward(self, mic: Tensor, ref: Tensor, heads=("voice", "clean")):
        """mic [B, S], ref [B, 2, S] (post-volume reference, aligned so it leads the mic).
        Returns dict head -> (spec_out [B,T,F] complex, erb_mask [B,T,E], df_coefs) and X (mic spec)."""
        with torch.autocast("cuda", enabled=False):  # DSP + features stay float32
            X = self.stft(mic.float())
            R = self.stft(ref.float())
            fe, fs, edb, emean = self.feat.mic(X)
            rf = self.feat.ref(R, X)
            mlo = 10 * torch.log10(X[..., :NB_DF].abs() ** 2 + 1e-10)
        # reference injection uses a mic query built from the (non-recurrent) ERB conv stack
        e0 = self.enc.erb_conv0(fe)
        e3q = self.enc.erb_conv3(self.enc.erb_conv2(self.enc.erb_conv1(e0)))
        mic_q = e3q.permute(0, 2, 3, 1).flatten(2)
        inj, att, al, aux = self.ref(rf, mic_q)
        al = al.float() * 30.0 - 70.0  # back to dB
        aL, aR = al[..., :NB_ERB], al[..., NB_ERB:2 * NB_ERB]
        loL, loR = al[..., 3 * NB_ERB:3 * NB_ERB + NB_DF], al[..., 3 * NB_ERB + NB_DF:]
        erb_ref = torch.stack([(aL - emean) / 40, (aR - emean) / 40, (edb - torch.maximum(aL, aR)) / 40], 1)
        lo = torch.maximum(loL, loR)
        df_ref = torch.stack([(loL - mlo) / 40, (loR - mlo) / 40, (lo + 70) / 30], 1)
        e0, e1, e2, e3, emb, c0 = self.enc(fe, fs, inj, erb_ref.clamp(-3, 3), df_ref.clamp(-3, 3))
        ms = self.erb_dec(emb, e3, e2, e1, e0, heads)
        cs = self.df_dec(emb, c0, heads)
        ms = {h: v.float() for h, v in ms.items()}
        out = {h: (self.apply(X, ms[h], cs[h]), ms[h], cs[h]) for h in heads}
        return out, X, {"att": att, "aux": aux.float()}

    def apply(self, S: Tensor, m: Tensor, coefs: Tensor) -> Tensor:
        """Apply the predicted (linear-in-S) filter to any spectrum S [B,T,F] -> enhanced [B,T,F]."""
        g = m @ self.erb_inv  # [B, T, F]
        Sm = S * g
        Sd = df_op(S, coefs)
        return torch.cat([Sd, Sm[..., NB_DF:]], -1)


def load_dfn3(model: AecNet, ckpt=ROOT / "pretrained" / "DeepFilterNet3" / "checkpoints" / "model_120.ckpt.best"):
    sd = torch.load(ckpt, map_location="cpu", weights_only=False)
    sd = sd.get("model", sd) if isinstance(sd, dict) else sd
    own = model.state_dict()
    loaded, skipped = 0, []
    for k, v in sd.items():
        targets = [k]
        for a in ("erb_dec.convt1.", "erb_dec.conv0_out.", "df_dec.df_convp.", "df_dec.df_out."):
            if k.startswith(a):
                targets.append(a[:-1] + "_clean." + k[len(a):])
        for t in targets:
            if t in own and own[t].shape == v.shape:
                own[t] = v.clone(); loaded += 1
            else:
                skipped.append(t)
    model.load_state_dict(own)
    return loaded, skipped


if __name__ == "__main__":
    m = AecNet()
    n, sk = load_dfn3(m)
    tot = sum(p.numel() for p in m.parameters())
    print(f"params {tot/1e6:.2f} M, loaded {n} tensors, skipped {len(sk)}: {sk[:8]}")
    mic, ref = torch.randn(2, SR * 3) * 0.01, torch.randn(2, 2, SR * 3) * 0.01
    out, X, ex = m(mic, ref)
    y = m.stft.inverse(out["voice"][0])
    print("out", out["voice"][0].shape, "wave", y.shape, "att", ex["att"].shape, "aux", ex["aux"].shape)
    # STFT round trip
    x = torch.randn(1, SR)
    print("stft roundtrip err", (m.stft.inverse(m.stft(x))[..., :SR] - x)[..., NFFT:-NFFT].abs().max().item())
