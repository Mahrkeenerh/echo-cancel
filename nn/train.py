"""Pretrain AecNet on simulated mixtures.

    uv run python train.py --run pre1 --steps 60000 [--bs 32] [--lr 5e-4] [--resume]

Logs -> runs/<run>/ (tensorboard + log.txt), checkpoints -> runs/<run>/ckpt-*.pt,
periodic real-take renders -> recordings/aec/variants/<take>/aecnet-<run>-<step>-{voice,clean}.wav
"""
from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

import aecnet as A
from sim import MixSource, simulate

ROOT = Path(__file__).resolve().parent
REC = ROOT.parent / "recordings" / "aec"


# ----------------------------------------------------------------------------------------------
# losses
# ----------------------------------------------------------------------------------------------
def cmag(X, g=0.3):
    return (X.real**2 + X.imag**2 + 1e-12) ** (g / 2)


def spec_loss(Y, T, g=0.3):
    """Compressed magnitude + compressed complex loss (DFN/Braun-Tashev style)."""
    my, mt = cmag(Y, g), cmag(T, g)
    lm = F.mse_loss(my, mt)
    py = Y / (Y.abs() + 1e-12) * my
    pt = T / (T.abs() + 1e-12) * mt
    lc = F.mse_loss(torch.view_as_real(py), torch.view_as_real(pt))
    return lm + lc


_wins = {}


def mr_loss(y, t, ffts=(256, 512, 1024, 2048)):
    tot = 0.0
    for n in ffts:
        w = _wins.setdefault((n, y.device), torch.hann_window(n, device=y.device))
        Y = torch.stft(y, n, n // 4, window=w, return_complex=True)
        T = torch.stft(t, n, n // 4, window=w, return_complex=True)
        tot = tot + spec_loss(Y, T)
    return tot / len(ffts)


def losses(model, out, X, comps, w):
    """out: head -> (spec, mask, coefs); comps: dict of component spectra + waveforms."""
    L = {}
    stft = model.stft
    n = comps["voice_w"].shape[-1]
    act = (cmag(comps["V"]).mean(-1) > cmag(comps["E"]).mean(-1) * 0.3).float()  # voice-active frames
    for h, tgt in (("voice", "V"), ("clean", "C")):
        if h not in out:
            continue
        Y, m, c = out[h]
        y = stft.inverse(Y)[..., :n]
        L[f"{h}_spec"] = spec_loss(Y, comps[tgt]) * 1000
        L[f"{h}_mr"] = mr_loss(y, comps[tgt + "_w"]) * 500
        # component losses: the head's filter applied to each component separately
        Eo = model.apply(comps["E"], m, c)
        wt = 1 + w["dt_w"] * act  # leaked echo during double-talk weighs more
        le = w["leak_e_clean"] if (h == "clean" and w.get("leak_e_clean")) else w["leak_e"]
        L[f"{h}_leak_e"] = (cmag(Eo).pow(2).mean(-1) * wt).mean() * 1000 * le
        To = model.apply(comps[tgt], m, c)
        L[f"{h}_under"] = F.relu(cmag(comps[tgt]) - cmag(To)).pow(2).mean() * 1000 * w["under"]
    No = model.apply(comps["N"], out["voice"][1], out["voice"][2])
    L["voice_leak_n"] = cmag(No).pow(2).mean() * 1000 * w["leak_n"]
    if w.get("cons") and "clean" in out:
        # Clean - Voice must be exactly the room noise: echo left in Clean (but not in Voice) is penalised
        L["consistency"] = spec_loss(out["clean"][0] - out["voice"][0], comps["K"]) * 1000 * w["cons"]
    return L


# ----------------------------------------------------------------------------------------------
# real-take rendering (for the live-page player)
# ----------------------------------------------------------------------------------------------
def rd(p):
    raw = Path(p).read_bytes()
    ch = int.from_bytes(raw[22:24], "little")
    x = np.frombuffer(raw[44:], "<f4").astype(np.float32)
    return x.reshape(-1, ch) if ch > 1 else x[:, None]


def wr(p, x):
    x = np.asarray(x, "<f4")
    n = x.nbytes
    hdr = (b"RIFF" + (36 + n).to_bytes(4, "little") + b"WAVEfmt " + (16).to_bytes(4, "little")
           + (3).to_bytes(2, "little") + (1).to_bytes(2, "little") + (48000).to_bytes(4, "little")
           + (192000).to_bytes(4, "little") + (4).to_bytes(2, "little") + (32).to_bytes(2, "little")
           + b"data" + n.to_bytes(4, "little"))
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(hdr + x.tobytes())


HEADS = ("voice", "clean")

EVAL_TAKES = {  # take -> sink volume dB during the take (ref is the pre-volume monitor)
    "20261205-121613": -31.37,
    "20261205-123525-music-stereo": -31.37,
}


@torch.no_grad()
def render_real(model, run, step, dev):
    model.eval()
    for take, vol_db in EVAL_TAKES.items():
        mic = rd(REC / f"{take}-mic.wav")[:, 0]
        ref = rd(REC / f"{take}-ref.wav")
        ref = ref if ref.shape[1] == 2 else np.repeat(ref, 2, 1)
        n = min(len(mic), len(ref))
        m = torch.from_numpy(mic[:n])[None].to(dev)
        r = torch.from_numpy(ref[:n].T.copy())[None].to(dev) * 10 ** (vol_db / 20)
        out, _, _ = model(m, r, heads=HEADS)
        for h in HEADS:
            y = model.stft.inverse(out[h][0])[0, :n].cpu().numpy()
            wr(REC / "variants" / take / f"aecnet-{run}-{step // 1000}k-{h}.wav", y)
    model.train()


# ----------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="pre1")
    ap.add_argument("--steps", type=int, default=60000)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--seconds", type=float, default=3.0)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--leak-e", type=float, default=3.0)
    ap.add_argument("--dt-w", type=float, default=2.0)
    ap.add_argument("--under", type=float, default=1.0)
    ap.add_argument("--leak-n", type=float, default=0.5)
    ap.add_argument("--leak-e-clean", type=float, default=0.0, help="echo-leak weight for the Clean head (0 = same as --leak-e)")
    ap.add_argument("--cons", type=float, default=0.0, help="weight of (clean - voice) == noise consistency loss")
    ap.add_argument("--heads", default="voice,clean", help="output heads to train (e.g. 'voice')")
    ap.add_argument("--eval-every", type=int, default=5000)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--amp", type=int, default=1, help="bf16 autocast for the network")
    ap.add_argument("--compile", type=int, default=1)
    ap.add_argument("--shards", default="speech,noise,music", help="shard names for speech,noise,music")
    ap.add_argument("--p-real", type=float, default=0.0, help="fraction of items using recorded real echo")
    ap.add_argument("--aux", type=float, default=10.0, help="weight of the auxiliary echo-level prediction loss")
    ap.add_argument("--ref-lr-mult", type=float, default=2.0)
    ap.add_argument("--backbone-warm", type=int, default=3000, help="steps with backbone LR x0.3")
    ap.add_argument("--init", default="", help="checkpoint to initialise from (instead of DFN3); uses its EMA weights")
    a = ap.parse_args()
    global HEADS
    HEADS = tuple(a.heads.split(","))
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    dev = torch.device("cuda")
    rdir = ROOT / "runs" / a.run
    rdir.mkdir(parents=True, exist_ok=True)
    model = A.AecNet().to(dev)
    step = 0
    resumed_ema = None
    is_ref = lambda n: n.startswith("ref.") or n.startswith("enc.ref_")
    groups = [{"params": [p for n, p in model.named_parameters() if is_ref(n)], "mult": a.ref_lr_mult, "ref": True},
              {"params": [p for n, p in model.named_parameters() if not is_ref(n)], "mult": 1.0, "ref": False}]
    opt = torch.optim.AdamW(groups, lr=a.lr, weight_decay=1e-2)
    ck = sorted(rdir.glob("ckpt-*.pt"))
    if a.resume and ck:
        st = torch.load(ck[-1], map_location=dev, weights_only=False)
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); step = st["step"]
        resumed_ema = st["ema"]
        print(f"resumed {ck[-1].name} at step {step}", flush=True)
    elif a.init:
        st = torch.load(a.init, map_location=dev, weights_only=False)
        model.load_state_dict(st["ema"])
        print(f"init from {a.init} (EMA weights)", flush=True)
    else:
        n, _ = A.load_dfn3(model)
        print(f"init from DFN3 ({n} tensors)", flush=True)
    cmodel = torch.compile(model) if a.compile else model
    closses = torch.compile(losses) if a.compile else losses
    warm = 1000
    sched = lambda s: min(1.0, (s + 1) / warm) * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(1.0, s / a.steps))))
    ema = torch.optim.swa_utils.AveragedModel(model, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(0.999), use_buffers=True)
    if resumed_ema is not None:
        ema.module.load_state_dict(resumed_ema)
    sp, nz, mu = a.shards.split(",")
    ds = MixSource(seconds=a.seconds, seed=hash(a.run) % 10000 + step, names={"speech": sp, "noise": nz, "music": mu},
                   p_real=a.p_real)
    dl = DataLoader(ds, batch_size=a.bs, num_workers=a.workers, persistent_workers=True, prefetch_factor=4)
    tb = SummaryWriter(rdir)
    w = {"leak_e": a.leak_e, "dt_w": a.dt_w, "under": a.under, "leak_n": a.leak_n,
         "leak_e_clean": a.leak_e_clean, "cons": a.cons}
    t0, acc = time.time(), {}
    bad_steps, n_bad, gn = 0, 0, torch.tensor(0.0)
    log = open(rdir / "log.txt", "a")
    model.train()
    for voice, noise, keep, bg, far, rmic, rref, isr in dl:
        if step >= a.steps:
            break
        g = lambda t: t.to(dev, non_blocking=True)
        real = (g(rmic), g(rref), g(isr))
        sim = simulate(g(voice), g(noise), g(keep), g(bg), g(far), real=real)
        for g in opt.param_groups:
            bw = 1.0 if g["ref"] or step >= a.backbone_warm else 0.3
            g["lr"] = a.lr * sched(step) * g["mult"] * bw
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bool(a.amp)):
            out, X, ex = cmodel(sim["mic"], sim["ref"], heads=HEADS)
        stft = model.stft
        comps = {"V": stft(sim["voice"]), "N": stft(sim["noise"]), "E": stft(sim["echo"]),
                 "voice_w": sim["voice"]}
        comps["K"] = stft(sim["noise_keep"])
        comps["C"] = comps["V"] + comps["K"]  # Clean = voice + extra (transient) sounds, no constant background
        comps["V_w"], comps["C_w"] = sim["voice"], sim["voice"] + sim["noise_keep"]
        L = closses(model, out, X, comps, w)
        with torch.autocast("cuda", enabled=False):
            edb = (model.feat.erb_db(comps["E"]).clamp(-100, 0) + 70) / 30
        L["aux_echo"] = F.mse_loss(ex["aux"], edb) * a.aux
        loss = sum(L.values())
        opt.zero_grad(set_to_none=True)
        if not torch.isfinite(loss):
            bad_steps += 1
        else:
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if not torch.isfinite(gn):
                bad_steps += 1
                opt.zero_grad(set_to_none=True)
            else:
                opt.step()
                ema.update_parameters(model)
                bad_steps = 0
        if bad_steps:
            n_bad += 1
            print(f"step {step}: non-finite loss/grad, skipped ({bad_steps} in a row)", flush=True)
            if bad_steps >= 3:  # roll back to the last checkpoint and halve the LR
                ck = sorted(rdir.glob("ckpt-*.pt"))[-1]
                st = torch.load(ck, map_location=dev, weights_only=False)
                model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"])
                ema.module.load_state_dict(st["ema"])
                a.lr *= 0.5
                bad_steps = 0
                print(f"rolled back to {ck.name}, lr -> {a.lr:.2e}", flush=True)
            continue
        step += 1
        for k, v in L.items():
            acc[k] = acc.get(k, 0.0) + float(v.detach())
        acc["loss"] = acc.get("loss", 0.0) + float(loss)
        acc["gn"] = acc.get("gn", 0.0) + float(gn)
        if step % 100 == 0:
            el = time.time() - t0
            msg = f"step {step} " + " ".join(f"{k} {v/100:.4f}" for k, v in acc.items()) + f" lr {a.lr*sched(step):.2e} {100/el:.2f} it/s"
            print(msg, flush=True); log.write(msg + "\n"); log.flush()
            for k, v in acc.items():
                tb.add_scalar(k, v / 100, step)
            acc, t0 = {}, time.time()
        if step % a.eval_every == 0 or step == a.steps:
            path = rdir / f"ckpt-{step:07d}.pt"
            torch.save({"model": model.state_dict(), "ema": ema.module.state_dict(), "opt": opt.state_dict(), "step": step,
                        "args": vars(a)}, path)
            render_real(ema.module, a.run, step, dev)
            print(f"saved {path.name}, rendered real takes", flush=True)
    log.close()


if __name__ == "__main__":
    main()
