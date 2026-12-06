"""EchoCancel engine worker: PipeWire filter (libecpw.so) + streaming model. Spawned by the tray, one per active period.

stdin  (JSON lines from the tray): {"mode": "voice"|"share"|"raw"}, {"ref_gain": [gL, gR]},
                                   {"relink": true}, {"quit": true}
stdout (JSON lines to the tray):   {"ev": "ready"} once linked, then {"ev": "stats", ...} every second.

Signal flow per 10 ms hop (480 frames): mic, ref L/R (pre-volume monitor -> * live sink gain), share L/R
  voice: model(mic, ref)               raw: mic (delayed like the model)
  share: model + -12 dB share tap (delayed 20 ms like the model), then a peak limiter
Mode switches crossfade over 50 ms; the model keeps running in every mode, so switching back is seamless.
Startup and every unmute (mic sends exact zeros while muted): 250 ms of digital silence while the model state warms up, then a 50 ms fade-in (never raw mic: echo leak).
"""
from __future__ import annotations

import ctypes
import gc
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

import engine as E

HERE = Path(__file__).resolve().parent
NODE = "echocancel_engine"
VMIC = "echocancel_mic"
MIC = os.environ.get("EC_MIC", "alsa_input.usb-HP__Inc_HyperX_SoloCast_2_C1W6271NX9-00.analog-stereo")
SINK = os.environ.get("EC_SINK", "alsa_output.pci-0000_0c_00.4.analog-stereo")
SHARE = "echocancel_share"
HOP = E.HOP
PREFILL = 2 * HOP           # output safety margin (frames) on top of one graph quantum
WARM_HOPS, FADE_HOPS = 25, 5  # after start and after every unmute: 250 ms silence (tap thump, model warm-up)
SHARE_GAIN = 10 ** (-12 / 20)
LIM = 10 ** (-1 / 20)        # limiter ceiling (-1 dBFS)
DELAY = 2 * HOP              # model latency in samples (raw / share paths are delayed by the same amount)

# Automatic level: slow AGC (adapts only while voice is present) -> compressor -> limiter. No user setting.
AGC_TARGET = -20.0           # speech level (dBFS, 10 ms RMS) the AGC aims for before the compressor
AGC_INIT, AGC_MIN, AGC_MAX = 12.0, 0.0, 30.0
AGC_RATE = 0.004             # per voiced hop (~2.5 s of speech to close most of an error)
VOICE_DB = -55.0             # model output above this = voice (echo/noise residual is ~ -100 dBFS)
MAKEUP_DB = 17.0
COMP_T, COMP_R = -28.0, 4.0  # compressor threshold (dBFS, after AGC) and ratio
COMP_REL = float(np.exp(-HOP / (0.150 * E.SR)))  # 150 ms release per hop; attack within one hop

ctl = {"mode": "voice", "ref_gain": [0.0, 0.0], "quit": False, "relink": False}


def emit(**kw):
    sys.stdout.write(json.dumps(kw) + "\n")
    sys.stdout.flush()


def control_reader():
    for line in sys.stdin:
        try:
            ctl.update(json.loads(line))
        except Exception:
            pass
    ctl["quit"] = True  # tray went away



def high_priority():
    """Ask RealtimeKit (as PipeWire does) to raise this engine thread to nice -11: with small graph quanta
    (browsers run 128-256 frames) a short scheduling delay otherwise becomes an output gap."""
    r = subprocess.run(["gdbus", "call", "--system", "--dest", "org.freedesktop.RealtimeKit1", "--object-path",
                        "/org/freedesktop/RealtimeKit1", "--method",
                        "org.freedesktop.RealtimeKit1.MakeThreadHighPriorityWithPID", "--",
                        str(os.getpid()), str(threading.get_native_id()), "-11"], capture_output=True, text=True)
    return r.returncode == 0, (r.stderr or r.stdout).strip()[:120]


def link_all(share: bool):
    want = [(f"{MIC}:capture_FL", f"{NODE}:in_mic"), (f"{SINK}:monitor_FL", f"{NODE}:in_ref_L"),
            (f"{SINK}:monitor_FR", f"{NODE}:in_ref_R"), (f"{NODE}:out", f"{VMIC}:input_MONO")]
    if share:
        want += [(f"{SHARE}:monitor_FL", f"{NODE}:in_share_L"), (f"{SHARE}:monitor_FR", f"{NODE}:in_share_R")]
    ok = True
    for o, i in want:
        r = subprocess.run(["pw-link", o, i], capture_output=True, text=True)
        if r.returncode != 0 and "File exists" not in r.stderr:
            ok = False
    return ok


class Ramp:
    """Per-sample linear crossfade toward a target weight, 50 ms."""

    def __init__(self, v=0.0):
        self.v, self.step = v, 1.0 / (0.05 * E.SR)

    def __call__(self, target):
        n = np.arange(1, HOP + 1, dtype=np.float32)
        if target > self.v:
            w = np.minimum(self.v + n * self.step, target)
        else:
            w = np.maximum(self.v - n * self.step, target)
        self.v = float(w[-1])
        return w


def main():
    lib = ctypes.CDLL(str(HERE / "libecpw.so"))
    fp = ctypes.POINTER(ctypes.c_float)
    lib.ec_read.argtypes = [fp, ctypes.c_int, ctypes.c_int]
    lib.ec_write.argtypes = [fp, ctypes.c_int]
    lib.ec_open.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
    rc = lib.ec_open(NODE.encode(), b"1024/48000")
    if rc != 0:
        emit(ev="error", msg=f"ec_open {rc}")
        return 1
    threading.Thread(target=control_reader, daemon=True).start()
    try:
        runner = E.Runner()
        # wait for our ports to appear, then link
        share_linked = False
        for _ in range(50):
            if link_all(ctl["mode"] == "share"):
                share_linked = ctl["mode"] == "share"
                break
            time.sleep(0.1)
        else:
            emit(ev="error", msg="linking failed")
            return 1
        lib.ec_flush()
        zeros = np.zeros(PREFILL, np.float32)
        lib.ec_write(zeros.ctypes.data_as(fp), PREFILL)
        ok, msg = high_priority()
        emit(ev="ready", nice=os.getpriority(os.PRIO_PROCESS, 0) if ok else None, rtkit=msg if not ok else "ok")

        buf = np.zeros((HOP, 5), np.float32)
        silence = np.zeros(HOP, np.float32)
        muted = False
        dl_mic = np.zeros(DELAY + HOP, np.float32)
        dl_sh = np.zeros(DELAY + HOP, np.float32)
        r_model, r_raw, r_share = Ramp(1.0), Ramp(0.0), Ramp(0.0)
        lim_g, gl = 1.0, np.zeros(2, np.float32)
        env, comp_g, lvls, agc_db, agc_g = -120.0, 1.0, [], AGC_INIT, 10 ** (AGC_INIT / 20)
        hops, t_stat, cpu0, t_link = 0, time.monotonic(), time.process_time(), 0.0
        min_fill, trims, max_ms, stats = 1 << 30, 0, 0.0, (ctypes.c_uint * 6)()
        gc.collect()
        gc.freeze()
        gc.disable()
        while not ctl["quit"]:
            if lib.ec_read(buf.ctypes.data_as(fp), HOP, 500) == 0:
                continue  # graph not running (consumer paused); the tray decides when we stop
            t0 = time.perf_counter()
            mode = ctl["mode"]
            if mode == "share" and not share_linked and time.monotonic() - t_link > 1.0:
                t_link = time.monotonic()  # share sink may still be appearing: retry at most once a second
                share_linked = link_all(True)
            if mode != "share":
                share_linked = False
            if ctl["relink"]:  # mic replugged (new node id): reconnect our ports
                ctl["relink"] = False
                link_all(mode == "share")
                runner.reset()
            mic = buf[:, 0].copy()
            # SoloCast tap-to-mute sends exact digital zeros: skip the model while muted, and on unmute reset it
            # (its level trackers drift on pure zeros) and re-run the silent warm-up (hides the tap thump)
            if not mic.any():
                muted = True
                out = silence
            else:
                if muted:
                    muted = False
                    runner.reset()
                    hops = 0
                # smooth the reference gain per hop (volume changes arrive as steps)
                g = np.asarray(ctl["ref_gain"], np.float32)
                gl += 0.3 * (g - gl)
                ref = np.ascontiguousarray(buf[:, 1:3].T) * gl[:, None]
                y = runner(mic, ref)
                dl_mic = np.concatenate([dl_mic[HOP:], mic])
                dl_sh = np.concatenate([dl_sh[HOP:], buf[:, 3:5].mean(1)])
                wm = r_model(0.0 if mode == "raw" else 1.0)
                wr = r_raw(1.0 if mode == "raw" else 0.0)
                ws = r_share(1.0 if mode == "share" else 0.0)
                # voice (model or raw mic): pre-gain -> compressor (lifts quiet speech, holds peaks) -> + share tap
                v0 = wm * y + wr * dl_mic[:HOP]
                lv0 = 10 * np.log10(float(np.mean(v0 * v0)) + 1e-12)
                if lv0 > VOICE_DB:  # AGC: ride the gain toward the target, only while speaking
                    agc_db = min(AGC_MAX, max(AGC_MIN, agc_db + AGC_RATE * (AGC_TARGET - (lv0 + agc_db))))
                ag = 10 ** (agc_db / 20)
                v = v0 * np.linspace(agc_g, ag, HOP, dtype=np.float32)
                agc_g = ag
                lv = lv0 + agc_db
                env = lv if lv > env else COMP_REL * env + (1 - COMP_REL) * lv
                cg = 10 ** ((-(1 - 1 / COMP_R) * max(0.0, env - COMP_T) + MAKEUP_DB) / 20)
                v = v * np.linspace(comp_g, cg, HOP, dtype=np.float32)
                comp_g = cg
                out = v + ws * SHARE_GAIN * dl_sh[:HOP]
                if lv0 > VOICE_DB:
                    lvls.append(10 * np.log10(float(np.mean(out * out)) + 1e-12))
                if hops < WARM_HOPS:
                    out[:] = 0.0
                elif hops < WARM_HOPS + FADE_HOPS:
                    out *= np.linspace((hops - WARM_HOPS) / FADE_HOPS, (hops - WARM_HOPS + 1) / FADE_HOPS, HOP,
                                       dtype=np.float32)
                hops += 1
            # peak limiter: instant attack, ~100 ms release, gain interpolated across the hop (no steps)
            pk = float(np.abs(out).max())
            target = min(1.0, LIM / pk) if pk > 0 else 1.0
            new_g = target if target < lim_g else lim_g + (1.0 - lim_g) * 0.1
            if new_g < lim_g:  # attack: reach the new gain before the peak can pass
                gv = np.full(HOP, new_g, np.float32)
            else:
                gv = np.linspace(lim_g, new_g, HOP, dtype=np.float32)
            lim_g = new_g
            out = np.clip(out * gv, -LIM, LIM).astype(np.float32)
            lib.ec_write(out.ctypes.data_as(fp), HOP)
            fill = lib.ec_out_fill()
            min_fill = min(min_fill, fill)
            max_ms = max(max_ms, (time.perf_counter() - t0) * 1e3)
            now = time.monotonic()
            if now - t_stat >= 1.0:
                lib.ec_stats(stats)
                q = stats[2] or 1024
                # steady state the queue never needs more than one quantum + PREFILL; trim one hop if it grew
                if min_fill > q + PREFILL + HOP and hops > 200:
                    lib.ec_out_drop(HOP)
                    trims += 1
                cpu = time.process_time()
                emit(ev="stats", muted=muted, cpu=round(100 * (cpu - cpu0) / (now - t_stat), 1), under=stats[0], over=stats[1],
                     quantum=q, rate=stats[3], fill=min_fill, max_ms=round(max_ms, 2), trims=trims,
                     latency_ms=round((min_fill + q) / 48 + 20, 1), mode=mode, gain=[round(float(x), 5) for x in gl],
                     agc_db=round(agc_db, 1), speech_db=round(float(np.median(lvls)), 1) if lvls else None)
                lvls = []
                t_stat, cpu0, min_fill, max_ms = now, cpu, 1 << 30, 0.0
    finally:
        lib.ec_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
