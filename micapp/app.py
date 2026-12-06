"""EchoCancel tray: virtual mic "EchoCancel Mic" with modes Voice / Share / Raw and automatic load/unload.

    micapp/.venv/bin/python micapp/app.py        (normally via the systemd user unit, see install.sh)

Pieces:
- PipeWire watcher: one long-lived `pw-dump -m` (event driven). Tracks the virtual mic and who reads it, the
  speaker sink volume/mute (-> reference gain for the model) and playback streams (Share mode).
- Mute watcher: `alsactl monitor` on the SoloCast card; its tap-to-mute button flips 'Mic Capture Switch'.
- Engine worker (worker.py): separate process, started/stopped by the rules below. Stopped = mic closed,
  no graph load, ~0 MB (only this tray, ~35 MB, stays).
    start: an app is reading EchoCancel Mic  AND  mic not muted for > 5 min
    stop:  nobody reading for > 10 s  OR  muted for > 5 min        (unmute -> start again)
- Share: a temporary sink "echocancel_share"; every playback stream except the blocklist (Discord, Slack, any
  WebRTC call audio, our own nodes) is additionally linked into it; the engine mixes it under the voice.
  Share reverts to Voice when the last reader leaves.
"""
from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import gi

gi.require_version("Gtk", "3.0")
gi.require_version("AyatanaAppIndicator3", "0.1")
from gi.repository import AyatanaAppIndicator3 as AI  # noqa: E402
from gi.repository import GLib, Gtk  # noqa: E402

HERE = Path(__file__).resolve().parent
PY = str(HERE / ".venv" / "bin" / "python")
VMIC, ENGINE, SHARE = "echocancel_mic", "echocancel_engine", "echocancel_share"
MIC = os.environ.get("EC_MIC", "alsa_input.usb-HP__Inc_HyperX_SoloCast_2_C1W6271NX9-00.analog-stereo")
SINK = os.environ.get("EC_SINK", "alsa_output.pci-0000_0c_00.4.analog-stereo")
BLOCK = ("discord", "vesktop", "webcord", "slack", "webrtc voiceengine", "echocancel")
IDLE_STOP_S, MUTE_STOP_S = 10.0, 300.0
CONFIG = Path.home() / ".config" / "echocancel" / "config.json"
LOUDNESS = (("Normal", 14), ("Loud", 17), ("Louder", 20))  # compressor makeup dB -> speech ~ -15 / -13 / -11 dBFS

VMIC_PROPS = ("{ factory.name=support.null-audio-sink node.name=" + VMIC + " node.description=\"EchoCancel Mic\" "
              "media.class=Audio/Source/Virtual audio.rate=48000 audio.channels=1 audio.position=[ MONO ] "
              "priority.driver=1 priority.session=100 object.linger=true monitor.channel-volumes=true }")
SHARE_PROPS = ("{ factory.name=support.null-audio-sink node.name=" + SHARE + " node.description=\"EchoCancel Share\" "
               "media.class=Audio/Sink audio.rate=48000 audio.channels=2 audio.position=[ FL FR ] "
               "priority.driver=1 priority.session=0 node.passive=true object.linger=true }")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ----------------------------------------------------------------------------------------------------------------
class PwWatch(threading.Thread):
    """Mirror of the PipeWire registry from `pw-dump -m`. Calls on_change() (from this thread) after each batch."""

    def __init__(self, on_change):
        super().__init__(daemon=True)
        self.objs: dict[int, dict] = {}
        self.lock = threading.Lock()
        self.on_change = on_change

    def run(self):
        dec = json.JSONDecoder()
        while True:
            p = subprocess.Popen(["pw-dump", "-m", "-N"], stdout=subprocess.PIPE, text=True)
            buf = ""
            for line in p.stdout:
                buf += line
                if not line.startswith("]"):
                    continue
                try:
                    batch, _ = dec.raw_decode(buf)
                except json.JSONDecodeError:
                    continue
                buf = ""
                with self.lock:
                    for o in batch:
                        if o.get("info") is None and "type" not in o:
                            self.objs.pop(o["id"], None)
                        elif o["id"] in self.objs and o.get("info") is not None:
                            self.objs[o["id"]].update(o)
                        else:
                            self.objs[o["id"]] = o
                self.on_change()
            log("pw-dump exited, restarting")
            with self.lock:
                self.objs.clear()
            time.sleep(2)

    # ---- queries (call with lock held via snapshot())
    def snapshot(self):
        with self.lock:
            return dict(self.objs)


def props(o):
    return (o.get("info") or {}).get("props") or {}


def node_by_name(objs, name):
    for o in objs.values():
        if o.get("type", "").endswith("Node") and props(o).get("node.name") == name:
            return o
    return None


def consumers(objs):
    """Apps (not us, not level meters) whose running node is linked to the virtual mic's output."""
    vm = node_by_name(objs, VMIC)
    if not vm:
        return []
    out = set()
    for o in objs.values():
        if not o.get("type", "").endswith("Link"):
            continue
        i = o.get("info") or {}
        if i.get("output-node-id") != vm["id"]:
            continue
        n = objs.get(i.get("input-node-id"))
        if not n:
            continue
        p = props(n)
        if p.get("node.name", "").startswith("echocancel") or str(p.get("stream.monitor", "")).lower() == "true":
            continue
        if p.get("media.name") == "Peak detect" or (n.get("info") or {}).get("state") != "running":
            continue
        out.add(p.get("application.name") or p.get("application.process.binary") or p.get("node.name", "?"))
    return sorted(out)


def sink_gain(objs):
    n = node_by_name(objs, SINK)
    if not n:
        return [0.0, 0.0]
    for pr in (n["info"].get("params") or {}).get("Props", []):
        if "channelVolumes" in pr:
            if pr.get("mute"):
                return [0.0, 0.0]
            v = pr["channelVolumes"]
            v = (v * 2)[:2] if len(v) == 1 else v[:2]
            return [float(x) * float(pr.get("volume", 1.0)) for x in v]
    return [0.0, 0.0]


def blocked(p):
    s = " ".join(str(p.get(k, "")) for k in ("application.name", "application.process.binary", "node.name",
                                               "media.name")).lower()
    return any(b in s for b in BLOCK)


def share_plan(objs):
    """(port links wanted [(out_port_id, in_port_id)], shared app names) for Share mode."""
    sh = node_by_name(objs, SHARE)
    if not sh:
        return [], []
    ports = [o for o in objs.values() if o.get("type", "").endswith("Port")]
    sin = {props(p).get("audio.channel"): p["id"] for p in ports
           if props(p).get("node.id") == sh["id"] and (p.get("info") or {}).get("direction") == "input"}
    want, names = [], set()
    for n in objs.values():
        p = props(n)
        if not n.get("type", "").endswith("Node") or p.get("media.class") != "Stream/Output/Audio" or blocked(p):
            continue
        outs = [q for q in ports if props(q).get("node.id") == n["id"] and (q.get("info") or {}).get("direction") == "output"
                and str(props(q).get("port.monitor", "")).lower() != "true"]
        if not outs:
            continue
        names.add(p.get("application.name") or p.get("node.name", "?"))
        for q in outs:
            ch = props(q).get("audio.channel", "MONO")
            for tgt in (["FL", "FR"] if ch in ("MONO", "UNK") else [ch]):
                if tgt in sin:
                    want.append((q["id"], sin[tgt]))
    return want, sorted(names)


def existing_links(objs):
    return {((o.get("info") or {}).get("output-port-id"), (o.get("info") or {}).get("input-port-id"))
            for o in objs.values() if o.get("type", "").endswith("Link")}


# ----------------------------------------------------------------------------------------------------------------
class MuteWatch(threading.Thread):
    """SoloCast tap-to-mute via its ALSA 'Mic Capture Switch' (event driven with alsactl monitor)."""

    def __init__(self, on_change):
        super().__init__(daemon=True)
        self.muted = None  # None = mic not found
        self.on_change = on_change

    @staticmethod
    def card():
        try:
            for line in open("/proc/asound/cards"):
                if "SoloCast" in line:
                    return int(line.split()[0])
        except OSError:
            pass
        return None

    def read(self, c):
        r = subprocess.run(["amixer", "-c", str(c), "cget", "name=Mic Capture Switch"], capture_output=True, text=True)
        m = re.search(r": values=(on|off)", r.stdout)
        return None if not m else m.group(1) == "off"

    def set(self, v):
        if v != self.muted:
            self.muted = v
            self.on_change()

    def run(self):
        while True:
            c = self.card()
            if c is None:
                self.set(None)
                time.sleep(5)
                continue
            self.set(self.read(c))
            p = subprocess.Popen(["stdbuf", "-oL", "alsactl", "monitor", f"hw:{c}"], stdout=subprocess.PIPE, text=True)
            for line in p.stdout:
                if "Capture Switch" in line:
                    self.set(self.read(c))
            self.set(None)
            time.sleep(2)


# ----------------------------------------------------------------------------------------------------------------
class Worker:
    def __init__(self, on_stats):
        self.p = None
        self.on_stats = on_stats
        self.last = {}

    @property
    def running(self):
        return self.p is not None and self.p.poll() is None

    def start(self, mode, gain, makeup_db):
        log("engine start")
        self.p = subprocess.Popen([PY, str(HERE / "worker.py")], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  text=True, cwd=str(HERE), start_new_session=True)
        self.send(mode=mode, ref_gain=gain, makeup_db=makeup_db)
        threading.Thread(target=self._read, args=(self.p,), daemon=True).start()

    def _read(self, p):
        for line in p.stdout:
            try:
                d = json.loads(line)
            except ValueError:
                continue
            self.last = d
            self.n_stats = getattr(self, "n_stats", 0) + (d.get("ev") == "stats")
            if d.get("ev") != "stats" or self.n_stats % 10 == 1:
                log("engine:", d)
            GLib.idle_add(self.on_stats, d)

    def send(self, **kw):
        if self.running:
            try:
                self.p.stdin.write(json.dumps(kw) + "\n")
                self.p.stdin.flush()
            except (BrokenPipeError, OSError):
                pass

    def stop(self):
        if not self.p:
            return
        log("engine stop")
        self.send(quit=True)
        try:
            self.p.stdin.close()
            self.p.wait(2)
        except Exception:
            self.p.kill()
        self.p, self.last = None, {}


# ----------------------------------------------------------------------------------------------------------------
class App:
    def __init__(self):
        self.mode = "voice"
        try:
            self.cfg = json.loads(CONFIG.read_text())
        except (OSError, ValueError):
            self.cfg = {}
        self.makeup_db = float(self.cfg.get("makeup_db", 17))
        self.cons: list[str] = []
        self.shared: list[str] = []
        self.gain = [0.0, 0.0]
        self.last_cons = 0.0
        self.mute_since = None
        self.next_start = 0.0
        self.mic_id = None
        self.dirty = threading.Event()
        self.worker = Worker(self.on_stats)
        self.pw = PwWatch(self.dirty.set)
        self.mute = MuteWatch(self.dirty.set)
        self.build_ui()
        self.pw.start()
        self.mute.start()
        GLib.timeout_add(500, self.tick)

    # ---- UI
    def build_ui(self):
        self.ind = AI.Indicator.new("echocancel", "audio-input-microphone-symbolic", AI.IndicatorCategory.HARDWARE)
        self.ind.set_status(AI.IndicatorStatus.ACTIVE)
        m = Gtk.Menu()
        self.i_state = Gtk.MenuItem(label="…")
        self.i_cons = Gtk.MenuItem(label="")
        self.i_stats = Gtk.MenuItem(label="")
        for i in (self.i_state, self.i_cons, self.i_stats):
            i.set_sensitive(False)
            m.append(i)
        m.append(Gtk.SeparatorMenuItem())
        self.radios, grp = {}, None
        for key, label in (("voice", "Voice — my voice only"), ("share", "Share — voice + PC audio"),
                           ("raw", "Raw — plain mic")):
            r = Gtk.RadioMenuItem.new_with_label_from_widget(grp, label)
            grp = grp or r
            r.connect("toggled", self.on_mode, key)
            self.radios[key] = r
            m.append(r)
        m.append(Gtk.SeparatorMenuItem())
        gi_ = Gtk.MenuItem(label="Loudness")
        sub, ggrp = Gtk.Menu(), None
        for name, gdb in LOUDNESS:
            r = Gtk.RadioMenuItem.new_with_label_from_widget(ggrp, name)
            ggrp = ggrp or r
            r.set_active(abs(gdb - self.makeup_db) < 0.1)
            r.connect("toggled", self.on_gain, gdb)
            sub.append(r)
        gi_.set_submenu(sub)
        m.append(gi_)
        self.i_shared = Gtk.MenuItem(label="")
        self.i_shared.set_sensitive(False)
        m.append(self.i_shared)
        m.append(Gtk.SeparatorMenuItem())
        q = Gtk.MenuItem(label="Quit")
        q.connect("activate", lambda *_: self.quit())
        m.append(q)
        m.show_all()
        self.i_shared.hide()
        self.ind.set_menu(m)

    def on_mode(self, item, key):
        if not item.get_active() or key == self.mode:
            return
        self.set_mode(key)

    def on_gain(self, item, gdb):
        if not item.get_active():
            return
        if abs(gdb - self.makeup_db) < 0.1:
            return
        self.makeup_db = float(gdb)
        self.cfg["makeup_db"] = gdb
        CONFIG.parent.mkdir(parents=True, exist_ok=True)
        CONFIG.write_text(json.dumps(self.cfg))
        log("loudness makeup", gdb, "dB")
        self.worker.send(makeup_db=self.makeup_db)

    def set_mode(self, key):
        log("mode", key)
        self.mode = key
        if not self.radios[key].get_active():
            self.radios[key].set_active(True)
        if key == "share":
            if not node_by_name(self.pw.snapshot(), SHARE):
                subprocess.run(["pw-cli", "create-node", "adapter", SHARE_PROPS], capture_output=True)
        else:
            self.destroy_share()
        self.worker.send(mode=key)
        self.refresh()

    def destroy_share(self):
        n = node_by_name(self.pw.snapshot(), SHARE)
        if n:
            subprocess.run(["pw-cli", "destroy", str(n["id"])], capture_output=True)

    def on_stats(self, d):
        if d.get("ev") == "stats":
            lv = f" · speech {d['speech_db']:.0f} dBFS" if d.get("speech_db") is not None else ""
            self.i_stats.set_label(f"CPU {d['cpu']:.0f} % of a core · latency ~{d['latency_ms']:.0f} ms · "
                                   f"glitches {d['under']}{lv}")
        return False

    def refresh(self):
        run = self.worker.running
        muted = self.mute.muted
        if run:
            st = "Active"
        elif muted and self.cons:
            st = "Unloaded (mic muted > 5 min)" if self.long_muted() else "Starting…"
        else:
            st = "Unloaded (no app using EchoCancel Mic)"
        st += {True: " · mic muted", False: "", None: " · mic not found"}[muted]
        self.i_state.set_label(st)
        line = f"{st} | mode {self.mode} | readers {self.cons} | ref gain {[round(x, 5) for x in self.gain]}"
        if line != getattr(self, "_last_line", None):
            self._last_line = line
            log(line)
        self.i_cons.set_label("Used by: " + (", ".join(self.cons) if self.cons else "—"))
        if not run:
            self.i_stats.set_label("")
        # icon: mute state first (what the user checks at a glance), then idle vs. active, then mode
        if muted is None:
            icon = "microphone-disabled-symbolic"
        elif muted:
            icon = "microphone-sensitivity-muted-symbolic"
        elif not run:
            icon = "microphone-sensitivity-low-symbolic"
        else:
            icon = "microphone-sensitivity-high-symbolic"  # mode is shown as text (SHARE / RAW)
        self.ind.set_icon_full(icon, st)
        self.ind.set_label({"voice": "", "share": " SHARE", "raw": " RAW"}[self.mode], "")
        if self.mode == "share":
            self.i_shared.set_label("Sharing: " + (", ".join(self.shared) if self.shared else "nothing playing"))
            self.i_shared.show()
        else:
            self.i_shared.hide()

    def long_muted(self):
        return self.mute.muted and self.mute_since is not None and time.monotonic() - self.mute_since > MUTE_STOP_S

    # ---- control loop (GTK main thread, every 500 ms)
    def tick(self):
        now = time.monotonic()
        objs = self.pw.snapshot()
        if self.pw.objs and not node_by_name(objs, VMIC):
            log("creating virtual mic")
            subprocess.run(["pw-cli", "create-node", "adapter", VMIC_PROPS], capture_output=True)
        self.cons = consumers(objs)
        if self.cons:
            self.last_cons = now
        if self.mute.muted:
            self.mute_since = self.mute_since or now
        else:
            self.mute_since = None
        g = sink_gain(objs)
        if g != self.gain:
            self.gain = g
            self.worker.send(ref_gain=g)
        mic = node_by_name(objs, MIC)
        mic_id = mic["id"] if mic else None
        if mic_id != self.mic_id:
            self.mic_id = mic_id
            if mic_id is not None:
                self.worker.send(relink=True)
        # run / stop rules
        if self.worker.running:
            if now - self.last_cons > IDLE_STOP_S or self.long_muted() or mic_id is None:
                self.worker.stop()
                if not self.cons and self.mode == "share":
                    self.set_mode("voice")
        elif self.cons and not self.long_muted() and mic_id is not None and now >= self.next_start:
            if self.worker.p is not None:  # died on its own
                log("engine exited with", self.worker.p.returncode)
                self.next_start = now + 3
                self.worker.p = None
            else:
                self.worker.start(self.mode, self.gain, self.makeup_db)
        # Share: keep every allowed playback stream linked into the share sink
        if self.mode == "share":
            want, self.shared = share_plan(objs)
            have = existing_links(objs)
            for o, i in want:
                if (o, i) not in have:
                    subprocess.run(["pw-link", str(o), str(i)], capture_output=True)
        self.refresh()
        return True

    def quit(self):
        self.worker.stop()
        self.destroy_share()
        Gtk.main_quit()


def main():
    app = App()
    signal.signal(signal.SIGTERM, lambda *_: GLib.idle_add(app.quit))
    GLib.unix_signal_add(GLib.PRIORITY_DEFAULT, signal.SIGINT, lambda: app.quit() or False)
    Gtk.main()


if __name__ == "__main__":
    sys.exit(main())
