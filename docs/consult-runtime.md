# Consultation brief: real-time runtime + tray app for a neural echo-cancelling virtual mic (Linux/PipeWire)

## Goal
A virtual microphone ("EchoCancel Mic") that any app (Discord, Slack, games, browser meetings) can select. It runs
a small neural echo canceller on the physical mic using the speaker output as reference, so teammates never
hear the user's desktop speakers. A tray icon switches modes:
- **Voice** — model output (user's voice only; echo, keyboard, room noise removed). Default.
- **Share** — Voice + PC app audio mixed in digitally (apps chosen by a **blocklist: Discord, Slack**, i.e. every
  other playback stream is shared). The model's reference stays the FULL speaker signal.
- **Raw** — bypass (plain mic).
The mic is **unused most of the time** (only in calls / gaming sessions). The user explicitly wants smart
load / unload / pause so the system isn't bogged down when nobody is listening.

## System
- Ryzen 7 5800X (8C/16T), 32 GB RAM (~8 GB typically available), Pop!_OS (GNOME, X11), NVIDIA GPU (not to be
  used by this runtime — it's busy with other work).
- PipeWire 1.0.3, WirePlumber 0.4.17, pipewire-pulse. Graph quantum default 1024 @ 48 kHz (min 32, max 2048).
- Mic: HyperX SoloCast 2 (USB). Speakers: Edifier 2.1 on onboard ALC1220 line out.
- Python tooling via `uv`; GTK3 + AyatanaAppIndicator3 available (GNOME appindicator extension enabled).
- **Past incident:** speaker crackling (24k xruns) caused by a WirePlumber driver rule + several helper streams
  requesting 20 ms latency + load. Fixed by removing the rule and keeping helper streams at >= 200 ms latency.
  So low-latency streams are a known risk on this machine.

## The model (done, measured)
- Streaming ONNX graph, 2.97 M params, 12 MB file. Per 10 ms hop (480 samples @ 48 kHz): inputs = mic spectrum +
  stereo reference spectra + 14 state tensors; numpy STFT/iSTFT outside. Algorithmic latency 20 ms.
  Bit-exact vs the training model (−131 dB difference).
- **CPU (ONNX Runtime, 1 intra-op thread):** 0.65 ms mean / 0.95 ms p99 / 2 ms max per 10 ms hop =
  **6.5 % of one core** (~0.4 % of the whole CPU). 2 threads: no gain.
- **RAM (torch-free engine: python + numpy + onnxruntime + session):** 13 MB python, 35 MB with numpy,
  **85 MB with the ONNX session** (arena disabled). GTK + AppIndicator in python alone: ~33 MB.
  (With PyTorch imported it would be ~520 MB — not used at runtime.)
- **Cold start:** imports 61 ms + session load 71 ms + first hop 1.3 ms ≈ 140 ms.
- Model state warms up within a few hundred ms (feature EMAs with ~1 s time constant, 32-frame reference window).
- **Reference subtlety:** the speaker sink monitor is PRE-volume; the model expects the reference scaled by the
  current sink volume (linear gain from `pactl get-sink-volume`, cubic mapping), so the runtime must track volume
  changes and mute.
- Mic and reference must be sample-aligned (or at least constant-offset; the model's attention covers 0–310 ms
  of lag, trained with a wandering 2–7-sample offset). Currently done with a standalone PipeWire instance using
  `libpipewire-module-combine-stream` (3-ch source: mic + monitor L/R, pulled in the same graph cycle,
  node.latency 1024/48000).

## Draft architecture (please critique)
1. **Virtual mic:** `libpipewire-module-loopback` (or null-sink) with `media.class = Audio/Source/Virtual`,
   created once at login (PipeWire drop-in conf), never recreated on mode switches.
2. **Engine process** (python, numpy + ORT): reads the aligned 3-ch capture (combine-stream) via a `pw-record`
   pipe, runs the model per 480 samples, writes mono to the loopback's sink side via a `pw-play` pipe.
   Alternative: a single pipewire-jack client (python `jack`) with 3 in / 1 out ports and the model inside the
   process callback (inherently aligned, no pipes) — but JACK clients may push the graph quantum down.
3. **Share:** a null sink "EchoCancel Share"; a watcher (pw-dump / `pactl subscribe`) links every playback
   stream except Discord/Slack into it (in addition to the speakers); the engine reads its monitor as extra
   channels, mixes at ~−12 dB under the voice + limiter, PC tap delayed ~20 ms, 50 ms gain ramps on switches.
4. **Raw:** engine copies the mic through (no model), or the loopback is relinked to the mic directly.
5. **Idle management (the main question):** watch whether any app is reading the virtual mic (links on its
   output ports / node state running vs. idle/suspended). States:
   - *Active:* capture + model running.
   - *Paused:* no consumer → stop the capture pipes (mic and monitor no longer opened by us; graph load gone),
     keep the ORT session loaded. Resume = start capture, reset model state.
   - *Unloaded:* paused for > N minutes → drop the ORT session / exit the engine worker; tray stays
     (~35 MB). Resume costs ~140 ms + capture start.
   Output silence (or raw mic?) while warming up.
6. **Tray** (GTK3 + AyatanaAppIndicator): mode radio items, status (Active/Paused/Unloaded, CPU %), loud
   indicator when Share is on, auto-revert Share → Voice when the consumer disconnects; launched as a systemd
   user service.

## Questions
1. Is the idle strategy right? Is the "unloaded" tier even worth it for 85 MB / 140 ms, or is "paused with the
   session loaded" enough? Best way to detect "someone is reading the virtual mic" on PipeWire 1.0 (node state
   via pw-dump/pw-mon, links, `pactl subscribe`, or a WirePlumber Lua script)? Pitfalls (apps that keep the mic
   open permanently, e.g. Discord with voice activity, browsers holding the stream; Steam).
2. Audio I/O: pw-record/pw-play pipes vs. pipewire-jack client vs. a small native helper (C, libpipewire
   filter API, ~200 lines) that does I/O and calls into the model? Which gives stable alignment, low latency
   and no xrun risk given the crackling history? What latency/quantum to request (budget: total added
   latency ≤ ~60 ms is fine for voice chat)?
3. Virtual source type: loopback module vs. null-sink vs. the engine itself registering as an
   `Audio/Source/Virtual` node (native helper). Which behaves best with Discord/Chrome/Firefox/Steam (device
   lists, default device, sample rates, reconnects when the engine restarts)?
4. Should the engine keep the mic opened while "paused" to avoid the startup click / re-warmup, or close it so
   the mic is truly idle? (SoloCast has its own tap-to-mute LED; opening it costs nothing visible.)
5. Share-mode implementation: is "link every non-blocklisted playback stream into a share null sink" robust
   (new streams, apps that move sinks, browser tabs being one stream)? Simpler alternatives?
6. Anything else that will bite: suspend/resume, PipeWire restarts, USB mic replugs, sample-rate switches,
   default-source changes, volume tracking accuracy (hardware vs software volume), CPU frequency scaling
   causing p99 spikes, Python GC pauses.

Please be concrete and opinionated: give the architecture you would build, with the specific PipeWire
mechanisms (module names, properties), and rank the risks.
