# EchoCancel — personalized mic echo cancellation

Use desktop speakers (no headset) in voice chat without teammates hearing echo/game audio.
**Current approach (since 2026-12-05): a personalized neural model** (DeepFilterNet3 fork + stereo speaker
reference) → virtual mic any app can select, with a tray switch Voice / Share / Raw.

## Read first
- **`docs/2026-12-05-aec3-baseline.md`** — full log of the 2026-12-05 session: AEC3 baseline, why linear AEC fails
  here (time-varying path), neural model, data, training runs preA/preB/preC/preV, results, all decisions.
- `docs/2026-11-19-mic-tests.md` — old-room mic tests. `docs/original-brief.md` — starting brief, reference only.
- Consultations (Gemini + Fable): `docs/consult-brief-neural-aec.md`, `docs/consult-modes.md`.

## Mode design (final, user decision 2026-12-05)
- **Voice** = the model's single Voice head · **Share** = Voice + PC app audio mixed digitally in PipeWire, apps by
  **blocklist (Discord, Slack)**; the model's reference stays the FULL speaker signal · **Raw** = bypass.
- Clean mode/head dropped (no use case, fights the Voice objective) — strip its layers at export.
- Share pitfalls (from consult): never mix the full monitor (feedback); PC audio ~−12 dB under voice + limiter;
  delay PC tap ~20–30 ms; meeting apps' noise suppression off for Share; ramp switches 50 ms, never recreate the
  virtual source; loud tray indicator + auto-revert.

## Status (2026-12-06): DONE, installed, in daily use
- Model: **preV-40k** (`nn/runs/preV/ckpt-0040000.pt`, ema). User verdict: "removal is 99.9, good enough";
  no personal voice recordings (more work than gain). Exported via `nn/stream.py` to
  `micapp/models/aecnet-voice.onnx` (streaming, bit-exact to −131 dB).
- Runtime **`micapp/`** installed as the systemd user service `echocancel-tray.service` (autostarts with the
  session). Virtual source `echocancel_mic` ("EchoCancel Mic", null-audio-sink Audio/Source/Virtual, created by
  the tray with `pw-cli create-node … object.linger=true`).
- Live numbers: latency ~62 ms; model 6.5 % of a core (bench), 13–15 % of a core live with I/O; 0.9 % while
  muted; tray alone ~45 MB, engine +85 MB only while loaded.
- Load/unload (user's explicit wish; the engine is a separate process that EXITS when not needed): start when an
  app reads EchoCancel Mic and the mic isn't muted > 5 min; stop after 10 s without readers or 5 min muted.
  SoloCast tap-to-mute = ALSA 'Mic Capture Switch' (event via `alsactl monitor`); muted mic sends exact zeros ->
  worker skips the model, on unmute resets it + 250 ms silence + fade (kills the tap thump). The mute-tap thump
  (~30 ms before zeros) still leaks attenuated (−27…−56 dB).
- Git repo initialised (main, initial commit); user is creating the remote to push to.
- Browser apps (Discord web, Teams, Meet): Chromium applies its own AEC3 + NS + AGC (sites request them; no
  global switch) -> muffles our output. Fix: extension `extension/ (in this repo)` forces them
  off only when the opened mic is "EchoCancel Mic". Output level is automatic (user: no loudness settings): AGC (adapts only on voice, target −20 dBFS
  pre-compressor, 0..+30 dB, ~2.5 s) -> compressor (T −28, 4:1, makeup 17 dB) -> limiter −1 dBFS; speech ≈ −10 dBFS.
  Tray locks EchoCancel Mic's PipeWire volume at 100 % (Brave's AGC had turned it down to 82 %). Engine asks
  RealtimeKit for nice −11 (browsers run the graph at 128–256 frames -> underrun gaps otherwise).
  Share caveat: Discord in a browser plays as "Brave" -> the "discord" blocklist won't catch it.
- Open / known: Share mode not tested live (and with Discord in a browser its playback is "Brave", so the
  blocklist won't catch it — use the Discord desktop app or never Share in browser calls); mute-tap thump still
  leaks attenuated; Discord mic test shows some own-voice echo (expected, see log); underruns at small quanta
  should be rarer with nice −11 — check `journalctl --user -u echocancel-tray | grep under`.

## Hardware / audio graph
- Mic: **HyperX SoloCast 2** (USB, `alsa_input.usb-HP__Inc_HyperX_SoloCast_2_C1W6271NX9-00.analog-stereo`, mono
  duplicated to 2ch, hw gain 418/444 ≈ +18 dB = PipeWire 94 %, **tap-to-mute on top**). Speakers: **Edifier
  S360DB** 2.1 (DSP + **wireless sub**) on onboard ALC1220 line out (`alsa_output.pci-0000_0c_00.4.analog-stereo`).
  User's normal speaker volume ~30–36 %; never raise it above the current level when testing.
- Measured: mic = ref + sink_dB − 19.5 dB (1 kHz, linear); speaker path wanders 2–7 samples / few s (not PipeWire
  clocking) → linear AEC caps at ~3–10 dB; that's why the model is neural.

## Tools (all `uv run`)
- `micapp/`: `app.py` tray (pw-dump -m watcher, mute watcher, rules, Share linking), `worker.py` engine process
  (libecpw.so filter + model, JSON lines on stdin/stdout), `engine.py` torch-free ONNX runner, `ecpw.c` PipeWire
  filter (5 in: mic, ref L/R, share L/R; 1 out; RT callback only copies to lock-free rings), `install.sh`.
  Logs: `journalctl --user -u echocancel-tray`. Rebuild filter: `micapp/build.sh` (headers: third_party/pw-include).
- `aec/live.py --player-only` → http://127.0.0.1:8766: take player (sync A/B of all tracks in
  `recordings/aec/variants/<take>/`, envelope cache in `.cache/`, keys 1–9). Without `--player-only` it also opens
  live mic/AEC/ref streams (needs `aec/run.sh` AEC3 instance) — don't leave those running.
- `aec/capture3.conf` (`pipewire -c`) → aligned 3-ch source mic+refL+refR; `nn/record_echo.py --hours H`
  plays FMA/speech/sfx through the speakers (≤ current volume) and records real echo → `recordings/echo/<session>/`.
- `nn/train.py` (see `--help`; `--heads voice`, `--p-real`, `--init`, `--resume`, NaN guard + rollback),
  `nn/aecnet.py` (model), `nn/sim.py` (GPU simulator + RealEcho loader), `nn/dtln.py` (DTLN-aec baseline),
  `nn/aec3_offline` (`aec/offline/`, offline AEC3), `nn/dehum.py` (shelved adaptive tone remover).
- AEC3 setup (historic): `aec/run.sh` + `aec/aec3.conf`, private webrtc 1.3 build in `third_party/`.

## Pitfalls (learned the hard way)
- Never `pkill -f`/`pgrep -f` with a pattern that appears in the calling shell's own command line (kills/matches it).
- Speaker crackling = xruns: caused by a WirePlumber driver rule (removed) + low-latency (20 ms) parec/AEC streams +
  load. Keep helper streams ≥ 200 ms latency, stop them when idle, check `pw-top` ERR. A WirePlumber restart resets
  volumes (restore sink 30–36 %, mic 94 %).
- Ask the user before any test that plays sound or records the mic (they make the room quiet first).
- DataShare is NTFS (ntfs-3g, slowish): keep datasets as big shards, ≤ 50 GB total (now ~29 GB).

## User context
- AI researcher; strong in Python/PyTorch. Use `uv`. Mic ~45–60° off-axis, ~30–40 cm, on a desk pad.
- Consult Fable/Gemini freely when unsure about a design choice (user's explicit wish), even when they're away.
