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

## Status (2026-12-06, morning)
- **preV DONE — new best (`nn/runs/preV/ckpt-0040000.pt`, ema)**: beats preB on every metric (see log). Voice-only fine-tune from `nn/runs/preC/ckpt-0005000.pt`, 40k steps, 4.1 it/s):
  `nn/runs_preV.log`, ckpts `nn/runs/preV/ckpt-*.pt` (use the `ema` weights), renders every 5k into
  `recordings/aec/variants/<take>/aecnet-preV-<N>k-voice.wav`.
- Previous best: **preB-70k Voice** — user: "if DTLN was 90 %, this is 99 %". Held-out real echo removed 87–95 dB
  (far-end speech 94 dB, 42 without ref). Weak spot: user's voice during double-talk −2…−3 dB
  (DTLN −0.2…−0.4); preV targets this.
- User is **not sure personal voice recordings are needed** for further fine-tuning — decide after hearing preV.
- Next: user A/B listen (player: dtln512 / preB-70k / preV-40k) →
  ONNX export + CPU benchmark → real-time PipeWire virtual mic + tray (Voice/Share/Raw).

## Hardware / audio graph
- Mic: **HyperX SoloCast 2** (USB, `alsa_input.usb-HP__Inc_HyperX_SoloCast_2_C1W6271NX9-00.analog-stereo`, mono
  duplicated to 2ch, hw gain 418/444 ≈ +18 dB = PipeWire 94 %, **tap-to-mute on top**). Speakers: **Edifier
  S360DB** 2.1 (DSP + **wireless sub**) on onboard ALC1220 line out (`alsa_output.pci-0000_0c_00.4.analog-stereo`).
  User's normal speaker volume ~30–36 %; never raise it above the current level when testing.
- Measured: mic = ref + sink_dB − 19.5 dB (1 kHz, linear); speaker path wanders 2–7 samples / few s (not PipeWire
  clocking) → linear AEC caps at ~3–10 dB; that's why the model is neural.

## Tools (all `uv run`)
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
