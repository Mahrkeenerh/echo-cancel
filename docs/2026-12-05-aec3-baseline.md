# 2026-12-05: AEC3 baseline (new room)

Setup: see CLAUDE.md "AEC3 setup". Take `recordings/aec/20261205-121613-*` (68 s):
silence 0–12.5 s · music 12.5–41 s · voice 47.5–54 s · music + voice 58–67 s.
AGC, NS and transient suppression were off (pure AEC3). AEC output is 1788 samples (37 ms) behind raw.

## Numbers (Welch, octave bands, dBFS)
| phase | | 125 | 250 | 500 | 1k | 2k | 4k | 8k |
|---|---|---|---|---|---|---|---|---|
| music only | AEC − raw | −18.7 | −13.7 | −19.8 | −24.0 | −15.4 | −16.1 | −19.2 |
| voice only | AEC − raw | −2.1 | −0.8 | −0.3 | 0.0 | +0.1 | +0.1 | −1.4 |
| double-talk | AEC − raw | −3.4 | −1.5 | −2.9 | −4.9 | **−10.7** | **−13.1** | **−24.6** |

- Music only: AEC output sits at the mic noise floor (−70 dBFS, 150 Hz–6 kHz band) most of the time,
  with short bumps to −57…−62 → the "artefacts here and there" the user heard. User verdict: "damn solid".
- Voice only: transparent (≈ 0 dB).
- **Double-talk: muffled.** The AEC3 suppressor (nonlinear stage) cuts 2 kHz+ by 11–25 dB even though the
  voice was ~9–12 dB *above* the music echo in those bands (music-only raw: 2k −67.8, 4k −76.1; voice:
  2k −58.7, 4k −64.3). Consonants/clarity gone. Low bands where voice dominates pass. → The suppressor is
  too conservative, not the linear filter.
- Ringing the user heard in the raw mic: **2156 Hz tone** (+28.5 dB over the surrounding noise, abs −85.7 dBFS:
  coil/USB whine, only audible with big boost) and **58.6 Hz** hum. AEC doesn't touch either (expected).
- Keyboard/mouse clicks and handling noise pass through (expected: AEC only removes the speakers).

## Available in webrtc-audio-processing 1.3 (checked headers)
- `EchoCanceller3Config` (full tuning, incl. `suppressor.*`) via `AudioProcessingBuilder::SetEchoControlFactory`.
- `export_linear_aec_output` + `AudioProcessing::GetLinearAecOutput()` → linear-filter-only output
  (no suppressor), the natural input for a learned residual-echo suppressor.
- Built-in NS (stationary noise, would handle the whine/hum) and transient suppression (weak on clicks).

## User's target: 3 modes, switched from a top-bar panel
- **All**: everything incl. speakers; only the whine/hum removed.
- **Clean**: everything in the room except the speakers (clicks stay).
- **Voice**: voice only: no speakers, clicks, fidgeting/handling noise.

## Why double-talk is muffled (offline analysis, `aec/offline/`)
- `aec/offline/aec3_offline` (C++, links our webrtc 1.3 build) runs AEC3 on recorded takes; exports full
  output + linear-filter-only output (16 kHz); keys for suppressor tuning, `f.len`, `stereo=1`.
  Offline default == live result (validated). `sweep.py` = synthetic double-talk (voice-only clip mixed
  into music-only clip, clean voice known).
- **Suppressor tuning can't fix it**: 6 variants all cut 2k+ by 8–17 dB in double-talk.
- **Root cause: the linear filter removes only ~3–10 dB** (2–4 dB above 1.2 kHz), so the suppressor does
  all the work. Linear-only output keeps voice intact (±1 dB) but leaves the music.
- Stereo reference: +1–2 dB only. Filter length: 25 blocks (100 ms) slightly best; 100 blocks worse.
- `aec/offline/measure_path.py` (sweeps L/R/both ×2 + pink noise, take `recordings/path/20261205-123848`):
  THD ≈ −28…−31 dB, L speaker 17.0 ms / R 18.4 ms, per-band SNR 11–20 dB (not noise-limited).
  Oracle Wiener filter on pink: 50 ms → 200 ms gains 5–7 dB below 1.2 kHz (reverberant room: ~15 % of
  echo energy arrives >200 ms after the direct sound), but **1.2–5 kHz caps at 5–8 dB at any length**.
  Transfer function phase wobbles ±15–37° at 2.5–5 kHz between 0.5 s blocks = **±0.5–1 sample timing
  jitter** → clock-domain problem, not the speakers (Edifier S360DB, 2.1 w/ wireless sub).
- **The SoloCast (USB, prio.driver 2009) drives the PipeWire graph; the onboard sink (1009) follows via
  adaptive resampling, after the monitor tap** → reference and actual speaker output differ by the
  resampler's wobble. Sink also showed ERR 3. Next test: onboard card as driver
  (WirePlumber rule `priority.driver` 500 for SoloCast) and re-run `measure_path.py`.

## Clock-master test (WirePlumber rule `~/.config/wireplumber/main.lua.d/51-echocancel-clock.lua`)
- SoloCast `priority.driver` 500 → onboard sink drives. Re-measured at the same volumes
  (`recordings/path/20261205-124635` was at wrong volumes after the WirePlumber restart: sink 24 %, mic 71 %;
  valid run = the next one): coherence unchanged (600–1200 Hz 0.80, 2.5–5 kHz 0.53), repeat-sweep shift
  5–7 samples. ⇒ not PipeWire resampling; most likely the Edifier S360DB (DSP + wireless sub).
  User won't change the speaker setup (sub stays) → **neural model does the heavy lifting**. Rule left in place (harmless).
- A WirePlumber restart resets sink/mic volumes: restore 30 % / 94 % before measuring.

## Pretrained DTLN-aec (MIT, `third_party/DTLN-aec`, runner `aec/offline/dtln.py`, 16 kHz)
Synthetic double-talk (`recordings/aec/synthetic-dt-*`, truth known):
| | echo removed 250 Hz–4 kHz | voice change in DT 250 Hz–4 kHz | 8 kHz |
|---|---|---|---|
| AEC3 default | 9–16 dB | −1 … −14 dB | −16 |
| AEC3 linear | 0–5 dB | ±1 dB | 0 |
| **DTLN-aec 512** | **17–28 dB** | **−0.2 … −0.4 dB** | −4.7 (16 kHz model) |
Pre-gain +20 dB on the mic changes nothing. Output latency vs raw ≈ 24 ms (offline incl. resampling).
Player (live page) now shows any `recordings/aec/variants/<take>/*.wav` as extra tracks (keys 1–9).

## Neural model: setup (2026-12-05 afternoon)
- Consultation brief + answers: `docs/consult-brief-neural-aec.md` (Fable + Gemini agree: DFN3 fork, 48 kHz,
  stereo ref encoder, ~3 M params, drop AEC3, one trunk + two heads, echo-leak-weighted losses, on-the-fly
  sim with sub branch / wandering delay / nonlinearity). Head design (Fable, option A): shared decoder GRUs,
  per-mode last ERB stage + DF output only.
- Volume check: mic = ref + sink_dB − 19.5 dB (1 kHz), linear within ±0.3 dB at 30/20/10 %.
- **Aligned recorder**: `aec/capture3.conf` (combine-stream source `echocancel_capture3`: mic, ref L, ref R in
  one stream). Delay stable across recordings (753 ± 3 samples for clicks; music ~870–970: sub path).
- `nn/` (uv env, torch 2.15 cu132): `aecnet.py` (2.96 M params, DFN3 weights load 152 tensors; features
  verified == libdf to 4e-6; zero lookahead → 20 ms), `sim.py` (GPU simulator), `train.py`,
  `record_echo.py` (unattended speaker playback + aligned recording → `recordings/echo/<session>/`),
  `build_shards.py`, `pdl.py` (parallel range downloader; DNS blob is ~1 MB/s per connection).
- Data on `/mnt/DataShare/Datasets/echocancel/` (≤ 50 GB rule): `shards/{speech,noise,music}.{bin,idx.npy}`
  (int16 48 kHz; music stereo 12 h), `raw/fma_small` (mp3, used by the speaker session), `rir_sample/` (300 real RIRs).
- Training speed: ~2.5 it/s at batch 32 × 3 s (model fwd+bwd 157 ms, loss ~150 ms, sim 25 ms); bs 64 OOMs next to desktop.

## Speaker crackling (14:35) — cause + fix
- Music crackled/jumped: onboard output had **~24.6k xruns** at quantum 256. Causes: the WirePlumber clock rule
  (onboard card as driver) + low-latency clients (AEC instance, live page parecs at 20 ms, capture3) + training CPU load.
- Fix: rule removed (`~/.config/wireplumber/main.lua.d/51-echocancel-clock.lua` deleted, WirePlumber restarted,
  volumes restored 30 % / 94 %), AEC instance / live page / capture3 stopped → user confirmed "all good".
- Recorder now uses 200 ms parec latency and capture3 `node.latency = 1024/48000` so the session doesn't force quantum 256.
  Don't leave low-latency monitor streams running in the background.

## Pretraining runs (evening 2026-12-05)
- **preA** (DFN3 init, sim only, ref injected as one 512-d vector): Voice head removes music via the speech prior,
  but reference barely used (far-end speech 13.5 dB, only ~1 dB from the ref); Clean head ~2 dB. Stopped at 18k.
  Cause: sim drew echo level independent of ref level (real: echo ≈ ref_post + 15–25 dB) + task solvable without ref.
- **preB** (Fable's fixes): per-band aligned-ref channels into erb_conv0/df_conv0 (zero-init), aux echo-level loss,
  ref branch LR ×2–3, coupled levels, ≥60 % far-end speech, near-end music/other speech as Clean-mode room sound,
  50 % real echo (session recordings, re-scanned every 10 min; last 20 min of each session held out).
  NaN at step ~18k (rare instability) → trainer now skips non-finite steps, rolls back after 3 in a row; resumed from 15k.
  Results 25k (held-out real echo): Voice 86–96 dB, Clean 43–46 dB (ref zeroed: 19–40) — real echo made the Clean head work.
  Synthetic DT: echo removed 35–50 dB (DTLN 17–27) but voice −2.5…−3.3 dB, residual −12 dB (DTLN −14.8) → next: fine-tune with `--under 3`.
- Speaker session bug: segment builder looped forever when < 1 s remained (music decode refuses < 1 s) → playback stopped
  at 11 min of session 1 (silent room recorded until 16:52). Fixed; session 2 (`recordings/echo/20261205-165325`, 2.85 h) + watchdog.
- Tools: `nn/eval_ref.py` (real echo by content kind, ref vs zeroed), `nn/eval_real.py` (per-octave real echo + DT take).

## Mode definitions (user decision, 2026-12-05 late evening)
- **Clean** = voice + EXTRA transient sounds only (keyboard/mouse clicks, taps, handling, the user doing stuff),
  **on top of silence**: speaker echo AND constant background (fan, hum, room tone, whine, music in the room) removed.
  NOT "keep room sound". Training: noise crops classified by frame-energy spread (p95−p50 < 5 dB stationary → dropped,
  > 10 dB transient → kept, in-between re-drawn), plus a stationary background bed (60 %) and mic floor, both dropped.
- **Voice** = user's voice only. **All** = everything incl. speakers, only the whine/hum removed (DSP).
- User verdict on preB-70k (player A/B vs DTLN): Voice "99 % vs DTLN 90 %"; Clean better than DTLN but leaves a
  faint ringing/tonal music residue → preD: `--leak-e-clean 8 --cons 1` (clean − voice == kept extra sounds).
- **All mode redefined (user):** All = Clean output + the speakers' DIGITAL signal mixed in (not the acoustic echo,
  not a dehummed raw mic). Live version must mix only shareable streams (game/music/browser), NEVER the voice-chat
  app (teammates would hear themselves). Demo track `all-preB70k-clean+ref` (level-matched, 17 ms delay).
  The adaptive tone remover `nn/dehum.py` (tracks the 2156→2174 Hz whine; low hum left) is shelved.
- User on preC-5k: Voice flat ~−100 dB when silent, great; Clean "jumps around" = old definition kept background → preD.

## FINAL mode design (user decision 2026-12-05 ~23:50, after Gemini + Fable consult `docs/consult-modes.md`)
- **Voice** — the model's single Voice head (gaming, meetings). **Share** — Voice output + PC app audio mixed
  digitally in PipeWire (NOT in the model), apps selected by a **blocklist: Discord, Slack** (user chose blocklist
  over allowlist); model reference stays the FULL speaker signal. **Raw** — bypass.
- **Clean head dropped** (no use case; its objective fights the Voice objective in the shared trunk; both advisors:
  single head strictly better). Strip Clean layers at export. Dehum/All-as-tone-remover shelved.
- Share pitfalls to handle: never mix the full monitor (feedback); PC audio ~−12 dB under voice + limiter (+ optional
  ducking); delay PC tap ~20–30 ms to match model latency; meeting apps' own noise suppression must be off for Share
  ("original sound"); 50 ms ramp on switching, never recreate the virtual source; loud tray indicator + auto-revert.
- Training: preC (Voice-preservation, 2 heads) stopped at 9.7k; **preV** = Voice-only fine-tune from preC-5k
  (`--heads voice --under 3 --dt-w 1 --p-real 0.6`, 40k steps, 4.1 it/s). `nn/eval_dt.py` scores double-talk.
  DT baseline: preB-70k voice −2.1…−3.4 dB, residual −12.2; preC-5k −1.7…−2.8, −12.7; DTLN −0.2…−0.4, −14.8.

## preV results (2026-12-06, Voice-only fine-tune from preC-5k, 40k steps)
- Synthetic double-talk (eval_dt): echo removed 39–58 dB/octave (preB 35–50, DTLN 17–27); voice change in DT
  −1.4…−2.3 dB (preB −2.1…−3.4, DTLN −0.2…−0.4); residual vs clean voice −13.4 dB (preB −12.2, DTLN −14.8).
  Improved monotonically over the 40k steps; the 40k checkpoint is the best.
- Held-out real echo (eval_ref, Voice with ref / zeroed): music 100/92, music+speech 95/79, sfx 95/93,
  sfx+music 100/93, speech 98/50 dB (preB 95/76, 87/71, 90/83, 95/78, 94/42).
- eval_real: real echo 95–116 dB/octave (preB 84–94); take music removed 69–85 (preB 60–81); voice-only −0.7 dB
  (preB −1.3); double-talk −1.5…−6.1 (preB −2.2…−7.1).
- Player pruned to dtln512 / preB-70k voice / preV-40k voice (rest in `variants/<take>/old/`).

## Export + runtime numbers (2026-12-06)
- User verdict on preV: "removal is 99.9, good enough"; custom voice recordings skipped (more work than gain).
- `nn/stream.py`: per-frame StreamAecNet (Voice only, real-valued, 14 explicit state tensors), verify/export/bench.
  Streaming == batch model to −131 dB (torch and ONNX). Export: `nn/export/aecnet-voice.onnx` (12 MB, opset 17),
  copied to `micapp/models/`.
- `micapp/engine.py`: torch-free runner (numpy STFT + ORT). Ryzen 5800X, 1 thread: 0.65 ms mean / 0.95 p99 / 2 max
  per 10 ms hop = 6.5 % of one core; 2 threads no gain. RSS: python 13 MB, +numpy 35, +ORT session 85 MB
  (with torch it'd be ~520). Cold start ≈ 140 ms (imports 61 + session 71). GTK+AppIndicator python ≈ 33 MB.
- Runtime must scale the (pre-volume) monitor by the live sink volume (training ref = monitor × sink gain).
- Consultation on runtime/tray architecture: `docs/consult-runtime.md` (+ answers alongside).

## Runtime + tray app (2026-12-06)
- Consult (Fable + Gemini, `docs/consult-runtime*.md`). Took: C pw_filter + lock-free rings (Gemini; no
  Python in the RT thread, mic/ref/share in one cycle), null-audio-sink Audio/Source/Virtual as the mic (Gemini),
  `pw-dump -m` watcher + level-meter filter + silence/fade warm-up + 1024 quantum (Fable). Rejected Fable's
  "keep the session loaded": user wants every 100 MB back -> engine process exits when idle.
- User idea: SoloCast tap-to-mute as load/unload trigger (5 min muted -> unload, unmute -> load). Verified: the
  button toggles ALSA 'Mic Capture Switch' and emits events.
- Live tests (recordings/live/, takes live-* in the player): music echo −44…−52 dB raw -> −85…−120 dB out,
  voice level unchanged; latency 62 ms; first-version unmute pop fixed (reset + 250 ms gate on zeros->signal).
- Demo take `live-20261206-094720-demo`: raw / voice / share (share mixed offline like Share mode: voice +
  speaker feed −12 dB).
- Installed: `micapp/install.sh` -> echocancel-tray.service (graphical-session.target). Repo initialised.

## Runtime refinements after real use (2026-12-06, later)
- Icon: crossed mic = muted, low mic = idle, high mic = active; mode shown as text (SHARE / RAW) only.
- Level: SoloCast speech out of the model ≈ −30 dBFS -> too quiet in Discord. Plain gain rejected (+20 dB =
  limiter on 73 % of speech). Then a Loudness menu (compressor makeup) -> user: no settings, must be automatic.
  Final: AGC (voice-gated, target −20 dBFS, 0..+30 dB, rate 0.004/hop) -> compressor (T −28 dBFS, 4:1, 150 ms
  release, makeup 17 dB) -> limiter (−1 dBFS, 100 ms release, per-sample gain ramp). Live speech ≈ −10 dBFS.
- Browser calls (Discord web in Brave): sites request echoCancellation/noiseSuppression/autoGainControl = true
  (seen in brave://webrtc-internals) -> Chromium's AEC3 + NS + AGC ran on our output (muffled), and its AGC turned
  the EchoCancel Mic PipeWire volume down to 82 %. No global browser switch exists. Fixes: `extension/` (MV3,
  MAIN-world content script at document_start, all frames: forces the three off with {exact:false}; if the opened
  track isn't "EchoCancel Mic" it repeats the site's original request) + the tray locks the source volume at 100 %.
  User after reload: "better now".
- Underruns ("glitches"): browsers run the graph at quantum 128–256, so short scheduling delays of the Python worker
  left ≤ 5 ms gaps (4 in a few minutes). Worker now asks RealtimeKit (MakeThreadHighPriorityWithPID, needs `--`
  before the args for gdbus) for nice −11. Stats incl. `under` are logged by the tray every 10 s (journalctl).
- Tray menu: no live stats line (changing label width made the menu resize).
- Discord mic test ("Let's check") plays the user's own voice back through the speakers: occasional echo there is
  expected (far-end == near-end speaker, plus the loop re-amplifies tiny leaks); in real calls far-end speech is
  removed 94–98 dB. Not verified with a recording; a real call is the best check.
- Side fix outside this repo: CaptiX recorded the default *mic* as "system audio" (`-f alsa -i default`); changed
  to `-f pulse -i <default sink>.monitor` in `CaptiX/captix/utils/audio_detect.py` (uncommitted there, untested
  with real playback; user will come back to it).
