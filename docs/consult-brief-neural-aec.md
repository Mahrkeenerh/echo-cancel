# Consultation brief: personalized neural echo cancellation (single user, single room)

## Goal
Desktop speakers (no headset) in voice chat / gaming without teammates hearing game audio, music or
other people's voices from the speakers. Linux/PipeWire; the result becomes a virtual mic. Three modes,
switched from a tray/top-bar panel:
- **All**: everything (incl. speakers), only a constant 2156 Hz whine + 58.6 Hz hum removed (DSP, no NN).
- **Clean**: everything in the room except the speakers (keyboard clicks, room sounds stay).
- **Voice**: only the user's voice (no speakers, clicks, fidgeting, handling noise).

## Hardware / acoustic path (measured)
- Mic: HyperX SoloCast 2 (USB, cardioid, 48 kHz), ~30–40 cm from mouth, 45–60° off-axis.
- Speakers: Edifier S360DB 2.1 (built-in DSP on the analog input, **wireless subwoofer**), driven from
  onboard analog line-out. Reference = PipeWire sink monitor (stereo, pre-volume; sink volume known).
- PC: Ryzen desktop, RTX 4070 Ti SUPER 16 GB (training; inference should preferably be CPU since the GPU
  is busy with games), Python/PyTorch, user is an AI researcher.
- Room: new, fairly reverberant: ~15 % of echo energy arrives >200 ms after the direct path.
- Levels: speaker echo at the mic ≈ voice level during loud game audio (voice-to-echo ~0–15 dB).

## What we measured (all on real recordings in this room)
- **WebRTC AEC3** (webrtc-audio-processing 1.3, built ourselves, PipeWire echo-cancel module, monitor mode):
  music-only: echo pushed to the noise floor (~15–20 dB), voice-only transparent, but **double-talk is
  muffled**: suppressor cuts 2 kHz+ by 11–25 dB. Suppressor tuning (6 variants) does not help.
- Root cause: **the linear filter only removes ~3–10 dB** (2–4 dB above 1.2 kHz), so the suppressor does all
  the work. Oracle Wiener filter on pink noise: 50 → 200 ms gains 5–7 dB below 1.2 kHz, but 1.2–5 kHz caps at
  5–8 dB at any length. Ref→mic coherence with steady pink noise is only 0.45–0.8 even with 15–20 dB SNR per
  band. Repeated identical sweeps 6.5 s apart differ by 2–7 samples; transfer-function phase wobbles ±15–37°
  at 2.5–5 kHz between 0.5 s blocks ⇒ **time-varying echo path** (not PipeWire clocking: changing the graph
  clock master changed nothing; most likely the speaker's DSP / wireless sub). Stereo reference: +1–2 dB only.
  THD ≈ −28…−31 dB. The user will not change the speaker setup.
- **Pretrained DTLN-aec 512 (16 kHz)** on a synthetic double-talk built from our own recordings:
  echo removed 17–28 dB (250 Hz–4 kHz), voice change −0.2…−0.4 dB; on the real double-talk take the user
  hears it as "pretty solid, 99 % good" but with **small bumps of music leaking through, sounding like quiet
  background music, mainly during double-talk**. 16 kHz only (dull top end).

## Data we will have
- Pretraining (≤ 50 GB on disk): AEC-Challenge 48 kHz synthetic set (~18.5 GB, 10k mixes w/ targets) and/or a
  slice of DNS-Challenge fullband clean speech + noise to synthesize our own mixes (with simulated RIRs,
  nonlinearity, time-varying delay to mimic our path).
- Personal (this room, real mic + stereo reference):
  1. "Everything except the user's voice": 30–60+ min. Music, games, YouTube/Discord voices through the
     speakers at varied volume, plus keyboard/mouse/fidgeting/chair; some stretches speakers-silent with
     handling noise, some speakers-on with hands still.
  2. User's voice: ~10 min, speakers silent, rotating/leaning, varied loudness (quiet … gaming-loud, laughing).
  3. A few minutes of real double-talk (talking over game audio) as held-out validation only.
- Plan: train on on-the-fly mixtures mic = voice + echo + room-noise (additivity validated: a synthetic
  double-talk from our separate clips behaves like the real one). Targets: Voice mode = voice; Clean mode =
  voice + room noise. Caveat: every personal clip contains the room noise floor (fan rumble, whine).

## Constraints / preferences
- 48 kHz full-band output; real-time, causal, algorithmic latency ideally ≤ 20 ms; CPU inference.
- The user prefers "a LITTLE bigger than a tiny general model — some overfitting to this single user/room is
  fine (single use), but we don't want a big model that memorizes everything."
- The linear AEC3 stage audibly degraded the voice for the user (it's also 16 kHz only) → open to dropping it.

## Questions
1. **Architecture** for this case: e.g. DeepFilterNet-style (ERB gains + deep filtering) with a reference
   branch, DTLN-aec scaled to 48 kHz, DeepVQE-like (alignment block + residual), NKF / neural Kalman,
   a time-domain model (Conv-TasNet-like), or something else? Which handles a *time-varying, long, partly
   wireless* echo path best? Is an explicit alignment / cross-attention block with the reference worth it?
2. **Linear front-end**: drop AEC3 entirely, keep only coarse delay alignment, or feed the linear output as an
   extra input channel (not as the signal path)?
3. **Size**: what parameter count / compute budget is sensible for "single user, slight overfit OK, CPU
   real-time at 48 kHz"? (Rough numbers: 0.5 M, 2 M, 5–10 M params?)
4. **Pretraining → fine-tuning** recipe: what to pretrain on given ≤ 50 GB, how to simulate our path
   (time-varying delay, separate sub path, nonlinearity), how long to fine-tune, what to freeze, how to avoid
   catastrophic forgetting while fitting the room.
5. **Two modes** (Voice vs Clean): one model with a conditioning input / two heads, or two models?
6. **Losses / metrics** that specifically fix "small music bumps during double-talk" without muffling voice
   (e.g. asymmetric losses, echo-residual penalty, perceptual / multi-resolution STFT, PESQ/DNSMOS-style)?
   How to evaluate on real double-talk where no clean target exists?
7. **Data**: is 10 min of the user's voice enough (augmentation ideas)? What would you add to the recording
   plan? Pitfalls (noise floor in targets, the whine in every clip, level/volume distribution, far-end speech)?
8. Anything we're missing, or a simpler path to "near-perfect" for this specific setup?

Please answer concretely and opinionatedly (recommendation first, then reasoning); flag uncertainty.
