# Original project brief (reference only)

> **Status note (2026-11-13):** This is the initial brief, saved verbatim as reference.
> It is **not settled** — the user hadn't reviewed it in full. Treat every decision
> here (stack, models, data plan, phases) as a proposal to re-examine, not a spec.
>
> **Known change:** target **Linux first** (PipeWire). Windows may come later.
> Windows-specific parts below (WASAPI, VB-Cable, Voice Clarity, tray app) are deferred.

---

# Project brief: System-wide echo cancellation for gaming with speakers (Windows)

## Goal
Build a Windows app that lets me use desktop SPEAKERS (no headset) in voice chat (Discord, in-game chat) without teammates hearing echo or game audio. The app takes my physical mic and the full system audio output (loopback), removes everything that came from the speakers (game, music, movies, other people's voices in Discord), and outputs only my voice to a virtual microphone that any app can select.

## About me
- AI researcher, strong in Python, PyTorch, Transformers, PEFT, local inference. Comfortable with training and fine-tuning models.
- Windows gaming PC with desktop speakers. Mic sits to my left, ~45–60° off-axis, ~30–40 cm away. The exact mic is still undecided (budget USB or 3.5 mm).

## Architecture (hybrid AEC)
1. Capture
   - Physical mic via WASAPI (raw mode if possible, no Windows effects).
   - System output via WASAPI loopback on the default render device = echo reference.
   - Timestamp both streams (QPC) and keep them aligned.
2. Stage 1: linear adaptive AEC
   - WebRTC AEC3 (or an equivalent frequency-domain adaptive filter). Adapts continuously in real time and tracks room/position changes.
   - It must handle clock drift between mic and output devices (different clocks, e.g. USB mic vs motherboard DAC): drift estimation + resampling.
   - Delay estimation between reference and mic.
3. Stage 2: neural residual echo suppressor
   - Inputs: mic signal, loopback reference, AEC3 linear output, AEC3 error signal (STFT features).
   - Output: a mask/filter that keeps near-end speech (me) and removes residual echo, including speaker nonlinear distortion and double-talk leftovers.
   - Small and causal, no look-ahead. Total algorithmic latency target ≤ 20 ms. Must run in real time on CPU (ONNX Runtime or similar).
   - Start from a pretrained base (DeepVQE-style, DeepFilterNet-style or an ICASSP AEC Challenge model, whichever is practical and has a usable license), then fine-tune on my data.
4. Output
   - Write the cleaned mono voice to VB-Audio Virtual Cable ("CABLE Input"). Apps use "CABLE Output" as the mic.
5. UX
   - System tray app: device selection, on/off, bypass toggle, simple level meters, a "linear AEC only" vs "AEC + neural" switch for A/B testing.

Prior art to study first: rust_aec (https://github.com/DeviesVi/rust_aec) does steps 1, 2 and 4 in Rust with WebRTC AEC3 + VB-Cable. Use it as a reference or a base. Also PipeWire's libpipewire-module-echo-cancel (Linux, system-wide, WebRTC) for design ideas.

## Data collection (personalization)
The key idea: I leave the app logging while I use the PC normally, and it collects my room/speaker echo data passively.

A) Echo-only logging mode
   - Record synchronized pairs (mic, loopback) while speakers play music, movies, games and calls and I'm silent.
   - Store aligned, timestamped chunks (e.g. 48 kHz, FLAC or similar, with metadata: output volume, device IDs, estimated delay).
   - Run a voice-activity detector on the mic, conditioned on the reference (near-end speech detection), to flag or skip segments where I'm talking or there's other room noise. Also add a manual "I'm not here / I'm talking" toggle.
   - Data stays local only.

B) Clean voice session: max 10 minutes total
   - Guided recording tool: speakers muted, I talk naturally in "gaming voice" (callouts, loud bits, laughing, mumbling), not reading.
   - Split: ~7–8 min for training, 2–3 min held out for validation.

C) Room impulse response measurement
   - Tool: play a log sine sweep from approximately my head position and record on the mic, then deconvolve to get the RIR (mouth → mic).
   - Use it to convolve public clean speech (LibriSpeech, VCTK, DNS Challenge clean set) so it sounds like it's coming from my chair. This gives voice variety and prevents overfitting to my voice only.

## Training data synthesis
Mix on the fly:
   input  = near-end voice (mine or RIR-convolved public speech) + logged echo
   ref    = matching loopback
   target = near-end voice only
Scenarios, all required:
   - echo only → target silence
   - voice only → target voice unchanged (must not damage my voice)
   - double-talk → target voice (most important case)
Augmentation: random voice-to-echo ratios (including quiet me over loud game audio), small mic/ref misalignments and drift, speaker volume variation, gain/speed/pitch perturbation (±5–10%) on voice, random crops, mild EQ.
Important: include lots of echo segments that contain SPEECH from the speakers (movies, Discord calls), so the model learns that speaker speech is echo too and doesn't pass it through.

## Evaluation
- Metrics: ERLE (echo-only), PESQ/STOI or DNSMOS on near-end speech, AECMOS if available. Report double-talk results separately.
- Validate on my held-out voice + unseen echo recordings.
- A/B listening tests: raw mic vs AEC3 only vs AEC3 + neural.
- Measure end-to-end latency and CPU usage.

## Suggested stack
- Real-time app: Rust (to match rust_aec) or C++. A Python prototype is fine for phase 1 if it's faster to iterate.
- Training: Python + PyTorch, export to ONNX for the runtime.

## Phases
1. Baseline: get rust_aec (or my own equivalent) running with VB-Cable. Measure how good linear AEC3 alone is in my setup.
2. Logging mode + clean voice tool + RIR tool.
3. Data synthesis pipeline + pretrained residual suppressor, fine-tuned on my data.
4. Integrate the neural stage into the real-time app, optimize latency/CPU, add the A/B toggle.
5. Optional: periodic re-fine-tuning on newly logged data.

## Open questions to investigate and propose
- Best pretrained residual-echo / AEC model available now, with license and real-time feasibility.
- Whether Windows 11's built-in echo cancellation (Voice Clarity / IAcousticEchoCancellationControl) can be used system-wide with the loopback as reference on a desktop, as an alternative to stage 1.
- The cleanest way to handle the Windows audio graph (exclusive vs shared mode, buffer sizes) for minimal latency.

Start by reviewing rust_aec and the open questions, then propose a concrete plan for phase 1 before writing code.
