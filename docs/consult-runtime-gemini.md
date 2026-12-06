MODEL: gemini-4-neon-medium
PROMPT: 12589 bytes, files: 3
---
Here is the concrete architecture I would build on PipeWire 1.0.3 / WirePlumber 0.4.17, followed by direct answers to all 6 questions and a ranked risk register.

---

## Recommended Architecture

Split the system into **three clean layers** so that PipeWire's real-time graph can never be stalled by Python/ONNX and apps never lose their microphone when the engine pauses or unloads:

1. **Static PipeWire virtual devices** (`~/.config/pipewire/pipewire.conf.d/50-echocancel.conf`) — created once by PipeWire at login, never recreated on mode switch or engine restart:
   - **`echocancel.mic`**: `support.null-audio-sink` with `media.class = Audio/Source/Virtual` (mono, 48 kHz). Exposed as a first-class mic to Discord/Chrome/Firefox/Steam, with **no bogus Output/Sink** cluttering GNOME Sound Settings.
   - **`echocancel.share`**: `support.null-audio-sink` with `media.class = Audio/Sink` (stereo, 48 kHz, `node.passive = true`, `priority.session = 0`). Receives parallel tee-links from non-blocklisted playback streams only while Share mode is active.
   - Do **not** run a second standalone `pipewire` instance like [capture3.conf](file:///home/samo/Data/Programs/EchoCancel/aec/capture3.conf).

2. **Thin C `libpipewire` shim (~250–300 LOC, compiled as `libec_pw.so` loaded via `ctypes`/`cffi` or a tiny resident C helper)**:
   - Runs a single `pw_thread_loop` on PipeWire's RT thread.
   - **Audio path**: One `pw_filter` node (`node.passive = true`, `node.latency = 1024/48000`, 5 input ports: `mic`, `ref_L`, `ref_R`, `share_L`, `share_R`; 1 output port: `out` linked to `echocancel.mic:input_MONO`).
     - Its `process()` callback does **only** lock-free SPSC ringbuffer `memcpy` (< 5 µs, zero malloc, zero locks, zero Python/GIL). It is structurally incapable of causing speaker xruns.
     - Because all inputs and the output are ports on one `pw_filter`, PipeWire delivers mic, speaker monitor, and share sink in the **same graph cycle** (sample-aligned, no `combine-stream` needed).
   - **Control/monitor path** (via `pw_registry` on the same loop):
     - Watches outbound links + consumer `info.state` on `echocancel.mic` (idle detection, zero polling).
     - Subscribes to `SPA_PARAM_Props` on the speaker sink (`SPA_PROP_channelVolumes`, `SPA_PROP_mute`) for instant, exact volume tracking.
     - Dynamically creates/destroys `link.passive = true` tee-links into `echocancel.share` when Share mode is active.

3. **Two Python processes** (managed by a single systemd user unit or tray-spawns-worker):
   - **Tray + supervisor** (GTK3 + `AyatanaAppIndicator3`, ~33 MB RSS, always-on): owns the UI, state machine, and spawns/terminates the engine worker.
   - **Engine worker** (`numpy` + `onnxruntime` + [engine.py](file:///home/samo/Data/Programs/EchoCancel/micapp/engine.py), ~85 MB RSS): pulls 480-sample hops from the input ringbuffer on a normal-priority thread, runs `Runner`, handles Share mixing/limiter and 50 ms crossfades, pushes 480-sample hops to the output ringbuffer.

### Static PipeWire config (`~/.config/pipewire/pipewire.conf.d/50-echocancel.conf`)

```ini
context.objects = [
    { factory = adapter
      args = {
          factory.name           = support.null-audio-sink
          node.name              = "echocancel.mic"
          node.description       = "EchoCancel Mic"
          media.class            = Audio/Source/Virtual
          audio.rate             = 48000
          audio.channels         = 1
          audio.position         = [ MONO ]
          monitor.channel-volumes = true
          monitor.passthrough    = true
          # Raise above USB mic (~2000) only if you want it auto-selected as default:
          priority.session       = 2500
      }
    }
    { factory = adapter
      args = {
          factory.name           = support.null-audio-sink
          node.name              = "echocancel.share"
          node.description       = "EchoCancel Share Bus"
          media.class            = Audio/Sink
          audio.rate             = 48000
          audio.channels         = 2
          audio.position         = [ FL FR ]
          node.passive           = true
          priority.session       = 0
          priority.driver        = 0
          node.dont-fallback     = true
      }
    }
]
```

*(Note: Because `echocancel.share` is `Audio/Sink`, GNOME Settings will list it unless you either create it on-demand only during Share mode or hide it; creating `echocancel.share` dynamically from your C helper only while Share mode is ON eliminates that clutter completely.)*

---

## Answers to the 6 Questions

### 1. Idle strategy & detecting consumers

- **Is the "Unloaded" tier worth it?**
  **Yes — specifically via process exit, not `del sess`.** In Python/glibc, dropping an ORT session inside a long-lived process often fails to return heap pages to the OS due to malloc arena fragmentation. With a Tray + Engine worker split (which you want anyway for crash isolation and PipeWire reconnects), "Unloaded" is just terminating the worker after **5–10 minutes** of being Paused. Re-spawning costs ~140 ms, which is invisible when joining a call.
  - **Active → Paused debounce**: Wait **3–5 seconds** after the last consumer stops before Pausing (avoids thrashing on Discord channel switches or browser mic toggles).
  - **Paused → Unloaded**: After 5–10 min, exit the engine worker.
  - **Warmup output**: Output **silence** (discard first ~30 ms of mic startup transient, then 30–50 ms fade-in once the model is running). Never output raw mic during warmup — if speakers are loud when you join a call, 200 ms of raw mic blasts an echo burst to everyone.

- **Best way to detect "someone is reading the virtual mic" on PipeWire 1.0:**
  Watch **`pw_registry` links + consumer node `info.state`** (do **not** poll `pw-dump`, do **not** use `pactl subscribe`, and do **not** write a WirePlumber 0.4.17 Lua script, which is deprecated in WP 0.5 and awkward to bridge to your tray).
  - **Exact condition**: Active iff there exists at least one PipeWire link with `link.output.node == echocancel.mic.id` whose target (`link.input.node`) has `state == PW_NODE_STATE_RUNNING` **and** is not a level-meter.
  - **Why not just check `echocancel.mic`'s own state?** Because while your engine is feeding `echocancel.mic:input_MONO`, `echocancel.mic` itself stays `RUNNING` even after all consumers leave.
  - **App pitfalls to handle**:
    - **GNOME Sound Settings / `pavucontrol`**: Opening them attaches a peak-meter stream (`media.name == "Peak detect"`, or `application.id == "org.PulseAudio.pavucontrol"` / `node.name` matching `gnome-control-center`) to *every* source. Filter out `media.name == "Peak detect"` or opening Settings will wake the engine.
    - **Firefox / Chrome**: Often leave a `Stream/Input/Audio` linked in `IDLE`/`SUSPENDED` state after a call ends. Requiring `target.state == RUNNING` prevents false wakeups.
    - **Discord (VAD/PTT) & Steam**: Discord keeps the capture stream `RUNNING` the entire time you're in a voice channel (even when muted in Discord), and Steam sometimes holds the default mic while a game is open. Both are legitimate "Active" states — don't try to outsmart them; 0.4% total CPU while in a call/game is negligible.

### 2. Audio I/O & latency/quantum budget

- **Verdict**: Build the **~250-line C `libpipewire` `pw_filter` + lock-free ringbuffer shim**.
  - **`pipewire-jack` (`python-jack`)**: **Reject.** Runs Python on PipeWire's RT thread (GIL/GC stalls will directly stall the speaker ALSA driver and recreate your crackling issue) and tends to pull the graph quantum down.
  - **`pw-record` / `pw-play` pipes**: **Acceptable only as a quick prototype.** Decoupled from the RT thread (safe against speaker crackling), but requires `combine-stream`, adds two independent stream buffers (harder to keep under 60 ms without risking pipe drift/bloat after a Python stall), and makes adding Share channels awkward.
  - **C `libpipewire` `pw_filter` + lock-free SPSC ringbuffer**:
    - Zero speaker xrun risk (RT callback is pure `memcpy`, < 5 µs).
    - Inherently sample-aligned across mic + speaker monitor + share bus in one graph cycle.
    - Single client handles audio I/O, idle detection, volume tracking, and Share tee-linking.

- **Quantum / latency to request**:
  - Request **`node.latency = 1024/48000`** (21.33 ms — matching your existing desktop default). **Never** set `node.force-quantum` or request 480/48000, because pulling the speaker sink's quantum down is what caused your 24k xruns.
  - **Latency budget at 1024 quantum**:
    - Decoupling ringbuffer (1 quantum): **21.3 ms**
    - 1024-vs-480 hop framing jitter: **≤ 10 ms** (each 1024-sample quantum drains 2 or 3 × 480-sample hops on the worker thread)
    - Model algorithmic latency: **20 ms**
    - **Total added latency: ~45–52 ms** — comfortably inside your 60 ms voice-chat budget with zero pressure on the speaker graph.

### 3. Virtual source type

- **Use `support.null-audio-sink` with `media.class = Audio/Source/Virtual`** in `pipewire.conf.d/`.
  - **vs. `libpipewire-module-loopback`**: Loopback creates an extra `Audio/Sink` on its capture side that shows up in GNOME Sound Settings / `pavucontrol` as a fake speaker device and can accidentally become the default output. `support.null-audio-sink` with `Audio/Source/Virtual` exposes **only** a PulseAudio Source to Discord/Chrome/Firefox/Steam, while still exposing `input_MONO` to native PipeWire (`pw_filter`/`pw_stream`).
  - **vs. engine registering as `Audio/Source/Virtual`**: **Reject.** Whenever the engine unloads or restarts, the mic disappears and Discord/Chrome/Steam fall back to the raw USB mic or break until manually reselected.
  - **Raw mode**: Do **not** relink the virtual mic to the raw USB mic (causes clicks and stereo-to-mono channel renegotiation). Keep the engine passing `mic` straight through with a 50 ms crossfade and ORT inference skipped.

### 4. Keep the mic open while Paused, or close it?

- **Close it** (disconnect/deactivate the `pw_filter` capture links on Pause).
  - Note that your current [capture3.conf](file:///home/samo/Data/Programs/EchoCancel/aec/capture3.conf#L120) has `combine.props = { node.passive = false }`, which forces the mic and speaker monitor open 24/7.
  - Closing on Pause gives true zero graph load, lets the USB mic go idle, avoids holding the USB device across sleep/wake, and eliminates the "startup click" problem trivially by discarding the first ~30 ms and applying a 30–50 ms fade-in from silence. The 3–5 s Pause debounce handles quick channel switches without closing the mic.

### 5. Share-mode implementation

- **Your tee-linking approach is the right one** (better UX than a manual "Shared Output" sink, and avoids the phase/resampling fragility of subtracting Discord from the monitor). To make it robust:
  1. **Tee, never move**: Keep apps linked to the speakers; add parallel `link.passive = true` links from each non-blocklisted `Stream/Output/Audio` node (`output_FL`/`output_FR`) to `echocancel.share` (`playback_FL`/`playback_FR`). Create `echocancel.share` and these links **only while Share mode is ON**, and tear them down on exit/revert.
  2. **Watch `pw_registry` dynamically**: Games, Spotify, and browser tabs constantly spawn/destroy `Stream/Output/Audio` nodes. Auto-link new non-blocklisted streams as they appear while Share is active.
  3. **Blocklist matching**: Match on `application.process.binary` + `application.name` + `node.name` (case-insensitive). Discord's voice stream often reports `application.name = "WEBRTC VoiceEngine"` with `application.process.binary = "Discord"` (or `"vesktop"`/`"electron"`). Also blocklist your own `echocancel.*` nodes to prevent feedback loops.
  4. **Browser tab limitation**: Chrome exposes multiple tabs under the same binary (`chrome`/`chromium`) with generic `media.name = "Playback"`; Firefox includes tab titles in `media.name` more often. You cannot cleanly separate "Slack in a Chrome tab" from "YouTube in a Chrome tab" by binary alone — accept this (use the native Slack/Discord apps or add a tray submenu listing currently-shared streams with per-stream toggles).
  5. **Mixing**: Stream outputs are post-app-volume and pre-master-speaker-volume, which is ideal (muting your speakers doesn't mute Share for teammates). Mix at ~−12 dB, delay the Share tap by 20 ms to match the model's algorithmic latency, apply a soft limiter, and optionally duck Share by ~6 dB when Voice energy is high.

### 6. Everything else that will bite

- **Volume tracking (hardware vs. software & physical knob)**:
  - Subscribe to `SPA_PARAM_Props` (`SPA_PROP_channelVolumes` and `SPA_PROP_mute`) on the ALC1220 speaker sink via `pw_node_subscribe_params`. PipeWire's `channelVolumes` are already cubic-mapped linear gains per channel (`[L, R]`). Smooth gain changes over ~15 ms to avoid step transients, and zero `ref` immediately when `mute == true`.
  - Caveat: ALC1220 uses ALSA hardware mixer controls (`api.alsa.soft-mixer = false`), whose dB curve can differ slightly from cubic, and the Edifier 2.1 physical knob is invisible to Linux. Your model's ~1 s feature EMAs will absorb static gain offsets, but big physical-knob changes will take ~1 s to re-adapt.
- **`pw_filter` does not auto-resample**:
  - Unlike `pw_stream`, `pw_filter` runs at the raw graph sample rate. PipeWire 1.0.3 defaults to `default.clock.allowed-rates = [ 48000 ]`, so this is safe unless you enabled 44.1/96 kHz switching. Still, check `position->clock.rate` in the C callback and fail-safe/bypass if it ever != 48000 (or use paired `pw_stream`s if you need multi-rate support).
- **USB mic replugs & suspend/resume**:
  - Replugging the SoloCast or waking from S3 gives the ALSA node a **new PipeWire object ID** with the same `node.name`. Always track target nodes by `node.name`, auto-relink when they reappear, and call `runner.reset()` + flush ringbuffers on any callback gap > 100 ms.
- **PipeWire restarts**:
  - Catch `core_event_error` / disconnect in your C shim and reconnect with backoff (0.5 s → 2 s). In the systemd user service, use `After=pipewire.service wireplumber.service`, `Restart=on-failure`, `RestartSec=2`.
- **WirePlumber 0.4.17 default-source fighting**:
  - Replugging the USB mic will steal the default source unless `echocancel.mic` has a higher `priority.session` (e.g., `2500` vs. USB mic's `~2000`).
- **Python GC pauses & ORT thread spinning**:
  - In [engine.py](file:///home/samo/Data/Programs/EchoCancel/micapp/engine.py), `Runner.__call__` creates zero reference cycles. Call `gc.disable()` in the engine worker (and `gc.collect()` only on transition to Paused) to eliminate 5–15 ms cyclic GC stalls completely.
  - Add `so.add_session_config_entry("session.intra_op.allow_spinning", "0")` in `Runner.__init__` so ORT never busy-spins between hops.
- **CPU frequency scaling**:
  - A Ryzen 5800X ramping from idle can push a hop from 0.65 ms to 2–4 ms. With a 21.3 ms decoupled output ringbuffer, 4 ms spikes are completely absorbed without any glitch.
- **Two-crystal clock drift (USB SoloCast vs. PCIe ALC1220)**:
  - Because `echocancel` nodes are `node.passive = true`, PipeWire keeps ALC1220 as the driver and its adaptive resampler automatically rate-matches the USB mic to the speaker clock.

---

## Ranked Risk Register

| Rank | Risk | Impact | Likelihood | Concrete Mitigation |
| :--- | :--- | :--- | :--- | :--- |
| **1** | **Speaker crackling / xruns** (blocking RT thread or lowering graph quantum) | High (breaks desktop audio) | High if using `pw-jack` or low quantum; **Low** with recommended design | Keep `node.latency = 1024/48000`, `node.passive = true`; C `process()` callback does **only** lock-free ringbuffer `memcpy`. |
| **2** | **False idle wakeups or stuck-Active state** (GNOME Settings peak meters, corked browser tabs, own engine keeping `echocancel.mic` `RUNNING`) | Medium (wastes CPU / never pauses) | High if naive | Count outbound links from `echocancel.mic` where `target.state == RUNNING` and `media.name != "Peak detect"`. |
| **3** | **Share-mode leaks / browser tab bleed** (Discord WebRTC stream name mismatch, or Slack/YouTube in same browser) | High (echoes teammates back to themselves) | Medium–High | Match `application.process.binary` + `application.name` (include `webrtc voiceengine`, `discord`, `vesktop`, `slack`, `echocancel.*`); auto-revert Share → Voice on disconnect; expose active shared streams in tray. |
| **4** | **USB replug / S3 suspend / PipeWire restart breaking links** | Medium (silent mic until manual restart) | High (happens routinely) | Match nodes by `node.name` in `pw_registry`, auto-relink on reappear, reset ringbuffers + `runner.reset()` on >100 ms gap, reconnect on `pw_core` disconnect. |
| **5** | **Reference volume mismatch** (missed mute, unsmoothed volume steps, hardware knob drift) | Medium (degraded echo cancellation) | Medium | Subscribe to `SPA_PARAM_Props` (`channelVolumes`, `mute`) directly on the speaker sink; zero `ref` on mute; 15 ms gain ramp. |
| **6** | **Sample-rate switch breaking `pw_filter`** (if graph switches to 44.1 kHz) | Medium (pitched/garbled audio) | Low (Pop!_OS defaults to 48 kHz only) | Keep `default.clock.allowed-rates = [ 48000 ]`; check `clock.rate` in C callback and bypass/warn if != 48000. |
| **7** | **Python GC / CPU boost spikes causing mic underrun** | Low (brief mic glitch, never speaker xrun) | Low–Medium | `gc.disable()` in worker, `allow_spinning = "0"` in ORT, 21.3 ms output ringbuffer absorbs up to ~15 ms stalls. |
