# EchoCancel

A personalized neural echo canceller for using desktop speakers in voice chat on Linux/PipeWire. It provides a
virtual microphone, **EchoCancel Mic**, that carries only your voice: game, music and call audio from the
speakers, plus keyboard and room noise, are removed. A tray icon switches modes:

- **Voice**: your voice only (default).
- **Share**: voice plus PC audio mixed in digitally. Every playback stream is shared except Discord, Slack and
  WebRTC call audio.
- **Raw**: the plain mic.

The engine loads only while an app is reading EchoCancel Mic. It unloads after 10 s with no reader, or after
the mic (HyperX SoloCast tap-to-mute) has been muted for 5 minutes. When unloaded, only the tray runs (~45 MB).
The output level is automatic: a voice-gated AGC, then a compressor and a limiter.

## Model
A DeepFilterNet3 fork with a stereo speaker-reference branch (delay attention), ~3 M parameters, 48 kHz, 20 ms
algorithmic latency. It was pretrained on public speech, noise and music data, then fine-tuned on real echo
recorded in this room. It is exported as a streaming ONNX graph (`micapp/models/aecnet-voice.onnx`). On a
Ryzen 7 5800X it uses ~6.5 % of one core for the model alone, or ~13–15 % with the I/O. End-to-end latency is
~40–62 ms, depending on the graph quantum the apps request.

## Layout
- `micapp/`: the runtime.
  - `app.py`: tray, PipeWire watcher and load/unload rules.
  - `worker.py`: engine process.
  - `engine.py`: torch-free ONNX runner.
  - `ecpw.c`: minimal PipeWire filter node, with lock-free rings to Python.
  - `install.sh`: builds and installs the systemd user service.
- `nn/`: model, GPU simulator, training, evaluation, streaming export (`stream.py`).
- `aec/`: the earlier WebRTC AEC3 setup, the live meter and A/B take player (`live.py`), and offline tools.
- `extension/`: Brave/Chrome extension that turns off the browser's own echo cancellation, noise suppression
  and AGC when a site opens EchoCancel Mic. Without it, browser calls (Discord web, Teams, Meet) sound muffled.
  Install via Load unpacked.
- `docs/`: session logs, measurements, design decisions and consultation briefs.

## Install
```sh
micapp/install.sh   # venv (system GTK + onnxruntime), builds libecpw.so, enables echocancel-tray.service
```
Then pick **EchoCancel Mic** as the input device in Discord, the browser or games.
Requirements: PipeWire ≥ 1.0, GTK3 + AyatanaAppIndicator3, `uv`, gcc. The device names in
`micapp/app.py` / `worker.py` (`EC_MIC`, `EC_SINK` env vars) are set for this machine.
