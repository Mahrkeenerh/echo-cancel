(Fable's answer, 2026-12-06 — summary saved by the main session)
- Two tiers: Active / Paused (session loaded). Unloaded tier not worth it (85 MB); optionally worker exits after 30 min.
- Consumer detection: long-lived `pw-dump -m` in the tray, id->object dict; consumer = link from virtual source output
  ports to a node that is not ours and lacks stream.monitor=true (filters pavucontrol/GNOME level meters).
  Resume immediately, pause after 5–10 s without consumer. Show consumer app names in tray.
- No python-JACK (GIL in RT data thread -> xruns the driver = crackling). v1 pipes: pw-record from capture3 ->
  python -> pw-play into virtual mic, all --latency 1024/48000 (never 512). Budget ~70–80 ms.
  pw-cat has no --raw (sndfile framing) -> use parec/pacat --raw or handle header.
  Risk #1 clock-domain drift between ALSA-driven capture and dummy-driven output -> node.group, plus fill monitoring
  (drop/insert a hop in silence). v2 only if needed: C pw_filter helper with lock-free rings (needs libpipewire-0.3-dev).
- Virtual source: libpipewire-module-loopback in ~/.config/pipewire/pipewire.conf.d/, capture side Audio/Sink
  (passive, priority 0), playback side Audio/Source "EchoCancel Mic". Not null-sink Audio/Source/Virtual. Don't make default.
- Paused: close mic/capture entirely. Resume: ~300 ms digital silence then 50 ms fade-in (never raw mic during warm-up).
- Share: per-stream pw-link of non-blocklisted Stream/Output/Audio into a "EchoCancel Share" null sink, reconcile on
  every event, only while Share is on; exclude own streams. Fragile but workable.
- Risks ranked: clock drift/pipe fill; any stream <1024 quantum; volume tracking (read sink Props channelVolumes/mute
  from pw-dump, already linear); device churn (supervise, systemd user units, PartOf=pipewire.service); 44.1k rate
  switch; python jitter (gc.freeze/disable, separate worker process); share feedback.
