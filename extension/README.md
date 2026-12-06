# EchoCancel Raw Mic (Brave / Chrome extension)

When a site opens **EchoCancel Mic** (this repo), this extension turns off the
browser's own WebRTC echo cancellation, noise suppression and auto gain control. Those would otherwise run on
top of the already-clean signal and muffle it. Any other microphone keeps the site's normal settings.

Works on every site: Discord, Teams, Meet and others.

Install: `brave://extensions` → enable Developer mode → **Load unpacked** → select this `extension/` folder. Then reload
open call tabs.

Check: in a call, open `brave://webrtc-internals`. The getUserMedia entry should show
`echoCancellation: {exact: false}` (and the same for noiseSuppression and autoGainControl), with the track
labelled "EchoCancel Mic".
