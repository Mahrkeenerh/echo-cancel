// EchoCancel Raw Mic: runs in the page before any site code.
// getUserMedia with audio -> request it with echoCancellation / noiseSuppression / autoGainControl = false.
// If the microphone that opened is EchoCancel Mic, keep that stream; otherwise stop it and repeat the site's
// original request, so ordinary mics keep the browser's processing (no echo for people without EchoCancel).
(() => {
  const proto = window.MediaDevices && MediaDevices.prototype;
  if (!proto || !proto.getUserMedia || proto.getUserMedia.__echocancel) return;
  const orig = proto.getUserMedia;
  const KEYS = ["echoCancellation", "noiseSuppression", "autoGainControl"];
  const isEchoCancel = (track) => /echocancel/i.test(track.label || "");

  const forceOff = (audio) => {
    const a = audio === true ? {} : { ...audio };
    for (const k of KEYS) a[k] = { exact: false };
    if (Array.isArray(a.advanced)) {
      a.advanced = a.advanced.map((set) => {
        const s = { ...set };
        for (const k of KEYS) delete s[k];
        return s;
      });
    }
    return a;
  };

  const patched = async function (constraints) {
    if (!constraints || !constraints.audio) return orig.call(this, constraints);
    let stream;
    try {
      stream = await orig.call(this, { ...constraints, audio: forceOff(constraints.audio) });
    } catch (e) {
      return orig.call(this, constraints); // e.g. a device that refuses the constraints: behave as normal
    }
    const track = stream.getAudioTracks()[0];
    if (track && isEchoCancel(track)) {
      console.debug("[EchoCancel Raw Mic] browser audio processing off for", track.label);
      return stream;
    }
    stream.getTracks().forEach((t) => t.stop());
    return orig.call(this, constraints);
  };
  patched.__echocancel = true;
  Object.defineProperty(proto, "getUserMedia", { value: patched, writable: true, configurable: true });
})();
