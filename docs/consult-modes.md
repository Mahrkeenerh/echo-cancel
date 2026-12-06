# Consultation: which output modes does a personalized neural echo canceller need?

## Context
One user, one room, Linux/PipeWire. Desktop speakers (no headset) + USB mic. We have a working personalized
neural model (DeepFilterNet3-based, 48 kHz, 20 ms latency, ~3 M params) that gets the speakers' digital signal
(the "reference") as input. Measured on real held-out recordings it removes speaker echo extremely well
(~90 dB in its voice-only output, user rates it "99 %" vs. 90 % for the best off-the-shelf model). The output
becomes a virtual mic that Discord/Teams/etc. use; a tray menu switches modes.

The network currently has a shared trunk and two small output heads:
- **Voice head** — keeps only the user's voice; removes speaker echo, background noise, clicks, everything else.
- **Clean head** — redefined today as: voice + *extra transient* sounds (keyboard/mouse clicks, the user handling
  things) on top of silence; removes speaker echo AND constant background (fan, hum, room tone). Training for it
  is harder (it must use the reference to tell speaker sound from room sound, and a stationary-vs-transient split
  of noise). Its current version leaves a faint tonal residue of the speaker music.

A third mode, **All**, was defined as: Clean output + the PC's own audio mixed in *digitally* from the reference
(only shareable apps — never the voice-chat app, or teammates hear themselves).

## The user's actual use cases (their words, paraphrased)
- **Gaming / meetings while talking** → Voice mode. Game audio and occasional music play on the speakers.
- **Playing something from the PC for others** (e.g. during a presentation when the app's "share audio" misbehaves)
  → All mode: the user's voice crisp and clean, the PC audio crisp and clean (digital), and background noise
  (fan, steps outside) removed.
- **Clean mode**: the user can't think of a use case for it.
- Music playing during a meeting is not a real use case; phone audio is not a use case.

## Options as we see them
A. **Two modes, one head**: *Voice* (voice head) and *Share* (= voice head + selected PC streams mixed digitally).
   Drop the Clean head entirely → simpler training, all capacity on the voice task.
B. **Three modes, two heads** (current plan): Voice, Clean (voice + transient room sounds), All (= Clean + PC audio).
C. **Two modes, two heads**: Voice + Share, where Share uses a Clean-like head so the user's typing/handling noise
   is kept (e.g. "here, listen while I click through this") — only if that has value.
D. Something else (e.g. a continuous "room sound amount" slider instead of discrete modes; or Share mode built
   outside the model entirely in PipeWire).

## Questions
1. Is the user overcomplicating this? Which option would you pick, and why?
2. For "Share/All": should the PC audio be mixed in the virtual mic at all (vs. relying on the meeting app's own
   share-audio, or a separate virtual source / PipeWire loopback the app can pick)? What are the pitfalls (feedback
   loops when the meeting app's own output is in the reference, levels, latency/lip-sync between voice and PC
   audio, ducking)?
3. If we drop the Clean head: any reason to keep a second head anyway (e.g. as an auxiliary training target that
   helps the voice head), or is a single head strictly better for quality?
4. Anything about the mode design that would bite later (switching artifacts, training cost, testing burden)?

Be concrete and opinionated; recommendation first. <= 500 words.
