"""Does the model use the reference? Real held-out echo per content kind, with the reference vs. zeroed.

    uv run python eval_ref.py runs/preA/ckpt-0015000.pt [...]
"""
import json
import sys

import numpy as np
import torch

import aecnet as A
from sim import ECHO_DIR, SR, RealEcho


def main():
    dev = torch.device("cuda")
    val = RealEcho(6 * SR, "val")
    kinds = {}
    for sess in ECHO_DIR.glob("*/events.jsonl"):
        for line in sess.read_text().splitlines():
            e = json.loads(line)
            kinds[(sess.parent, e["start"])] = e["kind"]
    lv = lambda x: 10 * np.log10(np.mean(x[SR:] ** 2) + 1e-14)
    for ck in sys.argv[1:]:
        m = A.AecNet().to(dev).eval()
        m.load_state_dict(torch.load(ck, map_location=dev, weights_only=False)["ema"], strict=False)
        res = {}
        for d, s, e, vol in val.segs:
            st = s + SR
            k = st // (600 * SR)
            if (st + 6 * SR) // (600 * SR) != k:
                continue
            x = np.asarray(val._chunk(d, k)[st - k * 600 * SR: st - k * 600 * SR + 6 * SR], np.float32)
            mic = torch.from_numpy(x[:, 0].copy())[None].to(dev)
            ref = torch.from_numpy((x[:, 1:].T * 10 ** (vol / 20)).copy())[None].to(dev)
            r = {}
            with torch.no_grad():
                for tag, rr in (("ref", ref), ("zero", torch.zeros_like(ref))):
                    o, _, _ = m(mic, rr)
                    for h in o:
                        y = m.stft.inverse(o[h][0])[0, : mic.shape[1]].cpu().numpy()
                        r[(h, tag)] = lv(x[:, 0]) - lv(y)
            res.setdefault(kinds[(d, s)], []).append(r)
        print(f"\n{ck}\n{'kind':14} n  | Voice: with ref / ref zeroed | Clean: with ref / ref zeroed   (dB of real echo removed)")
        for kind, v in sorted(res.items()):
            f = lambda h, t: np.mean([q[(h, t)] for q in v])
            print(f"{kind:14} {len(v):2d} | {f('voice','ref'):6.1f} / {f('voice','zero'):6.1f}         | {f('clean','ref'):6.1f} / {f('clean','zero'):6.1f}")


if __name__ == "__main__":
    main()
