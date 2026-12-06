"""Convert raw corpora into int16 48 kHz shards for fast random cropping.

    uv run python build_shards.py <name> <channels> <max_hours> <glob> [<glob> ...]

Writes /mnt/DataShare/Datasets/echocancel/shards/<name>.bin (int16, interleaved if stereo) and
<name>.idx.npy ([N, 2] start/length in frames). Clips shorter than 1 s are skipped; near-silent clips
(RMS < -60 dBFS) too. Files are shuffled (seed 0) before the hour cap so the subset is varied.
"""
import random
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf

SR = 48000
BASE = Path("/mnt/DataShare/Datasets/echocancel")


def load(args):
    path, ch = args
    try:
        if path.suffix.lower() == ".wav" or path.suffix.lower() == ".flac":
            x, sr = sf.read(str(path), dtype="float32", always_2d=True)
            if sr != SR:
                raise ValueError("sr")
            x = x.mean(1, keepdims=True) if ch == 1 else (np.repeat(x, 2, 1) if x.shape[1] == 1 else x[:, :2])
        else:
            out = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-ac", str(ch), "-ar", str(SR), "-f", "f32le", "-"],
                                 capture_output=True, timeout=120).stdout
            x = np.frombuffer(out, "<f4").reshape(-1, ch)
        if len(x) < SR or np.sqrt(np.mean(x**2)) < 1e-3:
            return None
        peak = np.abs(x).max()
        if peak > 1:
            x = x / peak
        return (x * 32767).astype("<i2")
    except Exception:
        return None


def main():
    name, ch, max_h = sys.argv[1], int(sys.argv[2]), float(sys.argv[3])
    files = []
    for g in sys.argv[4:]:
        files += sorted(BASE.glob(g))
    random.Random(0).shuffle(files)
    out = BASE / "shards"
    out.mkdir(parents=True, exist_ok=True)
    budget = int(max_h * 3600 * SR)
    idx, total = [], 0
    with open(out / f"{name}.bin", "wb") as f, ProcessPoolExecutor(12) as ex:
        for x in ex.map(load, [(p, ch) for p in files], chunksize=8):
            if x is None:
                continue
            idx.append((total, len(x)))
            f.write(x.tobytes())
            total += len(x)
            if total >= budget:
                break
    np.save(out / f"{name}.idx.npy", np.array(idx, dtype=np.int64))
    print(f"{name}: {len(idx)} clips, {total / SR / 3600:.2f} h, {ch} ch, from {len(files)} files", flush=True)


if __name__ == "__main__":
    main()
