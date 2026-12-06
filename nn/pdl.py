"""Parallel HTTP range downloader: pdl.py URL OUT [N]  (resumable per part; writes OUT.done when complete)."""
import os, subprocess, sys, concurrent.futures as cf
url, out = sys.argv[1], sys.argv[2]
n = int(sys.argv[3]) if len(sys.argv) > 3 else 12
if os.path.exists(out + ".done"):
    sys.exit(0)
size = int(next(l.split()[1] for l in subprocess.run(["curl", "-sIL", url], capture_output=True, text=True).stdout.splitlines()
                if l.lower().startswith("content-length:")))
step = -(-size // n)
def part(i):
    a, b = i * step, min(size, (i + 1) * step) - 1
    p = f"{out}.part{i:02d}"
    for _ in range(20):
        have = os.path.getsize(p) if os.path.exists(p) else 0
        if have >= b - a + 1:
            return
        subprocess.run(["curl", "-sSfL", "--retry", "5", "-r", f"{a + have}-{b}", url, "-o", "-"],
                       stdout=open(p, "ab"))
    raise RuntimeError(f"part {i} failed")
with cf.ThreadPoolExecutor(n) as ex:
    list(ex.map(part, range(n)))
with open(out, "wb") as f:
    for i in range(n):
        p = f"{out}.part{i:02d}"
        with open(p, "rb") as g:
            while (b := g.read(1 << 24)):
                f.write(b)
        os.remove(p)
assert os.path.getsize(out) == size, "size mismatch"
open(out + ".done", "w").close()
print("done", out, size, flush=True)
