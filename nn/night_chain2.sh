#!/usr/bin/env bash
# After preC: Clean-mode fine-tune (preD): Clean = voice + transient extra sounds only (constant background removed),
# stronger Clean echo penalty + (clean - voice == extra sounds) consistency loss.
cd "$(dirname "$0")"
while pgrep -f "train.py --run preC" | while read p; do [ "$(cat /proc/$p/comm 2>/dev/null)" = python ] && echo y; done | grep -q y; do sleep 60; done
CK=$(ls runs/preC/ckpt-*.pt | tail -1)
echo "preC done ($CK), starting preD at $(date +%T)"
uv run python train.py --run preD --init "$CK" --steps 25000 --lr 2e-4 --under 3 --dt-w 1 --leak-e-clean 8 --cons 1 \
    --bs 32 --workers 6 --eval-every 5000 --p-real 0.6 --backbone-warm 0
echo "preD done at $(date +%T)"
