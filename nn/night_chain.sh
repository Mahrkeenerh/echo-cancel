#!/usr/bin/env bash
# Wait for preB to finish, then fine-tune for voice preservation in double-talk (preC).
cd "$(dirname "$0")"
while pgrep -f "train.py --run preB" | while read p; do [ "$(cat /proc/$p/comm 2>/dev/null)" = python ] && echo y; done | grep -q y; do sleep 60; done
CK=$(ls runs/preB/ckpt-*.pt | tail -1)
echo "preB done ($CK), starting preC at $(date +%T)"
uv run python train.py --run preC --init "$CK" --steps 25000 --lr 2e-4 --under 3 --dt-w 1 --bs 32 --workers 6 --eval-every 5000 --p-real 0.5 --backbone-warm 0
echo "preC done at $(date +%T)"
