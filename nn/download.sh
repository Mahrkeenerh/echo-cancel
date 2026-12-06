#!/usr/bin/env bash
# Download pretraining sources (DNS Challenge 4 fullband subset + FMA-small) to DataShare.
set -u
OUT=/mnt/DataShare/Datasets/echocancel/archives
B=https://dns4public.blob.core.windows.net/dns4archive/datasets_fullband
cd "$OUT"
get() { local url=$1 f=$2; [ -f "$f.done" ] && return; curl -sSfL --retry 5 -C - "$url" -o "$f" && touch "$f.done" && echo "done $f" || echo "FAIL $f"; }
get "$B/datasets_fullband.impulse_responses_000.tar.bz2" impulse_responses_000.tar.bz2 &
get "$B/clean_fullband/datasets_fullband.clean_fullband.emotional_speech_000_NA_NA.tar.bz2" emotional_speech_000.tar.bz2 &
get "https://os.unil.cloud.switch.ch/fma/fma_small.zip" fma_small.zip &
wait
get "$B/clean_fullband/datasets_fullband.clean_fullband.read_speech_024_4.67_NA.tar.bz2" read_speech_024.tar.bz2 &
get "$B/noise_fullband/datasets_fullband.noise_fullband.freesound_000.tar.bz2" freesound_000.tar.bz2 &
get "$B/noise_fullband/datasets_fullband.noise_fullband.freesound_001.tar.bz2" freesound_001.tar.bz2 &
wait
get "$B/clean_fullband/datasets_fullband.clean_fullband.read_speech_023_4.57_4.67.tar.bz2" read_speech_023.tar.bz2 &
get "$B/noise_fullband/datasets_fullband.noise_fullband.audioset_000.tar.bz2" audioset_000.tar.bz2 &
wait
echo ALL-DONE
