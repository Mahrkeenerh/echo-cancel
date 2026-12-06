#!/usr/bin/env bash
# DNS Challenge 4 fullband subset via parallel range requests (pdl.py).
set -u
OUT=/mnt/DataShare/Datasets/echocancel/archives
B=https://dns4public.blob.core.windows.net/dns4archive/datasets_fullband
P="python3 $(dirname "$0")/pdl.py"
$P "$B/clean_fullband/datasets_fullband.clean_fullband.emotional_speech_000_NA_NA.tar.bz2" $OUT/emotional_speech_000.tar.bz2 8
$P "$B/noise_fullband/datasets_fullband.noise_fullband.freesound_001.tar.bz2" $OUT/freesound_001.tar.bz2 8
$P "$B/clean_fullband/datasets_fullband.clean_fullband.read_speech_024_4.67_NA.tar.bz2" $OUT/read_speech_024.tar.bz2 16
$P "$B/noise_fullband/datasets_fullband.noise_fullband.freesound_000.tar.bz2" $OUT/freesound_000.tar.bz2 16
$P "$B/clean_fullband/datasets_fullband.clean_fullband.read_speech_023_4.57_4.67.tar.bz2" $OUT/read_speech_023.tar.bz2 16
$P "$B/noise_fullband/datasets_fullband.noise_fullband.audioset_000.tar.bz2" $OUT/audioset_000.tar.bz2 16
echo ALL-DNS-DONE
