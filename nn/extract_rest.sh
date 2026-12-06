#!/usr/bin/env bash
# Extract remaining DNS archives one by one into raw/, deleting each archive afterwards.
set -eu
cd /mnt/DataShare/Datasets/echocancel
for a in impulse_responses_000 read_speech_024 freesound_000 audioset_000 read_speech_023; do
  d=raw/$a; mkdir -p $d
  tar -xjf archives/$a.tar.bz2 -C $d && rm -f archives/$a.tar.bz2 archives/$a.tar.bz2.done && echo "extracted $a $(du -sh $d | cut -f1)"
done
rm -f archives/emotional_speech_000.tar.bz2* archives/freesound_001.tar.bz2*
echo EXTRACT-DONE
