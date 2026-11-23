#!/bin/sh
# The i5 half of L9: MNIST, eight arms, ten seeds each, four workers.
# Launched by out/launch_l9.sh only after the L7c matrix is off both machines, so the code is frozen between arms.
export PATH=/home/dzemo/.local/bin:/usr/local/bin:/usr/bin:/bin
export PYTHONPATH=.
export OPENBLAS_NUM_THREADS=4
cd /home/dzemo/Desktop/PROJECTS/FPG4/python || exit 1
S=42,4242,424242,123,456,789,1010,2020,3030,4040
for a in "adam 16 log7" "sgd 0 0" "sgdm 16 0" "lion 8 0" "lion 4 0" "muon 16 0" "muon 8 0" "adafactor 16 log8"; do
  set -- $a
  # the muon arms run fewer workers than the rest, because Newton-Schulz multiplies the BLAS calls and
  # eight processes of BLAS threads on four cores spin instead of work
  W=4
  [ "$1" = "muon" ] && W=2
  uv run python runs_l9.py mnist 64 $W "$1" "$2" "$3" DAW a6e6 $S
done
echo ALL L9 I5 DONE
