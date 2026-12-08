#!/bin/sh
# sweep.sh -- the shape sweep: nineteen shapes of one layer, on the board, in one session.
#
# WHAT IT DOES, in the order that makes a failure name itself:
#   1  build the cases with `python/shape_sweep.py`
#   2  pack them with the runner and give the package a digest, so a result belongs to the fixture that made it
#   3  copy the package, and verify the copy against the local digest
#   4  run the runner on the PYNQ against the build already there, and keep its output
#   5  fetch `results.jsonl` and print the table
#
# THE RESUME RULE. The board keeps `sweep/results.jsonl`. A case with a result from THIS package is skipped, so a run that
# stops halfway does not repeat the twenty minutes already spent. A new package has a new digest, so no stale answer is
# ever skipped.
set -e
PYNQ=xilinx@192.168.0.123
cd "$(dirname "$0")/.."

say() { echo "[$(date +%H:%M:%S)] $*"; }

say "SWEEP stage 1 the cases"
(cd python && uv run python shape_sweep.py)

say "SWEEP stage 2 the package"
rm -rf /tmp/sw
mkdir -p /tmp/sw/sweep
cp board/sweep.py /tmp/sw/
cp out/sweep/index.json /tmp/sw/sweep/
for f in out/sweep/k*.txt out/sweep/k*.bin; do cp "$f" /tmp/sw/sweep/; done
ID=$(cd /tmp/sw && cat sweep/* | md5sum | cut -d' ' -f1)
printf '{"id": "%s"}\n' "$ID" > /tmp/sw/sweep/run.json
tar -C /tmp/sw -cf /tmp/sweep.tar sweep.py sweep
L=$(md5sum /tmp/sweep.tar | cut -d' ' -f1)
say "SWEEP stage 2 package $L, fixture $ID, $(ls /tmp/sw/sweep | wc -l) files"

say "SWEEP stage 3 the copy"
scp -q /tmp/sweep.tar "$PYNQ:/home/xilinx/"
R=$(ssh "$PYNQ" "md5sum /home/xilinx/sweep.tar" | cut -d' ' -f1)
[ "$L" = "$R" ] || { echo "SWEEP ERROR package local $L pynq $R"; exit 1; }
ssh "$PYNQ" "tar -C /home/xilinx/fpg4 -xf /home/xilinx/sweep.tar"
say "SWEEP stage 3 package landed and matches"

say "SWEEP stage 4 the run"
# THE STATUS OF THE RUN IS THE STATUS OF THE SSH, NOT OF THE TEE. A pipeline reports its last command, so a failed run
# through `| tee` looked like success once and skipped to stage 5 with nothing to fetch. The log is a file now and the
# status is tested.
set +e
ssh "$PYNQ" 'echo xilinx | sudo -S -i bash -c "cd /home/xilinx/fpg4 && python3 -u sweep.py"' > out/sweep_run.log 2>&1
RC=$?
set -e
tr -d '\r' < out/sweep_run.log
[ "$RC" = 0 ] || { echo "SWEEP ERROR the board run exited $RC, see out/sweep_run.log"; exit 1; }
grep -q "SWEEP DONE" out/sweep_run.log || { echo "SWEEP ERROR no completion line, see out/sweep_run.log"; exit 1; }

say "SWEEP stage 5 the results"
scp -q "$PYNQ:/home/xilinx/fpg4/sweep/results.jsonl" out/sweep/results.jsonl || true
python3 python/shape_sweep_fit.py || true

say "SWEEP DONE"
