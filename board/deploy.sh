#!/bin/sh
# deploy.sh -- fetch the bitstream off the Ryzen, put it on the board, prove the copy, and name the script to run.
#
# WHY THIS FILE EXISTS. Twice I ran a board test against a bitstream that was not the one just built, and read registers
# that did not exist there. Every deployment now fetches, copies, and compares the checksum in the same command, so a
# stale board cannot happen again.
set -e
BOARD=xilinx@192.168.0.123
RUN=${1:-run_full.py}
cd "$(dirname "$0")"
scp -q dzemi@192.168.0.50:C:/Users/dzemi/fpg4/rtl/fwd.bit ./fwd.bit
scp -q dzemi@192.168.0.50:C:/Users/dzemi/fpg4/rtl/fwd.hwh ./fwd.hwh
scp -q fwd.bit fwd.hwh "$BOARD:/home/xilinx/fpg4/"
LOCAL=$(md5sum fwd.bit | cut -d' ' -f1)
REMOTE=$(ssh "$BOARD" 'md5sum /home/xilinx/fpg4/fwd.bit' | cut -d' ' -f1)
echo "BITSTREAM local $LOCAL board $REMOTE"
[ "$LOCAL" = "$REMOTE" ] || { echo "DEPLOY FAIL: the board does not hold the build"; exit 1; }
echo "DEPLOY OK"
