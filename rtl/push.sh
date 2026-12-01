#!/bin/sh
# push.sh -- copy every source file to the build machine and prove both sides match.
#
# WHY THIS FILE EXISTS. Three times in one day a gate or a board test ran against files that were not the files just
# edited, because the edit stayed local. Each time the measurement was meaningless and the explanation cost an hour.
# This copies, then compares checksums one file at a time, and stops on the first mismatch.
set -e
RYZEN=dzemi@192.168.0.50
cd "$(dirname "$0")"
FILES=$(ls *.sv *.v *.tcl *.bat *.bd tb/*.sv tb/*.txt 2>/dev/null)
TBS=$(ls tb/*.sv 2>/dev/null)
fail=0
for f in $FILES; do
    scp -q "$f" "$RYZEN:C:/Users/dzemi/fpg4/rtl/$f"
    a=$(md5sum "$f" | cut -d' ' -f1)
    b=$(ssh "$RYZEN" "certutil -hashfile C:/Users/dzemi/fpg4/rtl/$f MD5" 2>/dev/null | sed -n 2p | tr -d ' \r')
    [ "$a" = "$b" ] || { echo "PUSH MISMATCH $f"; fail=1; }
done
for f in $TBS; do
    scp -q "$f" "$RYZEN:C:/Users/dzemi/fpg4/rtl/$f"
    a=$(md5sum "$f" | cut -d' ' -f1)
    b=$(ssh "$RYZEN" "certutil -hashfile C:/Users/dzemi/fpg4/rtl/$f MD5" 2>/dev/null | sed -n 2p | tr -d ' \r')
    [ "$a" = "$b" ] || { echo "PUSH MISMATCH $f"; fail=1; }
done
[ "$fail" = 0 ] && echo "PUSH OK $(echo $FILES $TBS | wc -w) files match"
exit $fail
