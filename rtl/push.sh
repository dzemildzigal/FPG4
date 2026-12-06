#!/bin/sh
# push.sh -- copy every source file to the build machine and prove both sides match.
#
# WHY THIS FILE EXISTS. Three times in one day a gate or a board test ran against files that were not the files just
# edited, because the edit stayed local. Each time the measurement was meaningless and the explanation cost an hour.
# This copies, then compares checksums one file at a time, and stops on the first mismatch.
set -e
RYZEN=dzemi@192.168.0.50
cd "$(dirname "$0")"
RTL_DIRS="package number datapath encoder engine memory stream registers top"
# EVERY GLOB IS ALLOWED TO MATCH NOTHING. `set -e` is on, and dash applies it inside a command
# substitution, so one failing `ls` killed this script silently before it copied anything: `ls package/*.v`
# exits 2 because no folder holds a plain Verilog file except `top/`. Measured: exit status 2, no output.
FILES=$( { ls *.tcl *.bat *.bd 2>/dev/null || true
           for d in $RTL_DIRS; do ls $d/*.sv $d/*.v 2>/dev/null || true; done
           ls tb/*.sv tb/*.txt 2>/dev/null || true; } )
TBS=$(ls tb/*.sv 2>/dev/null || true)

# SCP WILL NOT MAKE A DIRECTORY. Windows answers `No such file or directory` and the copy silently does not
# happen, so every folder is created once before the first file moves. `md` on an existing folder answers an
# error code, which is why the call is allowed to fail.
for d in $RTL_DIRS tb; do
    ssh "$RYZEN" "cmd /c \"mkdir C:\\Users\\dzemi\\fpg4\\rtl\\$d 2>nul\"" >/dev/null 2>&1 || true
done
fail=0
for f in $FILES; do
    # THE COPY IS VERIFIED BY CHECKSUM, NOT BY THE EXIT CODE OF `scp`. Windows answers `dest open ... Failure` for a
    # file it has just written, every time, for `tb/vec_amax16p.txt`, and the file is there and matches. A copy that
    # stops the script on an error it can disprove is a copy that stops real work.
    scp -q "$f" "$RYZEN:C:/Users/dzemi/fpg4/rtl/$f" || true
    a=$(md5sum "$f" | cut -d' ' -f1)
    b=$(ssh "$RYZEN" "certutil -hashfile C:/Users/dzemi/fpg4/rtl/$f MD5" 2>/dev/null | sed -n 2p | tr -d ' \r')
    [ "$a" = "$b" ] || { echo "PUSH MISMATCH $f"; fail=1; }
done
for f in $TBS; do
    # THE COPY IS VERIFIED BY CHECKSUM, NOT BY THE EXIT CODE OF `scp`. Windows answers `dest open ... Failure` for a
    # file it has just written, every time, for `tb/vec_amax16p.txt`, and the file is there and matches. A copy that
    # stops the script on an error it can disprove is a copy that stops real work.
    scp -q "$f" "$RYZEN:C:/Users/dzemi/fpg4/rtl/$f" || true
    a=$(md5sum "$f" | cut -d' ' -f1)
    b=$(ssh "$RYZEN" "certutil -hashfile C:/Users/dzemi/fpg4/rtl/$f MD5" 2>/dev/null | sed -n 2p | tr -d ' \r')
    [ "$a" = "$b" ] || { echo "PUSH MISMATCH $f"; fail=1; }
done
[ "$fail" = 0 ] && echo "PUSH OK $(echo $FILES $TBS | wc -w) files match"
exit $fail
