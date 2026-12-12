#!/bin/sh
# push.sh -- copy every source file to the build machine and prove both sides match.
#
# WHY THIS FILE EXISTS. Three times in one day a gate or a board test ran against files that were not the files just
# edited, because the edit stayed local. Each time the measurement was meaningless and the explanation cost an hour.
# So every file is copied and the copy is proven by checksum before anything runs.
#
# FIVE CONNECTIONS, NOT TWO HUNDRED AND EIGHTY. The first version ran `scp` and then `certutil` once per file. Measured
# on 2026-12-07: one SSH connection to this machine costs 0.52 seconds, so a hundred and forty files cost two hundred and
# eighty handshakes, about two and a half minutes, to move four hundred kilobytes over a gigabit cable.
#
# The archive is the unit of transfer, and the digests of the unpacked files are the unit of proof. One `tar` over one
# connection, one unpack, and one batch file that hashes every file on the remote side and prints the results in the same
# order the local list has them.
set -e
# ./push.sh        sources only, the routine edit
# ./push.sh --vec  sources and every fixture
RYZEN=dzemi@192.168.0.50
RTL_DIRS="package number datapath encoder engine memory stream registers top"
cd "$(dirname "$0")"
# EVERY GLOB IS ALLOWED TO MATCH NOTHING. `set -e` is on, and dash applies it inside a command
# substitution, so one failing `ls` killed this script silently before it copied anything: `ls package/*.v`
# exits 2 because no folder holds a plain Verilog file except `top/`. Measured: exit status 2, no output.
FILES=$( { ls *.tcl *.bat *.bd 2>/dev/null || true
           for d in $RTL_DIRS; do ls $d/*.sv $d/*.v 2>/dev/null || true; done
           ls tb/*.sv 2>/dev/null || true
           # THE FIXTURES ARE NOT PART OF THE ROUTINE PUSH. There are 130 MB of them and they change when a generator
           # changes, not when a module does; moving them on every edit made the push slow and left one locked often
           # enough that `tar` refused to unpack and the gate ran against stale files. `./push.sh --vec` sends them.
           if [ "${1:-}" = "--vec" ]; then ls tb/*.txt 2>/dev/null || true; fi; } )
NFILES=$(echo $FILES | wc -w)
echo $FILES | tr ' ' '\n' > /tmp/push_files.txt

# ---------------------------------------------------------------- the transfer
TAR=/tmp/fpg4_rtl_push.tar
tar cf "$TAR" $FILES
A=$(md5sum "$TAR" | cut -d' ' -f1)
scp -q "$TAR" "$RYZEN:C:/Users/dzemi/fpg4_rtl_push.tar"
B=$(ssh "$RYZEN" "certutil -hashfile C:/Users/dzemi/fpg4_rtl_push.tar MD5" 2>/dev/null | sed -n 2p | tr -d ' \r')
if [ "$A" != "$B" ]; then
    echo "PUSH MISMATCH the archive arrived damaged: local $A remote $B"
    exit 1
fi
# ONE CONNECTION, AND `tar` MAKES THE FOLDERS. The old version spent six connections on `mkdir`.
ssh "$RYZEN" 'cmd /c "cd /d C:\Users\dzemi\fpg4\rtl && tar xf C:\Users\dzemi\fpg4_rtl_push.tar"' >/dev/null 2>&1 || {
    echo "PUSH MISMATCH the archive did not unpack"; exit 1; }

# ---------------------------------------------------------------- the proof
# ONE BATCH FILE, ONE CONNECTION, ONE DIGEST PER FILE. `certutil` cannot walk a folder, and calling it once per file over
# its own connection is what made this slow. A batch file pays the connection once and the process spawn per file is
# thirty milliseconds.
# CRLF, AND IT IS NOT OPTIONAL. `cmd` reads a batch file line by line and a line ending in a bare newline leaves the
# last token joined to whatever follows, so the first version of this file ran and printed nothing.
# FORWARD SLASHES EVERYWHERE IN THE BATCH FILE. A backslash in a generated batch file is one escape away from a carriage
# return, and the first version of this file shipped a `cd` line with a CR inside it and printed nothing at all.
{
    echo '@echo off'
    echo 'cd /d C:/Users/dzemi/fpg4/rtl'
    for f in $FILES; do echo "certutil -hashfile $f MD5 | findstr /v /c:\"MD5 hash\" /c:\"CertUtil\""; done
} > /tmp/push_verify.bat.unix
sed 's/$/\r/' /tmp/push_verify.bat.unix > /tmp/push_verify.bat
scp -q /tmp/push_verify.bat "$RYZEN:C:/Users/dzemi/push_verify.bat"
ssh "$RYZEN" 'cmd /c C:\Users\dzemi\push_verify.bat' 2>/dev/null | tr -d ' \r' | grep -E '^[0-9a-f]{32}$' > /tmp/push_remote.txt || true
if [ ! -s /tmp/push_remote.txt ]; then
    echo "PUSH MISMATCH the remote digest list came back empty"
    exit 1
fi
md5sum $(cat /tmp/push_files.txt) | awk '{print $1}' > /tmp/push_local.txt

if diff -q /tmp/push_local.txt /tmp/push_remote.txt >/dev/null; then
    echo "PUSH OK $NFILES files match"
    exit 0
fi
echo "PUSH MISMATCH these files differ:"
L=$(wc -l < /tmp/push_local.txt); R=$(wc -l < /tmp/push_remote.txt)
[ "$L" = "$R" ] || echo "  the remote list holds $R digests and the local one holds $L, so the orders do not line up"
paste -d' ' /tmp/push_files.txt /tmp/push_local.txt /tmp/push_remote.txt \
    | awk '$2 != $3 {print "  " $1 "  local " $2 "  remote " $3}' | head -20
exit 1
