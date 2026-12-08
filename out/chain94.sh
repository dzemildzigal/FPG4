#!/bin/bash
# chain94.sh
#
# BUILD 94: the image count is sixteen bits, so one transfer carries the whole MNIST test set.
#
# THE PROBLEM THIS BUILDS A FIX FOR. Build 93 measures 0.157 s for ten thousand images, of which 0.038 s is the processing
# system setting up forty one batches: about ninety register accesses each, at five to six microseconds per access. The
# count register `0xBC` was eight bits, so two hundred and fifty five images was the largest batch a transfer could carry.
# A sixteen bit count makes one batch of ten thousand legal and removes forty of the forty one setups.
#
# WHAT CHANGES, and nothing else:
#   `axil_regs`   the count register and its output, eight bits to sixteen
#   `fwd_top`     the count's own wire, eight to sixteen
#   `fwd_engine`  the count's registered copy and the finished image counter, eight to sixteen
#   `layer_seq`   the latched count, the image counter and its compare, eight to sixteen
#   `out_stream`  the images left counter, eight to sixteen (model mode gives it one, but single layer mode gives it the
#                 register, and a cap that only exists on one of two paths is the kind of trap this project logs)
#   benches       every driving signal widened, and ONE NEW BENCH: `tb_img_batch`, two hundred and sixty images in one
#                 run, one packet, one last beat. It fails on the eight bit design by running four images.
#
# PREDICTION ON THE RECORD, docs/roadmap.md section 6, written before the run:
#   wall time 0.157 s to 0.118 s, 63,878 to about 84,500 images per second
#   arithmetic clocks unchanged at 913 per image and 9,130,000 for ten thousand
#   FALSIFIER: a run above 0.125 s, or any change in the 120,000 exact logits
#
# Any stage that fails prints CHAIN94 ERROR and stops. The last line on success is CHAIN94 DONE.

set -u
cd /home/dzemo/Desktop/PROJECTS/FPG4 || exit 1
LOG=out/chain94.log
: > "$LOG"

say() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG"; }
die() { say "CHAIN94 ERROR: $*"; exit 1; }

RYZEN=dzemi@192.168.0.50
PYNQ=xilinx@192.168.0.123
IMPL='C:/Users/dzemi/fpg4/rtl/fwd_proj/fwd_proj.runs/impl_1/fwd_wrapper.bit'
HWH='C:/Users/dzemi/fpg4/rtl/fwd_proj/fwd_proj.gen/sources_1/bd/fwd/hw_handoff/fwd.hwh'

# ---------------------------------------------------------------- stage 1, push
say "STAGE 1 push the RTL and verify every checksum"
(cd rtl && ./push.sh) > /tmp/push94.log 2>&1
tail -3 /tmp/push94.log | tee -a "$LOG"
grep -q "PUSH OK" /tmp/push94.log || die "the push did not verify every file"

# ---------------------------------------------------------------- stage 2, gate
say "STAGE 2 the gate on the Ryzen, twenty seven benches"
ssh -o ServerAliveInterval=30 "$RYZEN" 'cmd /c "cd /d C:\Users\dzemi\fpg4\rtl && rd /s /q xsim.dir 2>nul & gate.bat > gate.out 2>&1"'
ssh -o BatchMode=yes "$RYZEN" 'cmd /c type C:\Users\dzemi\fpg4\rtl\gate.out' 2>&1 | tr -d '\r' > out/gate94.log
grep -aE " PASS: |FAIL:|Fatal|GATES" out/gate94.log | tee -a "$LOG"
grep -aq "GATES DONE" out/gate94.log || die "the gate did not reach the end"
grep -aqE "FAIL:|Fatal" out/gate94.log && die "a bench failed"
say "STAGE 2 GREEN, $(grep -ac ' PASS: ' out/gate94.log) benches"

# ---------------------------------------------------------------- stage 3, build
say "STAGE 3 build 94 on the Ryzen, twelve to twenty minutes"
cat > /tmp/b94.bat.unix <<'BAT'
@echo off
cd /d C:\Users\dzemi\fpg4\rtl
call D:\Xilinx\Vivado\2024.1\bin\vivado.bat -mode batch -source bd_top.tcl -notrace > build94.out 2>&1
echo BUILD94 DONE
BAT
sed 's/$/\r/' /tmp/b94.bat.unix > /tmp/b94.bat
scp -q -o BatchMode=yes /tmp/b94.bat "$RYZEN:C:/Users/dzemi/" 2>>"$LOG" || die "could not send b94.bat"
OUT=$(ssh -o BatchMode=yes "$RYZEN" 'cmd /c "C:\Users\dzemi\b94.bat"' 2>&1 | tr -d '\r')
say "STAGE 3 tail: $(echo "$OUT" | tail -1)"
echo "$OUT" | grep -aq "BUILD94 DONE" || die "the build did not reach the end"
scp -q "$RYZEN:C:/Users/dzemi/fpg4/rtl/build94.out" /tmp/bo94.log 2>>"$LOG" || die "no build log"
tr -d '\r' < /tmp/bo94.log | grep -aE "^FWD_TOP_WNS|BD \| Slice LUTs|BD \| Slice Registers|BD \| Block RAM Tile|BD \| DSPs|^BD PATH|CRITICAL WARNING: \[Place|ERROR|LUT as Memory" \
    | sed 's/  */ /g' | tee -a "$LOG"

# ---------------------------------------------------------------- stage 4, paths
say "STAGE 4 the worst paths"
cat > /tmp/tim94.tcl.unix <<'TCL'
open_checkpoint C:/Users/dzemi/fpg4/rtl/fwd_proj/fwd_proj.runs/impl_1/fwd_wrapper_routed.dcp
report_timing -max_paths 10 -nworst 1 -path_type summary -file C:/Users/dzemi/tim94_sum.rpt
report_timing -max_paths 1 -nworst 1 -path_type full -file C:/Users/dzemi/tim94_w1.rpt
puts "TIM94 DONE"
TCL
sed 's/$/\r/' /tmp/tim94.tcl.unix > /tmp/tim94.tcl
cat > /tmp/tim94.bat.unix <<'BAT'
@echo off
call D:\Xilinx\Vivado\2024.1\bin\vivado.bat -mode batch -source C:\Users\dzemi\tim94.tcl -notrace > C:\Users\dzemi\tim94.out 2>&1
echo TIM94 BAT DONE
BAT
sed 's/$/\r/' /tmp/tim94.bat.unix > /tmp/tim94.bat
scp -q /tmp/tim94.tcl /tmp/tim94.bat "$RYZEN:C:/Users/dzemi/" 2>>"$LOG"
ssh -o BatchMode=yes "$RYZEN" 'cmd /c "C:\Users\dzemi\tim94.bat"' 2>&1 | tr -d '\r' | tee -a "$LOG" | grep -a "TIM94 BAT DONE" > /dev/null
scp -q "$RYZEN:C:/Users/dzemi/tim94_sum.rpt" /tmp/tim94_sum.rpt 2>>"$LOG"
scp -q "$RYZEN:C:/Users/dzemi/tim94_w1.rpt"  /tmp/tim94_w1.rpt  2>>"$LOG"
{
  echo "  --- ten worst paths"
  tr -d '\r' < /tmp/tim94_sum.rpt | sed -n '16,40p' | cut -c1-100
  echo "  --- worst path one"
  tr -d '\r' < /tmp/tim94_w1.rpt | grep -aE "Slack \(|Source:|Destination:|Data Path Delay|Logic Levels" | cut -c1-100
} | tee -a "$LOG"

# ---------------------------------------------------------------- stage 5, transfer
say "STAGE 5 bitstream, handoff file and the board script to the PYNQ"
scp -q "$RYZEN:$IMPL" /tmp/fwd94.bit 2>>"$LOG" || die "no bitstream came back"
scp -q "$RYZEN:$HWH"  /tmp/fwd94.hwh 2>>"$LOG" || die "no handoff file came back"
scp -q /tmp/fwd94.bit "$PYNQ:/home/xilinx/fpg4/fwd.bit"  2>>"$LOG" || die "could not land fwd.bit"
scp -q /tmp/fwd94.hwh "$PYNQ:/home/xilinx/fpg4/fwd.hwh"  2>>"$LOG" || die "could not land fwd.hwh"
scp -q board/acc10k.py "$PYNQ:/home/xilinx/fpg4/acc10k.py" 2>>"$LOG" || die "could not land acc10k.py"

for f in fwd.bit fwd.hwh acc10k.py; do
    case "$f" in
        fwd.bit)    L=$(md5sum /tmp/fwd94.bit | cut -d' ' -f1) ;;
        fwd.hwh)    L=$(md5sum /tmp/fwd94.hwh | cut -d' ' -f1) ;;
        acc10k.py)  L=$(md5sum board/acc10k.py | cut -d' ' -f1) ;;
    esac
    R=$(ssh "$PYNQ" "md5sum /home/xilinx/fpg4/$f" 2>/dev/null | cut -d' ' -f1)
    say "STAGE 5 $f  local $L  pynq $R"
    [ "$L" = "$R" ] || die "$f on the PYNQ is not the file I built"
done
say "STAGE 5 ok, every file verified: bitstream $(md5sum /tmp/fwd94.bit | cut -d' ' -f1)"

# ---------------------------------------------------------------- stage 6, board
# THE SMOKE CASE FIRST. Eight images in one batch of ten thousand. A wrong answer here costs a second, and a wrong answer
# on the full set costs a minute plus the comparison.
say "STAGE 6a smoke: eight images in one run, the whole store, three layers"
ssh "$PYNQ" 'echo xilinx | sudo -S -i bash -c "cd /home/xilinx/fpg4 && python3 -u acc10k.py 10000 8"' 2>&1 \
    | tr -d '\r' | tee -a "$LOG" | grep -aE "LOGITS|ACCURACY|BATCH PASS|1 FULL|FAIL"
grep -aq "LOGITS 96 of 96" "$LOG" || die "the smoke run did not answer eight images exactly"

say "STAGE 6b the whole test set in ONE transfer"
ssh "$PYNQ" 'echo xilinx | sudo -S -i bash -c "cd /home/xilinx/fpg4 && python3 -u acc10k.py 10000"' 2>&1 \
    | tr -d '\r' | tee -a "$LOG" | grep -aE "FCLK0|STORE|LOGITS|ACCURACY|COUNTERS|TIMING|SPLIT|BATCH images|1 FULL"

say "CHAIN94 DONE"
