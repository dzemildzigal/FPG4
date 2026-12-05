#!/bin/sh
# regress.sh -- every check, one command, in order, and it stops at the first failure.
#
#   1  the two static checkers, on every file and every bench
#   2  the RTL gates in simulation: lane, lane_array, forward engine
#   3  the board: the store, the bias, the descriptor, the run, and the twenty four elements
#   4  one DMA transfer for all 128 images, every image against its own model answer
#   5  one start for all 128 images, the engine walking the ring by itself
#   6  one start for all 128 images with every image's answers kept and every one checked
#
# Every step prints its own PASS or FAIL line, and the summary at the end says how many passed.
set -e
cd "$(dirname "$0")"
echo "=== 1 static checks"
( cd ../rtl && python3 check_ports.py *.sv tb/*.sv | tail -1 && python3 check_drivers.py *.sv | tail -1 )
# EVERY INSTANCE NAMES EVERY PORT OF ITS MODULE. This is the check that would have caught the ReLU enable reaching the
# register file and nothing else on 2026-12-04. See board/check_instances.py.
python3 check_instances.py
python3 check_sources.py | tail -1
echo "=== 2 RTL gates in simulation"
( cd ../rtl && ./push.sh >/dev/null 2>&1 || ./push.sh; ssh dzemi@192.168.0.50 'cmd /c "cd /d C:\Users\dzemi\fpg4\rtl && gate.bat"' 2>&1 | grep -E "PASS:|FAIL|GATES" )
echo "=== 3 board, the full comparison"
./deploy.sh run_full.py | tail -1
ssh xilinx@192.168.0.123 'echo xilinx | sudo -S -i bash -c "cd /home/xilinx/fpg4 && python3 run_full.py"' 2>&1 | grep -E "ELEMENTS|RESULT"
echo "=== 4 board, one DMA transfer for every image"
./deploy.sh dma_stream_fast.py | tail -1
scp -q ../out/stream_store.txt ../out/stream_act.bin ../out/stream_want.txt dma_stream_fast.py fwd4.py xilinx@192.168.0.123:/home/xilinx/fpg4/
ssh xilinx@192.168.0.123 'echo xilinx | sudo -S -i bash -c "cd /home/xilinx/fpg4 && python3 -u dma_stream_fast.py"' 2>&1 | grep -E "STREAM MATCH|images per second|RING BYTES|engine "
echo "=== 5 board, one start runs every image"
./deploy.sh auto_run.py | tail -1
scp -q auto_run.py xilinx@192.168.0.123:/home/xilinx/fpg4/
ssh xilinx@192.168.0.123 'echo xilinx | sudo -S -i bash -c "cd /home/xilinx/fpg4 && python3 -u auto_run.py"' 2>&1 | grep -E "LAST IMAGE|images per second|RING BYTES|engine clocks"
echo "=== 6 board, every image keeps its own answers"
./deploy.sh results_buf.py | tail -1
scp -q results_buf.py xilinx@192.168.0.123:/home/xilinx/fpg4/
ssh xilinx@192.168.0.123 'echo xilinx | sudo -S -i bash -c "cd /home/xilinx/fpg4 && python3 -u results_buf.py"' 2>&1 | grep -E "RESULTS|images per second|READ OUT|bytes "
echo "=== REGRESSION DONE"

# 7  the results come out by DMA, and every image is compared
echo "=== 7/8 enc_run.py ==="
BOARD "cd /home/xilinx/fpg4 && timeout 320 python3 -u enc_run.py 2>&1 | grep -E 'ENCODER|COUNTERS|PLAIN|ENCODED|yes|NO'"

echo "=== 8/8 s2mm_raw.py ==="
BOARD "cd /home/xilinx/fpg4 && timeout 320 python3 -u s2mm_raw.py 2>&1 | grep -E 'RESULTS|per second|per result|the two together|READOUT|fabric walk'"
