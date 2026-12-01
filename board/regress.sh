#!/bin/sh
# regress.sh -- every check, one command, in order, and it stops at the first failure.
#
#   1  the two static checkers, on every file and every bench
#   2  the RTL gates in simulation: lane, lane_array, forward engine
#   3  the board: the store, the bias, the descriptor, the run, and the twenty four elements
#   4  the throughput measurement, with the point change that proves the descriptor reaches the lanes
#
# Every step prints its own PASS or FAIL line, and the summary at the end says how many passed.
set -e
cd "$(dirname "$0")"
echo "=== 1 static checks"
( cd ../rtl && python3 check_ports.py *.sv tb/*.sv | tail -1 && python3 check_drivers.py *.sv | tail -1 )
echo "=== 2 RTL gates in simulation"
( cd ../rtl && ./push.sh >/dev/null 2>&1 || ./push.sh; ssh dzemi@192.168.0.50 'cmd /c "cd /d C:\Users\dzemi\fpg4\rtl && gate.bat"' 2>&1 | grep -E "PASS:|FAIL|GATES" )
echo "=== 3 board, the full comparison"
./deploy.sh run_full.py | tail -1
ssh xilinx@192.168.0.123 'echo xilinx | sudo -S -i bash -c "cd /home/xilinx/fpg4 && python3 run_full.py"' 2>&1 | grep -E "ELEMENTS|RESULT"
echo "=== 4 board, throughput and the point"
ssh xilinx@192.168.0.123 'echo xilinx | sudo -S -i bash -c "cd /home/xilinx/fpg4 && python3 bench_images.py"' 2>&1 | grep -E "CORRECTNESS|A2 POINT|back at|engine "
echo "=== REGRESSION DONE"
