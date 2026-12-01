# probe_decode.py
#
# Three questions in one run. Does a read above 0x3F work at all (the phase at 0x44)? Do two neighbouring registers read
# back at their own addresses (0x24 against 0x28)? And does the write counter at 0x54 move?
import time
import fwd4
from pynq import Overlay

ol = Overlay("fwd.bit", download=True)
ip = ol.fwdtop

ip.write(0x24, 0x77)
ip.write(0x28, 0x11)
print("READ_24 0x%08x  READ_28 0x%08x" % (ip.read(0x24), ip.read(0x28)))
print("PHASE_A %d  DW %d  AWLAST 0x%02x" % (ip.read(0x44), ip.read(0x54), ip.read(0x58)))

# run a case so the phase has something to do, then read it again
ip.write(ip.D_KB, 2); ip.write(ip.D_N, 8); ip.write(ip.D_M, 3)
ip.write(ip.D_AC_BASE, 0); ip.write(ip.D_WC_BASE, 6); ip.write(ip.D_P_EXP, 40)
ip.write(ip.CTRL, ip.CTRL_START); ip.write(ip.CTRL, 0)
time.sleep(0.05)
print("PHASE_B %d  STATUS 0x%08x" % (ip.read(0x44), ip.status))
print("DW_FINAL %d  AWLAST_FINAL 0x%02x  PULSES %d" % (ip.read(0x54), ip.read(0x58), ip.read(0x4C)))
