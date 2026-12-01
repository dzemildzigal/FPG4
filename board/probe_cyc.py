# probe_cyc.py
#
# A long run, so busy can be observed. Thirty two rows of sixteen outputs is thirty two times the single image.
import time
import fwd4
from pynq import Overlay

ol = Overlay("fwd.bit", download=True)
ip = ol.fwdtop
ip.clear()
ip.write(ip.D_KB, 49); ip.write(ip.D_N, 16); ip.write(ip.D_M, 32)
ip.write(ip.D_AC_BASE, 0); ip.write(ip.D_WC_BASE, 49); ip.write(ip.D_P_EXP, 40)
print("HIGH READS  0x80 %d  0xA4 %d  0xA8 %d  0x5C %d" % (ip.read(0x80), ip.read(0xA4), ip.read(0xA8), ip.read(0x5C)))
ip.write(0x80, 7)
print("0x80 AFTER WRITE 7 -> %d" % ip.read(0x80))
ip.write(ip.CTRL, 1)
for i in range(6):
    print("  %d STATUS 0x%08x  0xA8 %d  0x44 PHASE %d" % (i, ip.status, ip.read(0xA8), ip.read(0x44)))
print("AFTER STATUS 0x%08x  0xA8 %d  0x74 0x%08x" % (ip.status, ip.read(0xA8), ip.read(0x74)))
