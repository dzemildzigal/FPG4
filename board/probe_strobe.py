# probe_strobe.py
#
# Does a write to ST_DATA land in its register, and does the strobe fire? Register 0x28 is readable, so a write of 0x5A
# must read back 0x5A. The strobe counter at 0x4C must move with it.
import fwd4
from pynq import Overlay

ol = Overlay("fwd.bit", download=True)
ip = ol.fwdtop
ip.write(ip.CTRL, ip.CTRL_CLEAR); ip.write(ip.CTRL, 0)

ip.write(0x28, 0x5A)
print("READ_28 0x%08x" % ip.read(0x28))
print("PULSES %d BYTES %d WORDS %d" % (ip.read(0x4C), ip.read(0x50), ip.read(0x48)))

for i in range(40):
    ip.write(0x28, i)
print("AFTER_40_PULSES %d BYTES %d WORDS %d" % (ip.read(0x4C), ip.read(0x50), ip.read(0x48)))

# and the same through ST_ADDR, which has no strobe, as a control
print("READ_24 0x%08x" % ip.read(0x24))
