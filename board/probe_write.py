# probe_write.py
#
# What the write decode actually sees. 0x54 counts completed writes, 0x58 holds the last address it decoded, 0x4C counts
# store strobes, 0x48 counts store words. After one write to 0x28 the first two must move, the third must move, and the
# fourth must stay put.
import fwd4
from pynq import Overlay

ol = Overlay("fwd.bit", download=True)
ip = ol.fwdtop

def show(tag):
    print("%-18s dw %3d aw_last 0x%02x pulses %3d words %3d status 0x%08x"
          % (tag, ip.read(0x54), ip.read(0x58), ip.read(0x4C), ip.read(0x48), ip.status))

ip.write(0x28, 0x5A)
show("after one write")
print("READ_28 0x%08x" % ip.read(0x28))

for i in range(40):
    ip.write(0x28, i)
show("after 40 writes")
