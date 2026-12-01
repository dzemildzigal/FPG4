# probe_new.py
#
# Which side of the module boundary is stale? `0x5C` is a register inside `axil_regs`, and `0x74` is a counter inside
# `fwd_engine`. Writing 0x5C and reading it back proves the register file is the new one.
from pynq import Overlay

ol = Overlay("fwd.bit", download=True)
ip = ol.fwdtop
ip.write(0x5C, 0x2A)
print("READ_5C 0x%02x  (0x2a means axil_regs is current)" % ip.read(0x5C))
print("READ_60 0x%08x  READ_74 %d" % (ip.read(0x60), ip.read(0x74)))
print("READ_00 0x%08x  READ_2C %d" % (ip.read(0x00), ip.read(0x2C)))
