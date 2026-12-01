# probe_tick.py
#
# Two free running counters, one on each side of the module boundary, packed into one word: low half is `fwd_top`,
# high half is `fwd_engine`. If only one half moves, the engine netlist is older than its source.
import time
from pynq import Overlay

ol = Overlay("fwd.bit", download=True)
ip = ol.fwdtop
a = ip.read(0x78); time.sleep(0.05); b = ip.read(0x78)
print("TICK_A 0x%08x  TICK_B 0x%08x  TOP_TOP %d  ENG_TOP %d" % (a, b, a & 0xFFFF, a >> 16))
print("MOVED_TOP %d  MOVED_ENG %d" % (int((a & 0xFFFF) != (b & 0xFFFF)), int((a >> 16) != (b >> 16))))
