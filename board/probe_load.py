# probe_load.py
#
# The load path names its own failure. 0x48 is the words the bridge packed, 0x4C the register strobes, 0x50 the bytes
# the stream handed over. Read them before and after each of the two load paths.
import numpy as np
import run_case as rc
from pynq import Overlay, allocate

WORDS, PULSES, BYTES = 0x48, 0x4C, 0x50

case, want = rc.read_case("vec/vec_fwd.txt")
store = rc.read_store("vec/vec_fwd_store.txt")
print("STORE_BYTES", len(store), "BLOCKS", len(store) // 17)


def show(tag, ip):
    print("%-22s words %3d  pulses %3d  bytes %3d  status 0x%08x"
          % (tag, ip.read(WORDS), ip.read(PULSES), ip.read(BYTES), ip.status))


ol = Overlay("fwd.bit", download=True)
ip = ol.fwdtop
ip.write(ip.CTRL, ip.CTRL_CLEAR); ip.write(ip.CTRL, 0)
show("after clear", ip)

buf = allocate(shape=(len(store),), dtype=np.uint8)
buf[:] = np.frombuffer(store, dtype=np.uint8)
buf.flush()
ol.dma.sendchannel.transfer(buf)
ol.dma.sendchannel.wait()
show("after dma", ip)

ip.write(ip.CTRL, ip.CTRL_CLEAR); ip.write(ip.CTRL, 0)
show("after second clear", ip)
for b in store:
    ip.write(ip.ST_DATA, b)
show("after register bytes", ip)
