# probe_phase.py
#
# Where the sequencer stops, with the store loaded the only way that cannot drop bytes: through the stream, where
# `s_axis_tready` holds the transfer off. A byte written through ST_DATA while the bridge is busy is lost, so this
# probe and every future load use the DMA.
import time
import numpy as np
import run_case as rc
from pynq import Overlay, allocate

PHASE = 0x44

case, want = rc.read_case("vec/vec_fwd.txt")
store = rc.read_store("vec/vec_fwd_store.txt")

ol = Overlay("fwd.bit", download=True)
ip = ol.fwdtop
print("ID 0x%08x" % ip.identifier)
print("OUT3_PROBE 0x%08x" % ip.read(0x40))

ip.write(ip.CTRL, ip.CTRL_CLEAR); ip.write(ip.CTRL, 0)
for off, val in ((ip.D_KB, case["blocks"]), (ip.D_N, case["n"]), (ip.D_M, case["m"]),
                 (ip.D_AC_BASE, case["ac_base"]), (ip.D_WC_BASE, case["wc_base"]),
                 (ip.D_P_EXP, case["point"])):
    ip.write(off, val)

buf = allocate(shape=(len(store),), dtype=np.uint8)
buf[:] = np.frombuffer(store, dtype=np.uint8)
buf.flush()
ol.dma.sendchannel.transfer(buf)
ol.dma.sendchannel.wait()
print("LOAD_DONE bytes", len(store))

ip.write(ip.CTRL, ip.CTRL_START); ip.write(ip.CTRL, 0)
for i in range(14):
    print("T%02d STATUS 0x%08x PHASE %d FIRES %d" % (i, ip.status, ip.read(PHASE), ip.read(ip.FIRES)))
    if ip.status & 0x2:
        print("DONE_AT", i)
        break
    time.sleep(0.02)
