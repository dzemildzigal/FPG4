# probe_run.py
#
# One case, then the counters. `0x78` packs four bytes: clear pulses, start pulses, the engine tick and the top tick.
# Twelve start pulses means twelve cases were asked for. One start pulse with many fires means the sequencer restart.
import time
import numpy as np
import fwd4
from pynq import Overlay, allocate


def read_case(path):
    rows = [list(map(int, l.split())) for l in open(path) if l.strip()]
    return rows[0], rows[1:]


def read_store(path):
    out = []
    for line in open(path):
        v = list(map(int, line.split()))
        if len(v) >= 18:
            out.append((v[1], v[2:18]))
    return out


head, elems = read_case("vec/vec_fwd.txt")
blocks = read_store("vec/vec_fwd_store.txt")
store = bytearray()
for scale, payloads in blocks:
    store += bytes(payloads)
    store.append(scale)

ol = Overlay("fwd.bit", download=True)
ip = ol.fwdtop
ip.clear()
buf = allocate(shape=(len(store),), dtype=np.uint8)
buf[:] = np.frombuffer(bytes(store), dtype=np.uint8)
buf.flush()
ol.dma.sendchannel.transfer(buf)
ol.dma.sendchannel.wait()

ip.write(ip.D_KB, head[3]); ip.write(ip.D_N, head[2]); ip.write(ip.D_M, head[0])
ip.write(ip.D_AC_BASE, head[4]); ip.write(ip.D_WC_BASE, head[5])
ip.write(ip.D_P_EXP, head[6])
ip.start()
t0 = time.time()
while not ip.done:
    if time.time() - t0 > 5:
        print("TIMEOUT")
        break
w = ip.read(0x78)
print("CLR_PULSES %d  START_PULSES %d  TICK_ENG %d  TICK_TOP %d" % (w >> 24, (w >> 16) & 0xFF, (w >> 8) & 0xFF, w & 0xFF))
print("FIRES8 %d  FIRES32 %d  STATUS 0x%08x" % (ip.read(0x2C), ip.read(0x74), ip.status))
ok = 0
for i, row in enumerate(elems):
    m, n, want = row[0], row[1], row[2]
    ip.write(ip.OUT_SEL, i // 4)
    time.sleep(0.001)
    got = ip.read(ip.OUT[i % 4])
    if got & 0x80000000:
        got -= 1 << 32
    ok += (got == want)
    if i < 6:
        print("ELEMENT %2d m %d n %d got %8d want %8d" % (i, m, n, got, want))
print("MATCH %d of %d" % (ok, len(elems)))
