# probe_acc.py
#
# 0x74 packs four bytes: highest accumulator write address, accumulator write count, lane valid count, spare.
import time
import numpy as np
import fwd4
from pynq import Overlay, allocate

head = [int(x) for x in open("vec/vec_fwd.txt").readline().split()]
blocks = []
for line in open("vec/vec_fwd_store.txt"):
    v = [int(x) for x in line.split()]
    if len(v) >= 18:
        blocks.append((v[1], v[2:18]))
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
ip.write(ip.D_AC_BASE, head[4]); ip.write(ip.D_WC_BASE, head[5]); ip.write(ip.D_P_EXP, head[6])
ip.start()
t0 = time.time()
while not ip.done and time.time() - t0 < 5:
    time.sleep(0.005)
time.sleep(0.02)
s = ip.read(0x74)
print("MAX_ADDR %d  ACC_WRITES %d  LANE_VALIDS %d  FIRES8 %d" % (s >> 24, (s >> 16) & 0xFF, (s >> 8) & 0xFF, ip.read(0x2C)))
for w in range(6):
    ip.write(ip.OUT_SEL, w)
    time.sleep(0.002)
    print("WORD %d %s" % (w, [ip.read(ip.OUT[k]) for k in range(4)]))
