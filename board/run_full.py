# run_full.py
#
# The whole case on silicon: the store, the bias, the descriptor, the run, then all twenty four elements against the
# vector file. This is the comparison the simulator makes, with nothing left out.
import time
import numpy as np
import fwd4
from pynq import Overlay, allocate, Clocks

BIAS_ADDR, BIAS_GO = 0x80, 0xA4

rows = [[int(x) for x in l.split()] for l in open("vec/vec_fwd.txt") if l.strip()]
head = rows[0]
groups = (head[2] + 3) // 4
bias = rows[1:1 + head[0] * groups]
elems = [r for r in rows[1 + head[0] * groups:] if len(r) == 3]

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
Clocks.fclk0_mhz = 100.0   # THE FSBL LEAVES FCLK0 AT 62.5 MHz, measured with a free clock counter
ip = ol.fwdtop
ip.clear()

# the bias, one word of four accumulators at a time, low half then high half, then the strobe
for g, row in enumerate(bias):
    ip.write(BIAS_ADDR, g)
    for k, v in enumerate(row):
        u = v & ((1 << 48) - 1)
        ip.write(0x84 + 8 * k, u & 0xFFFFFFFF)
        ip.write(0x88 + 8 * k, (u >> 32) & 0xFFFF)
    ip.write(BIAS_GO, 1)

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

ok = 0
for m, n, want in elems:
    ip.write(ip.OUT_SEL, (m * head[2] + n) // 4)
    time.sleep(0.001)
    got = ip.read(ip.OUT[(m * head[2] + n) % 4])
    if got & 0x80000000:
        got -= 1 << 32
    ok += (got == want)
    if got != want:
        print("FAIL m %d n %d got %d want %d" % (m, n, got, want))
print("ELEMENTS %d MATCH %d" % (len(elems), ok))
print("RESULT %s" % ("MATCH" if ok == len(elems) else "MISMATCH"))
