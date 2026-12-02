# probe_y.py <images>
#
# One image count per run, no DMA wait and no DMA stop, because a backpressured transfer never finishes and PYNQ's stop
# waits for it to finish. Everything that can stall is printed before it is called.
import mmap
import os
import struct
import sys
import time

import numpy as np

import fwd4
from pynq import Overlay, allocate

KB, N, P_EXP = 49, 16, 40
WIN_BASE, WIN_BLK, WIN_N = 784, KB, 24
D_IMG_N = 0xBC
NIMG = int(sys.argv[1]) if len(sys.argv) > 1 else 1


def load_store(path):
    out = bytearray()
    for line in open(path):
        v = [int(x) for x in line.split()]
        if len(v) >= 18:
            out += bytes(v[2:18])
            out.append(v[1])
    return bytes(out)


store = load_store("stream_store.txt")
acts = open("stream_act.bin", "rb").read()
wants = [[int(x) for x in line.split()] for line in open("stream_want.txt") if line.strip()]

ol = Overlay("fwd.bit", download=True)
fd = os.open("/dev/mem", os.O_RDWR | os.O_SYNC)
pg = mmap.mmap(fd, 4096, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE, offset=0x43C00000)
rd = lambda off: struct.unpack_from("<I", pg, off)[0]
wr = lambda off, v: struct.pack_into("<I", pg, off, v)

print("images %d: status before anything %08x" % (NIMG, rd(0x08)))
wr(0x04, 2)
wr(0x04, 0)
wr(0xB4, 0)
sb = allocate(shape=(len(store),), dtype=np.uint8)
sb[:] = np.frombuffer(store, np.uint8)
sb.flush()
ol.dma.sendchannel.transfer(sb)
ol.dma.sendchannel.wait()
sb.freebuffer()
print("store bytes %d, status %08x" % (rd(0x50), rd(0x08)))

wr(0xAC, WIN_BASE)
wr(0xB0, WIN_BLK)
wr(0xB4, WIN_N)
wr(0x0C, KB)
wr(0x10, N)
wr(0x14, 1)
wr(0x1C, 0)
wr(0x20, P_EXP)
wr(D_IMG_N, NIMG)
wr(0x04, 2)
wr(0x04, 0)
wr(0x18, WIN_BASE)
print("armed, status %08x state %08x img_n %d" % (rd(0x08), rd(0xB8), rd(D_IMG_N)))

ab = allocate(shape=(len(acts),), dtype=np.uint8)
ab[:] = np.frombuffer(acts, np.uint8)
ab.flush()
ol.dma.sendchannel.transfer(ab)
t = time.time()
while ((rd(0xB8) >> 8) & 0x1F) == 0:
    if time.time() - t > 5.0:
        raise SystemExit("no first window")
print("first window ready, status %08x state %08x" % (rd(0x08), rd(0xB8)))

cyc0 = rd(0xA8)
t0 = time.time()
wr(0x04, 1)
print("start written, status %08x" % rd(0x08))
i = 0
while not (rd(0x08) & 0x2):
    i += 1
    if i % 50 == 0:
        print("  poll %5d status %08x cycles %d state %08x" % (i, rd(0x08), rd(0xA8), rd(0xB8)))
    if time.time() - t0 > 10.0:
        print("NO DONE after 10 s, status %08x cycles %d" % (rd(0x08), rd(0xA8)))
        raise SystemExit("no done")
elapsed = time.time() - t0
print("done after %d polls, %.3f ms, cycles %d (%.1f per image)"
      % (i, elapsed * 1000, rd(0xA8) - cyc0, (rd(0xA8) - cyc0) / NIMG))

out = []
for w in range((N + 3) // 4):
    wr(0x30, w)
    for k in range(4):
        v = rd(0x34 + 4 * k)
        out.append(v - (1 << 32) if v & 0x80000000 else v)
got = out[:N]
want = wants[NIMG - 1]
same = sum(1 for a, b in zip(got, want) if a == b)
print("RESULT %d of %d match image %d" % (same, N, NIMG - 1))
print("   got  %s" % (got,))
print("   want %s" % (want,))
print("bytes %d, cycles %d" % (rd(0x50), rd(0xA8) - cyc0))
