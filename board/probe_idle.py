"""WHERE THE SEVEN AND A HALF MICROSECONDS GO. One run of a hundred and twenty eight images, then four counters:
   busy, waited for a window, idle, and idle with nothing pending. Nothing here guesses."""
import sys, struct, time
from pynq import Overlay, allocate, MMIO
import numpy as np

NIMG = 128
KB, BLK, M = 49, 49, 1
AW = 11
DEPTH = 2048
WIN_BASE, WIN_BLK, WIN_N = 784, KB, 24
AC_BASE = WIN_BASE + WIN_N * WIN_BLK
ACC_WORDS = 8
ADDR = 0x43C00000

ov = Overlay("/home/xilinx/fpg4/fwd.bit", download=True)
dma = ov.dma
ip = MMIO(ADDR, 0x1000)
REG = ip.array


def rd(a):
    return int(REG[a >> 2])


def wr(a, v):
    REG[a >> 2] = int(v)


wb, rb = allocate(56 * 1024), allocate(56 * 1024)
wr(0x04, 2)
wr(0x1C, 0)
wr(0x18, WIN_BASE)
wr(0x0C, KB)
wr(0x10, 16)
wr(0x14, M)
wr(0x20, 40)
wr(0xAC, WIN_BASE)
wr(0xB0, WIN_BLK)
wr(0xB4, WIN_N)
wr(0xBC, NIMG)
wr(0xC0, ACC_WORDS)

store = b"".join(struct.pack("<I", w) for w in (lambda f: [int(x, 16) for x in open(f).read().split()])( "/home/xilinx/fpg4/stream_store.txt"))
act = open("/home/xilinx/fpg4/stream_act.bin", "rb").read()
# THE STORE GOES IN THROUGH THE DMA, ONE TRANSFER, AND THE RING IS OFF WHILE IT DOES.
wr(0xB4, 0)
sb = allocate(shape=(len(store),), dtype=np.uint8)
sb[:] = np.frombuffer(store, np.uint8)
sb.flush()
dma.sendchannel.transfer(sb)
dma.sendchannel.wait()
sb.freebuffer()
wr(0x04, 2)
time.sleep(0.05)
wr(0x04, 1)
t0 = time.time()
while not (rd(0x08) & 0x2):
    pass
t1 = time.time()
busy, wait, idle, noreq = rd(0xA8), rd(0xC4), rd(0xC8), rd(0xCC)
print("wall        %8.2f us per image  (%d clocks at 100 MHz)" % ((t1 - t0) * 1e6 / NIMG, (t1 - t0) * 1e8 / NIMG))
for name, v in (("busy", busy), ("waited", wait), ("idle", idle), ("idle nothing pending", noreq)):
    print("%-20s %9d clocks, %6.2f us per image, %5.1f%%" % (name, v, v / NIMG / 100.0, 100.0 * v / ((t1 - t0) * 1e8)))
print("busy + idle = %d clocks, counted wall = %d clocks" % (busy + idle, (t1 - t0) * 1e8))
