# probe_steps.py
#
# WHERE THE TWO HUNDRED AND TWENTY FOUR CLOCKS OF ONE IMAGE GO.
#
# The walk reads forty nine weight blocks and steps over the output elements four at a time, because the engine has four
# lanes. So the step count should be ceil(N / 4) per block, and everything else is pipeline overhead.
#
# THE PREDICTION, WRITTEN BEFORE THE RUN:
#   D_N  4  ->   49 steps + 28 overhead =   77 clocks per image,  9,856 clocks for 128 images
#   D_N  8  ->   98 steps + 28 overhead =  126 clocks per image, 16,128 clocks
#   D_N 16  ->  196 steps + 28 overhead =  224 clocks per image, 28,672 clocks, which is the measured 224.0
# FALSIFIER: if D_N 8 also reports 224, then the step count is not what sets the time and the model is wrong.
#
# THE ANSWERS ARE NOT CHECKED HERE AND MUST NOT BE. With D_N below sixteen the engine computes fewer outputs than the
# model expects, so the comparison would fail for a reason that has nothing to do with the measurement. The only number
# read from this run is BUSY_CYCLES at 0xA8.
import mmap
import os
import struct
import time
import sys

import numpy as np

from pynq import Overlay, allocate, Clocks

KB, P_EXP = 49, 40
IMAGES = 128
WIN_BASE, WIN_BLK, WIN_N = 784, KB, 25
D_IMG_N, D_ACC_WORDS = 0xBC, 0xC0
DEPTH = 2048
if WIN_BASE + WIN_N * WIN_BLK > DEPTH:
    raise SystemExit("WIN_N %d does not fit the tile memory" % WIN_N)

fd = os.open("/dev/mem", os.O_RDWR | os.O_SYNC)
pg = mmap.mmap(fd, 4096, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE, offset=0x43C00000)
rd = lambda off: struct.unpack_from("<I", pg, off)[0]
wr = lambda off, v: struct.pack_into("<I", pg, off, v)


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

ol = Overlay("fwd.bit", download=True)
Clocks.fclk0_mhz = 100.0
print("FCLK0 %.2f MHz" % Clocks.fclk0_mhz)

wr(0x04, 2)
wr(0x04, 0)
wr(0xB4, 0)
sb = allocate(shape=(len(store),), dtype=np.uint8)
sb[:] = np.frombuffer(store, np.uint8)
sb.flush()
ol.dma.sendchannel.transfer(sb)
ol.dma.sendchannel.wait()
sb.freebuffer()
print("STORE bytes %d want %d %s" % (rd(0x50), len(store), "MATCH" if rd(0x50) == len(store) else "MISMATCH"))

ab = allocate(shape=(len(acts),), dtype=np.uint8)
ab[:] = np.frombuffer(acts, np.uint8)
ab.flush()

print("\n D_N  predicted  measured  per image  steps  overhead  seconds")
print("                 clocks")
for n_out in (4, 8, 16):
    steps = KB * ((n_out + 3) // 4)
    pred = steps + 28
    wr(0xAC, WIN_BASE)
    wr(0xB0, WIN_BLK)
    wr(0xB4, WIN_N)
    wr(0x0C, KB)
    wr(0x10, n_out)
    wr(0x14, 1)
    wr(0x1C, 0)
    wr(0x20, P_EXP)
    wr(D_IMG_N, IMAGES)
    wr(D_ACC_WORDS, 4)
    wr(0x04, 2)
    wr(0x04, 0)
    wr(0x18, WIN_BASE)
    ol.dma.sendchannel.transfer(ab)
    t = time.time()
    while ((rd(0xB8) >> 8) & 0x1F) == 0:
        if time.time() - t > 5.0:
            raise RuntimeError("the ring never gave a first window")
    t0 = time.time()
    wr(0x04, 1)
    while not (rd(0x08) & 0x2):
        if time.time() - t0 > 20.0:
            raise RuntimeError("no done, status %08x" % rd(0x08))
    dt = time.time() - t0
    c = rd(0xA8)
    print(" %3d  %9d  %8d  %9.1f  %5d  %8d  %.4f"
          % (n_out, pred, c, c / IMAGES, steps, c - steps, dt))
    ol.dma.sendchannel.wait()

print("\nTHE MODEL IS: clocks = 49 * ceil(D_N / 4) + overhead. If the measured column follows the predicted column, the")
print("walk is the cost and the only levers are lanes and steps. Read the overhead column as measured minus steps.")
