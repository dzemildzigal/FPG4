# results_buf.py
#
# EVERY IMAGE RUNS FROM ONE START AND EVERY IMAGE KEEPS ITS ANSWERS.
#
# The engine runs 128 images from a single start and writes each image's accumulators at its own place in the store, so
# nothing is overwritten. After the single poll the processing system reads all 512 words and checks all 128 images
# against their own model line.
#
# Three numbers, and they are three different costs:
#   1  how many of the 128 images match their own model answer
#   2  the time the machine takes to PROCESS all 128 images, one write and one poll, nothing in the loop
#   3  the time to READ the 2,048 results out over AXI-Lite afterwards, which is a separate cost and it is the board's
import mmap
import os
import struct
import time
import sys

import numpy as np

import fwd4
from pynq import Overlay, allocate, Clocks

KB, N, P_EXP = 49, 16, 40
IMAGES = 128
WIN_BASE, WIN_BLK, WIN_N = 784, KB, int(sys.argv[1]) if len(sys.argv) > 1 else 4
ACC_WORDS = 4                     # one image is sixteen outputs, four per word
D_IMG_N, D_ACC_WORDS = 0xBC, 0xC0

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
wants = [[int(x) for x in line.split()] for line in open("stream_want.txt") if line.strip()]

ol = Overlay("fwd.bit", download=True)
Clocks.fclk0_mhz = 100.0
print("FCLK0 %.2f MHz" % Clocks.fclk0_mhz)
ip = ol.fwdtop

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

wr(0xAC, WIN_BASE)
wr(0xB0, WIN_BLK)
wr(0xB4, WIN_N)
wr(0x0C, KB)
wr(0x10, N)
wr(0x14, 1)
wr(0x1C, 0)
wr(0x20, P_EXP)
wr(D_IMG_N, IMAGES)
wr(D_ACC_WORDS, ACC_WORDS)
wr(0x04, 2)
wr(0x04, 0)
wr(0x18, WIN_BASE)

ab = allocate(shape=(len(acts),), dtype=np.uint8)
ab[:] = np.frombuffer(acts, np.uint8)
ab.flush()
ol.dma.sendchannel.transfer(ab)
t = time.time()
while ((rd(0xB8) >> 8) & 0x1F) == 0:
    if time.time() - t > 5.0:
        raise RuntimeError("the ring never gave a first window")

# ONE WRITE AND ONE POLL FOR THE WHOLE FILE
t0 = time.time()
wr(0x04, 1)
polls = 0
while not (rd(0x08) & 0x2):
    polls += 1
    if time.time() - t0 > 20.0:
        raise RuntimeError("no done after %.3f s, status %08x" % (time.time() - t0, rd(0x08)))
run_time = time.time() - t0
seen, lastrun, doneat = rd(0xD0), rd(0xD4), rd(0xD8)   # READ THEM HERE, BEFORE THE SLOW READ OUT
cycles = rd(0xA8)
nbytes = rd(0x50)

# THE READ OUT, AND IT IS A SEPARATE COST
t1 = time.time()
res = []
for w in range(IMAGES * ACC_WORDS):
    wr(0x30, w)
    for k in range(4):
        v = rd(0x34 + 4 * k)
        res.append(v - (1 << 32) if v & 0x80000000 else v)
read_time = time.time() - t1

ok, bad = 0, []
for i in range(IMAGES):
    got = res[i * N:(i + 1) * N]
    if got == wants[i]:
        ok += 1
    else:
        bad.append(i)

print("\n1 RESULTS %d of %d images match their own model answer" % (ok, IMAGES))
for i in bad[:3]:
    print("   image %d got  %s" % (i, res[i * N:(i + 1) * N]))
    print("   image %d want %s" % (i, wants[i]))
print("\n2 PROCESSING %.4f s for %d images, one start, %d polls" % (run_time, IMAGES, polls))
print("   %.0f images per second, %.2f us per image" % (IMAGES / run_time, run_time / IMAGES * 1e6))
print("   engine %d clocks, %.1f per image" % (cycles, cycles / IMAGES))
print("   bytes %d want %d %s" % (nbytes, IMAGES * KB * 17, "MATCH" if nbytes == IMAGES * KB * 17 else "MISMATCH"))
waited, idle, noreq = rd(0xC4), rd(0xC8), rd(0xCC)
wall_clocks = run_time * 100e6
print("   engine waited %d clocks for the stream, %.2f us per image, %.0f per cent of the wall time"
      % (waited, waited / IMAGES / 100.0, 100.0 * waited / wall_clocks))
print("   idle between runs %d clocks, %.2f us per image, and %d of those with nothing pending"
      % (idle, idle / IMAGES / 100.0, noreq))
print("   ACCOUNTING busy %d + idle %d = %d clocks against %d counted at the wall, %.1f per cent"
      % (cycles, idle, cycles + idle, wall_clocks, 100.0 * (cycles + idle) / wall_clocks))
print("   CLOCKS seen %d, last run at %d, done rose at %d" % (seen, lastrun, doneat))
print("   done rose %d clocks after the last run, and the processing system read it %d clocks later"
      % (doneat - lastrun, seen - doneat))
start_lat = (lastrun - cycles) - (seen - wall_clocks)
print("   ACCOUNTING of %d wall clocks: %d engine working (%.1f per cent), %d from the start write to the"
      % (wall_clocks, cycles, 100.0 * cycles / wall_clocks, start_lat))
print("   first busy clock, and %d for the poll to see `done`" % (seen - doneat))
print("   MEASURED FABRIC RATE %.2f MHz, so one clock is %.1f ns" % (Clocks.fclk0_mhz, 1000.0 / Clocks.fclk0_mhz))
print("\n3 READ OUT %.4f s for %d results" % (read_time, IMAGES * N))
print("   %.2f us per result, which is the AXI-Lite cost and not the fabric")
print("   the two together: %.4f s for %d images, %.0f images per second"
      % (run_time + read_time, IMAGES, IMAGES / (run_time + read_time)))
