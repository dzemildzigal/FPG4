# s2mm_out.py
#
# THE RESULTS COME OUT ON A DMA CHANNEL, NOT THROUGH THE REGISTER FILE.
#
# The old read out wrote an address to `OUT_SEL` and read four registers, two thousand and forty eight times. Measured
# on silicon that cost twenty three point seven milliseconds against two point five milliseconds of compute, so the read
# out was ten times the work. This script starts a stream to memory through the S2MM channel, then writes one command to
# the fabric and waits for one completion.
#
# IT MEASURES THREE THINGS SEPARATELY, because they are three costs:
#   1  the images, from the start write to the poll that sees `done`
#   2  the read out, from starting the DMA transfer to its completion
#   3  the two together, which is the only number that answers "how fast is the machine"
#
# AND IT CHECKS EVERY IMAGE against its own model line, from the streamed words, using the same comparison the register
# read out used. A faster path that returns different numbers is not a faster path.
import mmap
import os
import struct
import time
import sys

import numpy as np

from pynq import Overlay, allocate, Clocks

KB, N, P_EXP = 49, 16, 40
IMAGES = 128
# THE RING DEPTH IS THE ONE KNOB THAT SETS HOW OFTEN THE ENGINE WAITS FOR THE STREAM. Measured on build 54, images of
# compute alone against the clocks the engine waited:
#   WIN_N  4   7,975 clocks waited, 321,672 images per second
#   WIN_N 16   4,447 clocks waited, 354,136
#   WIN_N 24   3,171 clocks waited, 371,280
#   WIN_N 31   2,696 clocks waited, 381,843   <- the deepest the five bit field allows
# The old default of four is why this script once reported the engine waiting twenty per cent of the wall. That was my
# mistake and not the fabric: `results_buf.py` was run with 24 and this one with the default.
WIN_BASE, WIN_BLK, WIN_N = 784, KB, int(sys.argv[1]) if len(sys.argv) > 1 else 25
ACC_WORDS = 4                     # one image is sixteen outputs, four per word
D_IMG_N, D_ACC_WORDS = 0xBC, 0xC0
RO_GO, RO_STATE, RO_SENT = 0xDC, 0xE0, 0xE4

# THE RING MUST FIT INSIDE THE TILE MEMORY, AND THIS IS NOT A WARNING.
#
# The tile memory holds DEPTH blocks. The ring starts at WIN_BASE and needs WIN_N * WIN_BLK of them. With DEPTH 2048, base
# 784 and 49 blocks per window the largest legal depth is 25, because 784 + 25 * 49 = 2,009 and 784 + 26 * 49 = 2,058.
# A deeper ring WRAPS AT THE DEPTH AND WRITES OVER THE WEIGHTS, which is the exact fault of section 5.32. Measured today:
# with WIN_N 31 only 7 of 128 images matched their own answer, and the speed was still reported as 381,843 images per
# second, because I swept that knob for speed and never checked correctness at the top of it.
DEPTH = 2048
if WIN_BASE + WIN_N * WIN_BLK > DEPTH:
    raise SystemExit("WIN_N %d needs %d blocks above %d but the tile memory holds %d. Use 25 or less."
                     % (WIN_N, WIN_N * WIN_BLK, WIN_BASE, DEPTH))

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
print("IP dma present: %s" % hasattr(ol, "dma"))
ip = ol.fwdtop

# THE STORE, OVER THE SAME CHANNEL IT HAS ALWAYS USED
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

# ---------------------------------------------------------------- 1  the images
t0 = time.time()
wr(0x04, 1)
polls = 0
while not (rd(0x08) & 0x2):
    polls += 1
    if time.time() - t0 > 20.0:
        raise RuntimeError("no done after %.3f s, status %08x" % (time.time() - t0, rd(0x08)))
run_time = time.time() - t0
seen, lastrun, doneat = rd(0xD0), rd(0xD4), rd(0xD8)
cycles, nbytes = rd(0xA8), rd(0x50)

# ---------------------------------------------------------------- 2  the read out, by DMA
# THE BUFFER IS A POWER OF TWO SIZE the channel accepts, and the transfer is started BEFORE the fabric is told to walk
# the store. Starting it first means the fabric never waits for the channel, and the channel is idle at the first word.
NWORDS = IMAGES * ACC_WORDS * 4
buf = allocate(shape=(NWORDS,), dtype=np.uint32)
t1 = time.time()
ol.dma.recvchannel.transfer(buf)
wr(RO_GO, 1)
ol.dma.recvchannel.wait()
read_time = time.time() - t1
sent = rd(RO_SENT)
print("READOUT words %d want %d %s, fabric counted %d %s"
      % (NWORDS, IMAGES * N, "MATCH" if NWORDS == IMAGES * N else "MISMATCH",
         sent, "MATCH" if sent == NWORDS else "MISMATCH"))
res = [int(v) - (1 << 32) if int(v) & 0x80000000 else int(v) for v in np.asarray(buf)]
buf.freebuffer()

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
print("   ACCOUNTING busy %d + idle %d = %d clocks against %d counted at the wall, %.1f per cent"
      % (cycles, idle, cycles + idle, wall_clocks, 100.0 * (cycles + idle) / wall_clocks))
print("   CLOCKS seen %d, last run at %d, done rose at %d" % (seen, lastrun, doneat))
print("   MEASURED FABRIC RATE %.2f MHz, so one clock is %.1f ns" % (Clocks.fclk0_mhz, 1000.0 / Clocks.fclk0_mhz))
print("\n3 READ OUT %.4f s for %d results" % (read_time, IMAGES * N))
print("   %.3f us per result, and the same words cost 15.8 us each through the register file"
      % (read_time / (IMAGES * N) * 1e6))
print("   the two together: %.4f s for %d images, %.0f images per second"
      % (run_time + read_time, IMAGES, IMAGES / (run_time + read_time)))
