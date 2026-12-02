# auto_run.py
#
# ONE START, EVERY IMAGE, NOTHING IN THE LOOP.
#
# The engine advances the activation window itself: `IMG_N` says how many images one start runs, and on every finished
# run the engine moves to the next window in the ring, waits until the ring holds it, and starts again. The processing
# system writes the descriptor once, reads one credit, pulses start once, and polls once.
#
# Four numbers:
#   A  the last image's sixteen outputs against the model, which proves the last run read the last window
#   B  the read back is not image zero, so this is not one image run over and over
#   C  the bytes the bridge took, which must be exactly 128 images of 833 bytes
#   D  images per second, and the engine clocks per image, which show whether the processing system is still in the way
import mmap
import os
import struct
import time

import numpy as np

import fwd4
from pynq import Overlay, allocate, Clocks

KB, N, P_EXP = 49, 16, 40
IMAGES = 128
ACT_BYTES = KB * 17
WIN_BASE, WIN_BLK, WIN_N = 784, KB, 24
D_IMG_N = 0xBC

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
Clocks.fclk0_mhz = 100.0   # THE FSBL LEAVES FCLK0 AT 62.5 MHz, measured with a free clock counter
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
wr(0x04, 2)
wr(0x04, 0)
wr(0x18, WIN_BASE)

ab = allocate(shape=(len(acts),), dtype=np.uint8)
ab[:] = np.frombuffer(acts, np.uint8)
ab.flush()
ol.dma.sendchannel.transfer(ab)

# THE FIRST WINDOW MUST BE THERE BEFORE THE FIRST RUN. The engine waits for the ring itself from the second image on,
# but a start is a command and it starts at once, so one credit is read here, before the clock starts.
t_wait = time.time()
while ((rd(0xB8) >> 8) & 0x1F) == 0:
    if time.time() - t_wait > 5.0:
        raise RuntimeError("the ring never gave a first window")

# ONE WRITE AND ONE POLL. Everything else is the fabric.
t0 = time.time()
wr(0x04, 1)
while not (rd(0x08) & 0x2):
    if time.time() - t0 > 10.0:
        raise RuntimeError("no done after %.3f s" % (time.time() - t0))
elapsed = time.time() - t0
ol.dma.sendchannel.wait()
ab.freebuffer()
cycles = rd(0xA8)
nbytes = rd(0x50)

out = []
for w in range((N + 3) // 4):
    wr(0x30, w)
    for k in range(4):
        v = rd(0x34 + 4 * k)
        out.append(v - (1 << 32) if v & 0x80000000 else v)
got = out[:N]

same = sum(1 for a, b in zip(got, wants[IMAGES - 1]) if a == b)
print("\nA LAST IMAGE %d of %d match the model for image %d" % (same, N, IMAGES - 1))
print("   got  %s" % (got,))
print("   want %s" % (wants[IMAGES - 1],))
print("B THE READ BACK IS NOT IMAGE ZERO %s" % ("YES" if got != wants[0] else "NO, suspicious"))
print("\nC RING BYTES %d want %d %s" % (nbytes, IMAGES * ACT_BYTES, "MATCH" if nbytes == IMAGES * ACT_BYTES else "MISMATCH"))
print("   engine clocks %d, %.1f per image, want 1204" % (cycles, cycles / IMAGES))
print("\nD WALL %.4f s for %d images" % (elapsed, IMAGES))
print("   %.0f images per second, %.2f us per image" % (IMAGES / elapsed, elapsed / IMAGES * 1e6))
print("   the engine alone takes %.2f us per image" % (cycles / IMAGES / 100.0))
