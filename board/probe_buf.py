# probe_buf.py <images>
#
# THE PER IMAGE ACCUMULATOR OFFSET, AT SMALL COUNTS.
#
# Same run as results_buf.py but the image count comes from the command line, and every image is checked separately so the
# first image that disagrees names the fault. With the offset off (ACC_WORDS nought) one, two and three images are all
# correct, so whatever breaks is in the offset and not in the run.
import mmap
import os
import struct
import sys
import time

import numpy as np

import fwd4
from pynq import Overlay, allocate

KB, N, P_EXP = 49, 16, 40
IMAGES = int(sys.argv[1]) if len(sys.argv) > 1 else 2
WIN_BASE, WIN_BLK, WIN_N = 784, KB, 4
ACC_WORDS = int(sys.argv[2]) if len(sys.argv) > 2 else 4
SKIP_C0 = int(sys.argv[3]) if len(sys.argv) > 3 else 0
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
wr(0x04, 2)
wr(0x04, 0)
wr(0xB4, 0)
sb = allocate(shape=(len(store),), dtype=np.uint8)
sb[:] = np.frombuffer(store, np.uint8)
sb.flush()
ol.dma.sendchannel.transfer(sb)
ol.dma.sendchannel.wait()
sb.freebuffer()

wr(0xAC, WIN_BASE)
wr(0xB0, WIN_BLK)
wr(0xB4, WIN_N)
wr(0x0C, KB)
wr(0x10, N)
wr(0x14, 1)
wr(0x1C, 0)
wr(0x20, P_EXP)
wr(D_IMG_N, IMAGES)
if not SKIP_C0:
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
        raise SystemExit("no first window")

state = rd(0xB8)
print("STATE before start %08x (credits %d, window %d, bcnt %d)"
      % (state, (state >> 8) & 0x1F, state & 0x1F, (state >> 16) & 0xFFFF))
time.sleep(0.01)          # TEN MILLISECONDS: the ring is certainly full of window zero by now
t0 = time.time()
wr(0x04, 1)
while not (rd(0x08) & 0x2):
    if time.time() - t0 > 10.0:
        raise SystemExit("no done")
run_time = time.time() - t0

res = []
for w in range(IMAGES * ACC_WORDS):
    wr(0x30, w)
    for k in range(4):
        v = rd(0x34 + 4 * k)
        res.append(v - (1 << 32) if v & 0x80000000 else v)

print("ACC_WORDS %d SKIP_C0 %d" % (ACC_WORDS, SKIP_C0))
print("IMAGES %d in %.4f s, %.2f us each, cycles %d (want %d per image)"
      % (IMAGES, run_time, run_time / IMAGES * 1e6, rd(0xA8), 1204))
ok = 0
for i in range(IMAGES):
    got = res[i * N:(i + 1) * N]
    if got == wants[i]:
        ok += 1
    else:
        print("  image %3d MISMATCH" % i)
        print("     got  %s" % (got,))
        print("     want %s" % (wants[i],))
        if i > 0:
            base = [a + b for a, b in zip(wants[i - 1], wants[i])]
            print("     prev+this %s %s" % (base, "MATCHES" if got == base else ""))
lo, hi = rd(0x6C), rd(0x70)
raw = (lo | (hi << 32)) & ((1 << 48) - 1)
if raw & (1 << 47):
    raw -= 1 << 48
print("RAW_ACC (one lane, before the bias) %d" % raw)
st = rd(0x74)
print("ACC_STATS %08x  max_addr %d  acc_writes %d  lane_valids %d" % (st, st >> 24, (st >> 16) & 0xFF, (st >> 8) & 0xFF))
print("WORDS " + " ".join("%d:%s" % (w, res[4 * w:4 * w + 4]) for w in range(min(8, IMAGES * ACC_WORDS))))
print("MATCH %d of %d" % (ok, IMAGES))
