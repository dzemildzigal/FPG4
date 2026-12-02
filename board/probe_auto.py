# probe_auto.py
#
# WHERE THE AUTOMATIC RUN STOPS BEING RIGHT.
#
# One trial per image count, each from a fresh bitstream: run `n` images from one start and compare the accumulator read
# back with the model for image n-1. It also reports WHICH model line the answer actually matches, so an answer that
# belongs to the wrong image names the mapping fault instead of hiding behind a mismatch.
import mmap
import os
import struct
import time

import numpy as np

import fwd4
from pynq import Overlay, allocate

KB, N, P_EXP = 49, 16, 40
IMAGES = 128
ACT_BYTES = KB * 17
WIN_BASE, WIN_BLK, WIN_N = 784, KB, 24
D_IMG_N = 0xBC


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

fd = os.open("/dev/mem", os.O_RDWR | os.O_SYNC)
pg = mmap.mmap(fd, 4096, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE, offset=0x43C00000)
rd = lambda off: struct.unpack_from("<I", pg, off)[0]
wr = lambda off, v: struct.pack_into("<I", pg, off, v)


def read_out():
    out = []
    for w in range((N + 3) // 4):
        wr(0x30, w)
        for k in range(4):
            v = rd(0x34 + 4 * k)
            out.append(v - (1 << 32) if v & 0x80000000 else v)
    return out[:N]


def trial(nimg):
    print("trial %d: opening the overlay" % nimg)
    ol = Overlay("fwd.bit", download=True)
    print("trial %d: store load" % nimg)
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
    wr(D_IMG_N, nimg)
    wr(0x04, 2)
    wr(0x04, 0)
    wr(0x18, WIN_BASE)
    print("trial %d: arming done, transferring" % nimg)
    ab = allocate(shape=(len(acts),), dtype=np.uint8)
    ab[:] = np.frombuffer(acts, np.uint8)
    ab.flush()
    ol.dma.sendchannel.transfer(ab)
    print("trial %d: waiting for a window" % nimg)
    t = time.time()
    while ((rd(0xB8) >> 8) & 0x1F) == 0:
        if time.time() - t > 8.0:
            raise RuntimeError("no first window")
    print("trial %d: credits %d, writing start" % (nimg, rd(0xB8) & 0xF))
    cyc0 = rd(0xA8)
    t0 = time.time()
    wr(0x04, 1)
    print("trial %d: start written" % nimg)
    i = 0
    while not (rd(0x08) & 0x2):
        i += 1
        if i % 200 == 0:
            print("trial %d: poll %d status %08x busy %d cycles %d" % (nimg, i, rd(0x08), rd(0x08) & 1, rd(0xA8)))
        if time.time() - t0 > 10.0:
            raise RuntimeError("no done for %d images" % nimg)
    print("trial %d: done after %d polls" % (nimg, i))
    elapsed = time.time() - t0
    # THE TRANSFER IS NOT WAITED FOR. With fewer images than the file holds, the ring is still full and the DMA is still
    # holding the rest of it, so waiting on it blocks forever. Measured: a hung script and an empty log. The channel is
    # stopped instead, and the next trial loads a fresh bitstream anyway.
    try:
        ol.dma.sendchannel.stop()
    except Exception as exc:
        print("   stop: %s" % exc)
    ab.freebuffer()
    got = read_out()
    cyc = rd(0xA8) - cyc0
    want = wants[nimg - 1]
    same = sum(1 for a, b in zip(got, want) if a == b)
    # which model line does this answer belong to, if any
    best, bestk = -1, -1
    for k in range(IMAGES):
        m = sum(1 for a, b in zip(got, wants[k]) if a == b)
        if m > best:
            best, bestk = m, k
    print("IMG_N %3d: %2d of %d match image %3d | best is image %3d with %2d | clocks %6d (%.1f per image) | %.2f us per image"
          % (nimg, same, N, nimg - 1, bestk, best, cyc, cyc / nimg, elapsed / nimg * 1e6))
    if same != N:
        print("      got  %s" % (got,))
        print("      want %s" % (want,))


for k in (1,):
    trial(k)
