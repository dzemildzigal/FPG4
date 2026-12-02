# dma_stream_fast.py
#
# THE SAME STREAM, MOVED BY THE FASTEST PATH THE PROCESSING SYSTEM HAS.
#
# Measured on the board: a Python call with nothing in it costs 1.14 us, a PYNQ register read costs 17.35 us, and a raw
# read of the same address costs 4.56 us. The PYNQ layer is three quarters of the cost, and the loop needs about six
# accesses per image. So the hot loop maps the register page once and reads and writes it with struct, and the PYNQ
# objects are used only to load the bitstream and to move the buffers.
#
# Two passes, because they answer different questions and they cost different amounts:
#   A  every image against its own model answer, reading all sixteen outputs, so it is slower by design
#   B  the same stream with no read back, which is the number that matters
import mmap
import os
import struct
import time

import numpy as np

import fwd4
from pynq import Overlay, allocate, Clocks

STORE, ACT, WANT = "stream_store.txt", "stream_act.bin", "stream_want.txt"
KB, N, P_EXP = 49, 16, 40
IMAGES = 128
ACT_BYTES = KB * 17
WIN_BASE, WIN_BLK, WIN_N = 784, KB, 24

REG_CTRL, REG_STATUS, REG_AC_BASE, REG_WC_BASE = 0x04, 0x08, 0x18, 0x1C
REG_STATE, REG_BYTES, REG_CYCLES = 0xB8, 0x50, 0xA8
REG_OUT_SEL, REG_OUT0 = 0x30, 0x34


def load_store(path):
    out = bytearray()
    for line in open(path):
        v = [int(x) for x in line.split()]
        if len(v) >= 18:
            out += bytes(v[2:18])
            out.append(v[1])
    return bytes(out)


store = load_store(STORE)
acts = open(ACT, "rb").read()
wants = [[int(x) for x in line.split()] for line in open(WANT) if line.strip()]
if len(acts) != IMAGES * ACT_BYTES:
    raise SystemExit("dma_stream_fast: %d bytes of activations, want %d" % (len(acts), IMAGES * ACT_BYTES))

ol = Overlay("fwd.bit", download=True)
Clocks.fclk0_mhz = 100.0   # THE FSBL LEAVES FCLK0 AT 62.5 MHz, measured with a free clock counter
ip = ol.fwdtop

# THE REGISTER PAGE, MAPPED ONCE. `os.O_SYNC` keeps the writes in order, which matters because the clear and the start
# are commands and not data.
fd = os.open("/dev/mem", os.O_RDWR | os.O_SYNC)
pg = mmap.mmap(fd, 4096, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE, offset=0x43C00000)
rd = lambda off: struct.unpack_from("<I", pg, off)[0]
wr = lambda off, v: struct.pack_into("<I", pg, off, v)


def clear():
    wr(REG_CTRL, 2)
    wr(REG_CTRL, 0)


def read_out():
    out = []
    for w in range((N + 3) // 4):
        wr(REG_OUT_SEL, w)
        for k in range(4):
            v = rd(REG_OUT0 + 4 * k)
            out.append(v - (1 << 32) if v & 0x80000000 else v)
    return out[:N]


# ---------------------------------------------------------------- the store, ring off
clear()
wr(0xB4, 0)
sb = allocate(shape=(len(store),), dtype=np.uint8)
sb[:] = np.frombuffer(store, np.uint8)
sb.flush()
ol.dma.sendchannel.transfer(sb)
ol.dma.sendchannel.wait()
sb.freebuffer()
print("STORE bytes %d want %d %s" % (rd(REG_BYTES), len(store), "MATCH" if rd(REG_BYTES) == len(store) else "MISMATCH"))

wr(0xAC, WIN_BASE)
wr(0xB0, WIN_BLK)
wr(0xB4, WIN_N)
wr(0x0C, KB)
wr(0x10, N)
wr(0x14, 1)
wr(REG_WC_BASE, 0)
wr(0x20, P_EXP)
clear()


def stream(measure):
    ab = allocate(shape=(len(acts),), dtype=np.uint8)
    ab[:] = np.frombuffer(acts, np.uint8)
    ab.flush()
    clear()
    cyc0 = rd(REG_CYCLES)
    t0 = time.time()
    ol.dma.sendchannel.transfer(ab)
    ok, bad = 0, []
    for r in range(IMAGES):
        # THE RING IS THE HANDSHAKE. A window in `credits` is one complete image waiting in the tile memory.
        t = time.time()
        # THE CREDITS ARE BITS [12:8], NOT BITS [3:0]. Bits [3:0] are `win_w`, the index of the window being filled,
        # which becomes non zero the moment the FIRST window completes and then never goes back to zero. Waiting on that
        # is not waiting for a window: at 62.5 MHz the difference hid, and at 100 MHz this script ran out of windows at
        # image sixteen because it was starting runs faster than the stream could fill them.
        while ((rd(REG_STATE) >> 8) & 0x1F) == 0:
            if time.time() - t > 5.0:
                raise RuntimeError("no window for image %d" % r)
        wr(REG_AC_BASE, WIN_BASE + (r % WIN_N) * WIN_BLK)
        wr(REG_CTRL, 1)                       # start. The build clears this bit itself, so one write is enough.
        t = time.time()
        while not (rd(REG_STATUS) & 0x2):
            if time.time() - t > 2.0:
                raise RuntimeError("no done for image %d" % r)
        if measure:
            got = read_out()
            if got == wants[r]:
                ok += 1
            else:
                bad.append((r, got))
    elapsed = time.time() - t0
    ol.dma.sendchannel.wait()
    cycles = rd(REG_CYCLES) - cyc0
    nbytes = rd(REG_BYTES)
    ab.freebuffer()
    return ok, bad, elapsed, cycles, nbytes


ok, bad, ea, ca, ba = stream(True)
print("\nA STREAM MATCH %d of %d images" % (ok, IMAGES))
for r, got in bad[:2]:
    print("   image %d got  %s" % (r, got))
    print("   image %d want %s" % (r, wants[r]))

ok2, _, eb, cb, bb = stream(False)
print("\nB ONE TRANSFER %d images, wall %.4f s" % (IMAGES, eb))
print("   %.0f images per second, %.1f us per image" % (IMAGES / eb, eb / IMAGES * 1e6))
print("   engine %.1f clocks per image, %.2f us at 100 MHz" % (cb / IMAGES, cb / IMAGES / 100.0))
# THE FORMULA HERE WAS WRONG: it printed ten million images per second. Back to back it is one image every
# (cb / IMAGES) clocks, so the rate is (rate of clocks) / (clocks per image), nothing squared anywhere.
print("   the engine back to back would give %.0f images per second at %.1f MHz"
      % (Clocks.fclk0_mhz * 1e6 / (cb / IMAGES), Clocks.fclk0_mhz))
print("\nC RING BYTES %d want %d %s" % (bb, IMAGES * ACT_BYTES, "MATCH" if bb == IMAGES * ACT_BYTES else "MISMATCH"))
print("   pass A took %.4f s with a read back per image" % (ea,))
