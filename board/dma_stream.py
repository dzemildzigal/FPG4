# dma_stream.py
#
# ONE DMA TRANSFER FOR EVERY IMAGE.
#
# Python puts all 128 images in RAM once, flushes them once, and starts one transfer. The bridge in the fabric fills a
# ring of four windows, 49 blocks each, above the 784 weight blocks. The processing system then starts the engine once
# per image and changes nothing but the activation base, which tells the engine which window to read. The stream stops
# by itself when all four windows are full, so nothing is lost and no window is overwritten while it is still needed.
#
# THREE NUMBERS.
#   A  how many of the 128 images came back with THEIR OWN model answer. A run that streams the wrong window gives the
#      wrong line, so this number is the proof that the stream is the thing being computed.
#   B  images per second, end to end, with one transfer and one register write per image.
#   C  the bytes the bridge accepted, which must be exactly 128 images of 833 bytes. Not one byte lost, not one extra.
import time

import numpy as np

import fwd4                      # registers the bindto driver class
from pynq import Overlay, Clocks, allocate, Clocks

STORE, ACT, WANT = "stream_store.txt", "stream_act.bin", "stream_want.txt"
KB, N, P_EXP = 49, 16, 40
IMAGES = 128
ACT_BYTES = KB * 17
WIN_BASE = 784                   # the first block above the 784 weight blocks
WIN_BLK = KB                     # 49 blocks, one image
WIN_N = 4                        # four windows, so blocks 784 to 979

REG_WIN_BASE = 0xAC
REG_WIN_BLK = 0xB0
REG_WIN_N = 0xB4
REG_WIN_STATE = 0xB8


def load_store(path):
    """The weight blocks as the bridge takes them: sixteen payload codes, then the scale code."""
    out = bytearray()
    n = 0
    for line in open(path):
        v = [int(x) for x in line.split()]
        if len(v) >= 18:
            out += bytes(v[2:18])
            out.append(v[1])
            n += 1
    return bytes(out), n


store, nblocks = load_store(STORE)
acts = open(ACT, "rb").read()
wants = [[int(x) for x in line.split()] for line in open(WANT) if line.strip()]
if len(acts) != IMAGES * ACT_BYTES:
    raise SystemExit("dma_stream: the activation file is %d bytes, want %d" % (len(acts), IMAGES * ACT_BYTES))
print("FILES store %d blocks %d bytes, acts %d bytes, %d want lines" % (nblocks, len(store), len(acts), len(wants)))

ol = Overlay("fwd.bit", download=True)
Clocks.fclk0_mhz = 100.0   # THE FSBL LEAVES FCLK0 AT 62.5 MHz, measured with a free clock counter
ip = ol.fwdtop
ip.clear()


def read_out():
    out = []
    for w in range((N + 3) // 4):
        ip.write(ip.OUT_SEL, w)
        for k in range(4):
            v = ip.read(ip.OUT[k])
            out.append(v - (1 << 32) if v & 0x80000000 else v)
    return out[:N]


# ---------------------------------------------------------------- the store, ring off
ip.write(REG_WIN_N, 0)
sb = allocate(shape=(len(store),), dtype=np.uint8)
sb[:] = np.frombuffer(store, np.uint8)
sb.flush()
ol.dma.sendchannel.transfer(sb)
ol.dma.sendchannel.wait()
sb.freebuffer()
print("STORE words %d bytes %d want %d" % (ip.read(0x48), ip.read(0x50), len(store)))
if ip.read(0x50) != len(store):
    raise SystemExit("dma_stream: the store did not load, bytes %d of %d" % (ip.read(0x50), len(store)))


def arm():
    """The ring descriptor, then a clear, so the bridge resets straight into ring mode at its own base."""
    ip.write(REG_WIN_BASE, WIN_BASE)
    ip.write(REG_WIN_BLK, WIN_BLK)
    ip.write(REG_WIN_N, WIN_N)
    ip.write(ip.D_KB, KB)
    ip.write(ip.D_N, N)
    ip.write(ip.D_M, 1)
    ip.write(ip.D_WC_BASE, 0)
    ip.write(ip.D_P_EXP, P_EXP)
    ip.clear()


def stream(measure):
    """One transfer for the whole file. Returns how many images matched, the wall time and the engine clocks."""
    ab = allocate(shape=(IMAGES * ACT_BYTES,), dtype=np.uint8)
    ab[:] = np.frombuffer(acts, np.uint8)
    ab.flush()
    arm()
    cyc0 = ip.read(0xA8)
    t0 = time.time()
    ol.dma.sendchannel.transfer(ab)
    ok, bad = 0, []
    for r in range(IMAGES):
        # THE RING IS THE HANDSHAKE. A credit means one complete image is sitting in a window.
        t = time.time()
        while (ip.read(REG_WIN_STATE) & 0xF) == 0:
            if time.time() - t > 5.0:
                raise RuntimeError("the ring gave no window for image %d" % r)
        # THE WINDOW WRAPS, so image r reads window r modulo four.
        ip.write(ip.D_AC_BASE, WIN_BASE + (r % WIN_N) * WIN_BLK)
        ip.start()
        t = time.time()
        while not ip.done:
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
    cycles = ip.read(0xA8) - cyc0
    ab.freebuffer()
    return ok, bad, elapsed, cycles


# ---------------------------------------------------------------- A: every image against its own model answer
ok, bad, elapsed_a, _ = stream(True)
print("\nA STREAM MATCH %d of %d images" % (ok, IMAGES))
for r, got in bad[:3]:
    print("   image %d got %s" % (r, got))
    print("   image %d want %s" % (r, wants[r]))

# ---------------------------------------------------------------- B: the same, with no read back in the loop
ok_b, _, elapsed_b, cycles_b = stream(False)
print("\nB ONE TRANSFER %d images, wall %.3f s" % (IMAGES, elapsed_b))
print("   %.1f images per second, %.1f us per image" % (IMAGES / elapsed_b, elapsed_b / IMAGES * 1e6))
print("   engine %d clocks, %.1f per image, %.2f us at 100 MHz" % (cycles_b, cycles_b / IMAGES, cycles_b / IMAGES / 100.0))
print("   engine %.0f images per second at that clock count" % (IMAGES / (cycles_b / IMAGES / 100e6)))
print("   ring state: credits %d, window %d" % (ip.read(REG_WIN_STATE) & 0xF, (ip.read(REG_WIN_STATE) >> 4) & 0x7))

# ---------------------------------------------------------------- C: not one byte lost
got_bytes = ip.read(0x50)
print("\nC RING BYTES %d want %d  %s" % (got_bytes, IMAGES * ACT_BYTES,
                                          "MATCH" if got_bytes == IMAGES * ACT_BYTES else "MISMATCH"))
