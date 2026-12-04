# s2mm_raw.py
#
# THE READ OUT DRIVEN BY RAW MEMORY WRITES, NOT BY THE PYNQ DMA OBJECT.
#
# Measured on build 54: the fabric walks the whole store in fifty three microseconds and the read out cost six hundred. So
# five hundred and forty seven microseconds were `allocate`, `transfer` and `wait` in the processing system, and not the
# machine. This script drives the same channel with five register writes and one poll, through the same memory map the
# fabric registers use. The DMA control port sits at 0x40400000 and is already mapped in the block design.
#
# THE REGISTER MAP IS THE STANDARD AXI DMA ONE (PG021), and only the S2MM half is used here:
#   0x30 S2MM_DMACR     bit 0 run, bit 2 reset
#   0x34 S2MM_DMASR     bit 1 idle, bit 12 interrupt on complete, bits 4 5 6 are errors
#   0x48 S2MM_DA        the physical address to write to
#   0x58 S2MM_LENGTH    bytes to write, and WRITING THIS REGISTER STARTS THE TRANSFER
#
# THE BUFFER IS STILL ALLOCATED BY PYNQ, because only PYNQ knows how to get contiguous physical memory. It is allocated
# ONCE, before any timing starts, and the raw driver never frees it.
import mmap
import os
import struct
import time
import sys

import numpy as np

from pynq import Overlay, allocate, Clocks

KB, N, P_EXP = 49, 16, 40
IMAGES = 128
WIN_BASE, WIN_BLK = 784, KB
WIN_N = int(sys.argv[1]) if len(sys.argv) > 1 else 25
ACC_WORDS = 4
D_IMG_N, D_ACC_WORDS = 0xBC, 0xC0
RO_GO, RO_STATE, RO_SENT = 0xDC, 0xE0, 0xE4
NWORDS = IMAGES * ACC_WORDS * 4

# the fabric register file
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

# the DMA control port, sixty four kilobytes
dm = mmap.mmap(fd, 0x10000, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE, offset=0x40400000)
drd = lambda off: struct.unpack_from("<I", dm, off)[0]
dwr = lambda off, v: struct.pack_into("<I", dm, off, v)

S2MM_DMACR, S2MM_DMASR, S2MM_DA, S2MM_LENGTH = 0x30, 0x34, 0x48, 0x58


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

# THE RESULT BUFFER IS ALLOCATED ONCE, HERE, OUTSIDE EVERY TIMED REGION.
buf = allocate(shape=(NWORDS,), dtype=np.uint32)
phys = buf.physical_address
print("RESULT buffer at physical 0x%08x, %d bytes" % (phys, NWORDS * 4))

# THE CHANNEL IS RESET AND STARTED BEFORE ANYTHING IS TIMED, so the first transfer does not pay for the reset.
dwr(S2MM_DMACR, 0x4)
for _ in range(1000):
    if drd(S2MM_DMACR) & 0x4 == 0:
        break
dwr(S2MM_DMACR, 0x1)
print("DMA S2MM status after start 0x%08x" % drd(S2MM_DMASR))
if drd(S2MM_DMASR) & 0x70:
    raise RuntimeError("the S2MM channel is in error before a transfer: status 0x%08x" % drd(S2MM_DMASR))

# THE STORE, OVER THE MM2S CHANNEL THE SAME WAY IT HAS ALWAYS BEEN LOADED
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


# ---------------------------------------------------------------- one whole pass over the images
# THE SAME CODE RUNS TWICE, once with the activation off and once with it on. One build, two personalities, and both are
# compared against the Python model element by element. CTRL bit 2 is the activation, docs/ADR/ADR-044.
def run_pass(relu_on):
    wr(0x04, 2)                         # clear the engine state and its counters
    wr(0x04, 0)
    wr(0x18, WIN_BASE)
    ol.dma.sendchannel.transfer(ab)     # the ring needs its activations again, the last pass consumed them
    t = time.time()
    while ((rd(0xB8) >> 8) & 0x1F) == 0:
        if time.time() - t > 5.0:
            raise RuntimeError("the ring never gave a first window")

    t0 = time.time()
    wr(0x04, 1 | (0x4 if relu_on else 0x0))
    polls = 0
    while not (rd(0x08) & 0x2):
        polls += 1
        if time.time() - t0 > 20.0:
            raise RuntimeError("no done after %.3f s, status %08x" % (time.time() - t0, rd(0x08)))
    run_time = time.time() - t0
    cycles = rd(0xA8)
    waited = rd(0xC4)

    # THE TRANSFER IS ARMED BEFORE THE FABRIC IS TOLD TO WALK, so the first word does not wait for the channel.
    dwr(S2MM_DMASR, 0x1000)             # clear any stale completion, it is write one to clear
    t1 = time.time()
    dwr(S2MM_DA, phys)
    dwr(S2MM_LENGTH, NWORDS * 4)
    wr(RO_GO, 1)
    for _ in range(2000000):
        if drd(S2MM_DMASR) & 0x1000:
            break
    read_time = time.time() - t1
    st = drd(S2MM_DMASR)
    if st & 0x70:
        raise RuntimeError("the S2MM transfer failed: status 0x%08x" % st)
    dwr(S2MM_DMASR, 0x1000)
    # THE CACHE MUST BE INVALIDATED BEFORE THE BUFFER IS READ, AND THE HP PORTS DO NOT DO IT FOR US.
    #
    # The high performance ports write straight to DRAM and do not snoop the ARM caches. The processor had cached lines of
    # the buffer, so a read returned the OLD bytes for the lines it held and the new bytes for the lines it did not.
    # Measured: nine of one hundred and twenty eight images matched, the words were right and the numbers were wrong.
    # PYNQ's own `recvchannel.wait()` calls this; a raw driver has to do it itself.
    buf.invalidate()
    sent = rd(RO_SENT)
    print("PASS relu %d: stream bytes %d, credits %d, words sent %d"
          % (int(relu_on), rd(0x50), (rd(0xB8) >> 8) & 0x1F, sent))
    res = [int(v) - (1 << 32) if int(v) & 0x80000000 else int(v) for v in np.asarray(buf)]
    return res, run_time, read_time, cycles, waited, sent, polls, st


# ---------------------------------------------------------------- 1  the images, activation off
res_raw, run_time, read_time, cycles, waited, sent, polls, st = run_pass(False)
print("READOUT words %d want %d %s, fabric counted %d %s, status 0x%08x"
      % (NWORDS, IMAGES * N, "MATCH" if NWORDS == IMAGES * N else "MISMATCH",
         sent, "MATCH" if sent == NWORDS else "MISMATCH", st))

# ---------------------------------------------------------------- 2  the same images, activation on
wants_relu = [[0 if v < 0 else v for v in row] for row in wants]
res_relu, _, _, _, _, _, _, _ = run_pass(True)


def compare(res, want, label):
    ok, bad = 0, []
    for i in range(IMAGES):
        if res[i * N:(i + 1) * N] == want[i]:
            ok += 1
        else:
            bad.append(i)
    print("%s %d of %d images match their own model answer" % (label, ok, IMAGES))
    for i in bad[:3]:
        print("   image %d got  %s" % (i, res[i * N:(i + 1) * N]))
        print("   image %d want %s" % (i, want[i]))
    return ok


ok_raw  = compare(res_raw,  wants,      "ACTIVATION OFF")
ok_relu = compare(res_relu, wants_relu, "ACTIVATION ON ")

# THE GUARD THAT MAKES THIS TEST MEAN SOMETHING. If no element is negative the two passes are identical and comparing them
# proves nothing about the activation. The count must be large.
neg = sum(1 for row in wants for v in row if v < 0)
diff = sum(1 for a, b in zip(res_raw, res_relu) if a != b)
print("NEGATIVE elements in the model %d, elements the activation changed on the wire %d" % (neg, diff))

fails = []
if ok_raw != IMAGES:
    fails.append("activation off: %d of %d" % (ok_raw, IMAGES))
if ok_relu != IMAGES:
    fails.append("activation on: %d of %d" % (ok_relu, IMAGES))
if neg < 100:
    fails.append("only %d negative elements, the test proves nothing" % neg)
if diff != neg:
    fails.append("the activation changed %d elements, the model says %d" % (diff, neg))

print("\n1 RESULTS %s" % ("PASS, the fabric matches Python bit for bit with the activation off and on" if not fails else "FAIL " + ", ".join(fails)))
print("\n2 PROCESSING %.4f s for %d images, one start, %d polls" % (run_time, IMAGES, polls))
print("   %.0f images per second, %.2f us per image" % (IMAGES / run_time, run_time / IMAGES * 1e6))
print("   engine %d clocks, %.1f per image, waited %d clocks for the stream (%.0f per cent)"
      % (cycles, cycles / IMAGES, waited, 100.0 * waited / (run_time * 100e6)))
print("\n3 READ OUT %.6f s for %d results, %.2f us per result" % (read_time, IMAGES * N, read_time / (IMAGES * N) * 1e6))
print("   the same words cost 15.8 us each through the register file and 0.310 through the PYNQ DMA object")
print("   the two together: %.6f s for %d images, %.0f images per second"
      % (run_time + read_time, IMAGES, IMAGES / (run_time + read_time)))
print("   the fabric walk needs 512 addresses at 10.4 clocks = %d clocks = %.1f us, so that is the floor"
      % (512 * 10.4, 512 * 10.4 * 10 / 1000.0))
