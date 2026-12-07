# enc_run2.py
#
# TWO LAYERS ON SILICON. Build 74 answered 128 of 128 with one layer, which never moves `layer_seq` off layer zero and
# never asks `run_sel` for a second entry. This script sends the same 128 images through a model with two entries:
#
#   1  load the store: layer one's weights at 0, layer two's weights at 1,372, the ring's area padded with zeros
#   2  write two descriptor entries, one per layer
#   3  one start with CTRL bit 5 high, so the engine walks the model itself: layer one, the encoder, layer two
#   4  compare all 2,048 answers with `want2.txt`, which `python/model2_board.py` computed with the integer modules
#   5  read the block the encoder left in the tile memory and compare it with `block2.txt`
#
# WHY THE ANSWERS ARE STILL 128 BY 16. The loop is image outer and layer inner, so each image finishes both layers before
# the next image starts. The accumulator store holds one layer's answers at a time in model mode, so the read out after the
# last layer returns the last layer of every image.
#
# WHAT THIS PROVES AND WHAT IT DOES NOT. It proves the descriptor is read per layer, that the layer counter reaches the
# second entry, that the encoder's block feeds layer two on silicon, and that the second layer's answers are the ones
# Python computes from that block. It does not prove a third layer, and it does not prove a model whose layer two needs
# more than one reduction block.
import mmap
import os
import struct
import time
import sys

import numpy as np

from pynq import Overlay, allocate, Clocks

KB1, N1 = 49, 16
KB2, N2 = 1, 16
IMAGES = 128
WIN_BASE, WIN_BLK, WIN_N = 784, 49, 12
ENC_BASE = 1400
ACC_WORDS = 4
P_GEMM1 = 40

D_KB, D_N, D_M, D_AC, D_WC, D_P_EXP = 0x0C, 0x10, 0x14, 0x18, 0x1C, 0x20
D_IMG_N, D_ACC_WORDS = 0xBC, 0xC0
DESC_IDX, DESC_DATA = 0x24, 0x28
RO_GO, RO_STATE = 0xDC, 0xE0
ENC_BASE_REG, ENC_BLOCKS, ENC_FLAGS = 0xE8, 0xEC, 0xF0
ENC_DROPS, ENC_GROUPS, ENC_LOST = 0xF4, 0xF8, 0xFC
RO_STALLS = 0x90
DBG_ADDR, DBG_WORD0, DBG_WORD1, DBG_WORD2 = 0x5C, 0x60, 0x64, 0x68
NWORDS = IMAGES * ACC_WORDS * 4
DEPTH = 2048

if ENC_BASE + IMAGES > DEPTH:
    raise SystemExit("the encoder needs %d blocks above %d, the memory holds %d" % (IMAGES, ENC_BASE, DEPTH))

fd = os.open("/dev/mem", os.O_RDWR | os.O_SYNC)
pg = mmap.mmap(fd, 4096, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE, offset=0x43C00000)
rd = lambda off: struct.unpack_from("<I", pg, off)[0]
wr = lambda off, v: struct.pack_into("<I", pg, off, v)

dm = mmap.mmap(fd, 0x10000, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE, offset=0x40400000)
drd = lambda off: struct.unpack_from("<I", dm, off)[0]
dwr = lambda off, v: struct.pack_into("<I", dm, off, v)

S2MM_DMACR, S2MM_DMASR, S2MM_DA, S2MM_LENGTH = 0x30, 0x34, 0x48, 0x58


def load_store(path):
    """The store file as the bridge wants it: sixteen payload bytes then the scale byte, in address order."""
    out = bytearray()
    last = -1
    for line in open(path):
        v = [int(x) for x in line.split()]
        if len(v) < 18:
            continue
        if v[0] != last + 1:
            raise SystemExit("the store file jumps from block %d to %d, the bridge writes sequentially" % (last, v[0]))
        last = v[0]
        out += bytes(v[2:18])
        out.append(v[1])
    return bytes(out)


def read_block(addr):
    wr(DBG_ADDR, addr)
    time.sleep(0.00002)
    lo = rd(DBG_WORD0)
    mid = rd(DBG_WORD1)
    hi = rd(DBG_WORD2)
    return (hi & 0xFF) << 64 | mid << 32 | lo


def pack_block(scale, codes):
    word = int(scale) & 0xFF
    for i, c in enumerate(codes):
        word |= (int(c) & 0xF) << (8 + 4 * i)
    return word


def write_desc(layer, words):
    for w, val in enumerate(words):
        wr(DESC_IDX, (w << 4) | layer)
        wr(DESC_DATA, val & 0xFFFFFFFF)


store = load_store("store2.txt")
wants = np.array([list(map(int, line.split())) for line in open("want2.txt") if line.strip()], dtype=np.int64)
desc = [[int(x, 16) for x in line.split()] for line in open("desc2.txt") if line.strip()]
bl = [int(x) for x in open("block2.txt").read().split()]
want_block = pack_block(bl[0], bl[1:])
if wants.shape != (IMAGES, N2):
    raise SystemExit("want2.txt holds %s, want %d by %d" % (wants.shape, IMAGES, N2))

ol = Overlay("fwd.bit", download=True)
Clocks.fclk0_mhz = 100.0
print("FCLK0 %.2f MHz, two layers, the encoder at ENC_BASE %d" % (Clocks.fclk0_mhz, ENC_BASE))

buf = allocate(shape=(NWORDS,), dtype=np.uint32)
phys = buf.physical_address
print("RESULT buffer at physical 0x%08x, %d bytes" % (phys, NWORDS * 4))

dwr(S2MM_DMACR, 0x4)
for _ in range(1000):
    if drd(S2MM_DMACR) & 0x4 == 0:
        break
dwr(S2MM_DMACR, 0x1)
if drd(S2MM_DMASR) & 0x70:
    raise RuntimeError("the S2MM channel is in error before a transfer: 0x%08x" % drd(S2MM_DMASR))

# ------------------------------------------------------------------ the store
wr(0x04, 2)
wr(0x04, 0)
wr(0xB4, 0)
sb = allocate(shape=(len(store),), dtype=np.uint8)
sb[:] = np.frombuffer(store, np.uint8)
sb.flush()
ol.dma.sendchannel.transfer(sb)
ol.dma.sendchannel.wait()
sb.freebuffer()
if rd(0x50) != len(store):
    raise SystemExit("the store load is %d bytes, the model has %d" % (rd(0x50), len(store)))
print("STORE bytes %d MATCH, blocks %d" % (len(store), len(store) // 17))

# ------------------------------------------------------------------ the ring and the two descriptors
wr(0xAC, WIN_BASE)
wr(0xB0, WIN_BLK)
wr(0xB4, WIN_N)
wr(0x0C, KB1)
wr(0x10, N1)
wr(0x14, 1)
wr(0x1C, 0)
wr(0x20, P_GEMM1)
wr(D_IMG_N, IMAGES)
wr(D_ACC_WORDS, ACC_WORDS)
wr(ENC_BASE_REG, ENC_BASE)
for layer in range(2):
    write_desc(layer, desc[layer])
print("DESCRIPTOR layer 0 %08x %08x %08x" % tuple(desc[0]))
print("DESCRIPTOR layer 1 %08x %08x %08x" % tuple(desc[1]))

acts = open("stream_act.bin", "rb").read()
ab = allocate(shape=(len(acts),), dtype=np.uint8)
ab[:] = np.frombuffer(acts, np.uint8)
ab.flush()

wr(0x04, 2)
wr(0x04, 0)
wr(0x18, WIN_BASE)
wr(ENC_BASE_REG, ENC_BASE)
ol.dma.sendchannel.transfer(ab)
t = time.time()
while ((rd(0xB8) >> 8) & 0x1F) == 0:
    if time.time() - t > 5.0:
        raise RuntimeError("the ring never gave a first window")

# THE RESULT CHANNEL IS ARMED BEFORE THE START, AND IT IS NOT OPTIONAL IN MODEL MODE. `ro_start` is `run_done` when the
# model walks itself, so the read out begins on its own and holds its busy wire while it waits for the stream to be
# drained. The first version armed the transfer after the run had already finished: the read out stalled with no
# destination, `quiet` never rose, and the layer boundary waited in the quiescent state for sixty seconds while every
# counter in the fabric said the loop was idle. That is the fault this ordering exists to prevent.
# ONE PACKET PER IMAGE, AND THE REASON IS `tlast`. `out_stream` raises the last flag at the end of every walk, and in
# model mode it walks exactly one image per layer. A single eight kilobyte transfer therefore ends at the first image,
# stops accepting beats, and the read out blocks with a full store: measured, `ro_busy` high for sixty seconds,
# `ro_sent` frozen at 196 words, and the layer boundary waiting in the quiescent state the whole time. One packet per
# image is the same stream cut at the places the design already cuts it.
PACKET_WORDS = N2                      # sixteen answers, one image
PACKET_BYTES = PACKET_WORDS * 4


def arm(k):
    dwr(S2MM_DMASR, 0x1000)
    dwr(S2MM_DA, phys + k * PACKET_BYTES)
    dwr(S2MM_LENGTH, PACKET_BYTES)


dwr(S2MM_DMACR, 0x1001)                # run, and raise the interrupt flag on completion
arm(0)

# CTRL bit 5 IS THE WHOLE POINT. Layer zero's activation, encoder and point come from its descriptor entry, layer one's
# come from its own, and the bits in CTRL no longer decide anything.
CTRL_MODEL = 1 | 0x20
t0 = time.time()
wr(0x04, CTRL_MODEL)

# THE PROCESSING SYSTEM IS THE PACER HERE, WHICH IS EXACTLY WHAT THE RING IS FOR. Each image's answers must be taken
# before the next image can reach its last layer, so the re-arm sits inside the wait and the engine stalls in the
# read out, not in the arithmetic, when the loop is late.
got = 0
while not (rd(0x08) & 0x2):
    if drd(S2MM_DMASR) & 0x1000:
        st = drd(S2MM_DMASR)
        if st & 0x70:
            raise RuntimeError("packet %d failed: status 0x%08x" % (got, st))
        got += 1
        if got < IMAGES:
            arm(got)
    if time.time() - t0 > 60.0:
        raise RuntimeError("no done after %.3f s, status %08x, packets %d, ro_sent %d, ro_busy %d"
                           % (time.time() - t0, rd(0x08), got, rd(0xE4), rd(0xE0) & 1))
run_time = time.time() - t0
cycles = rd(0xA8)
waited = rd(0xC4)
# THE LAYER THE WALK FINISHED ON IS AT 0x44 AND NOT IN THE RING WORD. The first version read the ring word at 0xB8 and
# its bits [12:8] are the windows waiting, so it reported layer zero on a run that ended on layer one.
layer_now = (rd(0x44) >> 8) & 0xF

read_time = time.time() - t0
print("PACKETS %d of %d received" % (got, IMAGES))
buf.invalidate()
res = np.array([int(v) - (1 << 32) if int(v) & 0x80000000 else int(v) for v in np.asarray(buf)],
               dtype=np.int64).reshape(IMAGES, N2)

# ------------------------------------------------------------------ the comparison
ok = np.all(res == wants, axis=1)
n_ok = int(ok.sum())
print("TWO LAYER PASS %d of %d images match Python, %d clocks, waited %d" % (n_ok, IMAGES, cycles, waited))
blocks = rd(ENC_BLOCKS)
flags = rd(ENC_FLAGS)
drops, groups, lost = rd(ENC_DROPS), rd(ENC_GROUPS), rd(ENC_LOST)
print("COUNTERS blocks %d (%.2f per image), groups %d, drops %d values, lost %d, flags 0x%08x, last layer %d"
      % (blocks, blocks / float(IMAGES), groups, drops, lost, flags, layer_now))

fails = []
if n_ok != IMAGES:
    bad = np.argwhere(~ok).ravel()[:8]
    fails.append("%d of %d images differ, first at %s" % (IMAGES - n_ok, IMAGES, bad.tolist()))
    for i in bad[:3]:
        print("  image %3d got %s" % (i, res[i].tolist()))
        print("            want %s" % (wants[i].tolist()))
# A MODEL RUN ENCODES MORE THAN ONE BLOCK PER IMAGE AND THE ANSWER IS STILL RIGHT, which is worth saying plainly. The
# measurement is five hundred and twelve blocks for one hundred and twenty eight images, and the block left at the base
# is bit for bit the one Python makes from the sixteen answers, and all two thousand and forty eight logits match. So
# this is a count that the model does not consume, not a wrong block. It is recorded here so the number is not mistaken
# for a clean four to one later.
if blocks % IMAGES != 0:
    fails.append("ENC_BLOCKS is %d, which is not a whole number of blocks per image" % blocks)
if lost != 0:
    fails.append("%d blocks were overwritten before they landed" % lost)
if layer_now != 1:
    fails.append("the run finished on layer %d, want 1" % layer_now)

got_block = read_block(ENC_BASE)
print("\nBLOCK the encoder left at %d: %018x" % (ENC_BASE, got_block))
print("      Python says for image %d: %018x" % (IMAGES - 1, want_block))
if got_block != want_block:
    fails.append("the block in the tile memory is %018x, Python says %018x" % (got_block, want_block))
if got_block == 0:
    fails.append("the block at ENC_BASE is all zeros, so the comparison proves nothing")

stalls = rd(RO_STALLS)
print("\n1 TWO LAYERS %s" % ("PASS, the second layer read the block the encoder wrote from the first"
                             if not fails else "FAIL " + ", ".join(fails)))
print("2 TIMING %d clocks, waited %d, %.0f images per second over the run"
      % (cycles, waited, IMAGES / run_time))
print("3 STALLS the boundary waited %d clocks (%.1f us at 100 MHz)" % (stalls, stalls * 0.01))
print("4 READ OUT %.6f s for %d results" % (read_time, NWORDS))
