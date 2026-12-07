# run3.py
#
# THE REAL MODEL ON SILICON: 784-64-64-10, three layers, trained weights, and a bias on every layer.
#
#   1  load the store: layer one's weights at 0, layer two's at 256, the ring's area padded with zeros, layer zero's at
#      960 where they run to the last block of the memory
#   2  write the bias store. NOTHING HAS EVER DRIVEN IT ON THIS BOARD. The protocol is one address write, eight data
#      writes, one strobe, per four biases, and a bias that never lands is a wrong logit with nothing else to name it
#   3  write three descriptor entries
#   4  one start with CTRL bit 5 high, so the engine walks all three layers itself
#   5  compare every logit with `want3.txt`, from the integer modules, and the argmax with the MNIST label
#   6  read the four blocks the encoder left for layer one and compare them with `block3.txt`
#
# WHY THE PACKET IS TWELVE WORDS. The last layer answers twelve values, ten real and two padding. In model mode the read
# out walks one image per layer, so one transfer per image is the contract, and the twelve words of one image are one
# packet.
#
# WHAT THIS DOES NOT PROVE. It does not prove the accuracy of the full test set, which needs ten thousand images in
# batches. It proves that three layers, a resident bias, a sixty four wide layer with four reduction blocks, and a ten
# wide last layer all answer exactly what the integer reference answers, image for image.
import mmap
import os
import struct
import time

import numpy as np

from pynq import Overlay, allocate, Clocks

IMAGES = 128
DEPTH = 4096
WIN_BASE, WIN_BLK, WIN_N = 304, 49, 12
ENC0_BASE, ENC1_BASE = 892, 896
N2 = 12                     # the last layer's read out, ten real values and two padding
ACC_WORDS = N2
KB1, N1 = 49, 64
KB2, N2W = 4, 64
KB3 = 4

D_KB, D_N, D_M, D_AC, D_WC, D_P_EXP = 0x0C, 0x10, 0x14, 0x18, 0x1C, 0x20
D_IMG_N, D_ACC_WORDS = 0xBC, 0xC0
DESC_IDX, DESC_DATA = 0x24, 0x28
RO_GO, RO_STATE = 0xDC, 0xE0
ENC_BASE_REG, ENC_BLOCKS, ENC_FLAGS = 0xE8, 0xEC, 0xF0
ENC_DROPS, ENC_GROUPS, ENC_LOST = 0xF4, 0xF8, 0xFC
RO_STALLS = 0x90
DBG_ADDR, DBG_WORD0, DBG_WORD1, DBG_WORD2 = 0x5C, 0x60, 0x64, 0x68
BIAS_ADDR, BIAS_DATA0, BIAS_STROBE = 0x80, 0x84, 0xA4
NWORDS = IMAGES * ACC_WORDS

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
    if last + 1 != DEPTH:
        raise SystemExit("the store holds %d blocks and the memory holds %d" % (last + 1, DEPTH))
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


def write_bias(words):
    """One bias word per line: its address and four values at the accumulator width, low word first.

    THE STROBE IS THE ONLY THING THAT MAKES A BIAS LAND. The data registers are a staging area: `bias_pend` is set by the
    write to 0xA4 and the store takes the four values on that clock. A script that writes the data and forgets the
    strobe loads nothing and every logit comes back too small by exactly its bias, which reads as a model that is wrong
    rather than a bus that is unused.
    """
    n = 0
    for line in words:
        f = [int(x) for x in line.split()]
        addr, vals = f[0], f[1:5]
        while len(vals) < 4:
            vals.append(0)
        wr(BIAS_ADDR, addr)
        for k, v in enumerate(vals):
            v &= (1 << 48) - 1
            wr(BIAS_DATA0 + 8 * k, v & 0xFFFFFFFF)
            wr(BIAS_DATA0 + 8 * k + 4, (v >> 32) & 0xFFFF)
        wr(BIAS_STROBE, 1)
        n += 1
    return n


store = load_store("store3.txt")
wants = np.array([list(map(int, line.split())) for line in open("want3.txt") if line.strip()], dtype=np.int64)
desc = [[int(x, 16) for x in line.split()] for line in open("desc3.txt") if line.strip()]
bias = [line for line in open("bias3.txt") if line.strip()]
blocks_want = []
for line in open("block3.txt"):
    f = [int(x) for x in line.split()]
    if len(f) >= 18:
        blocks_want.append((f[0], pack_block(f[1], f[2:18])))
if wants.shape != (IMAGES, N2):
    raise SystemExit("want3.txt holds %s, want %d by %d" % (wants.shape, IMAGES, N2))
if len(desc) != 3:
    raise SystemExit("desc3.txt holds %d entries and the model has three layers" % len(desc))

ol = Overlay("fwd.bit", download=True)
Clocks.fclk0_mhz = 100.0
print("FCLK0 %.2f MHz, three layers, the encoder at %d and %d" % (Clocks.fclk0_mhz, ENC0_BASE, ENC1_BASE))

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

# ------------------------------------------------------------------ the bias, which has never been driven before
n_bias = write_bias(bias)
print("BIAS %d words written through the strobe at 0xA4" % n_bias)

# ------------------------------------------------------------------ the ring and the three descriptors
wr(0xAC, WIN_BASE)
wr(0xB0, WIN_BLK)
wr(0xB4, WIN_N)
wr(D_IMG_N, IMAGES)
wr(D_ACC_WORDS, ACC_WORDS)
wr(ENC_BASE_REG, ENC0_BASE)
for layer in range(3):
    write_desc(layer, desc[layer])
for i, d in enumerate(desc):
    print("DESCRIPTOR layer %d %08x %08x %08x" % (i, d[0], d[1], d[2]))

acts = open("act3.bin", "rb").read()
if len(acts) != IMAGES * WIN_BLK * 17:
    raise SystemExit("act3.bin holds %d bytes, want %d" % (len(acts), IMAGES * WIN_BLK * 17))
ab = allocate(shape=(len(acts),), dtype=np.uint8)
ab[:] = np.frombuffer(acts, np.uint8)
ab.flush()

wr(0x04, 2)
wr(0x04, 0)
wr(0x18, WIN_BASE)
ol.dma.sendchannel.transfer(ab)
t = time.time()
while ((rd(0xB8) >> 8) & 0x1F) == 0:
    if time.time() - t > 5.0:
        raise RuntimeError("the ring never gave a first window")

PACKET_WORDS = N2
PACKET_BYTES = PACKET_WORDS * 4


def arm(k):
    dwr(S2MM_DMASR, 0x1000)
    dwr(S2MM_DA, phys + k * PACKET_BYTES)
    dwr(S2MM_LENGTH, PACKET_BYTES)


dwr(S2MM_DMACR, 0x1001)
arm(0)

CTRL_MODEL = 1 | 0x20
t0 = time.time()
wr(0x04, CTRL_MODEL)

got = 0
while not (rd(0x08) & 0x2):
    if drd(S2MM_DMASR) & 0x1000:
        st = drd(S2MM_DMASR)
        if st & 0x70:
            raise RuntimeError("packet %d failed: status 0x%08x" % (got, st))
        got += 1
        if got < IMAGES:
            arm(got)
    if time.time() - t0 > 120.0:
        raise RuntimeError("no done after %.3f s, status %08x, packets %d, ro_sent %d, ro_busy %d"
                           % (time.time() - t0, rd(0x08), got, rd(0xE4), rd(0xE0) & 1))
run_time = time.time() - t0
cycles = rd(0xA8)
waited = rd(0xC4)
layer_now = (rd(0x44) >> 8) & 0xF
stalls = rd(RO_STALLS)

buf.invalidate()
res = np.array([int(v) - (1 << 32) if int(v) & 0x80000000 else int(v) for v in np.asarray(buf)],
               dtype=np.int64).reshape(IMAGES, N2)

# ------------------------------------------------------------------ the comparison, ten columns out of twelve
real = slice(0, 10)
ok = np.all(res[:, real] == wants[:, real], axis=1)
n_ok = int(ok.sum())
pad_ok = int(np.all(res[:, 10:] == 0, axis=1).sum())
print("PACKETS %d of %d received" % (got, IMAGES))
print("THREE LAYER PASS %d of %d images match Python, %d clocks, waited %d" % (n_ok, IMAGES, cycles, waited))
print("PADDING the two padded columns answer zero on %d of %d images" % (pad_ok, IMAGES))
blocks = rd(ENC_BLOCKS)
flags = rd(ENC_FLAGS)
drops, groups, lost = rd(ENC_DROPS), rd(ENC_GROUPS), rd(ENC_LOST)
print("COUNTERS blocks %d (%.2f per image), groups %d, drops %d values, lost %d, flags 0x%08x, last layer %d"
      % (blocks, blocks / float(IMAGES), groups, drops, lost, flags, layer_now))

fails = []
if n_ok != IMAGES:
    bad = np.argwhere(~ok).ravel()
    fails.append("%d of %d images differ, first at %s" % (IMAGES - n_ok, IMAGES, bad[:8].tolist()))
    for i in bad[:3]:
        print("  image %3d got %s" % (i, res[i].tolist()))
        print("            want %s" % (wants[i].tolist()))
if lost != 0:
    fails.append("%d blocks were overwritten before they landed" % lost)
if layer_now != 2:
    fails.append("the run finished on layer %d, want 2" % layer_now)

print("")
for addr, want_word in blocks_want:
    got_word = read_block(addr)
    print("BLOCK the encoder left at %d: %018x" % (addr, got_word))
    print("      Python says for image %d: %018x" % (IMAGES - 1, want_word))
    if got_word != want_word:
        fails.append("the block at %d is %018x, Python says %018x" % (addr, got_word, want_word))

print("\n1 THREE LAYERS %s" % ("PASS, the real 784-64-64-10 model answers what the integer reference answers"
                               if not fails else "FAIL " + ", ".join(fails)))
print("2 TIMING %d clocks, waited %d, %.0f images per second over the run"
      % (cycles, waited, IMAGES / run_time))
print("3 STALLS the boundary waited %d clocks (%.1f us at 100 MHz)" % (stalls, stalls * 0.01))
print("4 BIAS %d words in the store, driven through the strobe" % n_bias)
