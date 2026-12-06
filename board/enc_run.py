# enc_run.py
#
# THE ENCODER ON SILICON. Build 59 put `collector` and `enc_block` inside `fwd_engine` and gave the encoder a write into the
# tile memory. This script is the proof that the block it writes is the block Python says it should be.
#
# WHAT IT DOES, in order:
#   1  load the store and the activations the same way `s2mm_raw.py` does, and run one pass with the activation on
#   2  the same pass with CTRL bit 3 high, so the collector gathers every image's sixteen answers as they leave
#   3  read ENC_BLOCKS at 0xEC and require one block per image
#   4  read three blocks back out of the tile memory over AXI, at ENC_BASE plus the image number
#   5  encode the same sixteen answers in Python with `fixp.encode` and compare all seventy two bits
#
# WHY THE COMPARISON IS EXACT EVEN THOUGH THE STREAM CARRIES THIRTY TWO BITS. The encoder works on the forty eight bit
# answer. The read out stream truncates it to thirty two. This fixture's answers fit in thirty two bits, and the script
# asserts that before it compares anything: if any answer needed more than thirty one bits the comparison would be
# between a forty eight bit value and a thirty two bit copy of it, and a disagreement would mean nothing.
#
# WHAT IS NOT PROVEN HERE. That the block feeds a second layer. This is one layer and one encoder, checked against Python.
# ADR-046 and `docs/rtl-plan.md` section 5.48.
import mmap
import os
import struct
import time
import sys

import numpy as np

from pynq import Overlay, allocate, Clocks

sys.path.insert(0, "/home/xilinx/fpg4")
import fixp

KB, N, P_EXP = 49, 16, 40
IMAGES = 128
WIN_BASE, WIN_BLK = 784, KB
WIN_N = int(sys.argv[1]) if len(sys.argv) > 1 else 12
ACC_WORDS = 4
D_IMG_N, D_ACC_WORDS = 0xBC, 0xC0
RO_GO, RO_STATE, RO_SENT = 0xDC, 0xE0, 0xE4
ENC_BASE_REG, ENC_BLOCKS, ENC_FLAGS = 0xE8, 0xEC, 0xF0
ENC_DROPS, ENC_GROUPS, ENC_LOST = 0xF4, 0xF8, 0xFC
RO_STALLS = 0x90
DBG_ADDR, DBG_WORD0, DBG_WORD1, DBG_WORD2 = 0x5C, 0x60, 0x64, 0x68
NWORDS = IMAGES * ACC_WORDS * 4

# A FREE AREA OF THE TILE MEMORY, AND IT MUST BE IN RANGE. The store load fills 0 to 783 with weights. The ring uses 784
# to 784 + WIN_N * 49 - 1, so with twelve windows that is 1,371. One hundred and twenty eight blocks need 128 words, so the
# base is 1,400 and the last block is 1,527, inside the 2,048 the memory holds.
#
# THE FIRST VERSION ASKED FOR 2,040 AND THE GUARD REFUSED IT: 2,040 + 128 is 2,168 and the memory holds 2,048. The ring
# was twenty five windows deep then, so only thirty nine words were free and one hundred and twenty eight blocks needed
# them. The guard is the reason this was a refusal and not a silent wrap that overwrote block zero with block thirty nine.
ENC_BASE = 1400
DEPTH = 2048
if WIN_BASE + WIN_N * WIN_BLK > DEPTH:
    raise SystemExit("WIN_N %d needs %d blocks above %d but the tile memory holds %d. Use 25 or less."
                     % (WIN_N, WIN_N * WIN_BLK, WIN_BASE, DEPTH))
if ENC_BASE + IMAGES > DEPTH:
    raise SystemExit("the encoder needs %d blocks above %d but the tile memory holds %d. Lower IMAGES."
                     % (IMAGES, ENC_BASE, DEPTH))

fd = os.open("/dev/mem", os.O_RDWR | os.O_SYNC)
pg = mmap.mmap(fd, 4096, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE, offset=0x43C00000)
rd = lambda off: struct.unpack_from("<I", pg, off)[0]
wr = lambda off, v: struct.pack_into("<I", pg, off, v)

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


def read_block(addr):
    """One tile memory word, seventy two bits, through the debug read at 0x5C and 0x60 to 0x68."""
    wr(DBG_ADDR, addr)
    time.sleep(0.00002)
    lo = rd(DBG_WORD0)
    mid = rd(DBG_WORD1)
    hi = rd(DBG_WORD2)
    return (hi & 0xFF) << 64 | mid << 32 | lo


def pack_block(scale, codes):
    """The same packing the tile memory uses: the scale in bits 7 to 0, then four bits per payload from bit 8."""
    word = int(scale) & 0xFF
    for i, c in enumerate(codes):
        word |= (int(c) & 0xF) << (8 + 4 * i)
    return word


store = load_store("stream_store.txt")
acts = open("stream_act.bin", "rb").read()
wants = [[int(x) for x in line.split()] for line in open("stream_want.txt") if line.strip()]
wants_relu = [[0 if v < 0 else v for v in row] for row in wants]

ol = Overlay("fwd.bit", download=True)
Clocks.fclk0_mhz = 100.0
print("FCLK0 %.2f MHz, build with the encoder at ENC_BASE %d" % (Clocks.fclk0_mhz, ENC_BASE))

buf = allocate(shape=(NWORDS,), dtype=np.uint32)
phys = buf.physical_address
print("RESULT buffer at physical 0x%08x, %d bytes" % (phys, NWORDS * 4))

dwr(S2MM_DMACR, 0x4)
for _ in range(1000):
    if drd(S2MM_DMACR) & 0x4 == 0:
        break
dwr(S2MM_DMACR, 0x1)
if drd(S2MM_DMASR) & 0x70:
    raise RuntimeError("the S2MM channel is in error before a transfer: status 0x%08x" % drd(S2MM_DMASR))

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
print("STORE bytes %d MATCH" % len(store))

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
wr(ENC_BASE_REG, ENC_BASE)
wr(0x04, 2)
wr(0x04, 0)
wr(0x18, WIN_BASE)

ab = allocate(shape=(len(acts),), dtype=np.uint8)
ab[:] = np.frombuffer(acts, np.uint8)
ab.flush()


def run_pass(relu_on, encode_on):
    """One whole pass. `encode_on` raises CTRL bit 3, so the collector and the encoder see the same answers the stream does."""
    wr(0x04, 2)                         # clear the engine state and its counters
    wr(0x04, 0)
    wr(0x18, WIN_BASE)
    wr(ENC_BASE_REG, ENC_BASE)
    ol.dma.sendchannel.transfer(ab)
    t = time.time()
    while ((rd(0xB8) >> 8) & 0x1F) == 0:
        if time.time() - t > 5.0:
            raise RuntimeError("the ring never gave a first window")

    ctrl = 1 | (0x4 if relu_on else 0x0) | (0x8 if encode_on else 0x0)
    t0 = time.time()
    wr(0x04, ctrl)
    while not (rd(0x08) & 0x2):
        if time.time() - t0 > 20.0:
            raise RuntimeError("no done after %.3f s, status %08x" % (time.time() - t0, rd(0x08)))
    run_time = time.time() - t0
    cycles = rd(0xA8)
    waited = rd(0xC4)

    dwr(S2MM_DMASR, 0x1000)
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
    buf.invalidate()
    res = [int(v) - (1 << 32) if int(v) & 0x80000000 else int(v) for v in np.asarray(buf)]
    return res, run_time, read_time, cycles, waited


# ---------------------------------------------------------------- 1  the reference pass, encoder off
res_raw, run_time, read_time, cycles, waited = run_pass(True, False)
ok = sum(1 for i in range(IMAGES) if res_raw[i * N:(i + 1) * N] == wants_relu[i])
print("PLAIN PASS %d of %d images match Python, %d clocks, waited %d" % (ok, IMAGES, cycles, waited))
if ok != IMAGES:
    raise SystemExit("the plain pass does not match Python, so the encoder comparison would mean nothing")
blocks_before = rd(ENC_BLOCKS)

# THE THREE VALUES MUST FIT IN THIRTY TWO BITS OR THE COMPARISON IS BETWEEN TWO DIFFERENT NUMBERS.
biggest = max(abs(v) for row in wants_relu for v in row)
print("BIGGEST answer in the fixture %d, thirty one bits hold %d" % (biggest, (1 << 31) - 1))
if biggest >= (1 << 31):
    raise SystemExit("an answer needs more than thirty one bits, so the thirty two bit stream cannot carry it exactly")

# ---------------------------------------------------------------- 2  the same pass with the encoder on
res_enc, run_time_e, read_time_e, cycles_e, waited_e = run_pass(True, True)
ok_e = sum(1 for i in range(IMAGES) if res_enc[i * N:(i + 1) * N] == wants_relu[i])
blocks = rd(ENC_BLOCKS)
flags = rd(ENC_FLAGS)
print("ENCODED PASS %d of %d images still match Python on the stream, ENC_BLOCKS %d, ENC_FLAGS 0x%08x"
      % (ok_e, IMAGES, blocks, flags))

# ---------------------------------------------------------------- 3  the blocks, against Python
fails = []
if blocks_before != 0:
    fails.append("ENC_BLOCKS was %d before the encoder was ever turned on" % blocks_before)
if ok_e != IMAGES:
    fails.append("the encoded pass changed the stream: %d of %d match" % (ok_e, IMAGES))
if blocks != IMAGES:
    fails.append("ENC_BLOCKS is %d, want %d" % (blocks, IMAGES))
if flags & 0x1:
    fails.append("a block is still waiting for the write port: ENC_FLAGS 0x%08x" % flags)
# THE FULL WIDTH COUNTERS, BECAUSE THE EIGHT BIT FIELDS IN ENC_FLAGS TRUNCATE. The first run of this script read
# ENC_FLAGS 0x2100 and reported thirty three dropped values, and there was no way to tell a true thirty three from nine
# hundred and eighty one. These three registers are the reason the second run can say what happened.
drops = rd(ENC_DROPS)
groups = rd(ENC_GROUPS)
lost = rd(ENC_LOST)
print("COUNTERS blocks %d, groups %d, drops %d values, lost %d, flags 0x%08x"
      % (blocks, groups, drops, lost, flags))
if groups + drops // 4 < IMAGES * ACC_WORDS:
    fails.append("the collector saw %d groups and refused %d, but the read out offered %d"
                 % (groups, drops // 4, IMAGES * ACC_WORDS))
if lost != 0:
    fails.append("%d blocks were overwritten before they reached the memory" % lost)

print("\nBLOCK  image  in memory           Python says           match")
for img in (0, IMAGES // 2, IMAGES - 1):
    vals = np.array(wants_relu[img], dtype=np.int64).reshape(1, 16)
    codes, sc, counters = fixp.encode(vals, "UE6M2", P_EXP, rule="nearest", two=False)
    want_word = pack_block(int(sc[0]), [int(c) for c in codes[0]])
    got_word = read_block(ENC_BASE + img)
    same = got_word == want_word
    print("        %3d   %018x  %018x  %s" % (img, got_word, want_word, "yes" if same else "NO"))
    if not same:
        fails.append("image %d: the block is %018x, Python says %018x" % (img, got_word, want_word))
    neg = sum(1 for v in wants_relu[img] if v < 0)
    if neg:
        fails.append("image %d has %d negative answers after the activation, which cannot happen" % (img, neg))

# A BLOCK OF ZEROS WOULD MATCH A MEMORY THAT WAS NEVER WRITTEN, so the block that is compared must have content.
if read_block(ENC_BASE) == 0:
    fails.append("the block at ENC_BASE is all zeros, so the comparison proves nothing")

print("\n1 ENCODER %s" % ("PASS, the block in the tile memory is the block Python makes from the same sixteen answers"
                          if not fails else "FAIL " + ", ".join(fails)))
print("2 TIMING encoder on: %d clocks, waited %d, %.0f images per second over the run"
      % (cycles_e, waited_e, IMAGES / run_time_e))
print("3 TIMING plain pass: %d clocks, waited %d, %.0f images per second over the run"
      % (cycles, waited, IMAGES / run_time))
# THE STALL COUNTER, THE ONE NUMBER BUILD 61 COULD NOT EXPLAIN. It counts clocks the read out held its address because
# the encoder's sixteen slot buffer was full. Every one of those clocks is time the encoder took from the read out and
# nothing else. It is read here, before any other pass can clear it.
stalls_e = rd(RO_STALLS)
# THE OLD LABEL SAID "of the 28 the feed offers". That 28 was a hard coded string in the print, never a measurement,
# so it put a number on the record that no build produced. It is gone. What is measured is the encoder's own clock
# count per block and the stall count, and those two decide whether the encoder is the limit.
print("4 STALLS encoder on %d clocks (%.1f us at 100 MHz), %.1f clocks per image"
      % (stalls_e, stalls_e * 0.01, stalls_e / float(IMAGES)))
print("5 READ OUT %.6f s for %d results with the encoder on" % (read_time_e, NWORDS))
