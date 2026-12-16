# run3b.py
#
# A BATCH OF TWELVE IMAGES IN ONE RUN, ONE PACKET OF ONE HUNDRED AND FORTY FOUR WORDS.
#
# WHAT CHANGED IN THE RTL FOR THIS. Three things, and only one of them was new logic:
#
#   1  `fwd_top` handed `out_stream` an image count of one in model mode. It now hands over `img_n`, so the stream walks
#      `img_n * acc_words` addresses flat and raises its last beat once, on the last address of the last image.
#   2  `run_sel` gave `acc_words` in WORDS. `out_stream` counts ADDRESSES, four words each, so a three address layer was
#      asked for twelve and read three times past its answers. It now gives `ac_stride` as it stands.
#   3  `fwd_engine` held the per image answer offset at zero in model mode, because the read out used to run after every
#      image. It now steps by `acc_words` per image, so image i's answers sit at `i * acc_words` and the flat walk reads
#      exactly those.
#
# WHY TWELVE AND NOT SIXTEEN. The ring holds twelve windows of forty nine blocks and the answers take three addresses
# each, so twelve images need thirty six addresses of the activation copy and thirty six is well inside it. Sixteen would
# also fit in the answers, but it would ask the ring to hold more windows than it has slots and lean on the credits on the
# first batch run. Twelve is the largest batch that asks the ring for nothing new.
#
# THE PROCESSING SYSTEM'S WORK PER RUN IS NOW ONE WINDOW TRANSFER, ONE ARM AND ONE WAIT, INSTEAD OF TWELVE OF EACH.
import ctypes
import mmap
import os
import sys
import struct
import time

import numpy as np

from pynq import Overlay, allocate, Clocks

DEPTH = 4096
WIN_BASE, WIN_BLK, WIN_N = 304, 49, 12
ENC0_BASE = 892
N2 = 12
BATCH = int(sys.argv[1]) if len(sys.argv) > 1 else 12
REAL = 10

D_IMG_N, D_ACC_WORDS = 0xBC, 0xC0
DESC_IDX, DESC_DATA = 0x24, 0x28
ENC_BASE_REG, ENC_BLOCKS, ENC_FLAGS = 0xE8, 0xEC, 0xF0
ENC_DROPS, ENC_GROUPS, ENC_LOST = 0xF4, 0xF8, 0xFC
RO_STALLS = 0x90
BIAS_ADDR, BIAS_DATA0, BIAS_STROBE = 0x80, 0x84, 0xA4

fd = os.open("/dev/mem", os.O_RDWR | os.O_SYNC)
pg = mmap.mmap(fd, 4096, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE, offset=0x43C00000)
# 32-BIT STORES, NOT `struct.pack_into`. Measured on the board (2026-12-16): `struct.pack_into("<I", ...)` compiles to
# byte stores on this ARM, and each byte reaches the AXI-Lite slave as its own write (five handshakes for one Python
# store). A ctypes c_uint32 store is one 32-bit write.
pg32 = (ctypes.c_uint32 * 1024).from_buffer(pg)
rd = lambda off: int(pg32[off >> 2])
def wr(off, v):
    pg32[off >> 2] = v & 0xFFFFFFFF

dm = mmap.mmap(fd, 0x10000, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE, offset=0x40400000)
dm32 = (ctypes.c_uint32 * (0x10000 // 4)).from_buffer(dm)
drd = lambda off: int(dm32[off >> 2])
def dwr(off, v):
    dm32[off >> 2] = v & 0xFFFFFFFF

S2MM_DMACR, S2MM_DMASR, S2MM_DA, S2MM_LENGTH = 0x30, 0x34, 0x48, 0x58
per_img = WIN_BLK * 17


def load_store(path):
    out = bytearray()
    last = -1
    for line in open(path):
        v = [int(x) for x in line.split()]
        if len(v) < 18:
            continue
        if v[0] != last + 1:
            raise SystemExit("the store file jumps from block %d to %d" % (last, v[0]))
        last = v[0]
        out += bytes(v[2:18])
        out.append(v[1])
    if last + 1 != DEPTH:
        raise SystemExit("the store holds %d blocks, the memory holds %d" % (last + 1, DEPTH))
    return bytes(out)


def write_desc(layer, words):
    for w, val in enumerate(words):
        wr(DESC_IDX, (w << 4) | layer)
        wr(DESC_DATA, val & 0xFFFFFFFF)


def write_bias(lines):
    for line in lines:
        f = [int(x) for x in line.split()]
        vals = f[1:5]
        while len(vals) < 4:
            vals.append(0)
        wr(BIAS_ADDR, f[0])
        for k, v in enumerate(vals):
            v &= (1 << 48) - 1
            wr(BIAS_DATA0 + 8 * k, v & 0xFFFFFFFF)
            wr(BIAS_DATA0 + 8 * k + 4, (v >> 32) & 0xFFFF)
        wr(BIAS_STROBE, 1)


store = load_store("store3.txt")
desc = [[int(x, 16) for x in line.split()] for line in open("desc3.txt") if line.strip()]
bias = [line for line in open("bias3.txt") if line.strip()]
acts = open("act3.bin", "rb").read()[:BATCH * per_img]
wants = np.array([list(map(int, line.split())) for line in open("want3.txt") if line.strip()], dtype=np.int64)
wants = wants[:BATCH]
if len(acts) != BATCH * per_img:
    raise SystemExit("act3.bin is short: %d bytes for %d images" % (len(acts), BATCH))

ol = Overlay("fwd.bit", download=True)
Clocks.fclk0_mhz = 100.0
print("FCLK0 %.2f MHz, batch of %d images in one run" % (Clocks.fclk0_mhz, BATCH))

# THE STRIDE MUST COME FROM THE LAST LAYER, AND IT WAS TAKEN FROM LAYER ONE. The descriptor file holds three words per
# layer, so layer two's third word is index eight and not index five. Word five is layer ONE's stride, which is sixteen
# addresses where layer two is three, so the packet was armed for sixty four words per image instead of twelve and the rows
# were unpacked sixty four wide: measured on silicon, image zero matched and every image after it read nought.
WORDS = open("desc3.txt").read().split()
STRIDE = (int(WORDS[8], 16) >> 22) & 0x3FF
if STRIDE * 4 != N2:
    raise SystemExit("the last layer's stride is %d addresses, which is %d words against the %d the model has"
                     % (STRIDE, STRIDE * 4, N2))
PACKET_WORDS = BATCH * STRIDE * 4          # four words per address, and N2 words per image, exactly
PACKET_BYTES = PACKET_WORDS * 4
res_buf = allocate(shape=(PACKET_WORDS,), dtype=np.uint32)
res_phys = res_buf.physical_address

dwr(S2MM_DMACR, 0x4)
for _ in range(1000):
    if drd(S2MM_DMACR) & 0x4 == 0:
        break
dwr(S2MM_DMACR, 0x1001)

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
for layer in range(3):
    write_desc(layer, desc[layer])
print("DESCRIPTORS three, written once")

wr(0xAC, WIN_BASE)
wr(0xB0, WIN_BLK)
wr(0xB4, WIN_N)
wr(D_IMG_N, BATCH)
wr(D_ACC_WORDS, STRIDE)          # ADDRESSES: twelve words is three addresses
wr(ENC_BASE_REG, ENC0_BASE)

wr(0x04, 2)
wr(0x04, 0)
write_bias(bias)
ab = allocate(shape=(len(acts),), dtype=np.uint8)
ab[:] = np.frombuffer(acts, np.uint8)
ab.flush()
wr(0x18, WIN_BASE)
ol.dma.sendchannel.transfer(ab)
t = time.time()
while ((rd(0xB8) >> 8) & 0x1F) == 0:
    if time.time() - t > 5.0:
        raise RuntimeError("the ring never gave a first window")

dwr(S2MM_DMASR, 0x1000)
dwr(S2MM_DA, res_phys)
dwr(S2MM_LENGTH, PACKET_BYTES)
print("ARMED one packet of %d words for %d images, before the start" % (PACKET_WORDS, BATCH))

print("BEFORE start: blocks %d groups %d ring state 0x%08x" % (rd(ENC_BLOCKS), rd(ENC_GROUPS), rd(0xB8)))
t0 = time.time()
wr(0x04, 1 | 0x20)
while True:
    st = drd(S2MM_DMASR)
    if st & 0x1000:
        if st & 0x70:
            raise RuntimeError("batch failed: status 0x%08x, ro_sent %d" % (st, rd(0xE4)))
        break
    if time.time() - t0 > 30.0:
        raise RuntimeError("no completion after %.1f s, status %08x, done %08x, ro_sent %d"
                           % (time.time() - t0, st, rd(0x08), rd(0xE4)))
elapsed = time.time() - t0
cycles = rd(0xA8)
waited = rd(0xC4)
ol.dma.sendchannel.wait()

res_buf.invalidate()
res = np.array([int(v) - (1 << 32) if int(v) & 0x80000000 else int(v) for v in np.asarray(res_buf)],
               dtype=np.int64).reshape(BATCH, STRIDE * 4)

real = slice(0, REAL)
ok = np.all(res[:, real] == wants[:, real], axis=1)
n_ok = int(ok.sum())
pad_ok = int(np.all(res[:, 10:] == 0, axis=1).sum())
print("")
print("AT COMPLETION: done 0x%08x, blocks %d, groups %d, ro_sent %d, ran %d clocks"
      % (rd(0x08), rd(ENC_BLOCKS), rd(ENC_GROUPS), rd(0xE4), rd(0xA8)))
print("RO SENT %d words, packet %d" % (rd(0xE4), PACKET_WORDS))
# WHERE THE CLOCKS GO. 0xA8 is the whole run, and three counters split it.
# THE WHOLE RUN IN CLOCKS, MEASURED AT THE WALL AND NOT READ FROM A COUNTER. `0xA8` counts ARITHMETIC clocks only, so the
# difference between this number and `0xA8` is exactly the part a second bank could hide: the read outs and the boundaries.
_wall = elapsed * Clocks.fclk0_mhz * 1e6 / BATCH
print("OVERHEAD arithmetic %d, wall %d, not arithmetic %d clocks per image"
      % (rd(0xA8) // BATCH, int(_wall), int(_wall) - rd(0xA8) // BATCH))
# THE SPLIT OF THE PART THAT IS NOT ARITHMETIC. `0xC8` counts clocks between two runs and `0xCC` the subset with nothing
# pending at all, so the difference is a boundary that waited for a real dependency and the second number is a boundary
# that waited for nothing.
print("SPLIT idle %d, of which nothing pending %d, walked %d addresses per image"
      % (rd(0xC8) // BATCH, rd(0xCC) // BATCH, 16 + 16 + 3))
print("BATCH PASS %d of %d images match Python, %d clocks, waited %d, %.3f s wall"
      % (n_ok, BATCH, cycles, waited, elapsed))
print("PADDING the two padded columns answer zero on %d of %d images" % (pad_ok, BATCH))
print("COUNTERS blocks %d, groups %d, drops %d, lost %d, flags 0x%08x, stalls %d"
      % (rd(ENC_BLOCKS), rd(ENC_GROUPS), rd(ENC_DROPS), rd(ENC_LOST), rd(ENC_FLAGS), rd(RO_STALLS)))
print("")
for k in range(BATCH):
    print("  image %2d got %s" % (k, res[k].tolist()))
    print("           want %s" % (wants[k].tolist()))
print("RAW_ACC 0x6C %d 0x70 %d" % (rd(0x6C), rd(0x70)))
print("ACC STATS 0x74 0x%08x -> max %d, count %d, fires %d" % (rd(0x74), (rd(0x74)>>24)&0xFF, (rd(0x74)>>16)&0xFF, (rd(0x74)>>8)&0xFF))
print("DBG 5C 0x%08x 60 0x%08x 64 0x%08x 68 0x%08x 44 0x%08x" % (rd(0x5C), rd(0x60), rd(0x64), rd(0x68), rd(0x44)))
print("ENC_BLOCKS after the run %d, GROUPS %d, WNS regs flags 0x%08x" % (rd(ENC_BLOCKS), rd(ENC_GROUPS), rd(ENC_FLAGS)))
# WHICH ENCODER BLOCKS ACTUALLY LANDED. A block that never landed leaves the store's previous contents in place, so a dump
# of the four blocks of each layer says which layer failed instead of leaving it to inference.
for _a in range(892, 900):
    wr(0x5C, _a)
    time.sleep(0.001)
    # 0x60 IS THE LOW HALF OF THE STORE WORD, 0x64 THE HIGH HALF, 0x68 THE SCALE. 0x5C only latches the address and echoes it.
    _w0 = rd(0x60); _w1 = rd(0x64); _w2 = rd(0x68)
    print("LANDED block %d: low %08x high %08x scale %d" % (_a, _w0, _w1, _w2 & 0xFF))
print("1 BATCH OF TWELVE %s" % ("PASS" if n_ok == BATCH and pad_ok == BATCH else "FAIL"))
