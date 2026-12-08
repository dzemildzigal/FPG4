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
rd = lambda off: struct.unpack_from("<I", pg, off)[0]
wr = lambda off, v: struct.pack_into("<I", pg, off, v)

dm = mmap.mmap(fd, 0x10000, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE, offset=0x40400000)
drd = lambda off: struct.unpack_from("<I", dm, off)[0]
dwr = lambda off, v: struct.pack_into("<I", dm, off, v)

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

STRIDE = (int(open("desc3.txt").read().split()[5], 16) >> 22) & 0x3FF
PACKET_WORDS = BATCH * STRIDE * 4          # four words per address, whatever the layer's stride says
PACKET_BYTES = PACKET_WORDS * 4
res_buf = allocate(shape=(PACKET_WORDS,), dtype=np.uint32)
res_phys = res_buf.physical_address
# A SECOND BUFFER FOR THE SECOND READ, because the first one is exactly one packet long and a read that writes past it
# would corrupt the next allocation silently.
res2 = allocate(shape=(64,), dtype=np.uint32)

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
wr(D_ACC_WORDS, STRIDE)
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

# THE MODEL RUN, exactly as run3b does it, so the store holds exactly what a batch leaves behind.
dwr(S2MM_DMASR, 0x1000)
dwr(S2MM_DA, res_phys)
dwr(S2MM_LENGTH, PACKET_BYTES)
wr(0x04, 1 | 0x20)
t0 = time.time()
while True:
    st = drd(S2MM_DMASR)
    if st & 0x1000:
        break
    if time.time() - t0 > 30.0:
        raise RuntimeError("the model run never completed, status %08x" % st)
ol.dma.sendchannel.wait()
print("MODEL RUN done, ro_sent %d, write max %d count %d"
      % (rd(0xE4), (rd(0x74) >> 24) & 0xFF, (rd(0x74) >> 16) & 0xFF))
res_buf.invalidate()
first = np.array([int(v) - (1 << 32) if int(v) & 0x80000000 else int(v) for v in np.asarray(res_buf)][:N2],
                 dtype=np.int64)
print("MODEL READ OUT  %s" % first.tolist())

# THE SAME STORE, READ THROUGH THE OTHER PATH. `model_en` is now zero, so the read out starts on the register write to
# 0xDC and walks `0xC0` addresses - the path `PLAIN PASS` proves on silicon every build. If this shows the logits and the
# model mode read out showed the bias, the store is good and the fault is in the model mode read out alone.
# NO CLEAR HERE. The first version cleared, which resets the engine and the counters, and that confounded the answer:
# with the clear in, a zero reading could belong to the read out or to a store that had been emptied by the clear.
wr(0x04, 0)
wr(0xC0, STRIDE)
wr(0xBC, 1)
dwr(S2MM_DMASR, 0x1000)
dwr(S2MM_DA, res2.physical_address)
dwr(S2MM_LENGTH, STRIDE * 4 * 4)
wr(0xDC, 1)
t0 = time.time()
while True:
    st = drd(S2MM_DMASR)
    if st & 0x1000:
        break
    if time.time() - t0 > 10.0:
        raise RuntimeError("the plain read out never completed, status %08x, ro_sent %d" % (st, rd(0xE4)))
ol.dma.sendchannel.wait()
res_buf.invalidate()
res2.invalidate()
second = np.array([int(v) - (1 << 32) if int(v) & 0x80000000 else int(v)
                   for v in np.asarray(res2)[:STRIDE * 4]], dtype=np.int64)
print("PLAIN READ OUT  %s" % second.tolist())
print("PYTHON WANTS    %s" % np.asarray(wants)[0][:N2].tolist())
if np.array_equal(second[:REAL], np.asarray(wants)[0][:REAL]):
    print("1 STORE GOOD: the plain read out returns the logits, so the accumulator holds them and the model mode read out is the fault")
else:
    print("1 STORE EMPTY: the plain read out returns %s, so the accumulator does not hold the answers" % second[:4].tolist())
