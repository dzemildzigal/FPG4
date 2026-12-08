# acc10k.py
#
# TEN THOUSAND IMAGES THROUGH ONE INFERENCE JOB. The processing system pushes the whole encoded test set into memory
# once, arms one transfer per BATCH of images, and reads the answers back out of memory. It writes no window per image,
# arms no transfer per image and waits on no deadline.
#
# WHAT ONE RUN IS. One `start` runs `img_n` images back to back: the ring hands over one window per image and the engine
# walks three layers for each. A walk is started after EVERY layer, because in model mode the walk is also how the next
# layer gets its input: the answers leave through `out_path`, the collector and the encoder turn them into a block, and the
# next layer reads that block. So each image's answers are read out of the store immediately after its own top layer, at
# address zero, and the store is reused by the next image.
#
# ONE PACKET PER BATCH, AND IT IS THE `tlast` THAT MAKES IT ONE. `out_stream` raises its last beat only on the last word of
# the last layer of the LAST image, so the direct memory access block closes its transfer at the end of the batch and the
# processing system arms once for two hundred and fifty images. The length of the packet is `BATCH * 12` words, which is a
# number the software knows before it starts.

# WHY THE BATCH IS TWO HUNDRED AND FIFTY. `0xBC` is eight bits, so two hundred and fifty five is the ceiling. The
# accumulator store is one thousand and twenty four words, and a batch of B images needs `B * 3` of them for the twelve
# wide last layer, so two hundred and fifty is safe with room and forty runs cover the whole test set.
#
# THE FILES. `store3.txt`, `desc3.txt`, `bias3.txt` come from `python/model3_board.py`. `act10k.bin` holds ten thousand
# windows of eight hundred and thirty three bytes in the order the engine eats them. `want10k.txt` holds the integer
# reference logits and `labels10k.txt` the labels.
import mmap
import os
import struct
import sys
import time

import numpy as np

from pynq import Overlay, allocate, Clocks

DEPTH = 4096
WIN_BASE, WIN_BLK, WIN_N = 304, 49, 12
ENC0_BASE = 892
N2 = 12
STRIDE = N2 // 4                  # ADDRESSES per image: twelve words is three addresses of four
REAL = 10
BATCH = int(sys.argv[1]) if len(sys.argv) > 1 else 250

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
wants = np.array([list(map(int, line.split())) for line in open("want10k.txt") if line.strip()], dtype=np.int64)
labels = np.array([int(line) for line in open("labels10k.txt") if line.strip()], dtype=np.int64)
acts = open("act10k.bin", "rb").read()
N_IMG = wants.shape[0]
if len(acts) != N_IMG * per_img:
    raise SystemExit("act10k.bin is %d bytes, want %d images of %d" % (len(acts), N_IMG, per_img))
if len(desc) != 3:
    raise SystemExit("desc3.txt holds %d entries and the model has three layers" % len(desc))

ol = Overlay("fwd.bit", download=True)
Clocks.fclk0_mhz = 100.0
print("FCLK0 %.2f MHz, %d images, %d batches of %d" % (Clocks.fclk0_mhz, N_IMG, (N_IMG + BATCH - 1) // BATCH, BATCH))

PACKET_WORDS = BATCH * N2
res_buf = allocate(shape=(N_IMG * N2,), dtype=np.uint32)
res_phys = res_buf.physical_address
# ONE BUFFER FOR THE BATCH BEING FED. A slice of the eight megabyte buffer would also work on this PYNQ version, but the
# transfer's physical address is the one thing that must not be guessed, so each batch is copied into a buffer of exactly
# its own size. Two hundred kilobytes of copy is nothing next to one arm of a two hundred and fifty image batch.
act_buf = allocate(shape=(BATCH * per_img,), dtype=np.uint8)
print("MEMORY window buffer %d bytes at 0x%08x, result buffer %d bytes at 0x%08x"
      % (act_buf.nbytes, act_buf.physical_address, res_buf.nbytes, res_phys))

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
print("STORE bytes %d MATCH" % len(store))
for layer in range(3):
    write_desc(layer, desc[layer])
print("DESCRIPTORS three, written once")

wr(0xAC, WIN_BASE)
wr(0xB0, WIN_BLK)
wr(0xB4, WIN_N)
wr(D_ACC_WORDS, STRIDE)
wr(ENC_BASE_REG, ENC0_BASE)

t_all = time.time()
clk_total = 0
clk_mark = rd(0xA8)
sent_mark = rd(0xE4)
done_imgs = 0
for start in range(0, N_IMG, BATCH):
    b = min(BATCH, N_IMG - start)
    wr(0x04, 2)
    wr(0x04, 0)
    write_bias(bias)
    wr(D_IMG_N, b)
    wr(0x18, WIN_BASE)
    # THE WINDOWS ARE ALREADY IN MEMORY, IN ORDER, FLUSHED ONCE. A batch is a slice of one buffer that was written once,
    # which is the whole point: the processing system touches eight megabytes and then only arms transfers.
    chunk = act_buf[:b * per_img]
    chunk[:] = np.frombuffer(acts[start * per_img:(start + b) * per_img], np.uint8)
    chunk.flush()
    dwr(S2MM_DMASR, 0x1000)
    dwr(S2MM_DA, res_phys + start * N2 * 4)
    dwr(S2MM_LENGTH, b * N2 * 4)
    ol.dma.sendchannel.transfer(chunk)
    t0 = time.time()
    wr(0x04, 1 | 0x20)
    while True:
        st = drd(S2MM_DMASR)
        if st & 0x1000:
            if st & 0x70:
                raise RuntimeError("batch at image %d failed: status 0x%08x, done %08x, ro_sent %d"
                                   % (start, st, rd(0x08), rd(0xE4)))
            break
        if time.time() - t0 > 30.0:
            raise RuntimeError("batch at image %d: no completion after %.1f s, status %08x, done %08x, ro_sent %d"
                               % (start, time.time() - t0, st, rd(0x08), rd(0xE4)))
    ol.dma.sendchannel.wait()
    # BOTH READINGS ARE FREE RUNNING SINCE THE LAST CLEAR, SO THE BATCH'S OWN NUMBERS ARE THE DIFFERENCES. Printed raw they
    # looked like a batch that took three milliseconds and sent half a million words, which is a reading nobody can check.
    # `0xA8` IS THE CLOCKS OF THE LAST RUN AND IT IS CLEARED AT EVERY START, so each batch's own reading is already the
    # batch and the total is their sum. `0xE4` is the opposite: it counts since the last clear, so its per batch number is
    # a difference. Getting these two backwards printed a batch that took no clocks at all.
    clk_batch = rd(0xA8)
    sent_now  = rd(0xE4)
    clk_total += clk_batch
    done_imgs += b
    # `ro_sent` IS THE ONE NUMBER THAT PROVES THE PACKET WAS THE WHOLE BATCH, and the walk sends every layer's words, so a
    # batch of B images sends B * (64 + 64 + 12) of them. The packet itself is B * 12, because only the last layer reaches
    # the stream. Both are printed, because a walk that stopped walking shows in the first and not in the second.
    print("BATCH images %d to %d done in %.3f s, packet %d words, walk words %d, clocks %d"
          % (start, start + b - 1, time.time() - t0, b * STRIDE * 4,
             (sent_now - sent_mark) - b * STRIDE * 4, clk_batch))
    sent_mark = sent_now

res_buf.invalidate()
raw = np.asarray(res_buf).astype(np.int64)
out = np.where(raw & 0x80000000, raw - (1 << 32), raw).reshape(N_IMG, N2)

bad = np.argwhere(out[:done_imgs] != wants[:done_imgs])
pred = out[:done_imgs, :REAL].argmax(axis=1)
hit = int((pred == labels[:done_imgs]).sum())
print("")
print("LOGITS %d of %d values exact, %d wrong" % (out[:done_imgs].size - bad.shape[0], out[:done_imgs].size, bad.shape[0]))
for i, j in bad[:8]:
    print("  image %d column %d: got %d, Python says %d" % (i, j, out[i, j], wants[i, j]))
print("ACCURACY %d of %d correct, %.2f percent" % (hit, done_imgs, 100.0 * hit / done_imgs))
print("COUNTERS blocks %d, groups %d, drops %d, lost %d, flags 0x%08x, stalls %d"
      % (rd(ENC_BLOCKS), rd(ENC_GROUPS), rd(ENC_DROPS), rd(ENC_LOST), rd(ENC_FLAGS), rd(RO_STALLS)))
print("TIMING %d clocks of arithmetic, %.1f images per second of arithmetic, %.1f s wall"
      % (clk_total, done_imgs / (clk_total / 100e6), time.time() - t_all))
print("")
print("1 FULL TEST SET %s" % ("PASS, every logit exact and %d of %d classified correctly" % (hit, done_imgs)
                               if bad.shape[0] == 0 else "FAIL, %d logits differ" % bad.shape[0]))
