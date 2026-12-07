# acc3.py
#
# THE ACCURACY OF THE REAL MODEL ON SILICON: 784-64-64-10 over the whole MNIST test set.
#
# ONE IMAGE PER RUN, WITH THE PACKET ARMED BEFORE THE START. This uses only machinery that already answered one hundred
# and twenty eight of one hundred and twenty eight on three layers:
#
#   one run = one image, `0xBC` written with one                       the two layer script ran one image per read out
#   one packet of twelve words, armed before `CTRL` bit 0              enc_run2 arms before it starts, always
#   completion on the packet's LENGTH                                  measured: twelve word packets complete this way
#
# THE DEADLINE THAT KILLED THE BATCHED VERSIONS IS GONE HERE. With one image per run the packet is armed once, before the
# engine starts, so nothing has to be ready within nine microseconds of anything. What the run costs is the feeding:
# one window of eight hundred and thirty three bytes per image, measured at about seven milliseconds, so ten thousand
# images is about seventy seconds of a processing system that is the pacer by design.
#
# THE STORE, THE DESCRIPTORS AND THE RING ARE WRITTEN ONCE. Per run: the clear, the bias, the window, the arm and the
# start. `clr` resets the accumulator banks, the bias banks and the output registers, which is why the bias is rewritten
# every image: thirty five words is cheaper than a wrong answer with no name.
#
# NOTHING HERE READS A COUNTER TO DECIDE THAT A PACKET ARRIVED. The channel's own completion flag decides. `ro_sent` is
# printed once at the end and is not a proof of anything: on build 79 it read twelve while the channel never completed,
# and on the same build a standalone arming test showed the channel waiting for data with `DMASR 0x00000000`. A counter
# that says words were sent does not say the transfer ended.
import mmap
import os
import struct
import time

import numpy as np

from pynq import Overlay, allocate, Clocks

DEPTH = 4096
WIN_BASE, WIN_BLK, WIN_N = 304, 49, 12
ENC0_BASE = 892
N2 = 12
ACC_WORDS = N2           # the two layer script wrote sixteen for a sixteen wide layer, one per answer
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
            raise SystemExit("the store file jumps from block %d to %d, the bridge writes sequentially" % (last, v[0]))
        last = v[0]
        out += bytes(v[2:18])
        out.append(v[1])
    if last + 1 != DEPTH:
        raise SystemExit("the store holds %d blocks and the memory holds %d" % (last + 1, DEPTH))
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
if labels.size != N_IMG:
    raise SystemExit("labels10k.txt holds %d labels for %d images" % (labels.size, N_IMG))
if len(acts) != N_IMG * per_img:
    raise SystemExit("act10k.bin holds %d bytes, want %d images of %d" % (len(acts), N_IMG, per_img))
if len(desc) != 3:
    raise SystemExit("desc3.txt holds %d entries and the model has three layers" % len(desc))

ol = Overlay("fwd.bit", download=True)
Clocks.fclk0_mhz = 100.0
print("FCLK0 %.2f MHz, %d images, one run per image" % (Clocks.fclk0_mhz, N_IMG))

res_buf = allocate(shape=(N2,), dtype=np.uint32)
res_phys = res_buf.physical_address
act_buf = allocate(shape=(per_img,), dtype=np.uint8)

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
wr(D_IMG_N, 1)
wr(D_ACC_WORDS, ACC_WORDS)
wr(ENC_BASE_REG, ENC0_BASE)

PACKET_BYTES = N2 * 4
out = np.zeros((N_IMG, N2), dtype=np.int64)
t_all = time.time()
clk_total = 0
for i in range(N_IMG):
    wr(0x04, 2)
    wr(0x04, 0)
    write_bias(bias)
    act_buf[:] = np.frombuffer(acts[i * per_img:(i + 1) * per_img], np.uint8)
    act_buf.flush()
    wr(0x18, WIN_BASE)
    ol.dma.sendchannel.transfer(act_buf)
    t = time.time()
    while ((rd(0xB8) >> 8) & 0x1F) == 0:
        if time.time() - t > 2.0:
            raise RuntimeError("image %d: the ring never gave a window" % i)

    dwr(S2MM_DMASR, 0x1000)
    dwr(S2MM_DA, res_phys)
    dwr(S2MM_LENGTH, PACKET_BYTES)
    t0 = time.time()
    wr(0x04, 1 | 0x20)
    while True:
        st = drd(S2MM_DMASR)
        if st & 0x1000:
            if st & 0x70:
                raise RuntimeError("image %d: status 0x%08x" % (i, st))
            break
        if time.time() - t0 > 2.0:
            raise RuntimeError("image %d: no completion, status %08x, done %08x, ro_sent %d"
                               % (i, st, rd(0x08), rd(0xE4)))
    ol.dma.sendchannel.wait()
    res_buf.invalidate()
    v = np.asarray(res_buf[:N2]).astype(np.int64)
    out[i] = np.where(v & 0x80000000, v - (1 << 32), v)
    clk_total += rd(0xA8)
    if (i + 1) % 500 == 0:
        hit = int((out[:i + 1, :REAL].argmax(axis=1) == labels[:i + 1]).sum())
        print("IMAGE %d of %d, %d correct so far, %.1f s" % (i + 1, N_IMG, hit, time.time() - t_all))

bad = np.argwhere(out != wants)
n_bad = int(bad.shape[0])
pred = out[:, :REAL].argmax(axis=1)
hit = int((pred == labels).sum())
print("")
print("LOGITS %d of %d values exact, %d wrong" % (out.size - n_bad, out.size, n_bad))
for i, j in bad[:8]:
    print("  image %d column %d: got %d, Python says %d" % (i, j, out[i, j], wants[i, j]))
print("ACCURACY %d of %d correct, %.2f percent" % (hit, N_IMG, 100.0 * hit / N_IMG))
print("COUNTERS blocks %d, groups %d, drops %d, lost %d, flags 0x%08x, stalls %d"
      % (rd(ENC_BLOCKS), rd(ENC_GROUPS), rd(ENC_DROPS), rd(ENC_LOST), rd(ENC_FLAGS), rd(RO_STALLS)))
print("TIMING %d clocks of arithmetic, %.1f images per second of arithmetic, %.1f s wall"
      % (clk_total, N_IMG / (clk_total / 100e6), time.time() - t_all))
print("")
print("1 FULL TEST SET %s" % ("PASS, every logit exact and %d of %d classified correctly" % (hit, N_IMG)
                               if n_bad == 0 else "FAIL, %d logits differ" % n_bad))
