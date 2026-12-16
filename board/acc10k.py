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

# WHY THE BATCH IS NOW THE WHOLE TEST SET. `0xBC` was eight bits, so two hundred and fifty five images was the ceiling and
# forty one transfers were the floor. Build 94 makes the image count sixteen bits, so ONE transfer carries ten thousand
# images and the processing system costs one setup instead of forty one. The accumulator store is one thousand and twenty
# four words and is not the limit, because in model mode every image writes its answers at address zero and the walk empties
# them before the next image's arithmetic commits.
#
# THE FILES. `store3.txt`, `desc3.txt`, `bias3.txt` come from `python/model3_board.py`. `act10k.bin` holds ten thousand
# windows of eight hundred and thirty three bytes in the order the engine eats them. `want10k.txt` holds the integer
# reference logits and `labels10k.txt` the labels.
import ctypes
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
# THE BATCH IS A MULTIPLE OF EIGHT, AND THAT IS NOT A PREFERENCE. One image is 833 bytes of activation window, and the DMA
# channel refuses to start a transfer whose address is not aligned to eight bytes. The start of a batch is `images * 833`
# bytes into the staged buffer, so 833 and eight are coprime and the batch size carries the alignment: 248 images is
# 206,584 bytes, which is eight times 25,823.
BATCH = int(sys.argv[1]) if len(sys.argv) > 1 else 10000
# HOW MANY IMAGES TO RUN, ZERO FOR ALL OF THEM. A smoke test limits the images, so the first run of a new bitstream costs
# a second instead of a minute.
LIMIT = int(sys.argv[2]) if len(sys.argv) > 2 else 0

# THE ALIGNMENT RULE ONLY BITES WHEN THERE IS MORE THAN ONE BATCH. One image is 833 bytes of window, and the feed channel
# refuses a transfer whose start address is not eight byte aligned, so every batch after the first needs a batch size that
# is a multiple of eight (833 and eight are coprime). The first batch starts at the buffer's own page aligned address, which
# is why a limit of a hundred images and one batch is legal.
if BATCH % 8:
    raise SystemExit("the batch is %d images and it must be a multiple of 8, because one image is 833 bytes and the feed "
                     "channel needs an eight byte aligned start" % BATCH)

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
# THE OTHER DIRECTION IS WRITTEN BY HAND. `sendchannel.transfer` copies nothing, but it is a Python call per batch on top of
# the two register writes it makes, and the activation buffer is ONE buffer now, so the source address is arithmetic.
MM2S_DMACR, MM2S_DMASR, MM2S_SA, MM2S_LENGTH = 0x00, 0x04, 0x18, 0x28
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
if 0 < LIMIT < N_IMG:
    N_IMG = LIMIT
    acts = acts[:N_IMG * per_img]
    wants = wants[:N_IMG]
    labels = labels[:N_IMG]
if len(desc) != 3:
    raise SystemExit("desc3.txt holds %d entries and the model has three layers" % len(desc))

# THE CHANNELS ARE HALTED BEFORE THE BITSTREAM IS RELOADED, AND THE RELOAD IS NOT OPTIONAL.
#
# Two separate facts, both measured today. Loading a bitstream while a transfer is in flight wedges the processing system's
# AXI port and the recovery is a power cycle, so the channels are halted first and the reload is safe. And a run that was
# cut short leaves the DMA bridge holding half a packet: the sink stops accepting bytes and every later run reads zeros. That
# poisoned state survives the register clear, and the only thing that clears it is the bitstream reload. Measured: the same
# script with the reload removed gave 3 of 120,000 logits exact, with the reload the same script gave 120,000.
dwr(MM2S_DMACR, 0x0)
dwr(S2MM_DMACR, 0x0)
ol = Overlay("fwd.bit", download=True)
Clocks.fclk0_mhz = 100.0
print("FCLK0 %.2f MHz, %d images, %d batches of %d" % (Clocks.fclk0_mhz, N_IMG, (N_IMG + BATCH - 1) // BATCH, BATCH))

PACKET_WORDS = BATCH * N2
res_buf = allocate(shape=(N_IMG * N2,), dtype=np.uint32)
res_phys = res_buf.physical_address
# ONE BUFFER FOR THE WHOLE TEST SET, FILLED ONCE. It used to be one buffer per batch, refilled and flushed inside the loop,
# and the measurement says what that cost: 0.069 s of the 0.443 s wall was the processing system copying activations it had
# already read from disk. The buffer is 8.33 MB and the board has 512, so the copy happens once and every batch is an
# offset into it.
act_buf = allocate(shape=(N_IMG * per_img,), dtype=np.uint8)
print("MEMORY window buffer %d bytes at 0x%08x, result buffer %d bytes at 0x%08x"
      % (act_buf.nbytes, act_buf.physical_address, res_buf.nbytes, res_phys))
act_buf[:] = np.frombuffer(acts, np.uint8)
act_buf.flush()
print("ACTIVATIONS %d bytes staged once at 0x%08x" % (act_buf.nbytes, act_buf.physical_address))

# NO CORE RESET ANYWHERE. A core reset of one channel stops the other one as well, and that is what hung the first attempt at
# this run: the S2MM channel went back to halted, nothing wrote the answers to memory, the read out had nowhere to send, and
# the engine waited for a walk that could not finish. Both channels are only ever asked to run.
dwr(MM2S_DMACR, 0x1001)
dwr(S2MM_DMACR, 0x1001)
print("DMA MM2S 0x%08x / 0x%08x, S2MM 0x%08x / 0x%08x"
      % (drd(MM2S_DMACR), drd(MM2S_DMASR), drd(S2MM_DMACR), drd(S2MM_DMASR)))

wr(0x04, 2)
wr(0x04, 0)
wr(0xB4, 0)
sb = allocate(shape=(len(store),), dtype=np.uint8)
sb[:] = np.frombuffer(store, np.uint8)
sb.flush()
# THE STORE LOAD GOES THROUGH THE DRIVER'S OWN CHANNEL, as it always has. Writing its three registers by hand put five times
# the store into the memory: the bridge counted twenty three thousand blocks where the file holds four thousand, which is
# the one thing this guard exists to catch.
ol.dma.sendchannel.transfer(sb)
ol.dma.sendchannel.wait()
sb.freebuffer()
if rd(0x50) != len(store):
    raise SystemExit("the store load is %d bytes, the model has %d" % (rd(0x50), len(store)))
print("STORE bytes %d MATCH" % len(store))
for layer in range(3):
    write_desc(layer, desc[layer])
print("DESCRIPTORS three, written once")
# THE BIAS IS THE SAME FOR EVERY BATCH, so it is written here and not inside the loop. It was written inside, and that was
# seventy one register accesses per batch out of about eighty: the measurement put 0.158 s of a 0.443 s wall in register
# work, and most of it was rewriting constants.
write_bias(bias)
print("BIAS %d words, written once" % len(bias))

wr(0xAC, WIN_BASE)
wr(0xB0, WIN_BLK)
wr(0xB4, WIN_N)
wr(D_ACC_WORDS, STRIDE)
wr(ENC_BASE_REG, ENC0_BASE)

t_all = time.time()
t_copy_all = 0.0
t_fed_all = 0.0
clk_total = 0
clk_mark = rd(0xA8)
sent_mark = rd(0xE4)
done_imgs = 0
for start in range(0, N_IMG, BATCH):
    b = min(BATCH, N_IMG - start)
    wr(0x04, 2)
    wr(0x04, 0)
    # THE CLEAR RESETS THE RING, so its base is written after every clear. It is one access and it was in the loop for a
    # reason; only the bias left the loop.
    wr(0x18, WIN_BASE)
    wr(D_IMG_N, b)
    # THE WINDOWS ARE ALREADY IN MEMORY, IN ORDER, FLUSHED ONCE. A batch is a slice of one buffer that was written once,
    # which is the whole point: the processing system touches eight megabytes and then only arms transfers.
    # NO COPY AND NO FLUSH INSIDE THE LOOP. The batch is an offset into the one buffer, and the flush happened once.
    t_copy = 0.0
    dwr(S2MM_DMASR, 0x1000)
    dwr(S2MM_DA, res_phys + start * N2 * 4)
    dwr(S2MM_LENGTH, b * N2 * 4)
    # A SLICE OF A `PynqBuffer` IS ITSELF A `PynqBuffer` WITH ITS OWN PHYSICAL ADDRESS, measured: a slice at 2500 into a
    # buffer at 0x1584c000 reports 0x1584c9c4. So the driver's own channel takes the batch straight out of the one staged
    # buffer and nothing is copied. Writing the three channel registers by hand instead made the transfer never complete,
    # and the reason was not found: the channel sat with run set and no completion and no error.
    # THE FEED IS ARMED THROUGH THE DRIVER, AND THE TWO REGISTER WRITES IT MAKES ARE NOT ENOUGH. Writing the start address
    # and the length by hand never started a transfer: the channel sat with run set, no completion, no error, and the same
    # three writes through the driver work. What the driver does that is not those two writes was not found, so the driver
    # keeps the arming and only its sleeping wait was replaced.
    t_a0 = time.time()
    ol.dma.sendchannel.transfer(act_buf[start * per_img:(start + b) * per_img])
    t_arm = time.time() - t_a0
    t0 = time.time()
    wr(0x04, 1 | 0x20)
    while True:
        st = drd(S2MM_DMASR)
        if st & 0x1000:
            if st & 0x70:
                # A BRIDGE FAILURE MUST NAME ITSELF IN ONE LINE, because it is intermittent: build 96 lost one full run
                # to `S2MM_DMASR 0x5011` (halted, internal error, completion and error IRQ) after 1540 words of a packet
                # that asked for 120,000, and the next invocation ran all ten thousand images exact. The four numbers
                # that separate an engine that stopped from a bridge that stopped are the engine's done, the words sent,
                # the flags, and whether the out walker is still running.
                raise RuntimeError("batch at image %d failed: S2MM status 0x%08x, done %08x, ro_sent %d, "
                                   "flags 0x%08x, ro state 0x%08x, engine state 0x%08x, busy %d, img_n %d"
                                   % (start, st, rd(0x08), rd(0xE4), rd(ENC_FLAGS), rd(0xE0), rd(0x44),
                                      rd(0x08) & 1, rd(0xBC)))
            break
        if time.time() - t0 > 20.0:
            # A HANG MUST NAME ITSELF. Every register that could explain a stopped run is printed, once, and then the script
            # stops: the engine state, the ring state, the two counters that say the engine was idle, the encoder, and the
            # feed channel on both sides.
            print("HANG batch at image %d, %.1f s" % (start, time.time() - t0))
            print("  S2MM status 0x%08x  MM2S status 0x%08x" % (st, drd(MM2S_DMASR)))
            print("  engine state 0x%08x, done 0x%08x, ro_sent %d, ro state 0x%08x" % (rd(0x44), rd(0x08), rd(0xE4), rd(0xE0)))
            print("  ring state 0x%08x, base 0x%08x, blk %d, n %d" % (rd(0xB8), rd(0xAC), rd(0xB0), rd(0xB4)))
            print("  img_n %d, acc_words %d, idle %d, noreq %d, waited %d" % (rd(0xBC), rd(0xC0), rd(0xC8), rd(0xCC), rd(0xC4)))
            print("  enc blocks %d, groups %d, drops %d, lost %d, flags 0x%08x, stalls %d"
                  % (rd(ENC_BLOCKS), rd(ENC_GROUPS), rd(ENC_DROPS), rd(ENC_LOST), rd(ENC_FLAGS), rd(RO_STALLS)))
            print("  bridge bytes %d, store bytes %d" % (rd(0x4C), rd(0x50)))
            raise RuntimeError("batch at image %d: no completion after %.1f s, status %08x, done %08x, ro_sent %d"
                               % (start, time.time() - t0, st, rd(0x08), rd(0xE4)))

    # BOTH READINGS ARE FREE RUNNING SINCE THE LAST CLEAR, SO THE BATCH'S OWN NUMBERS ARE THE DIFFERENCES. Printed raw they
    # looked like a batch that took three milliseconds and sent half a million words, which is a reading nobody can check.
    # `0xA8` IS THE CLOCKS OF THE LAST RUN AND IT IS CLEARED AT EVERY START, so each batch's own reading is already the
    # batch and the total is their sum. `0xE4` is the opposite: it counts since the last clear, so its per batch number is
    # a difference. Getting these two backwards printed a batch that took no clocks at all.
    t_fed_all += time.time() - t0
    # THE FEED IS NO LONGER WAITED ON, SO IT IS CHECKED. The packet's completion implies the data arrived, but a channel that
    # stopped on an error would be silent for every batch after the first, so the status is read once per batch and a fault
    # names the batch it started at.
    # THE FEED IS POLLED, NOT SLEPT ON. `sendchannel.wait` sleeps between polls and its granularity was most of the
    # 0.68 ms a batch that was not arithmetic.
    for _ in range(2000000):
        mst = drd(MM2S_DMASR)
        if mst & 0x1000:
            break
    if not (mst & 0x1000) or (mst & 0x70):
        raise RuntimeError("the activation feed at image %d: status 0x%08x" % (start, mst))
    t_copy_all += t_copy
    clk_batch = rd(0xA8)
    sent_now  = rd(0xE4)
    clk_total += clk_batch
    done_imgs += b
    # `ro_sent` IS THE ONE NUMBER THAT PROVES THE PACKET WAS THE WHOLE BATCH, and the walk sends every layer's words, so a
    # batch of B images sends B * (64 + 64 + 12) of them. The packet itself is B * 12, because only the last layer reaches
    # the stream. Both are printed, because a walk that stopped walking shows in the first and not in the second.
    # WHERE THE WALL TIME GOES, IN FOUR PARTS. The arithmetic is a known number of clocks; the rest is the processing
    # system copying the batch into the buffer, flushing it, arming the transfer, and waiting. A design decision that
    # saves clocks cannot be judged without knowing which of these dominates.
    print("BATCH images %d to %d done in %.3f s, packet %d words, walk words %d, clocks %d, copy %.3f arm %.3f fed %.3f s"
          % (start, start + b - 1, time.time() - t0, b * STRIDE * 4,
             (sent_now - sent_mark) - b * STRIDE * 4, clk_batch, t_copy, t_arm, time.time() - t0))
    sent_mark = sent_now

# THE RUN'S OWN WALL, TAKEN HERE AND NOT AT THE PRINT. `wall` used to be measured after the answers had been compared, so
# it carried the comparison: 120,000 integers through numpy and a Python loop is not the chip, and a report that mixes them
# reports the wrong machine.
wall_run = time.time() - t_all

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
# THE HIGHEST ADDRESS THE ENGINE WROTE, WHICH IS THE REGION RING'S OWN NUMBER. Four regions of `acc_words` means it must
# read `4 * acc_words - 1`, and thirty five for the three layer fixture whose `acc_words` is twelve. Read from the fabric
# and not inferred from the answers: a ring that had stopped stepping would still give exact logits while every image
# overwrote image nought's words, and only this number would show it.
acc_st = rd(0x74)
# WHERE THE IDLE CLOCKS ACTUALLY ARE. The plan has said the walk is 175 of the 261 idle clocks an image for three
# builds, and it said so from a model rather than a measurement. `0x98` is the walk's own clocks and `0x90` is the clocks
# the encoder refused it, so this line splits the idle into walk, stalls and the rest, per image.
# THE IDLE'S SPLIT FROM THE COUNTERS THAT ALREADY EXIST IN THE BITSTREAM: `0xC8` idle, `0xC4` ring wait, `0xCC` no
# request, `0x90` encoder refusal. Only the walk's own clocks (`0x98`) needed a new register, and the simulation measured
# that at 44 an image for this shape.
idle_b = rd(0xC8)
wait_b = rd(0xC4)
noreq_b = rd(0xCC)
stall_b = rd(0x90)
print("IDLE %d clocks per image: ring wait %0.1f, no request %0.1f, encoder refusal %0.1f"
      % (idle_b // BATCH, wait_b / BATCH, noreq_b / BATCH, stall_b / BATCH))
walk_clk = rd(0x98)
idle_clk = rd(0xC8)
stall_clk = rd(0x90)
print("WALK %d clocks, %0.1f per image, of the %0.1f idle clocks per image (%.1f percent); stalls %0.1f per image"
      % (walk_clk, walk_clk / BATCH, idle_clk / BATCH, 100.0 * walk_clk / max(idle_clk, 1), stall_clk / BATCH))
print("STORE highest written address %d, writes %d, fires %d, acc_words %d, img_n %d, overflow %d"
      % ((acc_st >> 22) & 0x3FF, (acc_st >> 14) & 0xFF, (acc_st >> 6) & 0xFF,
         rd(0xC0), rd(0xBC), (rd(0xF0) >> 1) & 1))
print("COUNTERS blocks %d, groups %d, drops %d, lost %d, flags 0x%08x, stalls %d"
      % (rd(ENC_BLOCKS), rd(ENC_GROUPS), rd(ENC_DROPS), rd(ENC_LOST), rd(ENC_FLAGS), rd(RO_STALLS)))
arith = clk_total / 100e6
print("TIMING %d clocks of arithmetic, %.1f images per second of arithmetic, %.3f s from the start of the first batch "
      "to the last completion, of which %.3f s is arithmetic, %.1f images per second overall"
      % (clk_total, done_imgs / (clk_total / 100e6), wall_run, arith, done_imgs / wall_run))
# WHERE THE WALL TIME GOES. Three parts are measured directly and the fourth is the rest, which is the processing
# system setting up each batch: about ninety register accesses per batch through a memory mapped window.
# THE PARTS ADD UP, AND THE ARITHMETIC IS INSIDE THE WAIT. `t_fed_all` is the time from arming a batch to its completion,
# which contains the run itself, so the arithmetic is not added again: what is left of the wait is the latency of the arm
# and the poll, and what is left of the run is the register work of setting up the next batch.
print("SPLIT run %.3f s = arithmetic %.3f + waiting beyond it %.3f + register work %.3f + copy %.3f"
      % (wall_run, arith, t_fed_all - arith, wall_run - t_fed_all - t_copy_all, t_copy_all))
print("")
print("1 FULL TEST SET %s" % ("PASS, every logit exact and %d of %d classified correctly" % (hit, done_imgs)
                               if bad.shape[0] == 0 else "FAIL, %d logits differ" % bad.shape[0]))
