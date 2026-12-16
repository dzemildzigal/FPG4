#!/usr/bin/env python3
"""stream_run.py: run the streaming tile-major weight inference model on the board.

Usage: python3 -u stream_run.py [BATCH] [LIMIT]
The weight pack `wstream3.bin` and descriptors `desc3_stream.txt` are built by python/model3_stream.py for the same
batch size (default 16). The descriptors' word 3 is a byte offset inside the weight buffer; the script adds the
buffer's physical address.
"""
import ctypes, mmap, os, struct, sys, time
import numpy as np
from pynq import Overlay, allocate, Clocks

BATCH = int(sys.argv[1]) if len(sys.argv) > 1 else 16
LIMIT = int(sys.argv[2]) if len(sys.argv) > 2 else 0
PER_IMG = 833
WIN_BLK = 49
WIN_N = 16
WIN_BASE = 0
ENC0_BASE = 1024
STRIDE = 3
REAL = 10
N2 = 12

fd = os.open("/dev/mem", os.O_RDWR | os.O_SYNC)
pg = mmap.mmap(fd, 4096, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE, offset=0x43C00000)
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
MM2S_DMACR, MM2S_DMASR, MM2S_SA, MM2S_LENGTH = 0x00, 0x04, 0x18, 0x28
DESC_IDX, DESC_DATA = 0x24, 0x28
D_IMG_N, D_ACC_WORDS = 0xBC, 0xC0

weights = open("wstream3.bin", "rb").read()
desc = [[int(x, 16) for x in line.split()] for line in open("desc3_stream.txt") if line.strip()]
if len(desc) != 3 or any(len(d) != 4 for d in desc):
    raise SystemExit("desc3_stream.txt must hold 3 lines of 4 words")
# check the descriptor batch field matches BATCH
for i, d in enumerate(desc):
    m = (d[0] >> 16) & 0xFF
    if m != BATCH:
        raise SystemExit("descriptor layer %d has m=%d but BATCH=%d; rebuild desc3_stream.txt with model3_stream.py %d"
                         % (i, m, BATCH, BATCH))
bias = [line for line in open("bias3.txt") if line.strip()]
wants = np.array([list(map(int, line.split())) for line in open("want10k.txt") if line.strip()], dtype=np.int64)
labels = np.array([int(line) for line in open("labels10k.txt") if line.strip()], dtype=np.int64)
acts = open("act10k.bin", "rb").read()
N_IMG = wants.shape[0]
if 0 < LIMIT < N_IMG:
    N_IMG = LIMIT
    acts = acts[:N_IMG * PER_IMG]
    wants = wants[:N_IMG]
    labels = labels[:N_IMG]
if BATCH % 8:
    raise SystemExit("BATCH must be a multiple of 8 for 8-byte DMA start alignment")

dwr(MM2S_DMACR, 0x0)
dwr(S2MM_DMACR, 0x0)
ol = Overlay("fwd.bit", download=True)
Clocks.fclk0_mhz = 100.0
print("FCLK0 %.2f MHz, %d images, %d batches of %d, weights %d bytes"
      % (Clocks.fclk0_mhz, N_IMG, (N_IMG + BATCH - 1) // BATCH, BATCH, len(weights)))

wbuf = allocate(shape=(len(weights),), dtype=np.uint8)
wbuf[:] = np.frombuffer(weights, np.uint8)
wbuf.flush()
wphys = wbuf.physical_address
print("WEIGHTS %d bytes at 0x%08x" % (len(weights), wphys))

act_buf = allocate(shape=(N_IMG * PER_IMG,), dtype=np.uint8)
act_buf[:] = np.frombuffer(acts, np.uint8)
act_buf.flush()
res_buf = allocate(shape=(N_IMG * N2,), dtype=np.uint32)
res_phys = res_buf.physical_address
print("ACTIVATIONS %d bytes at 0x%08x, RESULTS at 0x%08x"
      % (act_buf.nbytes, act_buf.physical_address, res_phys))

dwr(MM2S_DMACR, 0x1001)
dwr(S2MM_DMACR, 0x1001)

def write_desc(layer, words, base):
    for w, val in enumerate(words):
        if w == 3:
            val = (int(val) + base) & 0xFFFFFFFF
        wr(DESC_IDX, (w << 4) | layer)
        wr(DESC_DATA, val & 0xFFFFFFFF)

def write_bias():
    for line in bias:
        f = [int(x) for x in line.split()]
        vals = f[1:5] + [0] * max(0, 4 - len(f[1:5]))
        wr(0x80, f[0])
        for k in range(4):
            v = vals[k] & ((1 << 48) - 1)
            wr(0x84 + 8 * k, v & 0xFFFFFFFF)
            wr(0x88 + 8 * k, (v >> 32) & 0xFFFF)
        wr(0xA4, 1)

for l in range(3):
    write_desc(l, desc[l], wphys)
write_bias()
wr(0xAC, WIN_BASE)
wr(0xB0, WIN_BLK)
wr(0xB4, WIN_N)
wr(D_ACC_WORDS, STRIDE)
wr(0xE8, ENC0_BASE)
print("DESCRIPTORS + BIAS written")

t_all = time.time()
for start in range(0, N_IMG, BATCH):
    b = min(BATCH, N_IMG - start)
    wr(0x04, 2)
    wr(0x04, 0)
    wr(0xAC, WIN_BASE)
    wr(0x18, WIN_BASE)
    wr(D_IMG_N, b)
    wr(0xB4, min(WIN_N, b))
    dwr(S2MM_DMASR, 0x1000)
    dwr(S2MM_DA, res_phys + start * N2 * 4)
    dwr(S2MM_LENGTH, b * N2 * 4)
    ol.dma.sendchannel.transfer(act_buf[start * PER_IMG:(start + b) * PER_IMG])
    t0 = time.time()
    wr(0x04, 1 | 0x20)
    while True:
        st = drd(S2MM_DMASR)
        if st & 0x1000:
            if st & 0x70:
                raise RuntimeError("batch at image %d failed: S2MM status 0x%08x, done 0x%08x" % (start, st, rd(0x08)))
            break
        if time.time() - t0 > 20.0:
            print("HANG batch at image %d" % start)
            print("  S2MM 0x%08x MM2S 0x%08x engine 0x%08x done 0x%08x ro_sent %d"
                  % (st, drd(MM2S_DMASR), rd(0x44), rd(0x08), rd(0xE4)))
            print("  ring n %d base %d blk %d credits 0x%08x" % (rd(0xB4), rd(0xAC), rd(0xB0), rd(0xB8)))
            print("  enc blocks %d groups %d drops %d lost %d flags 0x%08x" %
                  (rd(0xEC), rd(0xF8), rd(0xF4), rd(0xFC), rd(0xF0)))
            raise RuntimeError("batch at image %d hung" % start)
    for _ in range(2000000):
        mst = drd(MM2S_DMASR)
        if mst & 0x1000:
            break
    if not (mst & 0x1000) or (mst & 0x70):
        raise RuntimeError("feed at image %d: MM2S status 0x%08x" % (start, mst))
    print("BATCH %d..%d %.3f s" % (start, start + b - 1, time.time() - t0))

wall_run = time.time() - t_all
res_buf.invalidate()
raw = np.asarray(res_buf).astype(np.int64)
out = np.where(raw & 0x80000000, raw - (1 << 32), raw).reshape(N_IMG, N2)
bad = np.argwhere(out != wants)
pred = out[:, :REAL].argmax(axis=1)
hit = int((pred == labels).sum())
print("RESULT %d of %d logits exact, accuracy %.2f percent, wall %.3f s"
      % (N_IMG * N2 - bad.shape[0], N_IMG * N2, 100.0 * hit / N_IMG, wall_run))
if bad.shape[0]:
    print("FIRST bad:", bad[0], "got", out[bad[0][0], bad[0][1]], "want", wants[bad[0][0], bad[0][1]])
    raise SystemExit(1)
