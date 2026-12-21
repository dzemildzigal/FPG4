#!/usr/bin/env python3
"""conv_run.py -- one 2-D convolution layer through the streaming dense engine on silicon, LANES=64.

Uses the files written by python/conv_compiler.py's Conv2dPlan.write_board(tag="L64"):
  conv_w_L64.bin      tile-major 3-port striped weight stream for the im2col dense layer
  conv_desc_L64.txt   one four-word descriptor
  conv_bias_L64.txt   one bias line (64 values)
  conv_acts_L64.bin   im2col activation blocks, 17 bytes per block, one block per spatial position in this fixture
  conv_want_L64.txt   expected output words, one line per spatial position (padded to LANES columns)

The host treats each batch of m spatial positions as the descriptor's "images" and streams the im2col rows through
the existing ring and lane array.  This proves the convolution lowering on the same RTL used for dense inference.
"""
import ctypes, mmap, os, sys, time
import numpy as np
from pynq import Overlay, allocate, Clocks

LANES = 64
TAG = sys.argv[1] if len(sys.argv) > 1 else "L64"
FILES = {
    "weights": "conv_w_%s.bin" % TAG,
    "desc": "conv_desc_%s.txt" % TAG,
    "bias": "conv_bias_%s.txt" % TAG,
    "acts": "conv_acts_%s.bin" % TAG,
    "want": "conv_want_%s.txt" % TAG,
}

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

# custom AXI4-MM stream masters (rtl/stream/dma_fold_bd.v) at 0x40400000
DMA_CTRL, DMA_STATUS = 0x00, 0x04
DMA_ACT_BASE, DMA_ACT_BEATS = 0x08, 0x0C
DMA_RES_BASE, DMA_RES_BEATS = 0x10, 0x14
DESC_IDX, DESC_DATA = 0x24, 0x28
D_IMG_N, D_ACC_WORDS = 0xBC, 0xC0

weights = open(FILES["weights"], "rb").read()
desc_lines = [[int(x, 16) for x in line.split()] for line in open(FILES["desc"]) if line.strip()]
if len(desc_lines) != 1 or len(desc_lines[0]) != 4:
    raise SystemExit("conv descriptor file must hold one line of four words")
desc = desc_lines[0]
BATCH = (desc[0] >> 16) & 0xFF
KB = desc[0] & 0xFF
N2 = (desc[0] >> 8) & 0xFF
STRIDE = (desc[2] >> 22) & 0x3FF
if N2 != STRIDE * LANES:
    raise SystemExit("descriptor inconsistency: n2 %d != stride %d * lanes %d" % (N2, STRIDE, LANES))
bias = [line for line in open(FILES["bias"]) if line.strip()]
wants = np.array([list(map(int, line.split())) for line in open(FILES["want"]) if line.strip()], dtype=np.int64)
acts = open(FILES["acts"], "rb").read()
N_POS = wants.shape[0]
PER_POS = KB * 17
if len(acts) != N_POS * PER_POS:
    raise SystemExit("activation file %d bytes, want %d" % (len(acts), N_POS * PER_POS))
if wants.shape[1] != N2:
    raise SystemExit("want row width %d != descriptor N2 %d" % (wants.shape[1], N2))

dwr(DMA_CTRL, 0x0)
ol = Overlay("fwd.bit", download=True)
Clocks.fclk0_mhz = 100.0
print("CONV FCLK0 %.2f MHz, %d spatial positions, %d batches of %d, K blocks %d, N2 %d, weights %d bytes"
      % (Clocks.fclk0_mhz, N_POS, (N_POS + BATCH - 1) // BATCH, BATCH, KB, N2, len(weights)))

wbuf = allocate(shape=(len(weights),), dtype=np.uint8)
wbuf[:] = np.frombuffer(weights, np.uint8)
wbuf.flush()
wphys = wbuf.physical_address
ACT_PAD = (-len(acts)) % 8
act_buf = allocate(shape=(len(acts) + ACT_PAD,), dtype=np.uint8)
act_buf[:len(acts)] = np.frombuffer(acts, np.uint8)
if ACT_PAD:
    act_buf[len(acts):] = 0
act_buf.flush()
res_buf = allocate(shape=(N_POS * N2,), dtype=np.uint32)
res_phys = res_buf.physical_address
print("WEIGHTS %d B at 0x%08x, ACTS %d B at 0x%08x, RESULTS at 0x%08x"
      % (len(weights), wphys, len(acts), act_buf.physical_address, res_phys))

def dma_read_start(phys, nbytes):
    if nbytes & 7: raise RuntimeError("read length not 8-byte aligned: %d" % nbytes)
    dwr(DMA_ACT_BASE, int(phys) & 0xFFFFFFFF)
    dwr(DMA_ACT_BEATS, int(nbytes) // 8)
    dwr(DMA_CTRL, 1)
def dma_write_start(phys, nbytes):
    if nbytes & 7: raise RuntimeError("write length not 8-byte aligned: %d" % nbytes)
    dwr(DMA_RES_BASE, int(phys) & 0xFFFFFFFF)
    dwr(DMA_RES_BEATS, int(nbytes) // 8)
    dwr(DMA_CTRL, 2)

def write_desc(words, base):
    for w, val in enumerate(words):
        if w == 3:
            val = (int(val) + base) & 0xFFFFFFFF
        wr(DESC_IDX, (w << 4) | 0)
        wr(DESC_DATA, val & 0xFFFFFFFF)

def write_bias():
    for line in bias:
        f = [int(x) for x in line.split()]
        base = f[0]
        vals = f[1:]
        if len(vals) != LANES:
            raise SystemExit("bias line has %d values, want %d" % (len(vals), LANES))
        wr(0x40, base)
        for v in vals:
            u = v & ((1 << 48) - 1)
            wr(0x44, u & 0xFFFFFFFF)
            wr(0x48, (u >> 32) & 0xFFFF)

write_desc(desc, wphys)
write_bias()
wr(0xAC, 0)        # ring base
wr(0xB0, KB)       # blocks per spatial window
wr(0xB4, BATCH)    # ring windows
wr(D_ACC_WORDS, STRIDE)
wr(0xE8, 0)        # one layer, no encoder base
print("DESCRIPTOR + BIAS written")

t0 = time.time()
for start in range(0, N_POS, BATCH):
    b = min(BATCH, N_POS - start)
    wr(0xAC, 0)
    wr(0x18, 0)
    wr(D_IMG_N, b)
    wr(0xB4, b)
    nbytes_act = ((b * PER_POS + 7) // 8) * 8
    act_phys = act_buf.physical_address + start * PER_POS
    dma_write_start(res_phys + start * N2 * 4, b * N2 * 4)
    dma_read_start(act_phys, nbytes_act)
    wr(0x04, 1 | 0x20)
    t1 = time.time()
    while True:
        st = drd(DMA_STATUS)
        if st & 0x10:
            if st & 0x20:
                raise RuntimeError("DMA write error status 0x%08x" % st)
            break
        if time.time() - t1 > 20.0:
            raise RuntimeError("DMA write timeout at spatial position %d, status 0x%08x" % (start, st))
    # Drain the read master done flag before the next batch.
    t2 = time.time()
    while True:
        mst = drd(DMA_STATUS)
        if mst & 0x02:
            if mst & 0x04:
                raise RuntimeError("DMA read error status 0x%08x" % mst)
            break
        if time.time() - t2 > 20.0:
            raise RuntimeError("DMA read timeout at spatial position %d, status 0x%08x" % (start, mst))
    print("BATCH %d..%d done in %.4f s" % (start, start + b - 1, time.time() - t1))

res_buf.invalidate()
raw = np.asarray(res_buf).astype(np.int64)
out = np.where(raw & 0x80000000, raw - (1 << 32), raw).reshape(N_POS, N2)
checks = N_POS * N2
bad = np.argwhere(out != wants)
pad_bad = int(np.count_nonzero(out[:, 4:]))
print("CONV RESULT %d of %d words exact, padding nonzero %d, wall %.3f s"
      % (checks - bad.shape[0], checks, pad_bad, time.time() - t0))
if bad.shape[0]:
    print("FIRST bad:", bad[0].tolist(), "got", int(out[bad[0][0], bad[0][1]]),
          "want", int(wants[bad[0][0], bad[0][1]]))
    print("CONV FAIL")
    raise SystemExit(1)
if pad_bad:
    print("CONV FAIL: padding columns nonzero")
    raise SystemExit(1)
print("CONV PASS: %d checks, 0 failures" % checks)
