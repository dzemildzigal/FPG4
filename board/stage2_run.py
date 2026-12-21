#!/usr/bin/env python3
"""stage2_run.py -- one full stage-2 training step on silicon, LANES=64.

Reads rtl/tb/vec_stage2_3l.txt (written by python/stage2_vectors3.py), streams the 912 activation blocks
through the AXI-Stream bridge into the shared activation store, programs the 3-layer training descriptors,
writes the 16x16 host dZ window, starts the step, and compares the 3456 dW records and 9 bias records that
the engine wrote to DDR.

STREAM FORMAT. A block is 17 bytes: byte i (0..15) carries payload code i in bits 3:0 and mask bit i in bit 4;
byte 16 is the scale code. The inference path ignores bit 4; the stage-2 training store captures it as blk_msk.
The activation fixture is stored sequentially (A0 blocks 0..783, A1 784..847, A2 848..911), so the descriptors
use base_a = 0, 784, 848.
"""
import ctypes, mmap, os, sys, time
import numpy as np
from pynq import Overlay, allocate

VEC = sys.argv[1] if len(sys.argv) > 1 else "vec_stage2_3l.txt"
N = 16
N_FEAT = [784, 64, 64]
N_CLS = [64, 64, 16]
NG = [n // 16 for n in N_FEAT]
NCB = [n // 16 for n in N_CLS]
NRECW = [3136, 256, 64]
# descriptor fields (tr_regs)
F_PA, F_PZ, F_PW, F_PGDW, F_PGDA = 2, 3, 4, 5, 6
F_NIMG, F_NFEAT, F_NCLS, F_NBA, F_NGA, F_NGW = 7, 8, 9, 10, 11, 12
F_BASA, F_BASZ, F_BASW, F_RECB, F_RECS, F_NRW, F_NRA = 13, 14, 15, 16, 17, 18, 19
STATUS, CLOCKS, DWR_CNT, REC_BASE = 0x300, 0x308, 0x30C, 0x310
WIN_ADDR, WIN_LO, WIN_HI, WIN_CNT = 0x31C, 0x320, 0x324, 0x328
REC_WORDS = 131072
# custom AXI4-MM stream masters (rtl/stream/dma_fold_bd.v) at 0x40400000
DMA_CTRL, DMA_STATUS, DMA_ACT_BASE, DMA_ACT_BEATS = 0x00, 0x04, 0x08, 0x0C

def daddr(layer, field):
    return 0x100 + (layer << 7) + (field << 2)

def load_fixture(path):
    lines = open(path).read().splitlines()
    nt, pz_top, pw1, pw2, loss = map(int, lines[0].split())
    pos = 1
    blocks = []
    for l in range(3):
        for im in range(N):
            for fg in range(NG[l]):
                f = [int(x) for x in lines[pos].split()]; pos += 1
                blocks.append([f[0] & 0xFF, [x & 0xF for x in f[1:17]], 0])
    for l in (1, 2):
        for im in range(N):
            for fg in range(NG[l]):
                f = [int(x) for x in lines[pos].split()]; pos += 1
                m = 0
                for j, v in enumerate(f[:16]):
                    if v != 0:
                        m |= 1 << j
                # masks belong to A1 (blocks 784..847) and A2 (blocks 848..911)
                idx = (784 if l == 1 else 848) + im * NG[l] + fg
                blocks[idx][2] = m
    tuples = []
    for _ in range(nt):
        f = lines[pos].split(); pos += 1
        tuples.append(tuple(int(x, 16) for x in f[:3]))
    dz = []
    for im in range(N):
        dz.append([int(x) for x in lines[pos].split()]); pos += 1
    exp_dw = []
    for _ in range(3456):
        exp_dw.append([int(x) for x in lines[pos].split()]); pos += 1
    exp_b = []
    for _ in range(9):
        exp_b.append([int(x) for x in lines[pos].split()]); pos += 1
    if pos != len(lines):
        raise SystemExit("fixture has %d unread lines" % (len(lines) - pos))
    return pz_top, pw1, pw2, blocks, tuples, dz, exp_dw, exp_b

def pack_layer_tuples(ts):
    out = bytearray()
    for p in range(3):
        for t in ts:
            out += (int(t[p]) & ((1 << 64) - 1)).to_bytes(8, "little")
    return bytes(out)

class Window:
    def __init__(self):
        self.fd = os.open("/dev/mem", os.O_RDWR | os.O_SYNC)
        self.dm = mmap.mmap(self.fd, 0x10000, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE, offset=0x40400000)
        self.dm32 = (ctypes.c_uint32 * (0x10000 // 4)).from_buffer(self.dm)
        self.dm32[DMA_CTRL >> 2] = 0
        self.ol = Overlay("fwd.bit", download=True)
        self.pg = mmap.mmap(self.fd, 4096, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE, offset=0x43C00000)
        self.arr = (ctypes.c_uint32 * 1024).from_buffer(self.pg)
    def wr(self, off, v): self.arr[off >> 2] = v & 0xFFFFFFFF
    def rd(self, off): return int(self.arr[off >> 2])
    def dwr(self, off, v): self.dm32[off >> 2] = v & 0xFFFFFFFF
    def drd(self, off): return int(self.dm32[off >> 2])

def main():
    pz_top, pw1, pw2, blocks, tuples, dz, exp_dw, exp_b = load_fixture(VEC)
    # Activation stream bytes, block order A0, A1, A2.
    act = bytearray()
    for scale, codes, mask in blocks:
        for i in range(16):
            act.append((codes[i] & 0xF) | (((mask >> i) & 1) << 4))
        act.append(scale)
    if len(blocks) != 912 or len(act) != 912 * 17:
        raise SystemExit("bad block count %d" % len(blocks))
    # Weight streams for layers 2 then 1.  Let ntuples2 = 3 * recorded groups/layer.
    nt2 = 3 * (NRECW[2] // 8)       # 24 tuples = 4 tiles * 6
    nt1 = 3 * (NRECW[1] // 8)       # 96 tuples = 16 tiles * 6
    if nt2 + nt1 != len(tuples):
        raise SystemExit("tuple count mismatch: %d+%d != %d" % (nt2, nt1, len(tuples)))
    w2 = pack_layer_tuples(tuples[:nt2])
    w1 = pack_layer_tuples(tuples[nt2:nt2 + nt1])
    wbytes = w2 + w1

    w = Window()
    if w.rd(0x00) != 0x46504734:
        print("STAGE2 FAIL: wrong inference register file ID"); return 1

    act_buf = allocate(shape=(len(act),), dtype=np.uint8)
    act_buf[:] = np.frombuffer(bytes(act), dtype=np.uint8)
    act_buf.flush()
    wbuf = allocate(shape=(len(wbytes),), dtype=np.uint8)
    wbuf[:] = np.frombuffer(wbytes, dtype=np.uint8)
    wbuf.flush()
    rec_buf = allocate(shape=(REC_WORDS,), dtype=np.uint64)
    np.asarray(rec_buf)[:] = 0
    rec_buf.flush()
    rec_phys = rec_buf.physical_address
    w_phys = wbuf.physical_address
    if rec_phys & 0xFFF:
        print("STAGE2 FAIL: record buffer not 4K aligned"); return 1
    print("PHYS act 0x%08x w 0x%08x rec 0x%08x, act %d B, w %d B"
          % (act_buf.physical_address, w_phys, rec_phys, len(act), len(wbytes)))

    # Streaming bridge must be out of ring mode and start at block zero.
    w.wr(0xB4, 0)
    w.wr(0x04, 0x2)
    time.sleep(0.001)
    w.wr(0x04, 0x0)
    time.sleep(0.001)
    if w.rd(0x48) != 0:
        print("STAGE2 FAIL: words_loaded not cleared: %d" % w.rd(0x48)); return 1

    # Push the activation blocks through the stream bridge into the stage-2 store.
    if len(act) & 7:
        print("STAGE2 FAIL: activation stream length not 8-byte aligned: %d" % len(act)); return 1
    w.dwr(DMA_ACT_BASE, int(act_buf.physical_address) & 0xFFFFFFFF)
    w.dwr(DMA_ACT_BEATS, len(act) // 8)
    w.dwr(DMA_CTRL, 1)
    t0 = time.time()
    while time.time() - t0 < 5.0:
        st = w.drd(DMA_STATUS)
        if st & 0x04:
            print("STAGE2 FAIL: DMA read error status 0x%08x" % st); return 1
        if st & 0x02:
            break
    else:
        print("STAGE2 FAIL: DMA read timeout status 0x%08x" % w.drd(DMA_STATUS)); return 1
    for _ in range(200000):
        if w.rd(0x48) == 912:
            break
        time.sleep(0.00001)
    got_words = w.rd(0x48)
    if got_words != 912:
        print("STAGE2 FAIL: bridge wrote %d blocks, want 912" % got_words); return 1
    print("LOADED 912 blocks through the stream bridge")

    # Descriptor fields: sequential activation bases; weight layer bases in DDR; record bases in record words.
    base_a = [0, 784, 848]
    wbases = [0, w_phys + len(w2), w_phys]
    wvtiles = [0, 16, 4]          # poff = 48*wvtiles = 768 B (layer 1), 192 B (layer 2)
    recb = [16384, 4096, 0]
    recs = [116736, 12288, 2048]
    pzs = [0, 0, pz_top]
    pws = [0, pw1, pw2]
    for l in range(3):
        w.wr(daddr(l, F_PA), 0)
        w.wr(daddr(l, F_PZ), pzs[l] & 0x1FF)
        w.wr(daddr(l, F_PW), pws[l] & 0x1FF)
        w.wr(daddr(l, F_PGDW), 0)
        w.wr(daddr(l, F_PGDA), 0)
        w.wr(daddr(l, F_NIMG), N)
        w.wr(daddr(l, F_NFEAT), N_FEAT[l])
        w.wr(daddr(l, F_NCLS), N_CLS[l])
        w.wr(daddr(l, F_NBA), wvtiles[l])
        w.wr(daddr(l, F_NGA), NG[l])
        w.wr(daddr(l, F_NGW), NG[l])
        w.wr(daddr(l, F_BASA), base_a[l])
        w.wr(daddr(l, F_BASZ), wbases[l] & 0xFFFF)
        w.wr(daddr(l, F_BASW), (wbases[l] >> 16) & 0xFFFF)
        w.wr(daddr(l, F_RECB), recb[l])
        w.wr(daddr(l, F_RECS), recs[l])
        w.wr(daddr(l, F_NRW), NRECW[l])
        w.wr(daddr(l, F_NRA), 0)
    w.wr(REC_BASE, rec_phys)

    # Host dZ window: 16 images by 16 columns, 40-bit signed values.
    for im in range(N):
        for j in range(N):
            v = dz[im][j] & ((1 << 40) - 1)
            w.wr(WIN_ADDR, (im << 6) | j)
            w.wr(WIN_LO, v & 0xFFFFFFFF)
            w.wr(WIN_HI, (v >> 32) & 0xFF)
    if w.rd(WIN_CNT) != 256:
        print("STAGE2 FAIL: window count %d, want 256" % w.rd(WIN_CNT)); return 1

    # Start: layer 0 field 0 control word = mode bit 8 + 3 layers.
    w.wr(daddr(0, 0), (1 << 8) | 3)
    t0 = time.time()
    st = 0
    while time.time() - t0 < 30.0:
        st = w.rd(STATUS)
        if st & 0x2:
            break
        if (st & 0x180) == 0x180:
            pass
        time.sleep(0.001)
    else:
        print("STAGE2 FAIL: step timeout status 0x%08x clocks %d dwr %d" % (st, w.rd(CLOCKS), w.rd(DWR_CNT)))
        return 1
    clocks = w.rd(CLOCKS)
    dwr_cnt = w.rd(DWR_CNT)
    print("STEP DONE status 0x%08x clocks %d dwr %d wall %.3f s" % (st, clocks, dwr_cnt, time.time() - t0))
    if st & 0x180:
        print("STAGE2 FAIL: record error status 0x%08x (ovf/berr)" % st); return 1
    if dwr_cnt != 41580:
        print("STAGE2 FAIL: dwr count %d want 41580" % dwr_cnt); return 1

    rec_buf.invalidate()
    rec = np.asarray(rec_buf)
    checks = fails = 0
    r = 0
    for l, base, nrec in ((2, 0, 64), (1, 4096, 256), (0, 16384, 3136)):
        for n in range(nrec):
            rv = 0
            for j in range(12):
                rv |= (int(rec[base + n * 32 + 20 + j]) & ((1 << 64) - 1)) << (64 * j)
            for k in range(16):
                got = (rv >> (48 * k)) & ((1 << 48) - 1)
                if got & (1 << 47):
                    got -= 1 << 48
                want = exp_dw[r][k]
                checks += 1
                if got != want:
                    fails += 1
                    if fails <= 20:
                        print("STAGE2 FAIL: dW layer %d rec %d elem %d got %d want %d" % (l, n, k, got, want))
            r += 1
    r = 0
    for l, base, nrec in ((2, 2048, 1), (1, 12288, 4), (0, 116736, 4)):
        for n in range(nrec):
            rv = 0
            for j in range(12):
                rv |= (int(rec[base + n * 32 + 26 + j]) & ((1 << 64) - 1)) << (64 * j)
            for k in range(16):
                got = (rv >> (48 * k)) & ((1 << 48) - 1)
                if got & (1 << 47):
                    got -= 1 << 48
                want = exp_b[r][k]
                checks += 1
                if got != want:
                    fails += 1
                    if fails <= 20:
                        print("STAGE2 FAIL: bias layer %d rec %d elem %d got %d want %d" % (l, n, k, got, want))
            r += 1
    if fails == 0:
        print("STAGE2 PASS: %d checks, dwr %d, clocks %d" % (checks, dwr_cnt, clocks))
        return 0
    print("STAGE2 FAIL: %d failures of %d checks" % (fails, checks))
    return 1

if __name__ == "__main__":
    sys.exit(main())
