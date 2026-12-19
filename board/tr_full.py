#!/usr/bin/env python3
"""tr_full.py -- one training step on silicon with softmax -> backward -> optimizer wired together.

The fixture (rtl/tb/fullstep_vectors.txt, from python/fullstep_vectors.py):
  * 16 logit rows go through the fabric softmax block; p, dz, loss and flags are checked against Python,
    and the fabric dz rows fill the last layer's Z window,
  * the training-window gradient path writes the dW records to DDR,
  * the host services each optimizer walk by moving that layer's weight records (and the bias record)
    through the fabric weight/bias optimizer blocks and writing the moved records back to DDR,
  * every final record word is compared with the Python reference.
"""
import ctypes, mmap, os, sys, time
import numpy as np
from pynq import Overlay, allocate

NL, N = 2, 16
NWW, NWB = 32, 38
DWR_ONE = 32 * 12
DWR_ALL = DWR_ONE * NL
NREG_W = 16
REC_WORDS = 4096
BIAS_BASE = 2048
X2 = 64
X3 = 128

# descriptor fields
F_PA, F_PZ, F_PW, F_PGDW, F_PGDA = 2, 3, 4, 5, 6
F_NIMG, F_NFEAT, F_NCLS, F_NBA, F_NGA, F_NGW = 7, 8, 9, 10, 11, 12
F_BASA, F_BASZ, F_BASW, F_RECB, F_RECS, F_NRW, F_NRA = 13, 14, 15, 16, 17, 18, 19
F_GOFFW, F_GOFFA = 20, 21
F_ONBW, F_ONBB, F_OPW, F_OPB, F_OPGW, F_OPGB = 22, 23, 24, 25, 26, 27
F_OCTW, F_OCTB, F_OATW, F_OATB = 28, 29, 30, 31

STATUS, ACK, CLOCKS, DWR_CNT, REC_BASE = 0x300, 0x304, 0x308, 0x30C, 0x310
WIN_ADDR, WIN_LO, WIN_HI, WIN_CNT = 0x31C, 0x320, 0x324, 0x328
OPT_NBLK, OPT_INFO = 0x354, 0x35C

class Window:
    def __init__(self):
        self.ol = Overlay("fwd.bit", download=True)
        self.fd = os.open("/dev/mem", os.O_RDWR | os.O_SYNC)
        self.pg = mmap.mmap(self.fd, 4096, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE, offset=0x43C00000)
        self.arr = (ctypes.c_uint32 * 1024).from_buffer(self.pg)
    def wr(self, off, v): self.arr[off >> 2] = v & 0xFFFFFFFF
    def rd(self, off): return int(self.arr[off >> 2])

def daddr(layer, field): return 0x100 + (layer << 7) + (field << 2)

def load_fixture(path):
    lines = open(path).read().splitlines()
    hdr = list(map(int, lines[0].split()))
    pos = 1
    n, nl, P, PG, CT, AT, nlog = hdr
    assert n == N and nl == NL
    rows = []
    for i in range(n):
        tgt = int(lines[pos]); pos += 1
        logits = list(map(int, lines[pos].split())); pos += 1
        p = list(map(int, lines[pos].split())); pos += 1
        dz = list(map(int, lines[pos].split())); pos += 1
        dead, tiny, loss = map(int, lines[pos].split()); pos += 1
        rows.append(dict(target=tgt, logits=logits, p=p, dz=dz, dead=dead, tiny=tiny, loss=loss))
    w_in, w_out = {}, {}
    for layer in range(NL):
        for k in range(N):
            w_in[(layer, k)] = [int(x, 16) for x in lines[pos].split()]; pos += 1
            w_out[(layer, k)] = [int(x, 16) for x in lines[pos].split()]; pos += 1
    b_in, b_out = {}, {}
    for layer in range(NL):
        b_in[layer] = [int(x, 16) for x in lines[pos].split()]; pos += 1
        b_out[layer] = [int(x, 16) for x in lines[pos].split()]; pos += 1
    return P, PG, CT, AT, rows, w_in, w_out, b_in, b_out

def run_softmax_rows(w, rows):
    fails = checks = 0
    dz_hw = []
    for r, row in enumerate(rows):
        shift, frac, target, bshift = 0, 16, row["target"], 0
        cfg = ((bshift & 0xFF) << 24) | ((target & 0xFF) << 16) | ((frac & 0xFF) << 8) | (shift & 0xFF)
        w.wr(0x380, cfg)
        w.wr(0x384, 0)
        for i in range(N):
            v = row["logits"][i] & ((1 << 48) - 1)
            w.wr(0x388, v & 0xFFFFFFFF)
            w.wr(0x38C, (v >> 32) & 0xFFFF)
        w.wr(0x390, 1)
        st = 0
        for _ in range(200000):
            st = w.rd(0x394)
            if (st & 2) and not (st & 1):
                break
        else:
            print("TR_FULL FAIL: softmax row %d never done status %08x" % (r, st)); fails += 1; return None, checks, fails
        checks += 3
        if ((st >> 2) & 1) != row["dead"] or ((st >> 3) & 1) != row["tiny"]:
            print("TR_FULL FAIL: softmax row %d flags status %08x want dead %d tiny %d" % (r, st, row["dead"], row["tiny"])); fails += 1
        loss = w.rd(0x3A4)
        if loss != (row["loss"] & 0xFFFFFFFF):
            print("TR_FULL FAIL: softmax row %d loss %08x want %08x" % (r, loss, row["loss"] & 0xFFFFFFFF)); fails += 1
        dz = []
        for i in range(N):
            w.wr(0x398, 16 + i)
            got = w.rd(0x39C)
            want = row["dz"][i] & 0xFFFFFFFF
            checks += 1
            if got != want:
                print("TR_FULL FAIL: softmax row %d dz[%d] %08x want %08x" % (r, i, got, want)); fails += 1
            dz.append(got - (1 << 32) if got >> 31 else got)
        for i in range(N):
            w.wr(0x398, i)
            got = w.rd(0x39C); checks += 1
            if got != (row["p"][i] & 0xFFFFFFFF):
                print("TR_FULL FAIL: softmax row %d p[%d] %08x want %08x" % (r, i, got, row["p"][i] & 0xFFFFFFFF)); fails += 1
        dz_hw.append(dz)
    return dz_hw, checks, fails

def load_rec(w, words, nw):
    w.wr(0x330, 0)
    for k in range(nw):
        w.wr(0x334, words[k] & 0xFFFFFFFF)
        w.wr(0x338, (words[k] >> 32) & 0xFFFFFFFF)

def read_rec(w, nw):
    out = []
    for k in range(nw):
        w.wr(0x33C, k)
        lo = w.rd(0x340); hi = w.rd(0x344)
        out.append((lo | (hi << 32)) & ((1 << 64) - 1))
    return out

def run_opt_block(w, words, nw, bias):
    load_rec(w, words, nw)
    w.wr(0x34C if bias else 0x348, 1)
    st = 0
    for _ in range(400000):
        st = w.rd(0x350)
        if (st & 4) and not (st & 3):
            break
    else:
        raise RuntimeError("optimizer block did not finish, status %08x" % st)
    if ((st >> 3) & 1) != (1 if bias else 0):
        raise RuntimeError("optimizer done_bias wrong, status %08x" % st)
    return read_rec(w, nw), st

def pattern_value(n, pat=5):
    v = (((n * 37 + 11) % 23) - 11) * (1 << 34) + pat
    v &= (1 << 40) - 1
    return v

def fill_pattern(w, pf):
    for i in range(16):
        w.wr(WIN_ADDR, i << 6)
        for p in range(16):
            v = pattern_value(pf * 256 + i * 16 + p)
            w.wr(WIN_LO, v & 0xFFFFFFFF)
            w.wr(WIN_HI, (v >> 32) & 0xFF)

def fill_matrix(w, mat):
    for i in range(16):
        w.wr(WIN_ADDR, i << 6)
        for p in range(16):
            v = int(mat[i][p]) & ((1 << 40) - 1)
            w.wr(WIN_LO, v & 0xFFFFFFFF)
            w.wr(WIN_HI, (v >> 32) & 0xFF)

def main():
    P, PG, CT, AT, rows, w_in, w_out, b_in, b_out = load_fixture("fullstep_vectors.txt")
    w = Window()
    if w.rd(0x00) != 0x46504734:
        print("TR_FULL FAIL: wrong inference register file"); return 1
    t0 = time.time()
    # 1. softmax rows: verify and collect the hardware dz rows
    dz_hw, checks, fails = run_softmax_rows(w, rows)
    if fails:
        print("TR_FULL FAIL: softmax checks failed"); return 1
    # 2. descriptors
    for l in range(NL):
        w.wr(daddr(l, F_PA), 40)
        w.wr(daddr(l, F_PZ), 38)
        w.wr(daddr(l, F_PW), 36)
        w.wr(daddr(l, F_PGDW), 30)
        w.wr(daddr(l, F_PGDA), 30)
        w.wr(daddr(l, F_NIMG), N)
        w.wr(daddr(l, F_NFEAT), N)
        w.wr(daddr(l, F_NCLS), N)
        w.wr(daddr(l, F_NBA), 1)
        w.wr(daddr(l, F_NGA), 1)
        w.wr(daddr(l, F_NGW), 1)
        w.wr(daddr(l, F_BASA), 0)
        w.wr(daddr(l, F_BASZ), 1)
        w.wr(daddr(l, F_BASW), 2)
        w.wr(daddr(l, F_RECB), 1024 * l)
        w.wr(daddr(l, F_RECS), 32)
        w.wr(daddr(l, F_NRW), NREG_W)
        w.wr(daddr(l, F_NRA), NREG_W)
        w.wr(daddr(l, F_GOFFW), 20)
        w.wr(daddr(l, F_GOFFA), 20)
        w.wr(daddr(l, F_ONBW), NREG_W)
        w.wr(daddr(l, F_ONBB), 1)
        w.wr(daddr(l, F_OPW), P)
        w.wr(daddr(l, F_OPB), P)
        w.wr(daddr(l, F_OPGW), PG)
        w.wr(daddr(l, F_OPGB), PG)
        w.wr(daddr(l, F_OCTW), CT & 0xFFFFFFFF)
        w.wr(daddr(l, F_OCTB), CT & 0xFFFFFFFF)
        w.wr(daddr(l, F_OATW), AT & 0xFFFFFFFF)
        w.wr(daddr(l, F_OATB), AT & 0xFFFFFFFF)
    # 3. DDR record buffer with initial records
    rec_buf = allocate(shape=(REC_WORDS,), dtype=np.uint64)
    rec_phys = rec_buf.physical_address
    if rec_phys & 0xFFF:
        print("TR_FULL FAIL: rec_buf not 4K aligned"); return 1
    buf = np.asarray(rec_buf)
    buf[:] = 0
    for layer in range(NL):
        base = 1024 * layer
        for k in range(N):
            for j, v in enumerate(w_in[(layer, k)]):
                buf[base + k * NWW + j] = np.uint64(v)
        for j, v in enumerate(b_in[layer]):
            buf[BIAS_BASE + layer * NWB + j] = np.uint64(v)
    rec_buf.flush()
    w.wr(REC_BASE, rec_phys)
    # 4. run one step, servicing window and optimizer walks
    req_idx = 0
    pat_fill = 0
    win_values = 0
    opt_by_layer = {}
    bias_by_layer = {}
    buf_dirty = False
    polls = 0
    w.wr(daddr(0, 0), (1 << 8) | NL)
    while True:
        st = w.rd(STATUS)
        if st & 0x10:  # win_req
            sel = (st >> 5) & 3
            want_sel = [0, 1, 2, 1, 0, 1, 2, 1][min(req_idx, 7)]
            if sel != want_sel:
                print("TR_FULL FAIL: request %d sel %d want %d" % (req_idx, sel, want_sel)); fails += 1
            if req_idx in (1, 3):
                fill_matrix(w, dz_hw)
            else:
                fill_pattern(w, pat_fill); pat_fill += 1
            win_values += 256; req_idx += 1
            w.wr(ACK, 1)
            for _ in range(1000):
                if not (w.rd(STATUS) & 0x10): break
        if st & 0x04:  # opt weight pending
            info = w.rd(OPT_INFO)
            layer = info & 3
            nblk = w.rd(OPT_NBLK)
            rec_buf.invalidate(); buf = np.asarray(rec_buf)
            base = 1024 * layer
            out_words = {}
            for k in range(nblk):
                words = [int(buf[base + k * NWW + j]) for j in range(NWW)]
                out, stx = run_opt_block(w, words, NWW, False)
                out_words[k] = out
            for k in range(nblk):
                for j, v in enumerate(out_words[k]):
                    buf[base + k * NWW + j] = np.uint64(v)
            rec_buf.flush(); buf_dirty = True
            opt_by_layer[layer] = out_words
            w.wr(ACK, 2)
            for _ in range(1000):
                if not (w.rd(STATUS) & 0x04): break
        if st & 0x08:  # opt bias pending
            info = w.rd(OPT_INFO)
            layer = info & 3
            nblk = w.rd(OPT_NBLK)
            rec_buf.invalidate(); buf = np.asarray(rec_buf)
            base = BIAS_BASE + layer * NWB
            out_words = {}
            for k in range(nblk):
                words = [int(buf[base + k * NWB + j]) for j in range(NWB)]
                out, stx = run_opt_block(w, words, NWB, True)
                out_words[k] = out
            for k in range(nblk):
                for j, v in enumerate(out_words[k]):
                    buf[base + k * NWB + j] = np.uint64(v)
            rec_buf.flush(); buf_dirty = True
            bias_by_layer[layer] = out_words
            w.wr(ACK, 4)
            for _ in range(1000):
                if not (w.rd(STATUS) & 0x08): break
        if st & 0x02:
            break
        polls += 1
        if polls > 5000000:
            print("TR_FULL FAIL: step never finished, status %08x" % st); return 1
    dt = time.time() - t0
    rec_buf.invalidate(); buf = np.asarray(rec_buf)
    # 5. compare every weight and bias record against the Python reference
    for layer in range(NL):
        base = 1024 * layer
        for k in range(N):
            got = [int(buf[base + k * NWW + j]) for j in range(NWW)]
            want = w_out[(layer, k)]
            for j in range(NWW):
                checks += 1
                if got[j] != want[j]:
                    print("TR_FULL FAIL: weight layer %d rec %d word %d got %016x want %016x" % (layer, k, j, got[j], want[j]))
                    fails += 1
        base = BIAS_BASE + layer * NWB
        got = [int(buf[base + j]) for j in range(NWB)]
        want = b_out[layer]
        for j in range(NWB):
            checks += 1
            if got[j] != want[j]:
                print("TR_FULL FAIL: bias layer %d word %d got %016x want %016x" % (layer, j, got[j], want[j]))
                fails += 1
    dwr = w.rd(DWR_CNT)
    st_end = w.rd(STATUS)
    if dwr != DWR_ALL:
        print("TR_FULL FAIL: DWR_CNT %d want %d" % (dwr, DWR_ALL)); fails += 1
    if st_end & 0x180:
        print("TR_FULL FAIL: record fault bits status %08x" % st_end); fails += 1
    if opt_by_layer.keys() != {0, 1} or bias_by_layer.keys() != {0, 1}:
        print("TR_FULL FAIL: optimizer walks seen weight %s bias %s" % (sorted(opt_by_layer), sorted(bias_by_layer))); fails += 1
    print("TR_FULL step: %d window requests, %d values, clocks %d, dwr %d, %.2f s, checks %d"
          % (req_idx, win_values, w.rd(CLOCKS), dwr, dt, checks))
    if fails == 0:
        print("TR_FULL PASS: softmax -> backward -> optimizer step on silicon, %d checks exact" % checks)
        return 0
    print("TR_FULL FAIL: %d failures" % fails)
    return 1

if __name__ == "__main__":
    sys.exit(main())
