#!/usr/bin/env python3
"""tr_run.py -- ONE TRAINING STEP ON SILICON, driven through the training window of `engine_top`.

This is the board twin of `rtl/tb/tb_engine_top.sv`: the same two-layer tiny model (16 images, 16 features, 16 classes),
the same descriptor words, the same two steps (a zero window, then a pattern window), the same record read-back. It
uses the same AXI-Lite page at 0x43C00000 and the same four-byte aligned addresses the simulation bench uses.

THE WINDOW MAP (byte offsets, see rtl-plan 5.180):
    0x000        inference register file (ID at 0x00 reads 0x46504734)
    0x100 + (layer << 7) + (field << 2)   descriptor word, field 0..31 as `tr_regs`; layer 0 field 0 = control word
    0x300 STATUS   [0] busy [1] done (sticky) [2] opt_w_pend [3] opt_b_pend [4] win_req [6:5] win_sel [15:12] layer
    0x304 ACK      [0] win_ack [1] opt_w_done [2] opt_b_done  (one-clock pulses)
    0x308 CLOCKS
    0x30C DWR_CNT  record words written
    0x310 REC_BASE DDR byte address of record word 0 (the AXI4 record master's base, latched at the step start)
    0x31C WIN_ADDR / 0x320 WIN_LO / 0x324 WIN_HI / 0x328 WIN_CNT   the operand window fill port

THE RECORDS GO TO DDR, NOT TO A FABRIC BUFFER (ADR-049). The processing system allocates a buffer, writes its physical
address to REC_BASE, and the engine's AXI4 master writes each record word to `REC_BASE + word*8`. The buffer is
invalidated after each step and read directly.

WHY TWO STEPS. Step one fills the operand window with zeros, so every gradient is zero and every gradient record word
reads zero in DDR: that proves the record path carries the bit pattern the fabric wrote. Step two fills the window
with a non-zero pattern: the 24 gradient record words must equal the simulation bench's own numbers (printed here and
compared against the golden list, which is written by tb_engine_top's run).
"""
import ctypes
import mmap
import os
import sys
import time

import numpy as np

from pynq import Overlay, allocate

NL = 2
NIMG = 16
NFEAT = 16
NCLS = 16
NREG_W = (NFEAT // 16) * NCLS
NREG_A = (NIMG // 16) * NFEAT
DWR_ONE = (NREG_W + NREG_A) * 12
DWR_ALL = DWR_ONE * NL

# descriptor field numbers, from tr_regs
F_PA, F_PZ, F_PW, F_PGDW, F_PGDA = 2, 3, 4, 5, 6
F_NIMG, F_NFEAT, F_NCLS, F_NBA, F_NGA, F_NGW = 7, 8, 9, 10, 11, 12
F_BASA, F_BASZ, F_BASW, F_RECB, F_RECS, F_NRW, F_NRA = 13, 14, 15, 16, 17, 18, 19
F_GOFFW, F_GOFFA = 20, 21
F_ONBW, F_ONBB, F_OPW, F_OPB, F_OPGW, F_OPGB = 22, 23, 24, 25, 26, 27

STATUS, ACK, CLOCKS, DWR_CNT = 0x300, 0x304, 0x308, 0x30C
REC_BASE = 0x310
WIN_ADDR, WIN_LO, WIN_HI, WIN_CNT = 0x31C, 0x320, 0x324, 0x328
REC_WORDS = 4096

# GOLDEN_FROM_SIM is filled by the bench run: layer l, word k of the gradient field for the pattern step.
GOLDEN = [
    0x0000007380000000, 0x00000000ff570000, 0xff900000000000f6,
    0x0000ffae00000000, 0x0000000000de0000, 0x007b00000000ff54,
    0x0000ff9400000000, 0x00000000ff780000, 0xff580000000000ca,
    0x0000003900000000, 0x00000000ffda0000, 0x00e600000000ff4d,
    0x0000006880000000, 0x00000000ff490000, 0xffbb0000000000d1,
    0x0000ffd380000000, 0x0000000000d60000, 0x006200000000ff50,
    0x0000ffbc00000000, 0x00000000ff940000, 0xff56000000000132,
    0x0000001200000000, 0x00000000ffcf8000, 0x014200000000ff76,
]


def daddr(layer, field):
    return 0x100 + (layer << 7) + (field << 2)


def pattern_value(win_objs, pat):
    """The same value the bench writes: a position sensitive pattern with both signs, ((n*37 + 11) mod 23) - 11,
    scaled by 2^20, plus pat. 40-bit two's complement."""
    if pat == 0:
        return 0
    iv = (((win_objs * 37 + 11) % 23) - 11) * (1 << 34) + pat
    return iv & 0xFFFFFFFFFF


class Window:
    def __init__(self):
        # THE BITSTREAM IS LOADED BEFORE THE WINDOW IS MAPPED, the way every board script here does it.
        self.ol = Overlay("fwd.bit", download=True)
        self.fd = os.open("/dev/mem", os.O_RDWR | os.O_SYNC)
        self.pg = mmap.mmap(self.fd, 4096, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE,
                            offset=0x43C00000)
        # SINGLE 32 BIT STORES, NOT `struct.pack_into`. Measured on the board: `struct.pack_into("<I", ...)` writes
        # the four bytes one at a time, and each byte reaches the fabric as its own AXI-Lite write (five handshakes
        # for one Python store; `dw_count` moved by five). A ctypes c_uint32 store is one 32-bit AXI-Lite write.
        self.arr = (ctypes.c_uint32 * 1024).from_buffer(self.pg)

    def wr(self, off, v):
        self.arr[off >> 2] = v & 0xFFFFFFFF

    def rd(self, off):
        return int(self.arr[off >> 2])

    def wr64(self, off_lo, off_hi, v):
        self.wr(off_lo, v & 0xFFFFFFFF)
        self.wr(off_hi, (v >> 32) & 0xFFFFFFFF)

    def rd64(self, off_lo, off_hi):
        lo = self.rd(off_lo)
        hi = self.rd(off_hi)
        return lo | (hi << 32)


def prog_descriptor(w):
    for l in range(NL):
        w.wr(daddr(l, F_PA), 40)
        w.wr(daddr(l, F_PZ), 38)
        w.wr(daddr(l, F_PW), 36)
        w.wr(daddr(l, F_PGDW), 30)
        w.wr(daddr(l, F_PGDA), 30)
        w.wr(daddr(l, F_NIMG), NIMG)
        w.wr(daddr(l, F_NFEAT), NFEAT)
        w.wr(daddr(l, F_NCLS), NCLS)
        w.wr(daddr(l, F_NBA), 1)
        w.wr(daddr(l, F_NGA), 1)
        w.wr(daddr(l, F_NGW), 1)
        w.wr(daddr(l, F_BASA), 0)
        w.wr(daddr(l, F_BASZ), 1)
        w.wr(daddr(l, F_BASW), 2)
        w.wr(daddr(l, F_RECB), 1024 * l)
        w.wr(daddr(l, F_RECS), 32)
        w.wr(daddr(l, F_NRW), NREG_W)
        w.wr(daddr(l, F_NRA), NREG_A)
        w.wr(daddr(l, F_ONBW), NREG_W)
        w.wr(daddr(l, F_ONBB), 1)
        w.wr(daddr(l, F_OPW), 42)
        w.wr(daddr(l, F_OPB), 42)
        w.wr(daddr(l, F_OPGW), 30)
        w.wr(daddr(l, F_OPGB), 30)
    for l in range(NL):
        w.wr(daddr(l, F_GOFFW), 20)
        w.wr(daddr(l, F_GOFFA), 20)


def fill_window(w, pat, win_objs):
    """Fill the operand window for the request on STATUS. Every operand here is one block of sixteen images by sixteen
    positions: 16 records of 16 positions = 256 values, written as WIN_ADDR, then sixteen (WIN_LO, WIN_HI) pairs."""
    for i in range(16):
        w.wr(WIN_ADDR, i << 6)
        for p in range(16):
            v = pattern_value(win_objs, pat)
            w.wr(WIN_LO, v & 0xFFFFFFFF)
            w.wr(WIN_HI, (v >> 32) & 0xFF)
            win_objs += 1
    return win_objs


def run_step(w, pat, verbose=False):
    win_objs = 0
    t0 = time.time()
    w.wr(daddr(0, 0), (1 << 8) | NL)
    polls = 0
    while True:
        st = w.rd(STATUS)
        if st & 0x10:                      # win_req
            win_objs = fill_window(w, pat, win_objs)
            w.wr(ACK, 1)                   # win_ack pulse
        if st & 0x04:                      # opt_w_pend
            w.wr(ACK, 2)                   # opt_w_done pulse
        if st & 0x08:                      # opt_b_pend
            w.wr(ACK, 4)                   # opt_b_done pulse
        if st & 0x02:                      # sticky done
            break
        polls += 1
        if polls > 2000000:
            raise SystemExit("TR_RUN FAIL: the step never finished, STATUS %08x" % st)
    dt = time.time() - t0
    if verbose:
        print("TR_RUN step pat %d: %.3f s, %d polls, %d window values, clocks %d, dwr %d"
              % (pat, dt, polls, win_objs, w.rd(CLOCKS), w.rd(DWR_CNT)))
    return w.rd(DWR_CNT), w.rd(CLOCKS)


def main():
    w = Window()
    ident = w.rd(0x00)
    print("TR_RUN inference ID at 0x00 = 0x%08x" % ident)
    if ident != 0x46504734:
        print("TR_RUN FAIL: the inference register file does not answer; bitstream or address is wrong")
        return 1

    prog_descriptor(w)
    # THE RECORD MEMORY IN DDR: a page-aligned buffer for the AXI4 record master. `REC_BASE` is latched by the
    # fabric on the step start, so it is written once here and stays valid for both steps.
    rec_buf = allocate(shape=(REC_WORDS,), dtype=np.uint64)
    rec_phys = rec_buf.physical_address
    if rec_phys & 0xFFF:
        print("TR_RUN FAIL: record buffer physical address 0x%08x is not 4 KB aligned" % rec_phys)
        return 1
    w.wr(REC_BASE, rec_phys)
    print("TR_RUN record buffer %d bytes at 0x%08x" % (rec_buf.nbytes, rec_phys))
    got = w.rd(daddr(0, F_NIMG))
    print("TR_RUN n_img read back %d (want %d)" % (got, NIMG))
    if got != NIMG:
        print("TR_RUN FAIL: descriptor read-back")
        return 1
    st = w.rd(STATUS)
    print("TR_RUN status before any step = 0x%08x" % st)
    if st != 0:
        print("TR_RUN FAIL: status before a step is not zero")
        return 1

    fails = 0
    # ---- step one: zeros. Every gradient record word reads zero.
    dwr, clk = run_step(w, 0, verbose=True)
    if dwr != DWR_ALL:
        print("TR_RUN FAIL: zero step wrote %d record words, want %d" % (dwr, DWR_ALL))
        fails += 1
    win_cnt = w.rd(WIN_CNT)
    if win_cnt != 4 * NL * 256:
        print("TR_RUN FAIL: WIN_CNT %d, want %d" % (win_cnt, 4 * NL * 256))
        fails += 1
    rec_buf.invalidate()
    rec_words = np.asarray(rec_buf).astype(np.uint64)
    for l in range(NL):
        for k in range(12):
            v = int(rec_words[1024 * l + 20 + k])
            if v != 0:
                print("TR_RUN FAIL: layer %d zero step record word %d reads %016x" % (l, 20 + k, v))
                fails += 1
                break
    print("TR_RUN zero step: records read zero, WIN_CNT %d" % win_cnt)

    # ---- step two: pattern. The 24 gradient record words must match the simulation bench.
    dwr, clk = run_step(w, 5, verbose=True)
    if dwr != 2 * DWR_ALL:
        print("TR_RUN FAIL: after two steps DWR_CNT is %d, want %d" % (dwr, 2 * DWR_ALL))
        fails += 1
    rec_buf.invalidate()
    rec_words = np.asarray(rec_buf).astype(np.uint64)
    words = []
    nz = 0
    for l in range(NL):
        for k in range(12):
            v = int(rec_words[1024 * l + 20 + k])
            words.append(v)
            if v != 0:
                nz += 1
    print("TR_RUN pattern step: %d of %d record words are non-zero" % (nz, len(words)))
    print("TR_RUN record words:")
    for i, v in enumerate(words):
        print("TR_RUN   [%2d] %016x" % (i, v))
    if nz == 0:
        print("TR_RUN FAIL: the pattern step wrote all zero records")
        fails += 1
    if GOLDEN is not None:
        for i, (a, e) in enumerate(zip(words, GOLDEN)):
            if a != e:
                print("TR_RUN FAIL: record word %d is %016x, want %016x" % (i, a, e))
                fails += 1
    # ---- the record master's two sticky fault bits must both be clear: [7] buffer overflow, [8] AXI error
    st_end = w.rd(STATUS)
    if st_end & 0x180:
        print("TR_RUN FAIL: STATUS 0x%08x has a record fault bit set (bit 7 overflow, bit 8 AXI error)" % st_end)
        fails += 1
    # ---- the inference register file is still alive after the training window use
    ident2 = w.rd(0x00)
    if ident2 != 0x46504734:
        print("TR_RUN FAIL: inference ID reads 0x%08x after the training steps" % ident2)
        fails += 1
    if fails == 0:
        print("TR_RUN PASS: one training step on silicon, %d record words exact" % len(words))
        return 0
    print("TR_RUN FAIL: %d failures" % fails)
    return 1


if __name__ == "__main__":
    sys.exit(main())
