#!/usr/bin/env python3
"""aux_run.py -- optimizer record blocks and the 16-class softmax block, through engine_top AXI-Lite staging.

Reads tb/vec_optim_loop.txt (the optimizer fixture) and tb/softmax16_vectors.txt (the softmax fixture),
drives the training-window registers 0x330..0x3A4, and checks every answer against the Python fixture.
"""
import ctypes, mmap, os, sys, time
import numpy as np
from pynq import Overlay

N = 16
NWW, NWB = 32, 38
OFF_ME_W, OFF_VM_W, OFF_VE_W, OFF_WC_W, OFF_WS_W, OFF_G_W = 256, 320, 960, 1152, 1216, 1280
OFF_ME_B, OFF_VM_B, OFF_VE_B, OFF_WC_B, OFF_WS_B, OFF_G_B = 640, 704, 1344, 1536, 1600, 1664

def s64(x):
    v = int(x, 16)
    return v - (1 << 64) if v >> 63 else v

def pack_record(is_bias, mm, vm, ve, wc, g, me, ws):
    nw = NWB if is_bias else NWW
    mw = 40 if is_bias else 16
    off_me, off_vm, off_ve, off_wc, off_ws, off_g = (
        (OFF_ME_B, OFF_VM_B, OFF_VE_B, OFF_WC_B, OFF_WS_B, OFF_G_B) if is_bias else
        (OFF_ME_W, OFF_VM_W, OFF_VE_W, OFF_WC_W, OFF_WS_W, OFF_G_W))
    r = 0
    for i in range(N):
        r |= (int(mm[i]) & ((1 << mw) - 1)) << (i * mw)
        r |= (int(vm[i]) & ((1 << 40) - 1)) << (off_vm + i * 40)
        r |= (int(ve[i]) & ((1 << 11) - 1)) << (off_ve + i * 11)
        r |= (int(wc[i]) & 0xF) << (off_wc + i * 4)
        r |= (int(g[i]) & ((1 << 48) - 1)) << (off_g + i * 48)
    r |= (int(me) & 0x7FF) << off_me
    r |= (int(ws) & 0xFF) << off_ws
    return [(r >> (64 * k)) & ((1 << 64) - 1) for k in range(nw)]

class Board:
    def __init__(self):
        self.ol = Overlay("fwd.bit", download=True)
        fd = os.open("/dev/mem", os.O_RDWR | os.O_SYNC)
        self.pg = mmap.mmap(fd, 4096, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE, offset=0x43C00000)
        self.arr = (ctypes.c_uint32 * 1024).from_buffer(self.pg)
    def wr(self, off, v):
        self.arr[off >> 2] = v & 0xFFFFFFFF
    def rd(self, off):
        return int(self.arr[off >> 2])

def load_rows(path):
    lines = open(path).read().splitlines()
    n = int(lines[0]); pos = 1; rows = []
    for _ in range(n):
        isb, P, eg, ct, at, me = map(int, lines[pos].split()); pos += 1
        ws = int(lines[pos]); pos += 1
        arr = []
        for _k in range(5):
            arr.append([s64(x) for x in lines[pos].split()]); pos += 1
        me_o = int(lines[pos]); ws_o = int(lines[pos + 1]); pos += 2
        outs = []
        for _k in range(6):
            outs.append([s64(x) for x in lines[pos].split()]); pos += 1
        rows.append(dict(isb=isb, P=P, eg=eg, ct=ct, at=at, me=me, ws=ws,
                         mm=arr[0], vm=arr[1], ve=arr[2], g=arr[3], wc=arr[4],
                         mm_o=outs[0], vm_o=outs[1], ve_o=outs[2], wc_o=outs[3], dw=outs[4], err=outs[5],
                         me_o=me_o, ws_o=ws_o))
    return rows

def opt_test(b):
    rows = load_rows("vec_optim_loop.txt")
    checks = fails = 0
    for r, row in enumerate(rows):
        isb = row["isb"]
        nw = NWB if isb else NWW
        # manual optimizer config
        b.wr(0x360, row["P"])
        b.wr(0x364, row["eg"] + 68)
        cv = row["ct"] & ((1 << 48) - 1)
        av = row["at"] & ((1 << 48) - 1)
        b.wr(0x368, cv & 0xFFFFFFFF); b.wr(0x36C, (cv >> 32) & 0xFFFF)
        b.wr(0x370, av & 0xFFFFFFFF); b.wr(0x374, (av >> 32) & 0xFFFF)
        rin = pack_record(isb, row["mm"], row["vm"], row["ve"], row["wc"], row["g"], row["me"], row["ws"])
        rout = pack_record(isb, row["mm_o"], row["vm_o"], row["ve_o"], row["wc_o"], row["g"], row["me_o"], row["ws_o"])
        b.wr(0x330, 0)
        for k in range(nw):
            b.wr(0x334, rin[k] & 0xFFFFFFFF)
            b.wr(0x338, (rin[k] >> 32) & 0xFFFFFFFF)
        b.wr(0x34C if isb else 0x348, 1)
        st = 0
        for _ in range(200000):
            st = b.rd(0x350)
            if (st & 4) and not (st & 3):
                break
        else:
            print("AUX_RUN FAIL: opt row %d no done status %08x" % (r, st)); fails += 1; continue
        checks += 2
        if ((st >> 3) & 1) != isb:
            print("AUX_RUN FAIL: opt row %d done_bias wrong status %08x" % (r, st)); fails += 1
        if (st >> 8) & 0xFFFF:
            print("AUX_RUN FAIL: opt row %d counters status %08x" % (r, st)); fails += 1
        for k in range(nw):
            b.wr(0x33C, k)
            lo = b.rd(0x340); hi = b.rd(0x344)
            w = lo | (hi << 32)
            checks += 1
            if w != rout[k]:
                print("AUX_RUN FAIL: opt row %d word %d got %016x want %016x" % (r, k, w, rout[k]))
                fails += 1
                if fails > 20: return checks, fails
        # read the computed optimizer step from A_DW through the new host window:
        # 0x3A8 selects one of 16 words, 0x3AC/0x3B0 return its low/high 32 bits.
        for i in range(N):
            b.wr(0x3A8, i)
            lo = b.rd(0x3AC); hi = b.rd(0x3B0)
            w = lo | (hi << 32)
            checks += 1
            if w != (row["dw"][i] & ((1 << 64) - 1)):
                print("AUX_RUN FAIL: opt row %d step %d got %016x want %016x"
                      % (r, i, w, row["dw"][i] & ((1 << 64) - 1)))
                fails += 1
                if fails > 20: return checks, fails
    return checks, fails

def sm_test(b):
    lines = open("softmax16_vectors.txt").read().splitlines()
    n = int(lines[0]); pos = 1
    checks = fails = 0
    for r in range(n):
        shift, frac, target, bshift = map(int, lines[pos].split()); pos += 1
        raw = list(map(int, lines[pos].split())); pos += 1
        wp = list(map(int, lines[pos].split())); pos += 1
        wdz = list(map(int, lines[pos].split())); pos += 1
        dead, tiny, loss = map(int, lines[pos].split()); pos += 1
        cfg = ((bshift & 0xFF) << 24) | ((target & 0xFF) << 16) | ((frac & 0xFF) << 8) | (shift & 0xFF)
        b.wr(0x380, cfg)
        b.wr(0x384, 0)
        for i in range(N):
            v = raw[i] & ((1 << 48) - 1)
            b.wr(0x388, v & 0xFFFFFFFF)
            b.wr(0x38C, (v >> 32) & 0xFFFF)
        b.wr(0x390, 1)
        st = 0
        for _ in range(200000):
            st = b.rd(0x394)
            if (st & 2) and not (st & 1):
                break
        else:
            print("AUX_RUN FAIL: sm row %d no done status %08x" % (r, st)); fails += 1; continue
        checks += 3
        if ((st >> 2) & 1) != dead:
            print("AUX_RUN FAIL: sm row %d dead status %08x" % (r, st)); fails += 1
        if ((st >> 3) & 1) != tiny:
            print("AUX_RUN FAIL: sm row %d tiny status %08x" % (r, st)); fails += 1
        got_loss = b.rd(0x3A4)
        if got_loss != (loss & 0xFFFFFFFF):
            print("AUX_RUN FAIL: sm row %d loss %08x want %08x" % (r, got_loss, loss & 0xFFFFFFFF)); fails += 1
        for i in range(N):
            b.wr(0x398, i); got = b.rd(0x39C); checks += 1
            if got != (wp[i] & 0xFFFFFFFF):
                print("AUX_RUN FAIL: sm row %d p[%d] %08x want %08x" % (r, i, got, wp[i] & 0xFFFFFFFF)); fails += 1
        for i in range(N):
            b.wr(0x398, 16 + i); got = b.rd(0x39C); checks += 1
            if got != (wdz[i] & 0xFFFFFFFF):
                print("AUX_RUN FAIL: sm row %d dz[%d] %08x want %08x" % (r, i, got, wdz[i] & 0xFFFFFFFF)); fails += 1
        sat = b.rd(0x3A0); checks += 1
        if sat != 0:
            print("AUX_RUN FAIL: sm row %d saturations %d" % (r, sat)); fails += 1
        if fails > 20: return checks, fails
    return checks, fails

def main():
    b = Board()
    ident = b.rd(0x00)
    print("AUX_RUN inference ID = 0x%08x" % ident)
    if ident != 0x46504734:
        print("AUX_RUN FAIL: wrong register file"); return 1
    t0 = time.time()
    oc, of = opt_test(b)
    sc, sf = sm_test(b)
    print("AUX_RUN optimizer %d checks %d fail, softmax %d checks %d fail, %.2f s"
          % (oc, of, sc, sf, time.time() - t0))
    if of == 0 and sf == 0:
        print("AUX_RUN PASS: optimizer rows and softmax rows exact on silicon")
        return 0
    print("AUX_RUN FAIL: %d failures" % (of + sf))
    return 1

if __name__ == "__main__":
    sys.exit(main())
