#!/usr/bin/env python3
"""auto_step.py -- prove one autonomous segment on the LANES=64 fabric.

The host configures the job once:
  * the wide 784-64-64-16 store (three layers, 10 real classes plus 6 padded),
  * the forward model descriptor table and packed weights,
  * the biases,
  * the stage-2 backward plan, its weight stream and its DDR record base,
  * the ring/stream registers, the labels and the softmax configuration,
and then writes one start word.  The fabric runs forward, masked softmax, dZ fill and stage-2 backward.
The host only reads the final logits, dZ, loss and DDR records for comparison against the Python chain.
"""
import argparse, ctypes, json, mmap, os, sys, time
import numpy as np
from pynq import Overlay, allocate, Clocks

HERE = os.path.dirname(os.path.abspath(__file__))
for p in (os.path.join(HERE, "pylib"), os.path.join(HERE, "..", "python")):
    if os.path.isdir(p) and p not in sys.path:
        sys.path.insert(0, p)
import fixp_train as F
import fixp_softmax as S
import block_gemm
import model_compiler as MC
import model

FMT = F.FMT
M_, BIAS_, OFF = F.fields_of(FMT)
PB = OFF - F.PB_FRAC
LANES = 64
BATCH = 16
PTS = [45, 51, 52]
VALID = 10
VALID_MASK = (1 << VALID) - 1
P_IN = 60
SHIFT = PTS[2] - OFF + 16


def build_store():
    p = model.init_params(42, dtype=np.float32, width=64)
    out = []
    for W, N, P in [(p["W1"], 64, PTS[0]), (p["W2"], 64, PTS[1]), (p["W3"], 16, PTS[2])]:
        Wp = np.zeros((W.shape[0], N), dtype=np.float32)
        Wp[:, :W.shape[1]] = W
        e = int(np.ceil(np.log2(np.abs(W).max())))
        P0 = OFF - 36 + e
        Wi = np.rint(Wp.astype(np.float64) * 2.0 ** (OFF - P0)).astype(np.int64)
        c, s = F.encode_blocks_sr(np.ascontiguousarray(Wi.T), P0, FMT, None, "nearest")
        out.append({"wc": np.ascontiguousarray(c.T), "ws": np.ascontiguousarray(s.T),
                    "b": np.zeros(N, dtype=np.int64), "pb": PB, "p": P})
    return out


def chain_reference(xb, store, pts):
    """Exact hardware forward chain: encode at the layer's point, GEMM at the fixed point, relu, requant mask."""
    ac, asc, _ = F.encode_blocks(xb.astype(np.int64), P_IN, "nearest", FMT)
    caches = []
    for l in range(3):
        lay = store[l]
        P = pts[l]
        acc, ovf, nan = block_gemm.block_gemm(ac, asc, lay["wc"], lay["ws"], P, FMT)
        if ovf.any() or nan.any():
            raise RuntimeError("reference layer %d saturated/NaN" % l)
        z = acc + F.shift_rn(lay["b"], int(lay["pb"]) - P)[None, :]
        caches.append({"ac": ac.copy(), "asc": asc.copy(), "P": P, "z": z.copy()})
        if l < 2:
            a = np.maximum(z, 0)
            d = pts[l + 1] - P
            if d > 0:
                a = (a >> d) << d
            ac, asc, _ = F.encode_blocks(a, P, "nearest", FMT)
    return caches


class Fabric:
    # custom AXI4-MM stream masters (rtl/stream/dma_fold_bd.v) at 0x40400000
    CTRL, STATUS, ACT_BASE, ACT_BEATS, RES_BASE, RES_BEATS = 0x00, 0x04, 0x08, 0x0C, 0x10, 0x14
    DESC_IDX, DESC_DATA = 0x24, 0x28

    def __init__(self):
        self.fd = os.open("/dev/mem", os.O_RDWR | os.O_SYNC)
        self.pg = mmap.mmap(self.fd, 4096, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE,
                            offset=0x43C00000)
        self.arr = (ctypes.c_uint32 * 1024).from_buffer(self.pg)
        self.dm = mmap.mmap(self.fd, 0x10000, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE,
                            offset=0x40400000)
        self.dm32 = (ctypes.c_uint32 * (0x10000 // 4)).from_buffer(self.dm)
        self.dm32[self.CTRL >> 2] = 0
        self.ol = Overlay("fwd.bit", download=True)
        Clocks.fclk0_mhz = 100.0
        if self.rd(0x00) != 0x46504734:
            raise RuntimeError("wrong inference register file ID")

    def wr(self, o, v):
        self.arr[o >> 2] = int(v) & 0xFFFFFFFF

    def rd(self, o):
        return int(self.arr[o >> 2])

    def dwr(self, o, v):
        self.dm32[o >> 2] = int(v) & 0xFFFFFFFF

    def drd(self, o):
        return int(self.dm32[o >> 2])

    def dma_read_start(self, phys, nbytes):
        if nbytes & 7:
            raise RuntimeError("DMA read length not 8-byte aligned: %d" % nbytes)
        self.dwr(self.ACT_BASE, int(phys) & 0xFFFFFFFF)
        self.dwr(self.ACT_BEATS, int(nbytes) // 8)
        self.dwr(self.CTRL, 1)

    def dma_write_start(self, phys, nbytes):
        if nbytes & 7:
            raise RuntimeError("DMA write length not 8-byte aligned: %d" % nbytes)
        self.dwr(self.RES_BASE, int(phys) & 0xFFFFFFFF)
        self.dwr(self.RES_BEATS, int(nbytes) // 8)
        self.dwr(self.CTRL, 2)

    def dma_wait_read(self, timeout=5.0):
        t0 = time.perf_counter()
        while True:
            st = self.drd(self.STATUS)
            if st & 0x04:
                raise RuntimeError("DMA read error status 0x%08x" % st)
            if st & 0x02:
                return st
            if time.perf_counter() - t0 > timeout:
                raise RuntimeError("DMA read timeout status 0x%08x" % st)
            time.sleep(0.0002)

    def dma_wait_write(self, timeout=5.0):
        t0 = time.perf_counter()
        while True:
            st = self.drd(self.STATUS)
            if st & 0x20:
                raise RuntimeError("DMA write error status 0x%08x" % st)
            if st & 0x10:
                return st
            if time.perf_counter() - t0 > timeout:
                raise RuntimeError("DMA write timeout status 0x%08x" % st)
            time.sleep(0.0002)

    def write_forward(self, cm, wphys_f):
        for l, words in enumerate(cm.descriptors):
            for w, val in enumerate(words):
                if w == 3:
                    val = (int(val) + int(wphys_f)) & 0xFFFFFFFF
                self.wr(self.DESC_IDX, (w << 4) | l)
                self.wr(self.DESC_DATA, int(val) & 0xFFFFFFFF)
        for addr, vals in cm.biases:
            self.wr(0x40, int(addr))
            for k in range(LANES):
                v = int(vals[k]) & ((1 << 48) - 1)
                self.wr(0x44, v & 0xFFFFFFFF)
                self.wr(0x48, (v >> 32) & 0xFFFF)

    def write_plan(self, plan, wphys_t, rec_phys):
        for l in range(3):
            for fid, val in plan.descriptor_fields(l, wphys_t):
                self.wr(0x100 + (l << 7) + (fid << 2), int(val) & 0xFFFFFFFF)
        self.wr(0x310, int(rec_phys) & 0xFFFFFFFF)
        # nlayer count written WITHOUT the mode bit, so this write does not start the stage by itself
        self.wr(0x100, 3)
        self.wr(0x440, 1)   # stage-2 mode comes from its own register

    def read_auto48(self, sel, idx):
        self.wr(0x40C, sel)
        self.wr(0x408, int(idx))
        lo = self.rd(0x410)
        hi = self.rd(0x414)
        return (lo | (hi << 32)) & ((1 << 48) - 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/home/xilinx/fpg4/wide_batch0.npz")
    ap.add_argument("--check", action="store_true", default=True)
    args = ap.parse_args()
    dat = np.load(args.data)
    xb = dat["xb"].astype(np.int64)
    yb = dat["yb"].astype(np.int64)
    store = build_store()
    layers = [MC.Layer.from_arrays(l["wc"], l["ws"], l["b"], l["p"]) for l in store]
    ms = MC.ModelStore(layers=layers)
    target = MC.Target(lanes=64, batch=BATCH, max_layers=3, ring_base=0, ring_windows=16,
                       enc_rgn=8, enc_base0=784, enc_base_step=64)
    cm = MC.compile_model(ms, target)
    plan = MC.compile_training_plan(ms, MC.TrainingTarget(batch=BATCH))
    print("AUTO model weights %d bytes, bias words %d, record words %d, activation blocks %d"
          % (len(cm.weights), len(cm.biases), plan.record_words, plan.activation_blocks), flush=True)

    # input activation stream
    ac, asc, _ = F.encode_blocks(xb, P_IN, "nearest", FMT)
    stream = bytearray()
    for im in range(BATCH):
        for bb in range(49):
            for i in range(16):
                stream.append(int(ac[im, bb * 16 + i]) & 0xF)
            stream.append(int(asc[im, bb]) & 0xFF)
    stream = bytes(stream)

    # reference chain and masked backward
    caches = chain_reference(xb, store, PTS)
    zq = F.shift_rn(caches[2]["z"], SHIFT)
    p_ref, dz_ref, loss_mean_ref, st_ref = S.softmax_ce_int(zq, yb, batch=BATCH, frac=16, valid=VALID)
    loss_rows_ref = []
    for im in range(BATCH):
        _, _, lr, _ = S.softmax_ce_int(zq[im:im + 1], yb[im:im + 1], batch=BATCH, frac=16, valid=VALID)
        loss_rows_ref.append(int(lr))
    orig_sm = F.fixp_softmax.softmax_ce_int

    def masked_sm(z, target, batch=None, frac=0, valid=None):
        return orig_sm(z, target, batch=batch, frac=frac, valid=(VALID if valid is None else valid))

    F.fixp_softmax.softmax_ce_int = masked_sm
    grad_ref, loss_ref, _ = F.backward_fp4(caches, store, yb, None, False, FMT)
    F.fixp_softmax.softmax_ce_int = orig_sm
    print("AUTO reference loss_mean %d shift %d" % (loss_mean_ref, SHIFT), flush=True)

    hw = Fabric()
    hw.wbuf_f = allocate(shape=(len(cm.weights),), dtype=np.uint8)
    hw.wbuf_f[:] = np.frombuffer(cm.weights, np.uint8)
    hw.wbuf_f.flush()
    hw.wbuf_t = allocate(shape=(len(plan.weights),), dtype=np.uint8)
    hw.wbuf_t[:] = np.frombuffer(plan.weights, np.uint8)
    hw.wbuf_t.flush()
    hw.abuf = allocate(shape=(len(stream),), dtype=np.uint8)
    hw.abuf[:] = np.frombuffer(stream, np.uint8)
    hw.abuf.flush()
    hw.rec_buf = allocate(shape=(plan.record_words,), dtype=np.uint64)
    hw.rec_buf[:] = 0
    hw.rec_buf.flush()
    wphys_f = int(hw.wbuf_f.physical_address)
    wphys_t = int(hw.wbuf_t.physical_address)
    rec_phys = int(hw.rec_buf.physical_address)
    print("AUTO buffers fwd 0x%08x st2 0x%08x rec 0x%08x stream %d bytes"
          % (wphys_f, wphys_t, rec_phys, len(stream)), flush=True)

    hw.write_forward(cm, wphys_f)
    hw.write_plan(plan, wphys_t, rec_phys)
    # ring / stream registers
    hw.wr(0xAC, 0)       # win_base
    hw.wr(0xB0, 49)      # win_blk
    hw.wr(0xB4, BATCH)   # win_n
    hw.wr(0xBC, BATCH)   # img_n
    hw.wr(0xC0, 1)       # acc_words
    hw.wr(0x18, 0)       # unused in model mode
    hw.wr(0xE8, 0)
    # labels and softmax config
    for w in range(4):
        lw = 0
        for b in range(4):
            lw |= (int(yb[w * 4 + b]) & 0xFF) << (8 * b)
        hw.wr(0x418 + 4 * w, lw)
    hw.wr(0x428, SHIFT & 0xFF)
    hw.wr(0x42C, (VALID_MASK << 16) | (4 << 8) | 16)
    # clear the streaming front end before arming the DMA stream
    hw.wr(0x04, 0x2)
    time.sleep(0.002)
    hw.wr(0x04, 0x0)
    time.sleep(0.002)
    # load the input stream through the custom AXI4-MM reader; the ring holds all sixteen images
    hw.abuf.flush()
    hw.dma_read_start(hw.abuf.physical_address, len(stream))
    hw.dma_wait_read()
    # one start word and no host data or control writes until the segment finishes
    clocks0 = hw.rd(0x404)
    t0 = time.perf_counter()
    hw.wr(0x400, 1)
    st = 0
    while True:
        st = hw.rd(0x400)
        if st & 2:
            break
        if st & 4:
            raise RuntimeError("auto controller error status 0x%08x" % st)
        if time.perf_counter() - t0 > 15.0:
            raise RuntimeError("auto controller timeout status 0x%08x" % st)
        time.sleep(0.0005)
    wall = time.perf_counter() - t0
    clocks = hw.rd(0x404)
    clocks_delta = (clocks - clocks0) & 0x1FFFFFF
    print("AUTO STATUS 0x%08x clocks %d clocks_delta %d wall %.4f s" % (st, clocks, clocks_delta, wall), flush=True)
    if not (st & 2) or (st & 4):
        raise RuntimeError("auto segment failed status 0x%08x" % st)

    # readback logits, dZ and loss
    logits = np.zeros((BATCH, 16), dtype=np.int64)
    for im in range(BATCH):
        for k in range(16):
            v = hw.read_auto48(0, im * 16 + k)
            if v & (1 << 47):
                v -= 1 << 48
            logits[im, k] = v
    dz_hw = np.zeros((BATCH, 16), dtype=np.int64)
    for im in range(BATCH):
        for k in range(16):
            v = hw.read_auto48(1, im * 16 + k) & 0xFFFFFFFF
            if v & 0x80000000:
                v -= 1 << 32
            dz_hw[im, k] = v
    losses_hw = []
    for im in range(BATCH):
        v = hw.read_auto48(2, im) & 0xFFFFFFFF
        if v & 0x80000000:
            v -= 1 << 32
        losses_hw.append(v)

    print("AUTO logits[0] %s" % logits[0].tolist(), flush=True)
    if args.check:
        if not np.array_equal(logits, caches[2]["z"]):
            bad = np.argwhere(logits != caches[2]["z"])
            raise RuntimeError("logits differ at %s got %d want %d"
                               % (bad[0].tolist(), logits[tuple(bad[0])], caches[2]["z"][tuple(bad[0])]))
        if np.any(logits[:, VALID:] != 0):
            raise RuntimeError("padded logit columns are nonzero")
        if not np.array_equal(dz_hw, dz_ref):
            bad = np.argwhere(dz_hw != dz_ref)
            raise RuntimeError("dZ differs at %s got %d want %d"
                               % (bad[0].tolist(), dz_hw[tuple(bad[0])], dz_ref[tuple(bad[0])]))
        if np.any(dz_hw[:, VALID:] != 0):
            raise RuntimeError("padded dZ columns are nonzero")
        if losses_hw != loss_rows_ref:
            raise RuntimeError("loss rows differ got %s want %s" % (losses_hw, loss_rows_ref))
        print("AUTO logits 256 exact, dZ 256 exact, losses 16 exact, padded columns zero", flush=True)

    # stage-2 records
    dwr = hw.rd(0x30C)
    want_dwr = sum(cl.nrec_w + cl.nrec_b for cl in plan.layers) * 12
    if args.check and dwr != want_dwr:
        raise RuntimeError("stage-2 record words %d want %d" % (dwr, want_dwr))
    hw.rec_buf.invalidate()
    rec = np.asarray(hw.rec_buf)
    if args.check:
        nbad = 0
        for l in range(3):
            cl = plan.layers[l]
            g = grad_ref[l]["g"]
            gb = grad_ref[l]["gb"]
            K, N = store[l]["wc"].shape
            kb = K // 16
            outb = (N + 15) // 16
            for b0 in range(outb):
                for k in range(kb):
                    for ci in range(16):
                        r = ((b0 * kb + k) * 16) + ci
                        base = int(cl.rec_base) + r * 32 + 20
                        rv = 0
                        for j in range(12):
                            rv |= (int(rec[base + j]) & ((1 << 64) - 1)) << (64 * j)
                        for f in range(16):
                            got = (rv >> (48 * f)) & ((1 << 48) - 1)
                            if got & (1 << 47):
                                got -= 1 << 48
                            c = b0 * 16 + ci
                            want = int(g[k * 16 + f, c]) if c < N else 0
                            if got != want:
                                nbad += 1
                                if nbad <= 8:
                                    print("AUTO dW mismatch l%d c%d f%d got %d want %d" % (l, c, f, got, want))
                for b0 in range(outb):
                    base = int(cl.rec_stride) + b0 * 32 + 26
                    rv = 0
                    for j in range(12):
                        rv |= (int(rec[base + j]) & ((1 << 64) - 1)) << (64 * j)
                    for f in range(16):
                        got = (rv >> (48 * f)) & ((1 << 48) - 1)
                        if got & (1 << 47):
                            got -= 1 << 48
                        want = int(gb[b0 * 16 + f]) if b0 * 16 + f < N else 0
                        if got != want:
                            nbad += 1
                            if nbad <= 8:
                                print("AUTO db mismatch l%d b%d f%d got %d want %d" % (l, b0, f, got, want))
            print("AUTO layer %d dW/db checked" % l, flush=True)
        if nbad:
            raise RuntimeError("stage-2 record mismatches: %d" % nbad)
        print("AUTO PASS: logits 256, dZ 256, losses 16, records %d words, clocks %d, wall %.3f s"
              % (dwr, clocks, wall), flush=True)


if __name__ == "__main__":
    main()
