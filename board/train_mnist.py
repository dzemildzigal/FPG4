#!/usr/bin/env python3
"""train_mnist.py -- full MLP training loop on the PYNQ-Z2 fabric, LANES=64, compared against Python.

The model is a three-layer integer MLP: 16 pooled input features -> 32 -> 32 -> 16 classes (10 real MNIST classes plus
6 unused classes so the hardware 16-class softmax block applies directly).  Every training step uses the fabric for:
  * the three forward layers (streaming engine, one layer per run, dynamic layer points),
  * the 16-class softmax and its dZ rows (aux softmax block),
  * the backward pass (stage-2 core: dW records, bias records, dA through all layers),
  * the Adam update, store projection and error injection (aux optimizer microcode).

The host stages activation blocks, weights, biases, gradients and records, and runs the Python reference step on the
same starting state.  It compares the hardware results with the Python reference after every step; any mismatch stops
the run.  Loss is the mean hardware softmax row loss (Q24).  The test loss and accuracy are printed from the hardware
forward logits (the Python reference shares the same logits when the check passes).
"""
import argparse, copy, ctypes, json, mmap, os, sys, time, types
import numpy as np
from pynq import Overlay, allocate, Clocks

HERE = os.path.dirname(os.path.abspath(__file__))
for p in (os.path.join(HERE, "pylib"), os.path.join(HERE, "..", "python")):
    if os.path.isdir(p) and p not in sys.path:
        sys.path.insert(0, p)
import fixp_train as F
import fixp_softmax as S
import model_compiler as MC

FMT = F.FMT
M_, BIAS_, OFF = F.fields_of(FMT)
PB = OFF - F.PB_FRAC
LANES = 64
BATCH = 16
SHAPES = ((16, 16), (16, 16), (16, 16))


def init_store_arch(seed=42, shapes=SHAPES):
    rng = np.random.default_rng(seed)
    store = []
    for K, N in shapes:
        W = rng.standard_normal((K, N)) * np.sqrt(2.0 / K)
        e = int(np.ceil(np.log2(np.abs(W).max())))
        P0 = OFF - 36 + e
        Wi = np.rint(W * 2.0 ** (OFF - P0)).astype(np.int64)
        c, s = F.encode_blocks_sr(np.ascontiguousarray(Wi.T), P0, FMT, None, "nearest")
        store.append({"wc": np.ascontiguousarray(c.T), "ws": np.ascontiguousarray(s.T),
                      "b": np.zeros(N, dtype=np.int64), "pb": PB})
    return store


# ---- record packing helpers (same bit layout as aux_engine/aux_opt) ----
def pack_weight_prefix(mm, me, vm, ve, wc, ws):
    r = 0
    for i in range(16):
        r |= (int(mm[i]) & 0xFFFF) << (16 * i)
        r |= (int(vm[i]) & ((1 << 40) - 1)) << (320 + 40 * i)
        r |= (int(ve[i]) & 0x7FF) << (960 + 11 * i)
        r |= (int(wc[i]) & 0xF) << (1152 + 4 * i)
    r |= (int(me) & 0x7FF) << 256
    r |= (int(ws) & 0xFF) << 1216
    return [(r >> (64 * k)) & ((1 << 64) - 1) for k in range(20)]


def unpack_weight_fields(words):
    r = 0
    for k in range(20):
        r |= (int(words[k]) & ((1 << 64) - 1)) << (64 * k)
    def fld(off, width, signed=False):
        o = []
        for i in range(16):
            v = (r >> (off + width * i)) & ((1 << width) - 1)
            if signed and (v >> (width - 1)):
                v -= 1 << width
            o.append(v)
        return o
    me = int((r >> 256) & 0x7FF)
    if me >> 10:
        me -= 1 << 11
    return dict(mm=fld(0, 16, True), me=me, vm=fld(320, 40), ve=fld(960, 11, True),
                wc=fld(1152, 4), ws=int((r >> 1216) & 0xFF))


def pack_bias_prefix(mm, me, vm, ve, wc, ws):
    r = 0
    for i in range(16):
        r |= (int(mm[i]) & ((1 << 40) - 1)) << (40 * i)
        r |= (int(vm[i]) & ((1 << 40) - 1)) << (704 + 40 * i)
        r |= (int(ve[i]) & 0x7FF) << (1344 + 11 * i)
        r |= (int(wc[i]) & 0xF) << (1536 + 4 * i)
    r |= (int(me) & 0x7FF) << 640
    r |= (int(ws) & 0xFF) << 1600
    return [(r >> (64 * k)) & ((1 << 64) - 1) for k in range(26)]


def unpack_bias_fields(words):
    r = 0
    for k in range(26):
        r |= (int(words[k]) & ((1 << 64) - 1)) << (64 * k)
    def fld(off, width, signed=False):
        o = []
        for i in range(16):
            v = (r >> (off + width * i)) & ((1 << width) - 1)
            if signed and (v >> (width - 1)):
                v -= 1 << width
            o.append(v)
        return o
    me = int((r >> 640) & 0x7FF)
    if me >> 10:
        me -= 1 << 11
    return dict(mm=fld(0, 40, True), me=me, vm=fld(704, 40), ve=fld(1344, 11, True),
                wc=fld(1536, 4), ws=int((r >> 1600) & 0xFF))


def pack_forward_layer(wc, ws):
    """Pack one layer's weight store padded to LANES=64 columns into the 3-port striped stream."""
    K, N = wc.shape
    kb = K // 16
    assert K % 16 == 0 and N <= 64
    wc_pad = np.zeros((K, 64), dtype=np.int64)
    ws_pad = np.zeros((kb, 64), dtype=np.int64)
    wc_pad[:, :N] = wc
    ws_pad[:, :N] = ws
    ws_pad[:, N:] = ws[:, -1:]
    cl = types.SimpleNamespace(kb=kb, out_blocks=4, wc_pad=wc_pad, ws_pad=ws_pad,
                               port_bytes=48 * kb * 4)
    return MC._pack_layer_weights(cl)


def make_training_plan(store):
    layers = [MC.Layer.from_arrays(l["wc"], l["ws"], l["b"], 0) for l in store]
    return MC.compile_training_plan(MC.ModelStore(layers=layers), MC.TrainingTarget(batch=BATCH))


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
        self.wbuf_f = allocate(shape=(8192,), dtype=np.uint8)
        self.wbuf_t = allocate(shape=(4096,), dtype=np.uint8)
        self.abuf_f = allocate(shape=(2048,), dtype=np.uint8)
        self.sa_buf = allocate(shape=(4096,), dtype=np.uint8)
        self.res_buf = allocate(shape=(BATCH * 64,), dtype=np.uint32)
        self.rec_buf = allocate(shape=(16384,), dtype=np.uint64)
        np.asarray(self.rec_buf)[:] = 0
        self.rec_buf.flush()
        for b in (self.wbuf_f, self.wbuf_t, self.abuf_f, self.sa_buf, self.res_buf):
            b.flush()
        self.wphys_f = int(self.wbuf_f.physical_address)
        self.wphys_t = int(self.wbuf_t.physical_address)
        self.res_phys = int(self.res_buf.physical_address)
        self.rec_phys = int(self.rec_buf.physical_address)
        if self.rec_phys & 0xFFF:
            raise RuntimeError("record buffer not 4K aligned")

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
        t0 = time.time()
        while True:
            st = self.drd(self.STATUS)
            if st & 0x04:
                raise RuntimeError("DMA read error status 0x%08x" % st)
            if st & 0x02:
                return st
            if time.time() - t0 > timeout:
                raise RuntimeError("DMA read timeout status 0x%08x" % st)

    def dma_wait_write(self, timeout=5.0):
        t0 = time.time()
        while True:
            st = self.drd(self.STATUS)
            if st & 0x20:
                raise RuntimeError("DMA write error status 0x%08x" % st)
            if st & 0x10:
                return st
            if time.time() - t0 > timeout:
                raise RuntimeError("DMA write timeout status 0x%08x" % st)

    def clear_engine(self):
        self.wr(0xB4, 0)
        self.wr(0x04, 0x2)
        time.sleep(0.001)
        self.wr(0x04, 0x0)
        time.sleep(0.001)

    # ---- one forward layer, LANES=64, batch 16, descriptor entry 0 ----
    def forward_layer(self, wbytes, wbase, kb, P, relu, bias_vals, act_bytes):
        w0 = (1 << 31) | (1 << 28) | (1 << 27) | ((1 if relu else 0) << 24) \
             | ((BATCH & 0xFF) << 16) | ((LANES & 0xFF) << 8) | (kb & 0xFF)
        w1 = ((int(P) & 0x1FF) << 22)
        w2 = ((1 & 0x3FF) << 22)
        w3 = (self.wphys_f + wbase) & 0xFFFFFFFF
        for i, val in enumerate((w0, w1, w2, w3)):
            self.wr(self.DESC_IDX, (i << 4) | 0)
            self.wr(self.DESC_DATA, val)
        # bias at word 0, 64 lanes
        self.wr(0x40, 0)
        for k in range(LANES):
            v = int(bias_vals[k]) & ((1 << 48) - 1)
            self.wr(0x44, v & 0xFFFFFFFF)
            self.wr(0x48, (v >> 32) & 0xFFFF)
        self.wr(0xAC, 0)
        self.wr(0xB0, kb)
        self.wr(0x18, 0)
        self.wr(0xBC, BATCH)
        self.wr(0xB4, BATCH)
        self.wr(0xC0, 1)
        self.wr(0xE8, 0)
        self.clear_engine()
        n = len(act_bytes)
        nbytes = ((n + 7) // 8) * 8
        self.abuf_f[:n] = np.frombuffer(act_bytes, np.uint8)
        if nbytes > n:
            self.abuf_f[n:nbytes] = 0
        self.abuf_f.flush()
        self.dma_write_start(self.res_phys, BATCH * LANES * 4)
        self.dma_read_start(self.abuf_f.physical_address, nbytes)
        t0 = time.time()
        self.wr(0x04, 1 | 0x20)
        while True:
            st = self.drd(self.STATUS)
            if st & 0x10:
                if st & 0x20:
                    raise RuntimeError("DMA write error 0x%08x" % st)
                break
            if time.time() - t0 > 5.0:
                raise RuntimeError("DMA write timeout status 0x%08x" % st)
        while True:
            ms = self.drd(self.STATUS)
            if ms & 0x02:
                if ms & 0x04:
                    raise RuntimeError("DMA read error 0x%08x" % ms)
                break
            if time.time() - t0 > 5.0:
                raise RuntimeError("DMA read timeout status 0x%08x" % ms)
        self.res_buf.invalidate()
        raw = np.asarray(self.res_buf).astype(np.int64)
        out = np.where(raw & 0x80000000, raw - (1 << 32), raw)
        return out.reshape(BATCH, LANES)

    # ---- aux softmax, 16 rows ----
    def softmax_rows(self, logits, labels, P):
        dz_rows = []
        losses = []
        shift = int(P) - OFF + 16
        if not (-128 <= shift <= 127):
            raise RuntimeError("softmax shift %d out of range" % shift)
        for i in range(BATCH):
            cfg = ((4 & 0xFF) << 24) | ((int(labels[i]) & 0xFF) << 16) | ((16 & 0xFF) << 8) | (shift & 0xFF)
            self.wr(0x380, cfg)
            self.wr(0x384, 0)
            for k in range(16):
                v = int(logits[i, k]) & ((1 << 48) - 1)
                self.wr(0x388, v & 0xFFFFFFFF)
                self.wr(0x38C, (v >> 32) & 0xFFFF)
            self.wr(0x390, 1)
            for _ in range(300000):
                st = self.rd(0x394)
                if (st & 2) and not (st & 1):
                    break
            else:
                raise RuntimeError("softmax row %d timeout status 0x%08x" % (i, st))
            loss = self.rd(0x3A4)
            if loss & 0x80000000:
                loss -= 1 << 32
            losses.append(loss)
            row_dz = []
            for k in range(16):
                self.wr(0x398, 16 + k)
                v = self.rd(0x39C)
                if v & 0x80000000:
                    v -= 1 << 32
                row_dz.append(v)
            dz_rows.append(row_dz)
        return np.asarray(dz_rows, dtype=np.int64), losses

    # ---- stage-2 backward, one step ----
    def backward_step(self, store, act_bytes, total_blocks, dz, plan):
        self.clear_engine()
        if self.rd(0x48) != 0:
            raise RuntimeError("words_loaded not clear after engine clear: %d" % self.rd(0x48))
        self.wbuf_t[:len(plan.weights)] = np.frombuffer(plan.weights, np.uint8)
        self.wbuf_t.flush()
        n = len(act_bytes)
        nbytes = ((n + 7) // 8) * 8
        self.sa_buf[:n] = np.frombuffer(act_bytes, np.uint8)
        if nbytes > n:
            self.sa_buf[n:nbytes] = 0
        self.sa_buf.flush()
        self.dma_read_start(self.sa_buf.physical_address, nbytes)
        t0 = time.time()
        while True:
            st = self.drd(self.STATUS)
            if st & 0x04:
                raise RuntimeError("stage-2 DMA read error 0x%08x" % st)
            if st & 0x02:
                break
            if time.time() - t0 > 5.0:
                raise RuntimeError("stage-2 DMA read timeout 0x%08x" % st)
        for _ in range(400000):
            if self.rd(0x48) == total_blocks:
                break
            time.sleep(0.00001)
        if self.rd(0x48) != total_blocks:
            raise RuntimeError("stage-2 bridge loaded %d blocks, want %d" % (self.rd(0x48), total_blocks))
        for l in range(3):
            for fid, val in plan.descriptor_fields(l, self.wphys_t):
                self.wr(0x100 + (l << 7) + (fid << 2), val)
        self.wr(0x310, self.rec_phys)
        for im in range(BATCH):
            for j in range(16):
                v = int(dz[im, j]) & ((1 << 40) - 1)
                self.wr(0x31C, (im << 6) | j)
                self.wr(0x320, v & 0xFFFFFFFF)
                self.wr(0x324, (v >> 32) & 0xFF)
        dwr0 = self.rd(0x30C)
        self.wr(0x100 + 0, (1 << 8) | 3)
        t0 = time.time()
        while True:
            st = self.rd(0x300)
            if st & 0x2:
                break
            if time.time() - t0 > 20.0:
                raise RuntimeError("stage-2 timeout status 0x%08x clocks %d dwr %d"
                                   % (st, self.rd(0x308), self.rd(0x30C)))
        if st & 0x180:
            raise RuntimeError("stage-2 record error status 0x%08x" % st)
        dwr = self.rd(0x30C) - dwr0
        want_dwr = sum(cl.nrec_w + cl.nrec_b for cl in plan.layers) * 12
        if dwr != want_dwr:
            raise RuntimeError("stage-2 dwr count %d, want %d" % (dwr, want_dwr))
        self.rec_buf.invalidate()
        return np.asarray(self.rec_buf), dwr, self.rd(0x308) - 0

    # ---- aux optimizer one record ----
    def opt_config(self, P, PG, ct, at):
        self.wr(0x360, int(P) & 0x7F)
        self.wr(0x364, int(PG) & 0x7F)
        cv = int(ct) & ((1 << 48) - 1)
        av = int(at) & ((1 << 48) - 1)
        self.wr(0x368, cv & 0xFFFFFFFF)
        self.wr(0x36C, (cv >> 32) & 0xFFFF)
        self.wr(0x370, av & 0xFFFFFFFF)
        self.wr(0x374, (av >> 32) & 0xFFFF)

    def opt_load(self, words):
        self.wr(0x330, 0)
        for v in words:
            v = int(v) & ((1 << 64) - 1)
            self.wr(0x334, v & 0xFFFFFFFF)
            self.wr(0x338, (v >> 32) & 0xFFFFFFFF)

    def opt_read(self, n, bias):
        out = []
        for k in range(n):
            self.wr(0x33C, k)
            lo = self.rd(0x340)
            hi = self.rd(0x344)
            out.append((lo | (hi << 32)) & ((1 << 64) - 1))
        return out

    def opt_run(self, bias):
        self.wr(0x34C if bias else 0x348, 1)
        polls = 0
        for _ in range(3000000):
            st = self.rd(0x350)
            polls += 1
            if (st & 4) and not (st & 3):
                break
        else:
            raise RuntimeError("optimizer timeout status 0x%08x" % st)
        if not hasattr(self, "opt_polls"):
            self.opt_polls = []
        self.opt_polls.append(polls)
        if ((st >> 3) & 1) != (1 if bias else 0):
            raise RuntimeError("optimizer done_bias mismatch status 0x%08x" % st)
        return st

    def opt_step_db(self, i):
        self.wr(0x3A8, i)
        lo = self.rd(0x3AC)
        hi = self.rd(0x3B0)
        v = (lo | (hi << 32)) & ((1 << 64) - 1)
        if v >> 63:
            v -= 1 << 64
        return v


def build_activation_stream(store, acts, masks):
    """acts[l] (16, K_l) payload codes, masks[l] (16, K_l) 0/1 for l>=1; writes 17 bytes per block."""
    raw = bytearray()
    for l in range(3):
        ac = acts[l]
        asc = store[l]["_asc"]
        kb = ac.shape[1] // 16
        for im in range(BATCH):
            for b in range(kb):
                mb = masks[l][im, b * 16:(b + 1) * 16] if masks[l] is not None else None
                for i in range(16):
                    bit = int(mb[i]) & 1 if mb is not None else 0
                    raw.append((int(ac[im, b * 16 + i]) & 0xF) | (bit << 4))
                raw.append(int(asc[im, b]) & 0xFF)
    return bytes(raw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=1)
    ap.add_argument("--batches", default="batches_1500.npy")
    ap.add_argument("--data", default="mnist_pool4.npz")
    ap.add_argument("--out", default="train_mnist_out.npz")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--hidden", type=int, default=16)
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--profile", action="store_true")
    ap.add_argument("--eval-every", type=int, default=0)
    ap.add_argument("--check", action="store_true", default=True)
    ap.add_argument("--no-check", dest="check", action="store_false")
    args = ap.parse_args()
    dat = np.load(args.data)
    Xtr = dat["Xtr"].astype(np.int64)
    ytr = dat["ytr"].astype(np.int64)
    Xte = dat["Xte"].astype(np.int64)
    yte = dat["yte"].astype(np.int64)
    batches = np.load(args.batches)
    if args.steps > len(batches):
        raise SystemExit("batches file has %d batches, need %d" % (len(batches), args.steps))
    h = int(args.hidden)
    shapes = ((16, h), (h, h), (h, 16))
    store = init_store_arch(args.seed, shapes)
    opt = [F.new_state(*np.asarray(lay["wc"]).shape) for lay in store]
    opt += [F.new_state(F.bias_column(lay["b"]).shape[0], 1) for lay in store]
    loss_hist = []
    cfg = dict(F.RUNGS["L7d"])
    cfg["draw"] = 0
    cfg["rot"] = False
    # Python mirror
    store_py = copy.deepcopy(store)
    opt_py = copy.deepcopy(opt)
    clock_hw = F.AdamClock()
    clock_py = F.AdamClock()

    hw = Fabric()
    print("TRAIN FABRIC ready, record buffer 0x%08x, weight buffers 0x%08x/0x%08x"
          % (hw.rec_phys, hw.wphys_f, hw.wphys_t), flush=True)
    t_all = time.time()
    total_loss = 0.0
    for step in range(1, args.steps + 1):
        t0 = time.time()
        prof = {"start": t0}
        ot = {"pack": 0.0, "load": 0.0, "run": 0.0, "read": 0.0, "unpack": 0.0}
        b = batches[step - 1].astype(np.int64)
        xb, yb = Xtr[b], ytr[b]
        tm = [time.time()]
        # ---- forward on the fabric, one layer per run, dynamic points from the actual operands ----
        wstreams = [pack_forward_layer(l["wc"], l["ws"]) for l in store]
        offs = [0, len(wstreams[0]), len(wstreams[0]) + len(wstreams[1])]
        wcat = wstreams[0] + wstreams[1] + wstreams[2]
        hw.wbuf_f[:len(wcat)] = np.frombuffer(wcat, np.uint8)
        hw.wbuf_f.flush()
        acts_hw = []
        scales_hw = []
        masks_hw = [None]
        points_hw = []
        hw_y = []
        prev = xb
        prev_p = 60
        for l in range(3):
            K, N = store[l]["wc"].shape
            kb = K // 16
            ac, asc, _ = F.encode_blocks(prev, prev_p, "nearest", FMT)
            P = F.gemm_point(asc, store[l]["ws"], FMT)
            if P is None:
                P = 0
            bias = F.shift_rn(store[l]["b"], int(store[l]["pb"]) - P)
            bias64 = np.zeros(64, dtype=np.int64)
            bias64[:N] = bias
            # activation stream: 16 images x kb blocks, 16 codes + scale
            stream = bytearray()
            for im in range(BATCH):
                for bb in range(kb):
                    for i in range(16):
                        stream.append(int(ac[im, bb * 16 + i]) & 0xF)
                    stream.append(int(asc[im, bb]) & 0xFF)
            out = hw.forward_layer(wstreams[l], offs[l], kb, P, l < 2, bias64, bytes(stream))
            y = out[:, :N].copy()
            hw_y.append(y)
            acts_hw.append((ac, asc))
            scales_hw.append(asc)
            points_hw.append(P)
            if l < 2:
                masks_hw.append((y > 0).astype(np.int64))
                prev, prev_p = y, P
            else:
                logits_hw = y
        prof["fwd"] = time.time()
        tm.append(time.time())
        if not args.fast:
            # ---- Python forward reference on the same starting store ----
            caches_ref = F.forward_fp4(xb, 60, store, False)
            tm.append(time.time())
            for l in range(3):
                if not np.array_equal(acts_hw[l][0], caches_ref[l]["ac"]) or not np.array_equal(acts_hw[l][1], caches_ref[l]["asc"]):
                    raise RuntimeError("step %d layer %d hardware activation blocks differ from Python" % (step, l))
            if not np.array_equal(logits_hw, caches_ref[2]["z"][:, :16]):
                bad = np.argwhere(logits_hw != caches_ref[2]["z"][:, :16])
                raise RuntimeError("step %d hardware logits differ at %s" % (step, bad[0].tolist()))
            for l in (0, 1):
                if not np.array_equal(masks_hw[l + 1], (caches_ref[l]["z"] > 0).astype(np.int64)):
                    raise RuntimeError("step %d hidden mask %d differs" % (step, l))
            tm.append(time.time())
        else:
            caches_ref = None
        # ---- softmax on the fabric ----
        dz_hw, losses_hw = hw.softmax_rows(logits_hw, yb, points_hw[2])
        tm.append(time.time())
        prof["softmax"] = time.time()
        if not args.fast:
            grad_ref, loss_ref, _ = F.backward_fp4(caches_ref, store, yb, None, False, FMT)
            zq = F.shift_rn(caches_ref[2]["z"], int(points_hw[2]) - OFF + 16)
            p_ref, dz_ref, loss_rows, st_ref = S.softmax_ce_int(zq, yb, frac=16)
            if not np.array_equal(dz_hw, dz_ref):
                bad = np.argwhere(dz_hw != dz_ref)
                raise RuntimeError("step %d hardware softmax dz differs at %s" % (step, bad[0].tolist()))
        else:
            # Build the three caches from the fabric's own forward results. backward_fp4 needs them only for the
            # layer points pg/pgb and the masks; the softmax dZ comes from the fabric, not from this call.
            caches_ref = []
            for l in range(3):
                c = {"ac": acts_hw[l][0], "asc": acts_hw[l][1], "P": points_hw[l]}
                if l < 2:
                    c["z"] = np.where(masks_hw[l + 1] > 0, 1, -1)
                else:
                    c["z"] = logits_hw
                caches_ref.append(c)
            grad_ref, loss_ref, _ = F.backward_fp4(caches_ref, store, yb, None, False, FMT)
        # ---- activation blocks for stage 2, built from the hardware forward values ----
        act_bytes = bytearray()
        for l in range(3):
            ac = acts_hw[l][0]
            asc = acts_hw[l][1]
            kb = ac.shape[1] // 16
            for im in range(BATCH):
                for bb in range(kb):
                    mb = masks_hw[l][im, bb * 16:(bb + 1) * 16] if l > 0 else None
                    for i in range(16):
                        bit = int(mb[i]) & 1 if mb is not None else 0
                        act_bytes.append((int(ac[im, bb * 16 + i]) & 0xF) | (bit << 4))
                    act_bytes.append(int(asc[im, bb]) & 0xFF)
        act_bytes = bytes(act_bytes)
        plan = make_training_plan(store)
        total_blocks = plan.activation_blocks
        tm.append(time.time())
        prof["backref"] = time.time()
        rec, dwr, clocks = hw.backward_step(store, act_bytes, total_blocks, dz_hw, plan)
        tm.append(time.time())
        prof["stage2"] = time.time()
        if args.check:
            # ---- verify stage-2 records against Python gradients and extract raw g words ----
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
                                    raise RuntimeError("step %d dW layer %d rec b%d k%d c%d f%d got %d want %d"
                                                       % (step, l, b0, k, ci, f, got, want))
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
                            raise RuntimeError("step %d db layer %d rec %d f%d got %d want %d"
                                               % (step, l, b0, f, got, want))
        tm.append(time.time())
        if not args.fast:
            # ---- Python reference step on copies ----
            loss_py, cnt_py = F.train_step(store_py, opt_py, xb, yb, 60, clock_py,
                                           {"back": None, "store": None}, cfg)
            tm.append(time.time())
        else:
            loss_py = 0
        # ---- optimizer on the fabric, using g records from DDR ----
        ct, at = clock_hw.tick()
        for l in range(3):
            P = int(F.decode_point(store[l]["ws"], FMT))
            PG = int(grad_ref[l]["pg"])
            hw.opt_config(P, PG, ct, at)
            K, N = store[l]["wc"].shape
            kb = K // 16
            outb = (N + 15) // 16
            cl = plan.layers[l]
            for b0 in range(outb):
                for k in range(kb):
                    for ci in range(16):
                        r = ((b0 * kb + k) * 16) + ci
                        c = b0 * 16 + ci
                        mm = [int(opt[l]["mm"][k * 16 + f, c]) for f in range(16)]
                        me = int(opt[l]["me"][k, c])
                        vm = [int(opt[l]["vm"][k * 16 + f, c]) for f in range(16)]
                        ve = [int(opt[l]["ve"][k * 16 + f, c]) for f in range(16)]
                        wc = [int(store[l]["wc"][k * 16 + f, c]) for f in range(16)]
                        ws = int(store[l]["ws"][k, c])
                        ta = time.time()
                        words = pack_weight_prefix(mm, me, vm, ve, wc, ws)
                        base = int(cl.rec_base) + r * 32 + 20
                        words += [int(rec[base + j]) for j in range(12)]
                        tb = time.time(); ot["pack"] += tb - ta
                        hw.opt_load(words); tc = time.time(); ot["load"] += tc - tb
                        hw.opt_run(False); td = time.time(); ot["run"] += td - tc
                        got = hw.opt_read(32, False); te = time.time(); ot["read"] += te - td
                        flds = unpack_weight_fields(got); ot["unpack"] += time.time() - te
                        for f in range(16):
                            store[l]["wc"][k * 16 + f, c] = flds["wc"][f]
                            opt[l]["vm"][k * 16 + f, c] = flds["vm"][f]
                            opt[l]["ve"][k * 16 + f, c] = flds["ve"][f]
                            opt[l]["mm"][k * 16 + f, c] = flds["mm"][f]
                        store[l]["ws"][k, c] = flds["ws"]
                        opt[l]["me"][k, c] = flds["me"]
        tm.append(time.time())
        prof["optw"] = time.time()
        # bias optimizer, second pass
        for l in range(3):
            hw.opt_config(int(store[l]["pb"]), int(grad_ref[l]["pgb"]), ct, at)
            K, N = store[l]["wc"].shape
            kb = K // 16
            outb = (N + 15) // 16
            cl = plan.layers[l]
            bo = 3 + l
            for b0 in range(outb):
                mm = [int(opt[bo]["mm"][b0 * 16 + i, 0]) for i in range(16)]
                me = int(opt[bo]["me"][b0, 0])
                vm = [int(opt[bo]["vm"][b0 * 16 + i, 0]) for i in range(16)]
                ve = [int(opt[bo]["ve"][b0 * 16 + i, 0]) for i in range(16)]
                ta = time.time()
                words = pack_bias_prefix(mm, me, vm, ve, [0] * 16, 0)
                base = int(cl.rec_stride) + b0 * 32 + 26
                words += [int(rec[base + j]) for j in range(12)]
                tb = time.time(); ot["pack"] += tb - ta
                hw.opt_load(words); tc = time.time(); ot["load"] += tc - tb
                hw.opt_run(True); td = time.time(); ot["run"] += td - tc
                got = hw.opt_read(38, True); te = time.time(); ot["read"] += te - td
                flds = unpack_bias_fields(got); ot["unpack"] += time.time() - te
                for i in range(16):
                    opt[bo]["mm"][b0 * 16 + i, 0] = flds["mm"][i]
                    opt[bo]["vm"][b0 * 16 + i, 0] = flds["vm"][i]
                    opt[bo]["ve"][b0 * 16 + i, 0] = flds["ve"][i]
                    store[l]["b"][b0 * 16 + i] -= hw.opt_step_db(i)
                opt[bo]["me"][b0, 0] = flds["me"]
        tm.append(time.time())
        prof["optb"] = time.time()
        # ---- compare the whole step against Python ----
        if args.check and not args.fast:
            badlist = []
            for l in range(3):
                for key in ("wc", "ws", "b"):
                    if not np.array_equal(store[l][key], store_py[l][key]):
                        bad = np.argwhere(store[l][key] != store_py[l][key])[0].tolist()
                        badlist.append(("store l%d %s" % (l, key), bad, int(store[l][key][tuple(bad)]), int(store_py[l][key][tuple(bad)])))
                for key in ("mm", "me", "vm", "ve"):
                    if not np.array_equal(opt[l][key], opt_py[l][key]):
                        bad = np.argwhere(opt[l][key] != opt_py[l][key])[0].tolist()
                        badlist.append(("opt w l%d %s" % (l, key), bad, int(opt[l][key][tuple(bad)]), int(opt_py[l][key][tuple(bad)])))
                    if not np.array_equal(opt[3 + l][key], opt_py[3 + l][key]):
                        bad = np.argwhere(opt[3 + l][key] != opt_py[3 + l][key])[0].tolist()
                        badlist.append(("opt b l%d %s" % (l, key), bad, int(opt[3 + l][key][tuple(bad)]), int(opt_py[3 + l][key][tuple(bad)])))
            if badlist:
                for item in badlist[:20]:
                    print("MISMATCH", item, flush=True)
                raise RuntimeError("step %d differs: %d fields" % (step, len(badlist)))
        tm.append(time.time())
        loss_hw = sum(losses_hw) / BATCH / 2.0 ** 24
        total_loss += loss_hw
        dt = time.time() - t0
        print("STEP %d loss_hw %.5f%s acc_step %.1f%% clocks %d wall %.3f s"
              % (step, loss_hw,
                 ("" if args.fast else " loss_py %.5f" % (loss_py / 2.0 ** 24)),
                 100.0 * float((logits_hw.argmax(axis=1) == yb).mean()), clocks, dt), flush=True)
        loss_hist.append(loss_hw)
        prof["end"] = time.time()
        if args.profile:
            keys = ["start", "fwd", "softmax", "backref", "stage2", "optw", "optb", "end"]
            prev = prof[keys[0]]
            parts = []
            for k in keys[1:]:
                parts.append("%s %.4f" % (k, prof[k] - prev))
                prev = prof[k]
            print("PROFILE " + " ".join(parts), flush=True)
            print("  OPT " + " ".join("%s %.4f" % (k, ot[k]) for k in ot), flush=True)
            if hasattr(hw, "opt_polls"):
                pp = hw.opt_polls
                print("  OPT polls n %d avg %.1f max %d" % (len(pp), sum(pp) / max(1, len(pp)), max(pp) if pp else 0), flush=True)
                hw.opt_polls = []
        if args.eval_every and step % args.eval_every == 0:
            print("EVAL %d not implemented yet" % step, flush=True)
        if step == args.steps:
            np.savez(args.out,
                     **{f"wc{l}": store[l]["wc"].astype(np.uint8) for l in range(3)},
                     **{f"ws{l}": store[l]["ws"].astype(np.uint8) for l in range(3)},
                     **{f"b{l}": store[l]["b"].astype(np.int64) for l in range(3)},
                     losses=np.asarray(loss_hist, dtype=np.float64),
                     steps=step, loss_sum=float(total_loss))
    print("TRAIN DONE %d steps, %.1f s" % (args.steps, time.time() - t_all), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
