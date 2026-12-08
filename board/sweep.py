# sweep.py
#
# ONE LAYER AT NINETEEN SHAPES, ON THE BOARD, IN ONE SESSION.
#
# WHY THIS FILE EXISTS. `python/shape_sweep.py` builds nineteen cases: one layer, a batch of eight images, a bias on
# every output, no encoder, no activation. This file runs them and reports, for each one, the clocks the arithmetic used,
# the clocks the boundary used, the clocks the ring stalled, and the clocks the whole run took inside the fabric. The
# answers are compared against the Python integer chain for every image, so a case that is fast because it computed
# nothing is a failure and not a result.
#
# WHAT A CASE COSTS AND WHY IT IS SAFE TO LOOP. Each case is a whole run: clear, load the store, write one descriptor,
# write the bias, feed eight windows, arm one packet, start, wait for the completion, compare. Nothing is cut short and
# no channel is reset, which are the two ways this board has been poisoned before. If a case does not complete the
# script stops, keeps what it has in `results.jsonl`, and the next invocation skips the cases that already answered.
#
# THE SEQUENCE IS `run3b.py`'s, unchanged in order. That order is: clear, clear, load the store, the descriptor, the four
# ring registers, clear, clear, the bias, the activation feed, wait for the first window, arm, start. The bias comes
# after the second clear because a clear resets the bias banks.
import json
import mmap
import hashlib
import os
import struct
import sys
import time

import numpy as np

from pynq import Overlay, allocate, Clocks

DEPTH = 4096
D_IMG_N, D_ACC_WORDS = 0xBC, 0xC0
DESC_IDX, DESC_DATA = 0x24, 0x28
ENC_BASE_REG = 0xE8
BIAS_ADDR, BIAS_DATA0, BIAS_STROBE = 0x80, 0x84, 0xA4
CTRL, STATUS = 0x04, 0x08
WIN_BASE, WIN_BLK, WIN_N = 0xAC, 0xB0, 0xB4
ACC_LOAD_BASE = 0x18
BUSY, WAIT, IDLE = 0xA8, 0xC4, 0xC8
TICK, RO_SENT = 0xD0, 0xE4
STORE_BYTES = 0x50

fd = os.open("/dev/mem", os.O_RDWR | os.O_SYNC)
pg = mmap.mmap(fd, 4096, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE, offset=0x43C00000)
rd = lambda off: struct.unpack_from("<I", pg, off)[0]
wr = lambda off, v: struct.pack_into("<I", pg, off, v)

dm = mmap.mmap(fd, 0x10000, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE, offset=0x40400000)
drd = lambda off: struct.unpack_from("<I", dm, off)[0]
dwr = lambda off, v: struct.pack_into("<I", dm, off, v)

S2MM_DMACR, S2MM_DMASR, S2MM_DA, S2MM_LENGTH = 0x30, 0x34, 0x48, 0x58
MM2S_DMASR = 0x04

HERE = os.path.dirname(os.path.abspath(__file__))
CASE_DIR = os.path.join(HERE, "sweep")
RESULTS = os.path.join(HERE, "sweep", "results.jsonl")
# THE FIXTURE HAS A NAME, AND A RESULT BELONGS TO THE FIXTURE AND THE BITSTREAM THAT PRODUCED IT. `run.json` carries the
# digest of the package this script was shipped in, so results from an older package are set aside instead of being
# skipped as already answered. Without that, changing one case would leave the run reporting the previous fixture's clocks.
#
# THE BITSTREAM IS IN THE KEY NOW, AND IT WAS NOT BEFORE. Build 96 removed one clock per output group from the walk. The
# sweep ran, skipped all twenty cases as already answered, re-fitted the BUILD 94 numbers, and printed `FIT HOLDS` with the
# fill term still 1.0000, because the fixture had not changed and the design had. A cost measurement that does not name the
# design it measured is not a measurement, it is a memory.
def _digest(path, n=8):
    try:
        with open(path, "rb") as f:
            return hashlib.md5(f.read()).hexdigest()[:n]
    except OSError:
        return "nobit"


RUN = (json.load(open(os.path.join(CASE_DIR, "run.json")))["id"] if os.path.exists(
    os.path.join(CASE_DIR, "run.json")) else "unnamed") + "+" + _digest(os.path.join(HERE, "fwd.bit"))


def load_store(path):
    """The store text as the bridge wants it: sixteen payload codes then the scale, one block after another."""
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
        raise SystemExit("the store holds %d blocks and the memory holds %d" % (last + 1, DEPTH))
    return bytes(out)


def write_desc(words):
    for w, val in enumerate(words):
        wr(DESC_IDX, (w << 4) | 0)
        wr(DESC_DATA, val & 0xFFFFFFFF)


def write_bias(lines):
    for line in lines:
        f = [int(x) for x in line.split()]
        vals = f[1:5]
        while len(vals) < 4:
            vals.append(0)
        wr(BIAS_ADDR, f[0])
        for k, v in enumerate(vals):
            u = v & ((1 << 48) - 1)
            wr(BIAS_DATA0 + 8 * k, u & 0xFFFFFFFF)
            wr(BIAS_DATA0 + 8 * k + 4, (u >> 32) & 0xFFFF)
        wr(BIAS_STROBE, 1)


def load_bytes(ol, blob, what):
    """One MM2S transfer of a byte image into the tile memory, and the bytes it added to the bridge's counter.

    THE COUNTER IS CUMULATIVE AND THE CHECK IS A DIFFERENCE. `acc_bytes` counts every block the bridge ever accepted,
    seventeen bytes at a time, and only a clear resets it. Comparing it to the length of one image therefore passes on
    the first case of a session and fails on the second, which is what this check did before it was a difference.
    """
    before = rd(STORE_BYTES)
    buf = allocate(shape=(len(blob),), dtype=np.uint8)
    buf[:] = np.frombuffer(blob, np.uint8)
    buf.flush()
    ol.dma.sendchannel.transfer(buf)
    ol.dma.sendchannel.wait()
    buf.freebuffer()
    got = rd(STORE_BYTES) - before
    if got != len(blob):
        raise SystemExit("%s: the bridge took %d bytes of %d" % (what, got, len(blob)))


def run_case(ol, c):
    tag, K, N, kb, grp, B = c["tag"], c["K"], c["N"], c["kb"], c["grp"], c["batch"]
    store = load_store(os.path.join(CASE_DIR, tag + ".store.txt"))
    acts = open(os.path.join(CASE_DIR, tag + ".act.bin"), "rb").read()
    bias = [l for l in open(os.path.join(CASE_DIR, tag + ".bias.txt")) if l.strip()]
    desc = [int(x, 16) for x in open(os.path.join(CASE_DIR, tag + ".desc.txt")).read().split()]
    want = np.array([list(map(int, l.split())) for l in open(os.path.join(CASE_DIR, tag + ".want.txt")) if l.strip()],
                    dtype=np.int64)
    if acts.__len__() != B * kb * 17:
        raise SystemExit("%s: the activation file is %d bytes for %d windows of %d blocks" % (tag, len(acts), B, kb))
    if want.shape != (B, N):
        raise SystemExit("%s: the answer file is %s for %d by %d" % (tag, want.shape, B, N))

    words = B * grp * 4
    res_buf = allocate(shape=(words,), dtype=np.uint32)
    res_phys = res_buf.physical_address

    # THE RING MUST BE SWITCHED OFF BEFORE A STORE LOAD, AND THIS IS THE FAULT THE FIRST SESSION DIED OF. The bridge
    # latches the ring descriptor when it is cleared, and in ring mode it accepts `win_n` windows of `win_blk` blocks and
    # then holds `s_ready` low. After case one the ring said eight windows, so case two's sixty nine thousand byte store
    # load had nowhere to go: the stream stalled, the transfer never completed, and the script waited with no output.
    # Zero windows is the plain block mode the store load needs.
    wr(WIN_BASE, 0)
    wr(WIN_BLK, 0)
    wr(WIN_N, 0)
    wr(CTRL, 2)
    wr(CTRL, 0)
    load_bytes(ol, store, tag + " store")
    write_desc(desc)

    # THE RING GOES BACK ON BEFORE THE SECOND CLEAR, so the bridge resets into ring mode and case two's activations land
    # as windows and not as a flat run of blocks over the store.
    wr(WIN_BASE, c["ring"])
    wr(WIN_BLK, kb)
    wr(WIN_N, B)
    wr(D_IMG_N, B)
    wr(D_ACC_WORDS, grp)
    wr(ENC_BASE_REG, 0)

    # A SECOND CLEAR, THEN THE BIAS: a clear resets the bias banks, so the bias must land after the last one.
    wr(CTRL, 2)
    wr(CTRL, 0)
    write_bias(bias)

    wr(ACC_LOAD_BASE, c["ring"])
    ab = allocate(shape=(len(acts),), dtype=np.uint8)
    ab[:] = np.frombuffer(acts, np.uint8)
    ab.flush()
    ol.dma.sendchannel.transfer(ab)
    t = time.time()
    while ((rd(0xB8) >> 8) & 0x1F) == 0:
        if time.time() - t > 5.0:
            raise RuntimeError("%s: the ring never gave a first window" % tag)

    dwr(S2MM_DMASR, 0x1000)
    dwr(S2MM_DA, res_phys)
    dwr(S2MM_LENGTH, words * 4)

    t0 = rd(TICK)
    wr(CTRL, 1 | 0x20)
    wall0 = time.time()
    while True:
        st = drd(S2MM_DMASR)
        if st & 0x1000:
            if st & 0x70:
                raise RuntimeError("%s: the packet failed, status 0x%08x, ro_sent %d, done 0x%08x"
                                   % (tag, st, rd(RO_SENT), rd(STATUS)))
            break
        if time.time() - wall0 > 20.0:
            raise RuntimeError("%s: no completion after %.1f s, status 0x%08x, done 0x%08x, engine state 0x%08x, "
                               "ro_sent %d, ring 0x%08x" % (tag, time.time() - wall0, st, rd(STATUS), rd(0x44),
                                                            rd(RO_SENT), rd(0xB8)))
    t1 = rd(TICK)
    wall = time.time() - wall0
    ol.dma.sendchannel.wait()
    ab.freebuffer()

    busy, idle, waited = rd(BUSY), rd(IDLE), rd(WAIT)
    ro_sent = rd(RO_SENT)
    chip = (t1 - t0) & 0xFFFFFFFF

    res_buf.invalidate()
    res = np.array([int(v) - (1 << 32) if int(v) & 0x80000000 else int(v) for v in np.asarray(res_buf)],
                   dtype=np.int64).reshape(B, grp * 4)
    res_buf.freebuffer()

    ok = int(np.all(res == want[:, :grp * 4], axis=1).sum())
    first_bad = None
    for b in range(B):
        if not np.all(res[b] == want[b, :grp * 4]):
            first_bad = b
            break

    out = {"run": RUN, "tag": tag, "K": K, "N": N, "kb": kb, "grp": grp, "batch": B, "pred": c["pred"],
           "ok": ok, "of": B, "busy": busy, "idle": idle, "wait": waited, "chip": chip,
           "ro_sent": ro_sent, "wall": round(wall, 4), "pe": c["pe"],
           "busy_pi": round(busy / B, 3), "idle_pi": round(idle / B, 3), "wait_pi": round(waited / B, 3),
           "chip_pi": round(chip / B, 3)}
    with open(RESULTS, "a") as f:
        f.write(json.dumps(out) + "\n")
    if ok != B:
        out["got"] = res[first_bad].tolist()
        out["want"] = want[first_bad].tolist()
    return out


def main():
    index = json.load(open(os.path.join(CASE_DIR, "index.json")))
    done = set()
    if os.path.exists(RESULTS):
        keep, drop = [], 0
        for line in open(RESULTS):
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("run") == RUN:
                done.add(r["tag"])
                keep.append(line)
            else:
                drop += 1
        if drop:
            open(RESULTS, "w").writelines(keep)
            print("%d results from another fixture or another bitstream set aside" % drop)
    only = sys.argv[1] if len(sys.argv) > 1 else ""
    if only:
        index = [c for c in index if c["tag"] == only]
        if not index:
            raise SystemExit("no case called %s" % only)

    ol = Overlay("fwd.bit", download=True)
    Clocks.fclk0_mhz = 100.0
    print("FCLK0 %.2f MHz, %d cases, batch %d" % (Clocks.fclk0_mhz, len(index), index[0]["batch"]))
    dwr(S2MM_DMACR, 0x4)
    for _ in range(1000):
        if drd(S2MM_DMACR) & 0x4 == 0:
            break
    dwr(S2MM_DMACR, 0x1001)

    for c in index:
        if c["tag"] in done:
            print("%-11s already answered, skipped" % c["tag"])
            continue
        r = run_case(ol, c)
        verdict = "PASS" if r["ok"] == r["of"] else "FAIL"
        print("%-11s K %4d N %3d  images %d of %d  %s  clocks/image: arithmetic %5.1f  boundary %5.1f  "
              "ring %4.1f  whole run %5.1f  prediction %5.1f  ro_sent %d"
              % (r["tag"], r["K"], r["N"], r["ok"], r["of"], verdict, r["busy_pi"], r["idle_pi"],
                 r["wait_pi"], r["chip_pi"], r["pred"], r["ro_sent"]))
        if r["ok"] != r["of"]:
            print("    image %s got  %s" % ("?", r.get("got")))
            print("    and wanted    %s" % (r.get("want")))
            raise SystemExit("SWEEP STOPPED on a wrong answer, so nothing after it is measured against a broken run")
    wrote = sum(1 for _ in open(RESULTS)) if os.path.exists(RESULTS) else 0
    print("SWEEP DONE, %d cases in results.jsonl" % wrote)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
