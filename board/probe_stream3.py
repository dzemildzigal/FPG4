# probe_stream2.py
#
# TWO IMAGES, AND THE STORE READ BACK AFTER THEM.
#
# Four questions in one run, because each answer removes a whole family of causes.
#   1  are the weight blocks right after the load
#   2  is image one right when a SECOND image is already sitting in the ring
#   3  do the weight blocks survive the ring writes
#   4  is image two right from the second window
import time

import numpy as np

import fwd4
from pynq import Overlay, allocate

KB, N, P_EXP = 49, 16, 40
ACT_BYTES = KB * 17
WIN_BASE, WIN_BLK, WIN_N = 784, KB, 4

REG_WIN_BASE, REG_WIN_BLK, REG_WIN_N, REG_WIN_STATE = 0xAC, 0xB0, 0xB4, 0xB8


def load_store(path):
    out, blocks = bytearray(), []
    for line in open(path):
        v = [int(x) for x in line.split()]
        if len(v) >= 18:
            blocks.append((v[2:18], v[1]))
            out += bytes(v[2:18])
            out.append(v[1])
    return bytes(out), blocks


store, blocks = load_store("stream_store.txt")
acts = open("stream_act.bin", "rb").read()
wants = [[int(x) for x in line.split()] for line in open("stream_want.txt") if line.strip()]

ol = Overlay("fwd.bit", download=True)
ip = ol.fwdtop
ip.clear()


def dbg(addr):
    ip.write(0x5C, addr)
    word = ip.read(0x60) | (ip.read(0x64) << 32) | (ip.read(0x68) << 64)
    return [(word >> (8 + 4 * i)) & 0xF for i in range(16)], word & 0xFF


def read_out():
    out = []
    for w in range((N + 3) // 4):
        ip.write(ip.OUT_SEL, w)
        for k in range(4):
            v = ip.read(ip.OUT[k])
            out.append(v - (1 << 32) if v & 0x80000000 else v)
    return out[:N]


def check_store(tag, count):
    bad = []
    for a in range(count):
        pay, sc = dbg(a)
        wp, ws = blocks[a]
        if pay != list(wp) or sc != ws:
            bad.append(a)
    print("%s store blocks 0 to %d: %d wrong%s" % (tag, count - 1, len(bad), (" at " + str(bad[:8])) if bad else ""))


def check_window(tag, win, img):
    bad = []
    base = WIN_BASE + win * WIN_BLK
    for kb in range(WIN_BLK):
        pay, sc = dbg(base + kb)
        off = img * ACT_BYTES + kb * 17
        want_pay = list(acts[off:off + 16])
        want_sc = acts[off + 16]
        if pay != want_pay or sc != want_sc:
            bad.append(kb)
    print("%s window %d holds image %d: %d blocks wrong%s" % (tag, win, img, len(bad), (" at " + str(bad[:8])) if bad else ""))


# ---------------------------------------------------------------- 1 the load
ip.write(REG_WIN_N, 0)
sb = allocate(shape=(len(store),), dtype=np.uint8)
sb[:] = np.frombuffer(store, np.uint8)
sb.flush()
ol.dma.sendchannel.transfer(sb)
ol.dma.sendchannel.wait()
sb.freebuffer()
print("STORE words %d bytes %d" % (ip.read(0x48), ip.read(0x50)))
check_store("1 AFTER LOAD", 16)

# ---------------------------------------------------------------- 2 and 3, two images in the ring
ip.write(REG_WIN_BASE, WIN_BASE)
ip.write(REG_WIN_BLK, WIN_BLK)
ip.write(REG_WIN_N, WIN_N)
ip.write(ip.D_KB, KB)
ip.write(ip.D_N, N)
ip.write(ip.D_M, 1)
ip.write(ip.D_WC_BASE, 0)
ip.write(ip.D_P_EXP, P_EXP)
ip.clear()

two = allocate(shape=(2 * ACT_BYTES,), dtype=np.uint8)
two[:] = np.frombuffer(acts[:2 * ACT_BYTES], np.uint8)
two.flush()
ol.dma.sendchannel.transfer(two)
t = time.time()
while (ip.read(REG_WIN_STATE) & 0xF) < 2:
    if time.time() - t > 5.0:
        raise RuntimeError("only %d credits after two images" % (ip.read(REG_WIN_STATE) & 0xF))
print("2 RING STATE %08x credits %d" % (ip.read(REG_WIN_STATE), ip.read(REG_WIN_STATE) & 0xF))
# THE RUNS COME FIRST. The previous version read both windows through the debug port before running, and every answer
# was wrong. Whether that is the cause is exactly what this order tests.
ol.dma.sendchannel.wait()
two.freebuffer()

for r in (0, 1):
    ip.write(ip.D_AC_BASE, WIN_BASE + r * WIN_BLK)
    ip.start()
    t = time.time()
    while not ip.done:
        if time.time() - t > 2.0:
            raise RuntimeError("no done for image %d" % r)
    got = read_out()
    same = sum(1 for a, b in zip(got, wants[r]) if a == b)
    print("2 IMAGE %d %d of %d match" % (r, same, N))
    if same != N:
        print("   got  %s" % (got,))
        print("   want %s" % (wants[r],))
    print("   acc_stats %08x first_fire %08x" % (ip.read(0x74), ip.read(0x7C)))

check_window("3 AFTER RUNS", 0, 0)
check_window("3 AFTER RUNS", 1, 1)
check_store("3 AFTER RUNS", 16)
