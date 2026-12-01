# probe_stream.py
#
# WHERE THE STREAM GOES WRONG, MEASURED IN TWO STEPS.
#
# Step one: load the store, then read weight blocks back through the debug port and compare them with the file. If they
# match, the store is intact and the fault is not in the load.
# Step two: send ONE image through the ring and run once. If that matches, streaming one image works and the fault is in
# the wrap. If it does not, the fault is in the base addresses.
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
    """One store word, sixteen payload codes then the scale code."""
    ip.write(0x5C, addr)
    lo, mid, hi = ip.read(0x60), ip.read(0x64), ip.read(0x68)
    word = lo | (mid << 32) | (hi << 64)
    pay = [(word >> (8 + 4 * i)) & 0xF for i in range(16)]
    return pay, word & 0xFF


def read_out():
    out = []
    for w in range((N + 3) // 4):
        ip.write(ip.OUT_SEL, w)
        for k in range(4):
            v = ip.read(ip.OUT[k])
            out.append(v - (1 << 32) if v & 0x80000000 else v)
    return out[:N]


# ---------------------------------------------------------------- 1 the store as it sits in the tile memory
ip.write(REG_WIN_N, 0)
sb = allocate(shape=(len(store),), dtype=np.uint8)
sb[:] = np.frombuffer(store, np.uint8)
sb.flush()
ol.dma.sendchannel.transfer(sb)
ol.dma.sendchannel.wait()
sb.freebuffer()
print("STORE words %d bytes %d" % (ip.read(0x48), ip.read(0x50)))

bad = 0
for addr in (0, 1, 4, 7, 15, 16, 783):
    pay, sc = dbg(addr)
    wp, ws = blocks[addr]
    if pay != list(wp) or sc != ws:
        bad += 1
        print("PROBE store block %d MISMATCH got %s scale %d" % (addr, pay, sc))
        print("                          want %s scale %d" % (list(wp), ws))
print("PROBE STORE %d blocks read back, %d wrong" % (7, bad))

# ---------------------------------------------------------------- 2 one image through the ring
ip.write(REG_WIN_BASE, WIN_BASE)
ip.write(REG_WIN_BLK, WIN_BLK)
ip.write(REG_WIN_N, WIN_N)
ip.write(ip.D_KB, KB)
ip.write(ip.D_N, N)
ip.write(ip.D_M, 1)
ip.write(ip.D_WC_BASE, 0)
ip.write(ip.D_P_EXP, P_EXP)
ip.clear()

one = allocate(shape=(ACT_BYTES,), dtype=np.uint8)
one[:] = np.frombuffer(acts[:ACT_BYTES], np.uint8)
one.flush()
ol.dma.sendchannel.transfer(one)
import time
t = time.time()
while (ip.read(REG_WIN_STATE) & 0xF) == 0:
    if time.time() - t > 5.0:
        raise RuntimeError("no window for a single image")
print("PROBE ring state %08x after one image, credits %d window %d blocks %d"
      % (ip.read(REG_WIN_STATE), ip.read(REG_WIN_STATE) & 0xF,
         (ip.read(REG_WIN_STATE) >> 4) & 0x7, (ip.read(REG_WIN_STATE) >> 16) & 0xFFFF))

ip.write(ip.D_AC_BASE, WIN_BASE)
ip.start()
t = time.time()
while not ip.done:
    if time.time() - t > 2.0:
        raise RuntimeError("no done")
got = read_out()
ol.dma.sendchannel.wait()
one.freebuffer()
same = sum(1 for a, b in zip(got, wants[0]) if a == b)
print("PROBE ONE IMAGE %d of %d match" % (same, N))
print("   got  %s" % (got,))
print("   want %s" % (wants[0],))

# the activation window as it sits in the tile memory, against the bytes that were sent
pay, sc = dbg(WIN_BASE)
print("PROBE activation block %d payload %s scale %d" % (WIN_BASE, pay, sc))
print("        sent payload %s scale %d" % (list(acts[0:16]), acts[16]))
