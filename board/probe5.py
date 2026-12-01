# probe5.py
#
# EXACTLY FOUR WINDOWS, TRANSFER COMPLETE, EVERY WINDOW VERIFIED BEFORE ANY RUN.
#
# Two windows were right and a full file was wrong. This sends one full ring and nothing more, so the transfer is
# finished and the bridge is stalled. It then reads every block of every window back and compares it with the bytes that
# were sent, and only then runs the four images. Whichever of those two steps fails names the cause.
import numpy as np

import fwd4
from pynq import Overlay, allocate

KB, N, P_EXP = 49, 16, 40
ACT_BYTES = KB * 17
WIN_BASE, WIN_BLK, WIN_N = 784, KB, 4


def load_store(path):
    out = bytearray()
    for line in open(path):
        v = [int(x) for x in line.split()]
        if len(v) >= 18:
            out += bytes(v[2:18])
            out.append(v[1])
    return bytes(out)


store = load_store("stream_store.txt")
acts = open("stream_act.bin", "rb").read()
wants = [[int(x) for x in line.split()] for line in open("stream_want.txt") if line.strip()]

ol = Overlay("fwd.bit", download=True)
ip = ol.fwdtop
ip.clear()
ip.write(0xB4, 0)
sb = allocate(shape=(len(store),), dtype=np.uint8)
sb[:] = np.frombuffer(store, np.uint8)
sb.flush()
ol.dma.sendchannel.transfer(sb)
ol.dma.sendchannel.wait()
sb.freebuffer()
print("STORE words %d bytes %d" % (ip.read(0x48), ip.read(0x50)))

ip.write(0xAC, WIN_BASE)
ip.write(0xB0, WIN_BLK)
ip.write(0xB4, WIN_N)
ip.write(ip.D_KB, KB)
ip.write(ip.D_N, N)
ip.write(ip.D_M, 1)
ip.write(ip.D_WC_BASE, 0)
ip.write(ip.D_P_EXP, P_EXP)
ip.clear()

n = WIN_N * ACT_BYTES
four = allocate(shape=(n,), dtype=np.uint8)
four[:] = np.frombuffer(acts[:n], np.uint8)
four.flush()
ol.dma.sendchannel.transfer(four)
ol.dma.sendchannel.wait()
four.freebuffer()
print("RING STATE %08x credits %d window %d" % (ip.read(0xB8), ip.read(0xB8) & 0xF, (ip.read(0xB8) >> 4) & 0x7))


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


# every block of every window, against the bytes sent
for win in range(WIN_N):
    bad = []
    base = WIN_BASE + win * WIN_BLK
    for kb in range(WIN_BLK):
        pay, sc = dbg(base + kb)
        off = win * ACT_BYTES + kb * 17
        if pay != list(acts[off:off + 16]) or sc != acts[off + 16]:
            bad.append(kb)
    print("WINDOW %d at %d: %d of %d blocks wrong%s" % (win, base, len(bad), WIN_BLK,
                                                        (" at " + str(bad[:6])) if bad else ""))

# then one run per window, and the weight base is restored before every run, because a debug read moves it
for win in range(WIN_N):
    ip.write(ip.D_WC_BASE, 0)
    ip.write(ip.D_AC_BASE, WIN_BASE + win * WIN_BLK)
    ip.start()
    while not ip.done:
        pass
    got = read_out()
    same = sum(1 for a, b in zip(got, wants[win]) if a == b)
    print("IMAGE %d from window %d: %d of %d match" % (win, win, same, N))
    if same != N:
        print("   got  %s" % (got,))
        print("   want %s" % (wants[win],))
