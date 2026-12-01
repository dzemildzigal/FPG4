# probe4.py
#
# TWO TRIALS, EACH FROM A FRESH BITSTREAM, TO SEPARATE TWO CAUSES.
#
#   trial A  wait until the ring is FULL, so the bridge has stopped writing, then run image zero
#   trial B  start image zero as soon as ONE window is ready, so the bridge is still writing
#
# If A matches and B does not, the fault is the bridge and the engine touching the tile memory at the same time. If both
# match, the earlier failure came from something the previous scripts did before the run.
#
# It also checks a register defect that reading the source found: the register file decodes the low six bits of the
# address, so a write to 0x5C ALSO writes 0x1C, which is D_WC_BASE. Every debug read then moves the weight base.
import time

import numpy as np

import fwd4
from pynq import Overlay, allocate

KB, N, P_EXP = 49, 16, 40
ACT_BYTES = KB * 17
WIN_BASE, WIN_BLK, WIN_N = 784, KB, 4
IMAGES = 128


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


def ready():
    ol = Overlay("fwd.bit", download=True)
    return ol, ol.fwdtop


def setup(ip, ol):
    ip.clear()
    ip.write(0xB4, 0)
    sb = allocate(shape=(len(store),), dtype=np.uint8)
    sb[:] = np.frombuffer(store, np.uint8)
    sb.flush()
    ol.dma.sendchannel.transfer(sb)
    ol.dma.sendchannel.wait()
    sb.freebuffer()
    ip.write(0xAC, WIN_BASE)
    ip.write(0xB0, WIN_BLK)
    ip.write(0xB4, WIN_N)
    ip.write(ip.D_KB, KB)
    ip.write(ip.D_N, N)
    ip.write(ip.D_M, 1)
    ip.write(ip.D_WC_BASE, 0)
    ip.write(ip.D_P_EXP, P_EXP)
    ip.clear()


def read_out(ip):
    out = []
    for w in range((N + 3) // 4):
        ip.write(ip.OUT_SEL, w)
        for k in range(4):
            v = ip.read(ip.OUT[k])
            out.append(v - (1 << 32) if v & 0x80000000 else v)
    return out[:N]


def compare(got, want):
    return sum(1 for a, b in zip(got, want) if a == b)


# the two images the trials run, taken from the file
def trial(name, wait_for):
    ol, ip = ready()
    setup(ip, ol)
    ab = allocate(shape=(len(acts),), dtype=np.uint8)
    ab[:] = np.frombuffer(acts, np.uint8)
    ab.flush()
    ol.dma.sendchannel.transfer(ab)
    t = time.time()
    while (ip.read(0xB8) & 0xF) < wait_for:
        if time.time() - t > 5.0:
            raise RuntimeError("%s: only %d credits" % (name, ip.read(0xB8) & 0xF))
    state = ip.read(0xB8)
    print("%s credits %d before the run, d_wc_base reads %d" % (name, state & 0xF, ip.read(ip.D_WC_BASE)))
    for r in (0, 1):
        if (ip.read(0xB8) & 0xF) == 0:
            print("%s image %d skipped, no credit" % (name, r))
            break
        ip.write(ip.D_AC_BASE, WIN_BASE + r * WIN_BLK)
        ip.start()
        t = time.time()
        while not ip.done:
            if time.time() - t > 2.0:
                raise RuntimeError("%s: no done for image %d" % (name, r))
        got = read_out(ip)
        print("%s image %d: %d of %d match" % (name, r, compare(got, wants[r]), N))
        if compare(got, wants[r]) != N:
            print("   got  %s" % (got,))
            print("   want %s" % (wants[r],))
    ol.dma.sendchannel.wait()
    ab.freebuffer()


# ---------------------------------------------------------------- the register defect, on its own
ol, ip = ready()
setup(ip, ol)
before = ip.read(ip.D_WC_BASE)
ip.write(0x5C, 784)                 # a debug address, the same as every store read back
after = ip.read(ip.D_WC_BASE)
print("ALIAS D_WC_BASE before %d, after a debug write to 0x5C it reads %d  %s"
      % (before, after, "FIXED" if after == before else "BROKEN, the debug read moves the weight base"))
ip.write(ip.D_WC_BASE, 0)

trial("A RING FULL ", WIN_N)
trial("B ONE CREDIT ", 1)
