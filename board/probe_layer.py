# probe_layer.py
#
# WHY THE MODEL RUN NEVER STARTED. `enc_run2.py` wrote CTRL 0x21 and then read status 0x00000000 for sixty seconds:
# not busy, not done, and no accumulator write had ever been seen. A run that never starts and a run that finishes
# instantly look the same from the processing system, so this probe reads the state that separates them.
#
# WHAT IT PRINTS, and what each word rules out:
#   0x04 CTRL        written back, so a write that did not land is visible
#   0x08 STATUS      busy, done, an accumulator write seen
#   0x44 state       bits [11:8] the layer now running, bits [2:0] the sequencer phase
#   0xB8 ring        windows waiting, window being filled, blocks done in it
#   0x78 pulses      clear pulses, start pulses, engine clock, top clock. A start that never reached the engine shows here
#   0xD0 tick32      the engine's free clock counter. If this does not move, the engine has no clock
#   0xC4 0xC8 0xCC   wait, idle and no-request clocks, which say whether the loop was offering a run at all
import mmap
import os
import struct
import time

import numpy as np

from pynq import Overlay, allocate, Clocks

KB1, N1, IMAGES = 49, 16, 128
WIN_BASE, WIN_BLK, WIN_N = 784, 49, 12
ENC_BASE = 1400
P_GEMM1 = 40
D_KB, D_N, D_M, D_AC, D_WC, D_P_EXP = 0x0C, 0x10, 0x14, 0x18, 0x1C, 0x20
D_IMG_N, D_ACC_WORDS = 0xBC, 0xC0
DESC_IDX, DESC_DATA = 0x24, 0x28

fd = os.open("/dev/mem", os.O_RDWR | os.O_SYNC)
pg = mmap.mmap(fd, 4096, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE, offset=0x43C00000)
rd = lambda off: struct.unpack_from("<I", pg, off)[0]
wr = lambda off, v: struct.pack_into("<I", pg, off, v)
dm = mmap.mmap(fd, 0x10000, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE, offset=0x40400000)
drd = lambda off: struct.unpack_from("<I", dm, off)[0]
dwr = lambda off, v: struct.pack_into("<I", dm, off, v)
S2MM_DMACR, S2MM_DMASR = 0x30, 0x34


def load_store(path):
    out = bytearray()
    for line in open(path):
        v = [int(x) for x in line.split()]
        if len(v) >= 18:
            out += bytes(v[2:18])
            out.append(v[1])
    return bytes(out)


store = load_store("store2.txt")
desc = [[int(x, 16) for x in line.split()] for line in open("desc2.txt") if line.strip()]

ol = Overlay("fwd.bit", download=True)
Clocks.fclk0_mhz = 100.0
print("FCLK0 %.2f MHz" % Clocks.fclk0_mhz)

dwr(S2MM_DMACR, 0x4)
for _ in range(1000):
    if drd(S2MM_DMACR) & 0x4 == 0:
        break
dwr(S2MM_DMACR, 0x1)

wr(0x04, 2)
wr(0x04, 0)
wr(0xB4, 0)
sb = allocate(shape=(len(store),), dtype=np.uint8)
sb[:] = np.frombuffer(store, np.uint8)
sb.flush()
ol.dma.sendchannel.transfer(sb)
ol.dma.sendchannel.wait()
sb.freebuffer()
print("STORE bytes %d, register says %d" % (len(store), rd(0x50)))

wr(0xAC, WIN_BASE)
wr(0xB0, WIN_BLK)
wr(0xB4, WIN_N)
wr(D_KB, KB1)
wr(D_N, N1)
wr(D_M, 1)
wr(D_AC, WIN_BASE)
wr(D_WC, 0)
wr(D_P_EXP, P_GEMM1)
wr(D_IMG_N, IMAGES)
wr(D_ACC_WORDS, 4)
wr(0xE8, ENC_BASE)
for layer in range(2):
    for w, val in enumerate(desc[layer]):
        wr(DESC_IDX, (w << 4) | layer)
        wr(DESC_DATA, val & 0xFFFFFFFF)

acts = open("stream_act.bin", "rb").read()
ab = allocate(shape=(len(acts),), dtype=np.uint8)
ab[:] = np.frombuffer(acts, np.uint8)
ab.flush()

# THE SAME TWO CLEARS AND THE SAME WINDOW WAIT AS THE SCRIPT THAT FAILED.
wr(0x04, 2)
wr(0x04, 0)
wr(0x18, WIN_BASE)
print("before the transfer: ring 0x%08x, status 0x%08x" % (rd(0xB8), rd(0x08)))
ol.dma.sendchannel.transfer(ab)
t = time.time()
while ((rd(0xB8) >> 8) & 0x1F) == 0:
    if time.time() - t > 5.0:
        raise SystemExit("the ring never gave a first window: 0x%08x" % rd(0xB8))
print("window seen after %.3f s, ring 0x%08x" % (time.time() - t, rd(0xB8)))

# ARM THE RESULT CHANNEL FIRST, exactly as the script under test does.
resbuf = allocate(shape=(2048,), dtype=np.uint32)
dwr(0x34, 0x1000)
dwr(0x48, resbuf.physical_address)
dwr(0x58, 2048 * 4)
print("\nCTRL BEFORE 0x%08x, tick32 0x%08x, pulses 0x%08x" % (rd(0x04), rd(0xD0), rd(0x78)))
wr(0x04, 1 | 0x20)          # start, model_en
time.sleep(0.05)
print("CTRL AFTER  0x%08x\n" % rd(0x04))
print("   t   CTL    STATUS   state    ring      pulses   tick32   wait idle noreq   mlayer phase")
for i in range(20):
    st = rd(0x08)
    se = rd(0x44)
    ro = rd(0xE0)
    print("%4d STATUS 0x%08x ro_busy %d ro_sent %6d encblk %3d encflags 0x%08x ring 0x%08x mlayer %d idle %d noreq %d"
          % (i, st, ro & 1, rd(0xE4), rd(0xEC), rd(0xF0), rd(0xB8), (se >> 8) & 0xF, rd(0xC8), rd(0xCC)))
    if st & 0x2:
        print("done rose at t=%d" % i)
        break
    time.sleep(0.05)
print("\nwords_loaded %d, enc_blocks %d, stalls %d" % (rd(0x48), rd(0xEC), rd(0x90)))
