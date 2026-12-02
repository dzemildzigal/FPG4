# probe_x.py: WHERE THE READ STOPS ANSWERING
#
# One setup, one big transfer, then reads with a print before each one. If the print before a read is the last line, that
# read is the one that never returns, and the register number names the fault.
import mmap
import os
import struct
import time

import numpy as np

import fwd4
from pynq import Overlay, allocate

KB, N, P_EXP = 49, 16, 40
ACT_BYTES = KB * 17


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

ol = Overlay("fwd.bit", download=True)
fd = os.open("/dev/mem", os.O_RDWR | os.O_SYNC)
pg = mmap.mmap(fd, 4096, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE, offset=0x43C00000)
rd = lambda off: struct.unpack_from("<I", pg, off)[0]
wr = lambda off, v: struct.pack_into("<I", pg, off, v)

print("STEP id before anything %08x" % rd(0x00))
wr(0x04, 2)
wr(0x04, 0)
wr(0xB4, 0)
sb = allocate(shape=(len(store),), dtype=np.uint8)
sb[:] = np.frombuffer(store, np.uint8)
sb.flush()
ol.dma.sendchannel.transfer(sb)
ol.dma.sendchannel.wait()
sb.freebuffer()
print("STEP store loaded, bytes %d words %d" % (rd(0x50), rd(0x48)))

wr(0xAC, 784)
wr(0xB0, 49)
wr(0xB4, 4)
wr(0x0C, KB)
wr(0x10, N)
wr(0x14, 1)
wr(0x1C, 0)
wr(0x20, P_EXP)
wr(0xBC, 1)
wr(0x04, 2)
wr(0x04, 0)
wr(0x18, 784)
print("STEP armed, state %08x" % rd(0xB8))

ab = allocate(shape=(len(acts),), dtype=np.uint8)
ab[:] = np.frombuffer(acts, np.uint8)
ab.flush()
ol.dma.sendchannel.transfer(ab)
print("STEP transfer issued")

for i in range(6):
    print("  about to read ID", flush=True)
    v0 = rd(0x00)
    print("  about to read state", flush=True)
    v8 = rd(0xB8)
    print("  %d: id %08x state %08x bytes %d cycles %d" % (i, v0, v8, rd(0x50), rd(0xA8)), flush=True)
    time.sleep(0.2)

print("STEP done, waiting for the transfer")
ol.dma.sendchannel.wait()
ab.freebuffer()
print("STEP transfer complete, bytes %d" % rd(0x50))
