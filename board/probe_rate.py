# probe_rate.py
#
# HOW FAST THE STREAM ACTUALLY IS, WITH NO ENGINE IN THE WAY.
#
# The gearbox takes bytes into the bridge, and the bridge packs a block every seventeen bytes. With the ring off the
# bridge free runs, so this measures the DMA and the packing path and nothing else. Three sizes, because a short transfer
# pays for its own start and a long one does not.
import mmap
import os
import struct
import time

import numpy as np

import fwd4
from pynq import Overlay, allocate, Clocks

fd = os.open("/dev/mem", os.O_RDWR | os.O_SYNC)
pg = mmap.mmap(fd, 4096, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE, offset=0x43C00000)
rd = lambda off: struct.unpack_from("<I", pg, off)[0]
wr = lambda off, v: struct.pack_into("<I", pg, off, v)

ol = Overlay("fwd.bit", download=True)
Clocks.fclk0_mhz = 100.0
ip = ol.fwdtop

for size in (106624, 1048576, 4194304):
    buf = allocate(shape=(size,), dtype=np.uint8)
    buf[:] = np.zeros(size, dtype=np.uint8)
    buf.flush()
    wr(0x04, 2)
    wr(0x04, 0)
    wr(0xB4, 0)                                 # ring off, the bridge free runs
    n0 = rd(0x50)
    t0 = time.time()
    ol.dma.sendchannel.transfer(buf)
    ol.dma.sendchannel.wait()
    dt = time.time() - t0
    n = rd(0x50) - n0
    print("SIZE %8d bytes in %.4f s  %.1f MB/s  %d bytes counted"
          % (size, dt, size / dt / 1e6, n))
    buf.freebuffer()
