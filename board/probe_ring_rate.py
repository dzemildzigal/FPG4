# probe_ring_rate.py
#
# THE FILL RATE IN RING MODE, WITH NO ENGINE RUNNING.
#
# The ring stops taking bytes when every window holds an image, so this measures how fast the stream fills the ring and
# nothing else. Compare it with probe_rate.py, which measures the same stream with the ring off: if ring mode is slower,
# the cost is at the window boundary and not in the DMA.
import mmap
import os
import struct
import sys
import time

import numpy as np

import fwd4
from pynq import Overlay, allocate

KB = 49
WIN_BASE, WIN_BLK, WIN_N = 784, KB, 24

fd = os.open("/dev/mem", os.O_RDWR | os.O_SYNC)
pg = mmap.mmap(fd, 4096, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE, offset=0x43C00000)
rd = lambda off: struct.unpack_from("<I", pg, off)[0]
wr = lambda off, v: struct.pack_into("<I", pg, off, v)

acts = open("stream_act.bin", "rb").read()
ol = Overlay("fwd.bit", download=True)

for n_win in (int(sys.argv[1]) if len(sys.argv) > 1 else 24,):
    wr(0x04, 2)
    wr(0x04, 0)
    wr(0xAC, WIN_BASE)
    wr(0xB0, WIN_BLK)
    wr(0xB4, n_win)
    wr(0x04, 2)
    wr(0x04, 0)
    ab = allocate(shape=(len(acts),), dtype=np.uint8)
    ab[:] = np.frombuffer(acts, np.uint8)
    ab.flush()
    t0 = time.time()
    ol.dma.sendchannel.transfer(ab)
    last, still = -1, 0
    while still < 40:
        b = rd(0x50)
        if b == last:
            still += 1
        else:
            still = 0
            last = b
    dt = time.time() - t0
    print("RING %2d windows: %6d bytes in %.4f s = %.1f MB/s (ring holds %d bytes)"
          % (n_win, last, dt, last / dt / 1e6, n_win * WIN_BLK * 17))
    ab.freebuffer()
