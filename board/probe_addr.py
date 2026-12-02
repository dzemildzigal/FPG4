"""DO READS ABOVE 0x7F REACH THE REGISTER FILE AT ALL? Each pair below is a live counter and the low address it would
   alias onto if the top address bits were lost. If a pair is equal the read is an alias."""
import mmap, os, struct, time
import numpy as np
from pynq import Overlay, allocate

fd = os.open("/dev/mem", os.O_RDWR | os.O_SYNC)
pg = mmap.mmap(fd, 4096, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE, offset=0x43C00000)
rd = lambda o: struct.unpack_from("<I", pg, o)[0]
wr = lambda o, v: struct.pack_into("<I", pg, o, v)

ol = Overlay("/home/xilinx/fpg4/fwd.bit", download=True)
store = b"".join(struct.pack("<I", w) for w in [int(x, 16) for x in open("/home/xilinx/fpg4/stream_store.txt").read().split()])
wr(0x04, 2); wr(0x04, 0)
wr(0xB4, 0)
sb = allocate(shape=(len(store),), dtype=np.uint8)
sb[:] = np.frombuffer(store, np.uint8); sb.flush()
ol.dma.sendchannel.transfer(sb); ol.dma.sendchannel.wait(); sb.freebuffer()
wr(0x1C, 0)
wr(0x0C, 49); wr(0x10, 16); wr(0x14, 1); wr(0x18, 784); wr(0x20, 40)
wr(0x04, 2); wr(0x04, 0)
wr(0x04, 1)
while not (rd(0x08) & 0x2):
    pass
print("one image done, status %08x" % rd(0x08))
print("PAIR   low addr        high addr")
for lo, hi, name in ((0x08, 0x88, "status / bias lo"),
                     (0x28, 0xA8, "ST_ADDR / BUSY"),
                     (0x2C, 0xAC, "FIRES8 / WIN_BASE"),
                     (0x38, 0xB8, "out1 / WIN_STATE"),
                     (0x3C, 0xBC, "out2 / IMG_N"),
                     (0x04, 0xC4, "CTRL / WAIT"),
                     (0x08, 0xC8, "STATUS / IDLE"),
                     (0x0C, 0xCC, "D_KB / NOREQ"),
                     (0x10, 0xD0, "D_N / TICK"),
                     (0x14, 0xD4, "D_M / LASTRUN"),
                     (0x18, 0xD8, "AC_BASE / DONEAT")):
    print("%02X %08x   %02X %08x   %s%s" % (lo, rd(lo), hi, rd(hi), name, "   ALIAS" if rd(lo) == rd(hi) else ""))
time.sleep(0.02)
print("\ntick32 again %d (a free counter must grow)" % rd(0xD0))
print("0x50 STREAM_BYTES %d, 0x74 ACC_STATS %08x, 0x78 pulses %08x, 0x7C first_fire %08x"
      % (rd(0x50), rd(0x74), rd(0x78), rd(0x7C)))
