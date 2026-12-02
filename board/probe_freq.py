"""WHAT FREQUENCY DOES THE FABRIC ACTUALLY RUN AT? tick32 counts every clock. One second of wall time tells the rate
   with no assumption about the block design's FREQ_HZ property."""
import mmap, os, struct, time
from pynq import Overlay
ol = Overlay("/home/xilinx/fpg4/fwd.bit", download=True)
fd = os.open("/dev/mem", os.O_RDWR | os.O_SYNC)
pg = mmap.mmap(fd, 4096, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE, offset=0x43C00000)
rd = lambda o: struct.unpack_from("<I", pg, o)[0]
a = rd(0xD0); t = time.time()
time.sleep(2.0)
b = rd(0xD0); d = time.time() - t
print("tick32 grew %d in %.4f s, so the fabric runs at %.2f MHz" % (b - a, d, (b - a) / d / 1e6))
print("the block design declares FREQ_HZ 100000000")
