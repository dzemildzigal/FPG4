"""IS THE READ OUT COST THE BUS OR THE PYTHON LOOP? Three ways to move the same 2048 words, timed."""
import mmap, os, struct, time
from pynq import Overlay, Clocks
ol = Overlay("/home/xilinx/fpg4/fwd.bit", download=True)
Clocks.fclk0_mhz = 100.0
fd = os.open("/dev/mem", os.O_RDWR | os.O_SYNC)
pg = mmap.mmap(fd, 4096, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE, offset=0x43C00000)
rd = lambda o: struct.unpack_from("<I", pg, o)[0]
wr = lambda o, v: struct.pack_into("<I", pg, o, v)
LU = struct.Struct("<I").unpack_from

N = 512
t = time.time()
out = []
for w in range(N):
    wr(0x30, w)
    for k in range(4):
        out.append(rd(0x34 + 4 * k))
a = time.time() - t

t = time.time()
out = []
for w in range(N):
    wr(0x30, w)
    out.extend(LU(pg, w and 0x34 or 0x34))
    out.extend(LU(pg, 0x38)); out.extend(LU(pg, 0x3C)); out.extend(LU(pg, 0x40))
b = time.time() - t

t = time.time()
n = 0
for w in range(N):
    wr(0x30, w)
    for k in range(4):
        n += rd(0x34 + 4 * k)
c = time.time() - t

t = time.time()
buf = pg[0x34:0x44]              # ten words, one slice, no Python per word
d = time.time() - t
print("A  write select + 4 unpack_from per word : %.4f s, %.2f us per result" % (a, a / 2048 * 1e6))
print("B  write select + 4 unpack_from tuples   : %.4f s, %.2f us per result" % (b, b / 2048 * 1e6))
print("C  write select + 4 unpack_from in sum   : %.4f s, %.2f us per result" % (c, c / 2048 * 1e6))
print("D  one 16 byte slice of 4 words          : %.4f s, %.2f us per word" % (d, d / 4 * 1e6))
