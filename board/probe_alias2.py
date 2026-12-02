# probe_alias2.py
#
# DOES A WRITE TO 0xC0 MOVE ANYTHING ELSE.
#
# probe_y, which never writes 0xC0, gives the right answer five times in a row. probe_buf, which writes 0xC0 with four,
# is wrong every time, and a single run cannot depend on that value: with one image the engine never adds the offset. So
# the write itself must be landing somewhere else. Every descriptor is read back before and after it.
import mmap
import os
import struct

import fwd4
from pynq import Overlay

fd = os.open("/dev/mem", os.O_RDWR | os.O_SYNC)
pg = mmap.mmap(fd, 4096, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE, offset=0x43C00000)
rd = lambda off: struct.unpack_from("<I", pg, off)[0]
wr = lambda off, v: struct.pack_into("<I", pg, off, v)

ol = Overlay("fwd.bit", download=True)

watch = [0x0C, 0x10, 0x14, 0x18, 0x1C, 0x20, 0xBC]
names = {0x0C: "KB", 0x10: "N", 0x14: "M", 0x18: "AC_BASE", 0x1C: "WC_BASE", 0x20: "P_EXP", 0xBC: "IMG_N"}

wr(0x04, 2)
wr(0x04, 0)
wr(0x0C, 49)
wr(0x10, 16)
wr(0x14, 1)
wr(0x18, 784)
wr(0x1C, 0)
wr(0x20, 40)
wr(0xBC, 1)

before = {a: rd(a) for a in watch}
print("BEFORE " + " ".join("%s=%d" % (names[a], before[a]) for a in watch))

wr(0xC0, 4)
after = {a: rd(a) for a in watch}
print("AFTER  " + " ".join("%s=%d" % (names[a], after[a]) for a in watch))

bad = [names[a] for a in watch if before[a] != after[a]]
print("MOVED " + (", ".join(bad) if bad else "nothing") )

print("0xC0 reads %d, 0xB4 reads %d, 0xB0 reads %d, 0xAC reads %d" % (rd(0xC0), rd(0xB4), rd(0xB0), rd(0xAC)))
