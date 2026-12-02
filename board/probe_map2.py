"""WRITE TWO KNOWN PATTERNS AND READ THE WHOLE SPACE. A value that appears at an address it was never written to is
   an alias, and its true home is the address it WAS written to."""
import mmap, os, struct
fd = os.open("/dev/mem", os.O_RDWR | os.O_SYNC)
pg = mmap.mmap(fd, 4096, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE, offset=0x43C00000)
rd = lambda o: struct.unpack_from("<I", pg, o)[0]
wr = lambda o, v: struct.pack_into("<I", pg, o, v)
wr(0x04, 2); wr(0x04, 0)
wr(0x18, 0x11111111)          # D_AC_BASE
wr(0x20, 0x22222222)          # D_P_EXP
for a in (0x18, 0x58, 0x98, 0x9C, 0xD8, 0xDC, 0x20, 0x60, 0xA0, 0xE0, 0xB0, 0x30):
    print("%02X -> %08x" % (a, rd(a)))
