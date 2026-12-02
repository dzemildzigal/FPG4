"""READ EVERY REGISTER ADDRESS AND PRINT IT. If two addresses give the same number, the decode is dropping bits, and
   that is visible here in one pass instead of in twenty guesses."""
import mmap, os, struct
fd = os.open("/dev/mem", os.O_RDWR | os.O_SYNC)
pg = mmap.mmap(fd, 4096, mmap.MAP_SHARED, mmap.PROT_READ | mmap.MAP_PROT_WRITE if hasattr(mmap, "MAP_PROT_WRITE") else mmap.PROT_WRITE, offset=0x43C00000)
rd = lambda o: struct.unpack_from("<I", pg, o)[0]
for a in range(0, 0xE4, 4):
    print("%02X %08x" % (a, rd(a)))
