# fpga.py
#
# The register file, driven straight from /dev/mem, with no PYNQ overlay machinery.
#
# WHY NOT PYNQ. `Overlay("fwd.bit")` raised "No Devices Found": the installed PYNQ finds no device on this image, and
# its device list is empty even with the fpga manager in the operating state. The bitstream is loaded by the boot
# image, so this script does not need to load it. It needs four bytes of address decode and 32-bit reads and writes,
# and mmap on /dev/mem gives exactly that.
import mmap, struct, os

BASE = 0x43C00000
SPAN = 0x1000

ID        = 0x00
CTRL      = 0x04
STATUS    = 0x08
D_KB      = 0x0C
D_N       = 0x10
D_M       = 0x14
D_AC_BASE = 0x18
D_WC_BASE = 0x1C
D_P_EXP   = 0x20
ST_ADDR   = 0x24
ST_DATA   = 0x28
FIRES     = 0x2C
OUT_SEL   = 0x30
OUT       = [0x34, 0x38, 0x3C, 0x40]

CTRL_START = 1 << 0
CTRL_CLEAR = 1 << 1


class Fwd:
    def __init__(self, base=BASE, span=SPAN):
        self.fd = os.open("/dev/mem", os.O_RDWR | os.O_SYNC)
        self.mem = mmap.mmap(self.fd, span, mmap.MAP_SHARED,
                             mmap.PROT_READ | mmap.PROT_WRITE, offset=base)
        self.base = base

    def rd(self, off):
        return struct.unpack_from("<I", self.mem, off)[0]

    def wr(self, off, val):
        struct.pack_into("<I", self.mem, off, val & 0xFFFFFFFF)

    def close(self):
        self.mem.close()
        os.close(self.fd)


if __name__ == "__main__":
    # THE ONE NUMBER THAT PROVES THE LINK. If this reads 0x46504734, the fabric is configured, the decoder sees the
    # address the handoff file lists, and every later experiment is worth running.
    f = Fwd()
    ident = f.rd(ID)
    print("BASE %08x" % f.base)
    print("ID %08x" % ident)
    print("STATUS %08x" % f.rd(STATUS))
    print("RESULT", "MATCH" if ident == 0x46504734 else "MISMATCH")
    f.close()
