"""SET THE FABRIC CLOCK TO 100 MHz AND PROVE IT WITH tick32. PYNQ sets the clock at boot from the FSBL, and the FSBL for
   this board leaves FCLK0 at 62.5 MHz. The block design DECLARES 100 MHz, and the build closes timing at 100 MHz
   (WNS +0.9 ns), so raising the clock is free and gives back the factor we were leaving on the table."""
import mmap, os, struct, time
from pynq import Overlay, Clocks
ol = Overlay("/home/xilinx/fpg4/fwd.bit", download=True)
fd = os.open("/dev/mem", os.O_RDWR | os.O_SYNC)
pg = mmap.mmap(fd, 4096, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE, offset=0x43C00000)
rd = lambda o: struct.unpack_from("<I", pg, o)[0]


def rate():
    a = rd(0xD0); t = time.time()
    time.sleep(1.0)
    return (rd(0xD0) - a) / (time.time() - t) / 1e6


print("before: %.2f MHz (PYNQ reports fclk0 %.2f MHz)" % (rate(), Clocks.fclk0_mhz))
Clocks.fclk0_mhz = 100.0
time.sleep(0.05)
print("after:  %.2f MHz (PYNQ reports fclk0 %.2f MHz)" % (rate(), Clocks.fclk0_mhz))
