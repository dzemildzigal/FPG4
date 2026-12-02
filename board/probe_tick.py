"""IS THE CLOCK STAMP RUNNING? Read the free counter three times with gaps, and the packed pulse word."""
import mmap, os, struct, time
fd = os.open("/dev/mem", os.O_RDWR | os.O_SYNC)
pg = mmap.mmap(fd, 4096, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE, offset=0x43C00000)
rd = lambda o: struct.unpack_from("<I", pg, o)[0]
wr = lambda o, v: struct.pack_into("<I", pg, o, v)
wr(0x04, 2)
wr(0x04, 0)
time.sleep(0.001)
a = rd(0xD0)
time.sleep(0.01)
b = rd(0xD0)
time.sleep(0.01)
c = rd(0xD0)
print("tick32 %d then %d then %d, so %d clocks in 10 ms and %d in the next 10 ms (1000000 expected)"
      % (a, b, c, b - a, c - b))
print("busy %d idle %d wait %d noreq %d" % (rd(0xA8), rd(0xC8), rd(0xC4), rd(0xCC)))
print("packed pulses %08x = clr %d start %d tick_eng %d tick_top %d" % (rd(0x78), (rd(0x78) >> 24) & 0xFF, (rd(0x78) >> 16) & 0xFF, (rd(0x78) >> 8) & 0xFF, rd(0x78) & 0xFF))
print("last_run_at %d done_at %d" % (rd(0xD4), rd(0xD8)))
