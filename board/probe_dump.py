# probe_dump.py
#
# One case, then every register. Numbers, not guesses.
import time
import numpy as np
import fwd4
from pynq import Overlay, allocate

NAMES = {0x00: "ID", 0x04: "CTRL", 0x08: "STATUS", 0x0C: "D_KB", 0x10: "D_N", 0x14: "D_M",
         0x18: "D_AC_BASE", 0x1C: "D_WC_BASE", 0x20: "D_P_EXP", 0x24: "ST_ADDR", 0x28: "ST_DATA",
         0x2C: "FIRES8", 0x30: "OUT_SEL", 0x34: "OUT0", 0x38: "OUT1", 0x3C: "OUT2", 0x40: "OUT3",
         0x44: "PHASE", 0x48: "STORE_WORDS", 0x4C: "STROBES", 0x50: "STREAM_BYTES", 0x54: "WRITES",
         0x58: "AW_LAST", 0x5C: "DBG_ADDR", 0x60: "DBG_LO", 0x64: "DBG_MID", 0x68: "DBG_HI",
         0x6C: "RAW_LO", 0x70: "RAW_HI", 0x74: "FIRES32",
         0x78: "CLR,START,TICK_ENG,TICK_TOP", 0x7C: "LAST_SCALE"}

head = [int(x) for x in open("vec/vec_fwd.txt").readline().split()]
blocks = []
for line in open("vec/vec_fwd_store.txt"):
    v = [int(x) for x in line.split()]
    if len(v) >= 18:
        blocks.append((v[1], v[2:18]))
store = bytearray()
for scale, payloads in blocks:
    store += bytes(payloads)
    store.append(scale)

ol = Overlay("fwd.bit", download=True)
ip = ol.fwdtop
ip.clear()
print("AFTER_CLEAR CTRL 0x%08x  WRITES %d  START_PULSES %d  CLR_PULSES %d"
      % (ip.read(0x04), ip.read(0x54), (ip.read(0x78) >> 16) & 0xFF, ip.read(0x78) >> 24))

buf = allocate(shape=(len(store),), dtype=np.uint8)
buf[:] = np.frombuffer(bytes(store), dtype=np.uint8)
buf.flush()
ol.dma.sendchannel.transfer(buf)
ol.dma.sendchannel.wait()
w = ip.read(0x78)
print("AFTER_LOAD  WRITES %d  START_PULSES %d  CLR_PULSES %d" % (ip.read(0x54), (w >> 16) & 0xFF, w >> 24))

ip.write(ip.D_KB, head[3]); ip.write(ip.D_N, head[2]); ip.write(ip.D_M, head[0])
ip.write(ip.D_AC_BASE, head[4]); ip.write(ip.D_WC_BASE, head[5]); ip.write(ip.D_P_EXP, head[6])
ip.start()
t0 = time.time()
while not ip.done and time.time() - t0 < 5:
    time.sleep(0.01)
time.sleep(0.05)
print("\n=== EVERY REGISTER AFTER ONE RUN ===")
for addr in sorted(NAMES):
    print("0x%02x %-28s 0x%08x %d" % (addr, NAMES[addr], ip.read(addr), ip.read(addr)))
