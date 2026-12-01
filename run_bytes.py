# run_bytes.py
#
# The same case, loaded one byte at a time through ST_DATA instead of the DMA.
#
# WHY THIS EXISTS. Simulation passes this case with the bytes arriving on the store stream. On silicon the DMA run left
# the engine busy and never done, so one of three things is wrong: the descriptor, the byte count the bridge sees, or
# the DMA to gearbox path. The register path removes the last two questions, because it drives the same `s_valid` that
# the simulator drove.
import time
import run_case as rc
from pynq import Overlay

case, want = rc.read_case("vec/vec_fwd.txt")
store = rc.read_store("vec/vec_fwd_store.txt")

ol = Overlay("fwd.bit", download=True)
ip = ol.fwdtop
print("ID 0x%08x" % ip.identifier)

ip.write(ip.CTRL, ip.CTRL_CLEAR)
ip.write(ip.CTRL, 0)
ip.write(ip.D_KB, case["blocks"])
ip.write(ip.D_N, case["n"])
ip.write(ip.D_M, case["m"])
ip.write(ip.D_AC_BASE, case["ac_base"])
ip.write(ip.D_WC_BASE, case["wc_base"])
ip.write(ip.D_P_EXP, case["point"])

ip.write(ip.ST_ADDR, 0)
t0 = time.time()
for b in store:
    ip.write(ip.ST_DATA, b)
print("LOAD_BYTES", len(store), "MS %.3f" % ((time.time() - t0) * 1000.0))
print("STATUS_AFTER_LOAD 0x%08x" % ip.status)
print("FIRES %d" % ip.read(ip.FIRES))

ip.write(ip.CTRL, ip.CTRL_START)
ip.write(ip.CTRL, 0)
for _ in range(2000):
    if ip.status & 0x2:
        break
    time.sleep(0.001)
print("STATUS 0x%08x" % ip.status)
print("FIRES %d" % ip.read(ip.FIRES))

bad = 0
for mi in range(case["m"]):
    for ni in range(case["n"]):
        idx = mi * case["n"] + ni
        ip.write(ip.OUT_SEL, idx >> 2)
        time.sleep(0.0002)
        got = ip.read(ip.OUT[idx & 3])
        got = got - (1 << 32) if got >> 31 else got
        exp = want[(mi, ni)]
        if got != exp:
            bad += 1
            if bad <= 8:
                print("FAIL m %d n %d got %d want %d" % (mi, ni, got, exp))
print("ELEMENTS", case["m"] * case["n"], "MISMATCHES", bad)
print("RESULT", "MATCH" if bad == 0 else "MISMATCH")
