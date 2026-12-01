# probe_regs.py
#
# Read back every descriptor register after writing it. The sequencer loops over the same tile instead of finishing,
# and the counters it loops on come from these registers. If they read back wrong the bus write is the fault; if they
# read back right the fault is in the sequencer.
import run_case as rc
from pynq import Overlay

case, want = rc.read_case("vec/vec_fwd.txt")
ol = Overlay("fwd.bit", download=True)
ip = ol.fwdtop

want_vals = {
    "D_KB": (ip.D_KB, case["blocks"]),
    "D_N": (ip.D_N, case["n"]),
    "D_M": (ip.D_M, case["m"]),
    "D_AC_BASE": (ip.D_AC_BASE, case["ac_base"]),
    "D_WC_BASE": (ip.D_WC_BASE, case["wc_base"]),
    "D_P_EXP": (ip.D_P_EXP, case["point"]),
}
ip.write(ip.CTRL, ip.CTRL_CLEAR); ip.write(ip.CTRL, 0)
for name, (off, val) in want_vals.items():
    ip.write(off, val)

bad = 0
for name, (off, val) in want_vals.items():
    got = ip.read(off)
    ok = got == (val & 0xFFFFFFFF)
    if not ok:
        bad += 1
    print("REG %-10s wrote %-6d read 0x%08x %s" % (name, val, got, "ok" if ok else "WRONG"))

# A full word write followed by a full word read on a register nothing else uses.
ip.write(ip.OUT_SEL, 0x00000000)
print("REG CTRL     read 0x%08x" % ip.read(ip.CTRL))
print("REG STATUS   read 0x%08x" % ip.read(ip.STATUS))
print("REG_STROBES_FAULT", bad)
