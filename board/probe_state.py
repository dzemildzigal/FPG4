# probe_state.py
#
# Where the sequencer stops. The run reported busy with 38 lane fires and never done, so the question is whether it is
# progressing slowly or stopped dead. Sampling the fire counter over a second answers it, and the status bits say which
# phase register stuck: busy, done and acc_we_seen are all visible.
import time
import run_case as rc
from pynq import Overlay

case, want = rc.read_case("vec/vec_fwd.txt")
store = rc.read_store("vec/vec_fwd_store.txt")

ol = Overlay("fwd.bit", download=True)
ip = ol.fwdtop

ip.write(ip.CTRL, ip.CTRL_CLEAR); ip.write(ip.CTRL, 0)
for off, val in ((ip.D_KB, case["blocks"]), (ip.D_N, case["n"]), (ip.D_M, case["m"]),
                 (ip.D_AC_BASE, case["ac_base"]), (ip.D_WC_BASE, case["wc_base"]),
                 (ip.D_P_EXP, case["point"])):
    ip.write(off, val)
for b in store:
    ip.write(ip.ST_DATA, b)

ip.write(ip.CTRL, ip.CTRL_START); ip.write(ip.CTRL, 0)
for i in range(10):
    print("T%02d STATUS 0x%08x FIRES %d" % (i, ip.status, ip.read(ip.FIRES)))
    time.sleep(0.1)
