# main.py
#
# The board program. Load the overlay, bind the driver, prove the fabric answers.
#
# Run it as root, because programming the programmable logic and mapping /dev/mem both need it. The environment comes
# from the root login shell, which sources /etc/profile.d/xrt_setup.sh and pynq_venv.sh. Nothing is exported by hand.
import fwd4
from pynq import Overlay

ol = Overlay("fwd.bit", download=True)
print("IP_LIST", sorted(ol.ip_dict.keys()))

ip = ol.fwdtop
print("BASE 0x%08x" % ip.mmio.base_addr)
print("SPAN 0x%08x" % ip.mmio.length)
print("ID 0x%08x" % ip.identifier)
print("STATUS 0x%08x" % ip.status)
print("RESULT", "MATCH" if ip.identifier == 0x46504734 else "MISMATCH")
