# first_light.py
#
# The first thing the board must prove: the bitstream loads, the processing system finds the register file where the
# handoff file says it is, and the identifier register reads back. If the ID reads 0x46504734 then the fabric is
# configured and the address decode works. Everything else depends on this one number.
from pynq import Overlay

o = Overlay("fwd.bit", download=True)
print("IPS", sorted(o.ip_dict.keys()))

name = None
for k in o.ip_dict.keys():
    if "fwdtop" in k:
        name = k
        break
print("FWD_IP", name)

if name is None:
    print("RESULT no fwdtop in the overlay")
else:
    d = getattr(o, name)
    ident = d.read(0x00)
    status = d.read(0x08)
    print("ID %08x" % ident)
    print("STATUS %08x" % status)
    print("RESULT", "MATCH" if ident == 0x46504734 else "MISMATCH")
