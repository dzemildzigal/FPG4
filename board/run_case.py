# run_case.py
#
# The first comparison on silicon: the simulator's own test case, loaded through the DMA, compared element by element.
#
# THE CASE. Three rows, thirty-two columns, eight outputs, two activation blocks. The activation blocks live from
# block 0, the weight blocks from block 6, and the layer point is 40. This is the case `tb/tb_fwd_engine.sv` uses, so
# the expected numbers are the ones the gate already passed in simulation.
#
# THE STORE FORMAT. Seventeen bytes per block: the sixteen payload codes first, then the scale code. `vec_fwd_store.txt`
# lists them as block, scale, payload 0 to 15, so the script reorders them.
#
# THE DATA PATH. A buffer in DDR, the AXI DMA in memory to stream mode, the gearbox turning four bytes per beat into
# one byte per clock, and `dma_bridge` counting those bytes into the store. This is the machine that was built.
import time
import numpy as np

import fwd4
from pynq import Overlay, allocate

# The example case, and the expected output for every element, both read from the simulator's own files.
def read_case(path):
    with open(path) as f:
        lines = [l.split() for l in f if l.strip()]
    m, k, n, blocks, ac_base, wc_base, point = (int(v) for v in lines[0])
    want = {}
    for row in lines[1:]:
        if len(row) == 3:
            mi, ni, v = (int(x) for x in row)
            want[(mi, ni)] = v
        elif len(row) == 4:                      # the accumulator store words, not used here
            continue
    return dict(m=m, k=k, n=n, blocks=blocks, ac_base=ac_base, wc_base=wc_base, point=point), want


def read_store(path):
    """Seventeen bytes per block: payloads 0 to 15, then the scale."""
    out = bytearray()
    with open(path) as f:
        for line in f:
            f_ = line.split()
            if not f_:
                continue
            scale = int(f_[1])
            payload = [int(v) for v in f_[2:18]]
            assert len(payload) == 16, "a store line must carry one scale and sixteen payloads"
            out.extend(payload)
            out.append(scale)
    return bytes(out)


def main():
    case, want = read_case("vec/vec_fwd.txt")
    store = read_store("vec/vec_fwd_store.txt")
    print("CASE", case)
    print("STORE_BYTES", len(store), "BLOCKS", len(store) // 17)
    print("WANT_ELEMENTS", len(want))

    ol = Overlay("fwd.bit", download=True)
    ip = ol.fwdtop
    print("ID 0x%08x" % ip.identifier)

    # Clear, then describe the layer. The point is signed and lives in the low nine bits.
    ip.write(ip.CTRL, ip.CTRL_CLEAR)
    ip.write(ip.CTRL, 0)
    ip.write(ip.D_KB, case["blocks"])
    ip.write(ip.D_N, case["n"])
    ip.write(ip.D_M, case["m"])
    ip.write(ip.D_AC_BASE, case["ac_base"])
    ip.write(ip.D_WC_BASE, case["wc_base"])
    ip.write(ip.D_P_EXP, case["point"])

    # The store arrives as a stream. The DMA reads it from DDR and the gearbox turns beats into bytes.
    buf = allocate(shape=(len(store),), dtype=np.uint8)
    buf[:] = np.frombuffer(store, dtype=np.uint8)
    buf.flush()

    t0 = time.time()
    ol.dma.sendchannel.transfer(buf)
    ol.dma.sendchannel.wait()
    t_load = time.time() - t0

    # Start and wait. `done` is sticky, so a single read after the wait cannot miss it.
    ip.write(ip.CTRL, ip.CTRL_START)
    ip.write(ip.CTRL, 0)
    for _ in range(1000):
        if ip.status & 0x2:
            break
        time.sleep(0.001)
    print("STATUS 0x%08x" % ip.status)
    print("LOAD_MS %.3f" % (t_load * 1000.0))

    # Every element: select its accumulator word, then read its lane.
    bad = 0
    for mi in range(case["m"]):
        for ni in range(case["n"]):
            idx = mi * case["n"] + ni
            word, lane = idx >> 2, idx & 3
            ip.write(ip.OUT_SEL, word)
            time.sleep(0.0002)
            got = ip.read(ip.OUT[lane])
            got = got - (1 << 32) if got >> 31 else got
            exp = want[(mi, ni)]
            if got != exp:
                bad += 1
                if bad <= 8:
                    print("FAIL m %d n %d got %d want %d" % (mi, ni, got, exp))

    print("ELEMENTS", case["m"] * case["n"], "MISMATCHES", bad)
    print("RESULT", "MATCH" if bad == 0 else "MISMATCH")


if __name__ == "__main__":
    main()
