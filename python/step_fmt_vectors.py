"""Vectors for `tb_step_fmt`: the three formatters that end a layer's optimizer pass, from the SHIPPED step.

    step_at      the block sum moved to the point P, which is the step in the store's own units
    bfp_round    the wide sum stored at `mbits` per value, one exponent per block of 16 rows
    v_store_r6   the stored form of v: r = 1/sqrt(v) on the 6-bit half-octave grid (rung L7d)

All three format state the earlier blocks already produced, they are called from inside `train_step`, and every one
of them is WRAPPED here rather than re-derived: a second implementation of a formatter is a second place for a bias to
hide. One file, three sections, because the three are called at different rates inside one layer — the two moment
formatters once per tensor, the v formatter on the tensors only and not on the bias columns.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fixp
import fixp_softmax as S
import fixp_train as F
import model3_board as M3
import mnist

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "rtl", "tb", "vec_step_fmt.txt")
NSTEP = 2
nsA, nsB, nsC = [], [], []
REC = [False]


def hx(a):
    return " ".join("0x%016x" % (int(v) & ((1 << 64) - 1)) for v in np.asarray(a).reshape(-1))


real_at, real_bfp, real_r6 = F.step_at, F.bfp_round, F.v_store_r6


def rec_at(d_blocks, p_target, fmt=F.FMT):
    out = real_at(d_blocks, p_target, fmt)
    if REC[0]:
        Sd, ed = d_blocks
        R, C = np.asarray(Sd).shape
        nsA.append(dict(R=R, C=C, P=int(p_target), ed=np.array(ed), Sd=np.array(Sd), dw=np.asarray(out)))
    return out


def rec_bfp(S_, ec, mbits):
    out = real_bfp(S_, ec, mbits)
    if REC[0]:
        R, C = np.asarray(S_).shape
        nsB.append(dict(R=R, C=C, mbits=int(mbits), ec=np.array(ec), S=np.asarray(S_),
                        mm=np.asarray(out[0]), me=np.asarray(out[1])))
    return out


def rec_r6(vm, ve):
    out = real_r6(vm, ve)
    if REC[0]:
        R, C = np.asarray(vm).shape
        nsC.append(dict(R=R, C=C, vm=np.asarray(vm), ve=np.asarray(ve),
                        vms=np.asarray(out[0]), ves=np.asarray(out[1])))
    return out


def main():
    M3.IMAGES = 128
    wc, ws, bb, pp = M3.load_store()
    X, y = mnist.get_x_y_test(mnist.DATA)
    X = np.asarray(X)[:128]
    y = np.asarray(y)[:128].astype(np.int64)
    p_in = F.input_point()
    store = [dict(wc=wc[i], ws=ws[i], b=bb[i], pb=pp[i]) for i in range(len(wc))]
    cfg = F.rung_settings("L7d")
    print("configuration L7d: m_bits %d, r6 %d, eco %d" % (cfg["m_bits"], cfg["r6"], cfg["eco"]))
    opt = [F.new_state(*np.asarray(lay["wc"]).shape) for lay in store]
    opt += [F.new_state(F.bias_column(lay["b"]).shape[0], 1) for lay in store]
    clock = F.AdamClock()
    rngs = {"back": np.random.default_rng([7, 1]), "store": np.random.default_rng([7, 9])}
    F.step_at, F.bfp_round, F.v_store_r6 = rec_at, rec_bfp, rec_r6
    try:
        for s in range(NSTEP):
            REC[0] = (s == NSTEP - 1)
            F.train_step(store, opt, X[:128], y[:128], p_in, clock, rngs, cfg)
    finally:
        F.step_at, F.bfp_round, F.v_store_r6 = real_at, real_bfp, real_r6
    if not nsA or not nsB or not nsC:
        raise SystemExit("a formatter was never called: fixp_train changed shape")

    lines = ["%d" % len(nsA)]
    for k, c in enumerate(nsA):
        print("step_at   %d: %d x %d, P %d, Sd %d bits, dw %d bits"
              % (k, c["R"], c["C"], c["P"], int(F.bit_length(c["Sd"]).max()), int(F.bit_length(c["dw"]).max())))
        lines.append("%d %d %d" % (c["R"], c["C"], c["P"]))
        lines.append(hx(c["ed"]))
        lines.append(hx(c["Sd"]))
        lines.append(hx(c["dw"]))

    lines.append("%d" % len(nsB))
    for k, c in enumerate(nsB):
        print("bfp_round %d: %d x %d, mbits %d, mm %d bits, me %d..%d"
              % (k, c["R"], c["C"], c["mbits"], int(F.bit_length(c["mm"]).max()),
                 int(c["me"].min()), int(c["me"].max())))
        lines.append("%d %d %d" % (c["R"], c["C"], c["mbits"]))
        lines.append(hx(c["ec"]))
        lines.append(hx(c["S"]))
        lines.append(hx(c["mm"]))
        lines.append(hx(c["me"]))

    lines.append("%d" % len(nsC))
    for k, c in enumerate(nsC):
        print("v_store_r6 %d: %d x %d, vms %d, ves %d..%d"
              % (k, c["R"], c["C"], int(c["vms"].max()), int(c["ves"].min()), int(c["ves"].max())))
        lines.append("%d %d" % (c["R"], c["C"]))
        lines.append(hx(c["vm"]))
        lines.append(hx(c["ve"]))
        lines.append(hx(c["vms"]))
        lines.append(hx(c["ves"]))

    open(OUT, "w").write("\n".join(lines) + "\n")
    print("STEP_FMT_VECTORS %d step_at, %d bfp_round, %d v_store_r6, wrote %s"
          % (len(nsA), len(nsB), len(nsC), OUT))
    return 0


if __name__ == "__main__":
    sys.exit(main())
