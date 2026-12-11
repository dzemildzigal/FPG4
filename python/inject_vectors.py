"""Vectors for `tb_inject`: error compensation, ADR-036, from the SHIPPED step.

`inject` puts `A_t sqrt(v) e` into the momentum, where e = target - stored is the part of the step the FP4 grid could
not hold. It is worth 9.88 of the 10.72 points the L7 ladder measures, so it is the block that matters most and the
one with the most places to hide a constant.

The fixture holds every input the block reads — the wide sum and its exponent, the stored v, the error, the new
scale's payload level, the point, the Adam correction — and both outputs, the new wide sum and its exponent, plus the
count of clipped errors.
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

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "rtl", "tb", "vec_inject.txt")
NSTEP = 2
calls = []
REC = [False]


def hx(a):
    return " ".join("0x%016x" % (int(v) & ((1 << 64) - 1)) for v in np.asarray(a).reshape(-1))


real = F.inject


def recording(S_, ec, vm, ve, err, P, at, ws_new, fmt=F.FMT):
    out = real(S_, ec, vm, ve, err, P, at, ws_new, fmt)
    if REC[0]:
        calls.append(dict(S=np.array(S_), ec=np.array(ec), vm=np.array(vm), ve=np.array(ve),
                          err=np.array(err), P=int(P), at=int(at), ws=np.array(ws_new),
                          S2=np.array(out[0]), ec2=np.array(out[1]), clip=int(out[2])))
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
    opt = [F.new_state(*np.asarray(lay["wc"]).shape) for lay in store]
    opt += [F.new_state(F.bias_column(lay["b"]).shape[0], 1) for lay in store]
    clock = F.AdamClock()
    rngs = {"back": np.random.default_rng([7, 1]), "store": np.random.default_rng([7, 9])}
    F.inject = recording
    try:
        for s in range(NSTEP):
            REC[0] = (s == NSTEP - 1)
            F.train_step(store, opt, X[:128], y[:128], p_in, clock, rngs, cfg)
    finally:
        F.inject = real
    if not calls:
        raise SystemExit("inject was never called: fixp_train changed shape")

    lines = ["%d" % len(calls)]
    for k, c in enumerate(calls):
        R, C = c["S"].shape
        print("call %d: %d x %d, P %d, at %d, err %d..%d, S2 %d bits, ec2 %d..%d, clipped %d"
              % (k, R, C, c["P"], c["at"], int(c["err"].min()), int(c["err"].max()),
                 int(F.bit_length(c["S2"]).max()), int(c["ec2"].min()), int(c["ec2"].max()), c["clip"]))
        lines.append("%d %d %d %d %d" % (R, C, c["P"], c["clip"], c["at"]))
        lines.append(hx(c["ec"]))
        lines.append(hx(c["ws"]))
        lines.append(hx(c["vm"]))
        lines.append(hx(c["ve"]))
        lines.append(hx(c["err"]))
        lines.append(hx(c["S"]))
        lines.append(hx(c["S2"]))
        lines.append(hx(c["ec2"]))
    open(OUT, "w").write("\n".join(lines) + "\n")
    print("INJECT_VECTORS %d calls, wrote %s" % (len(calls), OUT))
    return 0


if __name__ == "__main__":
    sys.exit(main())
