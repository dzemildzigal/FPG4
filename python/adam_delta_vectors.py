"""Vectors for `tb_adam_delta`: the Adam step itself, recorded from the SHIPPED training step.

WHY IT IS RECORDED AND NOT RE-DERIVED. `v = b2 v + (1 - b2) g^2` is PER ELEMENT, not per block: every element carries its
own exponent, and the block ends by NORMALISING the wide sum back to a forty bit mantissa plus that exponent. So the
fixture comes from calling `v_ema` itself inside a real `train_step`, with the real optimizer state, at the real points.

TWO STEPS, NOT ONE. After the first step `m` is still zero, because `m = b1*0 + (1-b1) g`. A fixture taken from the first
step would prove the block on one live term and a zero exponent. So the recorder runs TWO steps and writes the calls of
the SECOND: by then `m` is a real stored mantissa with real block exponents, both terms are live, and their exponents
differ, which is the case `wide_sum` exists for.

WHAT IS WRITTEN, per call: the shape and the gradient's exponent, then five flat lines of `rows * cols` numbers each:
`me` (one block exponent per 16 rows and column, so `rows/16 * cols` of them), `mm`, `g`, `S` and `ec` (also one per
block). Three of the five are element-sized and two are block-sized, and the bench reads them by those counts.

THE CHECK THE BENCH MUST MAKE. `eg` is `P - OFFSET`, the real exponent of the gradient. It is NOT the point: the
difference is a constant of the format, and a fixture that mixed the two would make the fabric look right by exactly
that constant.
"""
import os
import sys

import numpy as np

import fixp
import fixp_softmax as S
import fixp_train as F
import model3_board as M3
import mnist

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "rtl", "tb", "vec_adam_delta.txt")
NSTEP = 2           # the calls of the second step are the ones written


def main():
    M3.IMAGES = 128
    wc, ws, bb, pp = M3.load_store()
    X, y = mnist.get_x_y_test(mnist.DATA)
    X = np.asarray(X)[:128]
    y = np.asarray(y)[:128].astype(np.int64)
    p_in = F.input_point()
    x = F.input_int(X)
    store = [dict(wc=wc[i], ws=ws[i], b=bb[i], pb=pp[i]) for i in range(len(wc))]
    cfg = F.rung_settings("L7d")           # the shipped configuration: drawn payloads, m at 16 bits, r6 grid
    print("configuration L7d: m_bits %d, r6 %d, eco %d" % (cfg["m_bits"], cfg["r6"], cfg["eco"]))

    opt = [F.new_state(*np.asarray(lay["wc"]).shape) for lay in store]
    opt += [F.new_state(F.bias_column(lay["b"]).shape[0], 1) for lay in store]
    clock = F.AdamClock()
    rngs = {"back": np.random.default_rng([7, 1]), "store": np.random.default_rng([7, 9])}

    calls = []
    step_now = [0]
    real = F.adam_delta

    def recording(S, ec, vm, ve, ct, P, fmt=F.FMT):
        out = real(S, ec, vm, ve, ct, P, fmt)
        if step_now[0] == NSTEP:
            calls.append(dict(S=np.array(S), ec=np.array(ec), vm=np.array(vm), ve=np.array(ve),
                              ct=int(ct), Sd=np.array(out[0]), eb=np.array(out[1]), hot=int(out[2])))
        return out

    F.adam_delta = recording
    try:
        for s in range(NSTEP):
            step_now[0] = s + 1
            F.train_step(store, opt, x[:128], y[:128], p_in, clock, rngs, cfg)
    finally:
        F.adam_delta = real

    if not calls:
        raise SystemExit("no adam_delta calls were recorded: fixp_train changed shape")

    lines = ["%d" % len(calls)]
    for k, c in enumerate(calls):
        S, ec, vm, ve, ct = c["S"], c["ec"], c["vm"], c["ve"], c["ct"]
        Sd, eb = c["Sd"], c["eb"]
        R, C = S.shape
        nb = R // 16
        print("call %d: %d x %d, ct %d, ec %d..%d, S %d bits, Sd %d bits, eb %d..%d, hot %d"
              % (k, R, C, ct, int(ec.min()), int(ec.max()),
                 int(F.bit_length(S).max()) if S.size else 0,
                 int(F.bit_length(Sd).max()) if Sd.size else 0,
                 int(eb.min()), int(eb.max()), c["hot"]))
        def hx(a):
            return " ".join("0x%016x" % (int(v) & ((1 << 64) - 1)) for v in np.asarray(a).reshape(-1))
        lines.append("%d %d" % (R, C))
        lines.append("%d %d" % (ct, c["hot"]))
        lines.append(hx(ec))
        lines.append(hx(vm))
        lines.append(hx(ve))
        lines.append(hx(S))
        lines.append(hx(Sd))
        lines.append(hx(eb))

    open(OUT, "w").write("\n".join(lines) + "\n")
    print("ADAM_DELTA_VECTORS %d calls, wrote %s" % (len(calls), OUT))
    return 0


if __name__ == "__main__":
    sys.exit(main())
