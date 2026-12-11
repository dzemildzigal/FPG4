"""Vectors for `tb_m_ema`: the first moment, recorded from the SHIPPED training step.

WHY IT IS RECORDED AND NOT RE-DERIVED. `m = b1 m + (1 - b1) g` looks like one multiply and one add. It is not: `m` is
stored as a 16 bit mantissa with ONE BLOCK EXPONENT PER SIXTEEN ROWS AND COLUMN, `g` is an integer at its own point, and
the two are added as a WIDE BLOCK SUM whose unit exponent sits sixty bits under the largest term of the block. Every part
of that is a decision in `fixp_train.wide_sum`, so the fixture comes from calling `m_ema` itself inside a real
`train_step`, with the real optimizer state, at the real points.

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

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "rtl", "tb", "vec_m_ema.txt")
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
    real = F.m_ema

    def recording(mm, me, g, eg):
        out = real(mm, me, g, eg)
        if step_now[0] == NSTEP:
            calls.append(dict(mm=np.array(mm), me=np.array(me), g=np.array(g), eg=int(eg),
                              S=np.array(out[0]), ec=np.array(out[1])))
        return out

    F.m_ema = recording
    try:
        for s in range(NSTEP):
            step_now[0] = s + 1
            F.train_step(store, opt, x[:128], y[:128], p_in, clock, rngs, cfg)
    finally:
        F.m_ema = real

    if not calls:
        raise SystemExit("no m_ema calls were recorded: fixp_train changed shape")

    lines = ["%d" % len(calls)]
    for k, c in enumerate(calls):
        mm, me, g, eg = c["mm"], c["me"], c["g"], c["eg"]
        Ss, ec = c["S"], c["ec"]
        R, C = mm.shape
        if R % 16:
            raise SystemExit("call %d: %d rows is not a whole number of blocks" % (k, R))
        print("call %d: %d x %d, me %d..%d, eg %d, S %d bits, |S| max %d, ec %d..%d"
              % (k, R, C, int(me.min()), int(me.max()), eg,
                 int(F.bit_length(Ss).max()) if Ss.size else 0,
                 int(np.abs(Ss).max()) if Ss.size else 0, int(ec.min()), int(ec.max())))
        # EVERY VALUE IS WRITTEN IN HEX, TWO'S COMPLEMENT AT SIXTY FOUR BITS. `%d` in a Verilog `$fscanf` reads THIRTY
        # TWO bits, and the gradient at its point reaches 2^46: a decimal file is read back as garbage that still looks
        # like a gradient. `%h` reads the variable's own width, so the bench gets the number the reference made.
        def hx(a):
            return " ".join("0x%016x" % (int(v) & ((1 << 64) - 1)) for v in np.asarray(a).reshape(-1))
        lines.append("%d %d %d" % (R, C, eg))
        lines.append(hx(me))
        lines.append(hx(mm))
        lines.append(hx(g))
        lines.append(hx(Ss))
        lines.append(hx(ec))

    open(OUT, "w").write("\n".join(lines) + "\n")
    print("M_EMA_VECTORS %d calls, wrote %s" % (len(calls), OUT))
    return 0


if __name__ == "__main__":
    sys.exit(main())
