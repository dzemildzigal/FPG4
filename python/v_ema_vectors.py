"""Vectors for `tb_v_ema`: the second moment, recorded from the SHIPPED training step.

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

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "rtl", "tb", "vec_v_ema.txt")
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
    real = F.v_ema

    def recording(vm, ve, g, eg):
        out = real(vm, ve, g, eg)
        if step_now[0] == NSTEP:
            calls.append(dict(vm=np.array(vm), ve=np.array(ve), g=np.array(g), eg=int(eg),
                              vmo=np.array(out[0]), veo=np.array(out[1])))
        return out

    F.v_ema = recording
    try:
        for s in range(NSTEP):
            step_now[0] = s + 1
            F.train_step(store, opt, x[:128], y[:128], p_in, clock, rngs, cfg)
    finally:
        F.v_ema = real

    if not calls:
        raise SystemExit("no v_ema calls were recorded: fixp_train changed shape")

    lines = ["%d" % len(calls)]
    for k, c in enumerate(calls):
        vm, ve, g, eg = c["vm"], c["ve"], c["g"], c["eg"]
        vmo, veo = c["vmo"], c["veo"]
        R, C = vm.shape
        print("call %d: %d x %d, ve %d..%d, eg %d, vm %d bits, out ve %d..%d"
              % (k, R, C, int(ve.min()), int(ve.max()), eg,
                 int(F.bit_length(vm).max()) if vm.size else 0, int(veo.min()), int(veo.max())))
        # HEX, TWO'S COMPLEMENT AT SIXTY FOUR BITS. A Verilog `%d` reads thirty two, and these magnitudes reach 2^40.
        def hx(a):
            return " ".join("0x%016x" % (int(v) & ((1 << 64) - 1)) for v in np.asarray(a).reshape(-1))
        lines.append("%d %d %d" % (R, C, eg))
        lines.append(hx(ve))
        lines.append(hx(vm))
        lines.append(hx(g))
        lines.append(hx(vmo))
        lines.append(hx(veo))

    open(OUT, "w").write("\n".join(lines) + "\n")
    print("V_EMA_VECTORS %d calls, wrote %s" % (len(calls), OUT))
    return 0


if __name__ == "__main__":
    sys.exit(main())
