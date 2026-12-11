"""Vectors for `tb_store_project`: the store moved by the step and put back on the FP4 grid.

`store_project` is four gated functions in a row — decode the store at P, subtract the step, find the block maximum,
encode, decode the new store, subtract for the error. The bench checks each stage's answer, so a fault names the stage.

THE DRAW IS OFF IN THIS FIXTURE, AND THAT IS DELIBERATE. `cfg["draw"] = 0` passes `rng=None` to `encode_blocks_sr`,
which takes the NEAREST payload. A stochastic draw cannot be bit-identical to numpy's PCG64 stream by construction: the
equivalence of the draw is statistical, it is measured by `tb_enc_sr` (3744 payloads, both formats) and by the L6d rung
of the ladder, and repeating that measurement here would prove nothing new. What this fixture proves is the datapath
around the draw, bit for bit, which is where the constants live.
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

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "rtl", "tb", "vec_store_project.txt")
NSTEP = 2
calls = []
REC = [False]


def hx(a):
    return " ".join("0x%016x" % (int(v) & ((1 << 64) - 1)) for v in np.asarray(a).reshape(-1))


real = F.store_project


def recording(wc, ws, dw, P, rng, fmt=F.FMT):
    out = real(wc, ws, dw, P, rng, fmt)
    if REC[0]:
        # `target` is not one of `store_project`'s returns, and the bench needs it: it is the store decoded at P minus
        # the step, which is `err` plus the store the run landed on. Computing it here from the SHIPPED decoder keeps
        # the bench from deriving it in SystemVerilog.
        nwc_a, nws_a = np.array(out[0]), np.array(out[1])
        stored_new = F.decode_store(nwc_a, nws_a, int(P), fmt)
        calls.append(dict(wc=np.array(wc), ws=np.array(ws), dw=np.array(dw), P=int(P),
                          nwc=nwc_a, nws=nws_a, err=np.array(out[2]),
                          target=np.array(out[2]) + stored_new))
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
    cfg["draw"] = 0                      # the nearest payload, for the reason in this file's docstring
    print("configuration: m_bits %d, r6 %d, eco %d, draw %d" % (cfg["m_bits"], cfg["r6"], cfg["eco"], cfg["draw"]))
    opt = [F.new_state(*np.asarray(lay["wc"]).shape) for lay in store]
    opt += [F.new_state(F.bias_column(lay["b"]).shape[0], 1) for lay in store]
    clock = F.AdamClock()
    rngs = {"back": np.random.default_rng([7, 1]), "store": np.random.default_rng([7, 9])}
    F.store_project = recording
    try:
        for s in range(NSTEP):
            REC[0] = (s == NSTEP - 1)
            F.train_step(store, opt, X[:128], y[:128], p_in, clock, rngs, cfg)
    finally:
        F.store_project = real
    if not calls:
        raise SystemExit("store_project was never called: fixp_train changed shape")

    lines = ["%d" % len(calls)]
    for k, c in enumerate(calls):
        R, C = c["wc"].shape
        print("call %d: %d x %d, P %d, dw %d bits, err %d bits, target %d bits, ws %d..%d -> %d..%d"
              % (k, R, C, c["P"], int(F.bit_length(c["dw"]).max()), int(F.bit_length(c["err"]).max()),
                 int(F.bit_length(c["target"]).max()),
                 int(c["ws"].min()), int(c["ws"].max()), int(c["nws"].min()), int(c["nws"].max())))
        lines.append("%d %d %d" % (R, C, c["P"]))
        lines.append(hx(c["ws"]))
        lines.append(hx(c["wc"]))
        lines.append(hx(c["dw"]))
        lines.append(hx(c["nws"]))
        lines.append(hx(c["nwc"]))
        lines.append(hx(c["err"]))
        lines.append(hx(c["target"]))
    open(OUT, "w").write("\n".join(lines) + "\n")
    print("STORE_PROJECT_VECTORS %d calls, wrote %s" % (len(calls), OUT))
    return 0


if __name__ == "__main__":
    sys.exit(main())
