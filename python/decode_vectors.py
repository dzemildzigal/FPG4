"""Vectors for `tb_decode_at_p`: the store decoded to integers at the point P, from the SHIPPED step.

`fixp_train.decode` is `payload_dec` plus a scale shift, and the scale shift to the point is the one piece of the store
projection that has no fabric block. The fixture records `decode_store(wc, ws, P)` as `store_project` calls it — twice
per layer, once for the store the step moves and once for the store it lands on — with the codes, the scale code of each
block of sixteen along K, the point, and the decoded tensor.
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

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "rtl", "tb", "vec_decode_at_p.txt")
NSTEP = 2
calls = []
REC = [False]


def hx(a):
    return " ".join("0x%016x" % (int(v) & ((1 << 64) - 1)) for v in np.asarray(a).reshape(-1))


real = F.decode_store


def recording(wc, ws, P, fmt=F.FMT):
    out = real(wc, ws, P, fmt)
    if REC[0]:
        calls.append(dict(wc=np.array(wc), ws=np.array(ws), P=int(P), v=np.array(out)))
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
    F.decode_store = recording
    try:
        for s in range(NSTEP):
            REC[0] = (s == NSTEP - 1)
            F.train_step(store, opt, X[:128], y[:128], p_in, clock, rngs, cfg)
    finally:
        F.decode_store = real
    if not calls:
        raise SystemExit("decode_store was never called: fixp_train changed shape")

    lines = ["%d" % len(calls)]
    for k, c in enumerate(calls):
        R, C = c["wc"].shape
        print("call %d: %d x %d, P %d, ws %d..%d, codes %d..%d, v %d bits"
              % (k, R, C, c["P"], int(c["ws"].min()), int(c["ws"].max()),
                 int(c["wc"].min()), int(c["wc"].max()), int(F.bit_length(c["v"]).max())))
        lines.append("%d %d %d" % (R, C, c["P"]))
        lines.append(hx(c["ws"]))
        lines.append(hx(c["wc"]))
        lines.append(hx(c["v"]))
    open(OUT, "w").write("\n".join(lines) + "\n")
    print("DECODE_VECTORS %d calls, wrote %s" % (len(calls), OUT))
    return 0


if __name__ == "__main__":
    sys.exit(main())
