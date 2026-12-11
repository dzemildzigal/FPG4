"""Vectors for `tb_db_acc`: the bias gradient, all three layers, over the real 128 images.

WHAT `db` IS, STRAIGHT FROM THE REFERENCE. `fixp_train.backward_fp4`, line 623:

    gb, pgb = fit_bits(np.asarray(dz, dtype=np.int64).sum(axis=0), pdz)

So `db` is the **column sum of the unrounded dZ**: no payload, no scale, no draw. It is the only tensor in the backward
pass with no quantisation in it.

THE ONE THING THAT COULD BREAK THAT, AND THIS FILE MEASURES IT. `fit_bits` cuts a tensor to forty bits and RAISES ITS
POINT by the same count, rounding to nearest. So if a layer's column sum ever needed more than forty bits, the
reference's `db` would be a ROUNDED sum and the fabric's exact sum would differ. This script records the shift it took
for `db` and for the `dz` that produced it, and the bench fails loudly when either is not nought, because a fixture
that hides a shift would make the fabric look right and be wrong.

HOW THE TWO TENSORS ARE CAUGHT. `fit_bits` is wrapped, not reimplemented, and the calls are recorded in order. In the
backward loop a layer makes two fits in a row: the one-dimensional column sum (that is `db`), then the two-dimensional
`dz` itself. The writer pairs a one-dimensional record with the two-dimensional one that follows it and STOPS with an
error if the shapes do not line up, so a change in `fixp_train` fails the script instead of writing a wrong file.

THE DRAW IS SEEDED. The forward pass rounds payloads stochastically, so `dz` depends on the draw. A fixed seed makes this
file reproducible to the byte.
"""
import json
import os
import sys

import numpy as np

import block_gemm as BG
import fixp
import fixp_softmax as S
import fixp_train as F
import model3_board as M3
import mnist

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "rtl", "tb", "vec_db.txt")
BITS = 40          # the container the fabric uses, and the cut `fit_bits` applies


class Rec:
    """A deterministic stand-in for a numpy generator, so the forward pass draws the same payloads every run."""

    def __init__(self, seed):
        self.r = np.random.default_rng(seed)

    def integers(self, low, high, size, dtype=np.int64):
        return self.r.integers(low, high, size=size, dtype=dtype)


def main():
    M3.IMAGES = 128
    wc, ws, bb, pp = M3.load_store()
    X, y = mnist.get_x_y_test(mnist.DATA)
    X = np.asarray(X)[:128]
    y = np.asarray(y)[:128].astype(np.int64)
    p_in = F.input_point()
    x = F.input_int(X)
    store = [dict(wc=wc[i], ws=ws[i], b=bb[i], pb=pp[i]) for i in range(len(wc))]
    caches = F.forward_fp4(x, p_in, store, rot=True)

    calls = []
    real = F.fit_bits

    def recording(a, p, bits=BITS):
        arr = np.asarray(a, dtype=np.int64)
        out, p_out = real(a, p, bits)
        w = int(F.bit_length(arr).max()) if arr.size else 0
        calls.append(dict(a=arr.copy(), p=int(p), p_out=int(p_out), bits=int(bits),
                          w=w, s=int(p_out) - int(p), out=np.asarray(out, dtype=np.int64).copy()))
        return out, p_out

    F.fit_bits = recording
    try:
        F.backward_fp4(caches, store, y, Rec(20261208), rot=True)
    finally:
        F.fit_bits = real

    # pair each one-dimensional fit with the two-dimensional one that follows it
    layers = []
    i = 0
    while i < len(calls):
        c = calls[i]
        if c["a"].ndim == 1:
            if i + 1 >= len(calls) or calls[i + 1]["a"].ndim != 2:
                raise SystemExit("a one-dimensional fit at call %d is not followed by a two-dimensional one" % i)
            d = calls[i + 1]
            nclass = c["a"].shape[0]
            nimg = d["a"].shape[0]
            if d["a"].shape[1] < nclass:
                raise SystemExit("layer at call %d: dz has %d columns against %d classes"
                                 % (i, d["a"].shape[1], nclass))
            layers.append(dict(db=c["out"], db_in=c["a"], p_db=c["p"], s_db=c["s"], w_db=c["w"],
                               dz=d["a"][:, :nclass], p_dz=d["p"], s_dz=d["s"], w_dz=d["w"]))
            i += 2
        else:
            i += 1

    if not layers:
        raise SystemExit("no bias gradients were recorded")

    lines = ["%d" % len(layers)]
    for k, lay in enumerate(layers):
        nimg, nclass = lay["dz"].shape
        print("layer %d: %d images x %d classes, dz %d bits at point %d (shift %d),"
              " db %d bits at point %d (shift %d), widest |db| %d"
              % (k, nimg, nclass, lay["w_dz"], lay["p_dz"], lay["s_dz"],
                 lay["w_db"], lay["p_db"], lay["s_db"], int(np.abs(lay["db"]).max())))
        lines.append("%d %d %d %d %d %d" % (nclass, nimg, lay["p_dz"], lay["p_db"], lay["s_db"], lay["s_dz"]))
        lines.append(" ".join(str(int(v)) for v in lay["db"]))
        for r in range(nimg):
            lines.append(" ".join(str(int(v)) for v in lay["dz"][r]))

    open(OUT, "w").write("\n".join(lines) + "\n")
    print("DB_VECTORS %d layers, wrote %s" % (len(layers), OUT))
    shifted = [k for k, lay in enumerate(layers) if lay["s_db"] != 0 or lay["s_dz"] != 0]
    if shifted:
        print("WARNING: layers %s needed a shift, so their db is a ROUNDED sum: the fabric's exact sum will differ"
              % shifted)
    else:
        print("every layer's db and dz fitted in %d bits with no shift, so the exact column sum IS the reference" % BITS)
    return 0


if __name__ == "__main__":
    sys.exit(main())
