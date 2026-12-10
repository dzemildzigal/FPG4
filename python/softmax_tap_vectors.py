"""Vectors for `tb_softmax_tap`: one row of the last layer, from Python's own sums to Python's own probabilities.

WHAT THIS PRODUCES, and why the numbers are the real ones. The tap takes the last layer's ten 48-bit sums off the
read out stream, applies the published Q16 shift, and hands the row to `softmax_row`. So the vector carries:

    the ten sums    the values `model3_board.reference` returns for the last layer, which the board matches
                    120,000 of 120,000 on
    the shift       the store header's `softmax.shift`, the number the compiler publishes, plus two other shifts
                    so the rounding and the saturation are exercised
    zq              `shift_rn(sum, shift)`, the tap's own output stage
    p, dz, loss     `softmax_ce_int(zq, y, frac=16)`, the reference the row unit is already gated against

The tap is therefore checked at the JOIN: the numbers on the fabric side of the boundary against the numbers Python
produces from the same sums. Nothing here is a re-derivation of the row unit's arithmetic.
"""
import json
import os
import sys

import numpy as np

import fixp
import fixp_softmax as S
import fixp_train as F
import model3_board as M3
import mnist

TAPS = 12          # real images
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "rtl", "tb", "softmax_tap_vectors.txt")


def main():
    M3.IMAGES = 64
    wc, ws, bb, pp = M3.load_store()
    logits, _ = M3.reference(wc, ws, bb, pp)
    _, y = mnist.get_x_y_test(mnist.DATA)
    y = np.asarray(y)[:logits.shape[0]].astype(np.int64)
    head = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "out", "store_mnist_s42.json")))
    shift = int(head["softmax"]["shift"])
    rows = []
    for i in range(TAPS):
        z = np.asarray(logits[i, :10], dtype=np.int64)
        rows.append((z, int(y[i]), shift))
    # TWO MORE SHIFTS, on the same reals, so the rounding and the saturation are exercised: a right shift that
    # rounds a half away from zero, and a shift of nought that must reproduce the sum unchanged.
    for i in range(4):
        z = np.asarray(logits[i, :10], dtype=np.int64)
        rows.append((z, int(y[i]), -4))
    for i in range(4):
        z = np.asarray(logits[i, :10], dtype=np.int64)
        rows.append((z, int(y[i]), 0))
    frac, batch_shift = 16, 0
    n_ok = 0
    with open(OUT, "w") as f:
        f.write("# softmax_tap vectors: sums, shift, then zq, p, dz, dead, tiny, loss. Made by softmax_tap_vectors.py\n")
        f.write(f"{len(rows)}\n")
        for z, tgt, sh in rows:
            zq = np.asarray(F.shift_rn(z, sh), dtype=np.int64)
            p, dz, loss, st = S.softmax_ce_int(zq[None, :], np.asarray([tgt]), frac=frac)
            f.write(f"{sh} {frac} {batch_shift} {tgt}\n")
            f.write(" ".join(str(int(v)) for v in z) + "\n")
            f.write(" ".join(str(int(v)) for v in np.atleast_2d(zq)[0]) + "\n")
            f.write(" ".join(str(int(v)) for v in p[0]) + "\n")
            f.write(" ".join(str(int(v)) for v in dz[0]) + "\n")
            f.write(f"{int(st['dead'])} {int(st['tiny_true'])} {int(loss)}\n")
            n_ok += 1
    print(f"SOFTMAX_TAP_VECTORS {n_ok} rows, shift {shift} for the real images, wrote {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
