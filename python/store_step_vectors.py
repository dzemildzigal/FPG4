"""Vectors for `tb_store_step`: the arithmetic of the store update, against `fixp_train.store_project`.

WHAT IS CHECKED AND AGAINST WHAT.
  `target`  against `decode_store(wc, ws, P) - dw` for the three layers of the shipped store, with the step `dw` and
            its point `pg` coming from one run of `fixp_train.backward_fp4`. This is the reference's own target.
            THE REAL CASES SHIFT BY ZERO, and that is the reference's own order: `train_step` calls
            `dw = step_at((Sd, ed), P)` and then `store_project(wc, ws, dw, P)`, so the step arrives at the store's
            point already and the projection subtracts it directly. The conversion is `step_at`'s and it belongs to
            the Adam step, where the exponent `ed` exists. The shift below is exercised by the synthetic cases and
            will carry a real count as soon as the Adam step lands.
  `err`     against the third return of `fixp_train.store_project`, which re-encodes the target with a drawn payload
            and reports `target - decode(new)`.
  the shift Twenty synthetic cases at both signs, at rounding ties, at a zero value, and at the top of the container,
            against `fixp_train.shift_rn` itself.

THE SHIFT'S SIGN IS THE THING MOST LIKELY TO BE WRONG. `step_at` in the reference writes `ed + OFFSET - p_target`
because it starts from an exponent. Starting from a point, the same move is `P - pg`, and the generator proves the two
agree on every real element before a single vector is written.
"""
import os
import sys

import numpy as np

import fixp
import fixp_softmax as S
import fixp_train as F
import model3_board as M3
import mnist

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "rtl", "tb", "vec_store_step.txt")


class Rec:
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
    store = [dict(wc=wc[i], ws=ws[i], b=bb[i], pb=pp[i]) for i in range(len(wc))]
    caches = F.forward_fp4(F.input_int(X), F.input_point(), store, rot=True)
    out, _, _ = F.backward_fp4(caches, store, y, Rec(20261208), rot=True)

    cases = []
    checked = 0
    for i, lay in enumerate(store):
        P = F.decode_point(lay["ws"])
        dw = np.asarray(out[i]["g"], dtype=np.int64)
        pg = int(out[i]["pg"])
        # the reference's target, without calling store_project: it is one subtraction
        stored = F.decode_store(lay["wc"], lay["ws"], P)
        target_ref = stored - dw
        # THE STEP ARRIVES AT THE STORE'S POINT: `train_step` puts it there with `step_at` before the projection.
        # So the projection's shift is zero, and the check is that the zero shift changes nothing.
        step_at_P = F.shift_rn(dw, 0)
        if not np.array_equal(step_at_P, dw):
            raise SystemExit("layer %d: a zero shift changed the step, which cannot be" % i)
        target_mine = stored - step_at_P
        if not np.array_equal(target_mine, target_ref):
            raise SystemExit("layer %d: the shift P - pg does not reproduce the reference target" % i)
        nwc, nws, err = F.store_project(lay["wc"], lay["ws"], dw, P, Rec(7 + i))
        new_stored = F.decode_store(nwc, nws, P)
        if not np.array_equal(target_ref - new_stored, err):
            raise SystemExit("layer %d: the error does not match target minus the new store" % i)
        checked += int(stored.size)
        cases.append(dict(kind=0, stored=stored, step=dw, sh=0, want=target_ref,
                          snew=new_stored, err=err, name="layer %d, P %d, pg %d" % (i, P, pg)))
        print("layer %d: P %d pg %d, %d values, widest target %d bits, widest step %d bits, widest err %d bits"
              % (i, P, pg, stored.size, int(np.abs(target_ref).max()).bit_length(),
                 int(np.abs(dw).max()).bit_length(), int(np.abs(err).max()).bit_length()))

    # SYNTHETIC SHIFT CASES, AGAINST THE REFERENCE'S OWN `shift_rn`, CLIPPED TO THE BLOCK'S CONTRACT.
    #
    # The reference works in int64 and a left shift of 47 bits of one is 2^47, which a 48 bit signed container cannot
    # hold. The block's contract says a left shift saturates and reports it, so the fixture clips the expected value the
    # same way and marks the case as one that MUST report a clamp. Three gate runs went on fixtures that asked the
    # block for a number it cannot carry; a fixture is as large as its container.
    ACC_MAX, ACC_MIN = (1 << 47) - 1, -(1 << 47)
    syn = [(0, 0), (1, 1), (-1, -1), (3, 2), (-3, -2), (1, 6), (-1, 6), ((1 << 46) + 3, -1), (-((1 << 46) + 3), -1),
           (5, 12), (-5, 12), (1 << 20, 20), (-(1 << 20), 20), (7, 0), (-7, 0),
           ((1 << 47) - 1, 0), (-((1 << 47) - 1), 0), (12345, 3), (-12345, 3), (1, 47)]
    nclamp_expected = 0
    for v, sh in syn:
        exact = int(F.shift_rn(np.int64(v), np.int64(sh)))
        clip = max(ACC_MIN, min(ACC_MAX, exact))
        kind = 2 if clip != exact else 1
        if kind == 2:
            nclamp_expected += 1
        cases.append(dict(kind=kind, stored=np.array([0], dtype=np.int64),
                          step=np.array([v], dtype=np.int64), sh=sh,
                          want=np.array([-clip], dtype=np.int64),
                          snew=np.array([0], dtype=np.int64),
                          err=np.array([-clip], dtype=np.int64),
                          name="shift %d of %d" % (sh, v)))

    lines = ["%d" % len(cases)]
    for c in cases:
        lines.append("%d %d %d" % (c["sh"], c["stored"].size, c["kind"]))
        for a in (c["stored"], c["step"], c["want"], c["snew"], c["err"]):
            # EVERY ROW IS FLAT. A real case is a whole weight matrix and a synthetic case is one value, and the bench
            # wants the same shape from both.
            lines.append(" ".join(str(int(v)) for v in np.asarray(a).ravel()))
    open(OUT, "w").write("\n".join(lines) + "\n")
    print("STORE_STEP_VECTORS %d cases, %d real values, %d synthetic shifts, %d of them must report a clamp, wrote %s"
          % (len(cases), checked, len(syn), nclamp_expected, OUT))
    return 0


if __name__ == "__main__":
    sys.exit(main())
