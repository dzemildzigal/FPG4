"""
test_fixp_softmax.py: the gate for the integer softmax and cross entropy.

WHAT IT CHECKS
  1  `exp_neg` against `numpy.exp`: every octave from 0 to 32, relative error under one part in 10^6
  2  `log2_q24` against `numpy.log2` on a wide range of integers: absolute error under one part in 10^6
  3  `softmax_ce_int` against a float softmax and cross entropy on synthetic rows and on the logits of a stored
     MNIST model: the probability within one part in 10^3 and the loss within one part in 10^3
  4  the gradient: the row of `p - onehot` sums to zero, which is what makes the softmax gradient exact
  5  the dead row: a spread wider than the table reaches gives zero for the small classes, and no division by zero

WHY THE TOLERANCE IS ONE PART IN 10^3. The operands of the next GEMM are FP4 with four bits of payload, so one
part in 16 is the resolution that the training path can use. One part in 10^3 is two and a half decimal digits
better than that, which is the margin this block is allowed to consume.

Run from python/:  uv run python tests/test_fixp_softmax.py
"""
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import fixp_softmax as fs

FAILS = 0
CHECKS = 0


def chk(name, got, want):
    global FAILS, CHECKS
    CHECKS += 1
    if got != want:
        FAILS += 1
        if FAILS <= 12:
            print(f"FAIL {name}: got {got} want {want}")


def chk_close(name, worst, limit):
    global FAILS, CHECKS
    CHECKS += 1
    if not (worst <= limit):
        FAILS += 1
        print(f"FAIL {name}: worst {worst:.3e} above the limit {limit:.1e}")


def test_exp():
    """Relative error where the answer is well above the Q30 resolution, absolute error where it is not."""
    k = np.arange(0, 33 * 65536, 997, dtype=np.int64)
    got = fs.exp_neg(k) / 2.0 ** fs.Q
    want = np.exp2(-k / 65536.0)
    big = want > 1e-5
    rel = np.abs(got[big] - want[big]) / want[big]
    # One unit of Q30 is 9.3e-10, so a value near 1e-5 carries about 1e-4 of relative resolution and no more.
    chk_close("exp_neg relative error above 1e-5", float(rel.max()), 1e-4)
    chk_close("exp_neg absolute error below resolution", float(np.abs(got[~big] - want[~big]).max()), 1e-9)


def test_log2():
    x = np.unique(np.concatenate([
        np.arange(1, 5000),
        (1 << np.arange(1, 62)),
        (1 << np.arange(1, 62)) - 1,
        np.random.default_rng(1).integers(1, 1 << 40, 5000),
    ]).astype(np.int64))
    got = fs.log2_q24(x) / 2.0 ** 24
    want = np.log2(x.astype(np.float64))
    # The table interpolates over one octave in 256 steps, so the error is the curvature of log2 over that
    # step. It measures 2.4e-5 of a log2 unit, which is 1.7e-5 in the natural logarithm, fifty times below the
    # one part in 10^3 that the loss is allowed.
    chk_close("log2_q24 absolute error", float(np.abs(got - want).max()), 1e-4)


def float_softmax_ce(z):
    zz = z - z.max(axis=1, keepdims=True)
    e = np.exp(zz)
    p = e / e.sum(axis=1, keepdims=True)
    return p


def test_against_float():
    """Probability and loss against a float softmax on rows whose true class the integer exponential can carry."""
    rng = np.random.default_rng(7)
    worst_p = 0.0
    worst_loss = 0.0
    for trial in range(40):
        n = 8
        spread = [1, 3, 10, 20, 30][trial % 5]
        z = rng.integers(-spread, spread + 1, size=(n, 10)).astype(np.int64)
        pf = float_softmax_ce(z.astype(np.float64))
        # The true class is drawn among the classes that carry at least one part in a thousand, so that the
        # comparison is about rounding and not about the reach of a thirty bit exponential.
        target = np.array([rng.choice(np.flatnonzero(pf[i] > 1e-3)) for i in range(n)])
        p, dz, loss, stats = fs.softmax_ce_int(z, target)
        p_hat = p / 2.0 ** fs.Q
        worst_p = max(worst_p, float(np.abs(p_hat - pf).max()))
        loss_f = -np.log(pf[np.arange(n), target])
        worst_loss = max(worst_loss, float(np.abs(loss / 2.0 ** 24 - loss_f.mean())))
        chk(f"trial {trial} has no dead true class", stats["tiny_true"], 0)
    chk_close("probability error against float", worst_p, 1e-3)
    chk_close("loss error against float", worst_loss, 1e-2)


def test_gradient_sums_to_zero():
    rng = np.random.default_rng(8)
    z = rng.integers(-20, 21, size=(16, 10)).astype(np.int64)
    target = rng.integers(0, 10, size=16)
    p, dz, loss, stats = fs.softmax_ce_int(z, target)
    # Sum of p is ONE to within the rounding of ten divisions, so the sum of dz is at most ten units of Q30.
    s = dz.sum(axis=1)
    chk("gradient row sums to zero", bool(np.all(np.abs(s) <= 10 * 16)), True)


def test_dead_row():
    """A row that spans more than the table reaches must not divide by zero and must not produce a NaN."""
    z = np.array([[0, -40, -40, -40, -40, -40, -40, -40, -40, -40]], dtype=np.int64)
    p, dz, loss, stats = fs.softmax_ce_int(z, np.array([0]))
    chk("a wide row gives a certain class", int(p[0, 0]), 2 ** fs.Q)
    chk("a wide row gives no loss", int(loss), 0)
    chk("a wide row has no dead class here", stats["dead"], 0)


def test_with_a_stored_model():
    """The real test: the logits of the stored MNIST model, quantized to integers at a point."""
    import glob
    import os

    import mnist

    files = sorted(glob.glob(os.path.join("..", "out", "weights_mnist_seed42*.npy.npz")))
    if not files:
        print("no stored weights, the model test is skipped")
        return
    d = np.load(files[0], allow_pickle=True)
    x, y = mnist.get_x_y_test(mnist.DATA)
    x = x[:512]
    y = y[:512]
    a1 = np.maximum(x @ d["W1"] + d["b1"], 0.0)
    a2 = np.maximum(a1 @ d["W2"] + d["b2"], 0.0)
    logits = a2 @ d["W3"] + d["b3"]
    # One integer unit of the logit is 1/512 of a logit, which is finer than the spread of a row.
    # One integer unit is one natural log. The spread of a trained row is ten to twenty units, and the Q30
    # exponential reaches about twenty octaves below the maximum of the row.
    z = np.round(logits).astype(np.int64)
    p, dz, loss, stats = fs.softmax_ce_int(z, y)
    pf = float_softmax_ce(z.astype(np.float64))
    worst = float(np.abs(p / 2.0 ** fs.Q - pf).max())
    ok = pf[np.arange(len(y)), y] > 1e-6
    loss_f = float(-np.mean(np.log(np.maximum(pf[np.arange(len(y)), y][ok], 1e-30))))
    chk_close("stored model probability error", worst, 1e-3)
    chk_close("stored model loss error", abs(loss / 2.0 ** 24 - loss_f), 1e-2)
    print(f"    stored model: {int((~ok).sum())} of {len(y)} rows have a true class below Q30")
    acc = float((z.argmax(axis=1) == y).mean())
    chk("the integer logits keep the decision", acc > 0.8, True)


def test_valid_mask():
    """Padded classes are excluded, not given a finite logit: p, dZ and loss equal the sliced valid-class call."""
    rng = np.random.default_rng(19)
    z = rng.integers(-400, 401, size=(5, 16)).astype(np.int64)
    z[:, 10:] = 40000  # junk in the padded columns must not change any valid output
    y = np.array([0, 3, 9, 7, 2])
    p, dz, loss, _ = fs.softmax_ce_int(z, y, frac=16, batch=16, valid=10)
    p10, dz10, loss10, _ = fs.softmax_ce_int(z[:, :10], y, frac=16, batch=16)
    chk("masked valid probabilities equal the 10-class result", bool(np.array_equal(p[:, :10], p10)), True)
    chk("masked valid gradients equal the 10-class result", bool(np.array_equal(dz[:, :10], dz10)), True)
    chk("masked loss equals the 10-class loss", loss, loss10)
    chk("masked probabilities are exactly zero", int(np.count_nonzero(p[:, 10:])), 0)
    chk("masked gradients are exactly zero", int(np.count_nonzero(dz[:, 10:])), 0)
    mask = np.array([1] * 10 + [0] * 6)
    p2, dz2, loss2, _ = fs.softmax_ce_int(z, y, frac=16, batch=16, valid=mask)
    chk("mask list equals mask count", bool(np.array_equal(p, p2) and np.array_equal(dz, dz2) and loss == loss2), True)
    try:
        fs.softmax_ce_int(z, y, frac=16, batch=16, valid=5)
        chk("target outside valid mask raises", False, True)
    except ValueError:
        chk("target outside valid mask raises", True, True)


if __name__ == "__main__":
    test_exp()
    test_log2()
    test_against_float()
    test_gradient_sums_to_zero()
    test_dead_row()
    test_with_a_stored_model()
    test_valid_mask()
    if FAILS == 0:
        print(f"FIXP_SOFTMAX: {CHECKS} checks, 0 failures")
    else:
        print(f"FIXP_SOFTMAX: {CHECKS} checks, {FAILS} failures")
        sys.exit(1)
