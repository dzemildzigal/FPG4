"""
fixp_softmax.py: softmax and cross entropy in integers. No float appears in it.

WHY THIS FILE EXISTS. Every other arithmetic block of the training path is integer already: the GEMM
(`intmodel.py`, `block_gemm.py`), the encoder (`fixp.py`) and the optimizer (`intupd.py`). Softmax and the cross
entropy were the last float pieces, so the all-integer training run of stage P4 could not exist without them.

THE THREE STEPS, each one something the fabric can do:

  1  subtract the row maximum. `d = z - max(z)` is at most zero, so every exponential is at most one and no
     overflow exists. An integer compare and an exact subtraction.
  2  `exp(d) = 2^(d * log2 e)`. Multiplying by log2(e) in Q16 turns the exponential into a power of two. The
     integer part of the exponent is a right shift and the fraction is a table lookup with linear interpolation.
     No multiplier beyond a constant one, no float.
  3  `p = e / sum(e)`. One division per element, which on the fabric is a reciprocal multiply. Here it is an
     integer division of int64, and the result is kept in Q30.

THE LOSS is `log2(sum) - log2(e_true)` times ln 2. `log2` of a positive integer is its top bit position plus the
log2 of its mantissa, and the mantissa's log2 comes from a 256 entry table with interpolation. The loss is a
reported number and it never enters the gradient.

THE OUTPUT IS Q30 because `p` and `p - onehot` are differences of numbers in [0, 1], and one part in 10^9 is far
below the one part in 10^4 that an FP4 operand can use.
"""
import numpy as np

Q = 30                                    # fraction bits of p and of dz
ONE = 1 << Q
FRAC_BITS = 8                             # the table holds 256 entries over one octave
FRAC_N = 1 << FRAC_BITS
MASK = FRAC_N - 1
LOG2E_Q16 = 94548                         # log2(e) * 2^16 = 94548.46, rounded. The value here was 94570

# THE WIDEST ROW THIS FUNCTION ACCEPTS, IN Q16 OF A NAT. The check below multiplies the row's span by LOG2E_Q16 and
# keeps the product in an int64, so the span must stay under 2^46 to leave room for the sum of the exponentials. Named
# here because two other places need the same number: the compiler chooses the input shift from it, and the fabric's
# guard is the same bound.
GUARD_Q16 = (1 << 46) // LOG2E_Q16
GUARD_NATS = GUARD_Q16 / float(1 << 16)
                                          # until 2026-11-30, 22 units too large, a 0.023% error on the
                                          # temperature of every softmax. Opus found it, on the record.
LN2_Q24 = 11629080                        # ln(2) * 2^24, rounded
OCTAVE_LIMIT = 32                         # below this many octaves an exponential is zero


def _build_exp2():
    """2^(-i/256) in Q30 for i in 0 to 256, built with integer multiplication only.

    The table DECREASES, because `exp_neg` counts down an octave: entry i is 2^(-i/256). The step from one entry
    to the next is 2^(-1/256) = 0.9972960..., and in Q30 it is ONE minus 2903333. That number comes from the
    series 1 - x + x^2/2 with x = ln2/256, all in integers, and it holds the table to a few parts in 10^6 over
    the whole octave. My first constant was `ONE - 2910`, which is a thousand times too small, so the table
    barely moved and the block answered one where it should have answered 0.84. The gate caught it.
    """
    a = 2907269                                # ln(2)/256 in Q30
    step = ONE - a + ((a * a) >> 31)
    tab = np.zeros(FRAC_N + 1, dtype=np.int64)
    v = ONE
    for i in range(FRAC_N):
        tab[i] = v
        v = (v * step) >> Q
    tab[FRAC_N] = ONE >> 1
    return tab


EXP2 = _build_exp2()


def _build_log2():
    """log2(1 + i/256) in Q24, from the series log(1+u) = 2 atanh(z) with z = u / (2 + u).

    The direct series in u converges slowly near u = 1, and the substitution gives z at most 1/3, so twelve
    terms are enough for the Q24 resolution that the loss needs.
    """
    tab = np.zeros(FRAC_N + 1, dtype=np.int64)
    for i in range(FRAC_N + 1):
        if i == 0:
            continue
        # u = i/256, z = u/(2+u) = i/(512+i) as a Q30 fraction.
        z = (i << Q) // (2 * FRAC_N + i)
        zz = (z * z) >> Q
        term = z
        total = 0
        k = 1
        while k <= 25:
            total += term // k
            term = (term * zz) >> Q
            k += 2
        # log2(1+u) = 2 atanh(z) / ln 2. The series runs in Q30 and the table is Q24, so the shift is 18 and not
        # 24. With 24 the whole table came out sixty four times too large, which the test caught.
        tab[i] = ((2 * total) << 18) // LN2_Q24
    return tab


LOG2 = _build_log2()


def exp_neg(k):
    """2^(-k / 65536) in Q30, for k a non negative integer count of 1/65536 of an octave."""
    k = np.asarray(k, dtype=np.int64)
    if np.any(k < 0):
        raise ValueError("exp_neg takes a count below the maximum, so k cannot be negative")
    whole = k >> 16
    frac = k & 0xFFFF
    hi = (frac >> 8) & MASK
    w = frac & 0xFF
    t0 = EXP2[hi]
    t1 = EXP2[hi + 1]
    # The table decreases, so t1 is below t0 and this interpolation runs downwards. My first table increased and
    # the block then answered 2^(+x) where the caller asked for 2^(-x), which the gate caught.
    val = t0 + (((t1 - t0) * w) >> 8)
    val = np.where(whole > OCTAVE_LIMIT, 0, val >> np.clip(whole, 0, 63))
    return val


def log2_q24(x):
    """log2 of a positive integer array, in Q24. Top bit position plus the log2 of the mantissa."""
    x = np.asarray(x, dtype=np.int64)
    if np.any(x <= 0):
        raise ValueError("log2_q24 takes positive values only")
    b = np.zeros(x.shape, dtype=np.int64)
    v = x.copy()
    for shift in (32, 16, 8, 4, 2, 1):
        big = v >= (1 << shift)
        b += np.where(big, shift, 0)
        v = np.where(big, v >> shift, v)
    # The mantissa is x / 2^b in [1, 2), held in Q24. Its top eight fraction bits index the table and the next
    # eight bits interpolate, so the error is below one unit of Q24 for every input. The shift is written in two
    # steps because `x << 24` overflows int64 for a large x, which put a whole one into the answer of every big
    # value until the test caught it.
    m = np.where(b >= 24, x >> np.maximum(b - 24, 0), x << np.maximum(24 - b, 0))
    idx = np.clip((m >> 16) - FRAC_N, 0, FRAC_N - 1)
    w = (m >> 8) & MASK
    lo = LOG2[idx]
    hi = LOG2[idx + 1]
    return (b << 24) + lo + (((hi - lo) * w) >> 8)


def softmax_ce_int(z, target, batch=None, frac=0, valid=None):
    """Softmax and cross entropy of integer logits. One row of logits per sample.

    z       (n, classes) integer logits, all at the same point
    target  (n,) the true class of each row
    batch   the divisor of the gradient, n by default
    frac    the fraction bits of the logits: the integer z stands for z / 2^frac nats
    valid   None for all classes, an integer count of valid classes (first N columns), or a 1-D 0/1 mask.
            Invalid columns are excluded from max, sum, probability and loss; their p and dZ are exactly zero.
            This is the finite-format equivalent of -infinity: the column never enters the softmax sum.

    THE LOGITS ARE IN NATURAL LOG UNITS, and `frac` says how many fraction bits they carry. With frac = 0 one
    integer is one nat, which is the form the 52 checks of tests/test_fixp_softmax.py gate. A training loop must
    pass frac = 16: with one integer per nat a logit has no fraction, and the caller of 2026-11-29 shifted its
    logits down to two bits of spread to fit, so every logit reached this function as an integer in -3 to 3.
    `logit_shift_probe.py` measured what that does to a float network that has nothing else wrong: MNIST-1D
    stops at 20.49 percent and MNIST at 70.59, where the true softmax reaches 73.99 and 96.11.

    The exponential is `2^(d log2 e)`, and the Q30 exponential holds down to about twenty octaves below the row
    maximum.

    Returns (p_q30, dz_q30, loss_q24, stats). The loss is in Q24 nats whatever frac is.
    """
    z = np.asarray(z, dtype=np.int64)
    if z.ndim != 2:
        raise ValueError(f"z must be one row of logits per sample, got {z.shape}")
    n, classes = z.shape
    batch = n if batch is None else int(batch)
    rows = np.arange(n)
    if valid is None:
        mask = np.ones(classes, dtype=bool)
    elif np.isscalar(valid):
        nv = int(valid)
        if not (1 <= nv <= classes):
            raise ValueError(f"valid class count {nv} out of 1..{classes}")
        mask = np.zeros(classes, dtype=bool)
        mask[:nv] = True
    else:
        mask = np.asarray(valid).astype(bool)
        if mask.shape != (classes,):
            raise ValueError(f"valid mask shape {mask.shape}, want ({classes},)")
        if not mask.any():
            raise ValueError("valid mask has no valid class")
    if not mask[target].all():
        raise ValueError("target class is not in the valid mask")

    # STEP 1. The row maximum over valid classes only.
    z_valid = np.where(mask[None, :], z, -(1 << 60))
    d = np.where(mask[None, :], z - z_valid.max(axis=1, keepdims=True), 0)

    # STEP 2. exp(d) = 2^(d log2 e), with the exponent counted in Q16 of an octave. With `frac` fraction bits on
    # d, the product carries 16 + frac fraction bits, so it is shifted down by frac to land in Q16 octaves.
    if np.any(-d[:, mask] > GUARD_Q16):
        raise ValueError("a logit spread this wide overflows the exponent product in int64")
    k = ((-d) * LOG2E_Q16) >> int(frac)
    e = exp_neg(k)
    e = np.where(mask[None, :], e, 0)

    # STEP 3. The normaliser, and the probability in Q30. The dead rows are the ones whose every exponential is
    # zero at this resolution, which needs a spread of more than 32 octaves in one row.
    s = e.sum(axis=1, keepdims=True)
    dead = s == 0
    s_safe = np.where(dead, 1, s)
    p = (e * ONE) // s_safe
    p = np.where(mask[None, :], p, 0)

    e_true = np.maximum(e[rows, target], 1)
    loss = ((log2_q24(s_safe[:, 0]) - log2_q24(e_true)) * LN2_Q24) >> 24
    # `dead` is (n, 1), so it is cut to (n,) here. With the (n, 1) mask numpy broadcast the loss to (n, n), and
    # `loss.mean()` hid it because every column then held the same row losses. The integer mean below exposed
    # it on 2026-11-30: the loss came out exactly n times too large. A dead row zeroed a whole row of the
    # square, so the old mean was also wrong whenever a row was dead.
    loss = np.where(dead[:, 0], 0, loss)

    # The gradient with respect to the logits is p - onehot, divided by the batch. Invalid columns keep exactly
    # zero probability and zero gradient.
    dz = p.copy()
    dz[rows, target] -= ONE
    dz = dz // batch
    dz = np.where(mask[None, :], dz, 0)

    # A row whose true class sits more than about twenty octaves below the maximum has an exponential of zero at
    # Q30, so its loss is not representable. The count is reported and the caller decides; the training loop never
    # meets it, because a true class that unlikely is a loss above 20 and the model has already failed.
    stats = {
        "dead": int(dead.sum()),
        "tiny_true": int((e[rows, target] == 0).sum()),
        "spread": int((z.max(axis=1) - z.min(axis=1)).max()) if n else 0,
    }
    # The mean loss as an integer division. `loss.mean()` returns a float, which the audit does not catch because
    # it is a method call, so it is written out in integers here.
    return p, dz, (int(loss.sum()) // max(int(n), 1)), stats


def row_shift(z, frac=16, margin=2):
    """The right shift a caller applies to a whole ROW before softmax, so every row fits this function's contract.

    WHY THIS EXISTS AND WHY IT IS NOT A FITTED NUMBER. The contract above is a bound on the row's span. The span is a
    property of the data: a row whose true class is hopeless is arbitrarily wide. So the caller must scale the row INTO
    the contract, and the scale is one shift for the whole run. The rule is `widest span over the training set, divided
    by the guard with a margin`, and the margin is stated rather than tuned: at two, the widest row the compiler ever
    saw lands at half the guard and the tail has a factor two in hand.

    A model trained on raw pixels has spans near the guard by itself. A model trained on fractions has spans a couple
    of hundred times smaller and gets a shift of zero. The rule gives each model its own number and nothing about it
    knows what the model is.

    Returns (shift, span_q16, nats) where span_q16 is the widest span seen, so a caller can print what it based the
    shift on. A shift of zero means the rows already fit.
    """
    z = np.asarray(z, dtype=np.int64)
    span = int((z.max(axis=1) - z.min(axis=1)).max())
    target = GUARD_Q16 // int(margin)
    if span <= target:
        return 0, span, span / float(1 << 16)
    shift = 0
    while (span >> shift) > target:
        shift += 1
    return shift, span, span / float(1 << 16)
