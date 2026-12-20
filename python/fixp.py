"""
fixp.py: the integer encoder. It takes the 48 bit accumulator of a block and it produces the 8 bit scale code
and the sixteen 4 bit payload codes. There is no float anywhere in it, and no division.

WHY THIS FILE EXISTS. `quant.py` encodes with float64: it divides by the scale, it compares against a float
table, and it takes an argmin. That is the right reference, and it is not something an FPGA does. This file is
the same decision taken in integers, so that the training loop can run with no float at all and so that the RTL
encoder has a reference that is not float.

THE ONE CONVERSION THAT IS ALREADY FIXED. An accumulator integer `v` at the point `P_EXP` of its layer stands
for the real number `v * 2^(P_EXP - OFFSET)`, with `OFFSET = 2 * (bias + M + 1)` (spec 5.3, and intmodel.py
proves it against exact fractions). Every threshold below is written in accumulator units, so the point never
enters the arithmetic.

THE SCALE, EXACTLY. A scale code `c` has exponent `e = c >> M` and significand `N = 2^M + (c & mask)`, so its
value is `N * 2^(e - bias - M)`. In accumulator units the same scale is

    S(c) = N << sh(c),     sh(c) = e + OFFSET - bias - M - P_EXP

and the encoder asks for the code whose `6 * S(c)` is closest to the block maximum `amax`, because the rule is
"scale the block so that its maximum is 6 payload units" (the `amax/6` rule of spec 4.4). So

    threshold(c) = 6 * N(c) * 2^sh(c)

and `nearest` compares `amax` against those thresholds. The boundary between two neighbouring codes is exactly
the threshold of the upper one, which is the midpoint rule of spec 4.4 step 2 written in integers. No float and
no division take part.

THE PAYLOAD, EXACTLY. With a scale code chosen, the ratio of one element to its scale is `r = |v| / S`. The
payload grid is the eight values {0, 1/2, 1, 3/2, 2, 3, 4, 6}, so the nearest grid point is the `h` in
{0, 1, 2, 3, 4, 6, 8, 12} that minimises `|2|v| - h * S|`. That is one multiply and one compare per grid point
on integers that already exist. A tie keeps the lower code, which is what `quant.payload_index` does. Spec 4.4
step 7 says the even code, and `tie_probe.py` found zero ties on real data, so the two agree where it matters.

THE SMALL-BLOCK FALLBACK. A code whose `sh` is negative has a scale below one accumulator unit, so its
threshold is a fraction. Those codes are only reachable when `amax` is under 128, which is one accumulator unit
of a layer whose point is far above the data. The main path handles `amax >= 128` with int64 arithmetic and
raises on overflow; the fallback handles the rest one element at a time with Python integers.
"""
import numpy as np

import intmodel as im

HALVES = (0, 1, 2, 3, 4, 6, 8, 12)             # the payload grid in halves, indexed by the low three code bits
GRID = np.array(HALVES, dtype=np.int64)
SMALL = 128                                     # below this a threshold may be fractional


def fields(fmt):
    """The four numbers that every formula below needs, from the format name alone."""
    f = im.FORMATS[fmt]
    return f["M"], f["bias"], im.offset(fmt)


def shift_of(code, fmt, p_exp):
    """sh(c): the exponent that turns the scale of code c into accumulator units. It can be negative."""
    M, bias, off = fields(fmt)
    code = np.asarray(code, dtype=np.int64)
    return (code >> M) + off - bias - M - p_exp


def scale_units(code, fmt, p_exp):
    """S(c) in accumulator units, as a Python int and an exponent: the value is N << sh, and it is only an
    integer when sh is not negative."""
    M, _, _ = fields(fmt)
    code = int(code)
    return (1 << M) + (code & ((1 << M) - 1)), int(shift_of(code, fmt, p_exp))


_THRESHOLD_CACHE = {}


def threshold_table(fmt, p_exp, target=6):
    """The 255 thresholds of the scale codes, in accumulator units, and the first code whose shift is not
    negative. The entries below that code are set to zero so the array stays sorted; the fallback covers them.
    """
    key = (fmt, int(p_exp), int(target))
    cached = _THRESHOLD_CACHE.get(key)
    if cached is not None:
        return cached
    M, bias, off = fields(fmt)
    c = np.arange(255, dtype=np.int64)
    N = (1 << M) + (c & ((1 << M) - 1))
    sh = (c >> M) + off - bias - M - int(p_exp)
    valid = sh >= 0
    if np.any(valid):
        first = int(np.argmax(valid))
    else:
        first = 255
    imax = np.iinfo(np.int64).max
    shc = np.clip(sh, 0, 62)
    fits = valid & (sh <= 62) & ((target * N) <= (imax >> shc))
    v = (target * N) << shc
    thr = np.where(fits, v, np.where(valid, imax, 0)).astype(np.int64)
    _THRESHOLD_CACHE[key] = (thr, first)
    return thr, first

def _nearest_index_pair(thr, amax):
    """The lower and upper candidate codes for each amax, over a sorted threshold array."""
    i = np.searchsorted(thr, amax, side="left")
    i = np.clip(i, 0, 254)
    below = np.clip(i - 1, 0, 254)
    return below, i


def scale_code(amax, fmt, p_exp, rule="nearest", target=6):
    """The scale code of every block from its largest accumulator magnitude, `amax`, which must be >= 0.

    rule "nearest" takes the closest threshold and gives a tie to the even code (spec 4.4 step 2).
    rule "up"      takes the smallest threshold at or above amax, which keeps amax / scale <= target (ADR-032).
    target        6 for the amax/6 rule, 4 for the amax/4 candidate of the four6 rule (spec 4.4 step 2).
    """
    amax = np.asarray(amax, dtype=np.int64)
    if np.any(amax < 0):
        raise ValueError("amax must be a magnitude and cannot be negative")
    if rule not in ("nearest", "up"):
        raise ValueError(f"rule must be nearest or up, got {rule!r}")
    thr, first = threshold_table(fmt, p_exp, target)

    if rule == "up":
        # 6 * S >= amax. Above the last threshold the code saturates at 254.
        code = np.searchsorted(thr, amax, side="left").astype(np.int64)
        code = np.clip(code, 0, 254)
    else:
        lo, hi = _nearest_index_pair(thr, amax)
        d_lo = np.abs(amax - thr[lo])
        d_hi = np.abs(amax - thr[hi])
        code = np.where(d_hi < d_lo, hi, lo)               # a tie keeps the lower code
        tie = (d_hi == d_lo) & (hi != lo)
        code = np.where(tie & (code % 2 == 1), code + 1, code)   # and the even code of the pair
        code = np.clip(code, 0, 254)

    small = amax < SMALL
    if np.any(small):
        code = code.copy()
        for k in zip(*np.nonzero(small)):
            k = k[0] if len(k) == 1 else k
            code[k] = _scale_code_small(int(amax[k]), fmt, p_exp, rule, target)
    return code


_SMALL_CACHE = {}


def _scale_code_small(amax, fmt, p_exp, rule, target):
    """The fallback for amax under 128, where a threshold can be a fraction. Exact Python integers only.

    A MEMORY, because this loop is two hundred and fifty five steps of Python and a block of zeros asks for the
    same answer millions of times. The keys are the whole argument list, so the answer cannot change: the cache
    only removes the work. It took the integer forward pass of ten thousand MNIST images from 858 seconds to
    under a minute.
    """
    key = (amax, fmt, p_exp, rule, target)
    got = _SMALL_CACHE.get(key)
    if got is not None:
        return got
    M, _, _ = fields(fmt)
    best, best_diff, best_den = 0, None, 1
    for c in range(255):
        N, sh = scale_units(c, fmt, p_exp)
        num, den = target * N, 1                       # threshold = num / den, exactly
        if sh >= 0:
            num <<= sh
        else:
            den <<= -sh
        if rule == "up":
            if num >= amax * den:
                _SMALL_CACHE[key] = c                  # the smallest threshold at or above amax
                return c
            continue
        diff = abs(amax * den - num)                   # |amax - num/den|, scaled by den
        # The candidates carry different denominators, so the comparison is cross multiplied. Comparing the
        # diffs alone put 22.5 and 24.0 at the same distance from 23 on 2026-11-29, and that was my bug.
        if best_diff is None or diff * best_den < best_diff * den:
            best, best_diff, best_den = c, diff, den
        elif diff * best_den == best_diff * den:
            if c % 2 == 0:                             # a tie takes the even code, spec 4.4 step 2
                best, best_diff, best_den = c, diff, den
    _SMALL_CACHE[key] = best
    return best


def _grid_times_scale(code, fmt, p_exp):
    """h * S for the eight grid points of one scale code, as (..., 16, 8), plus the shift d = max(0, -sh).

    The grid point h stands for h / 2 payload units, so 2|v| against h * S keeps everything integral.
    """
    M = fields(fmt)[0]
    sh = shift_of(code, fmt, p_exp)[..., None]
    d = np.maximum(0, -sh)
    N = ((1 << M) + (code & ((1 << M) - 1)))[..., None]
    return (GRID * (N << np.maximum(0, sh)))[..., None, :], d


def _payload_choice(v, code, fmt, p_exp):
    """The grid index of every element, the distance it moved, its clip flag and the sign.

    Returns (idx, err, clipped, neg, d). `err` is |2|v| - h * S| at the chosen grid point, in units of 2^-d of a
    doubled accumulator unit. `d` is not zero when the scale of the block sits below one accumulator unit, and
    then two blocks with different `d` cannot compare their errors before the shift is undone. The four6 rule
    does exactly that, by cross multiplying.
    """
    v = np.asarray(v, dtype=np.int64)
    code = np.asarray(code, dtype=np.int64)
    if v.shape[-1] != 16:
        raise ValueError(f"the last axis of v must be the block of 16, got {v.shape[-1]}")
    if code.shape != v.shape[:-1]:
        raise ValueError(f"one scale code per block: v is {v.shape}, code is {code.shape}")

    mag = np.abs(v)
    neg = v < 0
    top, d = _grid_times_scale(code, fmt, p_exp)
    if np.any((d > 0) & (mag >= SMALL)):
        raise ValueError("a large element met a scale below one accumulator unit: the main path cannot hold it")
    if np.any(d > 0):
        mag = mag << d
    twice = 2 * mag
    diff = np.abs(twice[..., None] - top)
    idx = np.argmin(diff, axis=-1)                       # a tie keeps the lower code
    err = np.take_along_axis(diff, idx[..., None], axis=-1)[..., 0]
    clipped = twice > top[..., 7]
    return idx, err, clipped, neg, d


def payload_codes(v, code, fmt, p_exp):
    """The payload codes of a block, from the integer values and the scale code.

    Returns (codes, clipped, err) where `err` is the per element distance in doubled units.
    """
    idx, err, clipped, neg, _ = _payload_choice(v, code, fmt, p_exp)
    codes = (np.where(neg, 8, 0) | idx).astype(np.uint8)
    return codes, clipped.astype(np.int64), err


def payload_codes_sr(v, code, fmt, p_exp, rng):
    """The payload codes under STOCHASTIC ROUNDING, in integers, spec 4.4 and ADR-034.

    The value sits between two grid points, `T_lo` and `T_hi`. The rule takes the upper one with probability
    t = (u - T_lo) / (T_hi - T_lo), where u = 2|v|. A 16 bit draw R decides it: up when

        R * (T_hi - T_lo) < (u - T_lo) * 2^16

    Both sides are integers, so the decision is exact for a given draw. The expectation is the value itself,
    which is the whole reason for the rule: a small update is not lost.

    The two edges are not random. Above the top grid point the code clips to 7, and below the first point it
    stays at 0, because there is no neighbour to move to.
    """
    idx, err, clipped, neg, d = _payload_choice(v, code, fmt, p_exp)
    top, d = _grid_times_scale(code, fmt, p_exp)

    mag = np.abs(v)
    if np.any(d > 0):
        mag = mag << d
    twice = 2 * mag

    # The largest grid point at or below u, which is the lower of the two neighbours.
    lo = (top <= twice[..., None]).sum(axis=-1) - 1
    lo = np.clip(lo, 0, 7)
    hi = np.clip(lo + 1, 0, 7)
    t_lo = np.take_along_axis(top, lo[..., None], axis=-1)[..., 0]
    t_hi = np.take_along_axis(top, hi[..., None], axis=-1)[..., 0]
    span = t_hi - t_lo
    if span.size and int(span.max()).bit_length() + 16 > 62:
        raise ValueError("the grid span of a block is too wide for an int64 stochastic draw")

    draw = rng.integers(0, 1 << 16, size=twice.shape, dtype=np.int64)
    up = (draw * span) < ((twice - t_lo) << 16)
    up &= span > 0                                        # at the top of the grid there is no neighbour
    idx = np.where(up, hi, lo)
    codes = (np.where(neg, 8, 0) | idx).astype(np.uint8)
    return codes, clipped.astype(np.int64), np.zeros(twice.shape, dtype=np.int64)


def encode(v, fmt, p_exp, rule="nearest", two=False):
    """The whole encoder of spec 4.4. From integer values to one scale code and sixteen payload codes.

    v    (..., 16) signed accumulator integers at the point p_exp
    rule "nearest" for the forward pass, "up" for the backward operands (ADR-032)
    two  False for the amax6 rule (L1b), True for the four6 rule (L1c)

    Returns (codes, scale_codes, counters).
    """
    v = np.asarray(v, dtype=np.int64)
    amax = np.abs(v).max(axis=-1)
    c6 = scale_code(amax, fmt, p_exp, rule, target=6)
    idx6, err6, clip6, neg, d6 = _payload_choice(v, c6, fmt, p_exp)
    sc, idx, clip = c6, idx6, clip6
    picked4 = np.zeros(amax.shape, dtype=bool)

    if two:
        c4 = scale_code(amax, fmt, p_exp, rule, target=4)
        idx4, err4, clip4, _, d4 = _payload_choice(v, c4, fmt, p_exp)
        # Spec 4.4 step 5: the smaller total error wins and a tie goes to the amax/6 candidate. The two totals
        # are cross multiplied by 2^d, because a candidate whose scale is below one accumulator unit carries a
        # finer error unit and would otherwise look worse than it is. My first version compared them raw and
        # threw away 21 blocks in 480.
        if int(max(d6.max(), d4.max())) > 24:
            raise ValueError("the error of a block needs a shift wider than this comparison can hold")
        e6 = err6.sum(axis=-1) << d4[..., 0]
        e4 = err4.sum(axis=-1) << d6[..., 0]
        use6 = e6 <= e4
        sc = np.where(use6, c6, c4)
        idx = np.where(use6[..., None], idx6, idx4)
        clip = np.where(use6[..., None], clip6, clip4)
        picked4 = ~use6

    codes = (np.where(neg, 8, 0) | idx).astype(np.uint8)
    counters = {
        "clip": int(clip.sum()),
        "four6": int(picked4.sum()),
        "saturated_scale": int((sc == 254).sum()),
    }
    return codes, sc, counters
