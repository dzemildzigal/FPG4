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
on integers that already exist. On a tie the rule of spec 4.4 step 7 takes the even payload code.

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


def threshold_table(fmt, p_exp):
    """The 255 thresholds of the scale codes, in accumulator units, and the first code whose shift is not
    negative. The entries below that code are set to zero so the array stays sorted; the fallback covers them.
    """
    M, bias, off = fields(fmt)
    thr = np.zeros(255, dtype=np.int64)
    first = 255
    for c in range(255):
        N, sh = scale_units(c, fmt, p_exp)
        if sh < 0:
            continue
        if first == 255:
            first = c
        if sh > 62:
            thr[c] = np.iinfo(np.int64).max
            continue
        v = 6 * N << sh
        thr[c] = np.iinfo(np.int64).max if v > np.iinfo(np.int64).max else v
    return thr, first


def _nearest_index_pair(thr, amax):
    """The lower and upper candidate codes for each amax, over a sorted threshold array."""
    i = np.searchsorted(thr, amax, side="left")
    i = np.clip(i, 0, 254)
    below = np.clip(i - 1, 0, 254)
    return below, i


def scale_code(amax, fmt, p_exp, rule="nearest"):
    """The scale code of every block from its largest accumulator magnitude, `amax`, which must be >= 0.

    rule "nearest" takes the closest threshold and gives a tie to the even code (spec 4.4 step 2).
    rule "up"      takes the smallest threshold at or above amax, which keeps amax / scale <= 6 (ADR-032).
    """
    amax = np.asarray(amax, dtype=np.int64)
    if np.any(amax < 0):
        raise ValueError("amax must be a magnitude and cannot be negative")
    if rule not in ("nearest", "up"):
        raise ValueError(f"rule must be nearest or up, got {rule!r}")
    thr, first = threshold_table(fmt, p_exp)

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
            code[k] = _scale_code_small(int(amax[k]), fmt, p_exp, rule)
    return code


def _scale_code_small(amax, fmt, p_exp, rule):
    """The fallback for amax under 128, where a threshold can be a fraction. Exact Python integers only."""
    M, _, _ = fields(fmt)
    best, best_diff, best_den = 0, None, 1
    for c in range(255):
        N, sh = scale_units(c, fmt, p_exp)
        num, den = 6 * N, 1                            # threshold = num / den, exactly
        if sh >= 0:
            num <<= sh
        else:
            den <<= -sh
        if rule == "up":
            if num >= amax * den:
                return c                               # the smallest threshold at or above amax
            continue
        diff = abs(amax * den - num)                   # |amax - num/den|, scaled by den
        # The candidates carry different denominators, so the comparison is cross multiplied. Comparing the
        # diffs alone put 22.5 and 24.0 at the same distance from 23 on 2026-11-29, and that was my bug.
        if best_diff is None or diff * best_den < best_diff * den:
            best, best_diff, best_den = c, diff, den
        elif diff * best_den == best_diff * den:
            if c % 2 == 0:                             # a tie takes the even code, spec 4.4 step 2
                best, best_diff, best_den = c, diff, den
    return best


def payload_codes(v, code, fmt, p_exp):
    """The payload codes of a block from its integer values and its scale code.

    v      (..., 16) signed accumulator integers of the block, at the point p_exp
    code   (...) the scale code of that block

    Returns (codes, clipped, ties). `codes` is uint8, the sign in bit 3 and the magnitude index in bits 2..0.
    `clipped` counts the elements whose magnitude is above 6 scale units, which saturates them at the top code.
    `ties` counts the elements that sat on a midpoint of the grid, so their code came from the tie rule.

    THE COMPARISON, exactly. The scale in accumulator units is S = N << sh. The ratio is r = |v| / S and the
    grid point is h / 2, so the nearest grid point minimises |2|v| - h * S|. When sh is negative, S is a
    fraction, and the same minimisation over the integers is |2(|v| << d) - h * N| with d = -sh.
    """
    v = np.asarray(v, dtype=np.int64)
    code = np.asarray(code, dtype=np.int64)
    if v.shape[-1] != 16:
        raise ValueError(f"the last axis of v must be the block of 16, got {v.shape[-1]}")
    if code.shape != v.shape[:-1]:
        raise ValueError(f"one scale code per block: v is {v.shape}, code is {code.shape}")

    mag = np.abs(v)
    neg = v < 0

    sh = shift_of(code, fmt, p_exp)[..., None]           # (..., 1), one shift per block
    d = np.maximum(0, -sh)
    s_up = np.maximum(0, sh)
    if np.any((d > 0) & (mag >= SMALL)):
        raise ValueError("a large element met a scale below one accumulator unit: the main path cannot hold it")
    if np.any(d > 0):
        mag = mag << d

    M, _, _ = fields(fmt)
    N = ((1 << M) + (code & ((1 << M) - 1)))[..., None]
    top = (GRID * (N << s_up))[..., None, :]             # the eight h * S, at the common scale 2^d
    diff = np.abs(2 * mag[..., None] - top)              # (..., 16, 8)
    idx = np.argmin(diff, axis=-1)                       # a tie keeps the lower index here

    # Spec 4.4 step 7: a tie goes to the even payload code. A tie means the next or the previous grid point is
    # exactly as far away, so one of the two neighbours of the choice costs the same.
    here = np.take_along_axis(diff, idx[..., None], axis=-1)[..., 0]
    hi = np.clip(idx + 1, 0, 7)
    lo = np.clip(idx - 1, 0, 7)
    tie = (np.take_along_axis(diff, hi[..., None], axis=-1)[..., 0] == here) & (hi != idx)
    tie |= (np.take_along_axis(diff, lo[..., None], axis=-1)[..., 0] == here) & (lo != idx)
    idx = np.where(tie & (idx % 2 == 1), idx + 1, idx)

    clipped = (2 * mag) > top[..., 7]
    codes = (np.where(neg, 8, 0) | idx).astype(np.uint8)
    return codes, clipped.astype(np.int64), tie.astype(np.int64)


def encode_amax6(v, fmt, p_exp, rule="nearest"):
    """The `amax/6` rule of spec 4.4, whole: one scale code and sixteen payload codes per block.

    v is (..., 16) signed accumulator integers. Returns (codes, scale_codes, counters) where counters holds the
    number of clipped elements and the number of tie decisions, which the training loop reports.
    """
    v = np.asarray(v, dtype=np.int64)
    amax = np.abs(v).max(axis=-1)
    sc = scale_code(amax, fmt, p_exp, rule)
    codes, clipped, ties = payload_codes(v, sc, fmt, p_exp)
    counters = {"clip": int(clipped.sum()), "tie": int(ties.sum()), "saturated_scale": int((sc == 254).sum())}
    return codes, sc, counters
