"""
payload_quant_vectors.py: the vectors for the quantizer of one element, rtl/payload_quant.sv.

Run from python/:  uv run python payload_quant_vectors.py
Output:            ../rtl/tb/vec_pquant_UE6M2.txt and ../rtl/tb/vec_pquant_UE5M3.txt

THE REFERENCE IS EXACT RATIONAL ARITHMETIC, not the RTL and not `fixp.py`. The rule of spec 4.4 step 7 is:

    the payload code is the grid point h/2, for h in {0,1,2,3,4,6,8,12}, nearest to |v| / S,
    with S the scale of the block in accumulator units and a tie going to the LOWER h.
    the clip flag is 1 when |v| > 6 S.

`S = N * 2^sh` with `sh = e + SH0 - P_EXP`, and `sh` can be negative, so S is a fraction. `Fraction` computes it
exactly, which makes this file independent of the fixed point trick inside the RTL. Where the two disagree, one
of them is wrong and the gate says so.

FIVE FIELDS, one line per value:

  v      the value at the point of its layer, 48 bit two's complement, 12 hex digits
  code   the scale code of its block, 2 hex digits
  p      the expected payload code, 1 hex digit, the sign in bit 3
  clip   1 when the magnitude is above 6 scale units
  nan    1 when the scale code is the NaN code
"""
import pathlib
import random
from fractions import Fraction

import intmodel as im

OUT = pathlib.Path(__file__).resolve().parent.parent / "rtl" / "tb"
POINT = {"UE6M2": 40, "UE5M3": 24}
SEED = 20261129
HALVES = (0, 1, 2, 3, 4, 6, 8, 12)


def scale_value(code, fmt, p_exp):
    """The scale of a code in accumulator units, exactly. It is a Fraction because sh can be negative."""
    M, bias, off = im.FORMATS[fmt]["M"], im.FORMATS[fmt]["bias"], im.offset(fmt)
    e = code >> M
    n = (1 << M) + (code & ((1 << M) - 1))
    sh = e + off - bias - M - p_exp
    return Fraction(n) * Fraction(2) ** sh


def expect(v, code, fmt, p_exp):
    """The exact payload code and clip flag of one value, by rational arithmetic."""
    if code == 0xFF:
        return 0, 0, 1
    s = scale_value(code, fmt, p_exp)
    a = abs(Fraction(int(v)))
    best_h, best_d = 0, None
    for h in HALVES:
        d = abs(a - Fraction(h, 2) * s)
        if best_d is None or d < best_d:
            best_h, best_d = h, d                      # a tie keeps the lower h, so `<` and not `<=`
    idx = HALVES.index(best_h)
    clip = 1 if a > 6 * s else 0
    return idx | (8 if v < 0 else 0), clip, 0


def expect_sr(v, code, fmt, p_exp, draw):
    """The payload code under STOCHASTIC ROUNDING, by exact rational arithmetic.

    The rule of spec 4.4 and ADR-034, written the way the fabric will do it and the way `fixp.payload_codes_sr`
    does it: the value `a` sits between two grid points, `lo` below and `hi` above, and it takes the upper one
    with probability (a - lo) / (hi - lo). A sixteen bit draw decides, exactly:

        draw * (hi - lo)  <  (a - lo) * 2^16      takes the upper code

    The reference is `Fraction`, so this file does not depend on the fixed point trick inside the RTL, and it does
    not depend on `fixp.py` either. Three of them agree or the gate says which line.
    """
    if code == 0xFF:
        return 0, 0, 1
    s = scale_value(code, fmt, p_exp)
    a = abs(Fraction(int(v)))
    gp = [Fraction(h, 2) * s for h in HALVES]
    lo = 0
    for i in range(len(gp)):
        if gp[i] <= a:
            lo = i
    hi = min(lo + 1, len(gp) - 1)
    span = gp[hi] - gp[lo]
    up = span > 0 and Fraction(draw) * span < (a - gp[lo]) * (1 << 16)
    idx = hi if up else lo
    clip = 1 if a > 6 * s else 0
    return idx | (8 if v < 0 else 0), clip, 0


def lines_for_sr(fmt, rng):
    """The same coverage as `lines_for`, plus a draw on every line. Five fields become six.

    The draws are chosen on purpose, not at random only: zero and 65535, the two ends; a draw exactly at the
    fraction, which is the boundary the rule turns on; and one either side of it. A random draw would pass a block
    that compares with `<=` instead of `<`, and that one character is the whole difference between an unbiased
    rounding and a rounding that always takes the upper code on an exact fraction.
    """
    p_exp = POINT[fmt]
    out = []

    def emit(v, code, draw):
        v = max(-(1 << 47), min((1 << 47) - 1, int(v)))
        p, clip, nan = expect_sr(v, code, fmt, p_exp, draw)
        out.append(f"{v & ((1 << 48) - 1):012x} {code:02x} {draw:04x} {p:01x} {clip} {nan}")

    codes = list(range(0, 255, 7))[:12]
    for code in codes:
        s = scale_value(code, fmt, p_exp)
        gp = [Fraction(h, 2) * s for h in HALVES]
        for i in range(len(gp) - 1):
            span = gp[i + 1] - gp[i]
            for num, den in ((0, 1), (1, 4), (1, 2), (3, 4), (1, 1)):
                m = gp[i] + span * Fraction(num, den)
                if m.denominator != 1:
                    continue
                frac = int(Fraction(num, den) * (1 << 16))
                for draw in (0, 1, 65535, max(0, frac - 1), frac, min(65535, frac + 1)):
                    emit(int(m), code, draw)
                    emit(-int(m), code, draw)

    # THE EXACT GRID POINT IS THE HARD CASE. There `lo` is that point and the remainder is zero, so every draw
    # must keep the lower code, except the draw zero, which takes the upper one under `draw * span < 0`... it does
    # not, because the remainder is zero and the test is false for every draw. Both must agree on that.
    for code in codes[:6]:
        s = scale_value(code, fmt, p_exp)
        for h in HALVES[1:]:
            m = Fraction(h, 2) * s
            if m.denominator == 1:
                for draw in (0, 32768, 65535):
                    emit(int(m), code, draw)

    for _ in range(2000):
        code = rng.randrange(0, 255)
        bits = rng.randrange(1, 48)
        v = rng.randrange(-(1 << bits), (1 << bits) + 1)
        emit(v, code, rng.randrange(0, 1 << 16))
    for v in (-(1 << 47), (1 << 47) - 1, 0, 1, -1):
        for code in (0, 1, 63, 127, 254, 0xFF):
            for draw in (0, 1, 32768, 65535):
                emit(v, code, draw)
    return out


def lines_for(fmt, rng):
    p_exp = POINT[fmt]
    M = im.FORMATS[fmt]["M"]
    emax = (1 << im.FORMATS[fmt]["ebits"]) - 1
    out = []

    def emit(v, code):
        v = max(-(1 << 47), min((1 << 47) - 1, int(v)))
        p, clip, nan = expect(v, code, fmt, p_exp)
        out.append(f"{v & ((1 << 48) - 1):012x} {code:02x} {p:01x} {clip} {nan}")

    # 1. every scale code against values that sit exactly on a grid point, and one unit either side of it.
    for code in range(0, 255, 7):
        s = scale_value(code, fmt, p_exp)
        for h in HALVES:
            if h == 0:
                continue
            centre = Fraction(h, 2) * s
            for delta in (-1, 0, 1):
                m = centre + delta
                if m.denominator == 1:
                    emit(int(m), code)
                    emit(-int(m), code)

    # 2. the exact midpoints between neighbouring grid points, one unit either side. These are the rounding
    #    decisions, and the tie must go to the lower code.
    for code in range(0, 255, 11):
        s = scale_value(code, fmt, p_exp)
        for i in range(len(HALVES) - 1):
            mid = (Fraction(HALVES[i], 2) + Fraction(HALVES[i + 1], 2)) / 2 * s
            for delta in (-1, 0, 1):
                m = mid + delta
                if m.denominator == 1:
                    emit(int(m), code)
                    emit(-int(m), code)

    # 3. the clip boundary, exactly on it and one unit above it.
    for code in range(0, 255, 5):
        s = scale_value(code, fmt, p_exp)
        top = 6 * s
        if top.denominator == 1:
            for delta in (-1, 0, 1):
                emit(int(top) + delta, code)
                emit(-(int(top) + delta), code)

    # 4. random values at random scales, and the two extremes of the accumulator.
    for _ in range(3000):
        code = rng.randrange(0, 255)
        bits = rng.randrange(1, 48)
        v = rng.randrange(-(1 << bits), (1 << bits) + 1)
        emit(v, code)
    for v in (-(1 << 47), (1 << 47) - 1, 0, 1, -1, 127, -127, 128, -128):
        for code in (0, 1, 63, 127, 254):
            emit(v, code)

    # 5. the NaN code.
    for v in (0, 1, -1, (1 << 40), -(1 << 40)):
        emit(v, 0xFF)
    return out


if __name__ == "__main__":
    rng = random.Random(SEED)
    for fmt in ("UE6M2", "UE5M3"):
        rows = lines_for(fmt, rng)
        path = OUT / f"vec_pquant_{fmt}.txt"
        path.write_text("\n".join(rows) + "\n")
        print(f"{fmt}: {len(rows)} values, point {POINT[fmt]} -> {path.name}")
        sr = lines_for_sr(fmt, rng)
        path_sr = OUT / f"vec_pquant_sr_{fmt}.txt"
        path_sr.write_text("\n".join(sr) + "\n")
        print(f"{fmt}: {len(sr)} stochastic values -> {path_sr.name}")
