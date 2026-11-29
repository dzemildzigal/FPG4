"""The integer lane model must equal EXACT arithmetic on the decoded numbers.

WHY. `intmodel.py` is the reference for the RTL. A reference is only worth something if a different line of
reasoning agrees with it. The other line here is the repository's own float decode (`quant.py` tables and
`PAYLOAD_CODES`), evaluated with `fractions.Fraction`, which has no rounding at all. The integer model never
calls `quant.py` and `quant.py` never calls the integer model, so a wrong reading of the spec in one of them
shows up as a mismatch.

Run from python/:  uv run python tests/test_intmodel.py
"""
import math
import pathlib
import random
import sys
from fractions import Fraction

PY = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PY))

import intmodel as im
import quant as q

TABLES = {"UE6M2": q.e6m2, "UE5M3": q.e5m3}

checks = 0
fails = 0


def check(name, ok, detail=""):
    global checks, fails
    checks += 1
    if not ok:
        fails += 1
        print("FAIL", name, detail)


def decode_payload(code):
    """The repository's float value of a payload code, as an exact Fraction."""
    v = Fraction(float(q.PAYLOAD_CODES[code & 7]))
    return -v if (code >> 3) & 1 else v


def decode_scale(code, fmt):
    return Fraction(float(TABLES[fmt][code]))


def exact_block(a, w, sa, sw, fmt):
    """The exact real contribution of one block, from the float decode only."""
    s = decode_scale(sa, fmt) * decode_scale(sw, fmt)
    return s * sum(decode_payload(x) * decode_payload(y) for x, y in zip(a, w))


def rand_codes(rng):
    return [rng.randrange(16) for _ in range(16)]


def scale_with_exponent(rng, fmt, e):
    """A scale code with exponent field e, and any mantissa that does not make code 255."""
    M = im.FORMATS[fmt]["M"]
    while True:
        c = (e << M) | rng.randrange(1 << M)
        if c != 255:
            return c


def split_exponent(rng, fmt, y):
    """Two exponent fields that add to y. Returns None when y cannot be reached."""
    emax = (1 << im.FORMATS[fmt]["ebits"]) - 1
    lo, hi = max(0, y - emax), min(emax, y)
    if lo > hi:
        return None
    ea = rng.randint(lo, hi)
    return ea, y - ea


def test_tables():
    """Every scale code: N * 2^(e - bias - M) must equal quant.py's table value."""
    for fmt, table in TABLES.items():
        f = im.FORMATS[fmt]
        for code in range(255):
            e, n = im.scale_fields(code, fmt)
            check(f"{fmt} code {code} equals the table", float(n) * 2.0 ** (e - f["bias"] - f["M"]) == table[code])
    for code in range(16):
        check(f"payload {code}", Fraction(im.payload_int(code), 2) == decode_payload(code))


def test_exact_when_no_bit_is_lost(rng):
    """E >= 0 for every term and no saturation: the integer register equals the exact real sum."""
    for fmt in TABLES:
        p_exp = 40
        for rep in range(60):
            lane = im.Lane(fmt, p_exp)
            total = Fraction(0)
            for _ in range(49):
                y = p_exp + rng.randint(0, 20)
                ea, ew = split_exponent(rng, fmt, y)
                a, w = rand_codes(rng), rand_codes(rng)
                sa, sw = scale_with_exponent(rng, fmt, ea), scale_with_exponent(rng, fmt, ew)
                lane.push(a, w, sa, sw)
                total += exact_block(a, w, sa, sw, fmt)
            real = Fraction(lane.acc) * Fraction(2) ** (p_exp - im.offset(fmt))
            check(f"{fmt} exact reduction {rep}", real == total and not lane.ovf, f"{real} vs {total}")


def test_floor_when_bits_fall_off(rng):
    """E < 0: each term is floored at the point of the register, and E <= -21 adds zero (spec 5.4)."""
    for fmt in TABLES:
        p_exp = 50
        lsb = Fraction(2) ** (p_exp - im.offset(fmt))
        for rep in range(80):
            lane = im.Lane(fmt, p_exp)
            want = 0
            for _ in range(8):
                y = p_exp + rng.randint(-30, 6)
                ea, ew = split_exponent(rng, fmt, y)
                a, w = rand_codes(rng), rand_codes(rng)
                sa, sw = scale_with_exponent(rng, fmt, ea), scale_with_exponent(rng, fmt, ew)
                lane.push(a, w, sa, sw)
                exact = exact_block(a, w, sa, sw, fmt) / lsb
                want += 0 if y - p_exp <= -21 else math.floor(exact)
            check(f"{fmt} floor reduction {rep}", lane.acc == want and not lane.ovf, f"{lane.acc} vs {want}")


def test_saturation():
    """All products +36 per element, E = 27: the register fills after a few blocks and then holds the rail."""
    for fmt in TABLES:
        M = im.FORMATS[fmt]["M"]
        hi_code = lambda e: (e << M) | ((1 << M) - 1)
        p_exp = 24
        # The largest mantissa at the exponent that gives E = 27, split as evenly as the field allows.
        ea, ew = split_exponent(random.Random(1), fmt, p_exp + 27)
        sa, sw = hi_code(ea), hi_code(ew)
        for sign, rail in ((7, im.ACC_MAX), (15, im.ACC_MIN)):
            lane = im.Lane(fmt, p_exp)
            seen = None
            for i in range(49):
                acc, ovf = lane.push([7] * 16, [sign] * 16, sa, sw)
                if ovf and seen is None:
                    seen = i
            check(f"{fmt} rail {rail} reached", lane.acc == rail and lane.ovf, str(lane.acc))
            # The first overflowing block follows from the arithmetic alone: block i has taken (i + 1) equal adds.
            t, _ = im.term([7] * 16, [sign] * 16, sa, sw, fmt)
            add = abs(t << 27)
            want_first = (im.ACC_MAX // add) if sign == 7 else ((1 << 47) // add)
            check(f"{fmt} rail {rail} first hit is block {want_first}", seen == want_first, str(seen))
        # Recover: saturate high, then pull down with negative blocks. The flag stays up until a clear.
        lane = im.Lane(fmt, p_exp)
        for _ in range(12):
            lane.push([7] * 16, [7] * 16, sa, sw)
        for _ in range(3):
            lane.push([7] * 16, [15] * 16, sa, sw)
        check(f"{fmt} leaves the rail", lane.acc < im.ACC_MAX and lane.ovf)
        lane.clear()
        check(f"{fmt} clear", lane.acc == 0 and not lane.ovf)


def test_above_range():
    """E = 28 clamps the shift at 27 and raises the flag (spec 5.6 leaves it undefined, align_shift clamps)."""
    for fmt in TABLES:
        p_exp = 24
        ea, ew = split_exponent(random.Random(2), fmt, p_exp + 28)
        M = im.FORMATS[fmt]["M"]
        sa, sw = ea << M, ew << M
        lane = im.Lane(fmt, p_exp)
        acc, ovf = lane.push([2] * 16, [2] * 16, sa, sw)
        t, _ = im.term([2] * 16, [2] * 16, sa, sw, fmt)
        check(f"{fmt} E=28 clamps", ovf and acc == t << 27, f"{acc} {t << 27}")


if __name__ == "__main__":
    rng = random.Random(20261129)
    test_tables()
    test_exact_when_no_bit_is_lost(rng)
    test_floor_when_bits_fall_off(rng)
    test_saturation()
    test_above_range()
    print(f"INTMODEL: {checks} checks, {fails} failures")
    sys.exit(1 if fails else 0)
