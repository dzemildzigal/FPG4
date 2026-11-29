"""
test_fixp.py: the gate for fixp.py, the integer encoder.

WHAT IT CHECKS. The integer encoder must make the same decisions as the float encoder of `quant.py`, on values
that the accumulator can hold. The comparison is exact, code against code, and every mismatch is counted and
classified. A mismatch on an exact tie is reported separately, because on a tie the two files use different
rules: `quant.py` keeps the lower code of the pair (numpy argmin) and spec 4.4 step 7 takes the even code.

WHY THIS IS THE RIGHT GATE. `quant.py` is the float path that every stored run used. If the integer encoder
reproduces its scale code and its payload code on real magnitudes, then the fixed point training run of stage
P4 rounds the same way, and the only remaining difference is the GEMM arithmetic, which block_gemm and
intmodel already pin down.

Run from python/:  uv run python tests/test_fixp.py
"""
import pathlib
import random
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import fixp
import intmodel as im
import quant

FAILS = 0
CHECKS = 0


def chk(name, got, want):
    global FAILS, CHECKS
    CHECKS += 1
    if got != want:
        FAILS += 1
        if FAILS <= 12:
            print(f"FAIL {name}: got {got} want {want}")


TABLES = {"UE6M2": quant.e6m2, "UE5M3": quant.e5m3}


def blocks(fmt, p_exp, rows, nblk, rng, top_bits=14):
    """Integer blocks at a point, with magnitudes that look like an accumulator: some spread of sizes."""
    vals = []
    for _ in range(rows * nblk):
        scale = 1 << rng.randrange(0, top_bits)
        blk = [rng.randrange(-scale, scale + 1) for _ in range(16)]
        vals.append(blk)
    return np.array(vals, dtype=np.int64).reshape(rows, nblk, 16)


def to_float(v, fmt, p_exp):
    """The real numbers those integers stand for. Exact, because the unit is a power of two."""
    return v.astype(np.float64) * 2.0 ** (p_exp - im.offset(fmt))


def compare(fmt, p_exp, rule, rounding, rows=60, nblk=8, seed=1, top_bits=14):
    """One round of the integer encoder against the float encoder, code by code."""
    rng = random.Random(seed)
    v = blocks(fmt, p_exp, rows, nblk, rng, top_bits)
    B = to_float(v, fmt, p_exp)
    _, sc_flt, idx_flt, scales, _ = quant.quantize_blocks(B, TABLES[fmt], "L1b", rounding)
    codes, sc_int, cnt = fixp.encode_amax6(v, fmt, p_exp, rule)

    sc_bad = int((sc_flt.astype(np.int64) != sc_int).sum())

    # A payload mismatch must be an exact tie, or the float division landing inside one rounding step of a
    # midpoint. On a tie the two files use different rules on purpose: quant.py keeps the lower code, spec 4.4
    # step 7 takes the even code. Anything else is a real disagreement and it fails.
    r = np.abs(B) / scales[:, :, 0, None]
    bad = np.argwhere((codes & 7).astype(np.int64) != idx_flt)
    tie_like = 0
    real = 0
    for k in bad:
        k = tuple(int(x) for x in k)
        d = np.sort(np.abs(r[k] - quant.PAYLOAD_CODES))[:2]
        if abs(d[0] - d[1]) <= 1e-12 * max(d[1], 1e-300):
            tie_like += 1
        else:
            real += 1
    chk(f"{fmt} {rule} {rounding} scale codes, top {top_bits} bits", sc_bad, 0)
    chk(f"{fmt} {rule} {rounding} payload codes that are not ties, top {top_bits} bits", real, 0)
    return sc_bad, len(bad), tie_like


def test_against_quant():
    for fmt, p_exp in (("UE6M2", 40), ("UE5M3", 24)):
        for rounding in ("nearest", "up"):
            for top_bits in (8, 14, 20):
                compare(fmt, p_exp, "nearest" if rounding == "nearest" else "up", rounding, top_bits=top_bits)


def test_small_blocks():
    """The fallback path: blocks whose largest element is under 128, where a threshold can be a fraction."""
    for fmt, p_exp in (("UE6M2", 40), ("UE5M3", 24)):
        for rounding in ("nearest", "up"):
            compare(fmt, p_exp, "nearest" if rounding == "nearest" else "up", rounding,
                    rows=40, nblk=6, seed=7, top_bits=7)


def test_zero_block():
    """A block of zeros must take scale code 0 and payload index 0, which is what the spec says."""
    for fmt, p_exp in (("UE6M2", 40), ("UE5M3", 24)):
        v = np.zeros((2, 3, 16), dtype=np.int64)
        codes, sc, cnt = fixp.encode_amax6(v, fmt, p_exp, "nearest")
        chk(f"{fmt} zero block scale", int(sc.max()), 0)
        chk(f"{fmt} zero block payloads", int(np.abs(codes).max()), 0)


def test_scale_code_monotone():
    """A larger amax must never take a lower scale code. That is the property the search relies on."""
    for fmt, p_exp in (("UE6M2", 40), ("UE5M3", 24)):
        a = np.arange(0, 1 << 24, 97, dtype=np.int64)
        sc = fixp.scale_code(a, fmt, p_exp, "nearest")
        chk(f"{fmt} nearest is monotone", bool(np.all(np.diff(sc) >= 0)), True)
        sc = fixp.scale_code(a, fmt, p_exp, "up")
        chk(f"{fmt} up is monotone", bool(np.all(np.diff(sc) >= 0)), True)


def test_up_never_clips():
    """The `up` rule exists so that amax / scale <= 6 for every block inside the scale range. Check it."""
    for fmt, p_exp in (("UE6M2", 40), ("UE5M3", 24)):
        rng = random.Random(3)
        v = blocks(fmt, p_exp, 80, 6, rng, 14)
        codes, sc, cnt = fixp.encode_amax6(v, fmt, p_exp, "up")
        chk(f"{fmt} up rule clips nothing inside the range", cnt["clip"] - 0, 0)


def test_tie_rule():
    """A value exactly between two grid points must take the even payload code."""
    fmt, p_exp = "UE6M2", 40
    # Scale code 68: e = 17, N = 4, sh = 17 + 68 - 31 - 2 - 40 = 12, so S = 4 << 12 = 16384.
    # The grid point 1.5 is 1.5 * S = 24576 and 2.0 is 32768, so the middle is 28672.
    sc = 68
    v = np.full((1, 16), 28672, dtype=np.int64)
    codes, _, cnt = fixp.payload_codes(v, np.array([sc]), fmt, p_exp)
    chk("tie takes an even code", int(codes[0, 0]) % 2, 0)
    chk("tie is counted", int(cnt.sum()), 16)


if __name__ == "__main__":
    test_against_quant()
    test_small_blocks()
    test_zero_block()
    test_scale_code_monotone()
    test_up_never_clips()
    test_tie_rule()
    if FAILS == 0:
        print(f"FIXP: {CHECKS} checks, 0 failures")
    else:
        print(f"FIXP: {CHECKS} checks, {FAILS} failures")
        sys.exit(1)
