"""
test_fixp.py: the gate for fixp.py, the integer encoder.

WHAT IT CHECKS, one section per rule of spec 4.4
  1  the scale code, `nearest` and `up`, against `quant.encode_scale`, code for code
  2  the payload codes of the amax/6 rule against `quant.payload_index`, code for code
  3  the four6 rule against `quant.quantize_blocks(..., "L1c")`, scale code and payload code for code
  4  stochastic rounding: the choice is always one of the two neighbours, the draw is unbiased, and the two
     edges are deterministic
  5  the fallback for tiny blocks, the zero block, and monotonicity of the scale code

WHY THE GATE IS `quant.py`. That file is the float encoder that every stored run used. If the integer encoder
reproduces its decisions code for code, then the fixed point training loop rounds the same way and the only
remaining difference is the GEMM arithmetic, which `intmodel.py` and `block_gemm.py` already pin down.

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
    """Integer blocks at a point: sizes spread over a few octaves, which is what an accumulator sees."""
    vals = []
    for _ in range(rows * nblk):
        span = 1 << rng.randrange(0, top_bits)
        vals.append([rng.randrange(-span, span + 1) for _ in range(16)])
    return np.array(vals, dtype=np.int64).reshape(rows, nblk, 16)


def to_float(v, fmt, p_exp):
    """The real numbers those integers stand for. Exact, because the unit is a power of two."""
    return v.astype(np.float64) * 2.0 ** (p_exp - im.offset(fmt))


def compare(fmt, p_exp, rounding, two, rows=60, nblk=8, seed=1, top_bits=14):
    """One round of the integer encoder against the float encoder, code by code."""
    rng = random.Random(seed)
    v = blocks(fmt, p_exp, rows, nblk, rng, top_bits)
    B = to_float(v, fmt, p_exp)
    l1_rule = "L1c" if two else "L1b"
    _, sc_flt, idx_flt, _, _ = quant.quantize_blocks(B, TABLES[fmt], l1_rule, rounding)
    codes, sc_int, cnt = fixp.encode(v, fmt, p_exp, rounding, two=two)
    tag = f"{fmt} {l1_rule} {rounding} top {top_bits}"
    chk(f"{tag} scale codes", int((sc_flt.astype(np.int64) != sc_int).sum()), 0)
    chk(f"{tag} payload codes", int(((codes & 7).astype(np.int64) != idx_flt).sum()), 0)


def test_against_quant():
    for fmt, p_exp in (("UE6M2", 40), ("UE5M3", 24)):
        for rounding in ("nearest", "up"):
            for two in (False, True):
                for top_bits in (8, 14, 20):
                    compare(fmt, p_exp, rounding, two, top_bits=top_bits)


def test_small_blocks():
    """The fallback path: a block whose largest element is under 128, where a threshold can be a fraction."""
    for fmt, p_exp in (("UE6M2", 40), ("UE5M3", 24)):
        for rounding in ("nearest", "up"):
            for two in (False, True):
                compare(fmt, p_exp, rounding, two, rows=40, nblk=6, seed=7, top_bits=7)


def test_zero_block():
    """A block of zeros takes scale code 0 and payload index 0, which is what spec 4.4 step 6 says."""
    for fmt, p_exp in (("UE6M2", 40), ("UE5M3", 24)):
        v = np.zeros((2, 3, 16), dtype=np.int64)
        for two in (False, True):
            codes, sc, _ = fixp.encode(v, fmt, p_exp, "nearest", two=two)
            chk(f"{fmt} four6={two} zero scale", int(sc.max()), 0)
            chk(f"{fmt} four6={two} zero payloads", int(codes.max()), 0)


def test_monotone():
    """A larger amax must never take a lower scale code, for both rules and both targets."""
    for fmt, p_exp in (("UE6M2", 40), ("UE5M3", 24)):
        a = np.arange(0, 1 << 24, 97, dtype=np.int64)
        for rule in ("nearest", "up"):
            for target in (6, 4):
                sc = fixp.scale_code(a, fmt, p_exp, rule, target=target)
                chk(f"{fmt} {rule} target {target} monotone", bool(np.all(np.diff(sc) >= 0)), True)


def test_up_never_clips():
    """`up` exists so that amax / scale <= 6 inside the scale range, so nothing clips."""
    for fmt, p_exp in (("UE6M2", 40), ("UE5M3", 24)):
        rng = random.Random(3)
        v = blocks(fmt, p_exp, 80, 6, rng, 14)
        _, _, cnt = fixp.encode(v, fmt, p_exp, "up")
        chk(f"{fmt} up clips nothing", cnt["clip"], 0)


def test_tie_low():
    """A value exactly between two grid points takes the LOWER code, as quant.payload_index does."""
    fmt, p_exp = "UE6M2", 40
    # Scale code 68: N = 4 and sh = 17 + 68 - 31 - 2 - 40 = 12, so the scale is 4 << 12 = 16384 units.
    # Grid 1.5 is 24576 units of 2v, grid 2.0 is 32768, and the middle is 28672.
    sc = 68
    v = np.full((1, 16), 28672, dtype=np.int64)
    codes, _, _ = fixp.payload_codes(v, np.array([sc]), fmt, p_exp)
    chk("a tie takes the lower code", int(codes[0, 0]), 3)


def test_sr_is_a_neighbour():
    """Every stochastic draw must land on one of the two grid points that straddle the value."""
    rng = np.random.default_rng(11)
    for fmt, p_exp in (("UE6M2", 40), ("UE5M3", 24)):
        py = random.Random(4)
        v = blocks(fmt, p_exp, 20, 4, py, 10)
        codes, sc, _ = fixp.encode(v, fmt, p_exp)
        sr, _, _ = fixp.payload_codes_sr(v, sc, fmt, p_exp, rng)
        near, _, _ = fixp.payload_codes(v, sc, fmt, p_exp)
        chk(f"{fmt} SR stays on a neighbour", int((np.abs(sr.astype(np.int64) & 7) - (near.astype(np.int64) & 7)).max() <= 1), 1)
        chk(f"{fmt} SR keeps the sign", int(((sr >> 3) == (near >> 3)).all()), 1)


def test_sr_is_unbiased():
    """The mean of many draws must equal the value itself, which is the point of stochastic rounding."""
    rng = np.random.default_rng(12)
    fmt, p_exp = "UE6M2", 40
    # One block of sixteen values, all at three quarters of one grid step above the grid point 1.0.
    sc = 68
    codes0, _, _ = fixp.payload_codes(np.zeros((1, 16), dtype=np.int64), np.array([sc]), fmt, p_exp)
    chk("the zero block of this test is index 0", int(codes0.max()), 0)
    N, sh = fixp.scale_units(sc, fmt, p_exp)
    step = N << sh                                          # S: the distance between two grid points
    # A value 0.875 * S sits three quarters of the way from the grid point h=1 (0.5 payload units) to h=2
    # (1.0 payload units), because 2|v| runs from T_lo = 1*S to T_hi = 2*S over that pair.
    v = np.full((1, 16), (step * 7) // 8, dtype=np.int64)
    codes_rtn, _, _ = fixp.payload_codes(v, np.array([sc]), fmt, p_exp)
    chk("round to nearest goes up at 0.75", int(codes_rtn[0, 0] & 7), 2)

    draws = 2000
    ups = 0
    for _ in range(draws):
        sr, _, _ = fixp.payload_codes_sr(v, np.array([sc]), fmt, p_exp, rng)
        ups += int(((sr & 7) == 2).sum())
    frac = ups / (16 * draws)                              # the share that moved from h=1 to h=2
    chk("the up share is 0.75 to within 0.02", bool(abs(frac - 0.75) < 0.02), True)


def test_sr_at_the_edges():
    """At or above the top grid point the code clips, and at zero it stays at zero. Neither is a draw."""
    rng = np.random.default_rng(13)
    fmt, p_exp = "UE6M2", 40
    sc = 68
    N, sh = fixp.scale_units(sc, fmt, p_exp)
    step = N << sh
    high = np.full((1, 16), 7 * step, dtype=np.int64)       # above the top grid point, which is 6 payload units
    low = np.zeros((1, 16), dtype=np.int64)
    for _ in range(50):
        sr_hi, _, _ = fixp.payload_codes_sr(high, np.array([sc]), fmt, p_exp, rng)
        sr_lo, _, _ = fixp.payload_codes_sr(low, np.array([sc]), fmt, p_exp, rng)
        chk("above the top clips to 7", int((sr_hi & 7).max()), 7)
        chk("a zero block stays at 0", int((sr_lo & 7).max()), 0)


if __name__ == "__main__":
    test_against_quant()
    test_small_blocks()
    test_zero_block()
    test_monotone()
    test_up_never_clips()
    test_tie_low()
    test_sr_is_a_neighbour()
    test_sr_is_unbiased()
    test_sr_at_the_edges()
    if FAILS == 0:
        print(f"FIXP: {CHECKS} checks, 0 failures")
    else:
        print(f"FIXP: {CHECKS} checks, {FAILS} failures")
        sys.exit(1)
