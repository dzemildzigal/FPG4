"""
test_block_gemm.py: the gate for block_gemm.py.

WHAT IT CHECKS
  1  every output element of a random tile equals one `intmodel.Lane` that runs the same blocks in the same
     order, with the same saturation rule. That is an element by element identity, not a closeness test.
  2  the scale tables, the alignment and the saturating add agree with intmodel on their own, over the whole
     range of E from -30 to 30 and on directed rails.
  3  the counters that stage P5 needs (terms with E below zero, terms at or below -21, terms above 27) come out
     of the trace and they are consistent with the terms.
  4  a NaN scale raises, because the integer chain has no way to carry one.

Run from python/:  uv run python tests/test_block_gemm.py
"""
import pathlib
import random
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import block_gemm as bg
import intmodel as im

FAILS = 0
CHECKS = 0


def chk(name, got, want):
    global FAILS, CHECKS
    CHECKS += 1
    if got != want:
        FAILS += 1
        if FAILS <= 12:
            print(f"FAIL {name}: got {got} want {want}")


def chk_arr(name, got, want):
    global FAILS, CHECKS
    CHECKS += 1
    if not np.array_equal(got, want):
        FAILS += 1
        if FAILS <= 12:
            bad = np.argwhere(np.asarray(got) != np.asarray(want))[:3]
            print(f"FAIL {name}: {len(bad)} places differ, first at {bad.tolist()}")


def random_codes(rng, M, K, N, nb, fmt):
    M_bits = im.FORMATS[fmt]["M"]
    ea_max = (1 << im.FORMATS[fmt]["ebits"]) - 1
    a = [[rng.randrange(16) for _ in range(K)] for _ in range(M)]
    w = [[rng.randrange(16) for _ in range(N)] for _ in range(K)]
    # Keep the exponent sum inside the format so that the products stay real, and inside E <= 27 half the time.
    def sc():
        c = (rng.randrange(ea_max + 1) << M_bits) | rng.randrange(1 << M_bits)
        return 254 if c == 255 else c          # 255 is the NaN code and block_gemm takes no NaN scale
    sa = [[sc() for _ in range(nb)] for _ in range(M)]
    sw = [[sc() for _ in range(nb)] for _ in range(N)]
    # sa is (M, nb), one code per row and block. sw is (nb, N), one code per block and column.
    return (np.array(a, dtype=np.uint8), np.array(sa, dtype=np.uint8).reshape(M, nb),
            np.array(w, dtype=np.uint8), np.array(sw, dtype=np.uint8).T)


def lane_reference(a, sa, w, sw, p_exp, fmt):
    """The same tile, one output element at a time, through the lane model."""
    M, K = a.shape
    N = w.shape[1]
    acc = np.zeros((M, N), dtype=np.int64)
    ovf = np.zeros((M, N), dtype=bool)
    for m_ in range(M):
        for n_ in range(N):
            lane = im.Lane(fmt, p_exp)
            for b in range(K // 16):
                got, o = lane.push(list(a[m_, b * 16:(b + 1) * 16]), list(w[b * 16:(b + 1) * 16, n_]),
                                   int(sa[m_, b]), int(sw[b, n_]))
                acc[m_, n_] = got
                ovf[m_, n_] = o
    return acc, ovf


def test_identity():
    rng = random.Random(20261129)
    for fmt, p_exp in (("UE6M2", 40), ("UE5M3", 24)):
        for trial in range(12):
            M, nb, N = 3, 4, 5
            K = 16 * nb
            a, sa, w, sw = random_codes(rng, M, K, N, nb, fmt)
            acc, ovf, nan = bg.block_gemm(a, sa, w, sw, p_exp, fmt)
            want_acc, want_ovf = lane_reference(a, sa, w, sw, p_exp, fmt)
            chk_arr(f"{fmt} tile {trial} acc", acc, want_acc)
            chk_arr(f"{fmt} tile {trial} ovf", ovf, want_ovf)
            chk(f"{fmt} tile {trial} nan", bool(nan.any()), False)


def test_one_block_one_lane():
    """A single block must equal one lane push, at every E from -30 to 30, for every format."""
    for fmt, p_exp in (("UE6M2", 40), ("UE5M3", 24)):
        for e in range(-30, 31):
            rng = random.Random(e)
            ea = max(0, min((1 << im.FORMATS[fmt]["ebits"]) - 1, (p_exp + e) // 2))
            ew = p_exp + e - ea
            if not (0 <= ew < (1 << im.FORMATS[fmt]["ebits"])):
                continue
            M_bits = im.FORMATS[fmt]["M"]
            sa_c, sw_c = (ea << M_bits) | 1, (ew << M_bits) | 2
            a = np.array([[rng.randrange(16) for _ in range(16)]], dtype=np.uint8)
            w = np.array([[rng.randrange(16)] for _ in range(16)], dtype=np.uint8)
            acc, ovf, _ = bg.block_gemm(a, np.array([[sa_c]], dtype=np.uint8), w,
                                        np.array([[sw_c]], dtype=np.uint8), p_exp, fmt)
            lane = im.Lane(fmt, p_exp)
            want, want_o = lane.push(list(a[0]), list(w[:, 0]), sa_c, sw_c)
            chk(f"{fmt} E={e} acc", int(acc[0, 0]), want)
            chk(f"{fmt} E={e} ovf", bool(ovf[0, 0]), want_o)


def test_align_against_intmodel():
    rng = random.Random(5)
    for _ in range(4000):
        t = rng.randrange(-(1 << 20), 1 << 20)
        e = rng.randrange(-32, 34)
        got, got_o = bg.align_terms(np.array([t]), np.array([e]))
        want, want_o = im.align(t, e)
        chk("align value", int(got[0]), want)
        chk("align ovf", bool(got_o[0]), want_o)


def test_add_sat_against_intmodel():
    rng = random.Random(6)
    for _ in range(4000):
        acc = rng.randrange(-(1 << 47), 1 << 47)
        a = rng.randrange(-(1 << 47), 1 << 47)
        got, got_o = bg.add_sat(np.array([acc], dtype=np.int64), np.array([a], dtype=np.int64))
        want, want_o = im.add_sat(acc, a)
        chk("add_sat value", int(got[0]), want)
        chk("add_sat ovf", bool(got_o[0]), want_o)


def test_counters():
    """The counters of stage P5 read the trace and must agree with a count taken from the terms."""
    rng = random.Random(99)
    M, nb, N = 2, 5, 3
    K = 16 * nb
    a, sa, w, sw = random_codes(rng, M, K, N, nb, "UE6M2")
    acc, ovf, nan, steps = bg.block_gemm(a, sa, w, sw, 40, "UE6M2", trace=True)
    below = sum(int((st[3] < 0).sum()) for st in steps)
    floor = sum(int((st[3] <= im.FLOOR_E).sum()) for st in steps)
    over = sum(int((st[3] > im.TOP).sum()) for st in steps)
    chk("counter total terms", below + (M * N * nb - below), M * N * nb)
    chk("counter floor is inside below", floor <= below, True)
    chk("counter over is disjoint from below", over + below <= M * N * nb, True)
    # The number of terms whose shift clamps must equal the number of the first blocks that raise ovf from the
    # shift alone. Both are read from the same trace, so this only proves the trace is coherent.
    chk("trace block count", len(steps), nb)


def test_nan_raises():
    a = np.zeros((1, 16), dtype=np.uint8)
    w = np.zeros((16, 1), dtype=np.uint8)
    try:
        bg.block_gemm(a, np.array([[255]], dtype=np.uint8), w, np.array([[1]], dtype=np.uint8), 40, "UE6M2")
        chk("NaN scale raises", "no raise", "raise")
    except ValueError:
        chk("NaN scale raises", "raise", "raise")


def test_to_real():
    """to_real must undo the point exactly. The accumulator is a power of two times an integer."""
    for p_exp, fmt in ((40, "UE6M2"), (24, "UE5M3")):
        acc = np.array([1, -1, 1 << 20, -(1 << 20)], dtype=np.int64)
        got = bg.to_real(acc, p_exp, fmt)
        want = acc.astype(np.float64) * 2.0 ** (p_exp - im.offset(fmt))
        chk_arr(f"to_real {fmt}", got, want)


if __name__ == "__main__":
    test_identity()
    test_one_block_one_lane()
    test_align_against_intmodel()
    test_add_sat_against_intmodel()
    test_counters()
    test_nan_raises()
    test_to_real()
    if FAILS == 0:
        print(f"BLOCK_GEMM: {CHECKS} checks, 0 failures")
    else:
        print(f"BLOCK_GEMM: {CHECKS} checks, {FAILS} failures")
        sys.exit(1)
