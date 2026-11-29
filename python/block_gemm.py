"""
block_gemm.py: the whole GEMM of one layer done in integers, on the same chain that `rtl/lane.sv` builds.

WHY THIS FILE EXISTS. `intmodel.py` models ONE lane and one output element, and it is checked against exact
rational arithmetic. A layer needs many output elements and many blocks per element. This file is that step:
it takes the payload codes and the scale codes of two operands, and it produces the 48 bit accumulator of every
output element. No float appears anywhere in it.

WHAT IT COMPUTES, in the order of the hardware:

  1  decode      each payload code to its signed integer in halves, {0, 1, 2, 3, 4, 6, 8, 12} with a sign
  2  block sum   S = sum over the 16 elements of one block of A times one block of W. EXACT, an integer
  3  term        T = S * N_a * N_w, where N = 2^M + mantissa of a scale code. EXACT
  4  exponent    Y = e_a + e_w
  5  align       shift T by E = Y - P_EXP into the one binary point of the layer
  6  accumulate  add into a 48 bit register that saturates, block by block, in order

THE BLOCK SHAPE. The block runs along the reduction axis K, one scale per block for each row of A and each
column of W (spec section 5.2). That is the forward pass and the weight gradient. The backward pass over the
batch uses a 16 by 16 tile instead, which is a different function and is not in this file yet.

THE ACCUMULATOR MEANS acc * 2^(P_EXP - OFFSET), with OFFSET = 2 * (bias + M + 1), which is 68 for UE6M2 and 38
for UE5M3. So `to_real` below multiplies by a power of two and nothing else.

THE GATE. `tests/test_block_gemm.py` compares every output element against `intmodel.Lane`, element by element,
and it also checks that the block loop equals one lane that runs the same blocks.
"""
import numpy as np

import intmodel as im

MAG = np.array(im.MAG, dtype=np.int64)          # payload magnitude in halves, indexed by the low three bits


def decode(codes):
    """Payload codes to their signed integer values in halves. Code 8 is a negative zero and gives 0."""
    c = np.asarray(codes, dtype=np.int64)
    mag = MAG[c & 7]
    return np.where((c >> 3) & 1, -mag, mag)


def scale_split(codes, fmt):
    """Scale codes to (e, N). A NaN code raises, because the integer chain cannot carry one."""
    c = np.asarray(codes, dtype=np.int64)
    if np.any(c == 255):
        raise ValueError("scale code 255 is NaN: block_gemm takes no NaN scale")
    M = im.FORMATS[fmt]["M"]
    return c >> M, (1 << M) + (c & ((1 << M) - 1))


def align_terms(t, e):
    """Stage 4 on arrays. Returns (aligned, ovf). E > 27 clamps the shift, E <= -21 gives zero."""
    t = np.asarray(t, dtype=np.int64)
    e = np.asarray(e, dtype=np.int64)
    out = np.zeros_like(t)
    ovf = np.zeros(t.shape, dtype=bool)

    up = e >= 0
    over = e > im.TOP
    out = np.where(up & ~over, t << np.clip(e, 0, im.TOP), out)
    out = np.where(over, t << im.TOP, out)
    ovf = over.copy()

    down = (e < 0) & (e > im.FLOOR_E)
    out = np.where(down, t >> np.clip(-e, 0, -im.FLOOR_E - 1), out)
    return out, ovf


def add_sat(acc, a):
    """Stage 5. One saturating add of 48 bit integers. Returns (new acc, ovf). Both are exact in int64."""
    s = acc + a
    ovf = (s > im.ACC_MAX) | (s < im.ACC_MIN)
    return np.clip(s, im.ACC_MIN, im.ACC_MAX), ovf


def block_gemm(a_codes, sa_codes, w_codes, sw_codes, p_exp, fmt="UE6M2", trace=False):
    """One layer in integers.

    a_codes   (M, K) payload codes of the first operand
    sa_codes  (M, nb) scale codes of the first operand, one per row and block
    w_codes   (K, N) payload codes of the second operand
    sw_codes  (nb, N) scale codes of the second operand, one per block and column
    p_exp     the raw exponent sum the layer descriptor names, int

    Returns (acc, ovf, nan) with acc of shape (M, N) and int64, and the two flags of the same shape. `nan` is
    all False here, because a NaN scale raises. A caller that meets a NaN scale must poison the element itself.

    With trace=True it returns a fourth value: a list of (S, T, Y, E) per block, for the counters of stage P5.
    """
    A = decode(a_codes)
    W = decode(w_codes)
    M, K = A.shape
    K2, N = W.shape
    if K != K2:
        raise ValueError(f"the two operands do not share the reduction axis: {K} against {K2}")
    block = 16
    if K % block:
        raise ValueError(f"the reduction axis K = {K} is not a whole number of blocks of {block}")
    nb = K // block

    ea, na = scale_split(sa_codes, fmt)             # (M, nb) each
    ew, nw = scale_split(sw_codes, fmt)             # (nb, N) each
    if ea.shape != (M, nb) or ew.shape != (nb, N):
        raise ValueError("the scale arrays do not have one entry per (row or column, block)")

    acc = np.zeros((M, N), dtype=np.int64)
    ovf = np.zeros((M, N), dtype=bool)
    steps = []

    for b in range(nb):
        # Stage 1. Both operands are integer, so this product is exact and it is the same number the sixteen
        # payload_mul blocks and the block_sum16 tree give.
        S = A[:, b * block:(b + 1) * block] @ W[b * block:(b + 1) * block, :]
        # Stage 2 and 3. N_a and N_w are 4 or 8 plus a small field, so the term is exact.
        T = S * na[:, b][:, None] * nw[b, :][None, :]
        Y = ea[:, b][:, None] + ew[b, :][None, :]
        a, o1 = align_terms(T, Y - p_exp)
        acc, o2 = add_sat(acc, a)
        ovf = ovf | o1 | o2
        if trace:
            steps.append((S.copy(), T.copy(), Y.copy(), (Y - p_exp).copy()))

    nan = np.zeros((M, N), dtype=bool)
    if trace:
        return acc, ovf, nan, steps
    return acc, ovf, nan


def to_real(acc, p_exp, fmt="UE6M2"):
    """The real number an accumulator holds, as float64. This is the only conversion and it is exact for the
    range that is built: acc is at most 2^47 and 2^(p_exp - OFFSET) is a power of two."""
    return np.asarray(acc, dtype=np.float64) * float(2.0 ** (p_exp - im.offset(fmt)))
