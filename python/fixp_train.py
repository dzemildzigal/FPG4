"""
fixp_train.py: the FPG4 network forward pass and training step with NO float in the datapath.

Run from python/:
    uv run python fixp_train.py --forward          the integer forward pass of a deployed model, gated
    uv run python fixp_train.py --train 1          one epoch of integer training, gated

WHAT "NO FLOAT IN THE DATAPATH" MEANS HERE, exactly.
    The datapath is everything after the weights and the images are stopped being real numbers. It is:
        the encoder (fixp), the GEMM (block_gemm), the bias, the rectifier, the softmax and the cross entropy
        (fixp_softmax), the backward GEMMs (block_gemm again) and the update (intupd).
    Every one of those sees `np.int64` or `np.uint8` arrays only, and `check_int` below proves it on every array
    that enters them. If a float reaches the datapath the run stops and says where.
    The two places a real number is still allowed are the exporter, which reads the trained weights once and
    writes the FP4 store, and the report, which prints an accuracy. Neither is part of the arithmetic.

THE POINTS. An integer `v` at the point `P_EXP` of its layer stands for the real number `v * 2^(P_EXP - OFFSET)`,
with `OFFSET = 2 (bias + M + 1)` (spec 5.3, proved by intmodel against exact fractions). The point of a layer is
the smallest raw exponent sum `Y = ea + ew` of its terms, so that no term needs a shift below the register. The
PS computes it once from a calibration batch and writes it into the descriptor (ADR-042), and this file does the
same: `calibrate` finds it on one batch and the whole run keeps it.

THE SCALE RULES ARE THE SPEC'S. Forward: scale `nearest`, payload round to nearest (ADR-032 and ADR-034).
Backward operands: scale `up`, so a backward operand never clips. Everything goes through `fixp`, which is gated
against `quant.py`.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

import block_gemm
import fixp
import fixp_softmax
import intmodel as im
import mnist
import mnist1d

BLOCK = 16
FMT = "UE6M2"
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "out")


# ------------------------------------------------------------------------------------ the guards
FLOAT_SEEN = []
# THE THIRD COUNTER. `r clamp hits` counts the second moment saturating, `injection clips` counts the error
# compensation saturating, and this counts a step whose exponent left the window. All three are reported in the
# same line at the end of a run, and none of the three stops the run.
STEP_CLIP = [0]


def check_int(name, a):
    """Stop the run if a float reaches the datapath. This is the point of the whole file."""
    if a is None:
        return a
    k = np.asarray(a).dtype.kind
    if k not in "iu":
        FLOAT_SEEN.append((name, str(np.asarray(a).dtype)))
        raise TypeError(f"{name} reached the datapath as {np.asarray(a).dtype}, and the datapath takes integers only")
    return a


def fields_of(fmt=FMT):
    M, bias, off = im.FORMATS[fmt]["M"], im.FORMATS[fmt]["bias"], im.offset(fmt)
    return M, bias, off


def to_acc(real, p_exp, fmt=FMT):
    """A real number as an accumulator integer at the point p_exp. This is the exporter, not the datapath."""
    _, _, off = fields_of(fmt)
    scale = float(2.0 ** (off - int(p_exp)))
    return np.rint(np.asarray(real, dtype=np.float64) * scale).astype(np.int64)


def from_acc(v, p_exp, fmt=FMT):
    """An accumulator integer back to a real number, for the report only."""
    _, _, off = fields_of(fmt)
    return np.asarray(v, dtype=np.float64) * float(2.0 ** (int(p_exp) - off))


# ------------------------------------------------------------------------------------ the encoder
def encode_blocks(v, p_exp, rule="nearest", fmt=FMT):
    """Encode an integer tensor whose LAST axis is the reduction axis, in blocks of sixteen.

    Returns (codes, scale_codes, counters) with the shapes that block_gemm wants for the first operand.
    """
    check_int("encode_blocks", v)
    v = np.asarray(v, dtype=np.int64)
    if v.shape[-1] % BLOCK:
        raise ValueError(f"the last axis {v.shape[-1]} is not a whole number of blocks of {BLOCK}")
    nb = v.shape[-1] // BLOCK
    lead = v.shape[:-1]
    flat = v.reshape(*lead, nb, BLOCK)
    codes, sc, cnt = fixp.encode(flat, fmt, p_exp, rule=rule)
    return codes.reshape(*lead, nb * BLOCK).astype(np.uint8), sc.reshape(*lead, nb).astype(np.uint8), cnt


def encode_blocks_t(v, p_exp, rule="nearest", fmt=FMT):
    """The same, for a weight matrix W (K, N) whose blocks run along K, the FIRST axis.

    The encoder blocks along the last axis, so the tensor is transposed, encoded, and transposed back. The scale
    codes come out as (N, nb) and are transposed to (nb, N), which is what block_gemm indexes.
    """
    check_int("encode_blocks_t", v)
    codes_t, sc_t, cnt = encode_blocks(np.asarray(v, dtype=np.int64).T, p_exp, rule, fmt)
    return np.ascontiguousarray(codes_t.T), np.ascontiguousarray(sc_t.T), cnt


def encode_blocks_sr(v, p_exp, fmt=FMT, rng=None, rule="up"):
    """The same block encoding, with the PAYLOADS rounded at random instead of to the nearest code.

    This is the L4 mechanism, ADR-034: a backward operand is rounded up with probability equal to its position
    between the two neighbouring codes, so the expected code is the value and a small gradient is not lost. An
    encoder with no `rng` falls back to the nearest rule, which is L3.
    """
    check_int("encode_blocks_sr", v)
    v = np.asarray(v, dtype=np.int64)
    if v.shape[-1] % BLOCK:
        raise ValueError(f"the last axis {v.shape[-1]} is not a whole number of blocks of {BLOCK}")
    nb = v.shape[-1] // BLOCK
    flat = v.reshape(*v.shape[:-1], nb, BLOCK)
    amax = np.abs(flat).max(axis=-1)
    sc = fixp.scale_code(amax, fmt, p_exp, rule)
    if rng is None:
        codes, _, _ = fixp.payload_codes(flat, sc, fmt, p_exp)
        codes = np.asarray(codes, dtype=np.uint8).reshape(v.shape)
    else:
        # `payload_codes_sr` takes one row of blocks and one scale per block, so the tensor is flattened to
        # (rows, 16) and the scales to (rows,). The order is the same order, so the reshape back is exact.
        c2, _, _ = fixp.payload_codes_sr(np.ascontiguousarray(flat).reshape(-1, BLOCK),
                                         np.ascontiguousarray(sc).reshape(-1), fmt, p_exp, rng)
        codes = np.asarray(c2, dtype=np.uint8).reshape(v.shape)
    return codes, sc.reshape(*v.shape[:-1], nb).astype(np.uint8)


def scale_exponents(code, fmt=FMT):
    """The exponent field of each scale code. The raw exponent sum Y of a term is ea + ew."""
    M, _, _ = fields_of(fmt)
    return (np.asarray(code, dtype=np.int64) >> M)


def layer_point(sa_codes, sw_codes, fmt=FMT):
    """The layer point: the smallest raw exponent sum among the blocks that carry data.

    A block of zeros takes the smallest scale code there is, and its raw exponent sum is then the smallest in the
    layer, so taking the plain minimum lets one dead block drag the point forty bits down. That happened on the
    first run of this file: the point came out at 24 where the data needs 40, every accumulator then carried the
    value at 2^44 and all 640,000 outputs of the first layer saturated. Blocks whose code is zero are skipped.
    """
    ea = scale_exponents(sa_codes, fmt)
    ew = scale_exponents(sw_codes, fmt)
    live_a = ea[np.asarray(sa_codes) != 0]
    live_w = ew[np.asarray(sw_codes) != 0]
    if live_a.size == 0 or live_w.size == 0:
        raise RuntimeError("a layer has no live block at all, so it has no point")
    return int(live_a.min()) + int(live_w.min())


# ------------------------------------------------------------------------------------ the forward pass
P_IN_MARGIN = 16        # the input integers sit sixteen bits above the point, so a pixel is never lost


def input_point(fmt=FMT):
    _, _, off = fields_of(fmt)
    return off - P_IN_MARGIN


def input_int(X):
    """MNIST pixels as integers at the input point. The pixel is already an integer from zero to two hundred and
    fifty five, so this is a shift and nothing else. The ladder trains on the raw pixel value, not on a fraction,
    which is why the float reference below does not divide by 255 either: my first version did, and the deployed
    model read 8.92 percent against its real 97.11."""
    # The loader hands back the pixels divided by two hundred and fifty five, as float32. This is the LOADER, not
    # the datapath: it multiplies back by 255, checks that the answer is a whole number to within one part in a
    # thousand, and converts once. After this line the datapath never sees a float.
    v = np.asarray(X, dtype=np.float64) * 255.0
    r = np.rint(v)
    if np.max(np.abs(v - r)) > 1e-3:
        raise ValueError("the pixels do not come back whole, so the loader would lose information")
    x = r.astype(np.int64)
    check_int("the pixels", x)
    return x << P_IN_MARGIN


def requant(a, from_p, to_p, fmt=FMT):
    """Move an integer from one point to another. A right shift loses the bits below the new point, which is
    exactly what the store does when a layer's point is above the point of the tensor it reads, and a left shift
    is exact."""
    d = int(to_p) - int(from_p)
    return (np.asarray(a, dtype=np.int64) >> d) if d >= 0 else (np.asarray(a, dtype=np.int64) << (-d))


def solve_point(a, p_prev, W, fmt=FMT, rounds=8):
    """The point of one layer: a raw exponent sum that no term falls below.

    The scales depend on the point they are told, and moving the tensor to a point truncates it by a bit, so the
    answer can flip between two neighbouring points for ever. It flipped between 62 and 63 on the first run of
    this file. The rule below stops that: a guess is accepted as soon as the answer is at or above it, because a
    point BELOW the smallest raw exponent sum loses nothing, and the highest such guess is kept. One bit of the
    accumulator's seventy bit headroom pays for the stability.
    """
    p = p_prev
    best = None
    for _ in range(rounds):
        ai = requant(a, p_prev, p, fmt)
        ac, asc, _ = encode_blocks(ai, p, "nearest", fmt)
        Wi = to_acc(W, p, fmt)
        wc, ws, _ = encode_blocks_t(Wi, p, "nearest", fmt)
        pn = layer_point(asc, ws, fmt)
        if pn == p:
            return p
        if pn >= p and (best is None or p > best):
            best = p
        p = pn
    if best is not None:
        return best
    raise RuntimeError("the point of a layer never came out at or below the smallest raw exponent sum")


def forward_int(a, Ws, bs, pits=None, fmt=FMT, trace=False):
    """The integer forward pass: encode, GEMM, bias, rectify, repeat. Returns (points, accumulator of the last).

    `a` is the input at the input point. Each layer's point is either given or solved, and the activation is moved
    to that point before it is encoded, which is the one requantisation step between layers.
    """
    check_int("the input", a)
    p_prev = input_point(fmt)
    out = []
    caches = []
    for i, (W, b) in enumerate(zip(Ws, bs)):
        p = int(pits[i]) if pits is not None else solve_point(a, p_prev, W, fmt)
        out.append(p)
        ai = a if p == p_prev else requant(a, p_prev, p, fmt)
        ac, asc, _ = encode_blocks(ai, p, "nearest", fmt)
        Wi = to_acc(W, p, fmt)
        wc, ws, _ = encode_blocks_t(Wi, p, "nearest", fmt)
        acc, ovf, nan = block_gemm.block_gemm(ac, asc, wc, ws, p, fmt, trace=trace)
        if ovf.any() or nan.any():
            raise RuntimeError(f"layer {i}: {int(ovf.sum())} saturated elements, {int(nan.sum())} NaN scales")
        z = acc + to_acc(b, p, fmt)[None, :]
        caches.append({"p": p, "ac": ac, "asc": asc, "wc": wc, "ws": ws, "z": z})
        a = np.maximum(z, 0)
        p_prev = p
    return out, a, caches


def float_forward(X, Ws, bs):
    """The float64 reference. It is used for the REPORT only, never inside the datapath."""
    a = np.asarray(X, dtype=np.float64)
    for W, b in zip(Ws, bs):
        a = np.maximum(a @ W + b, 0)
    return a


def gate_forward(args):
    if not args.scratch:
        path = os.path.join(OUT, f"weights_{args.dataset}_seed{args.seed}_w{args.width}.npy.npz")
        if not os.path.exists(path):
            alt = os.path.join(OUT, f"weights_{args.dataset}_seed{args.seed}.npy.npz")
            if not os.path.exists(alt):
                raise SystemExit(f"fixp_train: no weights at {path} or {alt}")
            path = alt
        z = np.load(path, allow_pickle=True)
        Ws = [z["W1"], z["W2"], z["W3"]]
        bs = [z["b1"], z["b2"], z["b3"]]
    X, Y = mnist.get_x_y_test(mnist.DATA)
    X = np.asarray(X)

    t0 = time.time()
    xi = input_int(X)
    pits, logits_i, _ = forward_int(xi, Ws, bs)
    logits_f = float_forward(X, Ws, bs)
    acc_i = float((logits_i.argmax(axis=1) == Y).mean() * 100.0)
    acc_f = float((logits_f.argmax(axis=1) == Y).mean() * 100.0)
    agree = float((logits_i.argmax(axis=1) == logits_f.argmax(axis=1)).mean() * 100.0)
    print(f"FIXP_FORWARD points {pits}")
    print(f"FIXP_FORWARD integer accuracy {acc_i:.2f}")
    print(f"FIXP_FORWARD float accuracy   {acc_f:.2f}")
    print(f"FIXP_FORWARD argmax agreement {agree:.2f} percent")
    print(f"FIXP_FORWARD float arrays seen in the datapath: {len(FLOAT_SEEN)}")
    print(f"FIXP_FORWARD done in {time.time() - t0:.1f} s")
    res = {"dataset": args.dataset, "seed": args.seed, "points": pits, "acc_int": acc_i, "acc_float": acc_f,
           "agree": agree, "floats": len(FLOAT_SEEN)}
    with open(os.path.join(OUT, f"fixp_forward_{args.dataset}_s{args.seed}.json"), "w") as f:
        json.dump(res, f, indent=2)
    return 0


# ====================================================================================================================
# THE TRAINING LOOP. Rewritten 2026-11-30 as an integer port of the loop that the ladder MEASURED, `l3.py` with the
# switches of `runs_l10b.py` and the rotation of L8 arm `hadv`. The loop that stood here before reached 20 to 23
# percent on MNIST-1D from scratch. `docs/experiment_fixp.md` lists its faults one by one, with the measurement
# that found each. The first and largest: the softmax read every logit as an integer from -3 to 3.
#
# THE RULE OF THIS SECTION. Every function below takes integers and returns integers. A real number appears only in
# the host functions at the end (the loader, the init exporter, the report), and `audit_float.py` checks every
# function of this file that is not on its HOST list.
# ====================================================================================================================

# ------------------------------------------------------------------------------------ integer helpers
def shr(a, n):
    """A right shift of a signed integer that rounds toward ZERO.

    numpy shifts a negative integer arithmetically, which rounds toward minus infinity: minus sixteen thousand >> 20
    is minus one, not zero.
    """
    a = np.asarray(a, dtype=np.int64)
    n = np.asarray(n, dtype=np.int64)
    return np.where(a < 0, -((-a) >> n), a >> n)


def shr_rn(a, n):
    """A right shift by n >= 0 that rounds to the NEAREST integer, a half away from zero, the same for both signs.

    This is the rounding every value in this section uses when it drops bits. A floor would push every negative
    value one unit down, which is a bias, and a bias in an optimizer accumulates.
    """
    a = np.asarray(a, dtype=np.int64)
    n = np.clip(np.asarray(n, dtype=np.int64), 0, 62)
    half = np.where(n > 0, np.left_shift(np.int64(1), np.maximum(n - 1, 0)), 0)
    mag = (np.abs(a) + half) >> n
    return np.where(a < 0, -mag, mag)


def shift_rn(a, s):
    """a times 2^s for any integer s: a left shift when s >= 0, a rounding right shift when s < 0.

    The caller guarantees that a left shift cannot overflow. A right shift of more than 62 bits gives zero.
    """
    a = np.asarray(a, dtype=np.int64)
    s = np.asarray(s, dtype=np.int64)
    up = np.left_shift(a, np.clip(s, 0, 62))
    dn = shr_rn(a, np.clip(-s, 0, 62))
    return np.where(s >= 0, up, dn)


def rhe_shift(a, s):
    """A right shift by s >= 0 with round half to EVEN. This is `np.rint`, which `quant_state` of the ladder uses
    to store `m` at 16 bits, written in integers."""
    a = np.asarray(a, dtype=np.int64)
    s = np.clip(np.asarray(s, dtype=np.int64), 0, 62)
    q = a >> s                                              # the floor
    r = a - np.left_shift(q, s)                             # the remainder, 0 <= r < 2^s
    half = np.left_shift(np.int64(1), np.maximum(s - 1, 0))
    up = (s > 0) & ((r > half) | ((r == half) & ((q & 1) == 1)))
    return np.where(s > 0, q + up, a)


def bit_length(a):
    """The position of the top set bit of every element, in integers only. Six comparisons, no logarithm."""
    a = np.abs(np.asarray(a, dtype=np.int64))
    n = np.zeros(a.shape, dtype=np.int64)
    for k in (32, 16, 8, 4, 2, 1):
        big = a >= (1 << k)
        n += np.where(big, k, 0)
        a = np.where(big, a >> k, a)
    return n + (a > 0)


SQRT2_Q62 = 6521908912666391106          # floor(sqrt(2) * 2^62), from math.isqrt(2 << 124), checked by the test


def rint_log2(x):
    """The nearest integer to log2(x) for x > 0. log2(x) >= k + 1/2 exactly when x > floor(sqrt(2) 2^k), because
    sqrt(2) 2^k is never an integer."""
    x = np.asarray(x, dtype=np.int64)
    k = bit_length(x) - 1
    thr = SQRT2_Q62 >> np.clip(62 - k, 0, 62)
    return k + (x > thr)


def isqrt_int(n):
    """floor(sqrt(n)) of a Python integer, by Newton's method. The `math` module is not allowed in the datapath."""
    n = int(n)
    if n <= 0:
        return 0
    x = 1 << ((n.bit_length() + 1) // 2)
    while True:
        y = (x + n // x) >> 1
        if y >= x:
            return x
        x = y


def pad16(a):
    """Pad the LAST axis to a whole number of blocks of sixteen with zeros. A padded column adds nothing to a sum."""
    a = np.asarray(a)
    n = a.shape[1]
    if n % BLOCK == 0:
        return a
    return np.concatenate([a, np.zeros((a.shape[0], BLOCK - n % BLOCK), dtype=a.dtype)], axis=1)


def fit_bits(a, p, bits=40):
    """Cut a tensor to `bits` bits and raise its point by the same count, so its real value stays the same.

    An integer a at the point p is the real number a 2^(p - OFFSET). Shifting a right by s and declaring it at
    p + s keeps that number to within half a unit of the new point, and the cut only happens when the tensor
    already holds more than 40 bits, so it drops parts below 2^-40 of its largest value. Every tensor that enters
    an encoder or the optimizer goes through here: the encoder's stochastic draw allows 46 bits, and a gradient
    summed over 128 samples can reach 54.
    """
    a = np.asarray(a, dtype=np.int64)
    w = int(bit_length(a).max()) if a.size else 0
    s = max(0, w - bits)
    return (shr_rn(a, s) if s else a), int(p) + s


def check_bits(name, a, bits):
    """Stop the run if an integer is wider than `bits`. Every product below is sized against one of these."""
    w = int(bit_length(np.asarray(a)).max()) if np.asarray(a).size else 0
    if w > bits:
        raise OverflowError(f"{name}: {w} bits where {bits} are allowed")


# ------------------------------------------------------------------------------------ decoding the FP4 codes
def decode_point(scale_codes, fmt=FMT):
    """The point at which a tensor of FP4 codes decodes to integers with 30 bits under its largest block.

    A payload h halves of a scale N 2^(e - bias - M) is the integer h N 2^(sh - 1) at the point P, with
    sh = e + OFFSET - bias - M - P. Taking P from the LARGEST exponent puts the largest block at sh = 31, so its
    values stay under 84 * 2^30, which is 2^36.4 and inside the encoder's int64 limits. A block more than 30
    octaves below the largest one rounds to zero, and such a block holds less than one part in 10^9 of the tensor.
    """
    M, bias, off = fields_of(fmt)
    e_max = int(scale_exponents(scale_codes, fmt).max())
    return e_max + off - bias - M - 1 - 30


def decode(codes, scale_full, P, fmt=FMT):
    """FP4 codes to signed integers at the point P. `scale_full` holds the scale code of every element, so the
    caller decides which axis the blocks run along."""
    M, bias, off = fields_of(fmt)
    c = np.asarray(codes, dtype=np.int64)
    s = np.asarray(scale_full, dtype=np.int64)
    h = block_gemm.MAG[c & 7]
    N = (1 << M) + (s & ((1 << M) - 1))
    sh = (s >> M) + off - bias - M - int(P) - 1
    v = shift_rn(h * N, sh)
    return np.where(((c >> 3) & 1) == 1, -v, v)


def decode_store(wc, ws, P, fmt=FMT):
    """The weight store (K, N), blocks of 16 along K, as integers at the point P."""
    return decode(wc, np.repeat(np.asarray(ws), BLOCK, axis=0), P, fmt)


def payload_level_at(ws, P, fmt=FMT):
    """One payload level, the value of the code h = 1, which is half the block scale, at the point P, per weight."""
    M, bias, off = fields_of(fmt)
    s = np.repeat(np.asarray(ws, dtype=np.int64), BLOCK, axis=0)
    N = (1 << M) + (s & ((1 << M) - 1))
    return shift_rn(N, (s >> M) + off - bias - M - int(P) - 1)


# ------------------------------------------------------------------------------------ the rotation, L8 arm `hadv`
# The 16 signs of l3.py: np.random.default_rng(20261124).choice([-1.0, 1.0], 16), copied as integers so that the
# datapath holds no float. The test recomputes them from the generator and checks the copy.
HAD_SIGNS = np.array([-1, 1, -1, 1, 1, -1, 1, -1, 1, 1, -1, 1, -1, 1, -1, -1], dtype=np.int64)


def butterfly16(x):
    """x times the 16 by 16 Sylvester Hadamard H (entries +1 and -1), on the LAST axis, in blocks of sixteen.
    Four stages of add and subtract, no multiply. H is symmetric, so x H and H x^T are the same butterfly."""
    x = np.asarray(x, dtype=np.int64)
    if x.shape[-1] % BLOCK:
        raise ValueError(f"the last axis {x.shape[-1]} is not a whole number of blocks of {BLOCK}")
    v = x.reshape(x.shape[:-1] + (-1, BLOCK)).copy()
    h = 1
    while h < BLOCK:
        for i in range(0, BLOCK, h * 2):
            u = v[..., i:i + h].copy()
            w = v[..., i + h:i + 2 * h].copy()
            v[..., i:i + h] = u + w
            v[..., i + h:i + 2 * h] = u - w
        h *= 2
    return v.reshape(x.shape)


def rot_fwd(a):
    """The forward rotation of `l3.hadamard_axis1`: T A with A = (H / 4) D, D the diagonal of the 16 signs.

    The product T H D is exact in integers. The division by 4 is NOT a shift: the caller declares the result two
    bits finer, at the point P - 2, and a value at P - 2 is worth a quarter of the same integer at P. So the
    rotation loses no bit at all, where the `>> 2` of the old had16 dropped two bits and floored them.
    """
    return butterfly16(a) * np.tile(HAD_SIGNS, np.asarray(a).shape[-1] // BLOCK)


def rot_bwd(g):
    """The way back, `l3.hadamard_axis1_T`: g A^T = g D H / 4. The signs come FIRST here. Using the forward order
    on the way back is the transposition fault that L8 arm `had2` shipped with. Declared at P - 2 as well."""
    g = np.asarray(g, dtype=np.int64)
    return butterfly16(g * np.tile(HAD_SIGNS, g.shape[-1] // BLOCK))


# ------------------------------------------------------------------------------------ the 16 by 16 tile
def encode_tiles(T, P, rng=None, rule="up", fmt=FMT):
    """One scale code per 16 by 16 tile of an integer matrix at the point P (ADR-033). Returns the payload codes
    in the shape of T and the tile codes (rows / 16, columns / 16).

    The tile holds both axes at once, so ONE rounded copy of a tensor serves the weight-gradient GEMM, which sums
    over the batch, and the gradient-down GEMM, which sums over the features. `rng` None takes the nearest
    payload, a generator draws it (ADR-034). The backward scale rule is `up`, so no operand clips (ADR-032).
    """
    check_int("encode_tiles", T)
    T = np.asarray(T, dtype=np.int64)
    R, C = T.shape
    if R % BLOCK or C % BLOCK:
        raise ValueError(f"a tile needs both sides in whole blocks of {BLOCK}, got {T.shape}")
    amax = np.abs(T.reshape(R // BLOCK, BLOCK, C // BLOCK, BLOCK)).max(axis=(1, 3))
    tc = fixp.scale_code(amax, fmt, int(P), rule)
    rows = T.reshape(R, C // BLOCK, BLOCK)                  # one row of a tile is 16 values under the tile's scale
    rc = np.repeat(tc, BLOCK, axis=0)                       # (R, C/16), the tile code on each of its 16 rows
    if rng is None:
        codes, _, _ = fixp.payload_codes(rows, rc, fmt, int(P))
    else:
        codes, _, _ = fixp.payload_codes_sr(rows.reshape(-1, BLOCK), rc.reshape(-1), fmt, int(P), rng)
    return np.asarray(codes, dtype=np.uint8).reshape(R, C), np.asarray(tc, dtype=np.uint8)


P_FORCE = None           # a list of points, one per layer, or None. A gate sets it to HOLD a calibrated point.
POINT_RULE = "lo"       # "lo" is the rule every result before 2026-12-07 used, "top" is the one the trace asks about


def gemm_point(sa, sw, fmt=FMT, top=24):
    """The point of one GEMM, from the scale codes of its two operands.

    A term with raw exponent sum Y lands at E = Y - P. block_gemm clamps E above 27 and drops E below -21. Two rules
    pick P, and `POINT_RULE` picks the rule:

      lo    P = max(lo, hi - top). The point is the smallest live Y, so nothing falls below it, UNLESS that would put
            the largest term above E = top. Then P rises to hi - top and the smallest terms lose their low bits.
            Measured on three seeds and 31,250 steps each: `lo` decides 100.0 percent of the time in every layer, so
            the quietest block in the layer chooses the point, and one block crossing zero moves it by 14 bits.
      top   P = hi - top. The largest term always sits `top` below the clamp, so P follows the loudest block and the
            same three runs measure a 3 to 5 bit span over the whole run, and the smallest term lands at E between 0
            and 5, well above the drop bound.

    24 keeps three bits of room under the clamp, and 49 blocks of 2304 * 49 * 2^24 stay under the 2^47 of the
    accumulator. The point is recomputed every step from the codes, because the weights of a run from scratch grow.
    """
    ea = scale_exponents(sa, fmt)
    ew = scale_exponents(sw, fmt)
    la = ea[np.asarray(sa) != 0]
    lw = ew[np.asarray(sw) != 0]
    if la.size == 0 or lw.size == 0:
        return None
    lo = int(la.min()) + int(lw.min())
    hi = int(la.max()) + int(lw.max())
    if POINT_RULE == "top":
        return hi - top
    return max(lo, hi - top)


# ------------------------------------------------------------------------------------ the forward pass
def forward_fp4(x, p_in, store, rot=True, fmt=FMT):
    """The FP4 forward pass from the store. Returns one cache per layer.

    Per layer: rotate the input (L8 `hadv`), encode it in 1D blocks of 16 along K with the nearest scale and the
    nearest payload (ADR-032, ADR-034), run the block GEMM at its own point, add the bias, rectify. The bias is
    held at its own fixed point `pb` and is moved to the GEMM point when it is added.
    """
    a = np.asarray(x, dtype=np.int64)
    pa = int(p_in)
    caches = []
    for i, lay in enumerate(store):
        if rot:
            a, pa = rot_fwd(a), pa - 2
        a, pa = fit_bits(a, pa)
        ac, asc, _ = encode_blocks(a, pa, "nearest", fmt)
        # A held point is the calibration experiment: the host decides P and the datapath uses it unchanged.
        P = int(P_FORCE[i]) if P_FORCE is not None else gemm_point(asc, lay["ws"], fmt)
        if P is None:
            raise RuntimeError(f"layer {i}: no live block in the input or in the weights")
        acc, ovf, nan = block_gemm.block_gemm(ac, asc, lay["wc"], lay["ws"], P, fmt)
        if ovf.any() or nan.any():
            raise RuntimeError(f"layer {i}: {int(ovf.sum())} saturated, {int(nan.sum())} NaN")
        z = acc + shift_rn(lay["b"], int(lay["pb"]) - P)[None, :]
        caches.append({"pa": pa, "ac": ac, "asc": asc, "P": P, "z": z})
        a, pa = np.maximum(z, 0), P
    return caches


def evaluate(x, y, p_in, store, rot=True, fmt=FMT, chunk=2000):
    """The deployed test accuracy, FP4 store and FP4 activations, in HUNDREDTHS of a point, as an integer."""
    n = x.shape[0]
    right = 0
    for lo in range(0, n, chunk):
        c = forward_fp4(x[lo:lo + chunk], p_in, store, rot, fmt)
        right += int((c[-1]["z"].argmax(axis=1) == y[lo:lo + chunk]).sum())
    return (10000 * right) // n


# ------------------------------------------------------------------------------------ the backward pass
def backward_fp4(caches, store, y, rng, rot=True, fmt=FMT):
    """The backward pass of `l3.backward_l3`, cell DAW, 16 by 16 tiles, drawn payloads, scale rounded up.

    Per layer, from the last back to the first:
      dZ        the loss gradient, tiled ONCE and used by both GEMMs below (ADR-033)
      dW        A^T dZ, A the forward-quantized input of the layer, tiled again with a drawn payload
      db        the column sum of the unrounded dZ, exact, as the ladder does
      dA        dZ W^T, W the store tiled with a drawn payload, then the rotation undone, then the rectifier
    Every operand is encoded at its own point and every GEMM runs at its own point. A gradient carries its point
    with it, so no gradient is ever shifted to another tensor's point and truncated.
    """
    M, bias, off = fields_of(fmt)
    last = caches[-1]
    # THE LOGITS AT THEIR TRUE SCALE. A logit z at the point P is the real number z 2^(P - OFFSET) nats, so in Q16
    # nats it is z 2^(P - OFFSET + 16). Nothing is normalised and no spread is chosen: the softmax sees the
    # network's own logits with sixteen fraction bits, as the float softmax of the ladder does.
    zq = shift_rn(last["z"], int(last["P"]) - off + 16)
    p, dz, loss_q24, stats = fixp_softmax.softmax_ce_int(zq, y, frac=16)
    pdz = off - fixp_softmax.Q                     # dz is Q30, the real number dz 2^-30, so its point is OFFSET - 30
    out = [None] * len(store)
    for i in range(len(store) - 1, -1, -1):
        lay, c = store[i], caches[i]
        n_out = np.asarray(lay["wc"]).shape[1]
        gb, pgb = fit_bits(np.asarray(dz, dtype=np.int64).sum(axis=0), pdz)
        dz, pdz = fit_bits(dz, pdz)
        zc, ztc = encode_tiles(pad16(dz), pdz, rng, "up", fmt)
        # The input of this layer as the forward pass quantized it, decoded and tiled for the weight gradient.
        PA = decode_point(c["asc"], fmt)
        A = decode(c["ac"], np.repeat(c["asc"], BLOCK, axis=1), PA, fmt)
        atc_codes, atc = encode_tiles(A, PA, rng, "up", fmt)
        sa = np.repeat(np.ascontiguousarray(atc.T), BLOCK, axis=0)          # (K, B/16): blocks along the batch
        sw = np.repeat(ztc, BLOCK, axis=1)                                   # (B/16, Npad)
        pg = gemm_point(sa, sw, fmt)
        if pg is None:
            dw, pg = np.zeros((A.shape[1], n_out), dtype=np.int64), 0
        else:
            dw, ovf, _ = block_gemm.block_gemm(np.ascontiguousarray(atc_codes.T), sa, zc, sw, pg, fmt)
            if ovf.any():
                raise RuntimeError(f"layer {i} dW: {int(ovf.sum())} saturated")
            dw = dw[:, :n_out]
        dw, pg = fit_bits(dw, pg)
        out[i] = {"g": dw, "pg": int(pg), "gb": gb, "pgb": int(pgb)}
        if i == 0:
            break
        PW = decode_point(lay["ws"], fmt)
        W = decode_store(lay["wc"], lay["ws"], PW, fmt)
        wt_codes, wtc = encode_tiles(pad16(W), PW, rng, "up", fmt)
        sa2 = np.repeat(ztc, BLOCK, axis=0)                                  # (B, Npad/16): blocks along N
        sw2 = np.repeat(np.ascontiguousarray(wtc.T), BLOCK, axis=1)          # (Npad/16, K)
        pa2 = gemm_point(sa2, sw2, fmt)
        if pa2 is None:
            da, pa2 = np.zeros((zc.shape[0], W.shape[0]), dtype=np.int64), 0
        else:
            da, ovf, _ = block_gemm.block_gemm(zc, sa2, np.ascontiguousarray(wt_codes.T), sw2, pa2, fmt)
            if ovf.any():
                raise RuntimeError(f"layer {i} dA: {int(ovf.sum())} saturated")
        if rot:
            da, pa2 = rot_bwd(da), pa2 - 2
        dz = np.where(caches[i - 1]["z"] > 0, da, 0)
        pdz = pa2
    return out, int(loss_q24), stats


# ------------------------------------------------------------------------------------ Adam, in integers
B1_Q, B1C_Q = 58982, 6554          # b1 and 1 - b1 in units of 2^-16, the formats approved on 2026-11-26 (intupd)
B2_Q, B2C_Q = 65470, 66            # b2 and 1 - b2 in units of 2^-16
LR_Q, LR_SHIFT = 1049, 20          # lr = 1049 / 2^20 = 1.0004e-3, the ladder's 1e-3
V_BITS = 40                        # the mantissa of the exact second moment, per element
E_MAX = 24                         # r = 1/sqrt(v) never above 2^24: the clamp that stands for eps (L10b)
INJ_LEVELS = 64                    # the injection bound in payload levels, spec 5.10 (v0.17)
NEG = -(1 << 40)                   # the exponent of a zero term, below every real one


class AdamClock:
    """The two per-step scalars of the bias-corrected Adam, as Python integers. One multiply per step each.

        CT_t = lr sqrt(1 - b2^t) / (1 - b1^t)          in Q40     the step is CT_t m / sqrt(v)
        A_t  = (1 - b1^t)(1 - 1/b1) / (lr sqrt(1 - b2^t))   in Q20, negative   the injection is A_t sqrt(v) e

    These are the two constants of `intupd.step_constant` and `intupd.inject_constant`, computed with integers in
    Q64 instead of floats. b1^t and b2^t are carried in Q64 and multiplied by the Q16 constants once per step.
    """

    def __init__(self):
        self.t = 0
        self.p1 = 1 << 64
        self.p2 = 1 << 64

    def tick(self):
        self.t += 1
        self.p1 = (self.p1 * B1_Q) >> 16
        self.p2 = (self.p2 * B2_Q) >> 16
        omb1 = (1 << 64) - self.p1
        sq = isqrt_int(((1 << 64) - self.p2) << 64)
        ct = (LR_Q * sq << (40 - LR_SHIFT)) // omb1
        at = -(((B1C_Q * omb1) << (20 + LR_SHIFT)) // (B1_Q * LR_Q * sq))
        return ct, at


def wide_sum(terms, R, C):
    """Add terms (mantissa (R, C), exponent (R, C)) into one wide block sum: one exponent per block of 16 rows.

    The block's common exponent sits 60 bits under the largest term of the block, so every aligned term fits in
    60 bits and three of them in 62. A term far under the largest rounds away, which is the arithmetic of a
    float sum. Returns (S (R, C), ec (R/16, C)).
    """
    top = np.full((R // BLOCK, C), NEG, dtype=np.int64)
    for v, e in terms:
        tv = np.where(v != 0, e + bit_length(v), NEG)
        top = np.maximum(top, tv.reshape(R // BLOCK, BLOCK, C).max(axis=1))
    ec = np.where(top > NEG, top - 60, 0)
    ecf = np.repeat(ec, BLOCK, axis=0)
    S = np.zeros((R, C), dtype=np.int64)
    for v, e in terms:
        S = S + np.where(v != 0, shift_rn(v, np.clip(e - ecf, -63, 62)), 0)
    return S, ec


def bfp_round(S, ec, mbits):
    """Store a wide block sum at `mbits` per value: one power of two per block of 16 rows, mantissas within
    +-(2^(mbits-1) - 1), round half to even. This is `l3.quant_state(m, 16)` with a power of two for the block
    step instead of amax / 32767, so the block maximum sits between 16384 and 32767 and not exactly at 32767."""
    R, C = S.shape
    A = np.abs(S).reshape(R // BLOCK, BLOCK, C).max(axis=1)
    s = np.maximum(bit_length(A) - (mbits - 1), 0)
    q = rhe_shift(S, np.repeat(s, BLOCK, axis=0))
    over = np.abs(q).reshape(R // BLOCK, BLOCK, C).max(axis=1) > (1 << (mbits - 1)) - 1
    s = s + over
    q = rhe_shift(S, np.repeat(s, BLOCK, axis=0))
    return q, ec + s


def m_ema(mm, me, g, eg):
    """m = b1 m + (1 - b1) g, exact, as a wide block sum. `me` is the block exponent of the stored m, `eg` the
    real exponent of the gradient, which is its point minus OFFSET."""
    check_bits("the gradient", g, 47)
    R, C = mm.shape
    return wide_sum([(B1_Q * mm, np.repeat(me, BLOCK, axis=0) - 16),
                     (B1C_Q * np.asarray(g, dtype=np.int64), np.full((R, C), int(eg) - 16, dtype=np.int64))], R, C)


def v_norm(S, ec):
    """A positive integer and its exponent to the per-element form of v: a V_BITS mantissa, or zero."""
    bl = bit_length(S)
    vm = shift_rn(S, V_BITS - bl)
    carry = vm >= (1 << V_BITS)
    vm = np.where(carry, vm >> 1, vm)
    ve = ec + bl - V_BITS + carry
    return np.where(S == 0, 0, vm), np.where(S == 0, 0, ve)


def v_ema(vm, ve, g, eg):
    """v = b2 v + (1 - b2) g^2 per element, exact to 40 bits. g is cut to its top 23 bits before the square, the
    width of a float32 mantissa, so the square fits in int64."""
    ag = np.abs(np.asarray(g, dtype=np.int64))
    s = np.maximum(bit_length(ag) - 23, 0)
    gn = shr_rn(ag, s)
    t2 = B2C_Q * gn * gn
    e2 = 2 * (int(eg) + s) - 16
    t1 = B2_Q * vm
    e1 = ve - 16
    tp1 = np.where(t1 != 0, e1 + bit_length(t1), NEG)
    tp2 = np.where(t2 != 0, e2 + bit_length(t2), NEG)
    # THE LARGER OF THE OLD VALUE AND THE NEW ONE, which is the running maximum of the stored form. It is exact,
    # because each side is a single term: the block exponent is that term's own exponent minus its width.
    top = np.maximum(tp1, tp2)
    zero = top == NEG
    t_hi = np.where(tp1 >= tp2, t1, t2)
    e_hi = np.where(tp1 >= tp2, np.where(t1 != 0, e1, NEG), e2)
    w_hi = np.where(tp1 >= tp2, bit_length(t1), bit_length(t2))
    t_lo = np.where(tp1 >= tp2, t2, t1)
    e_lo = np.where(tp1 >= tp2, e2, np.where(t1 != 0, e1, NEG))
    ec = top - 60
    S = shift_rn(t_hi, np.clip(e_hi - ec, -63, 62)) + shift_rn(t_lo, np.clip(e_lo - ec, -63, 62))
    S = np.where(zero, 0, S)
    return v_norm(S, np.where(zero, 0, ec))


def v_store_r6(vm, ve):
    """The stored form of v, rung L7d `r6`: r = 1/sqrt(v) on a 6-bit half-octave grid under the block maximum of r.

    Half an octave on r is one octave on v, so the stored v is a power of two: v_q = 2^L, L = rint(log2 v). The
    block window of `l3.quant_state_log_r` keeps codes 1 to 63 under E = ceil(log2 max r) = -floor(log2 vmin / 2),
    which is L between -2E and 62 - 2E. The lower bound can never bind, so only the upper one is applied.
    Exact zeros keep code 0, as in the ladder.
    """
    R, C = vm.shape
    nz = vm != 0
    k = bit_length(vm) - 1
    fl = ve + k                                                  # floor(log2 v)
    L = fl + (vm > (SQRT2_Q62 >> np.clip(62 - k, 0, 62)))        # rint(log2 v)
    big = 1 << 50
    flmin = np.where(nz, fl, big).reshape(R // BLOCK, BLOCK, C).min(axis=1)
    two_e = -2 * (flmin // 2)
    Lq = np.minimum(L, np.repeat(62 - two_e, BLOCK, axis=0))
    return np.where(nz, 1 << (V_BITS - 1), 0), np.where(nz, Lq - (V_BITS - 1), 0)


def v_pow_half(vm, ve, sign):
    """v^(sign/2) for v > 0, as a Q30 mantissa in [2^29, 2^30] and an exponent. sign -1 gives r = 1/sqrt(v), +1
    gives sqrt(v). log2 v comes from the gated `log2_q24`, the power of two from the gated `exp_neg`."""
    L24 = fixp_softmax.log2_q24(np.maximum(vm, 1)) + np.left_shift(ve, 24)
    y = (int(sign) * L24) // 2
    I = y >> 24
    f = y - np.left_shift(I, 24)
    mant = fixp_softmax.exp_neg(((1 << 24) - f) >> 8)
    # THE EXPONENT IS I - 29, NOT I - 30. `exp_neg((2^24 - f) >> 8)` is 2^(f_frac - 1) in Q30, so the mantissa is
    # 2^(f_frac + 29) and r = mant 2^(I - 29). One octave here is a factor of two on every step: measured, the step
    # came out at 0.5000035 of the float rule with the sign right in every element.
    return mant, I - 29


M_TOP = 36                                  # bits kept of m under its block's top: 12 below a float32's 24
R_TOP = 30                                  # bits kept of v under its block's top


def adam_delta(S, ec, vm, ve, ct, P, fmt=FMT):
    """The Adam step CT_t m / sqrt(v), as a BLOCK SUM: a mantissa (R, C) and one real exponent per block, plus the
    count of clamp hits. Move it to a point with `step_at`.

    THE DERIVATION, because this is where the loop was dying. Write every value as a mantissa times a power of two:

        m   = S  2^ec          S is the wide block sum, ec its unit exponent
        r   = rm 2^re          rm is Q30 from v_pow_half
        CT  = ct 2^-40         ct is Q40 from AdamClock
        step = m r CT = S rm ct 2^(ec + re - 40)

    THE PRODUCT MUST BE STAGED, or int64 overflows. m keeps 32 bits, r keeps 6, CT keeps 20, and the shifts are
    placed so that no product passes 2^38:

        mn2 = S 2^-a      a = max(bits(S) - 32, 0)        the value is mn2 2^(ec + a)
        rm2 = rm 2^-24                                    the value is rm2 2^(re + 24), 6 bits
        ct2 = ct 2^-20                                    the value is ct2 2^-20
        comb = ((mn2 rm2) 2^-20) ct2                      <= 2^38
        step = comb 2^(ec + a + re + 24 - 20 - 20)  ... and 24 - 20 - 20 = -16, so e = ec + a + re - 16

    Six bits of r is 1.5 percent relative, and the stored r is already a half octave grid, which is 19 percent.
    Twenty bits of CT_t is 1 part in a million. THIRTY TWO BITS OF m IS THE REAL CONSTRAINT, and it is 2^-32 of
    the block's top, four octaves finer than a payload level.
    """
    _, _, off = fields_of(fmt)
    live = (S != 0) & (vm != 0)
    # A CUT AND ITS EXPONENT MOVE TOGETHER. Cutting X right by k and raising its exponent by k keeps the value,
    # so every cut below is paired: k1 on m, k2 on r, k3 on CT_t. My first version applied a fixed cut to a
    # mantissa that was already small, and the product became zero.
    k1 = np.maximum(bit_length(S) - 32, 0)
    mn2 = shr_rn(S, k1)                                          # <= 2^32
    rm, re = v_pow_half(vm, ve, -1)
    # v = vm 2^ve with vm in [2^39, 2^40), so log2 v = ve + 39.x and log2 r = -(ve + 39)/2. The clamp stands for
    # eps and compares THAT exponent. My first version left the 39 out and the clamp fired on every element.
    hot = live & ((-ve - 39) // 2 >= E_MAX)
    rm = np.where(hot, np.int64(1) << 30, rm)
    re = np.where(hot, np.int64(E_MAX - 30), re)
    k2 = 24
    rm2 = shr_rn(rm, k2)                                         # 6 bits
    k3 = 20
    ct2 = int(ct) >> k3                                          # 18 bits
    comb = mn2 * rm2 * ct2                                       # <= 32 + 6 + 18 = 56 bits
    e2 = np.repeat(ec, BLOCK, axis=0) + k1 + re + k2 - 40 + k3
    # THE WINDOW IS MINUS 96 TO PLUS 80, AND IT IS A COUNTER, NOT AN EXCEPTION. Three runs walked past it: minus 91,
    # then minus 97, and a raise stops a whole training run for one element. A step of 2^-97 in the real units, at a
    # point of 30 with an offset of 68, is 2^-59 of one unit of the store, so it CANNOT move a weight and the
    # arithmetic is not wrong. The rule of this project is that a silent clip is a lie, and a clip WITH a counter is
    # not silent: the loop already reports `r clamp hits` and `injection clips`, so this is the third counter of the
    # same kind and it appears in the same line.
    step_clip = np.zeros(comb.shape, dtype=bool)
    step_clip[live] = (e2[live] < -96) | (e2[live] > 80)
    STEP_CLIP[0] += int(step_clip.sum())
    e2 = np.clip(e2, -96, 80)
    eb = e2.reshape(S.shape[0] // BLOCK, BLOCK, S.shape[1]).max(axis=1)
    Sd = shr_rn(comb, np.repeat(eb, BLOCK, axis=0) - e2)
    Sd = np.where(live, Sd, 0)
    check_bits("the Adam step", Sd, 61)
    return Sd, eb, int(hot.sum())


def step_at(d_blocks, p_target, fmt=FMT):
    """A block sum moved to the point `p_target` and returned as an integer at that point.

    AN INTEGER AT THE POINT P IS THE REAL NUMBER TIMES 2^(OFFSET - P). That is the definition `decode` uses and it
    is the opposite of what I wrote here twice. A value S at the real exponent ed is the number S 2^ed, so the
    integer at P is S 2^(ed + OFFSET - P). With the sign the wrong way round the step came out 2^(2 (OFFSET - P))
    too small, which is 2^76 for a layer at P = 30, and every step rounded to zero without an error.
    """
    _, _, off = fields_of(fmt)
    S, ed = d_blocks
    return shift_rn(S, np.clip(np.repeat(ed, BLOCK, axis=0) + off - int(p_target), -63, 62))


def inject(S, ec, vm, ve, err, P, at, ws_new, fmt=FMT):
    """Error compensation, ADR-036, arXiv 2601.22101 Algorithm 3 line 7: m += A_t sqrt(v) e.

    e = target - stored is the part of this step that the FP4 grid could not hold, at the point P. It goes into
    the momentum, so the next steps apply it, and no residual tensor exists. The bound of spec 5.10 clips e at 64
    payload levels of the block the weight now sits in, as a guard against a runaway only. Returns the new wide
    sum and the count of clipped errors.
    """
    _, _, off = fields_of(fmt)
    R, C = S.shape
    bnd = INJ_LEVELS * payload_level_at(ws_new, P, fmt)
    e = np.clip(np.asarray(err, dtype=np.int64), -bnd, bnd)
    clipped = int((e != err).sum())
    live = (vm != 0) & (e != 0)
    sq, se = v_pow_half(vm, ve, +1)
    sn = np.maximum(bit_length(e) - 24, 0)
    en = shr_rn(e, sn)
    p2 = shr_rn(en * sq, 24) * int(at)
    e2 = (int(P) - off) + sn + se + 24 - 20
    S2, ec2 = wide_sum([(S, np.repeat(ec, BLOCK, axis=0)), (np.where(live, p2, 0), e2)], R, C)
    return S2, ec2, clipped


# ------------------------------------------------------------------------------------ the store update
def store_project(wc, ws, dw, P, rng, fmt=FMT):
    """Move the store by the step and put it back on the FP4 grid, the `to_store` of the ladder.

    The target is the decoded store minus the step, exact at the point P. It is encoded again from scratch: one
    scale per block of 16 along K from the block's own maximum, the nearest scale (ADR-032), and a DRAWN payload
    (L6d, ADR-035), so the scale follows the weight and a step smaller than one payload gap survives in
    expectation. `rng` None takes the nearest payload, which is arm `none` of L6. Returns the new codes and the
    error e = target - stored at P, which the injection carries.
    """
    target = decode_store(wc, ws, P, fmt) - np.asarray(dw, dtype=np.int64)
    check_bits("the store target", target, 46)
    codes_t, sc_t = encode_blocks_sr(np.ascontiguousarray(target.T), int(P), fmt, rng, "nearest")
    new_wc = np.ascontiguousarray(codes_t.T)
    new_ws = np.ascontiguousarray(sc_t.T)
    return new_wc, new_ws, target - decode_store(new_wc, new_ws, P, fmt)


# ------------------------------------------------------------------------------------ one training step
def new_state(R, C):
    """Zero optimizer state for an (R, C) tensor: m as mantissas plus one exponent per block, v per element."""
    z = np.zeros((R, C), dtype=np.int64)
    return {"mm": z.copy(), "me": np.zeros((R // BLOCK, C), dtype=np.int64), "vm": z.copy(), "ve": z.copy()}


def bias_column(b):
    """A bias vector as a (16k, 1) column, padded with zeros, so the block-of-16 state code serves it too."""
    b = np.asarray(b, dtype=np.int64)
    n = b.shape[0]
    pad = (-n) % BLOCK
    return np.concatenate([b, np.zeros(pad, dtype=np.int64)])[:, None]


def train_step(store, opt, xb, yb, p_in, clock, rngs, cfg, fmt=FMT):
    """One step of the measured loop, in integers. Order of `l3.train_l3`: forward, backward, m and v, step,
    store projection, injection, state quantization. Returns (loss in Q24, counters)."""
    M, bias, off = fields_of(fmt)
    ct, at = clock.tick()
    caches = forward_fp4(xb, p_in, store, cfg["rot"], fmt)
    grads, loss, stats = backward_fp4(caches, store, yb, rngs["back"], cfg["rot"], fmt)
    cnt = {"clamp": 0, "inj_clip": 0}
    for i, lay in enumerate(store):
        g, st = grads[i], opt[i]
        eg = g["pg"] - off
        S, ec = m_ema(st["mm"], st["me"], g["g"], eg)
        vm, ve = v_ema(st["vm"], st["ve"], g["g"], eg)
        P = decode_point(lay["ws"], fmt)
        Sd, ed, hot = adam_delta(S, ec, vm, ve, ct, P, fmt)
        cnt["clamp"] += hot
        dw = step_at((Sd, ed), P, fmt)
        wc, ws, err = store_project(lay["wc"], lay["ws"], dw, P, rngs["store"] if cfg["draw"] else None, fmt)
        if cfg["eco"]:
            S, ec, nclip = inject(S, ec, vm, ve, err, P, at, ws, fmt)
            cnt["inj_clip"] += nclip
        st["mm"], st["me"] = bfp_round(S, ec, cfg["m_bits"])
        st["vm"], st["ve"] = v_store_r6(vm, ve) if cfg["r6"] else (vm, ve)
        lay["wc"], lay["ws"] = wc, ws
        # The bias: Adam on a register at accumulator width, no FP4, no injection, wide state, as the ladder does.
        sb = opt[len(store) + i]
        gb = bias_column(g["gb"])
        egb = g["pgb"] - off
        Sb, ecb = m_ema(sb["mm"], sb["me"], gb, egb)
        vmb, veb = v_ema(sb["vm"], sb["ve"], gb, egb)
        Sdb, edb, _hot = adam_delta(Sb, ecb, vmb, veb, ct, lay["pb"], fmt)
        db = step_at((Sdb, edb), lay["pb"], fmt)
        lay["b"] = np.asarray(lay["b"], dtype=np.int64) - db[:lay["b"].shape[0], 0]
        sb["mm"], sb["me"] = bfp_round(Sb, ecb, 40)
        sb["vm"], sb["ve"] = vmb, veb
    return loss, cnt


# ------------------------------------------------------------------------------------ the rung ladder
# Each rung is the one above it plus one mechanism, as the ladder measured them. Every key is a switch of
# `train_step`. The rungs below L6 keep a float master weight in the ladder, and a float master is exactly what
# this loop exists to remove, so they are not rungs of it. L9 is a choice of optimizer whose measured winner is
# Adam, so it adds nothing to the configuration. L10a is the draw source, measured equal across five sources, and
# this loop draws 16 bits from numpy's PCG64. L10b is the integer arithmetic, which is this whole section. L11 is
# the continual learning mode, which holds lr and the bias correction during a new task: a run from scratch has no
# second task, so for pretraining L11 is L10b. These four are named so the gap cannot be mistaken for a result.
RUNGS = {
    "L6none": {"draw": 0, "eco": 0, "m_bits": 40, "r6": 0, "rot": 0,
               "adds": "no float master: Adam moves the decoded store, nearest payload, no compensation (L6 none)"},
    "L6d":    {"draw": 1, "eco": 0, "m_bits": 40, "r6": 0, "rot": 0,
               "adds": "the store payload is DRAWN, so a step under one gap survives in expectation (L6d, ADR-035)"},
    "L7a":    {"draw": 1, "eco": 1, "m_bits": 40, "r6": 0, "rot": 0,
               "adds": "the store error goes into m, error compensation, no residual tensor (L7a, ADR-036)"},
    "L7c":    {"draw": 1, "eco": 1, "m_bits": 16, "r6": 0, "rot": 0,
               "adds": "m stored at 16 bits per value, one power of two per block of 16 (L7b, L7c)"},
    "L7d":    {"draw": 1, "eco": 1, "m_bits": 16, "r6": 1, "rot": 0,
               "adds": "v stored as r = 1/sqrt(v) on the 6-bit half-octave grid (L7d r6, the L10b configuration)"},
    "L8":     {"draw": 1, "eco": 1, "m_bits": 16, "r6": 1, "rot": 1,
               "adds": "the random-sign Hadamard on every forward activation along K (L8 arm hadv)"},
}
RUNGS["full"] = dict(RUNGS["L8"], adds="L8 plus L9 Adam, L10a 16-bit draws, L10b integers: every measured mechanism")


def rung_settings(name):
    if name not in RUNGS:
        raise SystemExit(f"fixp_train: unknown rung {name}, choose one of {sorted(RUNGS)}")
    return RUNGS[name]


# ------------------------------------------------------------------------------------ host: data, init, the loop
def load_xy(dataset):
    """The data as integers, the form the export path and logit_shift_probe.py read. MNIST comes as the raw pixel
    shifted by P_IN_MARGIN, MNIST-1D as round(x 2^16). This is the LOADER, not the datapath."""
    if dataset == "mnist":
        Xtr, ytr = mnist.get_x_y_train(mnist.DATA)
        Xte, yte = mnist.get_x_y_test(mnist.DATA)
        return input_int(Xtr), np.asarray(ytr).astype(np.int64), input_int(Xte), np.asarray(yte).astype(np.int64)
    if dataset == "mnist1d":
        Xtr, ytr = mnist1d.get_x_y_train(mnist1d.DATA)
        Xte, yte = mnist1d.get_x_y_test(mnist1d.DATA)

        def to_int(x):
            v = np.asarray(x, dtype=np.float64) * 65536.0
            r = np.rint(v)
            if np.max(np.abs(v - r)) > 0.5:
                raise ValueError("the MNIST-1D loader cannot lose more than half a unit")
            return r.astype(np.int64)
        return to_int(Xtr), np.asarray(ytr).astype(np.int64), to_int(Xte), np.asarray(yte).astype(np.int64)
    raise SystemExit(f"fixp_train: unknown dataset {dataset}")


def load_train(dataset, fmt=FMT):
    """The training data as integers and the point they sit at, with the INPUT SCALE OF THE LADDER.

    MNIST: the ladder trains on pixel / 255 (mnist.py). Here the pixel integer sits at the point OFFSET - 8, which
    is pixel / 256, the nearest power of two, 0.4 percent under the ladder's scale. MNIST-1D: round(x 2^16) at the
    point OFFSET - 16, which is the float data to sixteen fraction bits.
    """
    _, _, off = fields_of(fmt)
    Xtr, ytr, Xte, yte = load_xy(dataset)
    if dataset == "mnist":
        return Xtr >> P_IN_MARGIN, ytr, Xte >> P_IN_MARGIN, yte, off - 8
    return Xtr, ytr, Xte, yte, off - 16


PB_FRAC = 48                       # the bias sits at the point OFFSET - 48: one unit is 2^-48


def init_store(seed, width, rng, fmt=FMT):
    """The init EXPORTER: the ladder's He-normal init (model.init_params, float32, the same seed), projected onto
    the FP4 store once, as `l3.train_l3` does before the first step. Weights in 1D blocks of 16 along K, nearest
    scale, drawn payload when `rng` is given. The bias starts at zero at its own point."""
    import model
    _, _, off = fields_of(fmt)
    p = model.init_params(seed, dtype=np.float32, width=width)
    store = []
    for k in ("1", "2", "3"):
        W = np.asarray(p["W" + k], dtype=np.float64)
        e = int(np.ceil(np.log2(np.abs(W).max())))
        P0 = off - 36 + e
        Wi = np.rint(W * 2.0 ** (off - P0)).astype(np.int64)
        codes_t, sc_t = encode_blocks_sr(np.ascontiguousarray(Wi.T), P0, fmt, rng, "nearest")
        store.append({"wc": np.ascontiguousarray(codes_t.T), "ws": np.ascontiguousarray(sc_t.T),
                      "b": np.zeros(W.shape[1], dtype=np.int64), "pb": off - PB_FRAC})
    return store


def run_train(args):
    """The host loop: the ladder's batches (one shuffle per epoch from default_rng(seed)), the step, the report."""
    t0 = time.time()
    cfg = rung_settings(args.rung)
    Xtr, ytr, Xte, yte, p_in = load_train(args.dataset)
    if args.test:
        Xte, yte = Xte[:args.test], yte[:args.test]
    shuffle = np.random.default_rng(args.seed)
    rngs = {"back": np.random.default_rng([args.seed, 1]), "store": np.random.default_rng([args.seed, 9])}
    store = init_store(args.seed, args.width, rngs["store"] if cfg["draw"] else None)
    opt = [new_state(*np.asarray(lay["wc"]).shape) for lay in store]
    opt += [new_state(bias_column(lay["b"]).shape[0], 1) for lay in store]
    clock = AdamClock()
    print(f"FIXP_TRAIN {args.dataset} seed {args.seed} width {args.width} rung {args.rung}: {cfg['adds']}")
    print(f"FIXP_TRAIN switches draw={cfg['draw']} eco={cfg['eco']} m_bits={cfg['m_bits']} r6={cfg['r6']} "
          f"rot={cfg['rot']} batch={args.batch} epochs={args.epochs} test={Xte.shape[0]}", flush=True)
    acc0 = evaluate(Xte, yte, p_in, store, cfg["rot"])
    print(f"FIXP_TRAIN step 0 accuracy {acc0 / 100.0:.2f}", flush=True)
    hist = {"acc": [], "step": [], "loss": [], "clamp": 0, "inj_clip": 0}
    step = 0
    n = Xtr.shape[0]
    done = False
    for epoch in range(args.epochs):
        idx = np.arange(n)
        shuffle.shuffle(idx)
        losses = []
        for start in range(0, n, args.batch):
            b = idx[start:start + args.batch]
            loss, cnt = train_step(store, opt, Xtr[b], ytr[b], p_in, clock, rngs, cfg)
            losses.append(loss)
            hist["clamp"] += cnt["clamp"]
            hist["inj_clip"] += cnt["inj_clip"]
            step += 1
            if args.every and step % args.every == 0:
                acc = evaluate(Xte[:10000], yte[:10000], p_in, store, cfg["rot"])
                mean_loss = sum(losses[-args.every:]) / min(len(losses), args.every) / 2.0 ** 24
                print(f"FIXP_TRAIN step {step} loss {mean_loss:.4f} accuracy(10k) {acc / 100.0:.2f} "
                      f"seconds {time.time() - t0:.0f}", flush=True)
            if args.steps and step >= args.steps:
                done = True
                break
        acc = evaluate(Xte, yte, p_in, store, cfg["rot"])
        hist["acc"].append(acc / 100.0)
        hist["step"].append(step)
        hist["loss"].append(sum(losses) / max(len(losses), 1) / 2.0 ** 24)
        print(f"FIXP_TRAIN epoch {epoch + 1} step {step} accuracy {acc / 100.0:.2f} "
              f"loss {hist['loss'][-1]:.4f} seconds {time.time() - t0:.0f}", flush=True)
        if done:
            break
    print(f"FIXP_TRAIN counters: r clamp hits {hist['clamp']}, injection clips {hist['inj_clip']}, "
          f"step clips {STEP_CLIP[0]}, floats in the datapath {len(FLOAT_SEEN)}")
    name = f"fixp_train_{args.dataset}_w{args.width}_{args.rung}_s{args.seed}.json"
    with open(os.path.join(OUT, name), "w") as f:
        json.dump({"dataset": args.dataset, "seed": args.seed, "width": args.width, "rung": args.rung,
                   "cfg": {k: v for k, v in cfg.items() if k != "adds"}, "batch": args.batch,
                   "acc0": acc0 / 100.0, "history": hist, "seconds": time.time() - t0}, f, indent=2)
    print(f"FIXP_TRAIN done in {time.time() - t0:.0f} s, wrote out/{name}")
    return 0


def scratch_weights(shapes, seed):
    """The uniform init of the old loop, kept for logit_shift_probe.py only. The training loop uses He normal."""
    rng = np.random.default_rng(seed)
    Ws, bs = [], []
    for (K, N) in shapes:
        lim = 1.0 / float(max(K, 1)) ** 0.5
        Ws.append(rng.uniform(-lim, lim, size=(K, N)))
        bs.append(np.zeros(N))
    return Ws, bs


def build_store(Ws, bs, pits, fmt=FMT):
    """The EXPORTER of a float-trained model: real weights in, the FP4 store at the calibrated points out. Used by
    export_store.py. It is not the training store, which init_store builds."""
    store = []
    for W, b, p in zip(Ws, bs, pits):
        Wi = to_acc(W, p, fmt)
        wc, ws, _ = encode_blocks_t(Wi, p, "nearest", fmt)
        store.append({"wc": wc, "ws": ws, "b": to_acc(b, p, fmt), "p": int(p)})
    return store


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--forward", action="store_true", help="gate the integer forward pass of a deployed model")
    ap.add_argument("--train", action="store_true", help="train in integers from the ladder's random init")
    ap.add_argument("--dataset", default="mnist1d")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--width", type=int, default=64)
    ap.add_argument("--rung", default="full", help="one of " + ", ".join(RUNGS))
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--steps", type=int, default=0, help="stop after this many steps, 0 runs all epochs")
    ap.add_argument("--batch", type=int, default=128, help="the ladder's batch, a multiple of sixteen")
    ap.add_argument("--every", type=int, default=0, help="report on 10k test samples every this many steps")
    ap.add_argument("--test", type=int, default=0, help="use only the first N test samples, 0 uses all")
    ap.add_argument("--scratch", action="store_true", help="accepted for the old command lines, always true")
    args = ap.parse_args()
    if args.forward:
        return gate_forward(args)
    if args.train:
        return run_train(args)
    print("fixp_train: pass --forward or --train")
    return 0


if __name__ == "__main__":
    sys.exit(main())
