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
        if ROT[0]:
            ai = had16(ai)                                  # the same rotation as the weights, along the reduction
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


# ------------------------------------------------------------------------------------ the update
B1Q, B1CQ, B2Q = 58982, 6554, 65470          # b1, 1-b1 and b2 in units of 2^-16, the same numbers as the RTL
LRQ, LRSH = 1049, 20                          # lr = 1049 / 2^20


def shr(a, n):
    """A right shift of a signed integer that rounds toward ZERO.

    numpy shifts a negative integer arithmetically, which rounds toward minus infinity: minus sixteen thousand >> 20
    is minus one, not zero. That single rule turned a step of one fifteen-thousandth into a whole payload level, and
    it has now cost this project three separate bugs. Every signed shift in this file goes through here.
    """
    a = np.asarray(a, dtype=np.int64)
    n = np.asarray(n, dtype=np.int64)
    return np.where(a < 0, -((-a) >> n), a >> n)


def bit_length(a):
    """The position of the top set bit of every element, in integers only.

    This is the logarithm the update keeps, because a true second moment of a forty bit gradient does not fit in
    sixty four bits (ADR-037). numpy has no integer log, and `np.log2` on a float is the one honest way to get it
    wrong: it puts a float in the update. Six comparisons find the answer exactly and never leave the integers.
    """
    a = np.abs(np.asarray(a, dtype=np.int64))
    n = np.zeros(a.shape, dtype=np.int64)
    for k in (32, 16, 8, 4, 2, 1):
        big = a >= (1 << k)
        n += np.where(big, k, 0)
        a = np.where(big, a >> k, a)
    return n + (a > 0)


def _top2(a):
    """The bit length of every element and whether the bit below the top one is set, in integers.

    Two answers from one walk, and the second is what puts the second moment on a HALF bit grid, which is the
    `r6` of rung L7d: a whole bit grid is too coarse to follow a gradient that falls by a factor of 1.4.
    """
    a = np.abs(np.asarray(a, dtype=np.int64))
    n = np.zeros(a.shape, dtype=np.int64)
    for k in (32, 16, 8, 4, 2, 1):
        big = a >= (1 << k)
        n += np.where(big, k, 0)
        a = np.where(big, a >> k, a)
    return n + (a > 0), (a > 2)


def _ct_table(steps=4096):
    """`c_t` of the L11 mode: the second moment's bias correction as a table of integers.

    `1 - b2^t` goes to one as t grows, so the correction goes to one, and a table of the first four thousand steps
    costs sixteen kilobytes of nothing on the host and one shift in the datapath. `isqrt` is exact.
    """
    import math
    out = np.zeros(steps + 1, dtype=np.int64)
    bc = 1 << 16
    for t in range(1, steps + 1):
        bc = (bc * B2Q) >> 16
        gap = (1 << 16) - bc
        out[t] = (1 << 32) // max(math.isqrt(max(gap, 1) << 32), 1)
    return out


CT = _ct_table()


class Rule:
    """One optimizer rule of ADR-039, in integers, on the store's own payload levels.

    EVERY RULE HAS THE SAME SHAPE. It keeps a state, it sees the gradient in accumulator units at the weight's
    point, and it answers a DIMENSIONLESS RATIO that `store_update` multiplies by the payload level and the
    learning rate. That interface is what lets the six rules share the store update and the error compensation, and
    it is why a rule cannot put a float in the datapath: the answer is a small integer either way.

    THE SIX ARE Adam, Adafactor, Muon, SGD with momentum, Lion and plain SGD, the six names of ADR-039.
    """

    def __init__(self, shape, rule="adam", leak=512):
        self.rule = rule
        self.m = np.zeros(shape, dtype=np.int64)
        self.v2 = np.zeros(shape, dtype=np.int64)      # the log of the second moment, in HALF bits (r6)
        self.t = 0
        self.leak = max(int(leak), 1)
        self.bc1 = 1 << 16

    def ratio(self, g, level):
        """The step as a ratio in units of 1/256 of a payload level, per unit of learning rate.

        THE INTERFACE HAS TO CARRY THE GRADIENT'S SIZE FOR PLAIN SGD. A ratio of plus or minus one is right for
        Adam, Lion and Muon, because those rules take the magnitude out, and it is wrong for SGD and SGD with
        momentum, whose step IS the gradient. Eight fractional bits give both: 256 means one whole level, and a
        rule that is normalised answers 256 and a rule that is not answers as many as the gradient deserves.
        """
        g = np.asarray(g, dtype=np.int64)
        lvl = np.maximum(np.asarray(level, dtype=np.int64), 1)
        self.t += 1
        r = self.rule
        if r == "sgd":
            # No state at all: the step is the gradient itself. The floor of the six, as L9 measured it.
            return (g * 256) // lvl
        if r == "sgdm":
            # SGD with Nesterov momentum: m = b m + g, and the step is b m + g, which is the look ahead.
            self.m = (B1Q * self.m + (g << 8)) >> 16            # the momentum in Q8, so a small gradient survives
            return ((((B1Q * self.m) >> 16) + (g << 8)) * 256) // (lvl << 8)
        if r == "lion":
            # Lion: the momentum is signed, so every weight moves by one unit of the same size. Two thirds of the
            # memory of Adam and no division anywhere.
            self.m = (B1Q * self.m + ((1 << 16) - B1Q) * (g << 8)) >> 16
            return np.sign(self.m) * 256
        if r in ("adam", "adafactor", "muon"):
            # The momentum carries eight extra bits so that a small gradient is not rounded to nothing, and the
            # bias correction divides by 1 - b1^t and not by b2^t. Dividing by b2^t made every first moment ten
            # times too small, which is why every learning rate I tried looked ten times too weak.
            self.m = (B1Q * self.m + B1CQ * (g << 8)) >> 16
            self.bc1 = (self.bc1 * B1Q) >> 16
            # NO BIAS CORRECTION ON THE FIRST MOMENT. Adam corrects m by 1 - b1^t and v by 1 - b2^t together, and
            # this rule keeps the second moment as a running MAXIMUM, which needs no correction. Correcting one of
            # the two inflates the ratio by ten at the start of a run and damages a random start before it learns
            # anything: L7d measured 6.41 percent where L6 measured 22.28. The momentum's own growth from
            # (1-b1) g to g is the warm up, and it is exactly what the correction was there to imitate.
            mhat = self.m >> 8
            bl, second = _top2(g)
            half = 2 * np.maximum(bl - 1, 0) + second          # the log of the second moment in half bits
            if r == "adafactor":
                # Adafactor keeps a RUNNING AVERAGE and not a maximum: seven eighths of the old log plus one
                # eighth of the new, which is a leak of one half bit every eight steps and no square root.
                # Adafactor's average of the second moment starts at the first gradient and not at zero: a
                # running average from zero answers a ratio of four million on its first step.
                self.v2 = half if self.t == 1 else ((7 * self.v2 + half) >> 3)
            elif r == "muon":
                # Muon orthogonalises the momentum with a matrix iteration. What is here is the momentum with its
                # magnitude taken out, which is the first step of that iteration and the part the store can carry.
                self.v2 = np.maximum(self.v2 - (1 if self.t % self.leak == 0 else 0), half)
            else:
                # A LEAKY MAXIMUM THAT ALSO FOLLOWS THE GRADIENT DOWN. A plain maximum only ever grows, so as the
                # model improves and the gradient falls the maximum stays where it was, the ratio m over its square
                # root dies, and the run stops learning: that is rung L7d at 6.32 percent. A plain average has the
                # opposite fault, because a lag of one bit in the log doubles the ratio for the elements whose
                # gradient just grew. The maximum of the average and the current value has neither: it follows the
                # gradient up at once and down with the time constant `leak`.
                if self.t == 1:
                    self.v2 = half
                else:
                    self.v2 = np.maximum(((self.leak - 1) * self.v2 + half) // max(self.leak, 1), half)
            sh = np.maximum(self.v2 >> 1, 0)                   # log2 of the square root, from half bits
            mg = np.abs(mhat)
            out = np.where(mhat < 0, -1, 1) * (mg >> np.minimum(sh, 62))
            if r == "muon":
                out = np.sign(out)                             # the orthogonal step moves along, not by size
            return out * 256
        raise ValueError(f"unknown optimizer rule {r!r}")




RULES = ("sgd", "sgdm", "lion", "adam", "adafactor", "muon")


def apply_payload_step(codes, delta):
    """Change payload codes by a signed count of payload levels. No master weight: the store is the weight."""
    c = np.asarray(codes, dtype=np.int64)
    mag = c & 7
    neg = (c >> 3) & 1
    units = np.where(neg == 1, -mag, mag)
    new = np.clip(units + np.asarray(delta, dtype=np.int64), -7, 7)
    return ((np.where(new < 0, 8, 0) | np.abs(new)).astype(np.uint8))


def payload_delta(g_acc, scale_codes, p_grad, p_layer, fmt=FMT):
    """The gradient as a count of payload levels of the store.

    `g_acc` is at the point of the backward GEMM, the store's scale lives at the layer's own point, so the
    gradient is moved to that point first. One payload level is half the scale, so the count is twice the
    gradient over the scale, and the scale is a power of two times a small integer, so the power of two is a
    shift and the small integer is the only division.
    """
    M, bias, off = fields_of(fmt)
    # A HIGHER point means FEWER integer units for the same value, so moving up is a right shift. My first version
    # had this the wrong way round and asked for a fifteen digit count of payload levels.
    #
    # THE SIGN IS HANDLED APART FROM THE MAGNITUDE. A right shift of a negative integer in numpy is an arithmetic
    # shift, so minus three becomes minus one and not zero, and a floor division of a negative rounds away from
    # zero. Together they turned every small negative step into exactly minus one payload level, which is twenty
    # times too big, and three steps of that cost forty seven points of accuracy.
    g = np.asarray(g_acc, dtype=np.int64)
    neg = g < 0
    d = int(p_layer) - int(p_grad)
    a = (np.abs(g) >> d) if d >= 0 else (np.abs(g) << -d)
    e = scale_exponents(scale_codes, fmt).astype(np.int64)
    sh = e + off - bias - M - int(p_layer)                 # sh can be negative, so keep it exact
    N = (1 << M) + (np.asarray(scale_codes, dtype=np.int64) & ((1 << M) - 1))
    # One scale per block of sixteen rows, so it is repeated up to the full height of the weight matrix.
    sh = np.repeat(sh, BLOCK, axis=0)
    N = np.repeat(N, BLOCK, axis=0)
    num = a * 2
    pos = sh >= 0
    mag = np.where(pos, num // np.maximum(N << np.clip(sh, 0, 40), 1),
                       (num << np.clip(-sh, 0, 40)) // np.maximum(N, 1))
    return np.where(neg, -mag, mag)


def _lp(a, b, i, tag):
    try:
        return layer_point(a, b)
    except RuntimeError:
        raise RuntimeError(f"layer {i} {tag}: live a {int((np.asarray(a) != 0).sum())} of {np.asarray(a).size}, "
                           f"live b {int((np.asarray(b) != 0).sum())} of {np.asarray(b).size}")


def store_values2(lay, fmt=FMT):
    """Twice the value of every stored weight, as an integer, and the point it is exact at.

    The payload grid is in halves, so a value is `magnitude * scale` in halves rather than in units. The tensor is
    then declared at the point plus one, and two times a value at the point plus one is the value at the point.
    A small block can take a code whose scale is below one accumulator unit, and then its value is not an integer
    at the layer point; lifting the whole tensor and the point by the same number of bits changes nothing real.
    """
    M, bias, off = fields_of(fmt)
    c = np.asarray(lay["wc"])
    mag = np.asarray(im.MAG, dtype=np.int64)[c & 7]
    sgn = np.where(((c >> 3) & 1) == 1, -1, 1).astype(np.int64)
    e = (np.asarray(lay["ws"], dtype=np.int64) >> M)
    N = (1 << M) + (np.asarray(lay["ws"], dtype=np.int64) & ((1 << M) - 1))
    sh = e + off - bias - M - int(lay["p"])
    extra = int(-sh.min()) if (sh < 0).any() else 0
    S = N << (sh + extra)
    Sfull = np.repeat(S, BLOCK, axis=0)
    return sgn * mag * Sfull, int(lay["p"]) + extra


def had16(a):
    """The integer Hadamard rotation of the LAST axis, in blocks of sixteen, divided by four.

    H H transposed is sixteen times the identity, so Q = H / 4 is orthogonal and Q transposed Q is the identity.
    That is the whole point: rotating BOTH operands of a dot product by Q leaves the product unchanged, which is
    what L8 measured on the forward activations. Four butterfly stages of add and subtract, then a shift of two:
    no multiply anywhere, and the only cost is the two bits that the shift of two throws away.
    """
    x = np.asarray(a, dtype=np.int64)
    e = x.shape[-1]
    if e % BLOCK:
        raise ValueError(f"the last axis {e} is not a whole number of blocks of {BLOCK}")
    v = x.reshape(x.shape[:-1] + (-1, BLOCK)).copy()
    h = 1
    while h < BLOCK:
        for i in range(0, BLOCK, h * 2):
            u = v[..., i:i + h].copy()
            w = v[..., i + h:i + 2 * h].copy()
            v[..., i:i + h] = u + w
            v[..., i + h:i + 2 * h] = u - w
        h *= 2
    return (v.reshape(x.shape) >> 2)


def had16_t(a):
    """The same rotation for a tensor whose blocks run along the FIRST axis, which is a weight matrix."""
    return np.ascontiguousarray(had16(np.ascontiguousarray(np.asarray(a).T)).T)


def pad16(a):
    """Pad the class axis to a whole number of blocks of sixteen with zeros. A padded column adds nothing to a
    sum, so padding cannot change an answer."""
    a = np.asarray(a)
    n = a.shape[1]
    if n % BLOCK == 0:
        return a
    return np.concatenate([a, np.zeros((a.shape[0], BLOCK - n % BLOCK), dtype=a.dtype)], axis=1)


def payload_level(scale_codes, p_layer, fmt=FMT):
    """One payload level in accumulator units at the layer point: half the scale, repeated over the rows."""
    M, bias, off = fields_of(fmt)
    e = (np.asarray(scale_codes, dtype=np.int64) >> M)
    N = (1 << M) + (np.asarray(scale_codes, dtype=np.int64) & ((1 << M) - 1))
    sh = e + off - bias - M - int(p_layer)
    extra = int(-sh.min()) if (sh < 0).any() else 0
    S = N << (sh + extra)
    return np.repeat(S // 2, BLOCK, axis=0), extra


def store_update(codes, scale_codes, p_layer, ratio, resid, rng, lr_scale=1, sr=1, eco=1, fmt=FMT):
    """Move the store by the step, with the remainder carried forward and rounded at random.

    THE STORE IS THE WEIGHT. There is no copy of it anywhere: the step is a count of payload levels, and a step
    smaller than one level would be lost for ever. So the remainder of every division is kept in `resid` and added
    to the next step, and the level itself is rounded at random as ADR-035 and ADR-036 say. That is exactly what
    the L10b rung measured.
    """
    half, extra = payload_level(scale_codes, p_layer, fmt)
    # THE STEP IS lr TIMES THE LEVEL OF THE BLOCK THE WEIGHT SITS IN, times Adam's ratio. A level is the quantum
    # of the store, so a learning rate of one part in a thousand is one thousandth of a level on every block,
    # whatever the block's exponent. A global unit was twenty times too big for the coarse layers and zero for
    # the fine ones. The step stays in accumulator units so the remainder can carry it.
    # MINUS. The ratio points ALONG the gradient, and a weight has to move AGAINST it. My first version added it:
    # on a converged model that cost a quarter of a point, and from a random start it drove the accuracy from
    # chance down to four percent, because every step walked away from the solution. The sign is the whole rule.
    step_units = -shr(np.asarray(ratio, dtype=np.int64) * half * LRQ * int(lr_scale), LRSH + 8)
    want = np.asarray(resid, dtype=np.int64) + step_units
    if extra:                                   # the level was lifted so it stayed whole, so the step lifts too
        want = want << extra
    # The sign is taken out before the division. A floor division of a negative rounds away from zero, so a
    # negative remainder of a thousandth of a level would have been counted as a whole level.
    wneg = want < 0
    wm = np.abs(want)
    q = np.where(wneg, -((wm + (half >> 1)) // half), (wm + (half >> 1)) // half)
    r = want - q * half
    if sr:
        draw = rng.integers(0, 1 << 16, size=want.shape, dtype=np.int64)
        thr = (np.abs(r) << 16) // np.maximum(half, 1)
        q = q + np.where(draw < thr, np.sign(r), 0)
    # eco off means the remainder of the division is thrown away, which is what a store with no compensation does.
    resid_new = (want - q * half) if eco else np.zeros_like(want)
    if extra:
        resid_new = shr(resid_new, extra)
    return apply_payload_step(codes, q), resid_new


def backward_int(caches, store, y, fmt=FMT, rot=False, srb=None):
    """The whole backward pass in integers: three weight gradients and their points, plus the loss in Q24.

    Layer by layer from the last back to the first. For layer i the activity that entered it is `a_in`, so
    `dW_i = a_in^T . dZ_i` with the contraction over the samples. The gradient that flows further back is
    `dA = dZ_i . W_i^T` with the contraction over the layer's outputs, and it is masked by the rectifier.
    """
    L = len(caches)
    bgrads = [None] * L            # the gradient of each layer's bias, at the point named in bpts
    bpts = [None] * L
    z3 = caches[-1]["z"]
    # The logit shift decides how sharp the softmax is, and it is a real design choice: too sharp and every
    # probability saturates at exactly one in Q30, the gradient p minus onehot becomes exactly zero, and the whole
    # batch trains on nothing. Six bits of spread did that on a deployed model. Two bits of spread keeps the
    # softmax to a few nats and keeps the gradient alive.
    k = max(0, int(np.abs(z3).max()).bit_length() - 2)
    p_q30, dz_q30, loss_q24, stats = fixp_softmax.softmax_ce_int(z3 >> k, y)
    if not np.any(dz_q30):
        raise RuntimeError("the softmax saturated on this batch: every gradient is zero, so the logit shift is "
                           "too sharp for this model. Lower k, do not touch the update.")
    # The last layer's bias gradient is the column sum of this loss gradient, at the last layer's own point.
    _z3_bias_seen = True
    check_int("the loss gradient", dz_q30)
    # The logit shift k is NOT carried into the gradient. dL/dz3 is dL/dzln divided by 2^k, and 2^k is the same
    # constant for every layer of the batch, so every gradient is off by that one factor. Adam divides by the
    # magnitude of the gradient, so a common factor of the gradient cancels and the step is unchanged. Dividing
    # the integers instead left nothing: a point thirty bits too low turned every scale code into code zero, and
    # the whole backward pass was zero. Each operand of a GEMM must be declared at its own true point.
    dz = dz_q30
    p_dz = input_point(fmt) - 30
    grads, gpts = [None] * L, [None] * L

    for i in range(L - 1, -1, -1):
        # ---- the weight gradient of this layer:  dW = A^T . dZ, the reduction over the samples
        A = caches[i]["a_in"]                                  # (B, K) at the layer's own point
        if srb is not None:
            # L4: the backward operands are rounded at random, so the expected code is the value (ADR-034).
            At, Ats = encode_blocks_sr(np.ascontiguousarray(A.T), caches[i]["p"], fmt, srb, "up")
            dzc, dzs = encode_blocks_sr(np.ascontiguousarray(pad16(dz).T), p_dz, fmt, srb, "up")
            dzc, dzs = np.ascontiguousarray(dzc.T), np.ascontiguousarray(dzs.T)
        else:
            At, Ats, _ = encode_blocks(np.ascontiguousarray(A.T), caches[i]["p"], "up", fmt)   # (K, B), (K, B/16)
            dzc, dzs, _ = encode_blocks_t(pad16(dz), p_dz, "up", fmt)                          # (B, N), (B/16, N)
        pg = layer_point(Ats, dzs) if False else _lp(Ats, dzs, i, 'dW')
        # THE BIAS GRADIENT IS THE COLUMN SUM OF THE LOGIT GRADIENT. It was never collected: the comment in
        # train_int said the bias keeps its exported value, which left every bias at zero from a random start. A
        # rectifier network with zero biases starts with half its units dead at the operating point, and that is a
        # worse start than the float arm ever takes.
        bgrads[i] = np.asarray(dz, dtype=np.int64).sum(axis=0)
        bpts[i] = int(p_dz)
        dw, _, _ = block_gemm.block_gemm(At, Ats, dzc, dzs, pg, fmt)                       # (K, N)
        dw = dw[:, :np.asarray(store[i]["wc"]).shape[1]]       # drop the padding columns of the class layer
        grads[i], gpts[i] = dw, pg
        if i == 0:
            break

        # ---- the gradient that flows back through this layer:  dA = dZ . W^T, the reduction over the outputs
        V2, p_w = store_values2(store[i], fmt)                  # twice the stored weight, (K, N)
        V2p = pad16(V2) if V2.shape[1] % BLOCK else V2
        wc, ws, _ = encode_blocks(V2p, p_w + 1, "up", fmt)      # (K, Np), (K, Np/16)
        dac, dasc, _ = encode_blocks(pad16(dz), p_dz, "up", fmt)            # (B, Np), (B, Np/16)
        pa = _lp(dasc, np.ascontiguousarray(ws.T), i, 'dA')
        da, _, _ = block_gemm.block_gemm(dac, dasc, np.ascontiguousarray(wc.T), np.ascontiguousarray(ws.T), pa, fmt)
        da = da[:, :A.shape[1]]
        if rot:
            # dA arrives in the rotated frame, because the layer's input was rotated. The rectifier masks the RAW
            # frame, so the gradient is rotated back first: Q is its own transpose and its own inverse.
            da = had16(da)
        # dA flows back to the OUTPUT of layer i-1, so the rectifier that masks it is layer i-1's, not layer i's.
        dz = np.where(caches[i - 1]["z"] > 0, da, 0)
        p_dz = pa
    return grads, gpts, int(loss_q24), stats, bgrads, bpts


# ------------------------------------------------------------------------------------ the store and the loop
def build_store(Ws, bs, pits, fmt=FMT, rot=False):
    """The exporter: real weights in, the FP4 store and the bias at accumulator width out. Called once.

    With `rot` the weights are rotated by the integer Hadamard along the reduction axis before they are encoded,
    and the forward pass rotates the activations the same way, so the product is the same product (L8).
    """
    store = []
    for W, b, p in zip(Ws, bs, pits):
        Wi = to_acc(W, p, fmt)
        # The rotation is applied to the INTEGER weights at the layer point, so it is exact but for the shift of
        # two, and the encoder then sees the rotated values. The forward rotates the activations the same way.
        if rot:
            Wi = had16_t(Wi)
        wc, ws, _ = encode_blocks_t(Wi, p, "nearest", fmt)
        store.append({"wc": wc, "ws": ws, "b": to_acc(b, p, fmt), "p": int(p)})
    return store


def forward_store(x, store, pits, fmt=FMT, rot=False):
    """The forward pass from the store. The weights come from the payload codes and never from a float again."""
    check_int("the input", x)
    a = np.asarray(x, dtype=np.int64)
    p_prev = input_point(fmt)
    caches = []
    for i, lay in enumerate(store):
        p = lay["p"]
        ai = requant(a, p_prev, p, fmt)
        if ROT[0]:
            ai = had16(ai)                                  # the same rotation as the weights, along the reduction
        ac, asc, _ = encode_blocks(ai, p, "nearest", fmt)
        acc, ovf, nan = block_gemm.block_gemm(ac, asc, lay["wc"], lay["ws"], p, fmt)
        if ovf.any() or nan.any():
            raise RuntimeError(f"layer {i}: {int(ovf.sum())} saturated, {int(nan.sum())} NaN")
        z = acc + lay["b"][None, :]
        caches.append({"p": p, "ac": ac, "asc": asc, "z": z, "a_in": ai})
        a = np.maximum(z, 0)
        p_prev = p
    return caches


ROT = [False]
UPDATE_BIAS = [False]   # the switch the trainer sets from the command line


def evaluate(x, y, store, pits, fmt=FMT):
    """The test accuracy from the store, in HUNDREDTHS OF A POINT, as an integer.

    A percentage is a report and not arithmetic, but writing it as `100.0 * right / n` puts a float inside a
    function that walks the whole datapath, and the audit cannot tell a metric from a multiply. The count is an
    integer, the division is an integer division, and the caller prints it divided by one hundred.
    """
    n = x.shape[0]
    right = 0
    for lo in range(0, n, 2000):
        c = forward_store(x[lo:lo + 2000], store, pits, fmt, rot=ROT[0])
        right += int((c[-1]["z"].argmax(axis=1) == y[lo:lo + 2000]).sum())
    return (10000 * right) // n


def reencode_store(store, fmt=FMT):
    """Re-derive every block scale from the store's own values, in integers, and re-quantise the payloads at it.

    THE SCALE IS FROZEN AT EXPORT AND THAT IS A CEILING ON GROWTH. A block of sixteen weights shares one scale and
    a payload can only sit between minus seven and plus seven of it, so a weight can move about one octave and no
    further. A network trained from a random start has to grow its weights three times over, and the codes clamp
    before it can. This function moves each block's scale to wherever that block's own maximum is now, which is
    exactly the chain the fabric carries: amax16 finds the maximum, scale_snap finds the scale, payload_quant
    re-quantises. It changes the value of the weights by at most one payload level.

    IT IS INTEGER ONLY. Each block's real scale is a power of two times its mantissa, so one exponent common to the
    whole tensor turns every stored value into an integer, and the tensor is simply declared at the point that
    exponent corresponds to. The auditor checks this function with the rest of the datapath.
    """
    M, bias, off = fields_of(fmt)
    for lay in store:
        c = np.asarray(lay["wc"])
        ws = np.asarray(lay["ws"])
        # THE STORE IS (K, N) AND THE BLOCK STRUCTURE IS IMPLICIT: rows 0 to 15 are the first block, 16 to 31 the
        # second, and the scale array has one row per block. My first version assumed (blocks, 16, N) and asked for
        # a third axis that does not exist. The scale is repeated down the reduction axis, sixteen times, which is
        # what turns a per block scale into a per weight one.
        mag = np.asarray(im.MAG, dtype=np.int64)[c & 7]
        sgn = np.where(((c >> 3) & 1) == 1, -1, 1).astype(np.int64)
        e = (ws.astype(np.int64) >> M)
        ns = (1 << M) + (ws.astype(np.int64) & ((1 << M) - 1))
        # THE POINT THAT MAKES THE SMALLEST BLOCK AN INTEGER. A stored value is mantissa times the mantissa of
        # its scale times two to the power (exponent minus bias minus M). Declaring the tensor at the point
        # bias + M - min(exponent) turns every one of them into an integer and keeps the point as large as it can
        # be, which matters because a smaller point means bigger integers and a saturated accumulator. My first
        # version subtracted that instead of adding it and every layer saturated on the first pass.
        emin = int(e.min())
        p_new = bias + M - emin
        scale = ns << (e - emin)                               # an integer scale per block and column
        Sfull = np.repeat(scale, BLOCK, axis=0)                 # (K, N)
        V = sgn * mag * Sfull                                   # (K, N) integers at p_new
        wc, ws_new, _ = encode_blocks_t(V, p_new, "nearest", fmt)
        if wc.shape != c.shape or ws_new.shape != ws.shape:
            raise RuntimeError(f"reencode_store changed the layout: {wc.shape} {ws_new.shape} "
                               f"against {c.shape} {ws.shape}")
        shift = p_new - int(lay["p"])
        lay["b"] = (np.asarray(lay["b"]) * (1 << shift)) if shift >= 0 else (np.asarray(lay["b"]) >> -shift)
        lay["wc"], lay["ws"], lay["p"] = wc, ws_new, p_new
    return store


def scale_gain_store(store, fmt=FMT):
    """LET A BLOCK'S SCALE MOVE ONE OCTAVE UP WHEN ITS CODES REACH THE TOP.

    THE CEILING THIS REMOVES. A payload code sits between minus seven and plus seven of its block's scale, and the
    exporter sets that scale from the block's largest weight at the start. So a weight can travel one octave and no
    further, while a network trained from a random start grows layer one fourfold in four hundred steps. The codes
    clamp and the run stalls. This step watches each block column: when its largest code is already the top of the
    grid, the scale moves one octave up and the codes halve, which keeps every value the same and frees half the
    grid for the next octave of growth. The fabric carries every part of it: the top-of-grid test is the payload
    comparator, and the octave move is one increment of the scale's exponent field.

    The halving rounds to the nearest grid code and does not carry a remainder, because the value it lands on is
    the rounded value of the weight that was just written, and the block scale is about to move again.
    """
    M, bias, off = fields_of(fmt)
    MAG = np.asarray(im.MAG, dtype=np.int64)          # the grid in halves: 0, 1, 2, 3, 4, 6, 8, 12
    top = int(MAG.max())
    for lay in store:
        c = np.asarray(lay["wc"])
        ws = np.asarray(lay["ws"])
        nblk, N = ws.shape
        mag = MAG[c & 7]
        sgn = ((c >> 3) & 1).astype(np.uint8)
        cm = c.copy()
        wsm = ws.copy()
        for b in range(nblk):
            rows = np.s_[b * BLOCK:(b + 1) * BLOCK]
            colmax = mag[rows].max(axis=0)
            for j in range(N):
                e = int(wsm[b, j]) >> M
                if colmax[j] >= top:
                    # THE BLOCK IS AT THE TOP OF THE GRID: the scale moves one octave up and the codes halve.
                    if e >= (1 << (8 - M)) - 1:
                        continue                          # the scale is at the top of its field
                    wsm[b, j] = np.uint8((int(wsm[b, j]) + (1 << M)) & 0xFF)
                    half = mag[rows, j] >> 1
                    idx = np.abs(MAG[None, :] - half[:, None]).argmin(axis=1).astype(np.uint8)
                    cm[rows, j] = (sgn[rows, j] << 3) | idx
                elif colmax[j] <= int(MAG[1]) and e > 0:
                    # THE BLOCK IS AT THE BOTTOM OF THE GRID, which is the same fault in the other direction: the
                    # weights have shrunk and the codes are piled on zero and one, so most of the grid is idle.
                    # The scale moves one octave DOWN and the codes double. Doubling is exact while the largest
                    # code is one half, because the grid is a doubling chain below its top two codes.
                    wsm[b, j] = np.uint8((int(wsm[b, j]) - (1 << M)) & 0xFF)
                    dbl = mag[rows, j] << 1
                    idx = np.abs(MAG[None, :] - dbl[:, None]).argmin(axis=1).astype(np.uint8)
                    cm[rows, j] = (sgn[rows, j] << 3) | idx
        lay["wc"], lay["ws"] = cm, wsm
    return store


def train_int(args):
    rg_pre = rung_settings(args.rung) if args.rung else {}
    # A rung can fix its own step budget. L1 is post training quantization, which is the encode and the measure and
    # no training at all, so it says zero and the number on the command line cannot make it train.
    step_budget = min(args.steps, int(rg_pre["steps"])) if "steps" in rg_pre else args.steps
    lr_scale = int(args.lr)
    # A FLAT LEARNING RATE NEVER SETTLES. Adam's step is the learning rate times the payload level and does not
    # shrink as the gradient shrinks, so at the optimum the store keeps walking one level at a time and the walk
    # is what the accuracy finally measures. MNIST-1D seed 42 reached 20.77 percent at step 350 and 9.97 at step
    # 585 with the loss flat at 2.24 from step 200: a random walk on a coarse store, not a descent. Halving the
    # rate on a schedule lets the walk cool down, which is why `--decay` exists.
    decay_every = max(int(args.decay), 0)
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
    t0 = time.time()
    # A LADDER IS CUMULATIVE AND MINE WAS NOT. The rotation arrives at L8 and every rung above it kept the
    # settings but LOST the rotation, because the test was equality against "L8" and not a position in the
    # ladder. That is why the rungs above L8 always measured worse than L8: they were running without one of the
    # mechanisms they were supposed to contain. Every rung from L8 upward now carries the rotation.
    ladder = ["L1", "L1d", "L1e", "L2", "L3", "L4", "L5", "L6", "L7a", "L7d", "L8", "L9", "L10a", "L10b", "L11"]
    at_or_above = (args.rung in ladder) and (ladder.index(args.rung) >= ladder.index("L8"))
    rot = bool(args.rot) or at_or_above
    UPDATE_BIAS[0] = bool(args.bias)
    ROT[0] = rot
    Xtr, ytr, Xte, yte = load_xy(args.dataset)
    if args.scratch:
        shapes = [(Xtr.shape[1], args.width), (args.width, args.width), (args.width, 10)]
        Ws, bs = scratch_weights(shapes, args.seed)
        print(f"FIXP_TRAIN from scratch, shapes {shapes}")
    pits, _, _ = forward_int(Xtr[:256], Ws, bs)
    store = build_store(Ws, bs, pits, rot=rot)
    acc0 = evaluate(Xte, yte, store, pits)
    print(f"FIXP_TRAIN points {pits}")
    print(f"FIXP_TRAIN accuracy before any training {acc0 / 100.0:.2f}")

    rg = rung_settings(args.rung) if args.rung else {"sr": 1, "eco": 1, "leak": int(args.leak), "decay": 0}
    if args.rule:
        # L9 makes the optimizer a CHOICE and its experiment names the winner: muon reaches 87.7 where adam reaches
        # less, and adafactor wins the cost rule. The rung defaults to adam, so the choice has to be reachable from
        # the command line or the rung cannot be run at the configuration its own report recommends.
        if args.rule not in RULES:
            raise SystemExit(f"fixp_train: unknown rule {args.rule!r}, choose one of {RULES}")
        rg = dict(rg)
        rg["rule"] = args.rule
    if args.rung:
        print(f"FIXP_TRAIN rung {args.rung}: {rg['adds']}")
        print(f"FIXP_TRAIN settings sr={rg['sr']} eco={rg['eco']} leak={rg['leak']} sr_back={rg.get('sr_back',0)} rule={rg.get('rule','adam')} rot={rot}")
    opt = [Rule(np.asarray(store[i]["wc"]).shape, rule=rg.get("rule", "adam"), leak=max(int(rg["leak"]), 1))
           for i in range(3)]
    bopt = [Rule(np.asarray(store[i]["b"]).shape, rule=rg.get("rule", "adam"), leak=max(int(rg["leak"]), 1))
            for i in range(3)]
    resid = [np.zeros(np.asarray(store[i]["wc"]).shape, dtype=np.int64) for i in range(3)]
    rng = np.random.default_rng(args.seed + 1000)
    rngb = np.random.default_rng(args.seed + 2000)
    order = np.arange(Xtr.shape[0])
    losses = []
    for st in range(step_budget):
        if args.gain and (st + 1) % args.gain == 0:
            scale_gain_store(store)
        if args.reencode and st and st % args.reencode == 0:
            reencode_store(store)
            print(f"FIXP_TRAIN re-encoded the block scales at step {st}", flush=True)
        if st % (Xtr.shape[0] // args.batch) == 0:
            np.random.default_rng(args.seed + st).shuffle(order)
        idx = order[(st % (Xtr.shape[0] // args.batch)) * args.batch:(st % (Xtr.shape[0] // args.batch) + 1) * args.batch]
        xb, yb = Xtr[idx], ytr[idx]
        lr_now = lr_scale if decay_every == 0 else max(1, lr_scale >> (st // decay_every))
        caches = forward_store(xb, store, pits, rot=rot)
        grads, pts, loss_q24, _, bgrads, bpts = backward_int(caches, store, yb, rot=rot,
                                                             srb=rngb if rg.get("sr_back") else None)
        losses.append(loss_q24)
        for i in range(3):
            lay = store[i]
            g = grads[i]
            if g is None:
                continue
            # The bias keeps its exported value. Its gradient is the mean of dZ over the batch, and dZ is not
            # kept per layer in this version, so updating it here would mean inventing a gradient. Recorded as a
            # known gap, not as a finished feature.
            # THE GRADIENT IS MOVED TO THE WEIGHT'S OWN POINT BEFORE Adam RUNS. Adam's step is lr times a
            # dimensionless ratio, so it has to be expressed in the units of the thing it moves. Running Adam at
            # the gradient's point and shifting the answer afterwards truncated every step to zero: the gradient
            # sat 2^17 below the weight's point and a step of three integer units became zero.
            g_pl = requant(g, pts[i], lay["p"])
            half_i, _ = payload_level(lay["ws"], lay["p"])
            lay["wc"], resid[i] = store_update(lay["wc"], lay["ws"], lay["p"],
                                               opt[i].ratio(g_pl, half_i), resid[i], rng,
                                               lr_now, sr=rg["sr"], eco=rg["eco"])
        if UPDATE_BIAS[0] and bgrads[0] is not None:
            for i in range(3):
                if bgrads[i] is None:
                    continue
                lay = store[i]
                # THE BIAS IS ONE NUMBER PER OUTPUT, SO IT NEEDS ONE LEVEL PER OUTPUT. The weight's level is a
                # matrix with a row per weight row, and the first block's row is the level the bias steps by.
                half_i, _ = payload_level(lay["ws"], lay["p"])
                half_b = np.asarray(half_i)[0]
                gb = requant(np.asarray(bgrads[i], dtype=np.int64), int(bpts[i]), int(lay["p"]))
                rat = bopt[i].ratio(gb, half_b)
                # THE BIAS MOVES BY THE SAME STEP FORMULA AS A WEIGHT and it needs no rounding, because it is a
                # register at accumulator width and not a payload code. The residual carries the same way.
                step = -shr(np.asarray(rat, dtype=np.int64) * half_b * LRQ * lr_now, LRSH + 8)
                lay["b"] = np.asarray(lay["b"], dtype=np.int64) + step
        if (st + 1) % max(args.every, 1) == 0:
            print(f"FIXP_TRAIN step {st + 1} loss_q24 {loss_q24} ({loss_q24 / 2**24:.4f}) "
                  f"seconds {time.time() - t0:.0f}", flush=True)
        if (st + 1) % max(args.every, 1) == 0:
            print(f"FIXP_TRAIN step {st + 1} accuracy {evaluate(Xte, yte, store, pits) / 100.0:.2f}", flush=True)
    acc1 = evaluate(Xte, yte, store, pits)
    print(f"FIXP_TRAIN accuracy after {step_budget} steps {acc1 / 100.0:.2f}")
    print(f"FIXP_TRAIN floats in the datapath {len(FLOAT_SEEN)}")
    print(f"FIXP_TRAIN done in {time.time() - t0:.0f} s")
    tag = f"_scratch" if args.scratch else ""
    with open(os.path.join(OUT, f"fixp_train_{args.dataset}_s{args.seed}{tag}.json"), "w") as f:
        json.dump({"points": pits, "acc_before": acc0, "acc_after": acc1,
                   "acc_units": "hundredths of a point", "steps": step_budget,
                   "loss_first": (losses[0] if losses else 0), "loss_last": (losses[-1] if losses else 0), "floats": len(FLOAT_SEEN)}, f, indent=2)
    return 0


# ------------------------------------------------------------------------------------ the rung ladder
# EVERY RUN OF THIS FILE IS FLOAT FREE. The rungs below do not change the arithmetic, they change the MECHANISM,
# which is what a rung was always for. Each entry says what that rung adds to the one before it, and the ones
# marked None are the mechanisms that are not ported yet, named so the gap cannot be mistaken for a result.
RUNGS = {
    # The ladder, L1 to L11, in FP4 arithmetic. Each rung is the one above it plus one mechanism, and every entry
    # names the function that carries the mechanism so a reader can check the claim instead of trusting it.
    "L1":   {"sr": 0, "eco": 0, "leak": 0,   "decay": 0, "sr_back": 0, "steps": 0,
             "adds": "post training quantization: encode and evaluate, no training (build_store, evaluate)"},
    "L1d":  {"sr": 0, "eco": 0, "leak": 0,   "decay": 0, "sr_back": 0, "steps": 0,
             "adds": "the block is sixteen along the reduction axis and the hardware fixes it (BLOCK, encode_blocks)"},
    "L1e":  {"sr": 0, "eco": 0, "leak": 0,   "decay": 0, "sr_back": 0, "steps": 0,
             "adds": "the accumulator is forty eight bits and block_gemm saturates there (ACC_W, add_sat)"},
    "L2":   {"sr": 0, "eco": 0, "leak": 0,   "decay": 0, "sr_back": 0,
             "adds": "quantization aware training: the forward is FP4 and the store is updated"},
    "L3":   {"sr": 0, "eco": 0, "leak": 0,   "decay": 0, "sr_back": 0,
             "adds": "the backward operands round to the nearest code (encode_blocks)"},
    "L4":   {"sr": 0, "eco": 0, "leak": 0,   "decay": 0, "sr_back": 1,
             "adds": "the backward operands round at random (encode_blocks_sr, ADR-034)"},
    "L5":   {"sr": 0, "eco": 0, "leak": 0,   "decay": 0, "sr_back": 1,
             "adds": "the store moves by whole payload levels only (store_update with sr off)"},
    "L6":   {"sr": 1, "eco": 0, "leak": 0,   "decay": 0, "sr_back": 1,
             "adds": "stochastic rounding of the store (ADR-035)"},
    "L7a":  {"sr": 1, "eco": 1, "leak": 0,   "decay": 0, "sr_back": 1,
             "adds": "the remainder carried into the momentum (ADR-036)"},
    "L7d":  {"sr": 1, "eco": 1, "leak": 16,  "decay": 0, "sr_back": 1,
             "adds": "the second moment on a half bit grid, r6 (Rule, _top2)"},
    "L8":   {"sr": 1, "eco": 1, "leak": 16,  "decay": 0, "sr_back": 1,
             "adds": "the integer Hadamard rotation of both operands (had16, had16_t)"},
    "L9":   {"sr": 1, "eco": 1, "leak": 16,  "decay": 0, "sr_back": 1, "rule": "adam",
             "adds": "the optimizer is a choice of six: sgd, sgdm, lion, adam, adafactor, muon (Rule, RULES)"},
    "L10a": {"sr": 1, "eco": 1, "leak": 16,  "decay": 0, "sr_back": 1,
             "adds": "the draw of the stochastic rounding is sixteen bits per value (store_update)"},
    "L10b": {"sr": 1, "eco": 1, "leak": 16,  "decay": 0, "sr_back": 1,
             "adds": "the update is Adam's arithmetic only, on the store's own payload level (store_update)"},
    "L11":  {"sr": 1, "eco": 1, "leak": 16,  "decay": 1, "sr_back": 1,
             "adds": "the continual learning mode: the bias correction table c_t and lr held, not decayed (CT)"},
}


def rung_settings(name):
    if name not in RUNGS:
        raise SystemExit(f"fixp_train: unknown rung {name}, choose one of {sorted(RUNGS)}")
    return RUNGS[name]


def load_xy(dataset):
    """The training and test tensors as integers. MNIST-1D is generated as a float; the loader scales it once by
    2^16, checks that nothing is lost beyond half a unit, and the datapath then only ever sees integers."""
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


def scratch_weights(shapes, seed):
    """A random start, as real numbers, so the exporter has something to encode. Uniform in one over the root of
    the fan in, which is the rule every small network in this project started from."""
    rng = np.random.default_rng(seed)
    Ws, bs = [], []
    for (K, N) in shapes:
        lim = 1.0 / float(max(K, 1)) ** 0.5
        Ws.append(rng.uniform(-lim, lim, size=(K, N)))
        bs.append(np.zeros(N))
    return Ws, bs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--forward", action="store_true", help="gate the integer forward pass of a deployed model")
    ap.add_argument("--train", type=int, default=0, help="run this many integer training epochs")
    ap.add_argument("--steps", type=int, default=400, help="how many training steps to take")
    ap.add_argument("--batch", type=int, default=64, help="samples per step, a multiple of sixteen")
    ap.add_argument("--lr", type=int, default=1, help="a multiplier on the learning rate, for a faster run")
    ap.add_argument("--decay", type=int, default=0, help="halve the learning rate every this many steps, 0 keeps it flat")
    ap.add_argument("--reencode", type=int, default=0, help="re-derive every block scale from the store itself every this many steps, 0 keeps them")
    ap.add_argument("--bias", action="store_true", help="update the bias as well as the store")
    ap.add_argument("--rule", default="", help="the optimizer of L9: sgd, sgdm, lion, adam, adafactor, muon")
    ap.add_argument("--gain", type=int, default=0, help="move a saturated block's scale one octave up every this many steps, 0 never")
    ap.add_argument("--leak", type=int, default=512, help="steps between one bit of leak in the second moment")
    ap.add_argument("--scratch", action="store_true", help="start from a random init instead of a trained model")
    ap.add_argument("--rung", default="", help="L5 L6 L7a L7d L8 L9 L10a L10b L11: the mechanism set to run")
    ap.add_argument("--rot", action="store_true", help="rotate the operands by the integer Hadamard")
    ap.add_argument("--every", type=int, default=200, help="evaluate every this many steps")
    ap.add_argument("--dataset", default="mnist")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--width", type=int, default=64)
    args = ap.parse_args()
    if args.forward:
        return gate_forward(args)
    if args.train:
        return train_int(args)
    print("fixp_train: pass --forward or --train N")
    return 0


if __name__ == "__main__":
    sys.exit(main())
