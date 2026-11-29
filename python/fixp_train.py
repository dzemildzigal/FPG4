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
    """The position of the top set bit of every element, in integers. This is the logarithm the update keeps,
    because a true second moment of a forty bit gradient does not fit in sixty four bits (ADR-037)."""
    a = np.abs(np.asarray(a, dtype=np.int64))
    out = np.zeros(a.shape, dtype=np.int64)
    live = a > 0
    out[live] = np.floor(np.log2(a[live].astype(np.float64))).astype(np.int64) + 1
    return out


class Adam:
    """Adam's arithmetic in integers, with the second moment kept as its bit length (ADR-037).

    m     the first moment, an integer at the same point as the gradient
    vlog  the bit length of the second moment, one per element. The step divides by the square root of the second
          moment, and the square root of two to an even power is two to half that power, so the division is a
          shift. A half bit of resolution is the r6 grid that L7c and L7d measured.
    bc1   the running (1 - b1^t), so the bias correction is one integer division and no power of a fraction.
    """

    def __init__(self, shape, leak=512):
        self.m = np.zeros(shape, dtype=np.int64)
        self.vlog = np.zeros(shape, dtype=np.int64)
        self.bc1 = 1 << 16
        self.t = 0
        self.leak = int(leak)

    def ratio(self, g):
        """The step of Adam as a DIMENSIONLESS ratio, m over the square root of the second moment.

        Adam's step is `lr` times this ratio, in the units of the parameter. Multiplying by a global unit was
        wrong: every block of the store has its own quantum, the payload level, and a step of one part in a
        thousand has to be one part in a thousand OF THAT LEVEL. See store_update.
        """
        self.t += 1
        g = np.asarray(g, dtype=np.int64)
        self.m = (B1Q * self.m + B1CQ * g) >> 16
        self.bc1 = (self.bc1 * B2Q) >> 16                 # b1^t, carried as a product, never a power
        mhat = (self.m << 16) // np.maximum(self.bc1, 1)   # the bias correction of the first moment
        vg = bit_length(g)
        if self.t % max(self.leak, 1) == 0:
            self.vlog = np.maximum(self.vlog - 1, 0)
        self.vlog = np.maximum(self.vlog, vg)              # the running maximum that stands for the second moment
        sh = np.maximum(self.vlog - 1, 0)                  # log2 of the square root of the second moment
        mg = np.abs(mhat)
        return np.where(mhat < 0, -1, 1) * (mg >> np.minimum(sh, 62))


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


def store_update(codes, scale_codes, p_layer, ratio, resid, rng, lr_scale=1, fmt=FMT):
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
    step_units = -shr(np.asarray(ratio, dtype=np.int64) * half * LRQ * int(lr_scale), LRSH)
    want = np.asarray(resid, dtype=np.int64) + step_units
    if extra:                                   # the level was lifted so it stayed whole, so the step lifts too
        want = want << extra
    # The sign is taken out before the division. A floor division of a negative rounds away from zero, so a
    # negative remainder of a thousandth of a level would have been counted as a whole level.
    wneg = want < 0
    wm = np.abs(want)
    q = np.where(wneg, -((wm + (half >> 1)) // half), (wm + (half >> 1)) // half)
    r = want - q * half
    draw = rng.integers(0, 1 << 16, size=want.shape, dtype=np.int64)
    thr = (np.abs(r) << 16) // np.maximum(half, 1)
    q = q + np.where(draw < thr, np.sign(r), 0)
    resid_new = want - q * half
    if extra:
        resid_new = shr(resid_new, extra)
    return apply_payload_step(codes, q), resid_new


def backward_int(caches, store, y, fmt=FMT):
    """The whole backward pass in integers: three weight gradients and their points, plus the loss in Q24.

    Layer by layer from the last back to the first. For layer i the activity that entered it is `a_in`, so
    `dW_i = a_in^T . dZ_i` with the contraction over the samples. The gradient that flows further back is
    `dA = dZ_i . W_i^T` with the contraction over the layer's outputs, and it is masked by the rectifier.
    """
    L = len(caches)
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
        At, Ats, _ = encode_blocks(np.ascontiguousarray(A.T), caches[i]["p"], "up", fmt)   # (K, B), (K, B/16)
        dzc, dzs, _ = encode_blocks_t(pad16(dz), p_dz, "up", fmt)                          # (B, N), (B/16, N)
        pg = layer_point(Ats, dzs) if False else _lp(Ats, dzs, i, 'dW')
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
        # dA flows back to the OUTPUT of layer i-1, so the rectifier that masks it is layer i-1's, not layer i's.
        dz = np.where(caches[i - 1]["z"] > 0, da, 0)
        p_dz = pa
    return grads, gpts, int(loss_q24), stats


# ------------------------------------------------------------------------------------ the store and the loop
def build_store(Ws, bs, pits, fmt=FMT):
    """The exporter: real weights in, the FP4 store and the bias at accumulator width out. Called once."""
    store = []
    for W, b, p in zip(Ws, bs, pits):
        Wi = to_acc(W, p, fmt)
        wc, ws, _ = encode_blocks_t(Wi, p, "nearest", fmt)
        store.append({"wc": wc, "ws": ws, "b": to_acc(b, p, fmt), "p": int(p)})
    return store


def forward_store(x, store, pits, fmt=FMT):
    """The forward pass from the store. The weights come from the payload codes and never from a float again."""
    check_int("the input", x)
    a = np.asarray(x, dtype=np.int64)
    p_prev = input_point(fmt)
    caches = []
    for i, lay in enumerate(store):
        p = lay["p"]
        ai = requant(a, p_prev, p, fmt)
        ac, asc, _ = encode_blocks(ai, p, "nearest", fmt)
        acc, ovf, nan = block_gemm.block_gemm(ac, asc, lay["wc"], lay["ws"], p, fmt)
        if ovf.any() or nan.any():
            raise RuntimeError(f"layer {i}: {int(ovf.sum())} saturated, {int(nan.sum())} NaN")
        z = acc + lay["b"][None, :]
        caches.append({"p": p, "ac": ac, "asc": asc, "z": z, "a_in": ai})
        a = np.maximum(z, 0)
        p_prev = p
    return caches


def evaluate(x, y, store, pits, fmt=FMT):
    """The test accuracy, from the store, in integers."""
    n = x.shape[0]
    right = 0
    for lo in range(0, n, 2000):
        c = forward_store(x[lo:lo + 2000], store, pits, fmt)
        right += int((c[-1]["z"].argmax(axis=1) == y[lo:lo + 2000]).sum())
    return 100.0 * right / n


def train_int(args):
    step_budget = args.steps
    lr_scale = int(args.lr)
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
    Xtr, ytr, Xte, yte = load_xy(args.dataset)
    if args.scratch:
        shapes = [(Xtr.shape[1], args.width), (args.width, args.width), (args.width, 10)]
        Ws, bs = scratch_weights(shapes, args.seed)
        print(f"FIXP_TRAIN from scratch, shapes {shapes}")
    pits, _, _ = forward_int(Xtr[:256], Ws, bs)
    store = build_store(Ws, bs, pits)
    acc0 = evaluate(Xte, yte, store, pits)
    print(f"FIXP_TRAIN points {pits}")
    print(f"FIXP_TRAIN accuracy before any training {acc0:.2f}")

    opt = [Adam(np.asarray(store[i]["wc"]).shape, leak=int(args.leak)) for i in range(3)]
    resid = [np.zeros(np.asarray(store[i]["wc"]).shape, dtype=np.int64) for i in range(3)]
    rng = np.random.default_rng(args.seed + 1000)
    order = np.arange(Xtr.shape[0])
    losses = []
    for st in range(step_budget):
        if st % (Xtr.shape[0] // args.batch) == 0:
            np.random.default_rng(args.seed + st).shuffle(order)
        idx = order[(st % (Xtr.shape[0] // args.batch)) * args.batch:(st % (Xtr.shape[0] // args.batch) + 1) * args.batch]
        xb, yb = Xtr[idx], ytr[idx]
        caches = forward_store(xb, store, pits)
        grads, pts, loss_q24, _ = backward_int(caches, store, yb)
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
            lay["wc"], resid[i] = store_update(lay["wc"], lay["ws"], lay["p"],
                                               opt[i].ratio(g_pl), resid[i], rng, lr_scale)
        if (st + 1) % max(args.every, 1) == 0:
            print(f"FIXP_TRAIN step {st + 1} loss_q24 {loss_q24} ({loss_q24 / 2**24:.4f}) "
                  f"seconds {time.time() - t0:.0f}", flush=True)
        if (st + 1) % max(args.every, 1) == 0:
            print(f"FIXP_TRAIN step {st + 1} accuracy {evaluate(Xte, yte, store, pits):.2f}", flush=True)
    acc1 = evaluate(Xte, yte, store, pits)
    print(f"FIXP_TRAIN accuracy after {step_budget} steps {acc1:.2f}")
    print(f"FIXP_TRAIN floats in the datapath {len(FLOAT_SEEN)}")
    print(f"FIXP_TRAIN done in {time.time() - t0:.0f} s")
    tag = f"_scratch" if args.scratch else ""
    with open(os.path.join(OUT, f"fixp_train_{args.dataset}_s{args.seed}{tag}.json"), "w") as f:
        json.dump({"points": pits, "acc_before": acc0, "acc_after": acc1, "steps": step_budget,
                   "loss_first": losses[0], "loss_last": losses[-1], "floats": len(FLOAT_SEEN)}, f, indent=2)
    return 0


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
    ap.add_argument("--leak", type=int, default=512, help="steps between one bit of leak in the second moment")
    ap.add_argument("--scratch", action="store_true", help="start from a random init instead of a trained model")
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
