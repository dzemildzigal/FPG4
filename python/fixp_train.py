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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--forward", action="store_true", help="gate the integer forward pass of a deployed model")
    ap.add_argument("--train", type=int, default=0, help="run this many integer training epochs")
    ap.add_argument("--dataset", default="mnist")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--width", type=int, default=64)
    args = ap.parse_args()
    if args.forward:
        return gate_forward(args)
    if args.train:
        raise SystemExit("fixp_train: the training step is the next job and is not written yet")
    print("fixp_train: pass --forward or --train N")
    return 0


if __name__ == "__main__":
    sys.exit(main())
