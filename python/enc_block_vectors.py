"""Vectors for the encoder block: sixteen integer answers in, one FPG4 block out.

THE REFERENCE IS THE PYTHON LADDER, NOT THE RTL. `fixp.scale_code` and `fixp.payload_codes` are the functions that
the whole experiment ladder used, so the RTL is checked against the arithmetic that produced 87.58 on MNIST-1D and
96.96 on MNIST, and not against a second implementation written to agree with it.

    python3 enc_block_vectors.py        writes rtl/tb/vec_enc_block.txt

THE LINE FORMAT. One line per block, in this order:

    p_exp  up  v0 .. v15  scale  c0 .. c15  clip

`v` and the scale and the codes are hexadecimal at their own widths: v is forty eight bits, the scale is eight, and a
code is four. `clip` is one when any value was above six scale units.

WHAT IS COVERED. Both scale rules, both formats are covered by separate files, points that sit far above and far
below the data, a block that is all zeros, a block with one large value and fifteen small ones, values at both
extremes of the accumulator, and blocks whose scale snaps DOWN so that a value clips. A file of easy blocks proves
nothing.
"""

import random
import sys

import numpy as np

import fixp
import fixp_train as F

W = 48
MASK = (1 << W) - 1
MIN = -(1 << (W - 1))
MAX = (1 << (W - 1)) - 1
BLOCK = 16


def hexs(v):
    return format(int(v) & MASK, "012x")


def one_block(vals, p_exp, up, fmt):
    v = np.asarray(vals, dtype=np.int64).reshape(1, BLOCK)
    amax = int(np.abs(v).max())
    sc = int(fixp.scale_code(np.array([amax]), fmt, p_exp, rule=("up" if up else "nearest"))[0])
    codes, clipped, _ = fixp.payload_codes(v, np.array([sc]), fmt, p_exp)
    return sc, [int(c) for c in codes[0]], int(np.any(clipped))


def main(fmt, out_path, points, rng):
    rows = []
    stats = {"clip": 0, "zero": 0, "max": 0}

    for p_exp in points:
        for up in (0, 1):
            # a full scale sweep of magnitudes about the point
            for shift in (10, 20, 26, 30, 34, 38, 42, 46):
                vals = [rng.randrange(-(1 << shift), (1 << shift) + 1) for _ in range(BLOCK)]
                rows.append((p_exp, up, vals))
            # all zeros
            rows.append((p_exp, up, [0] * BLOCK))
            # one large value and fifteen small ones, the case where the scale is set by a single element
            vals = [1] * BLOCK
            vals[3] = (1 << (min(p_exp, 45) - 4)) if p_exp > 6 else 1
            rows.append((p_exp, up, vals))
            # the extremes
            rows.append((p_exp, up, [MAX, MIN, 0, 1, -1, MAX, MIN, 0, 1, -1, MAX, MIN, 0, 1, MAX, MIN]))
            rows.append((p_exp, up, [MIN] * BLOCK))
            rows.append((p_exp, up, [MAX] * BLOCK))
            # A SCALE THAT MUST SNAP DOWN AND CLIP: a value just above six scale units.
            #
            # THE POINT IS CLAMPED TO THE ACCUMULATOR WIDTH. My first version used `1 << (p_exp - 3)` and at a point
            # of 62 that is fifty nine bits, which does not fit in the accumulator at all. The writer masked it to
            # forty eight bits and wrote ZERO, so the vector said "a huge value, clip, scale 0xfe" and carried a zero
            # instead, and the bench failed on four rows that were the file's fault and not the block's.
            base = 1 << (min(p_exp, 47) - 4)
            for k in (0, 1, 2):
                vals = [0] * BLOCK
                vals[0] = base + (base >> 4) * (k + 1)
                vals[1] = -base
                rows.append((p_exp, up, vals))

    with open(out_path, "w") as f:
        for p_exp, up, vals in rows:
            for x in vals:
                assert MIN <= x <= MAX, "value %d does not fit the %d bit accumulator" % (x, W)
            sc, codes, clip = one_block(vals, p_exp, up, fmt)
            stats["clip"] += clip
            if all(x == 0 for x in vals):
                stats["zero"] += 1
            if any(abs(x) >= (1 << 44) for x in vals):
                stats["max"] += 1
            f.write("%d %d %s %02x %s %d\n"
                    % (p_exp, up, " ".join(hexs(x) for x in vals), sc,
                       " ".join("%x" % c for c in codes), clip))

    print("%-10s %4d blocks, %d clipping, %d all zero, %d near the accumulator limits -> %s"
          % (fmt, len(rows), stats["clip"], stats["zero"], stats["max"], out_path))
    if stats["clip"] < 5:
        raise SystemExit("enc_block_vectors: only %d clipping blocks, the clip path is not exercised" % stats["clip"])
    if stats["zero"] < 4:
        raise SystemExit("enc_block_vectors: not enough all zero blocks")


def stochastic(fmt, out_path, points, rng, run_seed, tag, qunits):
    """The same blocks, rounded STOCHASTICALLY, with the draws the fabric will make.

    THE DRAW ORDER IS THE THING UNDER TEST, so the draws come from `bitsrng.BitsRNG` in `lfsr16` mode with
    `lanes = qunits`, which is the model of the hardware: one register per quantiser, and value `i` takes register
    `i mod qunits`. The bench builds the same registers from the same seeds and the two sides must agree on every
    payload of every block. Accuracy cannot see a wrong order; this can.

    THE SEEDS GO INTO THE FILE because the bench has to write them into the block's seed bus. They are read off the
    generator BEFORE the first draw, which is the only moment the state holds the load value.

    THE SCALE IS STILL THE NEAREST PATH. Only the payload rule is stochastic, which is what ADR-034 says: scale
    nearest on the forward and backward passes, payload nearest forward and stochastic backward.
    """
    import bitsrng
    from payload_quant_vectors import expect_sr

    # A FRESH STREAM FOR EVERY BLOCK, and the first version of this function did not do that. It built one stream for
    # the whole file and the bench cleared the block between blocks, so the block restarted at the seeds and the file
    # did not: block zero passed and every block after it failed by three or four codes, which looks like a rounding
    # fault and is a file fault. The block takes one `clr` per block here, so the file must take one stream per block.
    g = bitsrng.BitsRNG(seed=[run_seed, tag], mode="lfsr16", lanes=qunits)
    seeds = [int(x) for x in g.state]
    assert seeds != [], "no seeds"
    del g

    rows = []
    for p_exp in points:
        for up in (0, 1):
            for shift in (10, 20, 26, 30, 34, 38, 42, 46):
                rows.append((p_exp, up, [rng.randrange(-(1 << shift), (1 << shift) + 1) for _ in range(BLOCK)]))
            rows.append((p_exp, up, [0] * BLOCK))
            rows.append((p_exp, up, [MAX, MIN, 0, 1, -1, MAX, MIN, 0, 1, -1, MAX, MIN, 0, 1, MAX, MIN]))
            base = 1 << (min(p_exp, 47) - 4)
            for k in (0, 1, 2):
                vals = [0] * BLOCK
                vals[0] = base + (base >> 4) * (k + 1)
                vals[1] = -base
                rows.append((p_exp, up, vals))

    up_codes = 0
    total = 0
    with open(out_path, "w") as f:
        f.write("// vec_enc_sr: blocks rounded stochastically, from enc_block_vectors.py\n")
        f.write("// header: seed per quantiser, then one line per block\n")
        f.write("%s\n" % " ".join("%04x" % x for x in seeds))
        for p_exp, up, vals in rows:
            g = bitsrng.BitsRNG(seed=[run_seed, tag], mode="lfsr16", lanes=qunits)
            sc, _nearest, clip = one_block(vals, p_exp, up, fmt)
            draws = [int(round(x * 65536)) & 0xFFFF for x in g.random(BLOCK)]
            codes = []
            for i, x in enumerate(vals):
                c, _cl, _nan = expect_sr(x, sc, fmt, p_exp, draws[i])
                codes.append(c)
            # THE BENCH MUST PROVE THE DRAW CHANGED SOMETHING. If every stochastic code equalled the nearest code the
            # block could ignore its draw entirely and still pass, so the file counts the differences and refuses to
            # be written if there are none.
            up_codes += sum(1 for a, b in zip(codes, _nearest) if a != b)
            total += BLOCK
            # THE DRAWS GO INTO THE FILE. Without them a mismatch says only "a code is wrong", and the difference
            # between a wrong draw and a wrong rounding rule is the difference between reading the register and
            # reading the compare. With them the bench checks the SEQUENCE itself, which is the assignment order.
            f.write("%d %d %s %02x %s %s %d\n"
                    % (p_exp, up, " ".join(hexs(x) for x in vals), sc,
                       " ".join("%x" % c for c in codes),
                       " ".join("%04x" % d for d in draws), clip))
    print("%-10s %4d stochastic blocks, %d of %d codes moved off the nearest code -> %s"
          % (fmt, len(rows), up_codes, total, out_path))
    if up_codes < 100:
        raise SystemExit("enc_block_vectors: only %d codes moved, the draw is not doing anything" % up_codes)


if __name__ == "__main__":
    rng = random.Random(11)
    main(F.FMT, "../rtl/tb/vec_enc_block.txt", (40, 44, 62, 24), rng)
    main("UE5M3", "../rtl/tb/vec_enc_block_ue5m3.txt", (24, 28, 46, 12), rng)
    # A FRESH STREAM PER FILE, so the two runs do not share draws. The seeds are Python's own derivation for the
    # backward pass, `[run_seed, tag]` with tag one, and there are as many registers as the block has quantisers.
    stochastic(F.FMT, "../rtl/tb/vec_enc_sr_UE6M2.txt", (40, 44, 62, 24), random.Random(12), 4242, 1, 2)
    stochastic("UE5M3", "../rtl/tb/vec_enc_sr_UE5M3.txt", (24, 28, 46, 12), random.Random(13), 4343, 1, 2)
