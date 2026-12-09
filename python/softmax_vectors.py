"""Vectors for the whole softmax row, from the function the training ladder ran.

THE REFERENCE IS `fixp_softmax.softmax_ce_int`, called the way `fixp_train.backward_fp4` calls it:

    zq = shift_rn(last["z"], P - OFFSET + 16)          the logits in Q16 nats
    p, dz, loss_q24, stats = softmax_ce_int(zq, y, frac=16)

So `frac = 16` is the fraction bits, `batch` is the number of images in the step, and the true class is a row index.
This script does not reimplement any of it: every expected number comes out of that function.

THE ROWS ARE CHOSEN TO BE THE ROWS THAT MATTER, not a random sweep:

  * real spreads. A trained ten class head produces logits a few units apart; the vectors carry spreads from 0 to
    about 20 units in Q16, which is the range the ladder actually produces.
  * the degenerate rows. All logits equal, one class far above the rest, one class far below, and a spread that pushes
    the true class below the thirty two octave limit, which the reference reports as `tiny_true`.
  * the boundaries `frac = 0`, `1`, `8`, `16`, because the shift that converts nats to a count of 1/65536 octave
    depends on it and `frac = 16` is the one the ladder uses.
  * batch divisors 1, 8, 64 and 256, all powers of two, because the fabric divides by a shift and the reference
    divides by `//`, and the two must agree on the negative value of the true class.

    python3 softmax_vectors.py        writes rtl/tb/vec_softmax.txt
"""
import pathlib

import numpy as np

import fixp_softmax as fs

OUT = pathlib.Path(__file__).resolve().parent.parent / "rtl" / "tb"
Q = fs.Q
ONE = 1 << Q
ZW = 48
ZMIN, ZMAX = -(1 << (ZW - 1)), (1 << (ZW - 1)) - 1


def rows():
    """(name, logits in Q16, target, frac, batch)."""
    out = []
    rng = np.random.default_rng(4242)

    # A TRAINED HEAD: the last layer of the 784-64-64-10 model produces logits within a few nats of each other.
    for scale in (1 << 14, 1 << 15, 1 << 16, 1 << 17, 1 << 18):
        for _ in range(6):
            z = rng.integers(-scale, scale + 1, size=10).astype(np.int64)
            out.append(("head", z, int(rng.integers(0, 10)), 16, 8))

    # DEGENERATE ROWS.
    out.append(("all equal", np.zeros(10, dtype=np.int64), 3, 16, 8))
    out.append(("one high", np.array([0, 0, 0, 0, 0, 0, 0, 0, 0, 20 << 16], dtype=np.int64), 9, 16, 8))
    out.append(("one low", np.array([0, 0, 0, 0, 0, 0, 0, 0, 0, -(20 << 16)], dtype=np.int64), 9, 16, 8))
    # A TRUE CLASS BELOW THE THIRTY TWO OCTAVE LIMIT: its exponential is exactly zero and the reference counts it.
    out.append(("tiny true", np.array([30 << 16, 0, 0, 0, 0, 0, 0, 0, 0, 0], dtype=np.int64), 9, 16, 8))
    out.append(("tiny true 2", np.array([0, 0, 0, 0, 0, 0, 0, 0, 0, -(40 << 16)], dtype=np.int64), 9, 16, 8))
    # A SPREAD WIDE ENOUGH THAT MOST CLASSES DEAD RECKON: only the top survives.
    out.append(("wide", np.array([0, -(33 << 16), -(34 << 16), -(40 << 16), -(47 << 16), 0, -(35 << 16),
                                  -(36 << 16), -(37 << 16), -(38 << 16)], dtype=np.int64), 0, 16, 8))
    # THE WIDEST SPREAD THE REFERENCE ITSELF ACCEPTS. `softmax_ce_int` refuses `-d > (1 << 46) // 94548`, which is
    # about seven hundred and forty three million units: beyond that its int64 product would wrap, and it says so
    # instead of answering. The fabric saturates the count at sixty four octaves instead of refusing, which gives the
    # same answer for every spread above the limit, and the vectors stay inside the reference's own contract so the
    # two can be compared at all.
    lim = (1 << 46) // 94548
    assert lim > (1 << 29)
    out.append(("wide contract", np.array([0, -(1 << 28), -(1 << 29), 0, 0, 0, 0, 0, 0, 0], dtype=np.int64),
                2, 16, 1))
    out.append(("wide contract 2", np.array([(1 << 29), 0, 0, 0, 0, 0, 0, 0, 0, 0], dtype=np.int64), 0, 16, 1))
    out.append(("extremes equal", np.array([ZMAX] * 10, dtype=np.int64), 5, 16, 1))

    # EVERY `frac` THE FABRIC MAY SEE.
    base = np.array([(3 << 16), (1 << 16), 0, -(2 << 16), (7 << 16), -(5 << 16)], dtype=np.int64)
    for frac in (0, 1, 8, 12, 16):
        out.append((f"frac {frac}", base, 4, frac, 8))

    # EVERY BATCH DIVISOR THE BOARD USES, on a row whose true class is negative after the subtract.
    z = np.array([(6 << 16), (2 << 16), 0, -(3 << 16), (11 << 16), 0, 0, 0, 0, 0], dtype=np.int64)
    for b in (1, 8, 64, 256):
        out.append((f"batch {b}", z, 0, 16, b))
    return out


def main():
    lines = ["// vec_softmax.txt: the row, then p and dz, from fixp_softmax.softmax_ce_int",
             "// fields: nclasses target frac batch, the logits in hex, then p in hex, then dz in hex"]
    total = 0
    tiny = 0
    neg = 0
    # EVERY ROW IS THE BLOCK'S WIDTH. The first version wrote six class rows for the `frac` and `batch` cases and ten
    # for the rest, and the block is built for one width: the bench read row one as a ten class row and failed on a
    # file that was doing what it said. A fixture with two shapes for one port tests the fixture.
    for name, z, target, frac, batch in rows():
        z = np.asarray(z, dtype=np.int64)
        if len(z) < 10:
            z = np.concatenate([z, np.zeros(10 - len(z), dtype=np.int64)])
        assert len(z) == 10, name
        n = len(z)
        p, dz, loss, stats = fs.softmax_ce_int(z.reshape(1, n), np.array([target]), batch=batch, frac=frac)
        p = p.reshape(n)
        dz = dz.reshape(n)
        assert p.min() >= 0
        for v in z:
            assert ZMIN <= int(v) <= ZMAX
        tiny += stats["tiny_true"]
        neg += int((dz < 0).sum())
        lines.append("%d %d %d %d" % (n, target, frac, batch))
        lines.append(" ".join("%012x" % (int(v) & ((1 << ZW) - 1)) for v in z))
        lines.append(" ".join("%08x" % int(v) for v in p))
        lines.append(" ".join("%08x" % (int(v) & 0xFFFFFFFF) for v in dz))
        # THE TWO FLAGS COME FROM THE REFERENCE AND NOT FROM THE PROBABILITIES. A `p` of zero at the true class does
        # not mean its exponential was zero: `p = e * 2^30 // s` is zero for any `e` below `s / 2^30`, and the
        # reference counts a different thing. Inferring the flag in the bench would test an inference instead of the
        # reference, so the reference's own numbers are written out.
        dead_row = 1 if int(stats["dead"]) else 0
        tiny_row = 1 if int(stats["tiny_true"]) else 0
        # THE LOSS IS A REPORTED NUMBER AND IT IS COMPARED ANYWAY. It never enters a gradient, so nothing downstream
        # would ever notice a wrong one, which is the reason to check it rather than the reason to skip it.
        lines.append("%d %d %08x" % (dead_row, tiny_row, int(loss) & 0xFFFFFFFF))
        total += 1
    (OUT / "vec_softmax.txt").write_text("\n".join(lines) + "\n")

    print("%d rows, %d tiny true classes, %d negative gradients" % (total, tiny, neg))
    if total < 40:
        raise SystemExit("softmax_vectors: too few rows")
    if tiny < 2:
        raise SystemExit("softmax_vectors: no row with a true class below the limit")
    if neg < 10:
        raise SystemExit("softmax_vectors: not enough negative gradients, the floor shift is untested")
    return total


if __name__ == "__main__":
    print("vec_softmax.txt: %d rows" % main())
