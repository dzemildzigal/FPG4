"""Vectors for `tb_hadamard16`: the block's rotation against `fixp_train.butterfly16` in exact integers.

The backward order is the one that ships: `rot_bwd(g) = butterfly16(g * signs)`, signs first. So each vector carries
the sixteen values, the sixteen signs, and Python's exact result at the wider point. Nothing here is a float.
"""
import os
import sys

import numpy as np

import fixp_train as F

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "rtl", "tb", "vec_hadamard16.txt")
NV = 96


def main():
    rng = np.random.default_rng(20261207)
    lim = (1 << 47) - 1
    rows = []
    # extremes first: the widest positive, the widest negative, and both in one block, so a width that is one bit
    # short fails on vector nought instead of on a random case that never reaches it
    rows.append((np.array([lim if i % 2 == 0 else -lim for i in range(16)], dtype=np.int64),
                 np.array([1 if i % 3 else -1 for i in range(16)], dtype=np.int64)))
    rows.append((np.array([-lim] * 16, dtype=np.int64), np.array([1] * 16, dtype=np.int64)))
    rows.append((np.array([lim] * 16, dtype=np.int64), np.array([1] * 16, dtype=np.int64)))
    for k in range(NV - 3):
        kind = k % 4
        if kind == 0:
            x = rng.integers(-lim, lim, size=16, dtype=np.int64)
        elif kind == 1:
            x = rng.integers(-1000, 1000, size=16, dtype=np.int64)      # small, so every sum stays small
        elif kind == 2:
            x = rng.integers(-(1 << 32), 1 << 32, size=16, dtype=np.int64)
        else:
            x = rng.integers(-3, 4, size=16, dtype=np.int64)            # tiny, where a sign error shows as a value
        s = rng.integers(0, 2, size=16, dtype=np.int64) * 2 - 1
        rows.append((x, s))
    n_neg = 0
    with open(OUT, "w") as f:
        f.write("# hadamard16 vectors: 16 values, 16 signs (1 or -1), backward result, then forward result at W+4 bits\n")
        f.write(f"{len(rows)}\n")
        for x, s in rows:
            yb = F.butterfly16((x * s)[None, :])[0]
            yf = F.butterfly16(x[None, :])[0] * s
            f.write(" ".join(str(int(v)) for v in x) + "\n")
            f.write(" ".join(str(int(v)) for v in s) + "\n")
            f.write(" ".join(str(int(v)) for v in yb) + "\n")
            f.write(" ".join(str(int(v)) for v in yf) + "\n")
            n_neg += int((np.asarray(yb) < 0).sum())
    print(f"HADAMARD_VECTORS {len(rows)} rows, {n_neg} negative outputs, wrote {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
