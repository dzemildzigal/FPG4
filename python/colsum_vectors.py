"""Vectors for `tb_dz_colsum`: the bias gradient against `fixp_train`, exact.

Each case is a batch of dZ rows and the two numbers `backward_fp4` produces from it: `fit_bits(dz.sum(axis=0), pdz)`,
which is the exact column sum and then the cut to forty bits with its point movement. The bench checks the sum and the
movement, which is the whole contract.

TWO KINDS OF CASE. Most cases are a hundred and twenty eight rows and come from real logits through
`softmax_ce_int`, so the gradients are the ones the last layer really produces. One case repeats a single row 4096
times, which is what forces the cut: with a dZ near 2^31 the sum needs 43 bits and `fit_bits` must shift it.
"""
import os
import sys

import numpy as np

import fixp_train as F
import fixp_softmax as S

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "rtl", "tb", "vec_colsum.txt")
Q = 30


def main():
    rng = np.random.default_rng(7)
    cases = []
    for k in range(6):
        rows = 128
        z = rng.integers(-(1 << 24), 1 << 24, size=(rows, 10), dtype=np.int64)
        y = rng.integers(0, 10, size=rows, dtype=np.int64)
        _, dz, _, _ = S.softmax_ce_int(z, y, frac=16)
        cases.append((rows, 0, np.asarray(dz, dtype=np.int64)))
    # the case that must be cut: one row of large gradients, repeated
    big = np.zeros((1, 10), dtype=np.int64)
    big[0, :] = [-(1 << 31) + 1, -123456789, -1, 0, 1, 999999, 1 << 30, -(1 << 30), 7, -7]
    cases.append((4096, 1, big))
    with open(OUT, "w") as f:
        f.write("# dz_colsum vectors: rows, repeat, sh, then 10 sums, then rows of 10 dZ values\n")
        f.write(f"{len(cases)}\n")
        nneg = 0
        for rows, rep, dz in cases:
            # A REPEATED CASE IS A BATCH, so its sum is the row times the count and not the row alone.
            s = (np.asarray(dz, dtype=np.int64)[0] * rows) if rep else np.asarray(dz, dtype=np.int64).sum(axis=0)
            cut, sh = F.fit_bits(s, F.OFFSET - Q if hasattr(F, "OFFSET") else 0, bits=40)
            f.write(f"{rows} {rep} {int(sh)}\n")
            f.write(" ".join(str(int(v)) for v in cut) + "\n")
            nneg += int((np.asarray(cut) < 0).sum())
            if rep:
                f.write(" ".join(str(int(v)) for v in dz[0]) + "\n")
            else:
                for r in range(rows):
                    f.write(" ".join(str(int(v)) for v in dz[r]) + "\n")
    print(f"COLSUM_VECTORS {len(cases)} cases, {nneg} negative sums, wrote {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
