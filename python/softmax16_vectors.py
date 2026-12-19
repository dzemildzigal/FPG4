"""Vectors for the 16-class softmax staging block on the board/simulation."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fixp_softmax as S
import fixp_train as F
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "rtl", "tb", "softmax16_vectors.txt")

def row(shift, frac, target, bshift, raw):
    raw = np.asarray(raw, dtype=np.int64)
    zq = np.asarray(F.shift_rn(raw, shift), dtype=np.int64)
    p, dz, loss, st = S.softmax_ce_int(zq[None, :], np.asarray([target]), frac=frac)
    return shift, frac, target, bshift, raw, p[0], dz[0], int(st["dead"]), int(st["tiny_true"]), int(loss)

def main():
    rows = []
    rng = np.random.default_rng(7)
    rows.append(row(0, 16, 3, 0, [int(v) for v in rng.integers(-400000, 400000, 16)]))
    rows.append(row(8, 16, 10, 0, [int(v) for v in rng.integers(-4000, 4000, 16)]))
    rows.append(row(-4, 16, 0, 0, [int(v) for v in rng.integers(-30000, 30000, 16)]))
    z = [0] + [-200000 - 70000 * i for i in range(1, 16)]
    rows.append(row(0, 16, 5, 0, z))
    rows.append(row(0, 16, 0, 0, [0] * 16))
    with open(OUT, "w") as f:
        f.write("%d\n" % len(rows))
        for shift, frac, target, bshift, raw, p, dz, dead, tiny, loss in rows:
            f.write("%d %d %d %d\n" % (shift, frac, target, bshift))
            f.write(" ".join(str(int(v)) for v in raw) + "\n")
            f.write(" ".join(str(int(v)) for v in p) + "\n")
            f.write(" ".join(str(int(v)) for v in dz) + "\n")
            f.write("%d %d %d\n" % (dead, tiny, loss))
    print("wrote", OUT, len(rows), "rows")

if __name__ == "__main__":
    main()
