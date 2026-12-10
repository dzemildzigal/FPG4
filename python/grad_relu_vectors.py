"""Vectors for `tb_grad_relu`: the rectifier's derivative, which is a mask.

`fixp_train.backward_fp4` writes `dz = np.where(caches[i-1]["z"] > 0, da, 0)`. So the vector carries a forward `z` at
48 bits, a gradient at 52 bits, and Python's masked result. The `z` values deliberately include zero and minus one:
`>` written as `>=` passes every block whose sums never sit on zero, and a rectifier's sums sit on zero constantly.
"""
import os
import sys

import numpy as np

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "rtl", "tb", "vec_grad_relu.txt")
N, NB = 64, 64


def main():
    rng = np.random.default_rng(11)
    lines = [f"{NB}"]
    n_zero = n_neg = n_pos = 0
    for b in range(NB):
        kind = b % 4
        if kind == 0:
            z = rng.integers(-(1 << 40), 1 << 40, size=N, dtype=np.int64)
        elif kind == 1:
            z = rng.integers(-3, 4, size=N, dtype=np.int64)            # dense around zero
        elif kind == 2:
            z = np.zeros(N, dtype=np.int64)                            # every sum on zero
        else:
            z = rng.integers(1, 1 << 20, size=N, dtype=np.int64)       # none masked
        da = rng.integers(-(1 << 50), 1 << 50, size=N, dtype=np.int64)
        dz = np.where(z > 0, da, 0)
        lines.append(" ".join(str(int(v)) for v in z))
        lines.append(" ".join(str(int(v)) for v in da))
        lines.append(" ".join(str(int(v)) for v in dz))
        n_zero += int((z == 0).sum())
        n_neg += int((z < 0).sum())
        n_pos += int((z > 0).sum())
    open(OUT, "w").write("\n".join(lines) + "\n")
    print(f"GRAD_RELU_VECTORS {NB} blocks, {n_pos} positive, {n_neg} negative, {n_zero} exactly zero, wrote {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
