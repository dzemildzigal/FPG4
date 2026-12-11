"""Vectors for `tb_dgemm`: the backward pass's two GEMM families, with the reference's own operands.

WHY THIS IS THE JOIN. `dW = A^T dZ` sums over the batch and `dA = dZ W^T` sums over the classes. They differ only in
which of the two axes the reduction runs along, and the fabric must give the same numbers as `block_gemm`. So this
file does not re-derive anything: it calls `fixp_train.backward_fp4` with a recording wrapper around
`block_gemm.block_gemm` and writes out the exact arrays the reference passed, together with the exact accumulator
the reference got. The bench then feeds those arrays to `lane_array` and compares.

WHICH TWO CALLS. The last layer's weight gradient (M 64 features, K 128 batch, N 16 classes, eight blocks of sixteen)
and the first hidden layer's gradient down (M 128 images, K 16 classes, N 64 features, one block). One call of each
family, at the sizes the fixture uses.

THE DRAW IS SEEDED. `backward_fp4` rounds the payloads stochastically, so the codes depend on the draw. A fixed seed
makes this file reproducible to the byte, which is what a bench needs; the arithmetic below does not care which codes
it gets.
"""
import json
import os
import sys

import numpy as np

import block_gemm as BG
import fixp
import fixp_softmax as S
import fixp_train as F
import model3_board as M3
import mnist

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "rtl", "tb", "vec_dgemm.txt")
WANT = [0, 3]          # which recorded block_gemm calls to write: the last layer's dW and the hidden layer's dA
NAMES = {0: "dW of the last layer", 3: "dA of the first hidden layer"}


class Rec:
    """A deterministic stand-in for a numpy generator, so `encode_tiles` draws the same payloads every run."""
    def __init__(self, seed):
        self.r = np.random.default_rng(seed)

    def integers(self, low, high, size, dtype=np.int64):
        return self.r.integers(low, high, size=size, dtype=dtype)


def main():
    M3.IMAGES = 128
    wc, ws, bb, pp = M3.load_store()
    X, y = mnist.get_x_y_test(mnist.DATA)
    X = np.asarray(X)[:128]
    y = np.asarray(y)[:128].astype(np.int64)
    p_in = F.input_point()
    x = F.input_int(X)
    store = [dict(wc=wc[i], ws=ws[i], b=bb[i], pb=pp[i]) for i in range(len(wc))]
    caches = F.forward_fp4(x, p_in, store, rot=True)

    calls = []
    real = BG.block_gemm

    def recording(a_codes, sa, w_codes, sw, p_exp, fmt="UE6M2", trace=False):
        out = real(a_codes, sa, w_codes, sw, p_exp, fmt, trace)
        calls.append(dict(a=np.array(a_codes), sa=np.array(sa), w=np.array(w_codes),
                          sw=np.array(sw), p=int(p_exp), acc=np.array(out[0])))
        return out

    BG.block_gemm = recording
    F.block_gemm.block_gemm = recording
    try:
        F.backward_fp4(caches, store, y, Rec(20261208), rot=True)
    finally:
        BG.block_gemm = real
        F.block_gemm.block_gemm = real

    print("recorded %d block_gemm calls" % len(calls))
    chosen = [calls[k] for k in WANT]
    lines = ["%d" % len(chosen)]
    for k, c in zip(WANT, chosen):
        M, K = c["a"].shape
        N = c["w"].shape[1]
        nb = c["sa"].shape[1]
        if c["sw"].shape != (nb, N) or c["a"].shape[1] != K or c["w"].shape[0] != K:
            raise SystemExit("call %d: the shapes do not line up" % k)
        print("  %s: M %d K %d N %d blocks %d point %d, widest accumulator %d bits"
              % (NAMES[k], M, K, N, nb, c["p"], int(np.abs(c["acc"]).max()).bit_length()))
        lines.append("%d %d %d %d %d" % (M, K, N, nb, c["p"]))
        for m in range(M):
            lines.append(" ".join(str(int(v)) for v in c["a"][m]))
        for m in range(M):
            lines.append(" ".join(str(int(v)) for v in c["sa"][m]))
        for kk in range(K):
            lines.append(" ".join(str(int(v)) for v in c["w"][kk]))
        for b in range(nb):
            lines.append(" ".join(str(int(v)) for v in c["sw"][b]))
        for m in range(M):
            lines.append(" ".join(str(int(v)) for v in c["acc"][m]))
    open(OUT, "w").write("\n".join(lines) + "\n")
    print("DGEMM_VECTORS %d cases, wrote %s" % (len(chosen), OUT))
    return 0


if __name__ == "__main__":
    sys.exit(main())
