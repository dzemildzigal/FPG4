"""Vectors for `tb_grad_walk`: one whole dW tensor, stitched from the reference's own calls.

WHY STITCH AND NOT RE-DERIVE. `backward_fp4` calls `block_gemm` once per group of output columns, so the reference's own
dW is several calls laid side by side. This file records every call, groups the ones that share M, K, the reduction
count and the point, concatenates them along the columns, and then **checks the concatenation against
`backward_fp4`'s returned gradient**. If a group does not reproduce the reference's own answer, the file is not written:
the stitch is verified, not assumed.

WHAT THE WALK DOES WITH IT. `dgemm` walks output row m, then groups of four columns, then the reduction blocks. One call
of this file is one pass of that machine over the whole tensor: M rows, N columns, eight reduction blocks. The bench
takes the sixteen answers of every (m block, column) pair as one record of the gradient tensor, which is the same
record shape the optimizer reads.
"""
import json
import os
import sys

import numpy as np

import block_gemm as BG
import fixp
import fixp_train as F
import model3_board as M3
import mnist

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "rtl", "tb", "vec_grad_walk.txt")
LAYER = 1          # the 64 x 64 weight: four blocks of sixteen along the rows, sixty-four columns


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
    store = [dict(wc=wc[i], ws=ws[i], b=bb[i], pb=pp[i]) for i in range(len(wc))]
    cfg = F.rung_settings("L7d")
    caches = F.forward_fp4(X, p_in, store, cfg["rot"], F.FMT)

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
        grads, loss, _stats = F.backward_fp4(caches, store, y, Rec(20261208), cfg["rot"], F.FMT)
    finally:
        BG.block_gemm = real
        F.block_gemm.block_gemm = real

    want = np.asarray(grads[LAYER]["g"], dtype=np.int64)       # the reference's own dW: (features, outputs)
    M, N = want.shape
    print("layer %d dW is %d by %d, %d values" % (LAYER, M, N, M * N))

    # every recorded call that can belong to this tensor: same M, same reduction, same point
    cand = [c for c in calls if c["a"].shape[0] == M and c["acc"].shape[0] == M]
    groups = {}
    for c in cand:
        groups.setdefault((c["a"].shape[1], c["sa"].shape[1], c["p"]), []).append(c)
    pick, stitched = None, None
    for key, g in groups.items():
        if sum(c["acc"].shape[1] for c in g) != N:
            continue
        acc = np.concatenate([c["acc"] for c in g], axis=1)
        if np.array_equal(acc[:, :N], want):
            pick, stitched = g, acc
            print("stitched %d calls at K %d, %d blocks, point %d: EQUALS the reference's dW"
                  % (len(g), key[0], key[1], key[2]))
            break
    if pick is None:
        raise SystemExit("no group of recorded calls reproduces the reference's dW: the stitch is not verified")

    K = pick[0]["a"].shape[1]
    nb = pick[0]["sa"].shape[1]
    p = pick[0]["p"]
    a = np.concatenate([c["a"] for c in pick], axis=1)          # (M, N) codes for the activation operand
    sa = np.concatenate([c["sa"] for c in pick], axis=1)        # (M, N) scale codes
    # the weight operand and its scales do not change across the column groups: each call carries its own copy
    w = pick[0]["w"]
    sw = pick[0]["sw"]
    for c in pick[1:]:
        if not np.array_equal(c["w"], w):
            raise SystemExit("the operand differs between the column groups, so one pass cannot cover them")
    if not np.array_equal(sw, pick[0]["sw"]):
        raise SystemExit("the operand's scales differ between the column groups")

    lines = ["%d %d %d %d %d" % (M, K, N, nb, p)]
    for m in range(M):
        lines.append(" ".join(str(int(v)) for v in a[m]))
    for m in range(M):
        lines.append(" ".join(str(int(v)) for v in sa[m]))
    for k in range(K):
        lines.append(" ".join(str(int(v)) for v in w[k]))
    for b in range(nb):
        lines.append(" ".join(str(int(v)) for v in sw[b]))
    for m in range(M):
        lines.append(" ".join(str(int(v)) for v in stitched[m]))

    # the same answers as records: sixteen rows of one column, block by block down the features
    nblk = M // 16
    rec = np.zeros((nblk * N, 16), dtype=np.int64)
    for b in range(nblk):
        for n in range(N):
            rec[b * N + n] = stitched[b * 16:(b + 1) * 16, n]
    for r in range(rec.shape[0]):
        lines.append(" ".join(str(int(v)) for v in rec[r]))

    open(OUT, "w").write("\n".join(lines) + "\n")
    print("GRAD_WALK_VECTORS M %d K %d N %d blocks %d point %d, %d records, widest accumulator %d bits, wrote %s"
          % (M, K, N, nb, p, rec.shape[0], int(np.abs(stitched).max()).bit_length(), OUT))
    return 0


if __name__ == "__main__":
    sys.exit(main())
