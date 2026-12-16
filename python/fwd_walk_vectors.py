"""Vectors for `tb_stage_fwd`: ONE LAYER'S FORWARD WALK on the training engine (1-D blocks of sixteen along K).

The forward pass is the inference path's GEMM: `block_gemm(ac, asc, wc, ws, P)` on 1-D block codes. The fixture feeds
the RTL store with the same payload and scale codes the reference's own encoder produced, and checks the drained
accumulators against the reference's own `block_gemm`. Nothing here re-derives arithmetic.

Layout, matching `forward_seq`'s 1-D form:
  A block (m, kb):  address ac_base + m*kb_count + kb   codes ac[m][kb*16:+16], scale asc[m][kb]
  W block (kb, n):  address wc_base + kb*n_count + n   codes wc[kb*16:+16][n], scale ws[kb][n]
  answers:          word index (m*n_count + n0)/LANES, lanes n0..n0+3

Shapes: layer 2 of the MNIST store, 128 images x 64 features -> 16 (padded) classes: kb_count 4, n 16, m 128.
"""
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fixp_train as F
import block_gemm as BG
import mnist
import model3_board as M3

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "rtl", "tb", "vec_fwd_walk.txt")
LAYER = 2
AC_BASE = 0
WC_BASE = 512


def main():
    M3.IMAGES = 128
    wc, ws, bb, pp = M3.load_store()
    X, y = mnist.get_x_y_test(mnist.DATA)
    X = np.asarray(X)[:128]
    store = [dict(wc=wc[i], ws=ws[i], b=bb[i], pb=pp[i]) for i in range(len(wc))]
    caches = F.forward_fp4(F.input_int(X), F.input_point(), store, rot=True)
    lay, c = store[LAYER], caches[LAYER]
    ac, asc = c["ac"], c["asc"]
    w = lay["wc"]
    wsc = lay["ws"]
    M, K = ac.shape
    N = w.shape[1]
    kb = K // 16
    P = F.P_FORCE[LAYER] if F.P_FORCE is not None else F.gemm_point(asc, wsc, F.FMT)
    if P is None:
        raise SystemExit("no live block: the fixture has nothing to check")
    P = int(P)
    acc, ovf, nan = BG.block_gemm(ac, asc, w, wsc, P, F.FMT)
    if ovf.any():
        raise SystemExit("fixture overflow")
    with open(OUT, "w") as f:
        f.write("%d %d %d %d %d %d %d %d\n" % (M, N, kb, P, AC_BASE, WC_BASE, 16, 0))
        # A blocks, m outer kb inner
        for m in range(M):
            for b in range(kb):
                codes = ac[m, b * 16:(b + 1) * 16]
                f.write(" ".join(str(int(x)) for x in codes) + " %d\n" % int(asc[m, b]))
        # W blocks, kb outer n inner
        for b in range(kb):
            for n in range(N):
                codes = w[b * 16:(b + 1) * 16, n]
                f.write(" ".join(str(int(x)) for x in codes) + " %d\n" % int(wsc[b, n]))
        # answers m outer n inner
        for m in range(M):
            f.write(" ".join(str(int(x)) for x in acc[m]) + "\n")
    print("wrote", OUT, "M", M, "N", N, "kb", kb, "P", P)


if __name__ == "__main__":
    main()
