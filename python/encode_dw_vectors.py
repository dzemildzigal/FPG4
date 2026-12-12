"""Vectors for `tb_encode_dw`: the whole weight-gradient stage of ONE layer, the way `backward_fp4` runs it.

The point of this file is that nothing in it re-derives arithmetic. It calls the reference's own functions in the
reference's own order (docs/rtl-plan.md, fault 163: a block that re-implements a gated block is a second place for a bias
to hide) and writes out three things:

  A   the activation tensor's sixteen integers per tile row, so the RTL ENCODER makes the codes
  dZ  the loss gradient's sixteen integers per tile row, likewise
  dW  the answer the reference's `block_gemm` produced from the codes it encoded, at the point it chose

The draw is off: `encode_tiles(..., None, "up")` takes the nearest payload, and the RTL runs `STOCH = 0` so it takes the
nearest payload too. With a draw on, the two cannot be bit-identical by construction (ADR-035) and this bench would have
nothing to check.

Layer two is the layer, because its shapes are the ones the tile store holds whole: 128 images by 64 features of
activation (32 tiles) and 128 images by 16 classes of gradient (8 tiles), so `dW` is 64 by 12 and needs 32 records
(ADR-049: a record is sixteen rows of one column).
"""
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import block_gemm as BG
import fixp_train as F
import fixp_softmax as FS
import mnist
import model3_board as M3

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "rtl", "tb", "vec_encode_dw.txt")
LAYER = 2


def main():
    M3.IMAGES = 128
    wc, ws, bb, pp = M3.load_store()
    X, y = mnist.get_x_y_test(mnist.DATA)
    X = np.asarray(X)[:128]
    y = np.asarray(y)[:128].astype(np.int64)
    store = [dict(wc=wc[i], ws=ws[i], b=bb[i], pb=pp[i]) for i in range(len(wc))]
    caches = F.forward_fp4(F.input_int(X), F.input_point(), store, rot=True)

    # THE SAME TWO OPERANDS THE BACKWARD PASS HANDED THE WEIGHT GEMM, built by the reference's own encoder with the draw
    # off. `tile_encode_vectors.py` shows how these three lines were arrived at.
    lay, c = store[LAYER], caches[LAYER]
    off = F.fields_of()[2]
    P_A = F.decode_point(c["asc"])
    A = F.decode(c["ac"], np.repeat(c["asc"], F.BLOCK, axis=1), P_A)
    zq = F.shift_rn(c["z"], int(c["P"]) - off + 16)
    _p, dz, _loss, _stats = FS.softmax_ce_int(zq, y, frac=16)
    pdz = off - FS.Q
    dz, pdz = F.fit_bits(np.asarray(dz, dtype=np.int64), pdz)
    dZp = F.pad16(dz)

    acodes, atc = F.encode_tiles(A, P_A, None, "up")
    zcodes, ztc = F.encode_tiles(dZp, pdz, None, "up")

    # THE WEIGHT GRADIENT, FROM THE REFERENCE'S OWN block_gemm, at the reference's own point.
    n_out = int(np.asarray(lay["wc"]).shape[1])
    sa = np.repeat(np.ascontiguousarray(atc.T), F.BLOCK, axis=0)
    sw = np.repeat(ztc, F.BLOCK, axis=1)
    pg = F.gemm_point(sa, sw)
    dw, ovf, _ = BG.block_gemm(np.ascontiguousarray(acodes.T), sa, zcodes, sw, pg)
    if pg is None or ovf.any():
        raise SystemExit("the reference says the point is unusable or a block saturated")
    dw = dw[:, :n_out]
    dw, pg = F.fit_bits(dw, pg)

    R, C = A.shape
    Zr, Zc = dZp.shape
    lines = []
    lines.append("%d %d %d %d %d %d %d %d %d %d" % (
        R, C, P_A, R // 16, C // 16, Zr, Zc, pdz, Zr // 16, n_out))
    lines.append("%d %d %d %d %d" % (int(pg), C, n_out, C // 16, int(np.asarray(lay["wc"]).shape[1])))

    # THE CODES THE ENCODER MUST PRODUCE, and the integer each of them stands for at the tile's scale, so a failure can
    # say which of the two disagreed.
    for name, codes, tc, T in (("A", acodes, atc, A), ("dZ", zcodes, ztc, dZp)):
        nb_r, nb_c = codes.shape[0] // 16, codes.shape[1] // 16
        for rg in range(nb_r):
            for cg in range(nb_c):
                lines.append("%d" % int(tc[rg, cg]))
                for r in range(16):
                    lines.append(" ".join(str(int(v)) for v in T[rg * 16 + r, cg * 16:cg * 16 + 16]))
                for r in range(16):
                    lines.append(" ".join(str(int(v)) for v in codes[rg * 16 + r, cg * 16:cg * 16 + 16]))

    # THE ANSWER, one record per (block of sixteen features, class), element `m % 16`
    nrec = (C // 16) * n_out
    lines.append("%d" % nrec)
    for mblk in range(C // 16):
        for n in range(n_out):
            lines.append(" ".join(str(int(dw[mblk * 16 + i, n])) for i in range(16)))

    with open(OUT, "w") as f:
        f.write("\n".join(lines) + "\n")
    print("wrote %s: A %dx%d at point %d, dZ %dx%d at point %d, dW %dx%d at point %d, %d records"
          % (os.path.basename(OUT), R, C, P_A, Zr, Zc, pdz, C, n_out, int(pg), nrec))


if __name__ == "__main__":
    main()
