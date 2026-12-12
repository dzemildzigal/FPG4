"""Vectors for `tb_encode_da`: one layer's whole ACTIVATION-gradient stage, from the reference's own calls.

`dA = dZ W^T` reduces along the CLASSES, so both operands are sixteen classes wide:

  dZ   one image by sixteen classes      -> the store's COLUMN read of eight tiles at base 512
  W    one feature by sixteen classes    -> the store's QUAD read of four tiles at base 0

The fixture holds the integers of both operands (so the RTL encoder chooses the scales), the codes the reference's
encoder chose, and the answer `backward_fp4` produced with `block_gemm`. Nothing here re-derives arithmetic: every number
is the return value of a reference function called in the reference's own order.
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

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "rtl", "tb", "vec_encode_da.txt")
LAYER = 2


def main():
    M3.IMAGES = 128
    wc, ws, bb, pp = M3.load_store()
    X, y = mnist.get_x_y_test(mnist.DATA)
    X = np.asarray(X)[:128]
    y = np.asarray(y)[:128].astype(np.int64)
    store = [dict(wc=wc[i], ws=ws[i], b=bb[i], pb=pp[i]) for i in range(len(wc))]
    caches = F.forward_fp4(F.input_int(X), F.input_point(), store, rot=True)

    lay, c = store[LAYER], caches[LAYER]
    off = F.fields_of()[2]
    zq = F.shift_rn(c["z"], int(c["P"]) - off + 16)
    _p, dz, _loss, _stats = FS.softmax_ce_int(zq, y, frac=16)
    pdz = off - FS.Q
    dz, pdz = F.fit_bits(np.asarray(dz, dtype=np.int64), pdz)
    dZp = F.pad16(dz)
    zcodes, ztc = F.encode_tiles(dZp, pdz, None, "up")

    # THE WEIGHT COPY THE BACKWARD PASS ENCODES FOR THE ACTIVATION GRADIENT, at its own point.
    PW = F.decode_point(lay["ws"])
    W = F.decode_store(lay["wc"], lay["ws"], PW)
    Wp = F.pad16(W)
    wt_codes, wtc = F.encode_tiles(Wp, PW, None, "up")

    sa2 = np.repeat(ztc, F.BLOCK, axis=0)
    sw2 = np.repeat(np.ascontiguousarray(wtc.T), F.BLOCK, axis=1)
    pa2 = F.gemm_point(sa2, sw2)
    da, ovf, _ = BG.block_gemm(zcodes, sa2, np.ascontiguousarray(wt_codes.T), sw2, pa2)
    if pa2 is None or ovf.any():
        raise SystemExit("the reference says the point is unusable or a block saturated")

    # THE WEIGHT COPY IS EMITTED TRANSPOSED. `backward_fp4` hands the GEMM `np.ascontiguousarray(wt_codes.T)`, and the
    # store holds a tile with its BANK on the tensor's second axis and its PAYLOAD on the first. For the B operand the
    # second axis is the OUTPUT feature and the first is the CLASS it reduces; so the integers the encoder must see are
    # `Wp.T` (rows = classes, columns = features) and the codes are `wt_codes.T`. `da_addr`'s own port names say the same
    # thing: `w_bank` is four features.
    Wt = np.ascontiguousarray(Wp.T)
    Wr, Wc = Wt.shape                      # the header describes the file, and the file holds the transposed view
    cwt = np.ascontiguousarray(wt_codes.T)
    twt = np.ascontiguousarray(wtc.T)

    lines = []
    Zr, Zc = dZp.shape
    lines.append("%d %d %d %d %d %d %d %d %d %d %d" % (
        Zr, Zc, pdz, Zr // 16, Zc // 16,
        Wr, Wc, PW, Wr // 16, Wc // 16,
        int(pa2)))
    lines.append("%d %d %d" % (da.shape[0], da.shape[1], 1))

    # THE TWO STAGES AFTER THE GEMM, from the reference's own functions: the rotation with its signs first and its point
    # two lower, and the rectifier whose mask is the PREVIOUS layer's pre-activation. `backward_fp4` keeps both inside the
    # loop, so this file calls the same two functions in the same order rather than re-deriving them.
    dar = F.rot_bwd(da)
    pmask = int(caches[LAYER - 1]["P"])
    zmask = np.asarray(caches[LAYER - 1]["z"], dtype=np.int64)
    if zmask.shape != da.shape:
        raise SystemExit("the mask is %s and dA is %s; the previous layer's pre-activation must match this layer's input"
                         % (zmask.shape, da.shape))
    dznext = np.where(zmask > 0, dar, 0)

    for name, codes, tc, T in (("dZ", zcodes, ztc, dZp), ("W", cwt, twt, Wt)):
        nb_r, nb_c = codes.shape[0] // 16, codes.shape[1] // 16
        lines.append("%s" % name)
        for rg in range(nb_r):
            for cg in range(nb_c):
                lines.append("%d" % int(tc[rg, cg]))
                for r in range(16):
                    lines.append(" ".join(str(int(v)) for v in T[rg * 16 + r, cg * 16:cg * 16 + 16]))
                for r in range(16):
                    lines.append(" ".join(str(int(v)) for v in codes[rg * 16 + r, cg * 16:cg * 16 + 16]))

    # THE ANSWER, one record per (block of sixteen images, feature), element `i % 16`
    nrec = (da.shape[0] // 16) * da.shape[1]
    lines.append("%d" % nrec)
    for ib in range(da.shape[0] // 16):
        for f in range(da.shape[1]):
            lines.append(" ".join(str(int(da[ib * 16 + i, f])) for i in range(16)))

    # THE ROTATION AND THE RECTIFIED RESULT, one record per (block of sixteen images, feature) like the GEMM's answer
    lines.append("%d" % int(pa2 - 2))
    for arr in (dar, dznext):
        for ib in range(arr.shape[0] // 16):
            for f in range(arr.shape[1]):
                lines.append(" ".join(str(int(arr[ib * 16 + i, f])) for i in range(16)))
    # AND THE MASK ITSELF, so the bench can check the store's mask bits against the reference rather than against itself
    for ib in range(zmask.shape[0] // 16):
        for f in range(zmask.shape[1]):
            lines.append(" ".join("1" if int(zmask[ib * 16 + i, f]) > 0 else "0" for i in range(16)))

    with open(OUT, "w") as f:
        f.write("\n".join(lines) + "\n")
    print("wrote %s: dZ %dx%d at %d, W %dx%d at %d, dA %dx%d at %d, rotated at %d, %d records, |dA| max %d, "
          "%d of %d masked values kept"
          % (os.path.basename(OUT), Zr, Zc, pdz, Wr, Wc, PW, da.shape[0], da.shape[1], int(pa2), int(pa2 - 2),
             nrec, int(np.abs(da).max()), int((zmask > 0).sum()), zmask.size))


if __name__ == "__main__":
    main()
