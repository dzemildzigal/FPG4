"""Vectors for `tb_tile_encode`: the backward pass's encoder, integers in, a 16 by 16 tile out.

WHY THE CODES ARE NEAREST AND NOT DRAWN. The stochastic payload rule is already gated on its own (`ENC_SR`, 3,744
checks, both formats). This file exists to prove the ADDRESSING and the SCALE of a 16 by 16 tile: one scale from 256
values, one scale code per tile, and the payload of every value at that scale. So the draw is off, `encode_tiles` runs
with `rng=None`, and the reference codes are the nearest ones. A drawn code would make this file unreproducible and
would test the draw a second time instead of the tile.

WHAT THE FILE CARRIES, per tile: the sixteen integers of each of the sixteen rows, the tile's scale code, and the sixteen
payload codes of each row. The bench writes the integers into `grad_window` in image order, lets `tile_encode` code them
into `tile_bank16`, and compares every code and every scale against this file.

THE JOIN IS TWO WAYS ROUND. The same records are read back from `tile_bank16` and fed to `lane_array` by `dgemm`, and
the accumulators are compared with `block_gemm` run on the SAME codes, which is what `python/tile_path_vectors.py`
carries.
"""
import os
import sys

import numpy as np

import block_gemm as BG
import fixp
import fixp_softmax as FS
import fixp_train as F
import model3_board as M3
import mnist

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "rtl", "tb", "vec_tile_encode.txt")


def main():
    M3.IMAGES = 128
    wc, ws, bb, pp = M3.load_store()
    X, y = mnist.get_x_y_test(mnist.DATA)
    X = np.asarray(X)[:128]
    y = np.asarray(y)[:128].astype(np.int64)
    store = [dict(wc=wc[i], ws=ws[i], b=bb[i], pb=pp[i]) for i in range(len(wc))]
    caches = F.forward_fp4(F.input_int(X), F.input_point(), store, rot=True)

    # ONE LAYER'S TWO OPERANDS, both encoded with the nearest payload so the file reproduces to the byte
    i = 2                                        # the last layer: A is 64 wide, dZ is 16 wide
    lay = store[i]
    c = caches[i]
    # THE ACTIVATION HAS ITS OWN POINT AND IT IS NOT THE WEIGHT'S. `backward_fp4` writes
    # `PA = decode_point(c["asc"])` and decodes the activation at that point. Decoding it at the weight point gave 47 bit
    # integers, which is how this line was found.
    P_A = F.decode_point(c["asc"])
    A = F.decode(c["ac"], np.repeat(c["asc"], F.BLOCK, axis=1), P_A)
    # dZ of this layer, from the softmax, then cut to forty bits as `backward_fp4` cuts it
    off = F.fields_of()[2]
    zq = F.shift_rn(c["z"], int(c["P"]) - off + 16)
    _p, dz, _loss, _stats = FS.softmax_ce_int(zq, y, frac=16)
    pdz = off - FS.Q
    dz, pdz = F.fit_bits(np.asarray(dz, dtype=np.int64), pdz)

    lines = []
    ntile = 0
    for name, T, P in (("A", A, P_A), ("dZ", F.pad16(dz), pdz)):
        R, C = T.shape
        if R % 16 or C % 16:
            raise SystemExit("%s is %dx%d, a tile needs both sides in blocks of sixteen" % (name, R, C))
        codes, tc = F.encode_tiles(T, P, None, "up")          # rng None, so the nearest payload
        nb_r, nb_c = R // 16, C // 16
        lines.append("%s %d %d %d %d" % (name, R, C, P, nb_r * nb_c))
        for rg in range(nb_r):
            for cg in range(nb_c):
                lines.append("%d" % int(tc[rg, cg]))          # the tile's one scale code
                # the sixteen integers of each of the sixteen rows, then the sixteen codes of each row
                for r in range(16):
                    lines.append(" ".join(str(int(v)) for v in T[rg*16 + r, cg*16:cg*16 + 16]))
                for r in range(16):
                    lines.append(" ".join(str(int(v)) for v in codes[rg*16 + r, cg*16:cg*16 + 16]))
                ntile += 1
        print("%s: %dx%d at point %d, %d tiles, widest integer %d bits, %d distinct scale codes"
              % (name, R, C, P, nb_r * nb_c, int(np.abs(T).max()).bit_length(), len({int(v) for v in tc.ravel()})))
    open(OUT, "w").write("%d\n" % ntile + "\n".join(lines) + "\n")
    print("TILE_ENCODE_VECTORS %d tiles over 2 operands, wrote %s" % (ntile, OUT))
    return 0


if __name__ == "__main__":
    sys.exit(main())
