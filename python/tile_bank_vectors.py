"""Vectors for `tb_tile_bank16`: the tile store of the backward pass, loaded with the real weight tiles.

WHAT A TILE IS. Sixteen by sixteen values that share one scale code, which is the shape `fixp_train.encode_tiles`
produces for the backward pass (ADR-024, ADR-033). This file writes the payload codes and the tile scale code of
every tile of the shipped 784-64-12 store, so the bench loads the numbers the fabric will actually hold.

THE ADDRESS MAP IS PART OF THE VECTOR. A record carries `base row_group col_group col_groups scale`, and the bench
computes the tile index as `base + row_group * col_groups + col_group`. So a swapped row group and column group
collides with another tile and the read back comparison fails. Writing the tile index directly would have hidden
that mistake.

FOUR SYNTHETIC TILES COME LAST, and they are the reason the bench can name a fault. Each holds ONE non zero cell, in
a different bank and a different nibble position, with its own scale code. A row and a column read of such a tile
disagree unless both indexes are right, so a bank or nibble that is swapped shows up as a wrong value rather than as
a plausible one.
"""
import os
import sys

import numpy as np

import fixp
import fixp_train as F
import model3_board as M3

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "rtl", "tb", "vec_tile_bank.txt")
NT = 256


def tiles_of(lay, base, rowgroups, colgroups):
    """Codes and tile scale codes of one layer's weight matrix, via the reference's own `encode_tiles`."""
    P = F.decode_point(lay["ws"])
    W = F.decode_store(lay["wc"], lay["ws"], P)
    R, C = W.shape
    # a tile needs both sides in whole blocks of sixteen, so the columns are padded with zeros
    W = np.concatenate([W, np.zeros((R, ((C + 15) // 16) * 16 - C), dtype=np.int64)], axis=1)
    codes, tc = F.encode_tiles(W, P, None, "up")
    out = []
    for rg in range(tc.shape[0]):
        for cg in range(tc.shape[1]):
            out.append(dict(base=base, rg=rg, cg=cg, cgs=tc.shape[1],
                            scale=int(tc[rg, cg]), codes=codes[rg*16:(rg+1)*16, cg*16:(cg+1)*16]))
    return out


def main():
    M3.IMAGES = 8
    wc, ws, bb, pp = M3.load_store()
    recs = []
    base = 0
    for i in range(len(wc)):
        lay = dict(wc=wc[i], ws=ws[i])
        r = tiles_of(lay, base, None, None)
        print("layer %d: %s held in %d tiles, base %d" % (i, np.asarray(wc[i]).shape, len(r), base))
        recs += r
        base += len(r)
    real = len(recs)

    # FOUR TILES, ONE LIVE CELL EACH. Only a correct (bank, nibble) pair finds the value.
    for k, (bank, nib, mag, sign, sc) in enumerate([(0, 0, 5, 0, 0x11), (7, 3, 6, 1, 0x22),
                                                    (15, 15, 3, 0, 0x33), (9, 12, 7, 1, 0x44)]):
        codes = np.zeros((16, 16), dtype=np.uint8)
        codes[bank, nib] = mag | (sign << 3)
        recs.append(dict(base=base, rg=0, cg=k, cgs=4, scale=sc, codes=codes))
    base += 4

    lines = ["%d %d" % (NT, len(recs))]
    for r in recs:
        lines.append("%d %d %d %d %d" % (r["base"], r["rg"], r["cg"], r["cgs"], r["scale"]))
        for row in range(16):
            lines.append(" ".join(str(int(v)) for v in r["codes"][row]))
    open(OUT, "w").write("\n".join(lines) + "\n")
    scales = sorted({int(r["scale"]) for r in recs})
    print("TILE_BANK_VECTORS %d records, %d real and 4 single cell, %d distinct scale codes, wrote %s"
          % (len(recs), real, len(scales), OUT))
    return 0


if __name__ == "__main__":
    sys.exit(main())
