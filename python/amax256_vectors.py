"""Vectors for `tb_amax256`: the maximum of a whole tile, which is what sets a tile's scale.

WHY 256 AND NOT 16. The forward pass blocks sixteen values along k and gives each block its own scale. The backward
pass blocks a sixteen by sixteen tile and gives all 256 values ONE scale (ADR-024, ADR-033), so the encoder's maximum
has to span 256 values. `amax16p` already streams groups of `UNITS` values until `in_last`, so the tile maximum needs
no new block; it needs this bench, at 256 values and sixteen units.

WHAT THE TILES ARE. Real weight tiles of the shipped 784-64-12 store, decoded to integers at the store's own point,
so the magnitudes are the ones the fabric will see. Then adversarial tiles: one spike at a different position in each,
a spike at the very last value, a tile of zeros, and a tile whose magnitude sits at the top of the 48 bit port.
"""
import os
import sys

import numpy as np

import fixp_train as F
import model3_board as M3

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "rtl", "tb", "vec_amax256.txt")


def main():
    M3.IMAGES = 8
    wc, ws, bb, pp = M3.load_store()
    tiles = []

    # real tiles: all of layer 2, the first eight of layer 1, all four of layer 3
    for i, want in ((1, None), (0, 8), (2, None)):
        P = F.decode_point(ws[i])
        W = F.decode_store(wc[i], ws[i], P)
        C = ((W.shape[1] + 15) // 16) * 16
        W = np.concatenate([W, np.zeros((W.shape[0], C - W.shape[1]), dtype=np.int64)], axis=1)
        for rg in range(W.shape[0] // 16):
            for cg in range(C // 16):
                if want is not None and len(tiles) >= want:
                    break
                tiles.append(W[rg*16:(rg+1)*16, cg*16:(cg+1)*16].copy())

    # one spike, at sixteen different positions including the first and the last value of the tile
    spikes = [0, 1, 15, 16, 31, 63, 64, 100, 127, 128, 191, 200, 240, 254, 255, 17]
    for k, pos in enumerate(spikes):
        t = np.zeros((16, 16), dtype=np.int64)
        t.reshape(-1)[pos] = 1000 + k
        tiles.append(t)
    # a negative spike of the same size must give the same magnitude
    t = np.zeros((16, 16), dtype=np.int64)
    t.reshape(-1)[37] = -(1 << 40)
    tiles.append(t)
    # zeros
    tiles.append(np.zeros((16, 16), dtype=np.int64))
    # the top of the port, which is the largest magnitude a 48 bit signed wire carries
    t = np.zeros((16, 16), dtype=np.int64)
    t.reshape(-1)[0] = -((1 << 47) - 1)
    tiles.append(t)

    lines = ["%d" % len(tiles)]
    for t in tiles:
        lines.append("%d" % int(np.abs(t).max()) if np.abs(t).max() else "0")
        for row in range(16):
            lines.append(" ".join(str(int(v)) for v in t[row]))
    open(OUT, "w").write("\n".join(lines) + "\n")
    mags = [int(np.abs(t).max()) for t in tiles]
    print("AMAX256_VECTORS %d tiles, %d real, magnitude range %d to %d, %d distinct answers, wrote %s"
          % (len(tiles), len(tiles) - 19, min(mags), max(mags), len(set(mags)), OUT))
    return 0


if __name__ == "__main__":
    sys.exit(main())
