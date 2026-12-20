#!/usr/bin/env python3
"""Vectors for tb_weight_reencode_loader: 10 forward weight tiles -> transposed tile-encoded lane writes.

Tile order is the forward weight view: output block b outer (n_out_blocks=2), reduction block g inner
(n_kb=5).  Each tile is 16 forward records (scale + 16 payload codes), and the expected output is the
transposed tile-encode (one tile scale, 16 records of 16 codes) from fixp_train.encode_tiles.
"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fixp_train as F

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "rtl", "tb", "vec_reencode_loader.txt")
P = 40
MAG = [0, 1, 2, 3, 4, 6, 8, 12]

def decode_record(ws, codes, P):
    sh = (ws >> 2) + 34 - P
    m = 4 + (ws & 3)
    out = []
    for c in codes:
        h = MAG[c & 7] * m
        if sh >= 0:
            v = h << sh
        else:
            n = -sh
            v = 0 if n >= 8 else (h + (1 << (n - 1))) >> n
        if c >> 3:
            v = -v
        out.append(v)
    return out

def main():
    nb, nkb = 2, 5
    lines = ["%d %d %d %d %d" % (P, 1, 1, nb, nkb)]
    for t in range(nb * nkb):
        b, g = divmod(t, nkb)
        scales = [50 + ((t * 3 + i) % 8) for i in range(16)]
        codes = [[((t * 7 + i * 5 + j * 3) % 15) + (1 if ((i + j + t) % 11 == 0) else 0)
                  for j in range(16)] for i in range(16)]
        T = [decode_record(scales[i], codes[i], P) for i in range(16)]
        tcodes, tsc = F.encode_tiles(np.asarray(T, dtype=np.int64), P, None, "up")
        tsc = int(tsc[0, 0])
        lines.append("%d" % tsc)
        for i in range(16):
            lines.append("%d " % scales[i] + " ".join("%d" % v for v in codes[i]))
        for i in range(16):                      # transposed output record i = codes.T[i] = column i
            lines.append(" ".join("%d" % int(v) for v in tcodes.T[i]))
    open(OUT, "w").write("\n".join(lines) + "\n")
    print("REENC_LOADER_VECTORS wrote %s: %d tiles" % (OUT, nb * nkb))

if __name__ == "__main__":
    main()
