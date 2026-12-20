#!/usr/bin/env python3
"""Integer tile input fixture for tile_reencode emit_both mode, derived from vec_reencode.txt."""
import os
import numpy as np
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fixp_train as F
BASE = os.path.dirname(os.path.abspath(__file__))
src = os.path.join(BASE, "..", "rtl", "tb", "vec_reencode.txt")
out = os.path.join(BASE, "..", "rtl", "tb", "vec_reencode_int.txt")
it = iter(open(src).read().split())
P = int(next(it)); up = int(next(it))
scales = []; codes = []
for i in range(16):
    scales.append(int(next(it)))
    codes.append([int(next(it)) for _ in range(16)])
tscale = int(next(it))
want_row = [[int(next(it)) for _ in range(16)] for _ in range(16)]
want_tr = [[int(next(it)) for _ in range(16)] for _ in range(16)]
MAG = [0, 1, 2, 3, 4, 6, 8, 12]
T = []
for i in range(16):
    row = []
    for c in codes[i]:
        h = MAG[c & 7] * (4 + (scales[i] & 3))
        sh = (scales[i] >> 2) + 34 - P
        v = h << sh if sh >= 0 else ((h + (1 << (-sh - 1))) >> (-sh))
        row.append(-v if (c >> 3) else v)
    T.append(row)
lines = ["%d %d %d" % (P, up, tscale)]
for r in T: lines.append(" ".join(str(v) for v in r))
for r in want_row: lines.append(" ".join(str(v) for v in r))
for r in want_tr: lines.append(" ".join(str(v) for v in r))
open(out, "w").write("\n".join(lines) + "\n")
print("wrote", out)
