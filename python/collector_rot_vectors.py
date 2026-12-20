#!/usr/bin/env python3
"""Fixture for collector_wide forward rotation: rot_fwd = butterfly16(x) * HAD_SIGNS."""
import os
import random
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fixp_train as F

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "rtl", "tb", "vec_collector_rot.txt")
ROWS = 2
BLOCK = 16
LANES = 64


def sx48(x):
    x = int(x) & ((1 << 48) - 1)
    return x - (1 << 48) if x & (1 << 47) else x


def main():
    rng = random.Random(707)
    lines = [str(ROWS)]
    for r in range(ROWS):
        vals = [rng.randrange(-5000, 5001) for _ in range(LANES)]
        lines.append(" ".join("%012x" % (v & ((1 << 48) - 1)) for v in vals))
        for b in range(4):
            blk = np.array(vals[b * BLOCK:(b + 1) * BLOCK], dtype=np.int64)
            rot = F.rot_fwd(blk)
            # the 48-bit carrier the collector passes to the encoder
            v48 = np.array([sx48(int(x)) for x in rot], dtype=np.int64)
            mags = [int(abs(x)) for x in v48]
            signs = 0
            pos = 0
            for i, x in enumerate(v48):
                if x < 0:
                    signs |= 1 << i
                if x != 0 and x > 0:
                    pos |= 1 << i
            lines.append(" ".join("%012x" % m for m in mags) + " %04x %04x" % (pos, signs))
    open(OUT, "w").write("\n".join(lines) + "\n")
    print("collector_rot_vectors: %d rows, %d blocks -> %s" % (ROWS, ROWS * 4, OUT))


if __name__ == "__main__":
    main()
