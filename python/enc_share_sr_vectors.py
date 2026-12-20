#!/usr/bin/env python3
"""Fixture for enc_share stochastic rounding: two independent LFSR streams, continuous draws.

Stream 0 is the backward stream (seed [run_seed, 1]); stream 1 is the store stream
(seed [run_seed, 9]).  The encoder loads both states once, then each stream advances
only while it is selected.  Every expected payload uses the exact Fraction rule
(`payload_quant_vectors.expect_sr`) and the same continuous `BitsRNG` stream.
"""
import os
import random
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bitsrng
import enc_block_vectors as EV
import fixp_train as F
from payload_quant_vectors import expect_sr

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "rtl", "tb", "vec_enc_share_sr_UE6M2.txt")
FMT = F.FMT
BLOCK = 16
RUN_SEED = 4242
NBLK = 12


def signed_hex(v):
    return "%012x" % (int(v) & ((1 << 48) - 1))


def make_blocks(seed_tag):
    g = bitsrng.BitsRNG(seed=[RUN_SEED, seed_tag], mode="lfsr16", lanes=1)
    seed = int(g.state[0])
    rng = random.Random(100 + seed_tag)
    rows = []
    for n in range(NBLK):
        p_exp = (40, 44, 62, 24)[n % 4]
        up = n & 1
        # values around a wide range without clipping everything
        if n % 5 == 0:
            base = 1 << (min(p_exp, 47) - 5)
            vals = [int(base * ((k % 7) - 3) / 4) for k in range(BLOCK)]
        else:
            sh = (12, 22, 28, 32, 36, 40, 44)[n % 7]
            vals = [rng.randrange(-(1 << sh), (1 << sh) + 1) for _ in range(BLOCK)]
        sc, nearest, clip = EV.one_block(vals, p_exp, up, FMT)
        draws = [int(round(float(x) * 65536.0)) & 0xFFFF for x in g.random(BLOCK)]
        codes = [expect_sr(vals[i], sc, FMT, p_exp, draws[i])[0] for i in range(BLOCK)]
        moved = sum(1 for a, b in zip(codes, nearest) if a != b)
        rows.append((p_exp, up, vals, sc, codes, clip, moved))
    return seed, rows


def main():
    back_seed, back_rows = make_blocks(1)
    store_seed, store_rows = make_blocks(9)
    moved = sum(r[6] for r in back_rows + store_rows)
    with open(OUT, "w") as f:
        f.write("%04x %04x\n" % (back_seed, store_seed))
        for stream, rows in ((0, back_rows), (1, store_rows)):
            for p_exp, up, vals, sc, codes, clip, _moved in rows:
                f.write("%d %d %d %s %02x %s %d\n" % (
                    stream, p_exp, up, " ".join(signed_hex(v) for v in vals), sc,
                    " ".join("%x" % c for c in codes), clip))
    print("enc_share_sr: back seed %04x store seed %04x, %d blocks, %d codes moved -> %s"
          % (back_seed, store_seed, 2 * NBLK, moved, OUT))
    if moved < 50:
        raise SystemExit("enc_share_sr: too few moved codes (%d)" % moved)


if __name__ == "__main__":
    main()
