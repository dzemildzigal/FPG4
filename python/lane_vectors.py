"""
lane_vectors.py: write the test vectors that the RTL lane must reproduce bit for bit.

Run from python/:  uv run python lane_vectors.py
Output:            ../rtl/tb/vec_lane_UE6M2.txt and ../rtl/tb/vec_lane_UE5M3.txt

THE REFERENCE IS intmodel.py. This file only chooses WHICH blocks to send. Every expected number comes from the
integer model, which tests/test_intmodel.py checks against exact float arithmetic. The testbench rtl/tb/tb_lane.sv
reads these lines and holds no reference of its own.

ONE LINE IS ONE BLOCK. Eight fields, separated by spaces:

  clr   1 when this block starts a new output element. The testbench drains the pipeline, clears, then sends.
  gap   idle cycles before this block. 0 means the block follows the previous one with no bubble.
  a     the 16 payload codes of the first operand, 4 bits each, element 0 in the lowest nibble, 16 hex digits
  w     the same for the second operand
  sa    the scale code of the first operand, 2 hex digits
  sw    the scale code of the second operand
  acc   the 48 bit accumulator AFTER this block, two's complement, 12 hex digits
  ovf   the sticky overflow flag after this block, 0 or 1
  nan   the sticky NaN flag after this block, 0 or 1. A NaN scale code (FF) raises it and adds nothing.

THE SCENARIOS, and what each one catches:

  sweep      one block per reduction at every E from -P to the top: the alignment at every offset, both signs
  extremes   the largest payloads and mantissas at every E: the widest term the datapath can see
  typical    49-block reductions, E mostly 0 to 20 with a few negatives, random bubbles: streaming and `en`
  rails      saturation at both rails and the way back off the rail: the overflow rule (spec 5.6)
  wild       short reductions with E up to 34: the flag for E above 27 and saturation by chance
  zeros      blocks of zeros and negative zeros: nothing may move
  nan        a block whose scale code is FF: the flag rises, stays up to the end of the element, adds nothing
"""
import pathlib
import random

import intmodel as im

OUT = pathlib.Path(__file__).resolve().parent.parent / "rtl" / "tb"
POINT = {"UE6M2": 40, "UE5M3": 24}          # P_EXP of each file. Both sit low enough to reach E <= -21.
SEED = 20261129


def scale_code(fmt, e, m):
    """A scale code from its fields. Code 255 is NaN, so the last mantissa of the last exponent steps down."""
    M = im.FORMATS[fmt]["M"]
    c = (e << M) | m
    return c - 1 if c == 255 else c


def split(rng, fmt, y):
    """Two exponent fields, each inside the format, that add to y. None when y is out of reach."""
    emax = (1 << im.FORMATS[fmt]["ebits"]) - 1
    lo, hi = max(0, y - emax), min(emax, y)
    if lo > hi:
        return None
    ea = rng.randint(lo, hi)
    return ea, y - ea


def nibbles(codes):
    v = 0
    for i, c in enumerate(codes):
        v |= c << (4 * i)
    return f"{v:016x}"


class Writer:
    """Collects the lines of one file and keeps the model state between them."""

    def __init__(self, fmt):
        self.fmt = fmt
        self.lane = im.Lane(fmt, POINT[fmt])
        self.lines = []
        self.mask = (1 << im.ACC_W) - 1

    def block(self, a, w, sa, sw, clr, gap=0):
        if clr:
            self.lane.clear()
        acc, ovf = self.lane.push(a, w, sa, sw)
        self.lines.append(f"{int(clr)} {gap} {nibbles(a)} {nibbles(w)} {sa:02x} {sw:02x} "
                          f"{acc & self.mask:012x} {int(ovf)} {int(self.lane.nan)}")

    def save(self):
        path = OUT / f"vec_lane_{self.fmt}.txt"
        path.write_text("\n".join(self.lines) + "\n")
        return path


def make(fmt):
    rng = random.Random(SEED)
    wr = Writer(fmt)
    P = POINT[fmt]
    M = im.FORMATS[fmt]["M"]
    emax = (1 << im.FORMATS[fmt]["ebits"]) - 1
    top_m = (1 << M) - 1
    rand16 = lambda: [rng.randrange(16) for _ in range(16)]

    # sweep and extremes: one block per reduction at every reachable E.
    for y in range(0, 2 * emax + 1):
        ea, ew = split(rng, fmt, y)
        wr.block(rand16(), rand16(), scale_code(fmt, ea, rng.randrange(1 << M)),
                 scale_code(fmt, ew, rng.randrange(1 << M)), clr=True)
        wr.block([7] * 16, [7] * 16, scale_code(fmt, ea, top_m), scale_code(fmt, ew, top_m), clr=True)
        wr.block([7] * 16, [15] * 16, scale_code(fmt, ea, top_m), scale_code(fmt, ew, top_m), clr=True)

    # typical: 49 blocks, the real length of layer 1, with random bubbles.
    for _ in range(120):
        for b in range(49):
            y = P + rng.randint(-3, 20)
            ea, ew = split(rng, fmt, y)
            gap = 0 if rng.random() < 0.85 else rng.randint(1, 4)
            wr.block(rand16(), rand16(), scale_code(fmt, ea, rng.randrange(1 << M)),
                     scale_code(fmt, ew, rng.randrange(1 << M)), clr=(b == 0), gap=gap)

    # rails: the largest block at E = 27, positive then negative, then up to the rail and back off it.
    ea, ew = split(rng, fmt, P + 27)
    big = (scale_code(fmt, ea, top_m), scale_code(fmt, ew, top_m))
    for sign in (7, 15):
        for b in range(49):
            wr.block([7] * 16, [sign] * 16, *big, clr=(b == 0))
    for b in range(26):
        wr.block([7] * 16, [7 if b < 12 else 15] * 16, *big, clr=(b == 0))

    # wild: short reductions with E from -5 to 34. E above 27 raises the flag and the sum may saturate.
    for _ in range(150):
        for b in range(12):
            y = P + rng.randint(-5, 34)
            ea, ew = split(rng, fmt, y)
            wr.block(rand16(), rand16(), scale_code(fmt, ea, rng.randrange(1 << M)),
                     scale_code(fmt, ew, rng.randrange(1 << M)), clr=(b == 0), gap=rng.choice((0, 0, 0, 1, 2)))

    # zeros: payload 0 and payload 8, which is a negative zero, must never move the register.
    for b in range(20):
        ea, ew = split(rng, fmt, P + rng.randint(0, 10))
        zero = [rng.choice((0, 8)) for _ in range(16)]
        wr.block(zero, rand16(), scale_code(fmt, ea, 1), scale_code(fmt, ew, 1), clr=(b == 0))

    # nan: a block with scale code FF raises the flag, adds nothing, and the flag stays up to the end of the
    # element. The scale code FF is the only NaN in either format (spec D1).
    for _ in range(40):
        for b in range(10):
            ea, ew = split(rng, fmt, P + rng.randint(0, 12))
            if b in (3, 6):
                wr.block(rand16(), rand16(), 0xFF if b == 3 else scale_code(fmt, ea, 1),
                         scale_code(fmt, ew, 1) if b == 3 else 0xFF, clr=(b == 0))
            else:
                wr.block(rand16(), rand16(), scale_code(fmt, ea, rng.randrange(1 << M)),
                         scale_code(fmt, ew, rng.randrange(1 << M)), clr=(b == 0))
    return wr


if __name__ == "__main__":
    for fmt in ("UE6M2", "UE5M3"):
        wr = make(fmt)
        path = wr.save()
        rails = sum(1 for ln in wr.lines if ln.split()[7] == "1")
        nans = sum(1 for ln in wr.lines if ln.split()[8] == "1")
        print(f"{fmt}: {len(wr.lines)} blocks, {rails} with the overflow flag up, {nans} with NaN up, "
              f"point {POINT[fmt]} -> {path.name}")
