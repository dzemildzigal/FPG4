"""
lane2_vectors.py: the vectors for the lane that carries a `first` flag instead of a `clr` and that reports a
sticky NaN flag. EXPERIMENT, 2026-11-29.

Run from python/:  uv run python lane2_vectors.py
Output:            ../rtl/tb/vec_lane2_UE6M2.txt and ../rtl/tb/vec_lane2_UE5M3.txt

WHY A SECOND FILE AND A SECOND TESTBENCH. The shipping lane needs an idle cycle between two output elements,
because the accumulator is cleared by an input that arrives five cycles before the term it must not add. A
lane that carries a `first` flag down its own pipeline can load the first term and add the rest, so elements
follow one another with no idle cycle. That is the whole difference, and it needs its own gate.

NINE FIELDS, ONE LINE PER BLOCK, no idle cycles anywhere:

  first  1 when this block starts a new output element. The lane loads this block instead of adding it.
  a      the 16 payload codes of the first operand, 4 bits each, element 0 in the lowest nibble, 16 hex digits
  w      the same for the second operand
  sa     the scale code of the first operand, 2 hex digits. FF is the NaN code.
  sw     the scale code of the second operand
  check  1 when the accumulator and the overflow flag of this block are defined and must be compared
  acc    the 48 bit accumulator AFTER this block, two's complement, 12 hex digits
  ovf    the sticky overflow flag after this block, 0 or 1
  nan    the sticky NaN flag after this block, 0 or 1

`check` goes to 0 on the block that carries a NaN scale and stays 0 to the end of that element, because a NaN
value cannot live in a fixed point register and the arithmetic after it is not defined. The NaN flag is always
compared.

THE SCENARIOS. The first five are the scenarios of lane_vectors.py with no bubbles, so the two files exercise
the same arithmetic. The last one is new.

  sweep      every reachable exponent sum, one block per element: back to back elements of length one
  typical    120 elements of 49 blocks, the real shape of layer 1: the pipeline never empties
  rails      the largest block at the top of the range, positive then negative, and the way back off the rail
  wild       short elements with E up to 34: the clamp flag and saturation by chance
  zeros      payload 0 and payload 8, the negative zero: nothing may move
  nan        elements that carry a NaN scale: the flag must rise and must stay up to the end of the element
"""
import pathlib
import random

import intmodel as im
import lane_vectors as lv

OUT = pathlib.Path(__file__).resolve().parent.parent / "rtl" / "tb"
POINT = lv.POINT
SEED = 20261129
NAN_SCALE = 0xFF


class Writer:
    """Collects the lines of one file and keeps the model state between them."""

    def __init__(self, fmt):
        self.fmt = fmt
        self.lane = im.Lane(fmt, POINT[fmt])
        self.lines = []
        self.mask = (1 << im.ACC_W) - 1

    def block(self, a, w, sa, sw, first):
        if first:
            self.lane.clear()
        acc, ovf = self.lane.push(a, w, sa, sw)
        check = 0 if self.lane.undef else 1
        self.lines.append(f"{int(first)} {lv.nibbles(a)} {lv.nibbles(w)} {sa:02x} {sw:02x} "
                          f"{check} {acc & self.mask:012x} {int(ovf)} {int(self.lane.nan)}")

    def save(self):
        path = OUT / f"vec_lane2_{self.fmt}.txt"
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
    scale = lambda e: lv.scale_code(fmt, e, rng.randrange(1 << M))

    # sweep: one block per element at every reachable exponent sum, so every element is one block long.
    for y in range(0, 2 * emax + 1):
        ea, ew = lv.split(rng, fmt, y)
        wr.block(rand16(), rand16(), scale(ea), scale(ew), first=True)
        wr.block([7] * 16, [7] * 16, lv.scale_code(fmt, ea, top_m), lv.scale_code(fmt, ew, top_m), first=True)
        wr.block([7] * 16, [15] * 16, lv.scale_code(fmt, ea, top_m), lv.scale_code(fmt, ew, top_m), first=True)

    # typical: 49 blocks, the real length of layer 1, and the next element starts on the next clock.
    for _ in range(120):
        for b in range(49):
            y = P + rng.randint(-3, 20)
            ea, ew = lv.split(rng, fmt, y)
            wr.block(rand16(), rand16(), scale(ea), scale(ew), first=(b == 0))

    # rails: saturate at the top of the range, hold the rail, then come back off it.
    ea, ew = lv.split(rng, fmt, P + 27)
    big = (lv.scale_code(fmt, ea, top_m), lv.scale_code(fmt, ew, top_m))
    for sign in (7, 15):
        for b in range(49):
            wr.block([7] * 16, [sign] * 16, *big, first=(b == 0))
    for b in range(26):
        wr.block([7] * 16, [7 if b < 12 else 15] * 16, *big, first=(b == 0))

    # wild: short elements with E from -5 to 34, back to back.
    for _ in range(150):
        for b in range(12):
            y = P + rng.randint(-5, 34)
            ea, ew = lv.split(rng, fmt, y)
            wr.block(rand16(), rand16(), scale(ea), scale(ew), first=(b == 0))

    # zeros: payload 0 and payload 8, which is a negative zero, must never move the register.
    for b in range(20):
        ea, ew = lv.split(rng, fmt, P + rng.randint(0, 10))
        zero = [rng.choice((0, 8)) for _ in range(16)]
        wr.block(zero, rand16(), scale(ea), scale(ew), first=(b == 0))

    # nan: a NaN scale enters, the flag rises and stays up to the end of that element.
    for _ in range(40):
        for b in range(10):
            y = P + rng.randint(0, 10)
            ea, ew = lv.split(rng, fmt, y)
            if b in (4, 5, 6):
                wr.block(rand16(), rand16(), NAN_SCALE if b != 5 else scale(ea), scale(ew) if b != 5 else NAN_SCALE,
                         first=(b == 0))
            else:
                wr.block(rand16(), rand16(), scale(ea), scale(ew), first=(b == 0))
    return wr


if __name__ == "__main__":
    for fmt in ("UE6M2", "UE5M3"):
        wr = make(fmt)
        path = wr.save()
        nan = sum(1 for ln in wr.lines if ln.rsplit(" ", 1)[1] == "1")
        unchecked = sum(1 for ln in wr.lines if ln.split()[5] == "0")
        print(f"{fmt}: {len(wr.lines)} blocks, {nan} with NaN up, {unchecked} not checked -> {path.name}")
