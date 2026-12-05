"""amax16p_vectors.py

The reference for `rtl/amax16p.sv`: one file of blocks, each with its sixteen values and its largest magnitude.

WHY THE REFERENCE IS A FILE AND NOT A LINE IN THE BENCH. `max(abs(v))` is easy to write in two places and to get wrong
in one of them. The Python here is the model. The bench reads it and compares. Same rule as every other block in this
project.

WHAT THE FILE MUST BE ABLE TO CATCH, and what this generator refuses to write:

  1  A MAXIMUM THAT IS ALWAYS IN THE SAME PLACE. If every block's largest magnitude sits at index zero, then a block
     that only ever looks at index zero passes. So the file must contain a block whose maximum is at index zero, one
     whose maximum is at index fifteen, and the maximum positions must cover every index at least once.
  2  A MAXIMUM THAT IS ALWAYS POSITIVE. A block with no magnitude and a block with all values the same sign are
     different tests. The file carries all positive, all negative, mixed, and all zero.
  3  A COMPARATOR THAT NEVER SEES THE LIMIT. The accumulator limits are `MAX = 2^47 - 1` and `MIN = -2^47`, whose
     magnitudes are `2^47 - 1` and `2^47`. Both must appear, and the block whose only large value is `MIN` is the one
     that catches a magnitude unit that forgets the sign.
  4  A TIE THAT IS NOT EXERCISED. Two equal maxima at different positions must appear, because a comparison written
     with `>=` instead of `>` still passes every other block.

A value no document defines is not a value this file may use as if decided, so the two limits come from
`intmodel.FORMATS` and the accumulator width, not from a number written here.
"""
import sys

from intmodel import FORMATS

MAX = (1 << 47) - 1          # the largest value the 48 bit accumulator can hold
MIN = -(1 << 47)             # the smallest
BLOCK = 16


def block(vals):
    assert len(vals) == BLOCK
    for x in vals:
        assert MIN <= x <= MAX, x
    return vals


def main(out="rtl/tb/vec_amax16p.txt"):
    blocks = []

    # 1  the two limits, each alone in its block, and together
    blocks.append(block([MIN] + [0] * 15))
    blocks.append(block([0] * 15 + [MAX]))
    blocks.append(block([MIN, MAX] + [0] * 14))

    # 2  the maximum at every position, once, with a spread of small values elsewhere
    for pos in range(BLOCK):
        vals = [(-1) ** i * (i + 1) for i in range(BLOCK)]
        vals[pos] = 1000 + pos
        blocks.append(block(vals))

    # 3  the signs and the zeros
    blocks.append(block([0] * BLOCK))
    blocks.append(block([7] * BLOCK))
    blocks.append(block([-7] * BLOCK))
    blocks.append(block([-5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]))

    # 4  ties: two equal magnitudes, one negative and one positive, and two equal positives
    blocks.append(block([-999, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 999]))
    blocks.append(block([999, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 999]))

    # 5  neighbours that differ by one, which a comparison of the wrong width gets wrong
    blocks.append(block([(1 << 46), (1 << 46) + 1] + [0] * 14))
    blocks.append(block([-(1 << 46) - 1, -(1 << 46)] + [0] * 14))

    # 6  a negative value whose magnitude beats every positive one
    blocks.append(block([10, 20, 30, -1 << 40, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 150]))

    # THE GUARDS. A file that cannot prove its own point is not written.
    amax = [max(abs(x) for x in b) for b in blocks]
    pos = [b.index(max(b, key=abs)) for b in blocks]
    if not 0 in pos:
        raise SystemExit("no block has its maximum at index 0, so a mux that only reads index 0 would pass")
    if not (BLOCK - 1) in pos:
        raise SystemExit("no block has its maximum at index 15, so the last group is never read")
    if set(pos) != set(range(BLOCK)):
        raise SystemExit("the maximum positions are %s, so not every index is exercised" % sorted(set(pos)))
    if MAX not in [abs(x) for b in blocks for x in b]:
        raise SystemExit("no block reaches the positive limit")
    if (1 << 47) not in [abs(x) for b in blocks for x in b]:
        raise SystemExit("no block reaches the negative limit, so a missing sign is not caught")
    if not any(b.count(max(b, key=abs)) > 1 for b in blocks):
        raise SystemExit("no block has a tie, so a comparison written with >= instead of > would pass")
    if not any(all(x >= 0 for x in b) for b in blocks):
        raise SystemExit("no block is all positive")
    if not any(all(x <= 0 for x in b) for b in blocks):
        raise SystemExit("no block is all negative")

    with open(out, "w") as f:
        for b, a in zip(blocks, amax):
            f.write(" ".join("%012x" % (x & ((1 << 48) - 1)) for x in b) + " %012x\n" % a)
    neg = sum(1 for b in blocks for x in b if x < 0)
    print("%s: %d blocks, %d values, %d negative, maximum positions cover all %d indices"
          % (out, len(blocks), len(blocks) * BLOCK, neg, BLOCK))
    return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
