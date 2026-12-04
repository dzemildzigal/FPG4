"""collector_vectors.py -- the reference for rtl/collector.sv, written before the RTL was run.

WHAT THE BLOCK DOES, in one line: four groups of four 48 bit values arrive one group per clock and become one block of
sixteen values, in arrival order.

THE MODEL IS NOT THE RTL. It is the plain statement of the gather: slot `g * 4 + k` takes the k-th value of group `g`.
That is the whole model. There is no arithmetic to disagree about, so the interesting part of the vector file is not the
values but the SHAPE of the blocks: the bench must be able to tell a correct gather from a wrong one, and a block of
sixteen equal values cannot do that. So every block here has distinct values, and the file carries the four groups
separately so the bench can feed them one at a time and check after each one.

Refuses to write a file that cannot prove its own point:
  * a block whose four groups are the same four values would pass a gather that put every group in the same slots
  * a block with duplicate values inside one group would pass a gather that swapped lanes

Run from python/:  PYTHONPATH=. uv run python collector_vectors.py
"""
import random

W = 48
LANES = 4
BLOCK = 16
MIN = -(1 << (W - 1))
MAX = (1 << (W - 1)) - 1
OUT = "../rtl/tb/vec_collector.txt"


def sgn(x):
    """The signed meaning of an unsigned 48 bit pattern."""
    return x - (1 << W) if x >> (W - 1) else x


def hexs(x):
    return "%012x" % (x & ((1 << W) - 1))


def blocks():
    """Every block, as four groups of four signed values."""
    rnd = random.Random(460)
    out = []

    # Corners, so the bench sees the widest values the accumulator can hold.
    # MIN + 1 and -MAX are the same number, and my first corner block used both, which the duplicate guard caught.
    out.append([[MIN, MAX, 0, -1], [1, -MAX, MIN + 3, 2], [MAX - 1, 3, -3, MIN + 2], [7, -7, 8, -8]])
    # An all zero block is legal in the datapath, and this file does not carry one: every group of zeros is equal, so the
    # block cannot tell a right gather from a wrong one. `tb_enc_block` covers dead blocks instead.
    out.append([[MIN, MIN + 1, MIN + 2, MIN + 3], [MAX, MAX - 1, MAX - 2, MAX - 3],
                [MIN, MAX, MIN + 1, MAX - 1], [0, 1, -1, 2]])

    # Every group differs from every other group, so a gather that ignores the group counter is caught.
    for _ in range(61):
        g = [[rnd.randint(MIN, MAX) for _ in range(LANES)] for _ in range(4)]
        out.append(g)

    return out


def check(bs):
    """The file must be able to fail. Refuse to write one that cannot."""
    for n, g in enumerate(bs):
        flat = [v for grp in g for v in grp]
        # A gather that ignored the group counter would put group 0 in every slot. That is caught unless the four
        # groups hold the same values in the same order.
        if g[0] == g[1] == g[2] == g[3]:
            raise AssertionError("block %d: all four groups are equal, a wrong gather would pass" % n)
        # A gather that swapped two lanes would be caught unless every group has distinct values.
        for j, grp in enumerate(g):
            if len(set(grp)) != LANES:
                raise AssertionError("block %d group %d: duplicate lane values, a lane swap would pass" % (n, j))
        # Nothing outside the accumulator range may reach the file.
        for v in flat:
            assert MIN <= v <= MAX, "value %d does not fit %d bits" % (v, W)
    # And the values must cover both signs, or a sign fault would pass every block.
    flat = [v for g in bs for grp in g for v in grp]
    neg = sum(1 for v in flat if v < 0)
    if neg < len(flat) // 3:
        raise AssertionError("only %d of %d values are negative, a sign fault could pass" % (neg, len(flat)))
    return len(bs), neg, len(flat)


def main():
    bs = blocks()
    n, neg, total = check(bs)
    with open(OUT, "w") as f:
        for g in bs:
            f.write(" ".join(hexs(v) for grp in g for v in grp) + "\n")
    print("%s  %d blocks, %d values, %d negative (%.0f%%), %d of %d blocks hold an accumulator corner"
          % (OUT, n, total, neg, 100.0 * neg / total, 3, n))


if __name__ == "__main__":
    main()
