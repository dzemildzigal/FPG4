"""Vectors for the ReLU block.

The reference is the integer model below, never the RTL. Every line of the file is one pair of
(input, expected output) at the full datapath width, so the bench that reads it cannot pass on a
rounded or approximated answer.

    python3 relu_vectors.py            writes rtl/tb/vec_relu.txt

THE MODEL. `en` is the run time enable. When `en` is high the block keeps a non negative value and
turns a negative value into zero. When `en` is low the block passes the value through untouched.
The sign bit is bit 47, so a value is negative when bit 47 is one.
"""

import random

W = 48
MASK = (1 << W) - 1
MIN = -(1 << (W - 1))
MAX = (1 << (W - 1)) - 1


def relu(en, d):
    """The integer model. No float, no rounding, one comparison."""
    if en == 0:
        return d
    return 0 if d < 0 else d


def sgn(v):
    """The signed value of a forty eight bit pattern.

    THIS IS THE FAULT THAT WAS HERE ON THE FIRST RUN. Several rows below are built by clearing a
    bit in the all ones pattern, which makes a value at or above 2 to the 47. Such a number does not
    exist as a signed forty eight bit value, so the RTL reads it as negative while the model was
    reading it as a large positive. Ninety six rows disagreed. Every row now goes through this
    function before the model sees it.
    """
    v &= MASK
    return v - (1 << W) if v >= (1 << (W - 1)) else v


def to_hex(v):
    return format(v & MASK, "048x")


def main():
    rows = []

    # 1  Every pattern of a six bit word, both enables. This covers sign, zero, and every mixture.
    for en in (0, 1):
        for bits in range(64):
            d = bits - 32
            rows.append((en, d))

    # 2  The four corners of the width, where a saturation or a wrap would show.
    for d in (MIN, MIN + 1, -1, 0, 1, MAX - 1, MAX):
        for en in (0, 1):
            rows.append((en, d))

    # 3  Walking ones and walking zeros across all forty eight bits, both enables. A single stuck bit is caught.
    for i in range(W):
        for en in (0, 1):
            rows.append((en, 1 << i))
            rows.append((en, -(1 << i)))
            rows.append((en, MASK ^ (1 << i)))
            rows.append((en, -((MASK ^ (1 << i)) & MAX) - 1))

    # 4  Random values at the full width, plus the neighbourhood of zero on the negative side.
    rng = random.Random(4)
    for _ in range(2000):
        v = rng.getrandbits(W)
        if v >= (1 << (W - 1)):
            v -= 1 << W
        rows.append((rng.getrandbits(1), v))
    for d in (-1, -2, -3, -255, -256, -65535, -4294967296):
        for en in (0, 1):
            rows.append((en, d))

    # EVERY VALUE TAKES ITS SIGNED MEANING BEFORE THE MODEL SEES IT.
    rows = [(en, sgn(d)) for en, d in rows]

    with open("../rtl/tb/vec_relu.txt", "w") as f:
        for en, d in rows:
            q = relu(en, d)
            assert sgn(q) == q, "the answer must be representable in %d signed bits" % W
            f.write("%d %s %s\n" % (en, to_hex(d), to_hex(q)))

    # A file that cannot prove anything is a file that must not be written.
    neg = sum(1 for en, d in rows if en and d < 0)
    kept = sum(1 for en, d in rows if en and d >= 0)
    passed = sum(1 for en, d in rows if not en)
    zeroed = sum(1 for en, d in rows if en and relu(en, d) == 0)
    changed = sum(1 for en, d in rows if relu(en, d) != d)
    print("rows %d  negative-and-enabled %d  zeroed %d  kept %d  enabled-off %d  changed %d"
          % (len(rows), neg, zeroed, kept, passed, changed))
    assert neg > 100 and zeroed > 100 and kept > 100 and passed > 100 and changed > 100
    print("wrote ../rtl/tb/vec_relu.txt")


if __name__ == "__main__":
    main()
