"""Vectors for the exact division at the heart of softmax: `p = (e << 30) / s`, quotient and remainder.

THE REFERENCE IS PYTHON'S OWN INTEGER DIVISION on the same operands, which is what `fixp_softmax.softmax_ce_int`
does: `(e * ONE) // s` with `ONE = 2^30`. There is no tolerance here and none is needed; a division is exact or it
is wrong.

WHAT THE VECTORS COVER. The row sum `s` is a sum of at most ten exponentials, each at most `2^30`, so `s` lies in
`[2^30, 10 * 2^30]`. Inside that range the vectors are chosen at the places a divider fails:

  * the extremes of the divisor, `2^30` and `10 * 2^30`, where a shift based shortcut would be right by accident;
  * `e = s`, where the quotient is exactly `2^30` and the remainder is zero: the one case a divider gets right when
    it rounds up;
  * `e = 1`, the smallest numerator, where the quotient is 0 and the remainder is the whole numerator;
  * divisors one either side of a power of two, which is where a normalise-then-reciprocal design breaks and a
    restoring divider does not;
  * numerators whose remainder is exactly `s - 1`, which is where the final compare is off by one;
  * and four hundred random pairs inside the reachable range.

    python3 div_vectors.py        writes rtl/tb/vec_div.txt
"""
import pathlib as _p
import random

OUT = _p.Path(__file__).resolve().parent.parent / "rtl" / "tb"
Q = 30
ONE = 1 << Q
LO_S = ONE
HI_S = 10 * ONE


def main(seed=7):
    rng = random.Random(seed)
    pairs = []

    def add(e, s):
        if s <= 0:
            return
        e = min(int(e), int(s))
        pairs.append((e, s))

    # THE EXTREMES OF THE DIVISOR.
    for s in (LO_S, LO_S + 1, HI_S - 1, HI_S, 6 * ONE, 7 * ONE - 1, 7 * ONE, 7 * ONE + 1):
        for e in (0, 1, 2, s // 10, s // 2, s - 1, s):
            add(e, s)
    # ONE EITHER SIDE OF EVERY POWER OF TWO INSIDE THE RANGE: a normalise-then-reciprocal design breaks here.
    p = LO_S
    while p <= HI_S:
        for s in (p - 1, p, p + 1):
            if LO_S <= s <= HI_S:
                add(rng.randrange(0, s + 1), s)
        p <<= 1
    # REMAINDERS AT THE EDGE: e chosen so that (e << 30) mod s is s-1 or 1.
    for _ in range(60):
        s = rng.randrange(LO_S, HI_S + 1)
        for target in (1, s - 1):
            for e in range(0, min(s, 4000)):
                if ((e << Q) % s) == target:
                    add(e, s)
                    break
    # RANDOM.
    for _ in range(400):
        s = rng.randrange(LO_S, HI_S + 1)
        add(rng.randrange(0, s + 1), s)

    seen, rows = set(), []
    for e, s in pairs:
        if (e, s) in seen:
            continue
        seen.add((e, s))
        num = e << Q
        rows.append((num, s, num // s, num % s))

    lines = ["// vec_div.txt: dividend, divisor, quotient, remainder",
             "// from python/div_vectors.py, reference is Python integer division // and %"]
    for num, s, q, r in rows:
        lines.append(f"{num:016x} {s:09x} {q:016x} {r:09x}")
    (OUT / "vec_div.txt").write_text("\n".join(lines) + "\n")

    zeros = sum(1 for _, _, q, _ in rows if q == 0)
    exact = sum(1 for _, _, _, r in rows if r == 0)
    big = sum(1 for _, _, q, _ in rows if q == ONE)
    print("%d vectors, %d with quotient zero, %d with remainder zero, %d at the full scale"
          % (len(rows), zeros, exact, big))
    if zeros < 3 or exact < 3 or big < 1:
        raise SystemExit("div_vectors: the coverage guards did not hold")
    return len(rows)


if __name__ == "__main__":
    print("vec_div.txt: %d vectors" % main())
