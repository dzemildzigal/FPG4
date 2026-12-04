"""
scale_snap_vectors.py: the vectors for the scale chooser, rtl/scale_snap.sv.

Run from python/:  uv run python scale_snap_vectors.py
Output:            ../rtl/tb/vec_snap_UE6M2.txt and ../rtl/tb/vec_snap_UE5M3.txt

THREE FIELDS, one line per value:

  amax   the largest magnitude of a block, 12 hex digits
  up     0 for the nearest rule, 1 for the up rule
  code   the expected scale code, 2 hex digits

THE REFERENCE IS `fixp.scale_code`, and this file CHECKS ITS OWN MODEL against it before it writes a line. The
model below is a transcription of what the hardware does, step for step, so the agreement of the two proves
that the transpose is right and the vector file carries answers from the reference, not from the hardware.
"""
import pathlib

import numpy as np

import fixp
import intmodel as im

OUT = pathlib.Path(__file__).resolve().parent.parent / "rtl" / "tb"
# MORE THAN ONE POINT, since 2026-12-04. The file used to be made at one point and the bench ran that one point only,
# which hid a real fault: a block of zeros took a code that moved with the point instead of code zero, and at the single
# point the vectors used the two answers happened to be equal. Four points per format, above and below the vectors'
# original point, so the class of fault cannot come back unseen.
POINTS = {"UE6M2": (24, 40, 44, 62), "UE5M3": (8, 24, 28, 46)}
POINT = {"UE6M2": 40, "UE5M3": 24}
SEED = 20261129
WIN_MASK = 0x7FF


def norm_window(x, sft):
    """The three answers of rtl/norm_window.sv, written with a plain shift and a mask."""
    if sft >= 0:
        return (x >> sft) & WIN_MASK, (1 if (x & ((1 << sft) - 1)) else 0), (1 if (x >> (sft + 11)) else 0)
    sh = x << -sft
    return sh & WIN_MASK, 0, (1 if (sh >> 11) else 0)


def snap(amax, fmt, p_exp, up):
    """What rtl/scale_snap.sv computes, step for step."""
    M, bias, off = im.FORMATS[fmt]["M"], im.FORMATS[fmt]["bias"], im.offset(fmt)
    SH0 = off - bias - M
    G = 4 if M == 2 else 5
    if amax == 0:
        return 0
    b = amax.bit_length() - 1
    fw, fst, fhi = norm_window(amax, b - 10)
    if fhi:
        raise AssertionError("the high flag of the window cannot be set here")
    fb = 1 if fw >= 1536 else 0
    sh = b - G if fb else b - G - 1
    t = (8 - G) if fb else (7 - G)
    win = fw >> t
    stw = 1 if (fst or (fw & ((1 << t) - 1))) else 0
    n0 = 1 << M
    if up:
        cs = [24 * (n0 + j) for j in range(n0)]
        odd = [0] * n0
    else:
        cs = [12 * (2 * (n0 + j) + 1) for j in range(n0)]
        odd = [j % 2 for j in range(n0)]
    cnt = 0
    for j, c in enumerate(cs):
        if win > c or (win == c and (stw or odd[j])):
            cnt += 1
    e = sh - SH0 + p_exp + (1 if cnt == n0 else 0)
    m = 0 if cnt == n0 else cnt
    if e < 0:
        return 0
    raw = (e << M) + m
    return 254 if raw > 254 else raw


def values():
    rng = np.random.default_rng(SEED)
    out = list(range(0, 4000))
    out += [int(x) for x in rng.integers(0, 1 << 48, size=6000)]
    out += [1 << k for k in range(48)]
    out += [(1 << k) - 1 for k in range(1, 48)]
    out += [(1 << k) + 1 for k in range(48)]
    return out


def make(fmt):
    lines = []
    vals = values()
    total = 0
    for pe in POINTS[fmt]:
        for up in (0, 1):
            ref = fixp.scale_code(np.array(vals, dtype=np.int64), fmt, pe, rule="up" if up else "nearest")
            for a, r in zip(vals, ref):
                got = snap(int(a), fmt, pe, up)
                if got != int(r):
                    raise AssertionError(f"{fmt} pe={pe} up={up} amax={int(a)}: model {got} against reference {int(r)}")
                lines.append(f"{int(a):012x} {up} {got:02x} {pe}")
                total += 1
    path = OUT / f"vec_snap_{fmt}.txt"
    path.write_text("\n".join(lines) + "\n")
    print(f"vec_snap_{fmt}.txt  {total} values, model agrees with fixp.scale_code on every one")


def main():
    for fmt in ("UE6M2", "UE5M3"):
        make(fmt)


if __name__ == "__main__":
    main()
