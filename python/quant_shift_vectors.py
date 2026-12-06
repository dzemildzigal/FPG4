"""
quant_shift_vectors.py: the vectors for rtl/quant_shift.sv, the shift amount of one block.

Run from python/:  uv run python quant_shift_vectors.py
Output:            ../rtl/tb/vec_qshift_UE6M2.txt and ../rtl/tb/vec_qshift_UE5M3.txt

WHAT THIS BLOCK IS. `payload_quant` shifts a magnitude so that the payload grid becomes whole numbers. The shift is

    sh = e + SH0 - p_exp          e = code >> M          SH0 = off - bias - M - 2

and it is the same for every value in a block. This file checks the block that computes it.

THE REFERENCE IS INTEGER ARITHMETIC, and that is correct here. This block is not the rounding rule of the format, it is
a shift amount. The rounding rule is checked against exact fractions in `payload_quant_vectors.py`. Here the only thing
that can be wrong is the addition, the constant, or the clamp, and all three are integers by definition.

FOUR THINGS THE SWEEP MUST COVER.

  1. every scale code, 0 to 255, in both formats, because the format decides M and SH0
  2. a layer point either side of the real exponent window, -96 to +80
  3. the clamp at +63 and at -63, and one step outside each
  4. the point at which a wrong clamp wraps instead of saturating

THREE FIELDS, one line per case:

  code   the scale code of the block, 2 hex digits
  p_exp  the layer point, signed decimal, 9 bit
  sft    the expected shift, signed decimal, 7 bit
"""
import pathlib

import intmodel as im

OUT = pathlib.Path(__file__).resolve().parent.parent / "rtl" / "tb"

# The real exponent window of the datapath is -96 to +80. The sweep goes well past both ends so that the clamp is
# proved on values a legal layer never reaches, and so that a wrap would show as a large wrong number.
POINTS = (-256, -200, -160, -128, -112, -96, -80, -64, -48, -32, -16, 0,
          8, 16, 24, 32, 40, 48, 56, 62, 64, 72, 80, 96, 128, 160, 200, 255)


def sh_of(code, fmt, p_exp):
    """The shift before the clamp, exactly as the RTL sums it."""
    f = im.FORMATS[fmt]
    m = f["M"]
    sh0 = im.offset(fmt) - f["bias"] - m - 2
    return (code >> m) + sh0 - p_exp


def sft_of(code, fmt, p_exp):
    """The clamp. Saturate, never wrap."""
    sh = sh_of(code, fmt, p_exp)
    return 63 if sh > 63 else (-63 if sh < -63 else sh)


def boundary_cases(fmt):
    """Every code and point that lands exactly on 63, 64, -63 or -64, found by search and not by hand."""
    cases = set()
    for code in range(256):
        for want in (63, 64, -63, -64):
            # solve sh_of(code, fmt, p_exp) = want for p_exp
            p = sh_of(code, fmt, 0) - want
            if -256 <= p <= 255:
                cases.add((code, p))
    return sorted(cases)


def write(fmt):
    path = OUT / f"vec_qshift_{fmt}.txt"
    lines = []
    for code in range(256):
        for p in POINTS:
            lines.append((code, p))
    lines += boundary_cases(fmt)
    lines = sorted(set(lines))
    with open(path, "w") as fh:
        # NO HEADER LINE. The bench reads three fields per line with `$fscanf`, and a comment line would make the
        # read return fewer fields. Every other vector file in `rtl/tb` is bare for the same reason.
        for code, p in lines:
            fh.write(f"{code:02x} {p} {sft_of(code, fmt, p)}\n")
    print(f"{path.name}: {len(lines)} cases")
    return len(lines)


if __name__ == "__main__":
    total = 0
    for fmt in ("UE6M2", "UE5M3"):
        total += write(fmt)
    print(f"TOTAL {total} cases")
