"""
intmodel.py: the bit-true INTEGER model of one FPG4 lane. No float appears anywhere in the datapath here.

WHY THIS FILE EXISTS. The RTL must match a reference bit for bit. Until 2026-11-29 the reference of every
testbench was SystemVerilog that I wrote from the same reading of the spec as the RTL, so a wrong reading
passed twice. The sign of the payload was dropped in `payload_mul` and no testbench noticed. This model is the
reference instead, it is checked against FLOAT arithmetic that does not share its code (tests/test_intmodel.py),
and it writes the vectors that the RTL testbench reads (lane_vectors.py).

THE FIVE STAGES, in the order of rtl/lane.sv and of docs/spec.md sections 5.2 to 5.6:

  1  block sum     S = sum over 16 elements of (payload_a * payload_w)       |S| <= 2304, 13 bits signed
  2  term          T = S * N_a * N_w                                         21 bits signed, EXACT
  3  exponent      Y = e_a + e_w                                             the raw sum of two exponent fields
  4  align         shift T by E = Y - P_EXP, into the ONE binary point of the layer
  5  accumulate    add into a 48 bit register that SATURATES and sets a sticky flag

A payload is a 4 bit code: bit 3 is the sign, bits 2..0 index the magnitude table. The table holds the value
in HALVES, so the grid {0, 0.5, 1, 1.5, 2, 3, 4, 6} is the integers {0, 1, 2, 3, 4, 6, 8, 12}.

A scale is an 8 bit code. Its exponent field e and its mantissa field m give the significand N = 2^M + m and
the value N * 2^(e - bias - M) (spec 5.3). UE6M2 has M = 2 and bias 31. UE5M3 has M = 3 and bias 15.

WHAT THE ACCUMULATOR MEANS. The integer `acc` stands for the real number acc * 2^(P_EXP - OFFSET). OFFSET is
2 * (bias + M + 1), which is 68 for UE6M2 and 38 for UE5M3 (spec 5.3). The "+ 1" is the factor of 1/4 that
comes from the payloads being stored in halves. P_EXP is the raw exponent sum the layer descriptor names.

THE ONE ROUNDING POINT. Stage 4 is the only place where a bit can be lost (spec 5.4). When E is negative the
term moves right and its low bits fall off, and Python's `>>` on a negative integer is an arithmetic shift,
which is the same floor that the RTL computes. A term with E <= -21 falls below the whole 48 bit register and
adds zero.
"""

MAG = (0, 1, 2, 3, 4, 6, 8, 12)           # payload magnitude in halves, indexed by bits 2..0 of the code

ACC_W = 48
ACC_MAX = (1 << (ACC_W - 1)) - 1
ACC_MIN = -(1 << (ACC_W - 1))

TOP = 27                                  # ACC_W - TERM_W: the highest left shift a 21 bit term can take
FLOOR_E = -21                             # at or below this E the term adds zero

# M is the mantissa width, bias the exponent bias, ebits the exponent field width.
FORMATS = {
    "UE6M2": {"M": 2, "bias": 31, "ebits": 6},
    "UE5M3": {"M": 3, "bias": 15, "ebits": 5},
}


def offset(fmt):
    """The exponent offset of spec 5.3: 2 * (bias + M + 1). It includes the 1/4 of the payload halves."""
    f = FORMATS[fmt]
    return 2 * (f["bias"] + f["M"] + 1)


def payload_int(code):
    """A 4 bit payload code to its signed integer in halves. Code 8 is a negative zero and gives 0."""
    mag = MAG[code & 7]
    return -mag if (code >> 3) & 1 else mag


def scale_fields(code, fmt):
    """An 8 bit scale code to (e, N). Code 255 is the NaN code and has no fields."""
    if code == 255:
        raise ValueError("scale code 255 is NaN: the lane does not take it")
    M = FORMATS[fmt]["M"]
    return code >> M, (1 << M) + (code & ((1 << M) - 1))


def block_sum(a_codes, w_codes):
    """Stage 1. Sixteen signed products added as integers. Exact."""
    assert len(a_codes) == 16 and len(w_codes) == 16
    return sum(payload_int(a) * payload_int(w) for a, w in zip(a_codes, w_codes))


def term(a_codes, w_codes, sa, sw, fmt):
    """Stages 1 to 3. Returns (T, Y): the exact term and the raw exponent sum."""
    ea, na = scale_fields(sa, fmt)
    ew, nw = scale_fields(sw, fmt)
    return block_sum(a_codes, w_codes) * na * nw, ea + ew


def align(t, e):
    """Stage 4. Returns (aligned term, ovf). `ovf` is 1 when E > 27, where the shift clamps at 27."""
    if e > TOP:
        return t << TOP, True
    if e >= 0:
        return t << e, False
    if e <= FLOOR_E:
        return 0, False
    return t >> (-e), False               # arithmetic shift: floor, as in the RTL


def add_sat(acc, a):
    """Stage 5. A saturating add into 48 bits. Returns (new acc, ovf)."""
    s = acc + a
    if s > ACC_MAX:
        return ACC_MAX, True
    if s < ACC_MIN:
        return ACC_MIN, True
    return s, False


class Lane:
    """The state of one lane: the accumulator, its sticky overflow flag and its sticky NaN flag.

    A NaN scale cannot be carried by a fixed point register, so the lane reports it as a flag. Spec D1 says a
    NaN block makes the output element NaN, so the flag is sticky for the whole element and it clears when the
    element restarts. A NaN block adds NOTHING to the accumulator (rtl/lane.sv, 2026-11-29), so `acc` stays a
    defined number and the caller poisons the element from the flag. `undef` is kept for the callers that want
    to stop checking a poisoned element, and the lane itself never needs it.
    """

    def __init__(self, fmt, p_exp):
        self.fmt = fmt
        self.p_exp = p_exp
        self.acc = 0
        self.ovf = False
        self.nan = False
        self.undef = False

    def clear(self):
        self.acc = 0
        self.ovf = False
        self.nan = False
        self.undef = False

    def push(self, a_codes, w_codes, sa, sw):
        """Take one block. Returns (acc, ovf) as the RTL shows them after this block."""
        if sa == 255 or sw == 255:
            self.nan = True
            return self.acc, self.ovf
        t, y = term(a_codes, w_codes, sa, sw, self.fmt)
        shifted, o1 = align(t, y - self.p_exp)
        self.acc, o2 = add_sat(self.acc, shifted)
        self.ovf = self.ovf or o1 or o2
        return self.acc, self.ovf
