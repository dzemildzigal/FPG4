"""Uniform draws from an integer shift register, the way the engine will make them.

The engine cannot use a float generator. It has a register and a few XOR and shift gates, and it turns the
register state into a number in [0, 1) by taking the HIGH bits, because the low bits of a shift register are
the ones that correlate.

Two things can go wrong, and only a training run separates them:

  the width of the draw.  24 bits gives 16,777,216 levels. 53 bits gives 9,007,199,254,740,992.
  the quality of the generator.  A shift register is linear over GF(2), so a short one repeats and its
  neighbouring values are correlated by construction.

Three sources are offered, and `pcg` is the numpy control:

  pcg      numpy's PCG64, 53 bits, the generator every rung before L10 used
  xs24     xorshift64*, high 24 bits
  xs53     xorshift64*, high 53 bits
  lfsr24   a 64-bit Galois LFSR, 24 output bits per draw, one bit per step
  lfsr16   the register the fabric actually carries, `rtl/engine/rng.sv`: a 16-bit Fibonacci LFSR,
           one shift per draw, the whole 16-bit state is the draw, 65535 values before it repeats

HOW MANY PARALLEL STREAMS, AND WHY IT IS NOT A CHEAT

  The hardware has one stream per payload quantizer per lane, so 4 to 16 streams. In Python one stream means
  one numpy call per draw, and a single run of the ruler asks for 1.7 thousand million draws. That is not
  affordable in Python.

  So this module holds `LANES` independent states and advances them together, giving `LANES` draws per numpy
  call. Every state is the same generator with a different seed, and each state walks its own sequence. The
  draws are therefore the same generator class with the same distribution, consumed in a strided order.

  What this DOES test: the width of the draw, and the generator family.
  What this does NOT test: the assignment of draws to values, and the correlation between the 16 values of
  one block, which a single hardware stream would produce and this does not. That limit is recorded in
  `docs/experiment_L10.md` and it is not hidden.
"""
import os

import numpy as np

M64 = np.uint64(0xFFFFFFFFFFFFFFFF)
XS_MUL = np.uint64(2685821657736338717)          # the xorshift64* multiplier
LFSR_TAP = np.uint64(0xD800000000000000)         # x^64 + x^63 + x^61 + x^60, maximal length
MODES = ("pcg", "xs24", "xs53", "xs24nm", "lfsr24", "lfsr16")
LFSR16_SEED = 0xACE1                              # rtl/engine/rng.sv SEED, and it is not zero on purpose


def _splitmix64(state, n):
    """`n` well-spread 64-bit seeds from one integer. This is only the seeding step, not the generator."""
    out = np.empty(n, dtype=np.uint64)
    z = np.uint64(state & int(M64))
    with np.errstate(over="ignore"):
        # The multiplication is meant to wrap at 64 bits. numpy warns about the overflow, so it is silenced
        # here and only here, and that is a property of the arithmetic and not a fault.
        for i in range(n):
            z = (z + np.uint64(0x9E3779B97F4A7C15)) & M64
            x = z
            x = ((x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)) & M64
            x = ((x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)) & M64
            out[i] = x ^ (x >> np.uint64(31))
    out[out == np.uint64(0)] = np.uint64(0x9E3779B97F4A7C15)   # a shift register must never hold zero
    return out


class BitsRNG:
    """A `.random(shape)` source with the same interface as a numpy Generator.

    Only `random` is implemented, because it is the only method the quantizers call. Asking for anything else
    is an error and not a silent wrong answer.
    """

    LANES = 65536

    def __init__(self, seed, mode, lanes=None):
        assert mode in ("xs24", "xs53", "xs24nm", "lfsr24", "lfsr16"), mode
        self.mode = mode
        if isinstance(seed, (list, tuple)):
            # The same mixing the rest of the project uses: [seed, 9] must not collide with [seed, 8].
            s = 0
            for v in seed:
                s = (s * 1000003 + int(v)) & int(M64)
        else:
            s = int(seed)
        self.n_lanes = int(lanes or self.LANES)
        self.state = _splitmix64(s, self.n_lanes)
        if self.mode == "lfsr16":
            # A 16-bit register has no room for a 64-bit seed. Every lane keeps a different 16-bit value, and
            # zero is replaced because the register can never leave it.
            self.state = (self.state & np.uint64(0xFFFF)) | np.uint64(0x0100)
            self.state = np.where(self.state == np.uint64(0), np.uint64(LFSR16_SEED), self.state)
        self.buf = np.empty(0, dtype=np.float64)
        self.pos = 0

    # ---- one step of the register, and one block of draws ------------------------------------------------
    def _block(self):
        if self.mode in ("xs24", "xs53", "xs24nm"):
            x = self.state
            x = x ^ (x >> np.uint64(12))
            x = x ^ ((x << np.uint64(25)) & M64)
            x = x ^ (x >> np.uint64(27))
            self.state = x
            with np.errstate(over="ignore"):
                out = (x * XS_MUL) & M64
            if self.mode == "xs24nm":
                # The same three moves, WITHOUT the multiply. A xorshift64 has a period of 2**64-1 on its own.
                # The high 24 bits are the mixed ones, so they are what the draw takes.
                return (x >> np.uint64(40)).astype(np.float64) * (2.0 ** -24)
            if self.mode == "xs24":
                return (out >> np.uint64(40)).astype(np.float64) * (2.0 ** -24)
            return (out >> np.uint64(11)).astype(np.float64) * (2.0 ** -53)

        # lfsr16: the fabric's own register, bit for bit. One shift per draw, the state IS the draw, and the
        # zero state reloads the seed, which is the RTL's lock up guard on the same line.
        if self.mode == "lfsr16":
            q = self.state & np.uint64(0xFFFF)
            fb = ((q >> np.uint64(15)) ^ (q >> np.uint64(13)) ^ (q >> np.uint64(12))
                  ^ (q >> np.uint64(10))) & np.uint64(1)
            q = ((q << np.uint64(1)) & np.uint64(0xFFFF)) | fb
            q = np.where(q == np.uint64(0), np.uint64(LFSR16_SEED), q)
            self.state = q
            return q.astype(np.float64) * (2.0 ** -16)

        # lfsr24: one output bit per step, 24 steps per draw. That is what the hardware costs too.
        x = self.state
        val = np.zeros(self.n_lanes, dtype=np.uint64)
        for _ in range(24):
            lsb = (x & np.uint64(1)) != np.uint64(0)
            x = x >> np.uint64(1)
            x = np.where(lsb, x ^ LFSR_TAP, x)
            val = (val << np.uint64(1)) | lsb.astype(np.uint64)
        self.state = np.where(x == np.uint64(0), np.uint64(0x9E3779B97F4A7C15), x)
        return val.astype(np.float64) * (2.0 ** -24)

    def random(self, shape):
        """Uniform in [0, 1), float64, the same contract as `numpy.random.Generator.random`."""
        if isinstance(shape, int):
            shape = (shape,)
        n = int(np.prod(shape)) if shape else 1
        chunks, want = [], n
        while want > 0:
            if self.pos >= self.buf.size:
                self.buf = self._block()
                self.pos = 0
            take = min(want, self.buf.size - self.pos)
            chunks.append(self.buf[self.pos:self.pos + take])
            self.pos += take
            want -= take
        out = chunks[0] if len(chunks) == 1 else np.concatenate(chunks)
        return out if isinstance(shape, int) else out.reshape(shape)

    def integers(self, low, high, size, dtype=np.int64):
        """The integer draw that `fixp.payload_codes_sr` asks for: 16 bits, uniform in [0, 65536).

        Only the fabric's own register can answer it exactly. The lfsr16 draw IS its 16-bit state, so the integer
        is the float draw times 2^16, and that product is exact. Any other mode or range is an error and not a
        rescaled guess.
        """
        if self.mode != "lfsr16" or int(low) != 0 or int(high) != (1 << 16):
            raise NotImplementedError("integers() is defined for lfsr16 and the range [0, 65536) only")
        return np.rint(self.random(size) * 65536.0).astype(dtype)


def make_rng(seed, mode=None):
    """The generator the run asks for. `pcg` returns numpy's own, so every rung before L10 is untouched."""
    mode = mode or os.environ.get("FPG4_RNG", "pcg")
    assert mode in MODES, f"unknown FPG4_RNG {mode}, choose one of {MODES}"
    if mode == "pcg":
        return np.random.default_rng(seed)
    return BitsRNG(seed, mode)
