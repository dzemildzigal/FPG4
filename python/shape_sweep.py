"""
shape_sweep.py: one layer on silicon, at every shape that fits, so the cost model has a measurement under it.

Run from python/:  uv run python shape_sweep.py
Writes ../out/sweep/<tag>.{store.txt,desc.txt,bias.txt,act.bin,want.txt} and ../out/sweep/index.json

WHY THIS FILE EXISTS. `docs/roadmap.md` section 3 says one output group costs one clear clock plus one clock per block
pair, and one layer costs six more clocks at its start and its drain:

    clocks of one layer = (N / 4) * (K / 16 + 1) + 6

Those two constants came from TWO measurements, build 57 (one layer, 206 clocks) and build 93 (three layers, 913
clocks), solved as two equations in two unknowns. Two equations fit any two numbers. The sweep is the third, fourth and
nineteenth measurement: one layer of the real design, run on the board, at shapes from sixteen inputs by sixteen
outputs up to two thousand and forty eight by sixteen. If the formula is right, every case lands within a clock or two
of it. If it is wrong, the residuals will not be noise around zero, they will be a slope.

WHAT EACH CASE IS. One layer in model mode, `last` set, no encoder, no activation, a bias on every output, and a batch
of eight images in one transfer. The eight images differ, so a window read from the wrong slot shows up as an answer
that belongs to another image. Every answer is compared against `block_gemm.block_gemm`, the same integer chain the
lanes are built from, with no float anywhere in the fixture.

WHY THE SHAPES COME IN THREE FAMILIES. One family varies K at fixed N, so the residual is linear in K and the slope is
the per block pair cost. One varies N at fixed K, so the residual is linear in N/4 and the slope is the per group cost.
One varies N at a second K, which is what tells a real model from a fit. The 784 by 64 case is the real first layer of
the MNIST model, so it can be checked against the three layer run that is already on the board log.

THE LAYOUT, AND WHY THE RING COMES FIRST. A descriptor carries eleven bit block addresses, so the weight base must be
below 2048, while the two together must end inside the 4096 blocks of the tile memory:

    0                .. B * K/16 - 1     the ring, B windows of K/16 blocks
    B * K/16         .. + (K/16) * N - 1 the weights, one block per reduction block per output

The accumulator store is a separate memory, so none of this can collide with the answers.
"""
import json
import pathlib

import numpy as np

import block_gemm
import fixp_train as F

FMT = F.FMT
HERE = pathlib.Path(__file__).resolve().parent
OUT = HERE.parent / "out" / "sweep"

DEPTH = 4096
BATCH = 8
P_ACT = 40                      # the point the activations are encoded at
P_W = 40                        # the point the weights are encoded at
AMUL, ASPAN = 3000, 250         # the activation integers, at P_ACT
WMUL, WSPAN = 40000, 17         # the weight integers, at P_W

CASES = [
    # (K, N, ripple). Three families, the real first layer of the model, and one case with a block ripple.
    #
    # RIPPLE IS NOT DECORATION. Every case here carries uniform blocks, so every term lands at the same alignment shift
    # E and the shifter that moves a term into the layer's point is never asked to do anything. The ripple makes the
    # blocks differ in magnitude by up to four, so the case asks the shifter for a different amount on different blocks.
    # Without one such case, exact answers would prove the adder and not the aligner.
    (16, 16, 0), (32, 16, 0), (64, 16, 0), (128, 16, 0), (256, 16, 0), (512, 16, 0), (784, 16, 0),
    (1024, 16, 0), (2048, 16, 0),
    (64, 4, 0), (64, 8, 0), (64, 32, 0), (64, 64, 0), (64, 128, 0),
    (256, 4, 0), (256, 8, 0), (256, 32, 0), (256, 64, 0),
    (784, 64, 0),
    (784, 16, 1),
]


def desc_words(kb, n, m, ac, wc, enc, bias, pe, stride, relu, enc_en, enc_up, last):
    """The three register words of one descriptor entry, in the bit order `fpg4_pkg.sv` declares."""
    w0 = ((last & 1) << 27) | ((enc_up & 1) << 26) | ((enc_en & 1) << 25) | ((relu & 1) << 24) \
        | ((m & 0xFF) << 16) | ((n & 0xFF) << 8) | (kb & 0xFF)
    w1 = ((pe & 0x1FF) << 22) | ((wc & 0x7FF) << 11) | (ac & 0x7FF)
    w2 = ((stride & 0x3FF) << 22) | ((bias & 0x7FF) << 11) | (enc & 0x7FF)
    return "%08x %08x %08x" % (w0, w1, w2)


def activations(K, m, ripple=0):
    """The input integers of image m. Two images never share a pattern, so a wrong window cannot pass."""
    k = np.arange(K, dtype=np.int64)
    v = AMUL + ASPAN * ((k * 7 + m * 13) % 24)
    if ripple:
        v = v * (2 ** ((k // 16) % 3))
    return v


def weights(K, N):
    """The weights. Every column differs, so a block read one address out is a wrong answer and not a rounding."""
    k = np.arange(K, dtype=np.int64)[:, None]
    n = np.arange(N, dtype=np.int64)[None, :]
    return 1 + ((3 * n + 5 * k) % WSPAN) * WMUL


def layout(K, N):
    """(ring base, ring blocks per image, weight base, weight blocks). Raises when the shape does not fit."""
    kb, grp = K // 16, N // 4
    ac = 0
    wc = BATCH * kb
    blocks = kb * N
    if K % 16:
        raise SystemExit("K %d is not a whole number of blocks of sixteen" % K)
    if N % 4:
        raise SystemExit("N %d is not a whole number of output groups of four" % N)
    if kb > 255:
        raise SystemExit("K %d needs %d blocks and the descriptor field is eight bits" % (K, kb))
    if N > 255:
        raise SystemExit("N %d does not fit the descriptor's eight bit output count" % N)
    if wc >= 2048:
        raise SystemExit("K %d needs a ring of %d blocks, and then the weight base is %d with an eleven bit field"
                         % (K, BATCH * kb, wc))
    if wc + blocks > DEPTH:
        raise SystemExit("K %d by N %d needs %d blocks and the memory holds %d" % (K, N, wc + blocks, DEPTH))
    return ac, kb, wc, blocks


def bias_of(N, accmax, step):
    """A signed bias on every output, about two per cent of the accumulator, so it is visible in every answer."""
    unit = max(1, int(accmax) // 200)
    return np.array([(1 if n % 2 == 0 else -1) * ((step * n + 1) * unit) for n in range(N)], dtype=np.int64)


def build(K, N, ripple=0):
    """One case: the reference answers, the store text, the activation bytes, the bias lines and the descriptor."""
    ac, kb, wc, blocks = layout(K, N)
    grp = N // 4

    A = np.stack([activations(K, m, ripple) for m in range(BATCH)])
    W = weights(K, N)

    a_codes, a_scale, _ = F.encode_blocks(A, P_ACT, "nearest", FMT)
    w_codes, w_scale, _ = F.encode_blocks_t(W, P_W, "nearest", FMT)
    pe = F.gemm_point(a_scale, w_scale, FMT)
    if pe is None:
        raise SystemExit("%dx%d has no live block, so it has no point" % (K, N))
    acc, ovf, nan = block_gemm.block_gemm(a_codes, a_scale, w_codes, w_scale, pe, FMT)
    if ovf.any():
        raise SystemExit("%dx%d saturated the accumulator, so the fixture is outside the design's range" % (K, N))
    if nan.any():
        raise SystemExit("%dx%d produced a NaN scale" % (K, N))

    bias = bias_of(N, np.abs(acc).max(), 1 + (K + N) % 4)
    want = acc + bias[None, :]
    if np.abs(want).max() >= 2 ** 31:
        raise SystemExit("%dx%d answers reach %d and the read out hands over thirty two bits"
                         % (K, N, int(np.abs(want).max())))

    # A BLOCK WHOSE SCALE CODE IS ZERO READS BACK AS SIXTEEN ZEROS. That would make the case pass on a memory that
    # never loaded it, so it is refused rather than reported. The magnitude of a block is its largest element, so the
    # shape is reduced block by block and not image by image.
    a_blockmax = np.abs(A.reshape(BATCH, kb, 16)).max(axis=-1)
    w_blockmax = np.abs(W.reshape(kb, 16, N)).max(axis=1)
    for name, sc, blockmax in (("activation", a_scale, a_blockmax), ("weight", w_scale, w_blockmax)):
        live = blockmax > 0
        if (np.asarray(sc)[live] == 0).any():
            raise SystemExit("%dx%d has %d %s blocks with scale code nought, which the board would read as zeros"
                             % (K, N, int((np.asarray(sc)[live] == 0).sum()), name))

    # THE STORE, IN THE TILE MEMORY'S OWN ORDER: address, scale, sixteen payload codes.
    lines = ["%d 0 %s" % (i, " ".join("0" for _ in range(16))) for i in range(DEPTH)]
    for kbi in range(kb):
        for n in range(N):
            i = wc + kbi * N + n
            lines[i] = "%d %d %s" % (i, int(w_scale[kbi, n]),
                                     " ".join(str(int(c)) for c in w_codes[kbi * 16:(kbi + 1) * 16, n]))

    # THE RING'S OWN BYTES: for each image, each block, sixteen codes and then the scale.
    raw = bytearray()
    for m in range(BATCH):
        for kbi in range(kb):
            raw += bytes(int(c) & 0xFF for c in a_codes[m, kbi * 16:(kbi + 1) * 16])
            raw += bytes([int(a_scale[m, kbi]) & 0xFF])
    if len(raw) != BATCH * kb * 17:
        raise SystemExit("the activation file is %d bytes and the layout asks for %d" % (len(raw), BATCH * kb * 17))

    # THE BIAS, four accumulator values per word.
    bias_lines = []
    padded = np.pad(bias, (0, (-N) % 4))
    for w in range(padded.size // 4):
        vals = padded[w * 4:(w + 1) * 4]
        bias_lines.append("%d %s" % (w, " ".join(str(int(v)) for v in vals)))

    shift_lo = int((F.scale_exponents(a_scale, FMT)[:, :, None] + F.scale_exponents(w_scale, FMT)[None, ...]).min()) - pe
    shift_hi = int((F.scale_exponents(a_scale, FMT)[:, :, None] + F.scale_exponents(w_scale, FMT)[None, ...]).max()) - pe
    desc = desc_words(kb, N, 1, ac, wc, 0, 0, pe, grp, 0, 0, 0, 1)
    meta = {"K": K, "N": N, "kb": kb, "grp": grp, "batch": BATCH, "pe": int(pe), "ring": ac,
            "wc": wc, "blocks": blocks, "pred": grp * (kb + 1) + 6, "ripple": ripple,
            "eshift": "%d..%d" % (shift_lo, shift_hi),
            "accmax": int(np.abs(acc).max())}
    return meta, lines, bytes(raw), bias_lines, want, desc


def tag_of(K, N, ripple=0):
    return "k%04d_n%03d%s" % (K, N, "r" if ripple else "")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    index = []
    print("%-12s %5s %5s %6s %9s %9s %8s" % ("case", "K", "N", "blocks", "point", "max |acc|", "shift E"))
    for K, N, ripple in CASES:
        tag = tag_of(K, N, ripple)
        meta, lines, raw, bias_lines, want, desc = build(K, N, ripple)
        meta["tag"] = tag
        (OUT / (tag + ".store.txt")).write_text("\n".join(lines) + "\n")
        (OUT / (tag + ".desc.txt")).write_text(desc + "\n")
        (OUT / (tag + ".bias.txt")).write_text("\n".join(bias_lines) + "\n")
        (OUT / (tag + ".act.bin")).write_bytes(raw)
        (OUT / (tag + ".want.txt")).write_text("\n".join(" ".join(str(int(v)) for v in row) for row in want) + "\n")
        index.append(meta)
        print("%-12s %5d %5d %6d %9d %9d %8s" % (tag, K, N, meta["blocks"], meta["pe"], meta["accmax"],
                                                  meta["eshift"]))
    (OUT / "index.json").write_text(json.dumps(index, indent=1) + "\n")
    print("")
    print("SHAPE_SWEEP cases %d, batch %d, store %d blocks, activation %d bytes at most"
          % (len(index), BATCH, DEPTH, max(c["kb"] for c in index) * 17 * BATCH))
    print("SHAPE_SWEEP prediction clocks per image = (N/4) * (K/16 + 1) + 6")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
