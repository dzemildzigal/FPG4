"""
model3_board.py: the fixture for the REAL three layer MNIST model on silicon, 784-64-64-10.

Run from python/:  uv run python model3_board.py
Writes ../board/store3.txt, act3.bin, bias3.txt, desc3.txt, want3.txt

WHY THIS FILE EXISTS. Every board run before this one used weights this project made up, and none of them ever drove
the bias store. The store `out/store_mnist_s42.npz` is a trained model that scores 96.96 on the MNIST test set in
Python, and it has three layers, sixty four wide, with a bias on every layer. This file turns that store into the four
files the board needs and computes the expected answer with the SAME integer modules the ladder was proven with:
`fixp_train.encode_blocks`, `fixp_train.encode_blocks_t` and `block_gemm.block_gemm`. No float is used anywhere after
the pixels are read.

WHAT "CHECKED AGAINST THE RING PATH" MEANS. Layer zero does not read the tile memory's activation copy, it reads the
ring, which the direct memory access engine fills with windows of seventeen byte blocks. So the fixture does not encode
its own input: it encodes the pixels exactly as `fixp_train.forward_int` does at the input point, and `act3.bin` carries
those codes and scales in the ring's own format, one block of sixteen codes and then its scale. The bytes the ring
streams are therefore the bytes this file's reference multiplied, and a disagreement is the hardware's and not the
encoder's.

THE STORE LAYOUT, AND WHY THE BIG LAYER SITS HIGH. A descriptor carries eleven bit block addresses, so no base may
reach two thousand and forty eight. Layer zero's weights are three thousand one hundred and thirty six blocks and cannot
fit in the low half, so they go at nine hundred and sixty and end exactly at four thousand and ninety five. The three
small regions and the ring share everything below:

    0      .. 255    layer one's weights, four blocks along the reduction axis by sixty four outputs
    256    .. 303    layer two's weights, twelve columns of which ten are real and two are padding
    304    .. 891    the ring, twelve windows of forty nine blocks
    892    .. 895    the encoder's output for layer zero, four blocks
    896    .. 899    the encoder's output for layer one, four blocks
    900    .. 959    free
    960    .. 4095   layer zero's weights, forty nine blocks by sixty four outputs

WHY THE LAST LAYER IS TWELVE WIDE. The lane array reads four outputs at a time, so a layer whose output count is not a
multiple of four needs either a mask or padding. `tile_mem_bank4` rotates its banks so any base works, but the walk still
steps four outputs at a time, and ten is not a multiple of four. Two columns of zeros make it twelve, the two extra lanes
answer zero, and the reader ignores them. `ac_stride` is three for that layer, which is twelve words over four lanes.
"""
import pathlib

import numpy as np

import block_gemm
import fixp_train as F
import mnist

FMT = F.FMT
HERE = pathlib.Path(__file__).resolve().parent
BRD = HERE.parent / "board"
SRC = HERE.parent / "out"

STORE = SRC / "store_mnist_s42.npz"

# THE FOUR REGIONS AND THE RING.
WC1_BASE, WC2_BASE = 0, 256
RING_BASE, RING_N, RING_BLK = 304, 12, 49
ENC0_BASE, ENC1_BASE = 892, 896
WC0_BASE = 960
DEPTH = 4096

K0, N0 = 784, 64
K1, N1 = 64, 64
K2, N2 = 64, 10
N2_PAD = 12                     # the lane array reads four outputs at a time, so the last layer pads to twelve
IMAGES = 128
BIAS0_BASE, BIAS1_BASE, BIAS2_BASE = 0, 16, 32   # four biases per bias word

L0_END = WC0_BASE + (K0 // 16) * N0
if L0_END != DEPTH:
    raise SystemExit("layer zero ends at %d and the memory holds %d, so the packing is wrong" % (L0_END, DEPTH))
if RING_BASE + RING_N * RING_BLK > ENC0_BASE:
    raise SystemExit("the ring ends at %d and the encoder starts at %d" % (RING_BASE + RING_N * RING_BLK, ENC0_BASE))
for name, base in (("WC0_BASE", WC0_BASE), ("WC1_BASE", WC1_BASE), ("WC2_BASE", WC2_BASE),
                   ("RING_BASE", RING_BASE), ("ENC0_BASE", ENC0_BASE), ("ENC1_BASE", ENC1_BASE)):
    if base >= 2048:
        raise SystemExit("%s is %d, and a descriptor address is eleven bits" % (name, base))


def load_store():
    """The trained store, with the last layer padded to twelve columns and every array as integers."""
    z = np.load(STORE)
    wc = [np.asarray(z["wc%d" % i], dtype=np.int64) for i in range(3)]
    ws = [np.asarray(z["ws%d" % i], dtype=np.int64) for i in range(3)]
    bb = [np.asarray(z["b%d" % i], dtype=np.int64) for i in range(3)]
    pp = [int(z["p%d" % i]) for i in range(3)]
    if int(z["fmt"]) != 0:
        raise SystemExit("the store is not in the UE6M2 package, and this fixture assumes it is")
    if wc[0].shape != (K0, N0) or wc[1].shape != (K1, N1) or wc[2].shape != (K2, N2):
        raise SystemExit("the store shapes are %s and this fixture wants %s" % (
            [w.shape for w in wc], [(K0, N0), (K1, N1), (K2, N2)]))
    wc[2] = np.pad(wc[2], ((0, 0), (0, N2_PAD - N2)))
    ws[2] = np.pad(ws[2], ((0, 0), (0, N2_PAD - N2)))
    # A PADDED COLUMN WITH A SCALE OF ZERO IS NOT THE SAME AS A COLUMN OF ZERO CODES. `encode_blocks_t` never writes a
    # zero scale, so the padded columns carry the smallest legal one and zero codes, which multiply to zero.
    if (ws[2][:, N2:] == 0).any():
        ws[2][:, N2:] = ws[2][:, N2 - 1:N2]
    bb[2] = np.pad(bb[2], (0, N2_PAD - N2))
    return wc, ws, bb, pp


def reference(wc, ws, bb, pp, n=None):
    """The whole model in the integer path, from the pixels to the logits. Returns (logits, marks).

    `n` is how many images to run and defaults to the module's `IMAGES`. It exists because `model3_full` needs the whole
    test set and this file needs a slice, and the two used to hold a COPY of this function each: fixing the missing
    requantisation in one of them left the other one writing `want10k.txt` with the old chain, which is how a fixed
    fault kept reaching the board.
    """
    X, _ = mnist.get_x_y_test(mnist.DATA)
    X = np.asarray(X)[:IMAGES if n is None else int(n)]
    a = F.input_int(X)                                  # the pixels at the input point, 52 for this package
    p_in = F.input_point(FMT)
    if p_in != pp[0]:
        raise SystemExit("the input point is %d and layer zero's point is %d, so a requantisation is missing"
                         % (p_in, pp[0]))

    a0c, a0s, _ = F.encode_blocks(a, pp[0], "nearest", FMT)         # what the ring must stream, byte for byte
    acc0, o0, n0 = block_gemm.block_gemm(a0c, a0s, wc[0], ws[0], pp[0], FMT)
    if o0.any() or n0.any():
        raise SystemExit("layer zero saturated in Python, so the store is not usable here")
    y0 = np.maximum(acc0 + bb[0][None, :], 0)

    # THE ONE REQUANTISATION BETWEEN LAYERS, AND IT WAS MISSING. `y0` sits at layer zero's point. Layer one reads its
    # input at layer ONE's point, and `block_gemm` decodes the activation with the point it is told. Without this shift
    # the codes written at 52 are read at 61, so every activation of layer one is 2^9 times the value it should be.
    # `fixp_train.forward_int` has always done this; this file did not, and it is the chain `want10k.txt` holds.
    a1 = F.requant(y0, pp[0], pp[1])
    e0c, e0s, _ = F.encode_blocks(a1, pp[1], "nearest", FMT)
    acc1, o1, n1 = block_gemm.block_gemm(e0c, e0s, wc[1], ws[1], pp[1], FMT)
    if o1.any() or n1.any():
        raise SystemExit("layer one saturated in Python")
    y1 = np.maximum(acc1 + bb[1][None, :], 0)

    a2 = F.requant(y1, pp[1], pp[2])
    e1c, e1s, _ = F.encode_blocks(a2, pp[2], "nearest", FMT)
    acc2, o2, n2 = block_gemm.block_gemm(e1c, e1s, wc[2], ws[2], pp[2], FMT)
    if o2.any() or n2.any():
        raise SystemExit("layer two saturated in Python")
    logits = acc2 + bb[2][None, :]
    if np.abs(logits).max() >= 2 ** 31:
        raise SystemExit("the logits reach %d, which does not fit the thirty two bit read out" % np.abs(logits).max())
    marks = {"a0c": a0c, "a0s": a0s, "y0": y0, "y1": y1, "e0": (e0c, e0s), "e1": (e1c, e1s), "p_in": p_in,
             "a1": a1, "a2": a2}
    return logits, marks


def store_lines(wc, ws):
    """The tile memory as the bridge writes it: one line per block, its address, its scale, sixteen codes."""
    out = ["%d 0 %s" % (i, " ".join("0" for _ in range(16))) for i in range(DEPTH)]

    def put(i, scale, codes):
        out[i] = "%d %d %s" % (i, int(scale), " ".join(str(int(c)) for c in codes))

    for kb in range(K1 // 16):
        for n in range(N1):
            put(WC1_BASE + kb * N1 + n, ws[1][kb, n], wc[1][kb * 16:(kb + 1) * 16, n])
    for kb in range(K2 // 16):
        for n in range(N2_PAD):
            put(WC2_BASE + kb * N2_PAD + n, ws[2][kb, n], wc[2][kb * 16:(kb + 1) * 16, n])
    for kb in range(K0 // 16):
        for n in range(N0):
            put(WC0_BASE + kb * N0 + n, ws[0][kb, n], wc[0][kb * 16:(kb + 1) * 16, n])
    return out


def act_bytes(a0c, a0s):
    """The ring's own format: for each image, each block, sixteen codes and then the scale byte."""
    raw = bytearray()
    for m in range(IMAGES):
        for kb in range(RING_BLK):
            raw += bytes(int(c) & 0xFF for c in a0c[m, kb * 16:(kb + 1) * 16])
            raw += bytes([int(a0s[m, kb]) & 0xFF])
    if len(raw) != IMAGES * RING_BLK * 17:
        raise SystemExit("the activation file is %d bytes, want %d" % (len(raw), IMAGES * RING_BLK * 17))
    return bytes(raw)


def bias_lines(bb):
    """One line per bias word: its address and the four values it carries. The values are at the accumulator width."""
    out = []
    for base, b in ((BIAS0_BASE, bb[0]), (BIAS1_BASE, bb[1]), (BIAS2_BASE, bb[2])):
        b = np.asarray(b, dtype=np.int64)
        if b.size % 4:
            b = np.pad(b, (0, 4 - b.size % 4))
        for w in range(b.size // 4):
            vals = b[w * 4:(w + 1) * 4]
            for v in vals:
                if not (-(2 ** 47) <= int(v) < 2 ** 47):
                    raise SystemExit("the bias %d does not fit forty eight bits" % int(v))
            out.append("%d %s" % (base + w, " ".join(str(int(v)) for v in vals)))
    return out


def desc_words(kb, n, m, ac, wc, enc, bias, pe, stride, relu, enc_en, enc_up, last):
    """The three register words of one descriptor entry, in the bit order `fpg4_pkg.sv` declares."""
    w0 = ((last & 1) << 27) | ((enc_up & 1) << 26) | ((enc_en & 1) << 25) | ((relu & 1) << 24) \
        | ((m & 0xFF) << 16) | ((n & 0xFF) << 8) | (kb & 0xFF)
    w1 = ((pe & 0x1FF) << 22) | ((wc & 0x7FF) << 11) | (ac & 0x7FF)
    w2 = ((stride & 0x3FF) << 22) | ((bias & 0x7FF) << 11) | (enc & 0x7FF)
    return "%08x %08x %08x" % (w0, w1, w2)


def main():
    wc, ws, bb, pp = load_store()
    logits, mk = reference(wc, ws, bb, pp)

    _, labels = mnist.get_x_y_test(mnist.DATA)
    labels = np.asarray(labels)[:IMAGES]
    hit = int((logits[:, :N2].argmax(axis=1) == labels).sum())
    print("reference: %d of %d test images classify correctly, %.2f percent on this batch of %d"
          % (hit, IMAGES, 100.0 * hit / IMAGES, IMAGES))
    print("reference: points %s, the input point %d" % (pp, mk["p_in"]))
    print("reference: the widest logit is %d and the accumulator holds thirty two bits" % int(np.abs(logits).max()))
    print("reference: layer zero answers %d values, its first is %d" % (mk["y0"].size, int(mk["y0"][0, 0])))

    (BRD / "store3.txt").write_text("\n".join(store_lines(wc, ws)) + "\n")
    (BRD / "act3.bin").write_bytes(act_bytes(mk["a0c"], mk["a0s"]))
    (BRD / "bias3.txt").write_text("\n".join(bias_lines(bb)) + "\n")
    (BRD / "want3.txt").write_text("\n".join(" ".join(str(int(v)) for v in row) for row in logits) + "\n")

    d0 = desc_words(K0 // 16, N0, 1, RING_BASE, WC0_BASE, ENC0_BASE, BIAS0_BASE, pp[0], N0 // 4, 1, 1, 0, 0)
    d1 = desc_words(K1 // 16, N1, 1, ENC0_BASE, WC1_BASE, ENC1_BASE, BIAS1_BASE, pp[1], N1 // 4, 1, 1, 0, 0)
    d2 = desc_words(K2 // 16, N2_PAD, 1, ENC1_BASE, WC2_BASE, 0, BIAS2_BASE, pp[2], N2_PAD // 4, 0, 0, 0, 1)
    (BRD / "desc3.txt").write_text(d0 + "\n" + d1 + "\n" + d2 + "\n")

    # THE BLOCK THE ENCODER LEAVES FOR LAYER ONE, for the last image. Every image writes the same four blocks, so what
    # stays in the memory at the end is the last one.
    e0c, e0s = mk["e0"]
    last = IMAGES - 1
    (BRD / "block3.txt").write_text("\n".join(
        "%d %d %s" % (ENC0_BASE + b, int(e0s[last, b]), " ".join(str(int(c)) for c in e0c[last, b * 16:(b + 1) * 16]))
        for b in range(K1 // 16)) + "\n")

    print("descriptor layer 0: %s" % d0)
    print("descriptor layer 1: %s" % d1)
    print("descriptor layer 2: %s" % d2)
    print("store %d blocks, layer zero at %d to %d, the ring at %d for %d images of %d blocks"
          % (DEPTH, WC0_BASE, L0_END - 1, RING_BASE, RING_N, RING_BLK))
    print("bias words %d, at %d, %d and %d" % (len(bias_lines(bb)), BIAS0_BASE, BIAS1_BASE, BIAS2_BASE))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
