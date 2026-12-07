"""
model2_board.py: the fixture for a TWO LAYER model on silicon.

Run from python/:  uv run python model2_board.py
Writes ../board/store2.txt, ../board/want2.txt, ../board/desc2.txt

WHY THIS FILE EXISTS. Every board run so far is one layer, so `run_sel` and `layer_seq` never leave layer zero and the
layer loop is proven only in simulation. This fixture sends the same 128 images through two layers, where layer two reads
the block the encoder wrote for layer one, and it computes the expected logits with the same integer modules the ladder
was proven with. Nothing here uses a float.

WHERE THE INPUTS COME FROM. Layer one's weight blocks and the 128 images are the EXISTING board fixture, read back from
`board/stream_store.txt` and `board/stream_act.bin` as codes and scales, not decoded and re-encoded. The hardware
multiplies codes against codes, so reading the fixture the same way the engine reads the memory is what makes the
comparison exact.

THE LAYER ONE ANSWER IS CHECKED AGAINST `stream_want.txt` BEFORE ANYTHING ELSE. That file is what build 73 and build 74
answered 128 of 128 on silicon, so a mismatch here is this file's fault and not the hardware's.

THE STORE IS 850 BLOCKS AND BLOCK 833 IS THE ENCODER'S. The bridge writes sequentially, so the file carries a block at
833 that the encoder overwrites at run time, exactly as `tb_fwd_model` does. 850 blocks of 17 bytes is 14,450 bytes, the
same number the bench prints for its own store.
"""
import pathlib

import numpy as np

import block_gemm
import fixp_train as F

FMT = F.FMT
HERE = pathlib.Path(__file__).resolve().parent
BRD = HERE.parent / "board"      # where the new fixture is written, and it is copied to the PYNQ
SRC = HERE.parent / "out"        # where `bench_stream.py` left the fixture the board already answers

K1, N1 = 784, 16
K2, N2 = 16, 16
IMAGES = 128
P_GEMM1 = 40          # layer one's point, which is the register the board fixture already writes at 0x20
P_W2 = 40             # the encode point of layer two's weights

# THE STORE LAYOUT OF THE BOARD FIXTURE, which is not the bench's layout. The board holds layer one's weights from
# address zero, the ring streams its windows from 784, and the encoder writes above the ring. So layer two's weights go in
# the first free block above the twelve ring windows: 784 + 12 * 49 is 1,372, and sixteen blocks end at 1,387, which is
# below the encoder's base of 1,400. A clash here is a wrong answer with no other symptom, so the guard below stops.
WIN_BASE, WIN_N, WIN_BLK = 784, 12, 49
WC1_BASE = 0
AC1_BASE = WIN_BASE                     # layer one reads the ring
ENC1_BASE = 1400                        # where the encoder writes, the same base the board fixture uses
WC2_BASE = WIN_BASE + WIN_N * WIN_BLK   # 1,372, the first block above the ring
AC2_BASE = ENC1_BASE                    # layer two reads what layer one wrote
NBLOCKS = WC2_BASE + (K2 // 16) * N2    # 1,388
if WC2_BASE + (K2 // 16) * N2 > ENC1_BASE:
    raise SystemExit("layer two's weights end at %d and the encoder starts at %d" % (NBLOCKS, ENC1_BASE))


def read_store(path):
    """The store file as the hardware sees it: one scale code and sixteen payload codes per block, in file order."""
    rows = [list(map(int, line.split())) for line in path.read_text().split("\n") if line.strip()]
    for i, r in enumerate(rows):
        if len(r) < 18:
            raise SystemExit("%s: line %d has %d fields, want 18" % (path, i + 1, len(r)))
    return rows


def read_acts(path):
    """`stream_act.bin`: 128 images of 49 blocks, each block sixteen payload bytes and then its scale byte."""
    raw = path.read_bytes()
    per = (K1 // 16) * 17
    if len(raw) != IMAGES * per:
        raise SystemExit("%s holds %d bytes, want %d images of %d" % (path, len(raw), IMAGES, per))
    codes = np.zeros((IMAGES, K1), dtype=np.int64)
    scales = np.zeros((IMAGES, K1 // 16), dtype=np.int64)
    for m in range(IMAGES):
        for kb in range(K1 // 16):
            off = m * per + kb * 17
            codes[m, kb * 16:(kb + 1) * 16] = list(raw[off:off + 16])
            scales[m, kb] = raw[off + 16]
    return codes, scales


def main():
    rows = read_store(SRC / "stream_store.txt")
    if len(rows) != (K1 // 16) * N1:
        raise SystemExit("the store file holds %d blocks, want %d" % (len(rows), (K1 // 16) * N1))

    # ------------------------------------------------------------------ layer one, read back as codes and scales
    w1c = np.zeros((K1, N1), dtype=np.int64)
    w1s = np.zeros((K1 // 16, N1), dtype=np.int64)
    for kb in range(K1 // 16):
        for n in range(N1):
            r = rows[WC1_BASE + kb * N1 + n]
            if r[0] != WC1_BASE + kb * N1 + n:
                raise SystemExit("the store file is not in address order at block %d" % r[0])
            w1s[kb, n] = r[1]
            w1c[kb * 16:(kb + 1) * 16, n] = r[2:18]

    ac1, as1 = read_acts(SRC / "stream_act.bin")

    acc1, ovf1, nan1 = block_gemm.block_gemm(ac1, as1, w1c, w1s, P_GEMM1, FMT)
    if ovf1.any() or nan1.any():
        raise SystemExit("layer one saturated, the fixture is not usable")
    y1 = np.maximum(acc1, 0)          # the board writes no bias, so this is the bias store all zeros

    # `stream_want.txt` HOLDS THE RAW ACCUMULATOR AND THE BOARD READS THE ACTIVATED ANSWER. Half of every image's answers
    # are negative by construction, so a comparison against the raw file disagrees on exactly the thousand and twenty four
    # values the activation zeroes, which is how the first version of this check failed and named its own cause.
    want1 = np.array([list(map(int, line.split())) for line in (SRC / "stream_want.txt").read_text().split("\n")
                      if line.strip()], dtype=np.int64)
    want1 = np.maximum(want1, 0)
    if y1.shape != want1.shape or not (y1 == want1).all():
        bad = int((y1 != want1).sum())
        raise SystemExit("this file's layer one disagrees with stream_want.txt in %d of %d values, so the rest of the "
                         "chain would be built on a wrong operand" % (bad, y1.size))
    print("layer one %d of %d values agree with stream_want.txt under the activation, the fixture the board answers"
          % (y1.size, y1.size))

    # ------------------------------------------------------------------ the encoder, exactly as `enc_block` does it
    e1, es1, _ = F.encode_blocks(y1, P_GEMM1, "nearest", FMT)
    e1 = e1.reshape(IMAGES, K2)
    es1 = es1.reshape(IMAGES, 1)
    print("the encoded block of image %d: scale %d, codes %s" % (IMAGES - 1, int(es1[-1, 0]),
                                                                [int(c) for c in e1[-1]]))

    # ------------------------------------------------------------------ layer two
    # A DIFFERENT PATTERN FROM LAYER ONE'S WEIGHTS, so a weight block read from the wrong base is visible. Every entry is
    # distinct and the span is wide enough that a wrong column cannot answer the right number.
    W2 = np.zeros((K2, N2), dtype=np.int64)
    for k in range(K2):
        for n in range(N2):
            W2[k, n] = 200 + ((7 * n + 11 * k) % 23) * 40

    # THE BANK RULE. `tile_mem_bank4` gives lane `i` bank `i`, so a step's four weight addresses must start on a
    # multiple of four and run up. That needs two facts, and both are asserted here rather than discovered on silicon:
    # the weight base is a multiple of four, and the number of outputs is a multiple of four. A layer with ten outputs
    # must therefore be padded with zero columns to twelve, and the two extra lanes answer values nobody reads.
    for name, base in (("WC1_BASE", WC1_BASE), ("WC2_BASE", WC2_BASE)):
        if base % 4 != 0:
            raise SystemExit("%s is %d and the weight banks need a multiple of four" % (name, base))
    if N2 % 4 != 0:
        raise SystemExit("layer two has %d outputs and the weight banks need a multiple of four, so pad it" % N2)

    w2c, w2s, _ = F.encode_blocks_t(W2, P_W2, "nearest", FMT)
    P_2 = F.gemm_point(es1, w2s, FMT)
    acc2, ovf2, nan2 = block_gemm.block_gemm(e1, es1, w2c, w2s, P_2, FMT)
    if ovf2.any() or nan2.any():
        raise SystemExit("layer two saturated, lower the weights of layer two")
    y2 = acc2                        # no activation on the last layer: these are the logits

    print("layer two point %d, logits of image %d %s" % (P_2, IMAGES - 1, [int(v) for v in y2[-1]]))

    # ------------------------------------------------------------------ the store, in the tile memory's own order
    out = ["%d %d %s" % (i, rows[i][1], " ".join(str(int(c)) for c in rows[i][2:18])) for i in range(len(rows))]
    # THE RING'S AREA IS PADDED WITH ZEROS because the load writes sequentially and layer two's weights sit above it. The
    # ring overwrites every padded block before a run reads it, so a zero here is never read.
    while len(out) < WC2_BASE:
        out.append("%d 0 %s" % (len(out), " ".join("0" for _ in range(16))))
    for kb in range(K2 // 16):
        for n in range(N2):
            out.append("%d %d %s" % (WC2_BASE + kb * N2 + n, w2s[kb, n],
                                     " ".join(str(int(c)) for c in w2c[kb * 16:(kb + 1) * 16, n])))
    if len(out) != NBLOCKS:
        raise SystemExit("the store holds %d blocks, want %d" % (len(out), NBLOCKS))
    (BRD / "store2.txt").write_text("\n".join(out) + "\n")
    (BRD / "want2.txt").write_text("\n".join(" ".join(str(int(v)) for v in row) for row in y2) + "\n")

    # ------------------------------------------------------------------ the descriptor, three words per layer
    d0 = desc_words(K1 // 16, N1, 1, AC1_BASE, WC1_BASE, ENC1_BASE, 0, P_GEMM1, 1, 1, 0, 0)
    d1 = desc_words(K2 // 16, N2, 1, AC2_BASE, WC2_BASE, 0, 0, P_2, 0, 0, 0, 1)
    (BRD / "desc2.txt").write_text(d0 + "\n" + d1 + "\n")
    # THE BLOCK THE ENCODER LEAVES BEHIND, for the last image. Every image writes the same block address, because the
    # loop is image outer and layer inner, so the block still in the memory when the model finishes is the last one.
    (BRD / "block2.txt").write_text("%d %s\n" % (int(es1[-1, 0]), " ".join(str(int(c)) for c in e1[-1])))
    print("descriptor layer 0: %s" % d0)
    print("descriptor layer 1: %s" % d1)
    print("store blocks %d, of which the encoder writes block %d" % (NBLOCKS, ENC1_BASE))


def desc_words(kb, n, m, ac, wc, enc, bias, pe, relu, enc_en, enc_up, last):
    """The three register words of one descriptor entry, in the bit order `fpg4_pkg.sv` declares.

    THE SAME FUNCTION AS `model3_vectors.desc_words`, and it is a copy on purpose: the bench and the board must be able to
    disagree. If both read one function, one wrong bit position would make both wrong in the same way and neither would
    catch it.
    """
    w0 = ((last & 1) << 27) | ((enc_up & 1) << 26) | ((enc_en & 1) << 25) | ((relu & 1) << 24) \
        | ((m & 0xFF) << 16) | ((n & 0xFF) << 8) | (kb & 0xFF)
    w1 = ((pe & 0x1FF) << 22) | ((wc & 0x7FF) << 11) | (ac & 0x7FF)
    w2 = ((4 & 0x3FF) << 22) | ((bias & 0x7FF) << 11) | (enc & 0x7FF)
    return "%08x %08x %08x" % (w0, w1, w2)


if __name__ == "__main__":
    main()
