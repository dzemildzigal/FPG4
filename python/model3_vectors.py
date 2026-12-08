"""
model3_vectors.py: the vectors for a two layer model, where layer two reads what layer one wrote.

Run from python/:  uv run python model3_vectors.py
Writes ../rtl/tb/vec_model_store.txt and ../rtl/tb/vec_model.txt

Run from python/:  uv run python model3_vectors.py --n2 64 --out vec_model64
Writes ../rtl/tb/vec_model64_store.txt and ../rtl/tb/vec_model64.txt

WHY THERE IS A SECOND WIDTH. The encoder turns sixteen answers into one block, so a layer with sixteen outputs gives the
collector ONE block. The model on silicon gives it four, sixty four answers at sixteen groups, and the build that made the
read out walk faster lost half of those four without a single counter noticing. A bench whose case file only ever asks for
one block cannot see that. Sixty four outputs is the smallest width that asks for four blocks, so it is the width the join
bench runs as its second case.

WHY THIS FILE EXISTS. `fwd_vectors.py` proves one layer. One layer cannot show whether the engine hands its own answer
to the next layer, which is the whole point of the encoder and of the per layer descriptor. Here layer one writes sixteen
answers, the encoder turns them into one block, layer two reads that block, and the expected logits are computed by the
same integer modules the ladder was proven with. Nothing in this file uses a float.

THE CHAIN, in the order the hardware runs it:

    A  (1, 784) integer activations
    layer 1:  encode A at P_ACT, encode W1 at P_W1, block_gemm at P_1, add bias1, ReLU
    the encoder:  those sixteen integers become ONE block, sixteen payload codes and one scale, at P_ENC
    layer 2:  block_gemm of that block against W2 (one block deep) at P_2, add bias2, no ReLU

THE POINTS ARE NOT ONE NUMBER. Each layer has its own point, and the point a value is ENCODED at is not the point the
next layer's GEMM runs at: the scale code carries the magnitude, and the GEMM's point only fixes the frame of the integer
answer. The descriptor carries one point per layer, and the bench is given the same ones.

THE CASE IS CHOSEN SO A WRONG LANE IS VISIBLE. Every activation is positive, so the reduction cannot cancel. Every block
of activations has a different maximum, so a scale read from the wrong block changes the answer. Column n of W1 is scaled
by two to the power n, so the sixteen outputs do not look alike.
"""
import pathlib
import sys

import numpy as np

import block_gemm
import fixp_train as F

OUT = pathlib.Path(__file__).resolve().parent.parent / "rtl" / "tb"
FMT = F.FMT

# THE SHAPE. 784 = 49 blocks of sixteen, which is one MNIST image and the narrow model's first layer.
K1, N1 = 784, 16
# THE SECOND LAYER'S WIDTH IS THE ONE KNOB, and sixteen is the width the first case file was proved at. Sixty four is four
# encoder blocks, which is what the model on silicon asks for.
N2 = 16
OUT_NAME = "vec_model"
for _i, _a in enumerate(sys.argv):
    if _a == "--n2" and _i + 1 < len(sys.argv):
        N2 = int(sys.argv[_i + 1])
    if _a == "--out" and _i + 1 < len(sys.argv):
        OUT_NAME = sys.argv[_i + 1]
K2 = 16
IMAGES = 1

# THE POINTS OF THE TWO ENCODINGS. These are fixed by the input data, exactly as the training loop fixes them.
P_ACT = 44          # the activations of layer 1
P_W1  = 40          # the weights of layer 1
P_W2  = 40          # the weights of layer 2
# THE TWO LAYER POINTS ARE NOT GUESSED, THEY ARE COMPUTED FROM THE SCALES, by the same function the training loop uses.
# A guessed point is what made the first version of this file a weak case: layer 2's point sat forty bits above the
# value it was meant to hold, every product shifted out, and the sixteen logits came back as the bias alone. A case in
# which the GEMM contributes nothing cannot see a broken GEMM.

# THE STORE LAYOUT. Activations first, then the weights of each layer, then the block the encoder writes.
AC1_BASE  = 0
WC1_BASE  = AC1_BASE + K1 // 16                        # 49
ENC1_BASE = WC1_BASE + (K1 // 16) * N1                 # 833
# WHERE LAYER TWO'S WEIGHTS GO. The sixteen output case keeps the address the proven case file already uses, because two
# benches were measured against it. The wide case reserves the WHOLE accumulator span first, so that no weight block sits
# under a live accumulator write: sixty four answers are sixteen addresses, and sixteen weight blocks starting one address
# after the accumulator base would be read and overwritten in the same stretch of the run.
WC2_BASE  = ENC1_BASE + (1 if N2 == 16 else N2 // 4)
# LAYER 2 READS WHAT LAYER 1 WROTE, so its activation base IS the encoder's base.
AC2_BASE  = ENC1_BASE

BIAS1_BASE = 0          # store words 0 to 3, sixteen outputs at four per word
BIAS2_BASE = 4
# THE SIXTEEN MULTIPLIERS OF W1's COLUMNS. Distinct, rising, and inside a ten to one span so the block scale can
# carry every one of them without sending an answer to zero code.
MULT = [10, 12, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 70, 80, 90, 100]


def main():
    # ------------------------------------------------------------------ the operands, on a pattern
    # A ramp on the index with period 24, so each block of sixteen has its own maximum and its own scale.
    idx = np.arange(K1, dtype=np.int64)
    A = 3000 + 250 * ((idx * 7) % 24)
    A = np.tile(A, (IMAGES, 1))

    # THE SIXTEEN COLUMNS OF W1 ARE SIXTEEN DIFFERENT MULTIPLIERS, and every ratio between them is different, so the
    # encoded block of sixteen answers is a pattern that no lane swap and no wrong scale can reproduce. The span is ten
    # to one, which is inside the twelve to one a block scale can carry, so no answer is lost to the payload grid.
    W1 = np.zeros((K1, N1), dtype=np.int64)
    for n in range(N1):
        W1[:, n] = np.int64(MULT[n]) * np.int64(1000) + np.int64(k_step(K1, n))

    # Layer 2's weights, a different pattern, so a weight block read from layer 1 is visible.
    W2 = np.zeros((K2, N2), dtype=np.int64)
    for k in range(K2):
        for n in range(N2):
            W2[k, n] = 1 + ((3 * n + 5 * k) % 17) * 40

    # THE BIAS IS SIGNED AND ABOUT TWO PER CENT OF THE ACCUMULATOR, so it is visible in every answer and it cannot
    # carry the answer on its own. `fwd_vectors.py` records what a bias that swamps the GEMM costs: the gate passed
    # with the whole reduction broken.
    def bias_of(n_out, accmax, step):
        unit = max(1, int(accmax) // 200)
        return np.array([(1 if n % 2 == 0 else -1) * ((step * n + 1) * unit) for n in range(n_out)], dtype=np.int64)

    # ------------------------------------------------------------------ layer one
    ac1, as1, _ = F.encode_blocks(A, P_ACT, "nearest", FMT)
    w1c, w1s, _ = F.encode_blocks_t(W1, P_W1, "nearest", FMT)
    # THE POINT OF THE GEMM, COMPUTED FROM THE TWO SCALE SETS. `gemm_point` is the training loop's own rule and it is
    # what the descriptor's `p_exp` field carries. `block_gemm` costs one extra pass nothing: it is called twice, once
    # to learn the point and once at it.
    P_1 = F.gemm_point(as1, w1s, FMT)
    acc1, ovf1, nan1 = block_gemm.block_gemm(ac1, as1, w1c, w1s, P_1, FMT)
    if ovf1.any() or nan1.any():
        raise SystemExit("model3_vectors: layer one saturated, pick smaller weights")
    bias1 = bias_of(N1, np.abs(acc1).max(), 1)
    y1 = np.maximum(acc1 + bias1, 0)                       # bias, then ReLU, which is the order in `out_path`

    # ------------------------------------------------------------------ the encoder, exactly as `enc_block` does it
    # Sixteen integers become ONE block: a scale code from the maximum magnitude, then sixteen payload codes against it.
    # The encoder's point is the LAYER'S point, because what it reads is that layer's accumulator.
    e1, es1, _ = F.encode_blocks(y1, P_1, "nearest", FMT)
    e1 = e1.reshape(IMAGES, K2)
    es1 = es1.reshape(IMAGES, 1)

    # ------------------------------------------------------------------ layer two
    w2c, w2s, _ = F.encode_blocks_t(W2, P_W2, "nearest", FMT)
    P_2 = F.gemm_point(es1, w2s, FMT)
    acc2, ovf2, nan2 = block_gemm.block_gemm(e1, es1, w2c, w2s, P_2, FMT)
    if ovf2.any() or nan2.any():
        raise SystemExit("model3_vectors: layer two saturated")
    bias2 = bias_of(N2, np.abs(acc2).max(), 2)
    y2 = acc2 + bias2                                      # no ReLU on the last layer: these are the logits

    # ------------------------------------------------------------------ the store, in the tile memory's own order
    lines, addr = [], 0
    for m in range(IMAGES):
        for kb in range(K1 // 16):
            lines.append(f"{addr} {as1[m, kb]:d} " + " ".join(str(int(c)) for c in ac1[m, kb * 16:(kb + 1) * 16]))
            addr += 1
    assert addr == WC1_BASE
    for kb in range(K1 // 16):
        for n in range(N1):
            lines.append(f"{addr} {w1s[kb, n]:d} " + " ".join(str(int(c)) for c in w1c[kb * 16:(kb + 1) * 16, n]))
            addr += 1
    assert addr == ENC1_BASE, f"W1 ends at {addr}, expected {ENC1_BASE}"
    # BLOCK 833 BELONGS TO THE ENCODER. It holds one payload block and one scale, and the encoder writes it at run time,
    # so the store file must SKIP it. The first version continued straight on and put layer two's first weight column
    # at 833, which the encoder then overwrote, and the descriptor pointed at 834, so every column of W2 was read one
    # block too high and the last column read a block that was never written. Measured: sixteen wrong logits, and the
    # fault was in this file, not in the hardware.
    addr = WC2_BASE
    for kb in range(K2 // 16):
        for n in range(N2):
            lines.append(f"{addr} {w2s[kb, n]:d} " + " ".join(str(int(c)) for c in w2c[kb * 16:(kb + 1) * 16, n]))
            addr += 1
    store_blocks = addr
    (OUT / f"{OUT_NAME}_store.txt").write_text("\n".join(lines) + "\n")

    # ------------------------------------------------------------------ the case file
    # ONE FIELD PER COLUMN AND NO PUNCTUATION, because `$fscanf` reads bare numbers on this flow.
    #   images
    #   kb n m ac wc enc bias stride pexp relu enc_en enc_up last      one line per layer
    #   word bias0 bias1 bias2 bias3                                   one line per bias word
    #   the expected logits, sixteen of them, one line
    out = [f"{IMAGES}"]
    # THE STRIDE FIELD IS ADDRESSES, FOUR ANSWERS TO AN ADDRESS, and the descriptor word below carries the same number. It
    # said one here and four in the word, and nothing read this line until the join bench started counting its own
    # expectations from it. Measured: the bench asked for one group where the design owed four.
    out.append(f"{K1//16} {N1} {IMAGES} {AC1_BASE} {WC1_BASE} {ENC1_BASE} {BIAS1_BASE} {N1//4} {P_1} 1 1 0 0")
    out.append(f"{K2//16} {N2} {IMAGES} {AC2_BASE} {WC2_BASE} 0 {BIAS2_BASE} {N2//4} {P_2} 0 0 0 1")
    # THE SAME TWO ENTRIES PACKED INTO THE THREE WORDS THE HARDWARE STORES. The bench writes exactly these, so a wrong
    # field position in `desc_t` fails here and not in a build.
    # THE STRIDE IS IN ADDRESSES, FOUR ANSWERS TO AN ADDRESS. It was written as one, and one address per image is what
    # the old word counting produced: the second image of a batch then overwrote the first, and the bench that should have
    # caught it asked for `stride * 4` addresses, which is four times too many and read padding past the answers.
    out.append(desc_words(K1 // 16, N1, IMAGES, AC1_BASE, WC1_BASE, ENC1_BASE, BIAS1_BASE, N1 // 4, P_1, 1, 1, 0, 0))
    out.append(desc_words(K2 // 16, N2, IMAGES, AC2_BASE, WC2_BASE, 0, BIAS2_BASE, N2 // 4, P_2, 0, 0, 0, 1))
    for w in range(N1 // 4):
        out.append(f"{BIAS1_BASE + w} " + " ".join(str(int(bias1[w * 4 + k])) for k in range(4)))
    for w in range(N2 // 4):
        out.append(f"{BIAS2_BASE + w} " + " ".join(str(int(bias2[w * 4 + k])) for k in range(4)))
    # LAYER ONE'S OWN ANSWER, which the read out sees first. The collector encodes the same values, so this line proves
    # the encoder was fed what the model says it was fed.
    out.append(" ".join(str(int(v)) for v in y1[0]))
    out.append(" ".join(str(int(v)) for v in y2[0]))
    # THE LAST LINE IS THE SIZE OF THE STORE, so the bench that loads the file can check what it loaded without a constant
    # that has to be kept in step with this file by hand.
    out.append(f"{store_blocks}")
    (OUT / f"{OUT_NAME}.txt").write_text("\n".join(out) + "\n")

    print(f"store blocks {store_blocks}, of which the encoder writes {N2 // 4} at {ENC1_BASE}, so the file holds {store_blocks - N2 // 4}")
    print(f"layer 1 accumulator range {acc1.min()} .. {acc1.max()}")
    print(f"layer 1 after bias and ReLU {y1.min()} .. {y1.max()}")
    print(f"the encoded block, scale code {int(es1[0,0])}, codes {[int(c) for c in e1[0]]}")
    print(f"layer 2 logits {[int(v) for v in y2[0]]}")
    print(f"encoder blocks {N2 // 16}, groups {N2 // 4}: layer one writes one block of sixteen answers, layer two writes {N2 // 16}")


def desc_words(kb, n, m, ac, wc, enc, bias, stride, pe, relu, enc_en, enc_up, last):
    """The three register words of one descriptor entry, in the bit order `desc_t` declares.

    THIS FUNCTION IS THE REGISTER MAP. If it disagrees with `fpg4_pkg.sv` the bench writes an entry the hardware reads
    differently, which is exactly the fault it is here to catch. The three reserved fields are written as zero.
    """
    w0 = ((last & 1) << 27) | ((enc_up & 1) << 26) | ((enc_en & 1) << 25) | ((relu & 1) << 24) \
        | ((m & 0xFF) << 16) | ((n & 0xFF) << 8) | (kb & 0xFF)
    w1 = ((pe & 0x1FF) << 22) | ((wc & 0x7FF) << 11) | (ac & 0x7FF)
    w2 = ((stride & 0x3FF) << 22) | ((bias & 0x7FF) << 11) | (enc & 0x7FF)
    return f"{w0:08x} {w1:08x} {w2:08x}"


def k_step(k, n):
    """A small column dependent ripple, so two columns of W1 are never equal even where the power of two repeats."""
    return ((np.arange(k, dtype=np.int64) * (n + 3)) % 11) * 7


if __name__ == "__main__":
    main()
