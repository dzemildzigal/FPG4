"""
model3_wide.py: the case file for a layer with FOUR encoder blocks, which is the shape the model runs on silicon.

Run from python/:  uv run python model3_wide.py
Writes ../rtl/tb/vec_wide_store.txt and ../rtl/tb/vec_wide.txt

WHY THIS FILE EXISTS. `model3_vectors.py` builds a two layer case whose layers have sixteen outputs each, so the collector
sees four groups and makes ONE block per layer. The model on silicon has a layer with sixty four outputs: sixteen groups,
FOUR blocks. Build 91 lost half of those four blocks and no bench in the tree could see it, because no bench ever asked the
collector for more than one block.

THE SHAPE. Sixteen, then sixty four, then sixteen:

    layer 0   784 inputs  -> 16 outputs   four groups, one encoder block
    layer 1    16 inputs  -> 64 outputs   sixteen groups, FOUR encoder blocks   <- the shape silicon runs
    layer 2    64 inputs  -> 16 outputs   reads those four blocks, four groups, no encoder

Sixty four is the smallest width that asks for four blocks. The middle layer is the one that is encoded, because the last
layer of a model never is: nothing reads its answers.

THE CHAIN IS THE SAME INTEGER CHAIN the rest of the project uses, and nothing here uses a float.
"""
import pathlib

import numpy as np

import block_gemm
import fixp_train as F

OUT = pathlib.Path(__file__).resolve().parent.parent / "rtl" / "tb"
FMT = F.FMT

# 784 = 49 blocks of sixteen, one MNIST image, the first layer of the real model.
K0, N0 = 784, 16
K1, N1 = 16, 64
K2, N2 = 64, 16
IMAGES = 1

# THE POINTS. Layer 0 is the pair `model3_vectors.py` already uses, so this case shares its first layer with that one. The
# deeper points are computed from the scales below, never guessed.
P_ACT = 44
P_W0 = 40
P_W1 = 40
P_W2 = 40

# THE STORE LAYOUT. Every region is large enough for its own span, so no weight block sits under a live accumulator write.
# The one overlap left is layer zero's accumulator base at nought, which also holds the image; the image is read and the
# answer is written into the same blocks, which is what the proven two layer case does.
AC0_BASE = 0
WC0_BASE = K0 // 16                             # 49, after the image's own blocks
ENC0_BASE = WC0_BASE + (K0 // 16) * N0           # 833
AC1_BASE = ENC0_BASE                             # layer one reads what layer nought wrote
WC1_BASE = AC1_BASE + N1 // 4                    # 849, after the sixteen accumulator addresses
ENC1_BASE = WC1_BASE + (K1 // 16) * N1           # 913, four blocks
AC2_BASE = ENC1_BASE                             # layer two reads what layer one wrote
WC2_BASE = AC2_BASE + N2 // 4                    # 917, after the four accumulator addresses
ENC2_BASE = WC2_BASE + (K2 // 16) * N2           # 981, and nothing writes there: the last layer has no encoder, so the
                                                 # store ends where the weights do.
STORE_BLOCKS = ENC2_BASE

BIAS_BASE = [0, 4, 20]                           # layer 0 four words, layer 1 sixteen, layer 2 four
MULT = [10, 12, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 70, 80, 90, 100]


def k_step(k, n):
    """A small column dependent ripple, so two columns are never equal even where the power of two repeats."""
    return ((np.arange(k, dtype=np.int64) * (n + 3)) % 11) * 7


def bias_of(n_out, accmax, step):
    """A signed bias about two per cent of the accumulator, so it is visible in every answer and cannot carry one."""
    unit = max(1, int(accmax) // 200)
    return np.array([(1 if n % 2 == 0 else -1) * ((step * n + 1) * unit) for n in range(n_out)], dtype=np.int64)


def desc_words(kb, n, m, ac, wc, enc, bias, stride, pe, relu, enc_en, enc_up, last):
    """The three register words of one descriptor entry, in the bit order `fpg4_pkg.sv` declares."""
    w0 = ((last & 1) << 27) | ((enc_up & 1) << 26) | ((enc_en & 1) << 25) | ((relu & 1) << 24) \
        | ((m & 0xFF) << 16) | ((n & 0xFF) << 8) | (kb & 0xFF)
    w1 = ((pe & 0x1FF) << 22) | ((wc & 0x7FF) << 11) | (ac & 0x7FF)
    w2 = ((stride & 0x3FF) << 22) | ((bias & 0x7FF) << 11) | (enc & 0x7FF)
    return f"{w0:08x} {w1:08x} {w2:08x}"


def main():
    # ------------------------------------------------------------------ layer zero's input, on a pattern
    idx = np.arange(K0, dtype=np.int64)
    A = (3000 + 250 * ((idx * 7) % 24)).reshape(IMAGES, K0)

    # SIXTEEN COLUMNS OF W0, sixteen different multipliers, all inside a ten to one span so the block scale carries them.
    W0 = np.zeros((K0, N0), dtype=np.int64)
    for n in range(N0):
        W0[:, n] = np.int64(MULT[n]) * np.int64(1000) + k_step(K0, n)

    # SIXTY FOUR COLUMNS OF W1, a different pattern, so a weight block read from the wrong address is visible.
    # THE MAGNITUDE OF THESE WEIGHTS IS NOT FREE. The encoder writes its block at the LAYER'S point, and a block whose
    # values sit far below that point floors its scale code at zero, which reads back as an all zero block: with weights
    # up to six hundred and forty the four blocks came out with scale code nought and payloads one to six, and the third
    # layer would have multiplied a real answer by nothing. At forty thousand the codes come out THIRTY FOUR to THIRTY
    # SIX, and the payloads span two to seven, which is a block the format really carries.
    W1 = np.zeros((K1, N1), dtype=np.int64)
    for k in range(K1):
        for n in range(N1):
            W1[k, n] = 1 + ((3 * n + 5 * k) % 17) * 40000

    # SIXTEEN COLUMNS OF W2, a third pattern.
    W2 = np.zeros((K2, N2), dtype=np.int64)
    for k in range(K2):
        for n in range(N2):
            W2[k, n] = 2 + ((7 * n + 11 * k) % 13) * 30

    # ------------------------------------------------------------------ layer zero
    a0, as0, _ = F.encode_blocks(A, P_ACT, "nearest", FMT)
    w0c, w0s, _ = F.encode_blocks_t(W0, P_W0, "nearest", FMT)
    P0 = F.gemm_point(as0, w0s, FMT)
    acc0, ovf0, nan0 = block_gemm.block_gemm(a0, as0, w0c, w0s, P0, FMT)
    if ovf0.any() or nan0.any():
        raise SystemExit("model3_wide: layer zero saturated, pick smaller weights")
    bias0 = bias_of(N0, np.abs(acc0).max(), 1)
    y0 = np.maximum(acc0 + bias0, 0)
    # THE ENCODER'S BLOCK, exactly as `enc_block` makes it: a scale from the maximum magnitude, then payload codes.
    e0, es0, _ = F.encode_blocks(y0, P0, "nearest", FMT)

    # ------------------------------------------------------------------ layer one, sixty four answers
    e0b = e0.reshape(IMAGES, K1)
    es0b = es0.reshape(IMAGES, 1)
    w1c, w1s, _ = F.encode_blocks_t(W1, P_W1, "nearest", FMT)
    P1 = F.gemm_point(es0b, w1s, FMT)
    acc1, ovf1, nan1 = block_gemm.block_gemm(e0b, es0b, w1c, w1s, P1, FMT)
    if ovf1.any() or nan1.any():
        raise SystemExit("model3_wide: layer one saturated")
    bias1 = bias_of(N1, np.abs(acc1).max(), 2)
    y1 = np.maximum(acc1 + bias1, 0)
    e1, es1, _ = F.encode_blocks(y1, P1, "nearest", FMT)

    assert e1.shape[1] == N1, f"layer one should give {N1} codes, it gave {e1.shape}"

    # ------------------------------------------------------------------ layer two, sixteen logits
    e1b = e1.reshape(IMAGES, K2)
    es1b = es1.reshape(IMAGES, K2 // 16)
    w2c, w2s, _ = F.encode_blocks_t(W2, P_W2, "nearest", FMT)
    P2 = F.gemm_point(es1b, w2s, FMT)
    acc2, ovf2, nan2 = block_gemm.block_gemm(e1b, es1b, w2c, w2s, P2, FMT)
    if ovf2.any() or nan2.any():
        raise SystemExit("model3_wide: layer two saturated")
    bias2 = bias_of(N2, np.abs(acc2).max(), 3)
    y2 = acc2 + bias2                                   # no ReLU on the last layer

    # ------------------------------------------------------------------ the store, in the tile memory's own order
    lines, addr = [], 0
    for m in range(IMAGES):
        for kb in range(K0 // 16):
            lines.append(f"{addr} {as0[m, kb]:d} " + " ".join(str(int(c)) for c in a0[m, kb * 16:(kb + 1) * 16]))
            addr += 1
    assert addr == WC0_BASE, f"the image ends at {addr}, expected {WC0_BASE}"
    for kb in range(K0 // 16):
        for n in range(N0):
            lines.append(f"{addr} {w0s[kb, n]:d} " + " ".join(str(int(c)) for c in w0c[kb * 16:(kb + 1) * 16, n]))
            addr += 1
    assert addr == ENC0_BASE, f"W0 ends at {addr}, expected {ENC0_BASE}"
    # THE ENCODER'S BLOCK IS NOT IN THE FILE. Layer nought writes it, and layer one's accumulator writes land in the same
    # sixteen addresses, so the file skips them and the bench fills the gap with empty blocks, exactly as a real download
    # leaves them.
    addr = WC1_BASE
    for kb in range(K1 // 16):
        for n in range(N1):
            lines.append(f"{addr} {w1s[kb, n]:d} " + " ".join(str(int(c)) for c in w1c[kb * 16:(kb + 1) * 16, n]))
            addr += 1
    assert addr == ENC1_BASE, f"W1 ends at {addr}, expected {ENC1_BASE}"
    addr = WC2_BASE
    for kb in range(K2 // 16):
        for n in range(N2):
            lines.append(f"{addr} {w2s[kb, n]:d} " + " ".join(str(int(c)) for c in w2c[kb * 16:(kb + 1) * 16, n]))
            addr += 1
    assert addr == ENC2_BASE, f"W2 ends at {addr}, expected {ENC2_BASE}"
    (OUT / "vec_wide_store.txt").write_text("\n".join(lines) + "\n")

    # ------------------------------------------------------------------ the case file
    #   images
    #   kb n m ac wc enc bias stride pexp relu enc_en enc_up last      one line per layer
    #   word bias0 bias1 bias2 bias3                                   one line per bias word
    #   every layer's own answer, in layer order, one line each
    #   the size of the store in blocks
    out = [f"{IMAGES}"]
    out.append(f"{K0//16} {N0} {IMAGES} {AC0_BASE} {WC0_BASE} {ENC0_BASE} {BIAS_BASE[0]} {N0//4} {P0} 1 1 0 0")
    out.append(f"{K1//16} {N1} {IMAGES} {AC1_BASE} {WC1_BASE} {ENC1_BASE} {BIAS_BASE[1]} {N1//4} {P1} 1 1 0 0")
    out.append(f"{K2//16} {N2} {IMAGES} {AC2_BASE} {WC2_BASE} {ENC2_BASE} {BIAS_BASE[2]} {N2//4} {P2} 0 0 0 1")
    out.append(desc_words(K0 // 16, N0, IMAGES, AC0_BASE, WC0_BASE, ENC0_BASE, BIAS_BASE[0], N0 // 4, P0, 1, 1, 0, 0))
    out.append(desc_words(K1 // 16, N1, IMAGES, AC1_BASE, WC1_BASE, ENC1_BASE, BIAS_BASE[1], N1 // 4, P1, 1, 1, 0, 0))
    out.append(desc_words(K2 // 16, N2, IMAGES, AC2_BASE, WC2_BASE, ENC2_BASE, BIAS_BASE[2], N2 // 4, P2, 0, 0, 0, 1))
    for w in range(N0 // 4):
        out.append(f"{BIAS_BASE[0] + w} " + " ".join(str(int(bias0[w * 4 + k])) for k in range(4)))
    for w in range(N1 // 4):
        out.append(f"{BIAS_BASE[1] + w} " + " ".join(str(int(bias1[w * 4 + k])) for k in range(4)))
    for w in range(N2 // 4):
        out.append(f"{BIAS_BASE[2] + w} " + " ".join(str(int(bias2[w * 4 + k])) for k in range(4)))
    out.append(" ".join(str(int(v)) for v in y0[0]))
    out.append(" ".join(str(int(v)) for v in y1[0]))
    out.append(" ".join(str(int(v)) for v in y2[0]))
    out.append(f"{STORE_BLOCKS}")
    (OUT / "vec_wide.txt").write_text("\n".join(out) + "\n")

    print(f"store blocks {STORE_BLOCKS}, of which the encoder writes {N0 // 16 + N1 // 16} at {ENC0_BASE} and {ENC1_BASE}")
    print(f"layer 0 after bias and ReLU {y0.min()} .. {y0.max()}")
    print(f"layer 1 after bias and ReLU {y1.min()} .. {y1.max()}")
    print(f"layer 2 logits {[int(v) for v in y2[0]]}")
    print(f"encoder groups {N0//4} + {N1//4} = {N0//4 + N1//4}, blocks {N0//16} + {N1//16} = {N0//16 + N1//16}")


if __name__ == "__main__":
    main()
