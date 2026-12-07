"""
model3_full.py: the three layer model over the WHOLE MNIST test set, as the reference the board is measured against.

Run from python/:  uv run python model3_full.py
Writes ../board/act10k.bin, want10k.txt, labels10k.txt

WHY THIS FILE EXISTS. `model3_board.py` proves the chain on one hundred and twenty eight images, which is enough to catch
a wiring fault and not enough to claim an accuracy. The number the checkpoint stands on is 96.96 per cent over ten
thousand test images, and this file computes what that number is for THIS integer path and writes the two files the
board needs to be compared against it.

THE ACTIVATION FILE IS 8.3 MB AND THAT IS WHY THE BOARD RUNS IN BATCHES. The image count register is eight bits, so one
run holds at most two hundred and fifty five images. The batches are a bus limit, not a model limit: the store, the
descriptors and the bias are written once and every batch reuses them.

THE LOGITS ARE WRITTEN AT TWELVE COLUMNS, of which ten are real. The last layer pads to twelve so the lane array can
read four outputs at a time, and the two padding columns must answer exactly zero on the board; comparing all twelve
keeps that observable instead of silent.
"""
import pathlib

import numpy as np

import block_gemm
import fixp_train as F
import mnist
import model3_board as M3

FMT = F.FMT
HERE = pathlib.Path(__file__).resolve().parent
BRD = HERE.parent / "board"


def chain(wc, ws, bb, pp, n):
    """The integer forward pass over the first `n` test images, exactly as `model3_board.reference` does it."""
    X, y = mnist.get_x_y_test(mnist.DATA)
    X = np.asarray(X)[:n]
    labels = np.asarray(y)[:n].astype(np.int64)
    a = F.input_int(X)
    if F.input_point(FMT) != pp[0]:
        raise SystemExit("the input point and layer zero's point differ, so a requantisation is missing")

    a0c, a0s, _ = F.encode_blocks(a, pp[0], "nearest", FMT)
    acc, ovf, nan = block_gemm.block_gemm(a0c, a0s, wc[0], ws[0], pp[0], FMT)
    if ovf.any() or nan.any():
        raise SystemExit("layer zero saturated on the full test set")
    y0 = np.maximum(acc + bb[0][None, :], 0)

    e0c, e0s, _ = F.encode_blocks(y0, pp[0], "nearest", FMT)
    acc, ovf, nan = block_gemm.block_gemm(e0c, e0s, wc[1], ws[1], pp[1], FMT)
    if ovf.any() or nan.any():
        raise SystemExit("layer one saturated on the full test set")
    y1 = np.maximum(acc + bb[1][None, :], 0)

    e1c, e1s, _ = F.encode_blocks(y1, pp[1], "nearest", FMT)
    acc, ovf, nan = block_gemm.block_gemm(e1c, e1s, wc[2], ws[2], pp[2], FMT)
    if ovf.any() or nan.any():
        raise SystemExit("layer two saturated on the full test set")
    logits = acc + bb[2][None, :]
    if np.abs(logits).max() >= 2 ** 31:
        raise SystemExit("the logits reach %d, which does not fit the thirty two bit read out" % np.abs(logits).max())
    return logits, labels, a0c, a0s


def act_bytes(a0c, a0s, n):
    raw = bytearray()
    for m in range(n):
        for kb in range(M3.RING_BLK):
            raw += bytes(int(c) & 0xFF for c in a0c[m, kb * 16:(kb + 1) * 16])
            raw += bytes([int(a0s[m, kb]) & 0xFF])
    return bytes(raw)


def main():
    wc, ws, bb, pp = M3.load_store()
    n = 10000
    logits, labels, a0c, a0s = chain(wc, ws, bb, pp, n)
    pred = logits[:, :M3.N2].argmax(axis=1)
    hit = int((pred == labels).sum())
    print("FULL %d images, %d correct, %.2f percent" % (n, hit, 100.0 * hit / n))
    print("FULL the widest logit is %d" % int(np.abs(logits).max()))
    print("FULL the padding columns are all zero: %s" % bool((logits[:, M3.N2:] == 0).all()))

    brd_act = BRD / "act10k.bin"
    brd_act.write_bytes(act_bytes(a0c, a0s, n))
    (BRD / "want10k.txt").write_text("\n".join(" ".join(str(int(v)) for v in row) for row in logits) + "\n")
    (BRD / "labels10k.txt").write_text("\n".join(str(int(v)) for v in labels) + "\n")
    print("FULL wrote %s, %d bytes, %d images of %d blocks" % (brd_act.name, brd_act.stat().st_size, n, M3.RING_BLK))
    print("FULL wrote want10k.txt and labels10k.txt, %d rows of %d" % (logits.shape[0], logits.shape[1]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
