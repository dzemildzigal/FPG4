"""
bench_stream.py: the files for the streaming measurement, one DMA transfer for all the images.

Run from python/:  uv run python bench_stream.py

WHAT IS DIFFERENT FROM bench_images.py. There the store held the weight blocks AND the first image's activation blocks,
so the activation area started at address zero, which leaves nowhere for a ring of windows above the weights. Here the
store holds the weight blocks only, at addresses 0 to 783, and the activation windows live above them from address 784.
Four windows of 49 blocks end at 979, inside the engine's 1024 blocks.

    stream_store.txt  784 weight blocks, payload codes first and then the scale code, in the load order
    stream_act.bin    128 images, each 49 blocks of 17 bytes, back to back, for ONE transfer
    stream_want.txt   128 lines of sixteen expected outputs, one line per image, at point 40

The expected line for image i is the model's answer for image i and no other, so a run that streams the wrong window
shows up as a mismatch and not as a pass.

The geometry is the first layer of the narrow model at its real shape: 784 inputs, 16 outputs, 49 activation blocks.
"""
import pathlib

import numpy as np

import block_gemm
import fixp_train as F

OUT = pathlib.Path(__file__).resolve().parent.parent / "out"
FMT = F.FMT
M, K, N = 1, 784, 16
IMAGES = 128
P_ACT, P_W = 44, 40
KB = K // 16                      # 49 activation blocks, and 784 weight blocks


def encode_image(img):
    """One image row as the engine's activation blocks and their scales, shaped (blocks, sixteen) and (blocks,)."""
    ac, asc, _ = F.encode_blocks(img[None, :], P_ACT, "nearest", FMT)
    return ac[0].reshape(KB, 16), asc[0]


def main():
    rng = np.random.default_rng(20261201)
    # HALF THE WEIGHTS ARE NEGATIVE, AND THAT IS A DELIBERATE CHANGE OF 2026-12-04.
    #
    # The first version drew strictly positive weights and activations, so that the reduction could not cancel and a
    # wrong block could not hide behind a small sum. That property cost the fixture its other job: every one of the two
    # thousand and forty eight answers came out positive, so the activation block could not be seen at all, and a
    # comparison with the activation on would have passed against a block that does nothing. Measured, the model's
    # answers ran from 25 to 44 with zero negatives.
    #
    # A mixed sign store gives both jobs at once. The answers stay large because the weights stay large, so a wrong
    # block still cannot hide, and several hundred answers are negative, so the activation is observable. The script
    # refuses to write the files unless the count of negative answers is high.
    # THE SIGN IS CHOSEN BY OUTPUT COLUMN AND NOT AT RANDOM, so the fixture always has both. A random sign per weight
    # gave two thousand and forty eight negative answers out of two thousand and forty eight, because every activation
    # is positive and the column sums happened to land on one side. A fixture that cannot show the activation keeping a
    # value cannot test the activation. Columns zero to seven are positive, columns eight to fifteen are negative, so
    # exactly half of every image's answers are negative by construction and ReLU must zero exactly those.
    W = rng.integers(1, 2200, size=(K, N), dtype=np.int64)
    W[:, N // 2:] = -W[:, N // 2:]
    wc, ws, _ = F.encode_blocks_t(W, P_W, "nearest", FMT)

    # THE WEIGHTS GO FIRST, so the ring has room above them. Address zero is weight block zero.
    lines = []
    addr = 0
    for kb in range(KB):
        for n in range(N):
            lines.append(f"{addr} {ws[kb, n]:d} " + " ".join(str(int(c)) for c in wc[kb * 16:(kb + 1) * 16, n]))
            addr += 1
    (OUT / "stream_store.txt").write_text("\n".join(lines) + "\n")

    acts, wants = [], []
    for i in range(IMAGES):
        A = rng.integers(1, 2200, size=(M, K), dtype=np.int64)
        ac, asc = encode_image(A[0])
        blob = bytearray()
        for kb in range(KB):
            blob += bytes(int(c) for c in ac[kb])
            blob.append(int(asc[kb]))
        acts.append(bytes(blob))
        acc, ovf, nan = block_gemm.block_gemm(ac.reshape(1, K), asc.reshape(1, KB), wc, ws, P_W, FMT)
        if ovf.any() or nan.any():
            raise SystemExit("bench_stream: image %d saturated, lower the magnitudes" % i)
        wants.append([int(v) for v in acc[0]])

    (OUT / "stream_act.bin").write_bytes(b"".join(acts))
    (OUT / "stream_want.txt").write_text("\n".join(" ".join(str(v) for v in w) for w in wants) + "\n")

    # A WEAK EXPECTATION IS A WEAK GATE. Every image's answer must differ from its neighbour's, or a run that streams
    # the wrong window would pass.
    same = sum(1 for i in range(1, IMAGES) if wants[i] == wants[i - 1])
    distinct = len({tuple(w) for w in wants})
    flat = [v for w in wants for v in w]
    neg = sum(1 for v in flat if v < 0)
    smallest = min(abs(v) for v in flat)
    print("ANSWERS %d elements, %d negative, smallest magnitude %d, largest %d"
          % (len(flat), neg, smallest, max(abs(v) for v in flat)))
    if neg < 400:
        raise SystemExit("bench_stream: only %d negative answers, the activation cannot be tested" % neg)
    if smallest < 16:
        raise SystemExit("bench_stream: an answer of %d is too small to separate a one code error" % smallest)
    print("STORE %d blocks, %d bytes" % (len(lines), len(lines) * 17))
    print("ACTS %d images, %d bytes, %d bytes per image" % (IMAGES, IMAGES * KB * 17, KB * 17))
    print("WANTS %d lines, %d distinct, %d equal to the line before" % (len(wants), distinct, same))
    if same:
        raise SystemExit("bench_stream: two neighbouring images have the same answer, the gate is weak")
    print("FIRST %s" % (wants[0],))
    print("LAST  %s" % (wants[-1],))


if __name__ == "__main__":
    main()
