"""
bench_images.py: the store and the activations for the throughput measurement.

Run from python/:  uv run python bench_images.py

WHAT THIS MEASURES. One image through the FIRST LAYER of the narrow model, at its real shape: 784 inputs, 16 outputs.
That is 49 activation blocks and 784 weight blocks, 833 of the engine's 1024, which is the geometry the engine was sized
for. The layer is run once per image, so the measured number is images per second through the engine at that shape.

Files written to out/:
    bench_store.txt   the weight blocks and the first image's activation blocks, 833 lines, in the load order
    bench_act.bin     one record per image: 49 blocks of 17 bytes, payloads first and then the scale
    bench_want.txt    the expected sixteen outputs of every image, from the same model the lane was gated against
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
KB = K // 16                      # 49 activation blocks, and 49 times 16 weight blocks


def encode_image(img):
    """One image row as the engine's activation blocks and their scales, shaped (blocks, sixteen) and (blocks,)."""
    ac, asc, _ = F.encode_blocks(img[None, :], P_ACT, "nearest", FMT)
    return ac[0].reshape(KB, 16), asc[0]


def main():
    rng = np.random.default_rng(20261201)
    # Positive weights and positive activations, so the reduction cannot cancel: a wrong block cannot hide behind a
    # small sum. The magnitudes are chosen against the model's own overflow flags, not by guesswork.
    W = rng.integers(1, 2200, size=(K, N), dtype=np.int64)
    wc, ws, _ = F.encode_blocks_t(W, P_W, "nearest", FMT)

    lines = []
    addr = 0
    # the activation area comes first, and it is overwritten with every image
    for kb in range(KB):
        lines.append(None)                # filled in below, once the first image exists
        addr += 1
    wc_base = addr
    for kb in range(KB):
        for n in range(N):
            lines.append(f"{addr} {ws[kb, n]:d} " + " ".join(str(int(c)) for c in wc[kb * 16:(kb + 1) * 16, n]))
            addr += 1

    acts, wants = [], []
    for i in range(IMAGES):
        A = rng.integers(1, 2200, size=(M, K), dtype=np.int64)
        ac, asc = encode_image(A[0])
        blob = bytearray()
        for kb in range(KB):
            blob += bytes(int(c) for c in ac[kb])
            blob.append(int(asc[kb]))
        acts.append(bytes(blob))
        if i == 0:
            for kb in range(KB):
                lines[kb] = (f"{kb} {asc[kb]:d} "
                             + " ".join(str(int(c)) for c in ac[kb]))
        acc, ovf, nan = block_gemm.block_gemm(ac.reshape(1, K), asc.reshape(1, KB), wc, ws, P_W, FMT)
        if ovf.any() or nan.any():
            raise SystemExit("bench_images: image %d saturated, lower the magnitudes" % i)
        wants.append(acc[0])
        # THE SAME IMAGE AT A POINT ONE LOWER. Lowering the point by one shifts every term LEFT by one, so the answer
        # must double exactly. A doubling is unambiguous: a point that never reaches the lanes cannot produce it, and a
        # rounding fault cannot fake it. One point higher was tried first and every term fell under the shift, which
        # makes the comparison mostly zeros and therefore weak.
        if i == 0:
            acc39 = block_gemm.block_gemm(ac.reshape(1, K), asc.reshape(1, KB), wc, ws, P_W - 1, FMT)[0][0]
            (OUT / "bench_want39.txt").write_text(" ".join(str(int(v)) for v in acc39) + "\n")
            print(f"expected at point {P_W - 1}  {[int(v) for v in acc39]}")

    (OUT / "bench_store.txt").write_text("\n".join(lines) + "\n")
    (OUT / "bench_act.bin").write_bytes(b"".join(acts))
    (OUT / "bench_want.txt").write_text("\n".join(" ".join(str(int(v)) for v in w) for w in wants) + "\n")

    acc0 = wants[0]
    print(f"store blocks {addr} of 1024, weight base {wc_base}")
    print(f"images {IMAGES}, activation bytes per image {len(acts[0])}, store bytes {addr * 17}")
    print(f"expected first image  {[int(v) for v in acc0]}")
    print(f"expected accumulators range {int(np.min(wants))} .. {int(np.max(wants))}")


if __name__ == "__main__":
    main()
