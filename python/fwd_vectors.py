"""
fwd_vectors.py: the vectors for the whole forward engine.

Run from python/:  uv run python fwd_vectors.py      (writes ../rtl/tb/vec_fwd.txt and vec_fwd_store.txt)

A tiny layer: M rows of activation, K deep, N outputs, with K a multiple of sixteen and N a multiple of four. The
expected answer comes from block_gemm, the same module the lane was gated against, so the engine and the Python
model are compared on the same integers and not on two roundings of the same floats.

File 1, the store, one line per block in the tile memory's own order:
    address scale payload0 .. payload15
File 2, the case, one line each:
    M K N kb_count ac_base wc_base p_exp   the shape, the two area bases and the layer point the lane is built at
    line per bias element: the bias at accumulator width
    line per expected output element: m n value
"""
import pathlib

import numpy as np

import block_gemm
import fixp_train as F

OUT = pathlib.Path(__file__).resolve().parent.parent / "rtl" / "tb"
FMT = F.FMT
M, K, N = 3, 32, 8
P_ACT, P_W = 44, 40


def main():
    rng = np.random.default_rng(20261130)
    # Activations and weights as integers at their own points. Small values so nothing saturates.
    A = rng.integers(-4000, 4000, size=(M, K), dtype=np.int64)
    W = rng.integers(-3000, 3000, size=(K, N), dtype=np.int64)
    ac, asc, _ = F.encode_blocks(A, P_ACT, "nearest", FMT)          # (M, K/16, 16), (M, K/16)
    kb_count = K // 16
    # THE WEIGHTS ARE ENCODED ALONG THE REDUCTION AXIS, which is the sample axis of the transposed matrix, so the
    # same helper the training loop uses gives the store's own layout: (K/16, 16, N) codes and (K/16, N) scales.
    wc, ws, _ = F.encode_blocks_t(W, P_W, "nearest", FMT)
    acc, ovf, nan = block_gemm.block_gemm(ac, asc, wc, ws, P_W, FMT)
    if ovf.any() or nan.any():
        raise SystemExit("fwd_vectors: the tiny case saturated, pick smaller values")
    bias = rng.integers(-5000, 5000, size=(N,), dtype=np.int64)

    # The tile memory's layout, and the one the sequencer walks: activations first, then weights block major.
    lines, addr = [], 0
    ac_base = 0
    for m in range(M):
        for kb in range(kb_count):
            lines.append(f"{addr} {asc[m, kb]:d} " + " ".join(str(int(c)) for c in ac[m, kb * 16:(kb + 1) * 16]))
            addr += 1
    wc_base = addr
    for kb in range(kb_count):
        for n in range(N):
            lines.append(f"{addr} {ws[kb, n]:d} " + " ".join(str(int(c)) for c in wc[kb * 16:(kb + 1) * 16, n]))
            addr += 1
    (OUT / "vec_fwd_store.txt").write_text("\n".join(lines) + "\n")

    # THE BIAS IS STORED ROW MAJOR, ONE LINE PER ROW AND COLUMN GROUP, AND IT REPEATS. The engine reads the bias
    # at the same word address as the accumulator, because one address drives both memories. A bias of one word per
    # column group therefore answers only the first row: the words of row one and row two read uninitialised memory
    # and the bench compared against `x`. Repeating the bias for every row costs M times N over 4 words, which for
    # this part is a few hundred words, and it makes one address correct for both.
    out = [f"{M} {K} {N} {kb_count} {ac_base} {wc_base} {P_W}"]
    for _m in range(M):
        for n0 in range(0, N, 4):
            out.append(" ".join(str(int(bias[n])) for n in range(n0, n0 + 4)))
    for m in range(M):
        for n in range(N):
            out.append(f"{m} {n} {int(acc[m, n] + bias[n])}")
    (OUT / "vec_fwd.txt").write_text("\n".join(out) + "\n")
    print(f"store blocks {addr}, expected elements {M*N}, bias groups {N//4}")
    print("expected first row", [int(acc[0, n] + bias[n]) for n in range(N)])


if __name__ == "__main__":
    main()
