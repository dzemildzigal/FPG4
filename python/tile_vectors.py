"""
tile_vectors.py: the vectors for the tile memory and the bridge that fills it.

Run from python/:  uv run python tile_vectors.py
Output:            ../rtl/tb/vec_tile_mem.txt and ../rtl/tb/vec_dma.txt

vec_tile_mem.txt, one line per block:   addr scale payload0 ... payload15
vec_dma.txt, one line per block:        scale payload0 ... payload15

EVERY NUMBER IS WRITTEN IN DECIMAL. My first version wrote the payloads as hex digits and the bench read them with
`%d`, which parses the digit `c` as nothing: the scan failed on the second field of every line, the bench read zero
blocks, and it reported PASS on nothing at all. A file and a reader must agree on the base as well as the order.

The reference is Python's own integers and the packing rule written out: code i sits at bits 4i+3 down to 4i and
the scale in the top byte. Where the two disagree one of them is wrong and the gate says which line.
"""
import pathlib
import random

OUT = pathlib.Path(__file__).resolve().parent.parent / "rtl" / "tb"
SEED = 20261129
BLOCK = 16
DEPTH = 64


def main():
    rng = random.Random(SEED)
    blocks = [(rng.randrange(DEPTH), rng.randrange(256), [rng.randrange(16) for _ in range(BLOCK)])
              for _ in range(DEPTH)]
    # One block per address, so the read back is unambiguous.
    seen, uniq = set(), []
    for a, s, p in blocks:
        if a in seen:
            continue
        seen.add(a)
        uniq.append((a, s, p))
    # THE EDGE BLOCKS GO IN FIRST AND THE RANDOM ONES AVOID THEIR ADDRESSES. Prepending them without that check
    # let a random block land on address zero after the all zero block, so the read of address zero answered with
    # the other block and the gate reported six failures that were the file's fault and not the memory's.
    edge = [[0, 0, [0] * BLOCK], [63, 255, [15] * BLOCK], [7, 1, [8] * BLOCK]]
    taken = {a for a, _, _ in edge}
    uniq = [(a, s, p) for a, s, p in uniq if a not in taken]
    taken |= {a for a, _, _ in uniq}
    lines = []
    for a, s, p in edge + uniq:
        lines.append(f"{a} {s:02d} " + " ".join(f"{c:d}" for c in p))
    (OUT / "vec_tile_mem.txt").write_text("\n".join(lines) + "\n")
    print(f"vec_tile_mem.txt  {len(lines)} blocks")

    # The bridge gets its own blocks, in order, with an address that starts at a base of three.
    words = [(rng.randrange(256), [rng.randrange(16) for _ in range(BLOCK)]) for _ in range(80)]
    lines = [f"{s:02d} " + " ".join(f"{c:d}" for c in p) for s, p in words]
    (OUT / "vec_dma.txt").write_text("\n".join(lines) + "\n")
    print(f"vec_dma.txt       {len(words)} words")


if __name__ == "__main__":
    main()
