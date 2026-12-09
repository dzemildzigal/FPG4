"""
small_blocks_vectors.py: the vectors for the four small encoder blocks.

Run from python/:  uv run python small_blocks_vectors.py
Output, all in ../rtl/tb/:
    vec_mag48.txt         v mag
    vec_norm_window.txt   x sft win sticky high
    vec_amax16.txt        sixteen values, then the largest magnitude
    vec_rng.txt           the seed, then five hundred states

THE REFERENCE IS PYTHON'S OWN BIG INTEGERS, not the RTL. `norm_window` is a shift and two OR trees, and the
Python here writes those three answers with a plain shift and a mask, so where the two disagree one of them is
wrong and the gate says which line.

`vec_norm_window.txt` covers every shift from 0 to 47 and from 1 to 60, both directions, and it puts values with
a single bit set at the extremes, because that is where a converging barrel loses a bit it should have kept.
"""
import pathlib
import random

import intmodel as im

OUT = pathlib.Path(__file__).resolve().parent.parent / "rtl" / "tb"
SEED = 20261129
ACC = im.ACC_W
MASK = (1 << ACC) - 1
WIN_W = 11
WIN_MASK = (1 << WIN_W) - 1


def signed(v):
    """The two's complement value of an ACC wide bit pattern."""
    return v - (1 << ACC) if v >> (ACC - 1) else v


def magnitude(v):
    """|v| as the hardware computes it: two's complement of the pattern when the sign bit is set."""
    return ((~v & MASK) + 1) & MASK if v >> (ACC - 1) else v


def norm_window(x, sft):
    """(win, sticky, high) exactly as rtl/norm_window.sv describes them."""
    if sft >= 0:
        win = (x >> sft) & WIN_MASK
        sticky = 1 if (x & ((1 << sft) - 1)) else 0
        high = 1 if (x >> (sft + WIN_W)) else 0
    else:
        dl = -sft
        sh = x << dl
        win = sh & WIN_MASK
        sticky = 0
        high = 1 if (sh >> WIN_W) else 0
    return win, sticky, high


def lfsr_step(q):
    """One step of the sixteen bit maximal sequence x^16 + x^14 + x^13 + x^11 + 1."""
    fb = ((q >> 15) ^ (q >> 13) ^ (q >> 12) ^ (q >> 10)) & 1
    return ((q << 1) | fb) & 0xFFFF


def write_mag48(rng):
    lines = ["// vec_mag48.txt: v mag, from python/small_blocks_vectors.py"]
    vals = [0, 1, MASK, 1 << 47, (1 << 47) - 1, 1 << 46, MASK >> 1]
    vals += [rng.getrandbits(ACC) for _ in range(200)]
    for v in vals:
        lines.append(f"{v:012x} {magnitude(v):012x}")
    (OUT / "vec_mag48.txt").write_text("\n".join(lines) + "\n")
    return len(vals)


def write_norm_window(rng):
    lines = ["// vec_norm_window.txt: x sft win sticky high, from python/small_blocks_vectors.py"]
    cases = []
    for sft in list(range(0, 48)) + [-d for d in range(1, 61)]:
        for _ in range(3):
            cases.append((rng.getrandbits(ACC), sft))
        cases.append((1 << rng.randrange(ACC), sft))            # a single bit, somewhere
        cases.append((1 << 47, sft))
        cases.append(((1 << 47) - 1, sft))
    for sft in (0, 1, 5, 10, 11, 12, 31, 32, 33, 42, 47):
        for x in (0, 1, WIN_MASK, WIN_MASK + 1, 1 << 10, 1 << 11):
            cases.append((x, sft))
    for _ in range(400):
        cases.append((rng.getrandbits(ACC), rng.randrange(-60, 48)))
    for x, sft in cases:
        win, sticky, high = norm_window(x, sft)
        lines.append(f"{x:012x} {sft} {win:03x} {sticky} {high}")
    (OUT / "vec_norm_window.txt").write_text("\n".join(lines) + "\n")
    return len(cases)


def write_amax16(rng):
    lines = ["// vec_amax16.txt: sixteen values then their largest magnitude, from small_blocks_vectors.py"]
    blocks = []
    for _ in range(200):
        blocks.append([rng.getrandbits(ACC) for _ in range(16)])
    blocks.append([0] * 16)
    blocks.append([(1 << 47)] * 16)
    blocks.append([1] + [0] * 15)
    blocks.append([0] * 15 + [1])
    blocks.append([(1 << 47) - 1] + [1] * 15)
    for blk in blocks:
        mags = [magnitude(v) for v in blk]
        lines.append(" ".join(f"{v:012x}" for v in blk) + f" {max(mags):012x}")
    (OUT / "vec_amax16.txt").write_text("\n".join(lines) + "\n")
    return len(blocks)


def write_rng(rng):
    """Two seed sections, because the seed is a parameter and the bench must prove it is honoured.

    THE SECOND SEED IS NOT A COPY OF THE FIRST ONE SHIFTED. It is a different non zero value, so if the module
    ignored its parameter both sections would still pass against the default. The bench instantiates one module per
    section with the seed from the file, and the sequences differ, so a hardcoded seed fails.
    """
    lines = ["// vec_rng.txt: seed, step and the state after each enable, from small_blocks_vectors.py",
             "// each section is a header line 'seed step count' then count states"]
    total = 0
    for seed, step, count in ((0xACE1, 1, 512), (0x1D7B, 1, 512), (0xACE1, 4, 512)):
        lines.append(f"{seed:04x} {step} {count}")
        q = seed
        for _ in range(count):
            for _ in range(step):
                q = lfsr_step(q)
            lines.append(f"{q:04x}")
        total += count
    (OUT / "vec_rng.txt").write_text("\n".join(lines) + "\n")
    return total


def main():
    rng = random.Random(SEED)
    a = write_mag48(rng)
    b = write_norm_window(rng)
    c = write_amax16(rng)
    d = write_rng(rng)
    print(f"vec_mag48.txt        {a} values")
    print(f"vec_norm_window.txt  {b} values")
    print(f"vec_amax16.txt       {c} blocks")
    print(f"vec_rng.txt          {d} states")


if __name__ == "__main__":
    main()
