"""Vectors for the 16-class softmax row with a valid-class mask."""
import pathlib
import numpy as np
import fixp_softmax as fs

OUT = pathlib.Path(__file__).resolve().parent.parent / "rtl" / "tb"
Q = fs.Q
ZW = 48
ZMIN, ZMAX = -(1 << (ZW - 1)), (1 << (ZW - 1)) - 1


def mk_mask(n_valid):
    return [(1 << n_valid) - 1] * 1 if False else [1 if i < n_valid else 0 for i in range(16)]


def rows():
    rng = np.random.default_rng(20261220)
    out = []
    # all valid
    z = rng.integers(-(8 << 16), (8 << 16), size=16, dtype=np.int64)
    out.append(("all16", z, 3, 16, 16, [1] * 16))
    # ten valid, padded logits large positive
    z = rng.integers(-(4 << 16), (4 << 16), size=16, dtype=np.int64)
    z[10:] = 1000 << 16
    out.append(("mask10_pos", z, 7, 16, 16, mk_mask(10)))
    # ten valid, padded logits large negative
    z = rng.integers(-(4 << 16), (4 << 16), size=16, dtype=np.int64)
    z[10:] = -(1000 << 16)
    out.append(("mask10_neg", z, 0, 16, 16, mk_mask(10)))
    # ten valid, padded random mixed
    z = rng.integers(-(10 << 16), (10 << 16), size=16, dtype=np.int64)
    z[10:] = rng.integers(-(40 << 16), (40 << 16), size=6, dtype=np.int64)
    out.append(("mask10_mix", z, 9, 16, 8, mk_mask(10)))
    # arbitrary interleaved mask 0xA5A5 (bits 0,2,5,7,8,10,13,15), target 2
    mask = [(0xA5A5 >> i) & 1 for i in range(16)]
    z = rng.integers(-(6 << 16), (6 << 16), size=16, dtype=np.int64)
    out.append(("mask_a5a5", z, 2, 16, 16, mask))
    # only first four valid, batch 1
    z = rng.integers(-(3 << 16), (3 << 16), size=16, dtype=np.int64)
    z[4:] = 500 << 16
    out.append(("mask4", z, 1, 16, 1, mk_mask(4)))
    # all valid except class 15, class 15 has the largest logit
    mask = [1] * 16
    mask[15] = 0
    z = rng.integers(-(5 << 16), (5 << 16), size=16, dtype=np.int64)
    z[15] = 20 << 16
    out.append(("mask_no15", z, 0, 16, 16, mask))
    # tiny true class inside valid mask
    z = np.zeros(16, dtype=np.int64)
    z[9] = -(40 << 16)
    out.append(("mask10_tiny", z, 9, 16, 16, mk_mask(10)))
    # batch 256
    z = rng.integers(-(4 << 16), (4 << 16), size=16, dtype=np.int64)
    z[10:] = -(500 << 16)
    out.append(("mask10_b256", z, 4, 16, 256, mk_mask(10)))
    # frac 0
    z = np.zeros(16, dtype=np.int64)
    z[:10] = [4 << 16, 2 << 16, 0, -(1 << 16), 3 << 16, 0, 0, 0, 0, 0]
    z[10:] = 100 << 16
    out.append(("mask10_frac0", z, 0, 0, 16, mk_mask(10)))
    return out


def main():
    lines = ["// vec_softmax_mask.txt: 16-class masked softmax row from fixp_softmax.softmax_ce_int",
             "// fields: n target frac batch valid_hex, logits, p, dz, dead tiny loss"]
    total = 0
    for name, z, target, frac, batch, mask in rows():
        z = np.asarray(z, dtype=np.int64)
        assert len(z) == 16
        assert all(ZMIN <= int(v) <= ZMAX for v in z)
        assert mask[target] == 1
        vm = int(sum((1 << i) for i, b in enumerate(mask) if b))
        p, dz, loss, stats = fs.softmax_ce_int(z.reshape(1, 16), np.array([target]),
                                               batch=batch, frac=frac, valid=list(mask))
        p = p.reshape(16); dz = dz.reshape(16)
        for i in range(16):
            if not mask[i]:
                assert int(p[i]) == 0 and int(dz[i]) == 0, (name, i, p[i], dz[i])
        lines.append("%d %d %d %d %04x" % (16, target, frac, batch, vm))
        lines.append(" ".join("%012x" % (int(v) & ((1 << ZW) - 1)) for v in z))
        lines.append(" ".join("%08x" % int(v) for v in p))
        lines.append(" ".join("%08x" % (int(v) & 0xFFFFFFFF) for v in dz))
        lines.append("%d %d %08x" % (int(stats["dead"]), int(stats["tiny_true"]), int(loss) & 0xFFFFFFFF))
        total += 1
    (OUT / "vec_softmax_mask.txt").write_text("\n".join(lines) + "\n")
    print("vec_softmax_mask.txt: %d rows" % total)


if __name__ == "__main__":
    main()
