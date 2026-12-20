#!/usr/bin/env python3
"""Fixture for stage2_core with the 784-64-64-16 three-layer shape and backward rotation, deterministic."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fixp_train as F
import fixp_softmax as S
import block_gemm as BG

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "rtl", "tb", "vec_stage2_3l_rot.txt")
N = 16
rng = np.random.default_rng(4321)
P_FWD = 40
N_FEAT = [784, 64, 64]
N_CLS = [64, 64, 16]
NG = [n // 16 for n in N_FEAT]
NCB = [n // 16 for n in N_CLS]
NKB = [n // 16 for n in N_FEAT]

A = [rng.integers(-8, 9, size=(N, N_FEAT[l]), dtype=np.int64) for l in range(3)]
W = [None, rng.integers(-8, 9, size=(N_FEAT[1], N_CLS[1]), dtype=np.int64),
     rng.integers(-8, 9, size=(N_FEAT[2], N_CLS[2]), dtype=np.int64)]

ac = []; asc = []
for l in range(3):
    c, s, _ = F.encode_blocks(A[l], P_FWD, "nearest")
    ac.append(c); asc.append(s)

wc = [None]; ws = [None]
for l in (1, 2):
    c, s, _ = F.encode_blocks_t(W[l], P_FWD, "nearest")
    wc.append(c); ws.append(s)

# masks stored with A1 (layer0 z) and A2 (layer1 z)
MASK1 = rng.integers(0, 2, size=(N, N_FEAT[1]), dtype=np.int64)
MASK2 = rng.integers(0, 2, size=(N, N_FEAT[2]), dtype=np.int64)
Z_TOP = rng.integers(-12000, 12000, size=(N, N_CLS[2]), dtype=np.int64)
Y = rng.integers(0, N_CLS[2], size=(N,), dtype=np.int64)

M, bias, off = F.fields_of(F.FMT)
caches = [
    {"ac": ac[0], "asc": asc[0], "P": P_FWD, "z": np.where(MASK1 > 0, 1, -1)},
    {"ac": ac[1], "asc": asc[1], "P": P_FWD, "z": np.where(MASK2 > 0, 1, -1)},
    {"ac": ac[2], "asc": asc[2], "P": off - 16, "z": Z_TOP},
]
store = [
    {"wc": np.zeros((N_FEAT[0], N_CLS[0]), dtype=np.uint8),
     "ws": np.zeros((N_FEAT[0] // 16, N_CLS[0]), dtype=np.uint8),
     "b": np.zeros(N_CLS[0], dtype=np.int64), "pb": 20},
    {"wc": wc[1], "ws": ws[1], "b": np.zeros(N_CLS[1], dtype=np.int64), "pb": 20},
    {"wc": wc[2], "ws": ws[2], "b": np.zeros(N_CLS[2], dtype=np.int64), "pb": 20},
]
grads, loss, stats = F.backward_fp4(caches, store, Y, None, rot=True, fmt=F.FMT)
# verify fit_bits shifts
for l in range(3):
    g = grads[l]
    if not np.array_equal(F.fit_bits(g["g"], g["pg"])[0], g["g"]):
        raise SystemExit("dW fit_bits shift nonzero at layer %d pg %d maxbits %d" % (l, g["pg"], F.bit_length(g["g"]).max()))
    if not np.array_equal(F.fit_bits(g["gb"], g["pgb"])[0], g["gb"]):
        raise SystemExit("gb fit_bits shift nonzero at layer %d" % l)
# top dz
last = caches[-1]
zq = F.shift_rn(last["z"], int(last["P"]) - off + 16)
p, dz, loss_q24, st = S.softmax_ce_int(zq, Y, frac=16)
pdz = off - S.Q
dz_fit, pdz_fit = F.fit_bits(dz, pdz)
assert pdz_fit == pdz
# check dz fit
if not np.array_equal(dz_fit, dz):
    raise SystemExit("top dz fit_bits shift nonzero")

# W forward record tuples for layers 2 then 1 (in hardware W load order)
def pack_tuples(wcodes, wscales):
    K, Nc = wcodes.shape
    kb_count = K // 16
    out_blocks = (Nc + 15) // 16
    records = []
    for bo in range(out_blocks):
        for kb in range(kb_count):
            rows = []
            for r in range(16):
                n = bo * 16 + r
                if n < Nc:
                    word = 0
                    for i in range(16):
                        word |= (int(wcodes[kb * 16 + i, n]) & 0xF) << (4 * i)
                    sc = int(wscales[kb, n]) & 0xFF
                else:
                    word = 0; sc = 0
                rows.append((word, sc))
            records.extend(rows)
    tuples = []
    for grp in range(0, len(records), 8):
        g = records[grp:grp + 8]
        pays = [w for w, _ in g]
        scw = 0
        for j, (_, sc) in enumerate(g):
            scw |= (sc & 0xFF) << (8 * j)
        beats = pays + [scw]
        for t in range(3):
            tuples.append((beats[t], beats[3 + t], beats[6 + t]))
    return tuples

tuples2 = pack_tuples(wc[2], ws[2])
tuples1 = pack_tuples(wc[1], ws[1])
all_tuples = tuples2 + tuples1
assert len(all_tuples) % 3 == 0

pw = [0, F.decode_point(ws[1], F.FMT), F.decode_point(ws[2], F.FMT)]
print("PW", pw, "pdz", pdz, "loss", loss_q24, "tuples", len(all_tuples), "nrec", [N_CLS[l]*NG[l] for l in range(3)])

lines = []
lines.append("%d %d %d %d %d" % (len(all_tuples), int(pdz), int(pw[1]), int(pw[2]), int(loss_q24)))
# forward encoded A records, image-major per layer
for l in range(3):
    for im in range(N):
        for fg in range(NG[l]):
            lines.append("%d " % int(asc[l][im, fg]) + " ".join(str(int(v)) for v in ac[l][im, fg * 16:(fg + 1) * 16]))
# masks for A1 (layer0 z) and A2 (layer1 z), per image and feature block
for l, mask in ((1, MASK1), (2, MASK2)):
    for im in range(N):
        for fg in range(NG[l]):
            lines.append(" ".join(str(int(v)) for v in mask[im, fg * 16:(fg + 1) * 16]))
# tuples
for t in all_tuples:
    lines.append(" ".join("%016x" % (int(v) & ((1 << 64) - 1)) for v in t))
# top dz raw integers (columns 16)
for im in range(N):
    lines.append(" ".join(str(int(v)) for v in dz_fit[im]))
# expected dW records in hardware order: layers 2,1,0; b outer, kb inner, class local, 16 feature values
for l in (2, 1, 0):
    dw = grads[l]["g"]  # (features, classes)
    for b in range(NCB[l]):
        for kb in range(NG[l]):
            for ci in range(16):
                c = b * 16 + ci
                vals = [int(dw[kb * 16 + f, c]) for f in range(16)]
                lines.append(" ".join(str(v) for v in vals))
# expected bias records layers 2,1,0; 16 values per record, b outer
for l in (2, 1, 0):
    gb = grads[l]["gb"]
    for b in range(NCB[l]):
        vals = [int(gb[b * 16 + i]) for i in range(16)]
        lines.append(" ".join(str(v) for v in vals))
open(OUT, "w").write("\n".join(lines) + "\n")
print("STAGE2_3L wrote %s lines %d" % (OUT, len(lines)))
