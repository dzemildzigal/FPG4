#!/usr/bin/env python3
"""Fixture for stage2_core: NLAYER=2, 16 images, 16 features, 16 classes, no rotation.

Exact Python reference path: encode_blocks (forward nearest activations), encode_tiles + block_gemm
(dW/dA with tile scales and up rule), backward_fp4 for masks and gradients.
"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fixp_train as F
import fixp_softmax as S
import block_gemm as BG

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "rtl", "tb", "vec_stage2.txt")
N = 16
rng = np.random.default_rng(1234)

# small integer matrices
A0 = rng.integers(-20, 21, size=(N, N), dtype=np.int64)
A1 = rng.integers(-20, 21, size=(N, N), dtype=np.int64)
W1 = rng.integers(-20, 21, size=(N, N), dtype=np.int64)
PA0_FWD = 40
PA1_FWD = 40
PW_FWD = 40
P_DZ = 38

ac0, asc0, _ = F.encode_blocks(A0, PA0_FWD, "nearest")
ac1, asc1, _ = F.encode_blocks(A1, PA1_FWD, "nearest")
wc1, ws1, _ = F.encode_blocks_t(W1, PW_FWD, "nearest")

# masks for A1 (layer 0 pre-activation > 0)
Z_MASK1 = rng.integers(0, 2, size=(N, N), dtype=np.int64)
# logits for top softmax
Z_TOP = rng.integers(-12000, 12000, size=(N, N), dtype=np.int64)
Y = np.array([(i * 5 + 3) % N for i in range(N)], dtype=np.int64)

# caches and store for backward_fp4 reference (no rotation)
caches = [
    {"ac": ac0, "asc": asc0, "P": 40, "z": np.where(Z_MASK1 > 0, 1, -1)},
    {"ac": ac1, "asc": asc1, "P": 40, "z": np.zeros((N, N), dtype=np.int64)},
]
store = [
    {"wc": np.zeros((N, N), dtype=np.uint8), "ws": np.zeros((1, N), dtype=np.uint8),
     "b": np.zeros(N, dtype=np.int64), "pb": 20},
    {"wc": wc1, "ws": ws1, "b": np.zeros(N, dtype=np.int64), "pb": 20},
]
# use the same softmax top path as backward_fp4: set last cache z/P so zq=Z_TOP
M, bias, off = F.fields_of(F.FMT)
caches[1]["z"] = Z_TOP
caches[1]["P"] = off - 16  # zq = shift_rn(z, P - off + 16) = z
# But backward_fp4 uses caches[1] ac/asc for layer1 and does not alter P for ac decode; P field only for top? Check: it reads P only last["P"] for softmax. fine.
grads, loss, stats = F.backward_fp4(caches, store, Y, None, rot=False, fmt=F.FMT)
dw0 = grads[0]["g"]
dw1 = grads[1]["g"]
gb0 = grads[0]["gb"]
gb1 = grads[1]["gb"]
pgdw0, pgdw1 = grads[0]["pg"], grads[1]["pg"]
pgda1 = grads[1]["pg"] if False else None

# In backward_fp4, `out[i]["g"]` is dw shape (features, classes). Record layout class-row:
# record class n holds dw[:, n]. Convert to [class][feature].
dw0_cf = np.ascontiguousarray(dw0.T)
dw1_cf = np.ascontiguousarray(dw1.T)

# Compute top dz exactly as backward_fp4 did
last = caches[-1]
zq = F.shift_rn(last["z"], int(last["P"]) - off + 16)
p, dz, loss_q24, st = S.softmax_ce_int(zq, Y, frac=16)
pdz = off - S.Q
dz_fit, pdz_fit = F.fit_bits(dz, pdz)
assert pdz_fit == pdz, (pdz_fit, pdz)
# check fit_bits shifts of gradients are zero for this fixture
for name, a, p0 in [("dw0", dw0, grads[0]["pg"]), ("dw1", dw1, grads[1]["pg"]),
                    ("gb0", gb0, grads[0]["pgb"]), ("gb1", gb1, grads[1]["pgb"])]:
    b = F.fit_bits(a, p0)
    assert b[0] is a or np.array_equal(b[0], a), ("shift nonzero", name)

# PW decode point from ws1 (max exponent + 4)
PW = F.decode_point(ws1, F.FMT)
assert PW == int((ws1 >> 2).max()) + 4

# intermediate reference for layer 1 dA and layer 0 dz (no rotation)
zc1, ztc1 = F.encode_tiles(F.pad16(dz_fit) if hasattr(F, "pad16") else np.pad(dz_fit, ((0,0),(0,0))), pdz_fit, None, "up", F.FMT)
PA1 = F.decode_point(asc1, F.FMT)
A1_ref = F.decode(ac1, np.repeat(asc1, 16, axis=1), PA1, F.FMT)
atc1_codes, atc1 = F.encode_tiles(A1_ref, PA1, None, "up", F.FMT)
W_ref = F.decode_store(wc1, ws1, PW, F.FMT)
wt_codes, wtc = F.encode_tiles(F.pad16(W_ref) if hasattr(F, "pad16") else W_ref, PW, None, "up", F.FMT)
sa2 = np.repeat(ztc1, 16, axis=0)
sw2 = np.repeat(np.ascontiguousarray(wtc.T), 16, axis=1)
pa2 = F.gemm_point(sa2, sw2, F.FMT)
da1_ref, ovf, _ = BG.block_gemm(zc1, sa2, np.ascontiguousarray(wt_codes.T), sw2, pa2, F.FMT)
mask1 = caches[0]["z"] > 0
dz0 = np.where(mask1, da1_ref, 0)
dz0_fit, pdz0 = F.fit_bits(dz0, pa2)
assert pdz0 == pa2
zc0, ztc0 = F.encode_tiles(F.pad16(dz0_fit) if hasattr(F, "pad16") else dz0_fit, pdz0, None, "up", F.FMT)
print("INTERMEDIATE PA1 %d PW %d pa2 %d ztc1 %s wtc %s ztc0 %s" % (PA1, PW, pa2, ztc1, wtc, ztc0))

# Pack 3-port tuples for the forward weight view of W1: one 16x16 tile = 16 records = 2 groups of 8.
# Each record is payload 64 bits (feature k payload codes along K=feature axis for class row r) + scale ws1[0,r].
records = []
for r in range(N):
    word = 0
    for k in range(N):
        word |= (int(wc1[k, r]) & 0xF) << (4 * k)
    records.append((word, int(ws1[0, r]) & 0xFF))
tuples = []
for grp in range(2):
    g = records[grp * 8:(grp + 1) * 8]
    pays = [w for w, _ in g]
    scw = 0
    for j, (_, sc) in enumerate(g):
        scw |= (sc & 0xFF) << (8 * j)
    beats = pays + [scw]
    for t in range(3):
        tuples.append((beats[t], beats[3 + t], beats[6 + t]))
assert len(tuples) == 6

lines = []
lines.append("%d %d %d %d %d %d" % (N, len(tuples), PW, pdz, int(loss_q24), int(pgda1 if pgda1 is not None else 0)))
# forward encoded A0, A1: payload codes 16 and scale per record, image-major (ng=1)
for im in range(N):
    lines.append(" ".join(str(int(v)) for v in ac0[im]) + " " + str(int(asc0[im, 0])))
for im in range(N):
    lines.append(" ".join(str(int(v)) for v in ac1[im]) + " " + str(int(asc1[im, 0])))
# masks for A1 records (one bit per feature)
for im in range(N):
    lines.append(" ".join(str(int(v)) for v in Z_MASK1[im]))
# W1 tuples
for t in tuples:
    lines.append(" ".join("%016x" % (int(v) & ((1 << 64) - 1)) for v in t))
# top dz raw integers (images rows)
for im in range(N):
    lines.append(" ".join(str(int(v)) for v in dz_fit[im]))
# expected dW records: layer1, then layer0, class-major rows of 16 feature gradients
for layer, arr in [(1, dw1_cf), (0, dw0_cf)]:
    for c in range(N):
        lines.append(" ".join(str(int(v)) for v in arr[c]))
# expected bias gradients: layer1, layer0
lines.append(" ".join(str(int(v)) for v in gb1))
lines.append(" ".join(str(int(v)) for v in gb0))
# expected layer0 dZ row records (16 rows: scale then 16 codes)
for im in range(N):
    lines.append("%d " % int(ztc0[0, 0]) + " ".join(str(int(v)) for v in zc0[im]))
open(OUT, "w").write("\n".join(lines) + "\n")
print("STAGE2_VECTORS wrote %s; PW %d pdz %d loss %d pgdw0 %d pgdw1 %d" %
      (OUT, PW, pdz, loss_q24, pgdw0, pgdw1))
