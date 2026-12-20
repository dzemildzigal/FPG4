#!/usr/bin/env python3
"""Vectors for tb_da_stream: a 16-image x 64-feature x 16-class dA GEMM from streamed, re-encoded weights.

Forward weight view W_fwd: tile-major, one output block (16 classes), four reduction blocks (64 features).
The loader decodes each forward record at P_W=32 and re-encodes the 16x16 tile transposed with the up rule.
The activation dZ is one tile-encoded matrix at P_Z=38 (record per image across 16 classes).
The expected dA is block_gemm(zc, ztile_scale, wt_codes.T, wt_tile_scale, P_DA).
"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fixp_train as F
import block_gemm as BG

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "rtl", "tb", "vec_da_stream.txt")
N_IMG, N_FEAT, N_CLS = 16, 64, 16
P_W, P_Z = 32, 38

def main():
    rng = np.random.default_rng(41)
    # Weight matrix K=64, N=16, integer at P_W.  Forward block view has its own scale per block.
    W0 = rng.integers(-4096, 4097, size=(N_FEAT, N_CLS)).astype(np.int64)
    wc, ws, _ = F.encode_blocks_t(W0, P_W, "nearest")
    Wdec = F.decode_store(wc, ws, P_W)
    wt_codes, wtc = F.encode_tiles(Wdec, P_W, None, "up")
    # dZ matrix 16 images x 16 classes at P_Z, tile encoded
    Z0 = rng.integers(-2048, 2049, size=(N_IMG, N_CLS)).astype(np.int64)
    zc, ztc = F.encode_tiles(Z0, P_Z, None, "up")
    sa2 = np.repeat(ztc, N_IMG, axis=0)                      # (16, 1)
    sw2 = np.repeat(np.ascontiguousarray(wtc.T), 16, axis=1) # (1, 64)
    P_DA = F.gemm_point(sa2, sw2)
    if P_DA is None:
        raise SystemExit("no dA point")
    da, ovf, _ = BG.block_gemm(np.ascontiguousarray(zc), sa2, np.ascontiguousarray(wt_codes.T), sw2, P_DA)
    print("DA_STREAM: P_DA", int(P_DA), "max |dA|", int(np.abs(da).max()), "ovf", int(ovf.sum()))
    lines = ["%d %d %d %d %d %d" % (P_W, P_Z, int(P_DA), N_IMG, N_CLS, N_FEAT)]
    # forward tile-major: one output block, 4 reduction blocks; each tile 16 records = classes
    for g in range(N_FEAT // 16):
        for n in range(N_CLS):
            sc = int(ws[g, n])
            codes = [int(wc[g * 16 + i, n]) for i in range(16)]
            lines.append(" ".join([str(sc)] + [str(c) for c in codes]))
    # activation dZ records: one tile, record i = image i's 16 class codes with the tile scale ztc
    zsc = int(ztc[0, 0])
    for i in range(N_IMG):
        lines.append(" ".join([str(zsc)] + [str(int(zc[i, j])) for j in range(N_CLS)]))
    # expected dA: image-major, 64 features per image
    for i in range(N_IMG):
        lines.append(" ".join(str(int(v)) for v in da[i]))
    open(OUT, "w").write("\n".join(lines) + "\n")
    print("DA_STREAM_VECTORS wrote %s" % OUT)

if __name__ == "__main__":
    main()
