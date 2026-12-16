#!/usr/bin/env python3
"""model3_stream.py: build the streaming (tile-major, 8+1 beat) weight pack and descriptors for the 784-64-64-10 model.

Writes board/wstream3.bin and board/desc3_stream.txt. The descriptor word 3 is the layer's byte base in DDR; the
host adds the physical address of the weight buffer to that base when it writes the descriptor.
"""
import pathlib
import sys
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
BRD = HERE.parent / "board"
SRC = HERE.parent / "out"

G = int(sys.argv[1]) if len(sys.argv) > 1 else 16

RING_BASE = 0
ENC0_BASE = 1024
ENC1_BASE = 1152
BIAS0_BASE, BIAS1_BASE, BIAS2_BASE = 0, 16, 32
NLAYERS = 3

z = np.load(SRC / "store_mnist_s42.npz")
wc = [np.asarray(z["wc%d" % i], dtype=np.int64) for i in range(3)]
ws = [np.asarray(z["ws%d" % i], dtype=np.int64) for i in range(3)]
pp = [int(z["p%d" % i]) for i in range(3)]
bb = [np.asarray(z["b%d" % i], dtype=np.int64) for i in range(3)]

# Pad layer 2 to sixteen output columns (the tile width), with zero codes and the last legal scale.
def pad_to(w, s, n):
    if w.shape[1] >= n:
        return w[:, :n], s[:, :n]
    pad = n - w.shape[1]
    w2 = np.pad(w, ((0, 0), (0, pad)))
    s2 = np.pad(s, ((0, 0), (0, pad)), mode="edge")
    return w2, s2

wc[2], ws[2] = pad_to(wc[2], ws[2], 16)
bb[2] = np.pad(bb[2], (0, 16 - bb[2].size))

def pack_layer(w, s):
    """Tile-major 8+1 beat stream. w shape (K,N) payload codes; s shape (K/16,N) scales."""
    K, N = w.shape
    kb_count = K // 16
    n_out = N
    out_blocks = (n_out + 15) // 16
    beats = bytearray()
    for bo in range(out_blocks):
        for kb in range(kb_count):
            # 16 records: row r is output n = bo*16 + r; payload word packs code i in bits 4i..4i+3.
            rows = []
            for r in range(16):
                n = bo * 16 + r
                if n < n_out:
                    word = 0
                    for i in range(16):
                        word |= (int(w[kb * 16 + i, n]) & 0xF) << (4 * i)
                    sc = int(s[kb, n]) & 0xFF
                else:
                    # padding row: zero codes and the last column's scale (a legal non-zero code)
                    word = 0
                    sc = int(s[kb, n_out - 1]) & 0xFF
                rows.append((word, sc))
            for grp in range(2):
                g = rows[grp * 8:(grp + 1) * 8]
                for word, _ in g:
                    beats += int(word).to_bytes(8, "little")
                sw = 0
                for j, (_, sc) in enumerate(g):
                    sw |= (sc & 0xFF) << (8 * j)
                beats += int(sw).to_bytes(8, "little")
    return bytes(beats), out_blocks, kb_count

blobs = []
bases = []
off = 0
for i in range(3):
    b, ob, kb = pack_layer(wc[i], ws[i])
    blobs.append(b)
    bases.append(off)
    off += len(b)
    print("layer %d: out_blocks %d kb %d bytes %d base %d" % (i, ob, kb, len(b), bases[i]))
(BRD / "wstream3.bin").write_bytes(b"".join(blobs))

def desc_words(kb, n, m, ac, enc, bias, pe, stride, relu, enc_en, enc_up, last, wbase):
    w0 = (1 << 31) | (1 << 28)  # order (N outermost) and wsrc (weights streamed)
    w0 |= ((last & 1) << 27) | ((enc_up & 1) << 26) | ((enc_en & 1) << 25) | ((relu & 1) << 24)
    w0 |= ((m & 0xFF) << 16) | ((n & 0xFF) << 8) | (kb & 0xFF)
    w1 = ((pe & 0x1FF) << 22) | (0 << 11) | (ac & 0x7FF)
    w2 = ((stride & 0x3FF) << 22) | ((bias & 0x7FF) << 11) | (enc & 0x7FF)
    w3 = wbase & 0xFFFFFFFF
    return "%08x %08x %08x %08x" % (w0, w1, w2, w3)

K = [784, 64, 64]
N = [64, 64, 12]
STRIDE = [16, 16, 3]
d0 = desc_words(K[0] // 16, N[0], G, RING_BASE, ENC0_BASE, BIAS0_BASE, pp[0], STRIDE[0], 1, 1, 0, 0, bases[0])
d1 = desc_words(K[1] // 16, N[1], G, ENC0_BASE, ENC1_BASE, BIAS1_BASE, pp[1], STRIDE[1], 1, 1, 0, 0, bases[1])
d2 = desc_words(K[2] // 16, N[2], G, ENC1_BASE, 0, BIAS2_BASE, pp[2], STRIDE[2], 0, 0, 0, 1, bases[2])
(BRD / "desc3_stream.txt").write_text(d0 + "\n" + d1 + "\n" + d2 + "\n")
print("G %d, total weight bytes %d" % (G, off))
print("descriptor layer 0: %s" % d0)
print("descriptor layer 1: %s" % d1)
print("descriptor layer 2: %s" % d2)
