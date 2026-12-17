#!/usr/bin/env python3
"""model3_stream.py: build the 3-port striped, tile-major 8+1 weight pack, descriptors and bias for LANES.

Usage: python model3_stream.py [G] [LANES]

Writes board/wstream3_L<LANES>.bin, board/desc3_L<LANES>.txt, board/bias3_L<LANES>.txt.
For every 8-record group the nine 64-bit beats are striped into three 3-beat chunks:
  port 0: payload 0,1,2   port 1: payload 3,4,5   port 2: payload 6,7,scale
and the three port substreams are stored contiguous inside the layer at:
  layer_base + p * (48 * tiles)        (24 bytes per group = 3 beats per port)
so the fabric's three read masters can fetch 192 bits per clock in lockstep.

The output width of each layer is padded to a multiple of LANES. Layer 2 (12 real outputs) is padded to 16 for
LANES=4/8/16, 32 for LANES=32 and 64 for LANES=64. Padding columns have zero weights and zero bias; their results
must read zero and the host compares the first twelve values.
"""
import pathlib
import sys
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
BRD = HERE.parent / "board"
SRC = HERE.parent / "out"

G = int(sys.argv[1]) if len(sys.argv) > 1 else 16
LANES = int(sys.argv[2]) if len(sys.argv) > 2 else 4

RING_BASE = 0
ENC0_BASE = 1024
ENC1_BASE = 1152
NLAYERS = 3

z = np.load(SRC / "store_mnist_s42.npz")
wc = [np.asarray(z["wc%d" % i], dtype=np.int64) for i in range(3)]
ws = [np.asarray(z["ws%d" % i], dtype=np.int64) for i in range(3)]
pp = [int(z["p%d" % i]) for i in range(3)]
bb = [np.asarray(z["b%d" % i], dtype=np.int64) for i in range(3)]


def pad_to(w, s, n):
    if w.shape[1] >= n:
        return w[:, :n], s[:, :n]
    pad = n - w.shape[1]
    w2 = np.pad(w, ((0, 0), (0, pad)))
    s2 = np.pad(s, ((0, 0), (0, pad)), mode="edge")
    return w2, s2


# Descriptor n is padded to a multiple of LANES; weights are padded to a multiple of the 16-row tile.
N_RAW = [64, 64, 12]
N_DESC = [((n + LANES - 1) // LANES) * LANES for n in N_RAW]
N_WEIGHT = [max(16, ((n + 15) // 16) * 16) for n in N_DESC]
for l in range(3):
    wc[l], ws[l] = pad_to(wc[l], ws[l], N_WEIGHT[l])
    if N_DESC[l] > bb[l].size:
        bb[l] = np.pad(bb[l], (0, N_DESC[l] - bb[l].size))


def pack_layer(w, s):
    """Tile-major records -> 3-port striped byte stream. Returns (bytes, out_blocks, kb_count)."""
    K, N = w.shape
    kb_count = K // 16
    out_blocks = (N + 15) // 16
    # assemble the nine beats of every 8-record group, in global tile order
    groups = []
    for bo in range(out_blocks):
        for kb in range(kb_count):
            rows = []
            for r in range(16):
                n = bo * 16 + r
                if n < N:
                    word = 0
                    for i in range(16):
                        word |= (int(w[kb * 16 + i, n]) & 0xF) << (4 * i)
                    sc = int(s[kb, n]) & 0xFF
                else:
                    word = 0
                    sc = int(s[kb, N - 1]) & 0xFF
                rows.append((word, sc))
            for grp in range(2):
                g = rows[grp * 8:(grp + 1) * 8]
                beats = [int(word).to_bytes(8, "little") for word, _ in g]
                sw = 0
                for j, (_, sc) in enumerate(g):
                    sw |= (sc & 0xFF) << (8 * j)
                beats.append(int(sw).to_bytes(8, "little"))
                groups.append(beats)

    # port p gets chunk p (3 beats) of each group
    ports = [bytearray(), bytearray(), bytearray()]
    for beats in groups:
        ports[0] += b"".join(beats[0:3])
        ports[1] += b"".join(beats[3:6])
        ports[2] += b"".join(beats[6:9])
    assert len(ports[0]) == len(ports[1]) == len(ports[2])
    return bytes(ports[0] + ports[1] + ports[2]), out_blocks, kb_count


blobs = []
bases = []
off = 0
for i in range(3):
    b, ob, kb = pack_layer(wc[i], ws[i])
    blobs.append(b)
    bases.append(off)
    off += len(b)
    print("layer %d: out_blocks %d kb %d n_desc %d bytes %d base %d (per-port %d)"
          % (i, ob, kb, N_DESC[i], len(b), bases[i], len(b) // 3))
(BRD / ("wstream3_L%d.bin" % LANES)).write_bytes(b"".join(blobs))
if LANES == 4:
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
STRIDE = [N_DESC[i] // LANES for i in range(3)]
BIAS_BASE = [0, STRIDE[0], STRIDE[0] + STRIDE[1]]
d0 = desc_words(K[0] // 16, N_DESC[0], G, RING_BASE, ENC0_BASE, BIAS_BASE[0], pp[0], STRIDE[0], 1, 1, 0, 0, bases[0])
d1 = desc_words(K[1] // 16, N_DESC[1], G, ENC0_BASE, ENC1_BASE, BIAS_BASE[1], pp[1], STRIDE[1], 1, 1, 0, 0, bases[1])
d2 = desc_words(K[2] // 16, N_DESC[2], G, ENC1_BASE, 0, BIAS_BASE[2], pp[2], STRIDE[2], 0, 0, 0, 1, bases[2])
desc_path = BRD / ("desc3_L%d.txt" % LANES)
desc_path.write_text(d0 + "\n" + d1 + "\n" + d2 + "\n")
if LANES == 4:
    (BRD / "desc3_stream.txt").write_text(d0 + "\n" + d1 + "\n" + d2 + "\n")

# Bias file: one line per bias word, address then LANES signed values for the output columns of that word.
bias_lines = []
for l in range(3):
    for w in range(STRIDE[l]):
        vals = []
        for k in range(LANES):
            col = w * LANES + k
            vals.append(int(bb[l][col]) if col < N_DESC[l] else 0)
        bias_lines.append("%d " % (BIAS_BASE[l] + w) + " ".join(str(v) for v in vals))
(BRD / ("bias3_L%d.txt" % LANES)).write_text("\n".join(bias_lines) + "\n")
if LANES == 4:
    (BRD / "bias3_stream.txt").write_text("\n".join(bias_lines) + "\n")

print("G %d, LANES %d, total weight bytes %d, N_DESC %s, STRIDE %s, BIAS_BASE %s"
      % (G, LANES, off, N_DESC, STRIDE, BIAS_BASE))
print("descriptor layer 0: %s" % d0)
print("descriptor layer 1: %s" % d1)
print("descriptor layer 2: %s" % d2)
