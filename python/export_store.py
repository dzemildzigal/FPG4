"""
export_store.py: the FP4 weight store of a trained model, as files the fabric and the PS can load.

Run from python/:  uv run python export_store.py --dataset mnist --seed 42 --width 64

Writes, into ../out/:
    store_<dataset>_s<seed>.npz    the codes, the scales, the bias and the points, one array per layer
    store_<dataset>_s<seed>.bin    the same as one flat little endian image, with the layout below
    store_<dataset>_s<seed>.json   the header a reader needs to walk the image

WHY THIS FILE EXISTS. The engine reads its weights as payload codes and scale codes and nothing else. Something
has to turn a trained model into those codes, exactly once, before the engine runs, and that something is the
exporter. It is the only place a real number is allowed, because it is the host and not the datapath.

THE IMAGE LAYOUT, one layer after another, each block padded to sixteen bytes:

    offset  bytes   meaning
    0       8       the magic `FPG4STOR`
    8       2       the version, 1
    10      1       the scale format, 0 UE6M2, 1 UE5M3
    11      1       the number of layers, 3
    12      4       reserved, zero
    16      ...     the layers

    one layer:
    0       2       K, the reduction axis, little endian
    2       2       N, the output axis
    4       1       P_EXP as an unsigned byte, P_EXP plus one hundred and twenty eight
    5       3       reserved, zero
    8       8       a padding to sixteen bytes
    16      K*N     the payload codes, one byte each, row major over (K, N)
    ...     (K/16)*N  the scale codes, one byte each, row major over (block, N)
    ...     N*8     the bias, signed 64 bit, at the accumulator width and the layer point
    ...     pad     to sixteen bytes

The payload code is the E2M1 code of spec 4.1: bit three is the sign, bits two to zero index the magnitudes
{0, 1, 2, 3, 4, 6, 8, 12} in halves. The scale code is the 8 bit code of spec 4.2 in the format named in the
header, and 255 is the NaN code, which the exporter never writes.
"""
import argparse
import json
import os
import struct
import sys

import numpy as np

import fixp
import fixp_softmax
import fixp_train as ft
import mnist

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "out")
MAGIC = b"FPG4STOR"
VERSION = 1


def pad16(bb):
    """Pad a byte string to a whole number of sixteen byte lines."""
    extra = (-len(bb)) % 16
    return bb + b"\\x00" * extra


def export(dataset, seed, width, fmt="UE6M2"):
    path = os.path.join(OUT, f"weights_{dataset}_seed{seed}_w{width}.npy.npz")
    if not os.path.exists(path):
        path = os.path.join(OUT, f"weights_{dataset}_seed{seed}.npy.npz")
    if not os.path.exists(path):
        raise SystemExit(f"export_store: no weights at {path}")
    z = np.load(path, allow_pickle=True)
    Ws = [z["W1"], z["W2"], z["W3"]]
    bs = [z["b1"], z["b2"], z["b3"]]
    # THE POINTS COME FROM THE TRAINING SET AND NOT FROM THE TEST SET. The points depend on the scale codes, the scale
    # codes depend on the data, so computing them on the test set lets the test set choose a constant of the model.
    # Measured: the full training set and the full test set give the same three points, so this costs nothing and the
    # number stops depending on data the model is not allowed to see.
    #
    # TEN THOUSAND AND NOT TWO HUNDRED AND FIFTY SIX. The first 256 images of the test set put layer one one bit high
    # against the full set, because a small sample is not a sample.
    X, _ = mnist.get_x_y_train(mnist.DATA)
    xi = ft.input_int(np.asarray(X)[:10000])
    pits, _, caches = ft.forward_int(xi, Ws, bs)
    store = ft.build_store(Ws, bs, pits, fmt)

    # THE SOFTMAX'S INPUT SHIFT, AND IT IS A RULE, NOT A CONSTANT OF THIS MODEL. `softmax_ce_int` accepts a row only
    # while its span stays under `GUARD_Q16`, and the span belongs to the data: a row whose true class is hopeless is
    # wide. So the compiler scales the row INTO the contract and publishes the one shift that does it.
    #
    # The net shift is what a caller applies to the RAW logits, `shift_rn(z, net)`. It is the point conversion minus
    # the guard correction: the conversion is `P - OFFSET + 16`, which can be a left shift, and the correction is a
    # right shift. Nothing here knows what the model is: change the dataset and it recomputes.
    off = fixp.fields(fmt)[2]
    z_last = np.asarray(caches[-1]["z"])
    p_last = int(caches[-1]["p"])
    zq = ft.shift_rn(z_last, p_last - off + 16)
    guard_shift, span_q16, span_nats = fixp_softmax.row_shift(zq)
    softmax_shift = (p_last - off + 16) - guard_shift

    arrays = {}
    for i, lay in enumerate(store):
        arrays[f"wc{i}"] = np.asarray(lay["wc"], dtype=np.uint8)
        arrays[f"ws{i}"] = np.asarray(lay["ws"], dtype=np.uint8)
        arrays[f"b{i}"] = np.asarray(lay["b"], dtype=np.int64)
        arrays[f"p{i}"] = np.array(int(lay["p"]), dtype=np.int64)
    arrays["fmt"] = np.array(0 if fmt == "UE6M2" else 1, dtype=np.int64)
    arrays["nlayers"] = np.array(len(store), dtype=np.int64)
    np.savez(os.path.join(OUT, f"store_{dataset}_s{seed}.npz"), **arrays)

    # The flat image, exactly as the layout in the docstring says.
    img = bytearray()
    img += MAGIC
    img += struct.pack("<HBB4x", VERSION, arrays["fmt"].item(), len(store))
    for i, lay in enumerate(store):
        K, N = np.asarray(lay["wc"]).shape
        img += struct.pack("<HHB3x8x", K, N, int(lay["p"]) + 128)
        img += np.asarray(lay["wc"], dtype=np.uint8).tobytes(order="C")
        img += np.asarray(lay["ws"], dtype=np.uint8).tobytes(order="C")
        img += np.asarray(lay["b"], dtype="<i8").tobytes(order="C")
        img = bytearray(pad16(bytes(img)))
    with open(os.path.join(OUT, f"store_{dataset}_s{seed}.bin"), "wb") as f:
        f.write(bytes(img))

    header = {"dataset": dataset, "seed": seed, "format": fmt, "points": [int(p) for p in pits],
              "softmax": {"shift": int(softmax_shift), "guard_shift": int(guard_shift),
                          "point": p_last, "span_q16": int(span_q16), "span_nats": float(span_nats),
                          "guard_q16": int(fixp_softmax.GUARD_Q16)},
              "shapes": [[int(x) for x in np.asarray(l["wc"]).shape] for l in store],
              "image_bytes": len(img),
              "layers": [{"K": int(np.asarray(l["wc"]).shape[0]), "N": int(np.asarray(l["wc"]).shape[1]),
                          "P_EXP": int(l["p"]), "payload_bytes": int(np.asarray(l["wc"]).size),
                          "scale_bytes": int(np.asarray(l["ws"]).size)} for l in store]}
    with open(os.path.join(OUT, f"store_{dataset}_s{seed}.json"), "w") as f:
        json.dump(header, f, indent=2)
    return header


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="mnist")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--width", type=int, default=64)
    ap.add_argument("--fmt", default="UE6M2")
    args = ap.parse_args()
    h = export(args.dataset, args.seed, args.width, args.fmt)
    print(f"EXPORT points {h['points']}")
    for L in h["layers"]:
        print(f"EXPORT layer {L['K']}x{L['N']} P_EXP {L['P_EXP']} payloads {L['payload_bytes']} scales {L['scale_bytes']}")
    print(f"EXPORT image {h['image_bytes']} bytes = {h['image_bytes'] / 1024:.1f} KiB")
    sm = h["softmax"]
    conv = sm["point"] - fixp.fields(args.fmt)[2] + 16
    print(f"EXPORT softmax shift {sm['shift']:+d} = point conversion {conv:+d} minus guard {sm['guard_shift']}, "
          f"widest row {sm['span_nats']:.0f} nats against a guard of {sm['guard_q16'] / 65536.0:.0f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
