#!/usr/bin/env python3
"""eval_mnist.py -- evaluate a trained store on the 4x4 pooled MNIST test set with the fabric, LANES=64.

Reconstructs the store from a train_mnist.py output npz, runs the three layers layer-by-layer on the streaming
engine with the same dynamic points as training, and saves every logit and the point of the last layer so the
Python reference can compare the full test set exactly.
"""
import argparse, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for p in (HERE, os.path.join(HERE, "pylib"), os.path.join(HERE, "..", "python")):
    if os.path.isdir(p) and p not in sys.path:
        sys.path.insert(0, p)
import fixp_train as F
import train_mnist as TM

FMT = F.FMT
OFF = F.fields_of(FMT)[2]
BATCH = 16


def load_store(path):
    z = np.load(path)
    store = []
    i = 0
    while f"wc{i}" in z:
        wc = np.asarray(z[f"wc{i}"], dtype=np.int64)
        ws = np.asarray(z[f"ws{i}"], dtype=np.int64)
        b = np.asarray(z[f"b{i}"], dtype=np.int64)
        store.append({"wc": wc, "ws": ws, "b": b, "pb": OFF - F.PB_FRAC})
        i += 1
    if len(store) != 3:
        raise SystemExit("store has %d layers, want 3" % len(store))
    return store


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", default="train_mnist_out.npz")
    ap.add_argument("--data", default="mnist_pool4.npz")
    ap.add_argument("--out", default="eval_out.npz")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    store = load_store(args.store)
    dat = np.load(args.data)
    Xte = dat["Xte"].astype(np.int64)
    yte = dat["yte"].astype(np.int64)
    n = len(Xte)
    if args.limit and args.limit < n:
        n = (args.limit // BATCH) * BATCH
    wstreams = [TM.pack_forward_layer(l["wc"], l["ws"]) for l in store]
    offs = [0, len(wstreams[0]), len(wstreams[0]) + len(wstreams[1])]
    wcat = wstreams[0] + wstreams[1] + wstreams[2]
    hw = TM.Fabric()
    hw.wbuf_f[:len(wcat)] = np.frombuffer(wcat, np.uint8)
    hw.wbuf_f.flush()
    logits_all = np.zeros((n, 16), dtype=np.int64)
    points2 = np.zeros((n // BATCH,), dtype=np.int64)
    t0 = __import__("time").time()
    for bi, start in enumerate(range(0, n, BATCH)):
        xb = Xte[start:start + BATCH]
        prev = xb
        prev_p = 60
        for l in range(3):
            K, N = store[l]["wc"].shape
            kb = K // 16
            ac, asc, _ = F.encode_blocks(prev, prev_p, "nearest", FMT)
            P = F.gemm_point(asc, store[l]["ws"], FMT)
            if P is None:
                P = 0
            bias = F.shift_rn(store[l]["b"], int(store[l]["pb"]) - P)
            bias64 = np.zeros(64, dtype=np.int64)
            bias64[:N] = bias
            stream = bytearray()
            for im in range(BATCH):
                for bb in range(kb):
                    for i in range(16):
                        stream.append(int(ac[im, bb * 16 + i]) & 0xF)
                    stream.append(int(asc[im, bb]) & 0xFF)
            out = hw.forward_layer(wstreams[l], offs[l], kb, P, l < 2, bias64, bytes(stream))
            y = out[:, :N].copy()
            if l < 2:
                prev, prev_p = y, P
            else:
                logits_all[start:start + BATCH] = y
                points2[bi] = int(P)
        if (bi + 1) % 50 == 0 or start + BATCH >= n:
            print("EVAL %d/%d images %.1f s" % (start + BATCH, n, __import__("time").time() - t0), flush=True)
    np.savez(args.out, logits=logits_all, labels=yte[:n], points=points2, count=n)
    hit = int((logits_all.argmax(axis=1) == yte[:n]).sum())
    print("EVAL DONE %d images, hardware argmax accuracy %.2f percent, %.1f s" %
          (n, 100.0 * hit / n, __import__("time").time() - t0), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
