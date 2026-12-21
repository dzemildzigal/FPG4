#!/usr/bin/env python3
"""compare_mnist.py -- compare hardware eval logits/loss/accuracy with the Python integer reference."""
import argparse, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
for p in (HERE, os.path.join(HERE, "pylib"), os.path.join(HERE, "..", "python")):
    if os.path.isdir(p) and p not in sys.path:
        sys.path.insert(0, p)
import fixp_train as F
import fixp_softmax as S
import eval_mnist as E

FMT = F.FMT
OFF = F.fields_of(FMT)[2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", default="train_mnist_out.npz")
    ap.add_argument("--data", default="mnist_pool4.npz")
    ap.add_argument("--eval", default="eval_out.npz")
    args = ap.parse_args()
    store = E.load_store(args.store)
    dat = np.load(args.data)
    Xte = dat["Xte"].astype(np.int64)
    yte = dat["yte"].astype(np.int64)
    ev = np.load(args.eval)
    logits_hw = ev["logits"]
    labels = ev["labels"]
    points_hw = ev["points"]
    n = int(ev["count"])
    if labels.shape[0] != n or logits_hw.shape != (n, 16):
        raise SystemExit("eval shape mismatch")
    # Python reference, batch by batch with the same dynamic points
    loss_hw_sum = 0
    loss_py_sum = 0
    mismatches = 0
    for bi in range(n // 16):
        xb = Xte[bi * 16:(bi + 1) * 16]
        yb = yte[bi * 16:(bi + 1) * 16]
        caches = F.forward_fp4(xb, 60, store, False)
        z = caches[2]["z"]
        P = int(caches[2]["P"])
        if P != int(points_hw[bi]):
            raise SystemExit("batch %d point hardware %d python %d" % (bi, int(points_hw[bi]), P))
        mismatches += int(np.count_nonzero(logits_hw[bi * 16:(bi + 1) * 16] != z[:, :16]))
        zq = F.shift_rn(z, P - OFF + 16)
        p, dz, loss_rows, st = S.softmax_ce_int(zq, yb, frac=16)
        loss_py_sum += int(loss_rows)
        zhw = logits_hw[bi * 16:(bi + 1) * 16]
        zq_hw = F.shift_rn(zhw, int(points_hw[bi]) - OFF + 16)
        _, _, lrow_hw, _ = S.softmax_ce_int(zq_hw, yb, frac=16)
        loss_hw_sum += int(lrow_hw)
    py_loss = loss_py_sum / (n // 16) / 2.0 ** 24
    hw_loss = loss_hw_sum / (n // 16) / 2.0 ** 24
    py_hit = int((logits_hw.argmax(axis=1) == labels).sum())
    # Python accuracy on its own logits: if mismatches is zero this is the same
    if mismatches:
        raise SystemExit("FAIL: %d of %d logits differ from Python" % (mismatches, n * 16))
    print("COMPARE PASS: %d logits exact, %d images" % (n * 16, n))
    print("COMPARE loss hardware %.5f python %.5f" % (hw_loss, py_loss))
    print("COMPARE accuracy %.2f percent (%d of %d)" % (100.0 * py_hit / n, py_hit, n))
    return 0


if __name__ == "__main__":
    sys.exit(main())
