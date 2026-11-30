"""
logit_shift_probe.py: does the logit shift of fixp_train.backward_int destroy the loss gradient?

THE QUESTION. backward_int hands the softmax `z3 >> k` with `k = bit_length(max |z3|) - 2`. The softmax of
fixp_softmax reads ONE INTEGER PER NAT. So every logit reaches the softmax as an integer in {-3, ..., 3}, and
the gradient `p - onehot` comes from those integers and not from the network's real logits.

THE EXPERIMENT. A plain float64 network, 784-64-64-10, rectifier, the init of fixp_train.scratch_weights, Adam
lr 1e-3. Two arms that differ in ONE line, the logits the softmax sees:

    true    softmax(z)                                 the cross entropy of the network
    shift   softmax(floor(z / T)), T = 2^(floor(log2 max|z|) - 1)

`floor(z / T)` is exactly `z3 >> k` in real units: the integer logit is the real logit times 2^s for an integer
s, so the power of two in T does not depend on s, and the arithmetic shift of numpy is a floor.

This file is a HOST probe. It runs no part of the datapath and the float audit does not list it.

Run from python/:  uv run python logit_shift_probe.py <arm> <steps> <seed> [mnist1d|mnist]

MNIST enters as pixel / 255, which is what the proven ladder fed (mnist.py, train.load_dataset).
"""
import sys
import time

import numpy as np

import fixp_train as F

ARM = sys.argv[1] if len(sys.argv) > 1 else "true"
STEPS = int(sys.argv[2]) if len(sys.argv) > 2 else 1170
SEED = int(sys.argv[3]) if len(sys.argv) > 3 else 42
DATASET = sys.argv[4] if len(sys.argv) > 4 else "mnist1d"
B = 256
EVERY = 130
assert ARM in ("true", "shift"), ARM


def logits_seen(z):
    if ARM == "true":
        return z
    T = 2.0 ** (np.floor(np.log2(np.abs(z).max())) - 1.0)
    return np.floor(z / T)


def main():
    Xtr, ytr, Xte, yte = F.load_xy(DATASET)
    unit = 65536.0 * (255.0 if DATASET == "mnist" else 1.0)
    X = Xtr.astype(np.float64) / unit
    Xt = Xte[:20000].astype(np.float64) / unit
    yt = yte[:20000]
    Ws, bs = F.scratch_weights([(784, 64), (64, 64), (64, 10)], SEED)
    mW = [np.zeros_like(w) for w in Ws] + [np.zeros_like(b) for b in bs]
    vW = [np.zeros_like(w) for w in Ws] + [np.zeros_like(b) for b in bs]
    P = Ws + bs
    lr, b1, b2, eps = 1e-3, 0.9, 0.999, 1e-8
    order = np.arange(X.shape[0])
    nb = X.shape[0] // B
    t0 = time.time()
    for st in range(STEPS):
        if st % nb == 0:
            np.random.default_rng(SEED + st).shuffle(order)
        idx = order[(st % nb) * B:(st % nb + 1) * B]
        a, zs = [X[idx]], []
        for i in range(3):
            z = a[-1] @ P[i] + P[3 + i]
            zs.append(z)
            if i < 2:
                a.append(np.maximum(z, 0))
        zl = logits_seen(zs[-1])
        zl = zl - zl.max(axis=1, keepdims=True)
        p = np.exp(zl)
        p /= p.sum(axis=1, keepdims=True)
        p[np.arange(B), ytr[idx]] -= 1.0
        dz = p / B
        g = [None] * 6
        for i in (2, 1, 0):
            g[i] = a[i].T @ dz
            g[3 + i] = dz.sum(axis=0)
            if i:
                dz = (dz @ P[i].T) * (zs[i - 1] > 0)
        t = st + 1
        for j in range(6):
            mW[j] = b1 * mW[j] + (1 - b1) * g[j]
            vW[j] = b2 * vW[j] + (1 - b2) * g[j] ** 2
            P[j] = P[j] - lr * (mW[j] / (1 - b1 ** t)) / (np.sqrt(vW[j] / (1 - b2 ** t)) + eps)
        if t % EVERY == 0 or t == STEPS:
            h = Xt
            for i in range(3):
                h = h @ P[i] + P[3 + i]
                if i < 2:
                    h = np.maximum(h, 0)
            acc = 100.0 * float((h.argmax(axis=1) == yt).mean())
            print(f"PROBE {DATASET} arm {ARM} seed {SEED} step {t} test accuracy {acc:.2f} ({time.time() - t0:.0f} s)",
                  flush=True)


if __name__ == "__main__":
    main()
