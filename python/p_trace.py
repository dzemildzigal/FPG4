"""How fast does the layer point P move while a network trains from a random start?

The forward pass recomputes P every step (`gemm_point`). This run does not change when that happens. It RECORDS,
every step and every layer, the numbers the point is made from:

    lo   the smallest live raw exponent sum, activation block plus weight block
    hi   the largest one
    P    the point the forward pass used
    pa   the point of the activation

From `lo` and `hi` of every step, any calibration schedule can be replayed afterwards: a calibration batch is the
examples trained upon in N steps, and its point is a function of `lo` and `hi` over those steps. Nothing here picks
N, and nothing is fitted to a loss.

Two rules are compared, and the rule is a switch in `fixp_train.POINT_RULE`:

    lo    P = max(lo, hi - top), today's rule: no term falls below the point unless the top forces it
    top   P = hi - top, the top-driven rule: the top term sets the distance to the clamp

WHY EVERY EPOCH IS WRITTEN TO ITS OWN FILE. A seed takes ninety five minutes of CPU. A run that writes once, at
the end, loses all of it when the process dies, and one already did. Each epoch now lands on disk as it finishes, so
a death costs one epoch and the report reads the files back.

Setup: random He init from the seed, rung `full`, and every random draw from `bitsrng` mode lfsr16, the 16-bit
register that `rtl/rng.sv` carries.
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np

import bitsrng
import fixp_train as ft

TRACE = []     # one entry per forward pass of a training step: [(lo, hi, P, pa) per layer]
_real_forward = ft.forward_fp4


def recording_forward(x, p_in, store, rot=True, fmt=ft.FMT):
    caches = _real_forward(x, p_in, store, rot, fmt)
    if recording_forward.on:
        row = []
        for lay, c in zip(store, caches):
            ea = ft.scale_exponents(c["asc"], fmt)
            ew = ft.scale_exponents(lay["ws"], fmt)
            la = ea[np.asarray(c["asc"]) != 0]
            lw = ew[np.asarray(lay["ws"]) != 0]
            row.append((int(la.min()) + int(lw.min()), int(la.max()) + int(lw.max()), int(c["P"]), int(c["pa"])))
        TRACE.append(row)
    return caches


recording_forward.on = False


def write_json(path, obj):
    """Write the whole file or nothing: a crash must not leave half an epoch on disk."""
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f)
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--width", type=int, default=64)
    ap.add_argument("--dataset", default="mnist1d")
    ap.add_argument("--rule", default="lo", choices=("lo", "top"))
    ap.add_argument("--freeze", type=int, default=0,
                    help="0 recomputes the point every step. N calibrates on the last N steps and HOLDS it for the next N")
    ap.add_argument("--train-limit", type=int, default=0, help="0 trains on the whole set, a number truncates it")
    args = ap.parse_args()
    ft.POINT_RULE = args.rule
    ft.P_FORCE = None
    cfg = ft.rung_settings("full")
    Xtr, ytr, Xte, yte, p_in = ft.load_train(args.dataset)
    if args.train_limit:
        Xtr, ytr = Xtr[:args.train_limit], ytr[:args.train_limit]
    tag = f"p_trace_{args.dataset}_s{args.seed}_{args.rule}" + (f"_hold{args.freeze}" if args.freeze else "")
    for old in glob.glob(os.path.join(ft.OUT, tag + ".e*.json")):
        os.remove(old)                     # a rerun must not mix with an older run's epochs
    shuffle = np.random.default_rng(args.seed)
    rngs = {"back": bitsrng.BitsRNG([args.seed, 1], "lfsr16"), "store": bitsrng.BitsRNG([args.seed, 9], "lfsr16")}
    store = ft.init_store(args.seed, args.width, rngs["store"])
    opt = [ft.new_state(*np.asarray(l["wc"]).shape) for l in store]
    opt += [ft.new_state(ft.bias_column(l["b"]).shape[0], 1) for l in store]
    clock = ft.AdamClock()
    ft.forward_fp4 = recording_forward
    t0 = time.time()
    n = Xtr.shape[0]
    step = 0
    held_hist = []
    for epoch in range(args.epochs):
        base = len(TRACE)
        idx = np.arange(n)
        shuffle.shuffle(idx)
        losses = []
        for start in range(0, n, args.batch):
            b = idx[start:start + args.batch]
            recording_forward.on = True
            loss, _ = ft.train_step(store, opt, Xtr[b], ytr[b], p_in, clock, rngs, cfg)
            recording_forward.on = False
            losses.append(loss)
            step += 1
            # THE CALIBRATION. The host reads the window it just trained on and holds one point per layer for the
            # next window. A calibration batch IS the examples trained upon in those N steps, as Dzemo asked for.
            if args.freeze and step % args.freeze == 0:
                win = TRACE[-args.freeze:]
                held = []
                for L in range(len(store)):
                    lo_w = min(r[L][0] for r in win)
                    hi_w = max(r[L][1] for r in win)
                    held.append(hi_w - 24 if args.rule == "top" else max(lo_w, hi_w - 24))
                ft.P_FORCE = held
                held_hist.append({"step": step, "p": held})
        acc = ft.evaluate(Xte, yte, p_in, store, cfg["rot"]) / 100.0
        # EVERY EPOCH GOES TO DISK BEFORE THE NEXT ONE STARTS.
        write_json(os.path.join(ft.OUT, f"{tag}.e{epoch + 1}.json"),
                   {"dataset": args.dataset, "seed": args.seed, "width": args.width, "batch": args.batch,
                    "rng": "lfsr16", "rung": "full", "rule": args.rule, "freeze": args.freeze,
                    "random_init": True,
                    "columns": ["lo", "hi", "P", "pa"], "epoch": epoch + 1, "step0": step - len(TRACE) + base,
                    "steps": len(TRACE) - base, "accuracy": acc,
                    "loss": sum(losses) / max(len(losses), 1) / 2.0 ** 24,
                    "held": [h for h in held_hist if h["step"] <= step],
                    "trace": TRACE[base:]})
        print(f"P_TRACE seed {args.seed} rule {args.rule}" + (f" hold {args.freeze}" if args.freeze else "") +
              f" epoch {epoch + 1} step {step} accuracy {acc:.2f} "
              f"P {TRACE[-1][0][2]},{TRACE[-1][1][2]},{TRACE[-1][2][2]} seconds {time.time() - t0:.0f}", flush=True)
    out = os.path.join(ft.OUT, f"{tag}.json")
    write_json(out, {"dataset": args.dataset, "seed": args.seed, "width": args.width, "batch": args.batch,
                     "rng": "lfsr16", "rung": "full", "rule": args.rule, "random_init": True,
                     "columns": ["lo", "hi", "P", "pa"], "trace": TRACE})
    print(f"P_TRACE done {step} steps in {time.time() - t0:.0f} s, wrote {out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
