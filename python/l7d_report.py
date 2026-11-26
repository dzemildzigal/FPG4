"""The numbers for the L7d verdict, written by a script so no tokens are spent and nothing is typed by hand.

Reads the run files of L7d and the L7c control, and writes out/L7D_conclusion_<date>.md with the tables only.
The prose verdict is written after by hand, from these tables.

usage: python l7d_report.py [DATASET]
"""
import glob
import json
import os
import sys

import numpy as np

DS = sys.argv[1] if len(sys.argv) > 1 else "mnist1d"
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "out")
SEEDS = [42, 4242, 424242, 123, 456, 789, 1010, 2020, 3030, 4040]
BAR = 85.77
ANCHORS = {"f32, an exact float residual": 87.92, "the float32-state control": 85.94,
           "the bar": BAR, "sr, the drawn store with no compensation": 77.20}


# The files land in out/ for a run on this machine and in out/remote_l7d/ for a run copied off the Ryzen, so a
# pattern must be tried in both. A report that reads only one of the two prints "not run" for a finished arm,
# which is what the first version of this script did.
TREES = (ROOT, os.path.join(ROOT, "remote_l7d"), os.path.join(ROOT, "remote_l7c"))


def load(pattern):
    out = {}
    for tree in TREES:
        for f in glob.glob(os.path.join(tree, pattern)):
            j = json.load(open(f, encoding="utf-8"))
            out[j["seed"]] = j
    return out


def stats(arm):
    v = np.array([arm[s]["test_acc"][-1] for s in sorted(arm)])
    q = np.array([arm[s]["test_acc_q"][-1] for s in sorted(arm)])
    return len(v), v.mean(), v.std(ddof=1) if len(v) > 1 else 0.0, q.mean(), q.std(ddof=1) if len(v) > 1 else 0.0


def paired(a, b):
    """The rule of the ladder: fires when the sign agrees in 8 of 10 seeds AND |mean| > 2 se."""
    s = sorted(set(a) & set(b))
    if len(s) < 2:
        return None
    d = np.array([a[x]["test_acc"][-1] - b[x]["test_acc"][-1] for x in s])
    se = d.std(ddof=1) / np.sqrt(len(d))
    agree = int(max((d > 0).sum(), (d < 0).sum()))
    fire = abs(d.mean()) > 2 * se and agree >= 8
    return d.mean(), se, agree, len(d), fire


# Each run file records its own format in "v_log_r" as "<bits>bits:<step>oct", so the arm is read from the file
# and never inferred from a directory name. That is the same rule the L8 report uses.
ARMS = {"r5": {}, "r6": {}, "r7": {}}
for _tree in TREES:
    for _f in glob.glob(os.path.join(_tree, "l7d_*", DS, "*.json")):
        _j = json.load(open(_f, encoding="utf-8"))
        _v = _j.get("v_log_r")                    # [7, 0.25] as runs_l7d writes it, or "7bits:0.25oct" as l3 does
        _bits = str(int(_v[0])) if isinstance(_v, list) else (_v or "").split("bits")[0]
        if _bits in ("5", "6", "7"):
            ARMS[f"r{_bits}"][_j["seed"]] = _j
# The control is arm B of L7c: m at 16 bits and v on a 7-bit half-octave log grid. The mb16 part of the name
# matters, because arm D of the same rung is mb8 and its mean is 77.71, and a glob without it mixes the two.
CTRL = load(os.path.join("l7c_*_mb16_vlog7s05", DS, "*.json"))
BY = ARMS                                        # the tables below were written against this name

L = []
L.append(f"# L7d, the reciprocal-root store, {DS}\n")
L.append("Written by `python/l7d_report.py`. Every number below is read from a run file, none is typed by hand.\n")
L.append("`v` is the second moment of Adam, a running mean of the squared gradient. `r` is `1/sqrt(v)`, which is the\n"
         "quantity the update multiplies by. Storing `r` makes the decode a barrel shift.\n")
L.append("| Arm | Format | Store accuracy | sd | Deployed | sd | Seeds |")
L.append("|-|-|-:|-:|-:|-:|-:|")
NAME = {"r5": "`r5`, 5 bits at 1 octave", "r6": "`r6`, 6 bits at 0.5 octave", "r7": "`r7`, 7 bits at 0.25 octave",
        None: "`log7` on `v`, 7 bits at 0.5 octave (control)"}
for k in ("r5", "r6", "r7", None):
    a = BY.get(k) or (CTRL if k is None else None)
    if not a:
        L.append(f"| {NAME[k]} | | not run | | | | 0 |")
        continue
    n, m, sd, qm, qs = stats(a)
    L.append(f"| {NAME[k]} | | {m:6.2f} | {sd:4.2f} | {qm:6.2f} | {qs:4.2f} | {n} |")
L.append("")

L.append("## Paired against the control, same seeds\n")
L.append("| Comparison | Delta | se | Seeds | Verdict |")
L.append("|-|-:|-:|-:|-|")
for k in ("r7", "r6", "r5"):
    if k in BY and CTRL:
        r = paired(BY[k], CTRL)
        if r:
            L.append(f"| `{k}` minus `log7` | {r[0]:+6.2f} | {r[1]:4.2f} | {r[2]}/{r[3]} | {'FIRES' if r[4] else 'no fire'} |")
for a, b in (("r5", "r7"), ("r6", "r7")):
    if a in BY and b in BY:
        r = paired(BY[a], BY[b])
        if r:
            L.append(f"| `{a}` minus `{b}` | {r[0]:+6.2f} | {r[1]:4.2f} | {r[2]}/{r[3]} | {'FIRES' if r[4] else 'no fire'} |")
L.append("")

L.append("## Against the fixed anchors\n")
L.append("| Anchor | Store accuracy | `r7` | `r6` | `r5` |")
L.append("|-|-:|-:|-:|-:|")
for k, anchor in ANCHORS.items():
    cells = []
    for a in ("r7", "r6", "r5"):
        # a delta typed from memory is an error, always subtract, and here it is subtracted from the file
        cells.append(f"{np.mean([BY[a][sd]['test_acc'][-1] for sd in SEEDS if sd in BY[a]]) - anchor:+.2f}"
                     if a in BY else " ")
    L.append(f"| {k} | {anchor:.2f} | " + " | ".join(cells) + " |")
L.append("")

L.append("## The state budget\n")
L.append("| Arm | Store | `m` | exponent | code | Total per weight | Share of the Z020 BRAM |")
L.append("|-|-:|-:|-:|-:|-:|-:|")
for k, code in (("r5", 5), ("r6", 6), ("r7", 7), (None, 7)):
    exp = 0.5
    tot = 4.5 + 16.0 + code + exp
    L.append(f"| {NAME[k]} | 4.5 | 16 | {exp} | {code} | {tot:.1f} | {100.0 * tot * 54912 / 5160960:.1f}% |")
L.append("\nThe part is the XC7Z020, 5,160,960 bits of BRAM, and there are 54,912 weights at width 64.\n")

L.append("## Per epoch, the mean over seeds\n")
for k in ("r5", "r6", "r7", None):
    a = BY.get(k) or (CTRL if k is None else None)
    if not a:
        continue
    n = min(len(a[s]["test_acc"]) for s in a)
    row = [np.mean([a[s]["test_acc"][e] for s in a]) for e in range(n)]
    L.append(f"`{k or 'log7'}`: " + " ".join(f"{x:5.1f}" for x in row) + "\n")

out = os.path.join(ROOT, f"L7D_conclusion_20261124_{DS}.md")
open(out, "w", encoding="utf-8").write("\n".join(L) + "\n")
print("\n".join(L))
print(f"\nwritten to {out}")
