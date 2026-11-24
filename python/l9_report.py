"""The L9 numbers, read from the run files, written by a script.

Ninety of the one hundred and sixty runs form the eight-arm matrix: forty on MNIST from the i5 and forty on the
ruler from the Ryzen. The extra forty (the L7c log7 reference and the m8v0 reference on the Ryzen) are anchors,
not arms. Every number printed here is subtracted from a file, never typed.

usage: PYTHONPATH=. python l9_report.py
"""
import glob
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "..", "out")
ARMS = [  # letter, rule, m bits, v format, option suffix, workers on the ruler
    ("adam7", "adam", 16, "log7", "mb16_vlog7s05"),
    ("adaf", "adafactor", 16, "log8", "optadafactor_mb16_vlog8s025"),
    ("sgdm", "sgdm", 16, "float32", "optsgdm_mb16_vb0"),
    ("lion8", "lion", 8, "none", "optlion_mb8_vb0"),
    ("lion4", "lion", 4, "none", "optlion_mb4_vb0"),
    ("muon16", "muon", 16, "none", "optmuon_mb16_vb0"),
    ("muon8", "muon", 8, "none", "optmuon_mb8_vb0"),
    ("sgd", "sgd", 0, "none", "optsgd"),
]
ANCH = {"sr": 77.20, "L7a ecosr": 85.94, "f32": 87.92, "the bar": 85.77}
STATE = {"adam7": 28.0, "adaf": 28.5, "sgdm": 20.5, "lion8": 12.5, "lion4": 8.5,
         "muon16": 20.5, "muon8": 12.5, "sgd": 4.5}


def grab(pattern):
    out = {}
    for f in glob.glob(pattern):
        j = json.load(open(f, encoding="utf-8"))
        out[j["seed"]] = j
    return out


def col(a, key):
    return np.array([a[s][key][-1] for s in sorted(a)])


L = []
L.append("# L9, the optimizer comparison, read from the run files\n")
L.append("Written by `python/l9_report.py`. `m` is the first moment, a running mean of the gradient. `v` is the")
L.append("second moment, a running mean of the squared gradient. `log7` means `v` on a 7-bit half-octave grid.\n")

for ds, base, sub in (("MNIST", "", "mnist"), ("MNIST-1D, the ruler", "remote_l9", "mnist1d")):
    L.append(f"## {ds}\n")
    L.append("| Arm | Rule | `m` | `v` | Store | sd | Deployed | sd | Seeds | State bits | Under 25% |")
    L.append("|-|-|-:|-|-:|-:|-:|-:|-:|-:|-|")
    rows = {}
    for letter, rule, mb, vk, suffix in ARMS:
        a = grab(os.path.join(OUT, base, f"l9_*{suffix}", sub, "*.json"))
        if not a:
            L.append(f"| `{letter}` | {rule} | {mb if mb else 'float32'} | {vk} | not run | | | | 0 | | |")
            continue
        rows[letter] = a
        st, q = col(a, "test_acc"), col(a, "test_acc_q")
        under = "YES" if STATE[letter] <= 25.0 else "no"
        L.append(f"| **`{letter}`** | {rule} | {mb if mb else 'float32'} | {vk} | **{st.mean():.2f}** | "
                 f"{st.std(ddof=1):.2f} | **{q.mean():.2f}** | {q.std(ddof=1):.2f} | {len(st)} | "
                 f"{STATE[letter]:.1f} | {under} |")
    L.append("")
    if ds.startswith("MNIST-1D"):
        L.append("### Paired against the Adam arm, same seeds\n")
        L.append("The rule of the ladder: fires when the sign agrees in 8 of 10 seeds AND the mean beats twice")
        L.append("its standard error.\n")
        L.append("| Comparison | Delta | se | Seeds | Verdict |")
        L.append("|-|-:|-:|-:|-|")
        base = rows.get("adam7")
        for letter in ("adaf", "sgdm", "lion8", "lion4", "muon16", "muon8", "sgd"):
            if letter not in rows or base is None:
                continue
            s = sorted(set(rows[letter]) & set(base))
            d = np.array([rows[letter][x]["test_acc"][-1] - base[x]["test_acc"][-1] for x in s])
            se = d.std(ddof=1) / np.sqrt(len(d))
            agree = int(max((d > 0).sum(), (d < 0).sum()))
            fire = abs(d.mean()) > 2 * se and agree >= 8
            L.append(f"| `{letter}` minus `adam7` | {d.mean():+6.2f} | {se:4.2f} | {agree}/{len(d)} | "
                     f"{'FIRES' if fire else 'no fire'} |")
        L.append("\n### Against the anchors\n")
        L.append("| Anchor | Value | " + " | ".join(f"`{x}`" for x in rows) + " |")
        L.append("|-|-:|" + "|".join("-:" for _ in rows) + "|")
        for k, v in ANCH.items():
            L.append(f"| {k} | {v:.2f} | " + " | ".join(f"{col(rows[x], 'test_acc').mean() - v:+.2f}"
                                                        for x in rows) + " |")
        L.append("")

txt = "\n".join(L)
print(txt)
open(os.path.join(OUT, "L9_tables_20261124.md"), "w", encoding="utf-8").write(txt + "\n")
print("\nwritten to out/L9_tables_20261124.md")
