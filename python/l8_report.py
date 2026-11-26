"""The L8 numbers, read from the run files, written by a script.

Groups every run file by the arm recorded inside it, so the directory layout cannot mislead the table. Writes
the store and deployed means, the paired comparisons against the control of the same master, and the headroom.

usage: PYTHONPATH=. python l8_report.py [mnist|mnist1d]
"""
import glob
import json
import os
import sys

import numpy as np

DS = sys.argv[1] if len(sys.argv) > 1 else "mnist1d"
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "out")
SEEDS = [42, 4242, 424242, 123, 456, 789, 1010, 2020, 3030, 4040]
PAIRS = [("had1", "had0"), ("had1s", "had0"), ("had1s", "had1"), ("had2", "had0"),
         ("had2", "had1"),
    ("hadv", "had0"),
    ("hadv", "had1"),
    ("hadv", "had2"), ("sr1", "sr0")]
MEANING = {"had0": "no rotation, the control of the final configuration",
           "had1": "rotation on the weight-gradient operands",
           "had1s": "the same, plain Hadamard, no random sign",
           "had2": "plus the forward activation along K",
           "sr0": "no rotation, error compensation off",
           "sr1": "rotation on the weight-gradient operands, compensation off"}

ARM = {}
for f in glob.glob(os.path.join(ROOT, "l8_*", DS, "*.json")) + \
        glob.glob(os.path.join(ROOT, "remote_l8", "l8_*", DS, "*.json")):
    j = json.load(open(f, encoding="utf-8"))
    if len(j["test_acc"]) < 10:
        continue                                        # a probe is not a run
    ARM.setdefault(j["arm"], {})[j["seed"]] = j

L = [f"# L8, the rotation, {DS}\n",
     "Written by `python/l8_report.py` from the run files. `had0` is the control. The ruler's exact-float residual\n"
     "is 87.92, so the final configuration has 0.84 points of headroom there and a smaller number is not a fault.\n"]

# `test_acc` is measured with a float forward and no rotation. Arms `had0`, `had1` and `had1s` leave the forward
# on the unrotated basis, so the number means what it means everywhere else in the ladder. Arm `had2` rotates the
# forward activation, so its weights live in a basis that the float forward does not enter, and `test_acc` reads
# chance level. That is not a fault of the run and it is not a result: the store column simply does not apply.
# `hadv` has the same defect as `had2`: it trains the weights into the rotated basis while `test_acc` runs a
# float forward with no rotation, so that column reads chance level. Only `test_acc_q` compares it.
STORE_OK = {"had2": False, "hadv": False}

L.append("| Arm | What it is | Store | sd | Deployed | sd | Seeds |")
L.append("|-|-|-:|-:|-:|-:|-:|")
for a in ("had0", "had1", "had1s", "had2", "sr0", "sr1"):
    if a not in ARM:
        L.append(f"| `{a}` | {MEANING[a]} | not run | | | | 0 |")
        continue
    d = ARM[a]
    st = np.array([d[s]["test_acc"][-1] for s in sorted(d)])
    q = np.array([d[s]["test_acc_q"][-1] for s in sorted(d)])
    sm = (f"**{st.mean():.2f}**", f"{st.std(ddof=1):.2f}") if STORE_OK.get(a, True) else ("not comparable", "see below")
    L.append(f"| `{a}` | {MEANING[a]} | {sm[0]} | {sm[1]} | {q.mean():.2f} | "
             f"{q.std(ddof=1):.2f} | {len(st)} |")
L.append("")
L.append("The store number of `had2` is not printed: the float forward does not apply the rotation "
         "that `had2` trains into the weights, so that measurement reads chance level. Only the "
         "deployed column compares `had2` against anything, and the paired table uses it for that arm.")

L.append("## Paired, same seeds\n")
L.append("A comparison fires when the sign agrees in 8 of 10 seeds and the mean beats twice its standard error.\n")
L.append("| Comparison | Delta | se | Seeds | Verdict |")
L.append("|-|-:|-:|-:|-|")
for a, b in PAIRS:
    if a not in ARM or b not in ARM:
        L.append(f"| `{a}` minus `{b}` | | | | not run |")
        continue
    s = sorted(set(ARM[a]) & set(ARM[b]))
    if len(s) < 2:
        L.append(f"| `{a}` minus `{b}` | | | {len(s)} | too few seeds |")
        continue
    key = "test_acc" if (STORE_OK.get(a, True) and STORE_OK.get(b, True)) else "test_acc_q"
    d = np.array([ARM[a][x][key][-1] - ARM[b][x][key][-1] for x in s])
    se = d.std(ddof=1) / np.sqrt(len(d))
    agree = int(max((d > 0).sum(), (d < 0).sum()))
    fire = abs(d.mean()) > 2 * se and agree >= 8
    L.append(f"| `{a}` minus `{b}` | {d.mean():+6.2f} | {se:4.2f} | {agree}/{len(d)} | "
             f"{'FIRES' if fire else 'no fire'}{'' if key == 'test_acc' else ' (deployed)'} |")
L.append("")

L.append("## The headroom, so the size of a gain can be read against the room that exists\n")
L.append("| Anchor | Value | " + " | ".join(f"`{a}`" for a in ("had0", "had1", "had2") if a in ARM) + " |")
L.append("|-|-:|" + "|".join("-:" for a in ("had0", "had1", "had2") if a in ARM) + "|")
if DS == "mnist1d":
    anchors = {"the exact-float residual `f32`": 87.92, "the L7c `log7` winner": 87.08,
               "the L7a control with a float32 state": 85.94, "the bar": 85.77, "`sr`, compensation off": 77.20}
else:
    anchors = {"the exact-float residual `f32`": 97.30, "the L7c `log7` winner": 97.41,
               "the L7a control with a float32 state": 97.20, "the bar": 96.09}
for k, v in anchors.items():
    cells = [f"{np.mean([ARM[a][s]['test_acc'][-1] for s in SEEDS if s in ARM[a]]) - v:+.2f}"
             if STORE_OK.get(a, True) else " " for a in ("had0", "had1", "had2") if a in ARM]
    L.append(f"| {k} | {v:.2f} | " + " | ".join(cells) + " |")
L.append("")

L.append("## Per epoch, the mean over seeds\n")
for a in ("had0", "had1", "had1s", "had2", "sr0", "sr1"):
    if a not in ARM:
        continue
    n = min(len(ARM[a][s]["test_acc"]) for s in ARM[a])
    L.append(f"`{a}`: " + " ".join(f"{np.mean([ARM[a][s]['test_acc'][e] for s in ARM[a]]):5.1f}"
                                   for e in range(n)) + "\n")

out = os.path.join(ROOT, f"L8_tables_20261125_{DS}.md")
open(out, "w", encoding="utf-8").write("\n".join(L) + "\n")
print("\n".join(L))
print(f"\nwritten to {out}")
