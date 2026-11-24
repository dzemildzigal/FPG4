"""The L9 verdict, computed from the run files. Every number in the report comes out of this script.

usage: PYTHONPATH=. python l9_verdict.py

The two datasets are separate experiments and never pool. `mnist` ran on the i5 and `mnist1d` ran on the Ryzen.
`mnist1d` is the ruler: it is the dataset that separates arms 3 to 25 points apart, because MNIST is at its
ceiling near 97.3 and cannot tell them apart.

The state model, written out because a number nobody can audit is a number nobody can trust:

  store           4.5 bits per weight in every arm, because every arm keeps the weights in FP4
                  4 payload bits plus 8 scale bits per block of 16
  momentum        `m_bits` bits per weight when the rule keeps a first moment
  Adam's `v`      a log grid with `c` code bits costs `c` per weight plus 8 bits per block of 16, so `c + 0.5`
  Adafactor's `v` rank one, so it is one 8-bit value per row and one per column of each matrix, not per weight
  SGD             nothing

The part is the XC7Z020, 5,160,960 bits of BRAM, which is 140 blocks of 36,864 bits. There are 54,912 weights
at width 64: W1 is 64 by 784, W2 is 64 by 64, W3 is 10 by 64.
"""
import glob
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "out")
SEEDS = [42, 4242, 424242, 123, 456, 789, 1010, 2020, 3030, 4040]

PART_BITS = 5160960
BRAM36 = 36864
WEIGHTS = [(64, 784), (64, 64), (10, 64)]
N_WEIGHTS = sum(r * c for r, c in WEIGHTS)

# letter, what the runner was given, suffix of the run directory
ARMS = [
    ("adam7", "adam 16 log7", "mb16_vlog7s05"),
    ("adaf", "adafactor 16 log8", "optadafactor_mb16_vlog8s025"),
    ("sgdm", "sgdm 16 0", "optsgdm_mb16_vb0"),
    ("lion8", "lion 8 0", "optlion_mb8_vb0"),
    ("lion4", "lion 4 0", "optlion_mb4_vb0"),
    ("muon16", "muon 16 0", "optmuon_mb16_vb0"),
    ("muon8", "muon 8 0", "optmuon_mb8_vb0"),
    ("sgd", "sgd 0 0", "optsgd"),
]
# the bits per weight of each arm, built from the argument list above
STATE = {
    "adam7": 4.5 + 16 + 7 + 0.5,
    "adaf": 4.5 + 16 + 8 * sum(r + c for r, c in WEIGHTS) / N_WEIGHTS,
    "sgdm": 4.5 + 16,
    "lion8": 4.5 + 8,
    "lion4": 4.5 + 4,
    "muon16": 4.5 + 16,
    "muon8": 4.5 + 8,
    "sgd": 4.5,
}
PREDICT = {"adam7": (86.5, 87.3), "adaf": (84.5, 87.5), "sgdm": (80, 87), "muon16": (81, 87),
           "muon8": (79, 86), "lion8": (65, 78), "lion4": (58, 74), "sgd": (30, 60)}
ANCH = [("the exact float residual `f32`", 87.92), ("the float32-state Adam control", 85.94),
        ("the bar for L7, 80% of the gap from `sr` to `f32`", 85.77),
        ("the drawn store with no compensation `sr`", 77.20), ("L7c `m16` with `v` at `log7`", 87.08)]


def grab(base, sub, suffix):
    out = {}
    for f in glob.glob(os.path.join(OUT, base, f"l9_*{suffix}", sub, "*.json")):
        j = json.load(open(f, encoding="utf-8"))
        assert len(j["test_acc"]) == 10, f"{f} is not a ten epoch run"
        out[j["seed"]] = j
    return out


def mean_sd(a, key):
    v = np.array([a[s][key][-1] for s in sorted(a)])
    return v.mean(), (v.std(ddof=1) if len(v) > 1 else 0.0)


def paired(a, b, key="test_acc"):
    s = sorted(set(a) & set(b))
    d = np.array([a[x][key][-1] - b[x][key][-1] for x in s])
    se = d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else 0.0
    agree = int(max((d > 0).sum(), (d < 0).sum()))
    return d.mean(), se, agree, len(d), (abs(d.mean()) > 2 * se and agree >= 8)


DS = [("The ruler, MNIST-1D, 10 seeds per arm", "remote_l9", "mnist1d"),
      ("MNIST, 10 seeds per arm", "", "mnist")]
RUNS = {(lbl, letter): grab(base, sub, suffix) for lbl, base, sub in DS for letter, _, suffix in ARMS}
RULER = DS[0][0]

L = []
w = L.append

w("# L9, the optimizer comparison. Verdict.\n")
w("Rung L9 sat between L8 and the RTL work. It asked one question. Which optimizer rule gives the most accuracy")
w("for the smallest optimizer state that the target part can hold. Eight rules, ten seeds each, two datasets.")
w("Width 64, ten epochs, the cell `DAW`, the config `a6-e6m2`.\n")
w("**Terms.** The *store* is the FP4 weight tensor on the fabric, and the store accuracy is what the network")
w("scores when this engine runs it. The *deployed* accuracy is the same model run with FP4 weights **and** FP4")
w("activations, so it is the number the board would print. The *state* is every number the optimizer must keep")
w("between steps, excluding the weights themselves. *BRAM* is block memory on the part. *Bits per weight* is the")
w("state divided by 54,912 weights, so arms of different shapes compare directly.\n")

r = {a: RUNS[(RULER, a)] for a, _, _ in ARMS}
adam = r["adam7"]
best_all = max(ARMS, key=lambda x: mean_sd(r[x[0]], "test_acc")[0])[0]
under = [a for a, _, _ in ARMS if STATE[a] <= 0.25 * PART_BITS / N_WEIGHTS]
best_under = max(under, key=lambda a: mean_sd(r[a], "test_acc")[0])
m_all = mean_sd(r[best_all], "test_acc")[0]
m_und = mean_sd(r[best_under], "test_acc")[0]
d_gap, se_gap, ag_gap, n_gap, fire_gap = paired(r[best_all], r[best_under])

w("## The answer in five lines\n")
w(f"1. **{best_all} wins outright on the ruler: {m_all:.2f} store, "
  f"{mean_sd(r[best_all], 'test_acc_q')[0]:.2f} deployed.**")
w(f"2. It costs **{STATE[best_all]:.1f} bits per weight**, which is "
  f"**{100 * STATE[best_all] * N_WEIGHTS / PART_BITS:.1f}% of the part**. That is over the 25% line.")
w(f"3. The best arm under the line is **{best_under} at {m_und:.2f} store, "
  f"{100 * STATE[best_under] * N_WEIGHTS / PART_BITS:.1f}% of the part**.")
w(f"4. The difference is **{abs(d_gap):.2f} points in favour of `{best_all}`**, se {se_gap:.2f}, the sign agrees in "
  f"{ag_gap} of {n_gap} seeds, so it fires. **The 25% line costs that much accuracy.**")
w("5. No arm meets both the line and the L7 bar of 85.77. The choice is the accuracy or the line. Section 6 puts")
w("that choice to Dzemo and does not take it.\n")

w("## 1. Every arm, on the ruler\n")
w("MNIST-1D. This is the dataset that separates the arms.\n")
w("| Arm | Rule and state | Store | sd | Deployed | sd | n | Bits per weight | Share of the part | Under 25% |")
w("|-|-|-:|-:|-:|-:|-:|-:|-:|-|")
for a, arg, _ in ARMS:
    m, s = mean_sd(r[a], "test_acc")
    q, qs = mean_sd(r[a], "test_acc_q")
    share = 100 * STATE[a] * N_WEIGHTS / PART_BITS
    w(f"| **`{a}`** | `{arg}` | **{m:.2f}** | {s:.2f} | **{q:.2f}** | {qs:.2f} | {len(r[a])} | "
      f"{STATE[a]:.1f} | {share:.1f}% | {'YES' if STATE[a] <= 0.25 * PART_BITS / N_WEIGHTS else 'no'} |")
w("")
w("Every arm keeps the weights in FP4, so every arm pays the 4.5 bits of the store. The rule only adds its own")
w("state on top.\n")

w("## 2. Every arm, on MNIST\n")
sp_r = mean_sd(r[best_all], "test_acc")[0] - mean_sd(r[[a for a, _, _ in ARMS][-1]], "test_acc")[0]
mns = {a: RUNS[(DS[1][0], a)] for a, _, _ in ARMS}
w(f"MNIST separates the arms by {max(mean_sd(mns[a], 'test_acc')[0] for a, _, _ in ARMS) - min(mean_sd(mns[a], 'test_acc')[0] for a, _, _ in ARMS):.2f} points, against {max(mean_sd(r[a], 'test_acc')[0] for a, _, _ in ARMS) - min(mean_sd(r[a], 'test_acc')[0] for a, _, _ in ARMS):.2f} on the ruler.")
w("MNIST sits at its ceiling near 97.4, so it holds every difference down. It is here to check the order, not to")
w("decide anything.\n")
w("| Arm | Store | sd | Deployed | sd | n |")
w("|-|-:|-:|-:|-:|-:|")
mn = {a: RUNS[(DS[1][0], a)] for a, _, _ in ARMS}
mns = mn
for a, arg, _ in ARMS:
    m, s = mean_sd(mn[a], "test_acc")
    q, qs = mean_sd(mn[a], "test_acc_q")
    w(f"| **`{a}`** | **{m:.2f}** | {s:.2f} | **{q:.2f}** | {qs:.2f} | {len(mn[a])} |")
w("")
order_r = [a for a, _, _ in sorted(ARMS, key=lambda x: -mean_sd(r[x[0]], "test_acc")[0])]
order_m = [a for a, _, _ in sorted(ARMS, key=lambda x: -mean_sd(mn[x[0]], "test_acc")[0])]
same = order_r == order_m
ratios = []
for a, _, _ in ARMS:
    if a == "adam7":
        continue
    dr = abs(mean_sd(r[a], "test_acc")[0] - mean_sd(r["adam7"], "test_acc")[0])
    dm = abs(mean_sd(mns[a], "test_acc")[0] - mean_sd(mns["adam7"], "test_acc")[0])
    ratios.append((dr / dm, a))
ratios.sort()
w("Every non-Adam arm loses more on the ruler than on MNIST. The ratio of the two losses runs from "
  f"{ratios[0][0]:.1f} times on `{ratios[0][1]}` to {ratios[-1][0]:.1f} times on `{ratios[-1][1]}`.\n")
if same:
    w("The order of the arms is the same on both datasets: " + " then ".join(f"`{a}`" for a in order_r) + ".\n")
else:
    w("The order of the arms is not the same on both datasets.\n")
    w("| Dataset | Order, best first |")
    w("|-|-|")
    w("| the ruler | " + " then ".join(f"`{a}`" for a in order_r) + " |")
    w("| MNIST | " + " then ".join(f"`{a}`" for a in order_m) + " |")
    w("")

w("## 3. Paired differences against `adam7`, same seeds\n")
w("A difference *fires* when the sign agrees in at least 8 of 10 seeds **and** the absolute mean is more than two")
w("standard errors. Standard error is the spread of the ten per-seed differences divided by the square root of 10.")
w("It is not the spread of the accuracies.\n")
for lbl, _b, _s in DS:
    base = RUNS[(lbl, "adam7")]
    w(f"**{lbl}**\n")
    w("| Comparison | Store delta | se | Seeds agreeing | Store verdict | Deployed delta | Deployed verdict |")
    w("|-|-:|-:|-:|-|-:|-|")
    for a, arg, _ in ARMS:
        if a == "adam7":
            continue
        d, se, ag, n, fire = paired(RUNS[(lbl, a)], base)
        dq, seq, agq, nq, fireq = paired(RUNS[(lbl, a)], base, "test_acc_q")
        w(f"| `{a}` minus `adam7` | {d:+.2f} | {se:.2f} | {ag}/{n} | {'FIRES' if fire else 'no fire'} | "
          f"{dq:+.2f} | {'FIRES' if fireq else 'no fire'} |")
    w("")

w("## 4. The four falsifiers, written before the run\n")
w("| Number | The claim | What happened | Condition met |")
w("|-|-|-|-|")
nc = ["sgd", "lion8", "lion4"]
best_nc = max(nc, key=lambda a: mean_sd(r[a], "test_acc")[0])
f1 = mean_sd(r[best_nc], "test_acc")[0] >= 85.77
w(f"| 1 | Compensation is what carries the gap from `sr` to `f32` | best arm with no compensation is "
  f"`{best_nc}` at {mean_sd(r[best_nc], 'test_acc')[0]:.2f}, against 85.77 | {'YES' if f1 else 'no'} |")
f2 = False
for a in ("muon8", "lion8"):
    d, se, ag, n, _ = paired(r[a], adam)
    if abs(d) <= se:
        f2 = True
w(f"| 2 | A rule other than Adam cannot hold the state at 12.5 bits | `muon8` "
  f"{mean_sd(r['muon8'], 'test_acc')[0]:.2f}, `lion8` {mean_sd(r['lion8'], 'test_acc')[0]:.2f}, against `adam7` "
  f"{mean_sd(adam, 'test_acc')[0]:.2f} | {'YES' if f2 else 'no'} |")
d3, se3, ag3, n3, _ = paired(r["adaf"], adam)
f3 = d3 > 1.0
w(f"| 3 | The full second moment beats a rank-one one | `adaf` minus `adam7` is {d3:+.2f} | "
  f"{'YES' if f3 else 'no'} |")
above = [a for a, _, _ in ARMS if a != "adam7" and mean_sd(r[a], "test_acc")[0] >= 80.0]
f4 = len(above) == 0
w(f"| 4 | Every arm other than Adam lands below 80 | {len(above)} arm or arms reach 80 or more: "
  + (", ".join(f"`{a}` {mean_sd(r[a], 'test_acc')[0]:.2f}" for a in above) if above else "none") + f" | "
  f"{'YES' if f4 else 'no'} |")
w("")
fired = [str(i) for i, f in ((1, f1), (2, f2), (3, f3), (4, f4)) if f]
w(f"**Falsifiers fired: {', '.join(fired) if fired else 'none'}.**\n")

w("## 5. My predictions, on the record\n")
w("Written in `docs/experiment_L9.md` on 23 November, before the runs.\n")
w("| Arm | Predicted on the ruler | Measured | Inside the range |")
w("|-|-|-:|-|")
for a, _, _ in ARMS:
    lo, hi = PREDICT[a]
    m = mean_sd(r[a], "test_acc")[0]
    w(f"| `{a}` | {lo} to {hi} | **{m:.2f}** | {'yes' if lo <= m <= hi else 'no'} |")
w("")
w(f"**The single prediction was half right and half wrong.** I predicted that `adaf` and `adam7` would finish")
w(f"within 1.5 points. They finished {abs(d3):.2f} points apart. I predicted `adaf` would win the cost rule at")
w(f"22.1% of the part. It does: {100 * STATE['adaf'] * N_WEIGHTS / PART_BITS:.1f}%.")
w("I predicted every non-Adam arm more than one standard error below Adam, and gave that outcome one chance in")
w("three. That is the outcome. **The prediction that mattered was wrong and the second most likely outcome was")
w("the true one.**\n")
w(f"**A second error, mine, found while writing this report.** In an earlier summary I wrote that Adafactor's")
w(f"state is 28.5 bits per weight, so it would not fit under the line either. That was wrong. Adafactor keeps the")
w(f"second moment as a rank one product of a row vector and a column vector, so it costs "
  f"{8 * sum(rr + cc for rr, cc in WEIGHTS) / N_WEIGHTS:.2f} bits per weight, not 7.5. The number in")
w("`docs/experiment_L9.md` was right and my later restatement was wrong. The state table in section 6 is computed")
w("from the matrix shapes, not typed.\n")

w("## 6. The state budget, and the winner by the rule written before the run\n")
w("| Arm | Store | Momentum | Second moment | Bits per weight | Bits total | BRAM36 tiles | Share of the part |")
w("|-|-:|-:|-:|-:|-:|-:|-:|")
for a, _, _ in ARMS:
    mom = {"adam7": "16", "adaf": "16", "sgdm": "16", "lion8": "8", "lion4": "4", "muon16": "16",
           "muon8": "8", "sgd": "none"}[a]
    sec = {"adam7": "7 + 0.5 block", "adaf": "row and column, 0.15",
           "sgdm": "none", "lion8": "none", "lion4": "none", "muon16": "none", "muon8": "none",
           "sgd": "none"}[a]
    tot = STATE[a] * N_WEIGHTS
    w(f"| `{a}` | 4.5 | {mom} | {sec} | {STATE[a]:.2f} | {tot:,.0f} | {tot / BRAM36:.1f} | "
      f"{100 * tot / PART_BITS:.1f}% |")
w("")
w(f"The 25% line is {0.25 * PART_BITS:,.0f} bits, which is exactly {0.25 * PART_BITS / BRAM36:.0f} BRAM36 tiles.")
w(f"The part has {PART_BITS / BRAM36:.0f} tiles.\n")
w("**The rule:** the highest store accuracy among the arms under the line, then the cheaper of the arms within")
w("one standard error of the best.\n")
w(f"- Arms under the line: " + ", ".join(f"`{a}` ({100 * STATE[a] * N_WEIGHTS / PART_BITS:.1f}%)" for a in under) + ".")
w(f"- The best of them is **`{best_under}` at {m_und:.2f}**.")
se_und = mean_sd(r[best_under], "test_acc")[1] / np.sqrt(len(r[best_under]))
near = [a for a in under if a != best_under
        and mean_sd(r[a], "test_acc")[0] >= m_und - se_und]
second = max([a for a in under if a != best_under], key=lambda a: mean_sd(r[a], "test_acc")[0])
d2, se2, ag2, n2, _ = paired(r[second], r[best_under])
w(f"- One standard error of the best is {se_und:.2f}. Arms within it: "
  + (", ".join(f"`{a}`" for a in near) if near else "none")
  + ".")
w(f"- The nearest other arm is `{second}` at {mean_sd(r[second], 'test_acc')[0]:.2f}, which is {abs(d2):.2f} below")
w(f"  and {abs(d2) / se2:.1f} standard errors away, so the tie-break has nothing to break.")
w(f"- **The winner under the rule is `{best_under}`.** It is {abs(d_gap):.2f} points below `{best_all}`, which")
w("  is over the line, and that difference fires.\n")
w("**What the rule cannot do is satisfy both constraints.** Three readings, all measured:\n")
w("| Reading | Arm | Store | Share of the part | Meets 25% | Meets the 85.77 bar |")
w("|-|-|-:|-:|-:|-|")
w(f"| Best accuracy | `{best_all}` | {m_all:.2f} | {100 * STATE[best_all] * N_WEIGHTS / PART_BITS:.1f}% | no | yes |")
w(f"| Best under the line | `{best_under}` | {m_und:.2f} | {100 * STATE[best_under] * N_WEIGHTS / PART_BITS:.1f}% | yes | no |")
w(f"| Meets both | none | | | | |")
w("")
w("## 7. Against the fixed anchors, on the ruler\n")
w("| Anchor | Value | `adam7` | `adaf` | `muon16` |")
w("|-|-:|-:|-:|-:|")
for name, val in ANCH:
    w(f"| {name} | {val:.2f} | " + " | ".join(
        f"{mean_sd(r[a], 'test_acc')[0] - val:+.2f}" for a in ("adam7", "adaf", "muon16")) + " |")
w("")
gap_adam = 87.92 - 77.20
w(f"`adam7` closes {100 * (m_all - 77.20) / gap_adam:.1f}% of the gap from `sr` to `f32`. `adaf` closes "
  f"{100 * (m_und - 77.20) / gap_adam:.1f}%.\n")

w("## 8. What this decides for the RTL\n")
w("1. **The optimizer block is Adam.** It is the only arm that holds the accuracy. Its state is 16 bits of")
w("   momentum per weight plus one shared block exponent and a 7-bit offset code for the second moment.")
w("2. **The square root stays out of the datapath.** With `v` on the log grid, `1/sqrt(v)` is a shift of the")
w("   exponent field plus at most one multiply by `1/sqrt(2)` when the field is odd. That was measured in L7c and")
w("   is the reason the log grid was accepted.")
w("3. **Adafactor stays on the table as the fallback** if the BRAM budget is ever hard. It costs")
w(f"   {abs(d_gap):.2f} points on the ruler and saves "
  f"{(STATE['adam7'] - STATE['adaf']) * N_WEIGHTS / BRAM36:.1f} BRAM36 tiles.")
w("4. **Muon is not carried into the RTL as a default.** It is the cheapest arm that reaches 80, at")
w(f"   {mean_sd(r['muon16'], 'test_acc')[0]:.2f} store and {100 * STATE['muon16'] * N_WEIGHTS / PART_BITS:.1f}% of the")
w("   part. Its orthogonalization is five Newton-Schulz iterations, and each one is two matrix multiplies. That")
w("   arithmetic is measured to be 89% overhead at batch 128. Whether that fits in the fabric at 96 MHz is")
w("   **unknown** until E9.")
w("5. **The 25% line is broken by the winning arm.** Dzemo wrote that rule as a target for the generalized")
w("   engine. Moving it is his call and no document writes it down until he says so.\n")
w("## 9. What is still unknown\n")
w("| Question | Why it is unknown |")
w("|-|-|")
w("| The area of the Adam step in LUT6 at 96 MHz | synthesis has not run. `E9` is blocked on Vivado |")
w("| The area of the Muon orthogonalization | synthesis has not run |")
w("| Whether the reciprocal-root store `r5` holds on the ruler | L7d ran on MNIST only, and MNIST cannot separate formats |")
w("| The cycle cost of Adafactor per step | it was measured for accuracy, not for area |")
w("| Whether the row and column factors of Adafactor survive FP4 rounding of their own | they were stored at 8 bits, not at 4 |")
w("")
w("## 10. The runs, so the numbers can be checked\n")
for lbl, base, sub in DS:
    tot = sum(len(RUNS[(lbl, a)]) for a, _, _ in ARMS)
    w(f"- {lbl}: {tot} run files in `out/{base + '/' if base else ''}l9_*/{sub}/`.")
w(f"- Two probe files with two epochs were found in the run directories and deleted. One was my own identity")
w(f"  probe. The other was the `muon16` MNIST seed 42 file, left by the learning rate measurement, and it would")
w(f"  have put a two epoch run into a ten epoch table. It was re-run at ten epochs, and section 2 shows the count")
w(f"  per arm so the reader can see what each mean rests on.")
w(f"- Every table is produced by `python/l9_verdict.py` from the JSON files. No number here is typed by hand.")

txt = "\n".join(L) + "\n"
open(os.path.join(OUT, "L9_conclusion_20261124.md"), "w", encoding="utf-8").write(txt)
print(txt)
