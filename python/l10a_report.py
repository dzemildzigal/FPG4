"""Rung L10a, the tables. Reads the run files and compares every arm against the `pcg` control.

The control is not re-run. It is the L8 `had0` arm, which used numpy's generator with the same configuration,
so it is already on disk at 87.08 on the ruler and 97.41 on MNIST.

usage: python l10a_report.py [mnist|mnist1d]
"""
import glob
import json
import os
import statistics as st
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "out")
DS = sys.argv[1] if len(sys.argv) > 1 else "mnist1d"
SEEDS = [42, 4242, 424242, 123, 456, 789, 1010, 2020, 3030, 4040]
ARMS = ["pcg", "xs24", "xs53", "xs24nm", "lfsr24"]
DESC = {"pcg": "numpy PCG64, 53 bits, the control", "xs24": "xorshift64*, high 24 bits",
            "xs24nm": "xorshift64 with NO multiply, high 24 bits",
        "xs53": "xorshift64*, high 53 bits", "lfsr24": "64-bit Galois LFSR, 24 bits per draw"}


def grab(patterns):
    per = {}
    for pat in patterns:
        for f in glob.glob(pat):
            try:
                d = json.load(open(f, encoding="utf-8"))
            except Exception:
                continue
            if len(d.get("test_acc", [])) < 10:
                continue
            arm = d.get("rng") or d.get("arm")
            if arm not in ARMS:
                continue
            per.setdefault(arm, {})[int(d["seed"])] = d
    return per


def main():
    # The L10a runs, and the L8 control, which lives in a differently named directory.
    per = grab([os.path.join(ROOT, f"l10a_*/{DS}/*.json"),
                os.path.join(ROOT, "remote_l10a", f"l10a_*/{DS}/*.json")])
    ctrl = grab([os.path.join(ROOT, f"l8_*_mb16_vlog7s05/{DS}/*.json"),
                 os.path.join(ROOT, "remote_l8", f"l8_*_mb16_vlog7s05/{DS}/*.json")])
    # Only the `had0` control of L8 belongs here, and it is the one with no `_had` in the file name.
    c0 = {}
    for pat in (os.path.join(ROOT, f"l8_*_mb16_vlog7s05/{DS}/*.json"),
                os.path.join(ROOT, "remote_l8", f"l8_*_mb16_vlog7s05/{DS}/*.json")):
        for f in glob.glob(pat):
            if "_had" in os.path.basename(os.path.dirname(os.path.dirname(f))):
                continue
            d = json.load(open(f, encoding="utf-8"))
            if d.get("arm") == "had0" and len(d.get("test_acc", [])) == 10:
                c0[int(d["seed"])] = d
    if c0:
        per["pcg"] = c0

    out = [f"# L10a, the source of the uniform draw, {DS}", "",
           "Written by `python/l10a_report.py` from the run files. The `pcg` row is the L8 `had0` control,",
           "which runs numpy's generator with the same configuration and the same seeds.", ""]
    out.append("| Arm | What it is | Store | sd | Deployed | sd | Seeds |")
    out.append("|-|-|-:|-:|-:|-:|-:|")
    for a in ARMS:
        rows = per.get(a, {})
        if not rows:
            out.append(f"| `{a}` | {DESC[a]} | not run | | | | 0 |")
            continue
        s = [d["test_acc"][-1] for d in rows.values()]
        q = [d["test_acc_q"][-1] for d in rows.values()]
        out.append(f"| `{a}` | {DESC[a]} | **{st.mean(s):.2f}** | {st.stdev(s):.2f} | "
                   f"{st.mean(q):.2f} | {st.stdev(q):.2f} | {len(s)} |")

    out += ["", "## Paired against `pcg`, same seeds", "",
            "A comparison fires when the sign agrees in 8 of 10 seeds and the mean beats twice its standard",
            "error. Store accuracy is the comparison, because it isolates the quantizer and leaves the deployed",
            "forward out of it.", "",
            "| Comparison | Delta | se | Seeds | Verdict |", "|-|-:|-:|-:|-|"]
    base = per.get("pcg", {})
    for a in ARMS[1:]:
        rows = per.get(a, {})
        both = sorted(set(rows) & set(base))
        if len(both) < 5:
            out.append(f"| `{a}` minus `pcg` | | | | not run |")
            continue
        d = [rows[s]["test_acc"][-1] - base[s]["test_acc"][-1] for s in both]
        m, sd = st.mean(d), st.stdev(d)
        se = sd / len(d) ** 0.5
        agree = max(sum(1 for x in d if x > 0), sum(1 for x in d if x < 0))
        fire = agree >= 8 and abs(m) > 2 * se
        out.append(f"| `{a}` minus `pcg` | {m:+.2f} | {se:.2f} | {agree}/{len(d)} | "
                   f"{'FIRES' if fire else 'no fire'} |")

    out += ["", "## The one pair that isolates the width of the draw", ""]
    if "xs24" in per and "xs53" in per and len(set(per["xs24"]) & set(per["xs53"])) >= 5:
        both = sorted(set(per["xs24"]) & set(per["xs53"]))
        d = [per["xs53"][s]["test_acc"][-1] - per["xs24"][s]["test_acc"][-1] for s in both]
        m, sd = st.mean(d), st.stdev(d)
        se = sd / len(d) ** 0.5
        agree = max(sum(1 for x in d if x > 0), sum(1 for x in d if x < 0))
        out.append(f"`xs53` minus `xs24` = **{m:+.2f}**, se {se:.2f}, {agree}/{len(d)}. "
                   f"{'FIRES, the width matters' if (agree >= 8 and abs(m) > 2 * se) else 'No fire: 24 bits is enough.'}")
    else:
        out.append("Not enough files to compare the two widths yet.")

    out += ["", "## Per epoch, the mean over seeds", ""]
    for a in ARMS:
        rows = per.get(a, {})
        if not rows:
            continue
        n = min(len(d["test_acc"]) for d in rows.values())
        line = "  ".join(f"{st.mean([d['test_acc'][i] for d in rows.values()]):.1f}" for i in range(n))
        out.append(f"`{a}`:  {line}")
    out.append("")

    path = os.path.join(ROOT, f"L10a_tables_{DS}.md")
    open(path, "w", encoding="utf-8").write("\n".join(out))
    print("\n".join(out))
    print(f"\nwritten to {path}")


if __name__ == "__main__":
    main()
