"""Rung L10b, the tables. The integer update against the float one, paired on the same seeds.

The control is not re-run. It is the L7d `r6` winner, which used the same configuration and the same seeds,
and it is on disk at store 86.92 on the ruler and 85.88 deployed.

usage: python l10b_report.py [mnist|mnist1d]
"""
import glob
import json
import os
import statistics as st
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "out")
DS = sys.argv[1] if len(sys.argv) > 1 else "mnist1d"
ARMS = {"flt": "the float rule, the control", "int": "the integer rule of the specification"}
DESC = {"flt": "the float rule. The control", "int": "the integer rule, FRAC 14, E_MAX 24"}


def load(patterns, drop=None):
    """`drop` removes a path that belongs to another arm. The int directory is named `..._intu14_mb16_...`,
    and it ALSO matches the float glob `l10b_*_mb16_*`, because a star swallows `_intu14`. That made the
    report compare the int arm against ITSELF and print a delta of exactly 0.00."""
    per = {}
    for pat in patterns:
        for f in glob.glob(pat):
            if drop and drop in f:
                continue
            try:
                d = json.load(open(f, encoding="utf-8"))
            except Exception:
                continue
            if len(d.get("test_acc", [])) < 10:
                continue
            per.setdefault(int(d["seed"]), d)
    return per


def main():
    ints = load([os.path.join(ROOT, f"l10b_*intu*/{DS}/*.json"),
                 os.path.join(ROOT, "remote_l10b", f"l10b_*intu*/{DS}/*.json")])
    flts = load([os.path.join(ROOT, f"l10b_*_mb16_vlogr6s05/{DS}/*.json"),
                 os.path.join(ROOT, "remote_l10b", f"l10b_*_mb16_vlogr6s05/{DS}/*.json")], drop="intu")
    # The L7d `r6` control. Only the directory whose name carries vlogr6s05.
    ctrl = load([os.path.join(ROOT, f"l7d_*vlogr6s05/{DS}/*.json"),
                 os.path.join(ROOT, "remote_l7d", f"*vlogr6s05/{DS}/*.json")])
    arms = {"int": ints}
    if flts:
        arms["flt"] = flts
    else:
        arms["flt"] = ctrl

    out = [f"# L10b, the Adam update in integer arithmetic, {DS}", "",
           "Written by `python/l10b_report.py` from the run files. The `flt` row is the L7d `r6` winner when",
           "the float arm was not re-run, which is the control and carries the same seeds.", "",
           "| Arm | What it is | Store | sd | Deployed | sd | Seeds |", "|-|-|-:|-:|-:|-:|-:|"]
    for a in ("flt", "int"):
        rows = arms.get(a, {})
        if not rows:
            out.append(f"| `{a}` | {DESC[a]} | not run | | | | 0 |")
            continue
        s = [d["test_acc"][-1] for d in rows.values()]
        q = [d["test_acc_q"][-1] for d in rows.values()]
        out.append(f"| `{a}` | {DESC[a]} | **{st.mean(s):.2f}** | {st.stdev(s):.2f} | "
                   f"{st.mean(q):.2f} | {st.stdev(q):.2f} | {len(s)} |")

    out += ["", "## Paired against the float rule, same seeds", "",
            "A comparison fires when the sign agrees in 8 of 10 seeds and the mean beats twice its standard error.",
            "", "| Comparison | Delta | se | Seeds | Verdict |", "|-|-:|-:|-:|-|"]
    base = arms.get("flt", {})
    rows = arms.get("int", {})
    both = sorted(set(rows) & set(base))
    if len(both) >= 5:
        d = [rows[s]["test_acc"][-1] - base[s]["test_acc"][-1] for s in both]
        m, sd = st.mean(d), st.stdev(d)
        se = sd / len(d) ** 0.5
        agree = max(sum(1 for x in d if x > 0), sum(1 for x in d if x < 0))
        fire = agree >= 8 and abs(m) > 2 * se
        out.append(f"| `int` minus `flt` | {m:+.2f} | {se:.2f} | {agree}/{len(d)} | "
                   f"{'FIRES' if fire else 'no fire'} |")
        dq = [rows[s]["test_acc_q"][-1] - base[s]["test_acc_q"][-1] for s in both]
        mq, sdq = st.mean(dq), st.stdev(dq)
        seq = sdq / len(dq) ** 0.5
        aq = max(sum(1 for x in dq if x > 0), sum(1 for x in dq if x < 0))
        out.append(f"| `int` minus `flt`, deployed | {mq:+.2f} | {seq:.2f} | {aq}/{len(dq)} | "
                   f"{'FIRES' if (aq >= 8 and abs(mq) > 2 * seq) else 'no fire'} |")
        out.append("")
        out.append(f"Per seed, store: " + "  ".join(f"{rows[s]['test_acc'][-1]:.1f}/{base[s]['test_acc'][-1]:.1f}"
                                                    for s in both))
    else:
        out.append("| `int` minus `flt` | | | | not enough files |")

    out += ["", "## The counters of the integer path, summed over the run", ""]
    if rows:
        tot = {}
        for d in rows.values():
            for k, v in (d.get("intupd_counters") or {}).items():
                tot[k] = tot.get(k, 0) + v
        if tot:
            out += ["| Counter | Value | What it means |", "|-|-:|-|",
                    f"| clamp hits | {tot.get('clamp', 0)} | a block exponent reached `E_MAX`. Zero means the clamp was never needed |",
                    f"| zero steps | {tot.get('zero_step', 0)} | a step smaller than the last bit. The store draw cannot carry it |",
                    f"| `m` clipped | {tot.get('m_clip', 0)} | a momentum value hit the 16-bit rail |",
                    f"| product overflow | {tot.get('overflow', 0)} | the 37-bit product could not be shifted into range |",
                    f"| injection clamp hits | {tot.get('inj_clamp', 0)} | the injection reached `E_MAX` |",
                    f"| `err` clipped at one payload level | {tot.get('inj_err_clip', 0)} | the injection carried a saturation and not a rounding error. Added 2026-11-27 |"]
        else:
            out.append("No counters in the files.")
    else:
        out.append("Not run.")

    out += ["", "## Per epoch, the mean over seeds", ""]
    for a in ("flt", "int"):
        rr = arms.get(a, {})
        if not rr:
            continue
        n = min(len(d["test_acc"]) for d in rr.values())
        out.append(f"`{a}`:  " + "  ".join(f"{st.mean([d['test_acc'][i] for d in rr.values()]):.1f}"
                                           for i in range(n)))
    out.append("")

    path = os.path.join(ROOT, f"L10b_tables_{DS}.md")
    open(path, "w", encoding="utf-8").write("\n".join(out))
    print("\n".join(out))
    print(f"\nwritten to {path}")


if __name__ == "__main__":
    main()
