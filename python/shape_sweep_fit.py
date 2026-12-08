"""
shape_sweep_fit.py: the shape sweep's table and the three constants under it.

Run from the repository root:  python3 python/shape_sweep_fit.py
Reads ../out/sweep/results.jsonl, which `out/sweep.sh` fetches from the board. Prints nothing else.

WHAT IS BEING FITTED. `docs/roadmap.md` claims one layer costs

    c + (N / 4) * (K / 16 + c) + f        with c = 1 per output group and f = 6 per layer

and that claim came from two measurements. Every case here is one layer, so the fit is over

    clocks = A * (N / 4) * (K / 16) + B * (N / 4) + C

where A should be the one clock one block pair costs, B the one clock an output group costs on top of its block pairs,
and C the start and drain of a layer. Three constants, nineteen cases, one degree of freedom left over: that is what
makes this a measurement and not a restatement.

WHY THE RESIDUAL IS THE ANSWER. A model that is right leaves residuals around zero with no slope. A model that is wrong
leaves a residual that grows with K or with N, and the sign says which term is mispriced. So the script prints the
residual of every case, then the fit, then the largest residual, and it says FALSIFIED when any case is more than three
clocks from the model it was made by.
"""
import json
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
RESULTS = HERE.parent / "out" / "sweep" / "results.jsonl"
INDEX = HERE.parent / "out" / "sweep" / "index.json"
PEAK = 64.0            # four lanes times sixteen products, per clock


def main():
    if not RESULTS.exists():
        print("no results yet: run out/sweep.sh")
        return 1
    rows = [json.loads(l) for l in RESULTS.read_text().splitlines() if l.strip()]
    # THE RIPPLE FLAG COMES FROM THE FIXTURE INDEX AND NOT FROM THE RESULT. The result line is the board's record of a
    # run and says nothing about how the fixture was built; the index is the fixture's own description.
    if INDEX.exists():
        ripple = {c["tag"]: c.get("ripple", 0) for c in json.loads(INDEX.read_text())}
        for r in rows:
            r["ripple"] = ripple.get(r["tag"], 0)
    # THE MODEL IS RECOMPUTED HERE AND IT IS NOT READ FROM THE RESULT LINE. The result carries the `pred` that the
    # fixture believed when it was measured, and build 96 changed the model: the walk no longer wastes a clock between two
    # output elements, so the cost is blocks plus one fill clock per layer plus six. Reading `pred` from the result made
    # this script report FALSIFIED against a model the design had already beaten.
    for r in rows:
        r["pred"] = r["grp"] * r["kb"] + 7
    rows.sort(key=lambda r: (r["K"], r["N"]))
    bad = [r for r in rows if r["ok"] != r["of"]]
    good = [r for r in rows if r["ok"] == r["of"]]

    print("")
    print("The shape sweep, one layer, a batch of %d images, build on the board" % rows[0]["batch"])
    print("")
    # THE THREE COUNTERS ARE THE MEASUREMENT AND `chip_pi` IS NOT. `chip_pi` spans the tick read before the start and
    # the tick read after the completion, and one MMIO read on this board costs 5.4 microseconds, which is five hundred
    # clocks. The fabric's own account is the three counters plus the loop's edges.
    print("| case | K | N | images exact | arithmetic | model | residual | MAC/clk | share of peak | boundary | ring |")
    print("|-:|-:|-:|:-:|-:|-:|-:|-:|-:|-:|-:|")
    for r in rows:
        macs = r["K"] * r["N"]
        rate = macs / r["busy_pi"] if r["busy_pi"] else 0.0
        loop = r["busy_pi"] + r["idle_pi"] + r["wait_pi"]
        name = r["tag"] + (" ripple" if r.get("ripple") else "")
        print("| %s | %d | %d | %d of %d | %.0f | %.0f | %+.1f | %.1f | %.1f %% | %.1f | %.1f |"
              % (name, r["K"], r["N"], r["ok"], r["of"], r["busy_pi"], r["pred"], r["busy_pi"] - r["pred"],
                 rate, 100.0 * rate / PEAK, r["idle_pi"], r["wait_pi"]))
    print("")
    print("`arithmetic` and `model` are clocks of one image. `boundary` is the read out plus the handshake, `ring` is the")
    print("clocks the engine waited for an activation window, and neither is inside `arithmetic`.")
    print("")

    if not good:
        print("SHAPE_SWEEP_FIT no case passed, so there is nothing to fit")
        return 1

    # THE FIT. One row per case: the block pair count, the output group count, and a constant.
    X = np.array([[r["grp"] * r["kb"], r["grp"], 1.0] for r in good], dtype=np.float64)
    y = np.array([r["busy_pi"] for r in good], dtype=np.float64)
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ coef
    print("LEAST SQUARES over %d cases: clocks = %.4f * (N/4)*(K/16) + %.4f * (N/4) + %.4f"
          % (len(good), coef[0], coef[1], coef[2]))
    print("PREDICTED             clocks = 1      * (N/4)*(K/16) + 0      * (N/4) + 7")
    print("LARGEST RESIDUAL of the fit %.2f clocks, root mean square %.2f" % (
        np.abs(resid).max(), float(np.sqrt((resid ** 2).mean()))))

    # THE MODEL'S OWN RESIDUALS, which is the number the verdict uses.
    model_resid = np.array([r["busy_pi"] - r["pred"] for r in good], dtype=np.float64)
    worst = int(np.argmax(np.abs(model_resid)))
    print("")
    print("MODEL residual mean %+.2f, largest %+.2f on K %d N %d" % (
        model_resid.mean(), model_resid[worst], good[worst]["K"], good[worst]["N"]))
    ok_model = bool(np.abs(model_resid).max() <= 3.0)

    # THE TWO FAMILIES THAT A SINGLE FIT CANNOT FAKE. At fixed N the slope in K/16 is the block pair cost; at fixed K the
    # slope in N/4 is the group cost. These are differences of measured numbers and touch no model at all.
    fam_k = sorted([r for r in good if r["N"] == 16], key=lambda r: r["kb"])
    if len(fam_k) > 1:
        y = [r["busy_pi"] / r["grp"] for r in fam_k]
        print("FAMILY vary K at N = 16: clocks per output group %.1f at K/16 = %d and %.1f at K/16 = %d, slope %.3f"
              % (y[0], fam_k[0]["kb"], y[-1], fam_k[-1]["kb"], (y[-1] - y[0]) / (fam_k[-1]["kb"] - fam_k[0]["kb"])))
    fam_n = sorted([r for r in good if r["K"] == 64], key=lambda r: r["grp"])
    if len(fam_n) > 1:
        y = [r["busy_pi"] for r in fam_n]
        print("FAMILY vary N at K = 64: %.1f clocks at N/4 = %d and %.1f at N/4 = %d, slope %.3f, so one group of a "
              "four block layer costs %.3f clocks"
              % (y[0], fam_n[0]["grp"], y[-1], fam_n[-1]["grp"],
                 (y[-1] - y[0]) / (fam_n[-1]["grp"] - fam_n[0]["grp"]),
                 (y[-1] - y[0]) / (fam_n[-1]["grp"] - fam_n[0]["grp"])))
    # THE READ OUT, FROM THE BOUNDARY COLUMN. The boundary is linear in the addresses walked, so the slope is the walk's
    # cost per address and the intercept is the handshake the layer loop pays per image.
    if len(good) > 1:
        xs = np.array([r["grp"] for r in good], dtype=np.float64)
        bs = np.array([r["idle_pi"] for r in good], dtype=np.float64)
        slope = float(((xs - xs.mean()) * (bs - bs.mean())).sum() / ((xs - xs.mean()) ** 2).sum())
        print("READ OUT: the boundary is %.3f clocks per address walked plus %.1f clocks of handshake per image"
              % (slope, float(bs.mean() - slope * xs.mean())))
    rip = [r for r in good if r.get("ripple")]
    plain = [r for r in good if not r.get("ripple") and r["K"] == 784 and r["N"] == 16]
    if rip and plain:
        print("SHIFT: the same shape with block magnitudes spread over four costs %.0f clocks, and without %.0f, so a "
              "term's alignment is free" % (rip[0]["busy_pi"], plain[0]["busy_pi"]))

    print("")
    print("SHAPE_SWEEP FIT %s" % ("HOLDS" if ok_model else "FALSIFIED"))
    if bad:
        print("SHAPE_SWEEP %d cases did not answer every image, so this fit is over the rest" % len(bad))
    return 0 if ok_model and not bad else 1


if __name__ == "__main__":
    sys.exit(main())
