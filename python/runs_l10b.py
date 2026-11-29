"""Rung L10b: the Adam update in integer arithmetic, to `docs/experiment_L10b.md`.

usage: python runs_l10b.py DATASET WIDTH WORKERS ARM CELLS CONFIGS SEEDS [EPOCHS]

  ARM  flt   the float rule. The harness check, and it must reproduce the L7d `r6` number to the decimal
       int   the integer rule of the specification, FRAC 14 and E_MAX 24

The configuration is EXACTLY the L7d `r6` winner, which is already on disk at store 86.92 and deployed 85.88
for ten seeds. Pinning it is what lets the `int` arm be compared against a control that ran in a different job:

  error compensation into `m`, no residual tensor, `m` at 16 bits, `r` on the 6-bit half-octave grid
  forward block 1D, forward payload round to nearest, backward block 16 by 16, backward payload stochastic,
  backward scale rounded up, UE6M2 at amax/6, no rotation, 48-bit accumulator

Output: out/l10b_w<width>_t<tile>_f<fwd>_p<payload>_m<master>[_intu<FRAC>]_mb<B>_vlogr<B>s<step>/<dataset>/
"""
import json
import multiprocessing as mp
import os
import sys
import time

DS = sys.argv[1]
WIDTH = int(sys.argv[2])
WORKERS = int(sys.argv[3])
ARM = sys.argv[4]
CELLS = sys.argv[5].split(",")
CONFIGS = sys.argv[6].split(",")
SEEDS = [int(s) for s in sys.argv[7].split(",")]
EPOCHS = int(sys.argv[8]) if len(sys.argv) > 8 else 10

ARMS = {"flt": (0, 14, 24), "int": (1, 14, 24)}
assert ARM in ARMS, f"unknown L10b arm {ARM}, choose one of {sorted(ARMS)}"
ON, FRAC, EMAX = ARMS[ARM]

os.environ["FPG4_MASTER"] = "ecosr"
os.environ["FPG4_M_BITS"] = "16"
os.environ["FPG4_V_BITS"] = "0"
os.environ.pop("FPG4_V_LOG", None)
os.environ["FPG4_V_LOG_R"] = "6:0.5"
os.environ["FPG4_HAD"] = "0"
os.environ["FPG4_HAD_SIGN"] = "1"
os.environ["FPG4_RUNG"] = "L10B"
os.environ["FPG4_FWD"] = "1d"
os.environ["FPG4_FWD_PAYLOAD"] = "rtn"
os.environ["FPG4_TILE"] = "16"
os.environ["FPG4_SCALE_ROUNDING"] = "up"
os.environ["FPG4_INTUPD"] = str(ON)
os.environ["FPG4_FRAC"] = str(FRAC)
os.environ["FPG4_EMAX"] = str(EMAX)

SHORT = {"a6e6": "a6-e6m2", "f6e6": "f6-e6m2", "a6e5": "a6-e5m3", "f6e5": "f6-e5m3"}
CONFIGS = [SHORT.get(c, c) for c in CONFIGS]


def init():
    global l3, X, y, Xt, yt, OUTDIR
    sys.argv = ["l3.py", DS, str(EPOCHS), "sr", str(WIDTH)]
    import l3 as _l3
    from train import load_dataset
    l3 = _l3
    # The epoch count is part of the path. Without it a short probe lands in the directory of the ten epoch
    # run, finds the JSON of the same seed and skips. Worse, it can overwrite a ten epoch result with a short
    # one. Found 2026-11-28: a two epoch control returned "done" in zero seconds because of exactly this.
    OUTDIR = l3.OUT if EPOCHS == 10 else l3.OUT + f"_e{EPOCHS}"
    os.makedirs(OUTDIR, exist_ok=True)
    X, y, Xt, yt = load_dataset(DS)


def work(task):
    letter, config, seed = task
    label = f"L10B-{letter}"
    path = os.path.join(OUTDIR, f"{label}_{config}_seed{seed}.json")
    if os.path.exists(path):
        # THE SKIP TEST CHECKS THE EPOCH COUNT, not only the file name. Found 2026-11-29: three two-epoch
        # probe results had been copied into a ten-epoch directory, so a ten-epoch arm skipped those three
        # seeds and reported done with a mixed set of results. A record of the wrong length is not a result
        # for this run, so it is replaced.
        try:
            with open(path, encoding="utf-8") as f:
                have = len(json.load(f).get("test_acc_q") or [])
        except Exception:
            have = -1
        if have == EPOCHS:
            return f"skip {label} {config} {seed}"
        print(f"replacing a {have} epoch record for seed {seed}, this run is {EPOCHS} epochs", flush=True)
    t0 = time.time()
    p, h = l3.train_l3(seed, EPOCHS, 128, X, y, Xt, yt, config, label)
    obj = {"cell": label, "config": config, "seed": seed, "arm": ARM, "intupd": bool(ON),
           "frac": FRAC, "e_max": EMAX, "master": "ecosr", "m_bits": l3.M_BITS,
           "v_log_r": l3.V_LOG_R, "fwd": l3.FWD, "fwd_payload": l3.FWD_PAYLOAD,
           "width": WIDTH, "tile": l3.TILE, "scale_rounding": os.environ["FPG4_SCALE_ROUNDING"], **h}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1)
    return (f"done {label} {config} seed {seed}: store {h['test_acc'][-1]:.2f} "
            f"deployed {h['test_acc_q'][-1]:.2f} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    tasks = [(c, cfg, s) for c in CELLS for cfg in CONFIGS for s in SEEDS]
    print(f"L10b arm {ARM} intupd={ON} frac={FRAC} e_max={EMAX} {DS} w{WIDTH} workers {WORKERS} "
          f"tasks {len(tasks)} epochs {EPOCHS}", flush=True)
    t0 = time.time()
    with mp.Pool(WORKERS, initializer=init) as pool:
        for i, msg in enumerate(pool.imap_unordered(work, tasks), 1):
            print(f"[{i}/{len(tasks)}] {time.time() - t0:7.0f} s  {msg}", flush=True)
    print(f"ALL DONE in {(time.time() - t0) / 3600:.2f} h", flush=True)
