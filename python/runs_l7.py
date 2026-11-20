"""Rung L7a: the rounding error that the FP4 grid cannot hold goes into the momentum, and nowhere else.

usage: python runs_l7.py DATASET WIDTH WORKERS ARM CELLS CONFIGS SEEDS [EPOCHS]

  ARM  eco   = nearest store code, error injected into m (arXiv 2601.22101v1 Algorithm 3)
       ecosr = drawn store code, error injected into m

Everything else is held at the closed L5 configuration, so the ONLY difference between an L7 arm and the L6
`sr` arm is that the error is carried in the momentum instead of being dropped:

  forward block 1D along the contraction axis, forward payload round to nearest (ADR-034)
  backward block 16 by 16 tile, backward payload stochastic, backward scale rounded up (ADR-032, ADR-033)
  scale format UE6M2 at amax/6, accumulator 48 bits, optimizer Adam in float32, no residual tensor

Output: l3.OUT, which is out/l7_w<width>_t<tile>_f<fwd>_p<payload>_m<arm>/<dataset>/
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
assert ARM in ("eco", "ecosr"), f"unknown L7 arm {ARM}, choose eco or ecosr"

# Every switch is read at import time by l3, so they are set before the import.
os.environ["FPG4_MASTER"] = ARM
os.environ["FPG4_RUNG"] = "L7"
os.environ["FPG4_FWD"] = "1d"
os.environ["FPG4_FWD_PAYLOAD"] = "rtn"
os.environ["FPG4_TILE"] = "16"
os.environ.setdefault("FPG4_SCALE_ROUNDING", "up")

SHORT = {"a6e6": "a6-e6m2", "f6e6": "f6-e6m2", "a6e5": "a6-e5m3", "f6e5": "f6-e5m3"}
CONFIGS = [SHORT.get(c, c) for c in CONFIGS]


def init():
    global l3, X, y, Xt, yt, OUTDIR
    sys.argv = ["l3.py", DS, str(EPOCHS), "sr", str(WIDTH)]
    import l3 as _l3
    from train import load_dataset
    l3 = _l3
    OUTDIR = l3.OUT
    os.makedirs(OUTDIR, exist_ok=True)
    X, y, Xt, yt = load_dataset(DS)


def work(task):
    letter, config, seed = task
    label = f"L7-{letter}"
    path = os.path.join(OUTDIR, f"{label}_{config}_seed{seed}.json")
    if os.path.exists(path):
        return f"skip {label} {config} {seed}"
    t0 = time.time()
    p, h = l3.train_l3(seed, EPOCHS, 128, X, y, Xt, yt, config, label)
    obj = {"cell": label, "config": config, "seed": seed, "arm": ARM, "master": ARM,
           "fwd": l3.FWD, "fwd_payload": l3.FWD_PAYLOAD, "width": WIDTH, "tile": l3.TILE,
           "scale_rounding": os.environ["FPG4_SCALE_ROUNDING"], **h}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1)
    return (f"done {label} {config} seed {seed}: store {h['test_acc'][-1]:.2f} "
            f"deployed {h['test_acc_q'][-1]:.2f} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    tasks = [(c, cfg, s) for c in CELLS for cfg in CONFIGS for s in SEEDS]
    print(f"L7a arm master={ARM} {DS} w{WIDTH} workers {WORKERS} tasks {len(tasks)} epochs {EPOCHS} "
          f"fwd {os.environ['FPG4_FWD']}/{os.environ['FPG4_FWD_PAYLOAD']} tile {os.environ['FPG4_TILE']} "
          f"scale {os.environ['FPG4_SCALE_ROUNDING']}", flush=True)
    t0 = time.time()
    with mp.Pool(WORKERS, initializer=init) as pool:
        for i, msg in enumerate(pool.imap_unordered(work, tasks), 1):
            print(f"[{i}/{len(tasks)}] {time.time() - t0:7.0f} s  {msg}", flush=True)
    print(f"ALL DONE in {(time.time() - t0) / 3600:.2f} h", flush=True)
