"""Rung L8: the rotation, on the contraction axis, before the quantizer.

usage: python runs_l8.py DATASET WIDTH WORKERS ARM CELLS CONFIGS SEEDS [EPOCHS]

  ARM  had0   the control: no rotation. Must reproduce the L7c `log7` number 87.08 on the ruler
       had1   the rotation on the weight-gradient operands only, along the batch axis (arXiv 2509.25149v2)
       had1s  the same, but a PLAIN Hadamard with no random sign vector
       had2   the weight-gradient operands plus the forward activation along the contraction axis K
       hadv   the forward activation ALONE, no weight-gradient rotation. This is the arm that says
              whether the butterfly pays by itself, after `had2` measured the two together at +0.74
       sr0    a control with error compensation switched off, so the block statistics have room to move
       sr1    the same as `sr0`, with the weight-gradient rotation on

Why `sr0` and `sr1` exist. The L7c winner sits 0.84 points under the exact-float residual, so a rotation that
buys less than one point cannot be seen there. With compensation off the gap is about 8 points, so the same
rotation has room to show its size. Every arm keeps the optimizer state at 16-bit `m` and a 7-bit half-octave
`v`, so both blocks stay inside the FP4 discipline of the standing order.

Everything else is the closed L5/L7 configuration:

  forward block 1D along the contraction axis, forward payload round to nearest (ADR-034)
  backward block 16 by 16 tile, backward payload stochastic, backward scale rounded up (ADR-032, ADR-033)
  scale format UE6M2 at amax/6, accumulator 48 bits, no residual tensor, error injected into `m`

Output: out/l8_w<width>_t<tile>_f<fwd>_p<payload>_m<master>[_had<arm>]_mb<B>_vlog<B>s<step>/<dataset>/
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
#        arm      master   rotation   sign vector
ARMS = {"had0": ("ecosr", "0", "1"),
        "had1": ("ecosr", "w", "1"),
        "had1s": ("ecosr", "w", "0"),
        "had2": ("ecosr", "wf", "1"),
        "hadv": ("ecosr", "f", "1"),
        "sr0": ("sr", "0", "1"),
        "sr1": ("sr", "w", "1")}
assert ARM in ARMS, f"unknown L8 arm {ARM}, choose one of {sorted(ARMS)}"
MASTER, HAD, SIGN = ARMS[ARM]

# Every switch is read at import time by l3, so they are set before the import.
os.environ["FPG4_MASTER"] = MASTER
os.environ["FPG4_M_BITS"] = "16"
os.environ["FPG4_V_BITS"] = "0"
os.environ.pop("FPG4_V_LOG_R", None)
os.environ["FPG4_V_LOG"] = "7:0.5"
os.environ["FPG4_HAD"] = HAD
os.environ["FPG4_HAD_SIGN"] = SIGN
os.environ["FPG4_RUNG"] = "L8"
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
    label = f"L8-{letter}"
    path = os.path.join(OUTDIR, f"{label}_{config}_seed{seed}.json")
    if os.path.exists(path):
        return f"skip {label} {config} {seed}"
    t0 = time.time()
    p, h = l3.train_l3(seed, EPOCHS, 128, X, y, Xt, yt, config, label)
    obj = {"cell": label, "config": config, "seed": seed, "arm": ARM, "master": MASTER,
           "had": HAD, "had_sign": SIGN, "m_bits": l3.M_BITS, "v_bits": l3.V_BITS,
           "v_log": l3.V_LOG, "v_log_r": l3.V_LOG_R,
           "fwd": l3.FWD, "fwd_payload": l3.FWD_PAYLOAD, "width": WIDTH, "tile": l3.TILE,
           "scale_rounding": os.environ["FPG4_SCALE_ROUNDING"], **h}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1)
    return (f"done {label} {config} seed {seed}: store {h['test_acc'][-1]:.2f} "
            f"deployed {h['test_acc_q'][-1]:.2f} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    tasks = [(c, cfg, s) for c in CELLS for cfg in CONFIGS for s in SEEDS]
    print(f"L8 arm {ARM} master={MASTER} had={HAD} sign={SIGN} {DS} w{WIDTH} workers {WORKERS} "
          f"tasks {len(tasks)} epochs {EPOCHS} fwd {os.environ['FPG4_FWD']}/{os.environ['FPG4_FWD_PAYLOAD']} "
          f"tile {os.environ['FPG4_TILE']} scale {os.environ['FPG4_SCALE_ROUNDING']}", flush=True)
    t0 = time.time()
    with mp.Pool(WORKERS, initializer=init) as pool:
        for i, msg in enumerate(pool.imap_unordered(work, tasks), 1):
            print(f"[{i}/{len(tasks)}] {time.time() - t0:7.0f} s  {msg}", flush=True)
    print(f"ALL DONE in {(time.time() - t0) / 3600:.2f} h", flush=True)
