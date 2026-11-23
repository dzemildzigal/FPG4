"""Rung L7b: the error goes into the momentum, and the momentum has a stored width.

usage: python runs_l7c.py DATASET WIDTH WORKERS ARM MB VK CELLS CONFIGS SEEDS [EPOCHS]

  ARM  eco   = nearest store code, error injected into m (arXiv 2601.22101v1 Algorithm 3)
       ecosr = drawn store code, error injected into m
  MB   width of the first moment m, in bits. 0 = float32, which is the L7a control
  VK   format of the second moment v. 0 = float32, 4/8/16 = the linear grid of L7b,
       log7 = 7 offset bits at half an octave under a shared block exponent,
       log8 = 8 offset bits at a quarter octave (ADR-037, the L7c candidates)

Everything else is held at the closed L5 configuration, so the ONLY difference between an L7 arm and the L6
`sr` arm is that the error is carried in the momentum instead of being dropped:

  forward block 1D along the contraction axis, forward payload round to nearest (ADR-034)
  backward block 16 by 16 tile, backward payload stochastic, backward scale rounded up (ADR-032, ADR-033)
  scale format UE6M2 at amax/6, accumulator 48 bits, no residual tensor

The state format is one block of 16 along axis 0 with one scale per block, and the payload covers +-amax
exactly, so nothing clips. docs/experiment_L7b.md section 3 has the formulas.

Output: l3.OUT, which is out/l7c_w<width>_t<tile>_f<fwd>_p<payload>_m<arm>_mb<B>_vlog<B>s<step>/<dataset>/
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
MB = int(sys.argv[5])
VK = sys.argv[6]
CELLS = sys.argv[7].split(",")
CONFIGS = sys.argv[8].split(",")
SEEDS = [int(s) for s in sys.argv[9].split(",")]
EPOCHS = int(sys.argv[10]) if len(sys.argv) > 10 else 10
assert ARM in ("eco", "ecosr"), f"unknown L7 arm {ARM}, choose eco or ecosr"
assert VK in ("0", "4", "8", "16", "log7", "log8"), f"VK must be 0, 4, 8, 16, log7 or log8, got {VK}"

# Every switch is read at import time by l3, so they are set before the import.
os.environ["FPG4_MASTER"] = ARM
os.environ["FPG4_M_BITS"] = str(MB)
if VK.startswith("log"):
    os.environ["FPG4_V_BITS"] = "0"
    os.environ["FPG4_V_LOG"] = {"log7": "7:0.5", "log8": "8:0.25"}[VK]
else:
    os.environ["FPG4_V_BITS"] = VK
os.environ["FPG4_RUNG"] = "L7C"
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
    label = f"L7C-{letter}"
    path = os.path.join(OUTDIR, f"{label}_{config}_seed{seed}.json")
    if os.path.exists(path):
        return f"skip {label} {config} {seed}"
    t0 = time.time()
    p, h = l3.train_l3(seed, EPOCHS, 128, X, y, Xt, yt, config, label)
    obj = {"cell": label, "config": config, "seed": seed, "arm": ARM, "master": ARM,
           "m_bits": l3.M_BITS, "v_bits": l3.V_BITS, "v_log": l3.V_LOG,
           "fwd": l3.FWD, "fwd_payload": l3.FWD_PAYLOAD, "width": WIDTH, "tile": l3.TILE,
           "scale_rounding": os.environ["FPG4_SCALE_ROUNDING"], **h}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1)
    return (f"done {label} {config} seed {seed}: store {h['test_acc'][-1]:.2f} "
            f"deployed {h['test_acc_q'][-1]:.2f} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    tasks = [(c, cfg, s) for c in CELLS for cfg in CONFIGS for s in SEEDS]
    print(f"L7c arm master={ARM} m {MB} bits v {VK} {DS} w{WIDTH} workers {WORKERS} "
          f"tasks {len(tasks)} epochs {EPOCHS} "
          f"fwd {os.environ['FPG4_FWD']}/{os.environ['FPG4_FWD_PAYLOAD']} tile {os.environ['FPG4_TILE']} "
          f"scale {os.environ['FPG4_SCALE_ROUNDING']}", flush=True)
    t0 = time.time()
    with mp.Pool(WORKERS, initializer=init) as pool:
        for i, msg in enumerate(pool.imap_unordered(work, tasks), 1):
            print(f"[{i}/{len(tasks)}] {time.time() - t0:7.0f} s  {msg}", flush=True)
    print(f"ALL DONE in {(time.time() - t0) / 3600:.2f} h", flush=True)
