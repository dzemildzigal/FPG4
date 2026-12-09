"""Rung L10a: does the source of the uniform draws cost accuracy?

usage: python runs_l10a.py DATASET WIDTH WORKERS ARM CELLS CONFIGS SEEDS [EPOCHS]

  ARM  pcg      numpy PCG64, 53 bits. The control, and the source every rung before L10 used
       xs24     xorshift64*, high 24 bits
       xs53     xorshift64*, high 53 bits
       lfsr24   a 64-bit Galois LFSR, 24 output bits per draw, one bit per step
       lfsr16   the register the fabric carries, `rtl/engine/rng.sv`: 16 bits, one shift per draw

The configuration is EXACTLY the L8 `had0` control, because that arm already carries the `pcg` number on the
ruler at 87.08 and on MNIST at 97.41. Pinning the configuration is what lets the three new arms be compared
against a control that was run in a different job:

  no rotation, forward block 1D along the contraction axis, forward payload round to nearest
  backward block 16 by 16, backward payload stochastic, backward scale rounded up
  scale UE6M2 at amax/6, `m` at 16 bits, `v` on the 7-bit half-octave log grid, no residual tensor
  error compensation into `m`, 48-bit accumulator

`xs53` and `xs24` are the same generator with a different width of the draw, so they answer one question and
not two. `lfsr24` is a different family, and it is the one the hardware costs least.

Output: out/l10a_w<width>_t<tile>_f<fwd>_p<payload>_m<master>_rng<mode>_mb<B>_vlog<B>s<step>/<dataset>/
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

ARMS = ("pcg", "xs24", "xs53", "xs24nm", "lfsr24", "lfsr16")
assert ARM in ARMS, f"unknown L10a arm {ARM}, choose one of {ARMS}"
MASTER, HAD, SIGN = "ecosr", "0", "1"

# Every switch is read at import time by l3, so they are set before the import.
os.environ["FPG4_MASTER"] = MASTER
os.environ["FPG4_M_BITS"] = "16"
os.environ["FPG4_V_BITS"] = "0"
os.environ.pop("FPG4_V_LOG_R", None)
os.environ["FPG4_V_LOG"] = "7:0.5"
os.environ["FPG4_HAD"] = HAD
os.environ["FPG4_HAD_SIGN"] = SIGN
os.environ["FPG4_RUNG"] = "L10A"
os.environ["FPG4_FWD"] = "1d"
os.environ["FPG4_FWD_PAYLOAD"] = "rtn"
os.environ["FPG4_TILE"] = "16"
os.environ["FPG4_SCALE_ROUNDING"] = "up"
os.environ["FPG4_RNG"] = ARM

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
    label = f"L10A-{letter}"
    path = os.path.join(OUTDIR, f"{label}_{config}_seed{seed}.json")
    if os.path.exists(path):
        return f"skip {label} {config} {seed}"
    t0 = time.time()
    p, h = l3.train_l3(seed, EPOCHS, 128, X, y, Xt, yt, config, label)
    obj = {"cell": label, "config": config, "seed": seed, "arm": ARM, "rng": ARM, "master": MASTER,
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
    print(f"L10a arm {ARM} rng={os.environ['FPG4_RNG']} {DS} w{WIDTH} workers {WORKERS} "
          f"tasks {len(tasks)} epochs {EPOCHS} master {MASTER} had {HAD} m {os.environ['FPG4_M_BITS']} "
          f"v {os.environ['FPG4_V_LOG']}", flush=True)
    t0 = time.time()
    with mp.Pool(WORKERS, initializer=init) as pool:
        for i, msg in enumerate(pool.imap_unordered(work, tasks), 1):
            print(f"[{i}/{len(tasks)}] {time.time() - t0:7.0f} s  {msg}", flush=True)
    print(f"ALL DONE in {(time.time() - t0) / 3600:.2f} h", flush=True)
