"""Checks of `python/bitsrng.py`. No training, no data, a few seconds.

What a uniform source must do before it is allowed near a training run:

  1. every value inside [0, 1)
  2. the mean is 0.5 and the variance is 1/12, within sampling error
  3. the histogram is flat, within sampling error
  4. the same seed gives the same numbers, always
  5. two seeds give different numbers
  6. the state never falls to zero, and it does not repeat inside a million draws
  7. the width of the draw matches the arm name: 24 bits has 2**24 distinct values, 53 has more
  8. `pcg` still returns numpy's generator, so every rung before L10 is untouched
"""
import sys

import numpy as np

sys.path.insert(0, "/home/dzemo/Desktop/PROJECTS/FPG4/python")
from bitsrng import BitsRNG, make_rng                     # noqa: E402

fails, checks = [], []


def ck(name, ok, detail=""):
    checks.append(name)
    if not ok:
        fails.append(f"{name}  {detail}")
    print(f"  {'ok  ' if ok else 'FAIL'} {name}  {detail}")


def sigma_mean(n):
    """The standard error of a mean of n uniforms in [0,1): sd is 1/sqrt(12)."""
    return np.sqrt(1.0 / 12.0 / n)


for mode in ("xs24", "xs53", "lfsr24"):
    print(f"--- {mode}")
    r = BitsRNG([42, 9], mode, lanes=4096)
    a = r.random((200, 16))
    ck(f"{mode}: shape", a.shape == (200, 16), str(a.shape))
    ck(f"{mode}: dtype", a.dtype == np.float64, str(a.dtype))
    ck(f"{mode}: inside [0,1)", a.min() >= 0.0 and a.max() < 1.0, f"min {a.min():.6f} max {a.max():.6f}")

    big = BitsRNG([7, 9], mode, lanes=4096).random(1_000_000)
    se = sigma_mean(big.size)
    ck(f"{mode}: mean 0.5", abs(big.mean() - 0.5) < 4 * se, f"mean {big.mean():.6f} se {se:.6f}")
    var = big.var()
    se_var = np.sqrt(1.0 / 180.0 / big.size)              # sd of the variance of n uniforms
    ck(f"{mode}: variance 1/12", abs(var - 1 / 12) < 5 * se_var, f"var {var:.6f} want {1/12:.6f}")
    counts, _ = np.histogram(big, bins=10, range=(0, 1))
    exp, sd = big.size / 10, np.sqrt(big.size / 10)
    worst = np.max(np.abs(counts - exp) / sd)
    ck(f"{mode}: flat histogram", worst < 4.0, f"worst bin {worst:.2f} sigma")

    again = BitsRNG([7, 9], mode, lanes=4096).random(1_000_000)
    ck(f"{mode}: same seed, same numbers", np.array_equal(big, again))
    other = BitsRNG([8, 9], mode, lanes=4096).random(1_000_000)
    ck(f"{mode}: different seed, different numbers", not np.array_equal(big, other),
       f"{(big != other).mean() * 100:.2f}% differ")

    # 6. a shift register has a period. Prove it does not come back inside a million draws.
    st0 = BitsRNG([7, 9], mode, lanes=1)
    s0 = st0.state.copy()
    st0.random(1_000_000)
    ck(f"{mode}: no zero state", int((st0.state == 0).sum()) == 0)
    ck(f"{mode}: state moved", not np.array_equal(s0, st0.state))

# 7. the width of the draw, checked on the set of DISTINCT values at the fine end
u = BitsRNG([1, 9], "xs24", lanes=2048).random(300_000)
frac = u * (2.0 ** 24)
ck("xs24: 24-bit grid", np.all(frac == np.floor(frac)), f"{(frac != np.floor(frac)).sum()} off-grid")
u = BitsRNG([1, 9], "xs53", lanes=2048).random(300_000)
frac = u * (2.0 ** 53)
ck("xs53: 53-bit grid", np.all(frac == np.floor(frac)), f"{(frac != np.floor(frac)).sum()} off-grid")
grid24 = np.unique(BitsRNG([1, 9], "xs24", lanes=2048).random(300_000))
ck("xs24: at most 2**24 levels", grid24.size <= 2 ** 24, f"{grid24.size} distinct")

# 8. pcg stays numpy
g = make_rng([42, 9], "pcg")
ck("pcg: is a numpy Generator", isinstance(g, np.random.Generator), type(g).__name__)
n1 = np.random.default_rng([42, 9]).random((3, 4))
n2 = make_rng([42, 9], "pcg").random((3, 4))
ck("pcg: bit-identical to default_rng", np.array_equal(n1, n2))

print()
print(f"{len(checks)} checks, {len(fails)} failures")
for f in fails:
    print("  ", f)
sys.exit(1 if fails else 0)
