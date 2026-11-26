"""Checks of `python/intupd.py`. Hand arithmetic, no training, seconds to run.

Every check states the number it expects and why. If a check fails, the fault is in the module or in the
arithmetic in this file, and the two are compared by hand before either is changed.
"""
import sys

import numpy as np

sys.path.insert(0, "/home/dzemo/Desktop/PROJECTS/FPG4/python")
import intupd as U                                    # noqa: E402

fails, n = [], 0


def ck(name, ok, detail=""):
    global n
    n += 1
    if not ok:
        fails.append(f"{name}  {detail}")
    print(f"  {'ok  ' if ok else 'FAIL'} {name}  {detail}")


# ---- 1. the two filter taps must sum to exactly 65536, or m and v drift by a constant leak
ck("b1 taps sum to 65536", U.B1_Q + U.B1C_Q == 65536, f"{U.B1_Q}+{U.B1C_Q}")
ck("b2 taps sum to 65536", U.B2_Q + U.B2C_Q == 65536, f"{U.B2_Q}+{U.B2C_Q}")

# ---- 2. lr, to 20 fractional bits
lr = U.LR_Q / 2 ** U.LR_SHIFT
ck("lr within 0.1% of 1e-3", abs(lr - 1e-3) / 1e-3 < 1e-3, f"{lr:.9f}, rel {abs(lr - 1e-3) / 1e-3:.2e}")

# ---- 3. C_t at t=1 is lr*sqrt(1-b2)/(1-b1), worked by hand: 1e-3 * 0.0316227766 / 0.1
want = 1e-3 * np.sqrt(0.001) / 0.1
ck("C_t at t=1", abs(U.step_constant(1) - want) < 1e-15, f"{U.step_constant(1):.9e} want {want:.9e}")
# at large t both corrections go to 1, so C_t goes to lr
ck("C_t at t=20000 near lr", abs(U.step_constant(20000) - 1e-3) < 2e-7, f"{U.step_constant(20000):.9f}")

# ---- 4. A_t is negative, because (1 - 1/b1) is negative. The sign belongs to the rule.
ck("A_t is negative at t=1", U.inject_constant(1) < 0, f"{U.inject_constant(1):.4f}")

# ---- 5. the normalising fixed point: q/2**shift must come back to the input
for x in (1.0, 0.5, 3.7e-6, 1024.0):
    q, s = U._fixed(x, 20)
    ck(f"_fixed({x:g}) round trip", abs(q / 2.0 ** s - x) <= x * 1e-6 + 1e-18, f"q {q} shift {s} -> {q / 2.0 ** s:.10g}")
q, s = U._fixed(1.0, 20)
ck("_fixed(1.0,20) keeps at least 20 fractional bits", q >= 2 ** 20, f"q {q} = {np.log2(q):.3f} bits")
ck("_fixed(0.0) is safe", U._fixed(0.0, 20) == (0, 0))

# ---- 6. the step is integer and it floors a negative product. m_int negative, G_q positive, result negative.
p = {"W": np.zeros((16, 1))}
m = {"W": -np.ones((16, 1))}                     # m_int = -32767
v = {"W": np.ones((16, 1))}                      # r = 1, e = 0
sw = {"W": np.full((1, 1), 6.0)}                 # unit = 3.0
out, cnt = U.int_step(p, m, v, 1, sw, frac=14)
step = out["W"][0, 0] - p["W"][0, 0]
# by hand: m_int=-32767, S_m=1/32767, G = 1/32767 * C_t * 1 * 2**14 / 3.0 = C_t*16384/(3*32767)
Ct = U.step_constant(1)
G = Ct * 2.0 ** 14 / (3.0 * 32767.0)
q, sh = U._fixed(G, 20)
want_int = (-32767 * q) >> sh                    # arithmetic shift of a negative number floors
want = -(want_int * (3.0 / 2.0 ** 14))           # Adam subtracts the product, so the weight goes the other way
ck("step matches the hand product", abs(step - want) < 1e-12, f"{step:.6e} want {want:.6e}")
ck("the weight moves against the momentum, so it rises", step > 0, f"{step:.3e}")
ck("the move is at least C_t, because the floor rounds the magnitude up", step >= Ct, f"step {step:.6e} C_t {Ct:.6e}")

# ---- 7. a block whose v is all zero leaves the weight exactly untouched, and uses no clamp
p2 = {"W": np.full((16, 1), 0.5)}
out2, cnt2 = U.int_step(p2, {"W": np.ones((16, 1))}, {"W": np.zeros((16, 1))}, 5, sw)
ck("a zero-v block does not move", np.array_equal(out2["W"], p2["W"]))
ck("a zero-v block raises no clamp", cnt2["clamp"] == 0, str(cnt2))

# ---- 8. the exponent clamp fires when e_max is small, and it raises the counter
_, cnt3 = U.int_step(p2, {"W": np.ones((16, 1))}, {"W": np.full((16, 1), 1e-9)}, 1, sw, e_max=2.0)
ck("the clamp fires", cnt3["clamp"] == 1, str(cnt3))
_, cnt4 = U.int_step(p2, {"W": np.ones((16, 1))}, {"W": np.full((16, 1), 1e-9)}, 1, sw, e_max=None)
ck("no clamp without e_max", cnt4["clamp"] == 0, str(cnt4))

# ---- 9. the step magnitude falls as v rises, which is the whole point of dividing by sqrt(v)
big = {"W": np.ones((16, 1))}
s_small_v, _ = U.int_step(p, m=big, v={"W": np.full((16, 1), 1e-6)}, t=1, sw=sw)
s_big_v, _ = U.int_step(p, m=big, v={"W": np.full((16, 1), 1.0)}, t=1, sw=sw)
ck("a bigger v gives a smaller step", abs(s_big_v["W"][0, 0]) < abs(s_small_v["W"][0, 0]),
   f"{abs(s_big_v['W'][0, 0]):.3e} against {abs(s_small_v['W'][0, 0]):.3e}")

# ---- 10. the injection is a multiply by A_t and a shift by 2**e, and it is negative for a positive error
mm = {"W": np.zeros((16, 1))}
vv = {"W": np.ones((16, 1))}                     # e = 0, so 2**-e = 1
ee = {"W": np.full((16, 1), 1e-3)}
sw_i = {"W": np.array([0.01])}                   # a realistic block scale, so the grid is fine
outm, _ = U.int_inject(mm, vv, ee, 1, sw_i, frac=14)
want_a = U.inject_constant(1) * 1e-3
ck("injection sign and size", abs(outm["W"][0, 0] - want_a) < abs(want_a) * 1e-3,
   f"{outm['W'][0, 0]:.6e} want {want_a:.6e}")

# ---- 11. a zero-v block receives no injection, because there is no exponent to shift by
outm2, _ = U.int_inject({"W": np.full((16, 1), 0.25)}, {"W": np.zeros((16, 1))}, ee, 1, sw_i, frac=14)
ck("no injection into a zero-v block", abs(outm2["W"][0, 0] - 0.25) < 1e-15)

print()
print(f"{n} checks, {len(fails)} failures")
for f in fails:
    print("  ", f)
sys.exit(1 if fails else 0)
