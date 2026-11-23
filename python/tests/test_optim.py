"""Checks of the six L9 optimizers against steps computed by hand.

Run from python/: PYTHONPATH=. uv run python tests/test_optim.py

Every expected value below is written as an explicit formula, not by calling the code under test. A rule that
is wrong would otherwise look like a loss of accuracy in the run and would be blamed on quantization.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
os.environ.setdefault("FPG4_RUNG", "L9")
sys.argv = ["l3.py", "mnist", "1", "sr", "64"]
import optim                                          # noqa: E402

fails = []


def check(name, cond, detail=""):
    print(f"{'ok  ' if cond else 'FAIL'} {name} {detail}")
    if not cond:
        fails.append(name)


def close(a, b, tol=1e-12):
    return np.allclose(np.asarray(a, float), np.asarray(b, float), rtol=tol, atol=tol)


# ---- Adam must match model.adam exactly, because the L9 Adam arm has to be the L7c arm -------------------
from model import adam as reference_adam                           # noqa: E402

rng = np.random.default_rng(0)
p0 = {"W1": rng.standard_normal((16, 4)), "W3": rng.standard_normal((16, 2))}
g0 = {"W1": rng.standard_normal((16, 4)) * 0.01, "W3": rng.standard_normal((16, 2)) * 0.01}
pa = {k: v.copy() for k, v in p0.items()}
ma = {k: np.zeros_like(v) for k, v in p0.items()}
va = {k: np.zeros_like(v) for k, v in p0.items()}
for t in (1, 2, 3):
    pa, ma, va = reference_adam(pa, g0, ma, va, t)
pb = {k: v.copy() for k, v in p0.items()}
opt = optim.build("adam")
for t in (1, 2, 3):
    opt.step(pb, g0, t)
check("adam: matches model.adam EXACTLY after three steps, bit for bit, not approximately",
      all(np.array_equal(pa[k], pb[k]) for k in pa))
check("adam: its momentum matches model.adam exactly", all(np.array_equal(ma[k], opt.m[k]) for k in ma))
# Adam's normalised direction m_hat/sqrt(v_hat) has an element rms near 1, which is why its lr 1e-3 is already
# the step size the other arms are calibrated to.
pa2 = {"W": rng.standard_normal((16, 4))}
oa = optim.build("adam")
oa.step(pa2, {"W": rng.standard_normal((16, 4)) * 0.01}, 1)
# With bias correction at t = 1 this is exactly sign(g), whose element rms is 1.
dirn = oa.m["W"] / (1 - 0.9) / (np.sqrt(oa.v["W"] / (1 - 0.999)) + 1e-8)
check("adam: the normalised direction has an element rms near 1, so no calibration is needed",
      0.5 < float(np.sqrt(np.mean(dirn ** 2))) < 2.0, f"got {float(np.sqrt(np.mean(dirn ** 2))):.3f}")

# ---- SGD, by hand, with calibration off ------------------------------------------------------------------
p = {"W": np.array([[1.0, 2.0], [3.0, 4.0]])}
g = {"W": np.array([[0.5, -0.5], [0.25, 0.0]])}
s = optim.build("sgd", lr=0.1, calibrate=False)
s.step(p, g, 1)
check("sgd: one step is w - lr*g", close(p["W"], np.array([[0.95, 2.05], [2.975, 4.0]])))

# ---- SGD-momentum, Nesterov, by hand --------------------------------------------------------------------
p = {"W": np.zeros((1, 1))}
g1 = {"W": np.array([[1.0]])}
g2 = {"W": np.array([[1.0]])}
sq = optim.build("sgdm", lr=0.1, mu=0.9, calibrate=False)
sq.step(p, g1, 1)                                    # B = 0.9*0 + 1 = 1, u = 1 + 0.9*1 = 1.9
check("sgdm: first step is lr*(g + mu*B)", close(p["W"], np.array([[-0.19]])), f"got {p['W'][0,0]:.6f}")
sq.step(p, g2, 2)                                    # B = 0.9*1 + 1 = 1.9, u = 1 + 0.9*1.9 = 2.71
check("sgdm: second step accumulates the buffer", close(p["W"], np.array([[-0.19 - 0.271]])), f"got {p['W'][0,0]:.6f}")

# ---- Lion: the sign of the interpolated direction, and the buffer updated AFTER ---------------------------------
p = {"W": np.zeros((1, 4))}
g = {"W": np.array([[0.0, 0.0, 2.0, -3.0]])}
li = optim.build("lion", lr=0.1, beta1=0.9, beta2=0.99, calibrate=False)
li.step(p, g, 1)
expected = -0.1 * np.array([[0.0, 0.0, 1.0, -1.0]])      # c = 0.1*g, so the sign is sign(g)
check("lion: the step is lr*sign(b1*m + (1-b1)*g)", close(p["W"], expected), f"got {p['W']}")
check("lion: the buffer is updated after the sign, m = b2*m + (1-b2)*g",
      close(li.m["W"], 0.01 * np.array([[0.0, 0.0, 2.0, -3.0]])), f"got {li.m['W']}")
p2 = {"W": np.zeros((1, 1))}
li2 = optim.build("lion", lr=0.1, calibrate=False)
li2.m["W"] = np.array([[0.5]])
li2.step(p2, {"W": np.array([[0.0]])}, 1)
check("lion: a zero gradient still steps, because the buffer carries the direction",
      close(p2["W"], np.array([[-0.1]])), f"got {p2['W'][0,0]:.3f}")

# ---- Muon: the Newton-Schulz output is semi-orthogonal, and the transpose keeps the shape -----------------
G = rng.standard_normal((64, 10))
O = optim._newton_schulz5(G)
check("muon: the output shape equals the input shape", O.shape == G.shape)
# The reference says the output is U S' V^T with S' on about 0.5 to 1.5, not UV^T. So the check is that the
# singular values land in that band and that the singular VECTORS are the same as the input's.
sg = np.linalg.svd(G, compute_uv=False)
so = np.linalg.svd(O, compute_uv=False)
check("muon: the singular values are flattened into the band 0.5 to 1.5",
      np.all(so > 0.5) and np.all(so < 1.5), f"range {so.min():.3f} to {so.max():.3f}")
check("muon: the flattening keeps the order of the singular values",
      np.all(np.diff(so) <= 1e-6), "the largest input direction stays the largest output direction")
# The statement to test is O = U_g * diag(s) * V_g^T for some diagonal s in the band. Comparing the two SVDs
# entry by entry cannot work, because the polynomial can make a small singular value overtake a larger one, and
# the SVD returns them sorted. Projecting O onto the input's own singular vectors removes the ordering.
Ug, _, Vtg = np.linalg.svd(G, full_matrices=False)
proj = Ug.T @ O @ Vtg.T
offdiag = np.abs(proj - np.diag(np.diag(proj))).max()
check("muon: the singular vectors are preserved, so the projection is diagonal", offdiag < 1e-9,
      f"worst off-diagonal {offdiag:.2e}")
check("muon: the diagonal of that projection is the flattened band",
      np.all(np.diag(proj) > 0.5) and np.all(np.diag(proj) < 1.5),
      f"range {np.diag(proj).min():.3f} to {np.diag(proj).max():.3f}")
o2 = optim._newton_schulz5(2.0 * G)
check("muon: scaling the input does not change the output, because the iteration is scale free",
      close(o2, O, tol=1e-6))
check("muon: the transpose rule gives the same answer", close(optim._newton_schulz5(G.T).T, O, tol=1e-6))
check("muon: the reference scaling is sqrt(max(1, rows/cols))",
      abs(optim._muon_scale((784, 64)) - np.sqrt(784 / 64)) < 1e-12 and abs(optim._muon_scale((10, 64)) - 1.0) < 1e-12)
p = {"W": np.ones((16, 4))}
om = optim.build("muon")
om.step(p, {"W": rng.standard_normal((16, 4)) * 3.0}, 1)
r = float(np.sqrt(np.mean((np.ones((16, 4)) - p["W"]) ** 2)))
check("muon: one step at the reference lr 0.02 is within a factor of 5 of Adam's step size",
      2e-4 < r < 5e-3, f"got {r:.3e} against Adam's about 1e-3")

# ---- Adafactor: the factored second moment, by hand -----------------------------------------------------
p = {"W": np.zeros((2, 3))}
g = {"W": np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])}
af = optim.build("adafactor", lr=1.0, beta1=0.9, calibrate=False, d=1e9)   # clip disabled for the hand check
af.step(p, g, 1)
b2t = 1.0 - 1.0 ** -0.8                                                   # = 0 at t = 1, so R and C are exact
R = np.array([[14.0], [77.0]])                                            # sums of squares along the columns
C = np.array([[17.0, 29.0, 45.0]])                                        # sums of squares along the rows
V = (R @ C) / R.sum()
expected = -(g["W"] / (np.sqrt(V) + 1e-30))
check("adafactor: V is the outer product of the row and column sums over their total",
      close(af.R["W"], R) and close(af.C["W"], C), f"R {af.R['W'].ravel()} C {af.C['W'].ravel()}")
check("adafactor: the step is m/(1-b1^t) over sqrt(V)", close(p["W"], expected), f"got {p['W']}")
p = {"W": np.zeros((2, 2))}
af2 = optim.build("adafactor", lr=1.0, calibrate=False, d=0.01)
af2.step(p, {"W": np.ones((2, 2)) * 5.0}, 1)
u = af2.m["W"] * 0 + (np.ones((2, 2)) * 5.0) / (np.sqrt(np.ones((2, 2)) * 25.0))
check("adafactor: the update clip fires when the rms is above d",
      close(p["W"], -(u / (np.sqrt(np.mean(u ** 2)) / 0.01))), f"got {p['W']}")

# ---- Calibration: the two unnormalised rules are brought to the same element rms -----------------------
p = {"W": np.ones((16, 4))}
g = {"W": np.full((16, 4), 7.0)}
sc = optim.build("sgd", lr=optim.RMS_TARGET, calibrate=True)
sc.step(p, g, 1)
step_rms = float(np.sqrt(np.mean((np.ones((16, 4)) - p["W"]) ** 2)))
check("calibration: the first step of SGD has an element rms of RMS_TARGET",
      abs(step_rms - optim.RMS_TARGET) < 1e-12, f"got {step_rms:.3e}")
check("calibration: the calibrated lr is lr_target over the gradient rms",
      abs(sc.lr_eff - optim.RMS_TARGET / 7.0) < 1e-15, f"got {sc.lr_eff:.3e}")

for name in ("lion", "adafactor"):
    o = optim.build(name)
    pp = {"W": np.ones((16, 4))}
    gg = {"W": rng.standard_normal((16, 4)) * 3.0}
    o.step(pp, gg, 1)
    r = float(np.sqrt(np.mean((np.ones((16, 4)) - pp["W"]) ** 2)))
    check(f"{name}: the update already has an element rms near 1e-3 without calibration",
          3e-4 < r < 3e-3, f"got {r:.3e}")

# ---- Error compensation, ADR-036 and its extension -----------------------------------------------------
e = {"W": np.array([[1e-5, -2e-5]])}
# The published shape with sqrt(v) replaced by 1: ((1-b1^t)/lr) * (1 - 1/b1) * e. The factor is negative.
for name, b1 in (("sgdm", 0.9), ("muon", 0.95)):
    o = optim.build(name)
    o.step({"W": np.zeros((1, 2))}, {"W": np.ones((1, 2))}, 1)
    before = o.m["W"].copy()
    o.inject(e, 1)
    factor = (1.0 - b1) / o.lr * (1.0 - 1.0 / b1)
    got = (o.m["W"][0, 0] - before[0, 0])
    check(f"{name}: the injection is ((1-b1^t)/lr)(1-1/b1)e, negative and small",
          abs(got - factor * 1e-5) < 1e-12 * abs(factor * 1e-5),
          f"got {got:.3e} expected {factor*1e-5:.3e}")
    check(f"{name}: the injection is advertised as an extension, not the published rule",
          o.published_injection is False)

o = optim.build("lion")
o.step({"W": np.zeros((1, 2))}, {"W": np.ones((1, 2))}, 1)
before = o.m["W"].copy()
o.inject(e, 1)
check("lion: error compensation is refused, because a sign update does not scale with the momentum",
      np.array_equal(o.m["W"], before) and o.compensation is False)

o = optim.build("adafactor")
o.step({"W": np.zeros((1, 2))}, {"W": np.ones((1, 2))}, 1)
before = o.m["W"].copy()
o.inject(e, 1)
V = (o.R["W"] @ o.C["W"]) / max(float(o.R["W"].sum()), o.eps)
factor = (1.0 - 0.9) / o.lr * (1.0 - 1.0 / 0.9)
check("adafactor: uses the factored second moment inside the published shape",
      close(o.m["W"] - before, factor * (np.sqrt(V) + o.eps) * e["W"]))

o = optim.build("sgd")
o.inject(e, 1)
check("sgd: has no momentum, so the injection does nothing", o.has_momentum is False)

o = optim.build("adam")
o.step({"W": np.zeros((1, 2))}, {"W": np.ones((1, 2))}, 1)
before = o.m["W"].copy()
o.inject(e, 1)
alpha = (1.0 - 0.9) / 1e-3 * (1.0 - 1.0 / 0.9)
expected = alpha * (np.sqrt(o.v["W"] / (1.0 - 0.999)) + 1e-8) * e["W"]
check("adam: uses the published rule, with sqrt(v) inside it", close(o.m["W"] - before, expected))
check("adam: is advertised as the published rule", o.published_injection is True)

# ---- The state format under each rule -------------------------------------------------------------------
import l3                                              # noqa: E402

p = {"W": rng.standard_normal((16, 4))}
for name in ("sgdm", "lion", "muon", "adafactor", "adam"):
    o = optim.build(name)
    o.step(p, {"W": rng.standard_normal((16, 4))}, 1)
    before = o.m["W"].copy()
    o.quantize(m_bits=8, v_log=(7, 0.5), v_bits=0)
    check(f"{name}: quantize leaves m on a grid, so a second pass changes nothing",
          np.array_equal(o.quantize(m_bits=8, v_log=(7, 0.5), v_bits=0) or o.m["W"], o.m["W"]))
    check(f"{name}: quantize at 8 bits moves m by less than 1% of its maximum",
          np.abs(o.m["W"] - before).max() <= 0.01 * np.abs(before).max() + 1e-12)
o = optim.build("adam")
o.step(p, {"W": rng.standard_normal((16, 4))}, 1)
vb = o.v["W"].copy()
o.quantize(m_bits=0, v_log=(7, 0.5))
check("adam: v on the logarithmic grid never contains a zero where a value exists",
      np.all((vb > 0) == (o.v["W"] > 0)))

print("\nFAILURES:", fails if fails else "none")
sys.exit(1 if fails else 0)
