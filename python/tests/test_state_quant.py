"""Checks of quant_state, the L7b optimizer-state format.

Run from python/: uv run python tests/test_state_quant.py

Every block has its own scale, so every check below compares an entry with the step of ITS block.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
os.environ.setdefault("FPG4_RUNG", "L7B")
sys.argv = ["l3.py", "mnist", "1", "sr", "64"]
import l3                                            # noqa: E402

fails = []


def check(name, cond, detail=""):
    print(f"{'ok  ' if cond else 'FAIL'} {name} {detail}")
    if not cond:
        fails.append(name)


def block_steps(T, bits):
    """The step of each entry's block, with the same blocking quant_state uses: 16 rows of one column."""
    rows, cols = T.shape
    levels = 2 ** (bits - 1)
    amax = np.abs(T.reshape(rows // 16, 16, cols)).max(axis=1, keepdims=True)
    return np.broadcast_to(amax / (levels - 1), (rows // 16, 16, cols)).reshape(rows, cols), levels


rng = np.random.default_rng(0)
T = rng.standard_normal((64, 10)) * 0.1
T[0:16, 0] *= 7.0                                    # one block with a clear maximum
T[16:32, 3] *= 0.01                                  # one block that is much smaller

check("bits = 0 returns the array untouched", l3.quant_state(T, 0) is T)

for bits in (4, 8, 16):
    Q = l3.quant_state(T, bits)
    step, levels = block_steps(T, bits)
    live = step > 0
    check(f"b{bits}: shape kept", Q.shape == T.shape)
    ain = np.abs(T).reshape(64 // 16, 16, 10).max(axis=1)
    aout = np.abs(Q).reshape(64 // 16, 16, 10).max(axis=1)
    check(f"b{bits}: no value clips, every block maximum is held exactly",
          np.allclose(ain, aout, rtol=1e-12, atol=0), f"worst diff {np.abs(ain - aout).max():.2e}")
    check(f"b{bits}: error inside half a step",
          np.all(np.abs(Q - T)[live] <= step[live] / 2 + 1e-12))
    check(f"b{bits}: quantize twice equals quantize once", np.array_equal(l3.quant_state(Q, bits), Q))
    check(f"b{bits}: every value is a multiple of ITS block step",
          np.allclose((Q / np.where(live, step, 1.0))[live], np.rint((Q / np.where(live, step, 1.0))[live]), atol=1e-9))
    check(f"b{bits}: at most {levels - 1} steps per block",
          np.all(np.abs(Q) / np.where(live, step, 1.0) <= levels - 1 + 1e-9))

Z = np.zeros((32, 4))
check("an all-zero tensor stays exactly zero", np.all(l3.quant_state(Z, 4) == 0.0))

# The resolution: a block whose maximum is 1.0 must resolve a value of 1/(levels-1) exactly, and must send a
# value below half that step to zero.
for bits in (4, 8, 16):
    levels = 2 ** (bits - 1)
    res = 1.0 / (levels - 1)
    S = np.zeros((16, 1))
    S[0, 0] = 1.0
    S[1, 0] = res                                    # the smallest representable magnitude
    S[2, 0] = res * 0.49                             # below half a step, must round to zero
    Q = l3.quant_state(S, bits)
    check(f"b{bits}: the resolution is amax/(levels-1)", np.isclose(Q[1, 0], res, rtol=1e-6),
          f"in {res:.9f} out {Q[1, 0]:.9f}")
    check(f"b{bits}: half a step below rounds to zero", Q[2, 0] == 0.0, f"out {Q[2, 0]:.9e}")

print("\nFAILURES:", fails if fails else "none")
sys.exit(1 if fails else 0)
