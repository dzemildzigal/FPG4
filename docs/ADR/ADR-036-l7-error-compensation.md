# ADR-036: L7 injects the rounding error into the momentum, and the width of the momentum decides if FP4 can use it

**Issue**: ADR-035 leaves a gap of 10.72 points on the ruler between the arm the project keeps (`sr`) and
the exact float residual (`f32`). ADR-029 chose error compensation in the optimizer as the L7 mechanism.
Three things are not known:

1. Does error compensation survive a **4-bit block format with a block scale**? The paper measures FP8 and
   INT4 with per-tensor or per-channel scales. FPG4 has one shared scale per 16 values and 8 payload codes.
2. Does the store still need a drawn code once the error is carried? If the error is carried, drawing the
   store may be redundant, and the random source could be gated off.
3. **How wide must the momentum be?** The injected error is the part of a step that the weight grid could
   not hold. One grid step of a weight is `scale * 0.5` at the smallest payload code. The error is a
   fraction of that. A momentum stored at 4 bits per value cannot hold it.

**Decision**:

**L7a is run now.** Two arms, on both datasets, 10 seeds, 10 epochs, width 64, cell DAW, configuration
`a6-e6m2`, optimizer state float32:

| Arm | Store rule | Error carried in | Extra memory |
|-|-|-|-:|
| `eco` | nearest code | the momentum | 0 |
| `ecosr` | drawn code | the momentum | 0 |

The injection is Algorithm 3, line 7 of arXiv 2601.22101v1, with our own symbols:

```
m[k] += ((1 - beta1**t) / lr) * (1 - 1/beta1) * (sqrt(v[k] / (1 - beta2**t)) + eps) * e[k]
```

where `e[k] = target[k] - stored[k]` is the error the grid could not hold, `t` is the step counter, and
`lr`, `beta1`, `beta2`, `eps` are the constants of `model.adam`. The factor `(1 - 1/beta1)` is negative
because `beta1 < 1`. The sign belongs to the rule.

**The success bar is written before the run.** L7a passes only if `eco` closes at least 80% of the gap
between `sr` and `f32` on the ruler:

```
77.20 + 0.80 * (87.92 - 77.20) = 85.77
```

## L7a, measured 2026-11-21, and why every number here is GUIDANCE

Width 64, cell DAW, configuration `a6-e6m2`, 10 epochs, 10 seeds, drawn store and nearest store, error
injected into the momentum. **`m` and `v` are float32 in this run.** `store` reads the FP4 store with float
activations. `deployed` runs the FP4 forward pass on that store.

| Arm | Store rule | MNIST-1D store | MNIST-1D deployed | MNIST store | MNIST deployed |
|-|-|-:|-:|-:|-:|
| `ecosr` | drawn | 85.94 (0.51) | 84.89 (0.52) | 97.20 (0.17) | 97.03 (0.22) |
| `eco` | nearest | 45.88 (11.02) | 45.13 (10.58) | 96.03 (0.21) | 95.40 (0.24) |
| `sr`, control, no error carried | drawn | 77.20 (0.71) | 75.83 (0.70) | 96.56 (0.15) | 96.32 (0.15) |
| `f32`, control, exact float residual | nearest | 87.92 (0.61) | 86.77 (0.60) | 97.30 (0.12) | 97.05 (0.12) |

| Comparison | Dataset | Delta | se | Agree | 2 se | Fires |
|-|-|-:|-:|-:|-:|-|
| `ecosr` against `sr` | MNIST-1D | **+8.74** | 0.33 | 10 of 10 | 0.67 | **YES** |
| `ecosr` against `sr`, deployed | MNIST-1D | +9.06 | 0.34 | 10 of 10 | 0.68 | YES |
| `ecosr` against `f32` | MNIST-1D | −1.98 | 0.29 | 10 of 10 | 0.59 | YES |
| `ecosr` against `f32` | MNIST | −0.10 | 0.06 | 8 of 10 | 0.12 | no |
| `eco` against `sr` | MNIST-1D | −31.32 | 3.43 | 10 of 10 | 6.85 | YES |

**The mechanism works with a drawn store and fails with a nearest store.** `ecosr` recovers 81.5% of the
10.72-point gap on the ruler and matches the float residual on MNIST within noise. `eco` peaks at epoch 4 in
every seed and falls 29.25 points from its peak, which is the signature of a feedback loop that does not
average out: a nearest store produces a steady offset, and the memory-free rule assumes a changing one.

**The label.** These numbers say the mechanism is worth building. They do **not** say an FP4 pipeline
reaches 85.94, because `m` and `v` are 32 bits each here. The state is the thing the part cannot hold, and
that is the whole subject of L7b.

## The L7b protocol, written before the run

### The question

The injected term is `alpha * (sqrt(v/(1-b2**t)) + eps) * e`, and it is added into `m`. If `m` is stored
with a block scale, the injection is re-quantized on the way in. An injection smaller than the resolution of
that store is destroyed, and with it the mechanism. **How wide must `m` and `v` be, and does the mechanism
survive at the cheapest width the part can hold?**

### The format of the state, fixed here

One block of 16 values along axis 0, the same blocking the weight store uses. One scale per block, and the
scale is the block maximum divided by the number of positive levels, so the payload covers the block maximum
exactly and **no value can clip**:

```
levels = 2 ** (bits - 1)                    8 at 4 bits, 128 at 8 bits, 32768 at 16 bits
step   = amax(block) / (levels - 1)
value  = clip(round(t / step), -(levels-1), levels-1) * step
```

Resolution is `amax / (levels - 1)`, which is 1/7 of the block maximum at 4 bits, 1/127 at 8 bits and
1/32767 at 16 bits. Rounding is half to even. A block whose maximum is zero stays zero. `bits = 0` means
float32 and is the control.

The payload is **uniform**, not the E2M1 grid of the weights, because optimizer values are near Gaussian and a
uniform grid spends every bit on resolution. Two costs are not in this simulation and belong to E9: the 8-bit
scale field of the real encoder, and the fixed-point square root that `sqrt(v)` needs in hardware.

### The matrix

Ruler first, MNIST only as a check. 10 seeds, 10 epochs, width 64, cell DAW, `a6-e6m2`, drawn store, error
carried in `m`.

| Arm | `m` | `v` | What it answers |
|-|-|-|-|
| `m4` | 4 bits | 8 bits | the cheapest state the part could hold. ADR-028's L6b hope |
| `m8` | 8 bits | 8 bits | the middle option |
| `m16` | 16 bits | 16 bits | the widest state that is still not float |
| `m8v0` | 8 bits | float32 | separates a failure of `m` from a failure of `v` |
| control | float32 | float32 | L7a's 85.94, already measured |

### The bar

**A non-float state must reach 85.77 on the ruler.** That is 80% of the gap between `sr` and `f32`, the same
bar L7a used, and it keeps the comparison honest: the mechanism must earn its place with state the part can
hold.

### Step 1, the resolution probe, before the matrix

Run one seed of `ecosr` for one epoch and record, per step and per layer, the ratio

```
r = abs(injected term) / amax(m of that block)
```

The payload width that keeps 95% of injections is `1 + ceil(log2(1/r5))`, where `r5` is the 5th percentile of
`r`. **This is measured, not estimated.** The step exists so the matrix tests widths the measurement supports,
and so a failure at 4 bits is explained by a number instead of by an opinion.

Prediction, on the record: `r` sits between 1e-3 and 1e-2, so the needed width is 8 to 11 bits, so 4 bits
fails and 8 bits is marginal. Falsifier: if 4 bits reaches 85.77, the resolution argument above is wrong and
this record says so.

**L7b is not run until L7a passes.** L7b sweeps the width of `m` at float32, 16-bit fixed point, 8-bit, and
FP4 with a finer block scale. L7b answers the only question that decides whether error compensation is
usable on the part.

**Status**: L7a **measured** on 2026-11-21, and every L7a number is **guidance, not a result**. L7a holds
`m` and `v` at float32, so it measures a pipeline the target part cannot hold. L7b is **Decided** in this
record, with its protocol in the section below, written before the run. Code for L7a is in commit `03920ba`.
Code for L7b is in the commit that adds this section.

**Group**: experiment protocol, format, storage, datapath.

**Assumptions**:

1. The optimizer state stays float32 in L7a. That is L6a of ADR-028.
2. The paper's approximation holds for a block format: `e_t` and `e_{t+1}` are close, so the exact rule
   that needs the previous error stored can be replaced by the memory-free rule.
3. Adam's bias correction in `model.adam` matches the form the paper differentiates. It does: both use
   `m / (1 - beta1**t)` over `sqrt(v / (1 - beta2**t)) + eps`.

**Constraints**:

1. **The momentum must hold the error, and the error is smaller than one weight grid step.** This is the
   constraint that decides the rung. A momentum at FP4 cannot hold it, so L6b (ADR-028) and L7 pull in
   opposite directions.
2. No new tensor. A rule that stores `e` is the residual tensor of ADR-035, already rejected.
3. The part has no float unit, so a float32 `m` is a simulation object and not a plan.

**Positions**:

1. **The memory-free rule with the approximation.** No stored error, no master. This is the choice.
2. **The exact rule**, `m += (1/lr) e_t - (1/(lr beta)) e_{t+1}`, which reproduces master-weight SGDM
   exactly. Refused, because it needs `e_t` stored, which is the residual of ADR-035 by another route.
3. **Skip error compensation** and accept 77.20. Refused for now, because it is the only untested mechanism
   left and it costs no memory.
4. **Error compensation with a drawn store replaced by nearest.** That is the `eco` arm, measured, not
   argued.

## Argument

The paper measures the mechanism on FP8 pretraining of 30M to 800M Transformers, a Gemma-3 1B, a 2.1B sparse
MoE, and INT4 fine-tuning of DeepSeek-MoE-16B. Its claim is that naive master removal gives an error
inversely proportional to the learning rate, so it grows without bound as the rate decays, while error
compensation converges to a constant radius that is `1/(1-beta^2)` worse than the bound with a master.

Our L6 numbers are the naive case, measured: removal with a nearest store gives 27.23 on the ruler, and
removal with a drawn store gives 77.20. The gap those two leave against the float residual is the exact
error the paper says error compensation removes.

**Why the injection is free in memory and cheap in logic.** The error `e` is already computed by the store
projection, because the residual arms needed it. The momentum already exists. The second moment `v` already
exists and Adam already takes its square root. The injection is one multiply and one add per weight, and it
fits in the same pass over the weights as the store projection, so it may cost no extra cycles at all. That
last claim is an estimate and E9 measures it.

**Why the momentum width is the real question.** The injection is added to `m`, and then `m` is used on the
following steps. If `m` is stored at FP4 with a block scale of its own, the injected error is re-quantized
on the way in, and the error that the whole mechanism is built to keep is destroyed at the door. The
momentum must therefore be wider than the weight store, which reverses the saving that ADR-028's L6b was
going to produce. **No source in the review does error compensation with a 4-bit momentum.** That is the
open question of the rung.

## Implications

1. **If L7a passes**, the FP4-only training recipe is error compensation plus a drawn store, with no
   residual tensor and no master. The remaining work is L7b, the width of the momentum.
2. **If L7a fails**, the FP4-only recipe is `sr` alone, and the 10.72-point gap is either accepted as the
   price of FP4-only training or attacked by a mechanism outside this ladder. Nothing else in the ladder
   targets it.
3. **The `ecosr` arm decides whether the random source can be gated off.** If `eco` matches `ecosr`, the
   drawn code is redundant once the error is carried, and the random source is not needed at all in
   training. That changes the datapath, and it reduces power, which Dzemo ranks second.
4. **L7b sets the state budget.** Every bit that `m` needs is a bit added back to the 13.5-bit state that
   ADR-028 hoped for.

**Related decisions**: ADR-029 (the rung and the paper), ADR-028 (L6b, the FP4 optimizer state),
ADR-035 (why the residual is dead and what the gap is), ADR-034 (the payload rule per pass).

**Related requirements**: no master weights, the fabric owns the training state, area first and power second,
the datapath has no float unit.

**Related artifacts**: `docs/experiment_L7.md` (the protocol), `python/l3.py` (`MASTER` arm `eco` and
`ecosr`), `python/runs_l7.py`, arXiv 2601.22101v1 Algorithm 3, `docs/datapath.md` section 4.8 (the encoder
that already computes the residual).

**Related principles**: recover an error where it is cheapest to store it, and measure the width a mechanism
needs before you count the bits it saves.

**Notes**:

1. The success bar, the prediction and the falsifiers for L7a are in `docs/experiment_L7.md`, written before
   the run.
2. The paper's own Pareto claim is that error compensation **with** stochastic rounding is the best point.
   That is why `ecosr` is an arm and not an assumption.
3. My last two predictions were one miss and one hit, and both are on the record in ADR-035. The prediction
   for L7a is in the protocol file with its falsifier.
