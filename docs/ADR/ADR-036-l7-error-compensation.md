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

**L7b is not run until L7a passes.** L7b sweeps the width of `m` at float32, 16-bit fixed point, 8-bit, and
FP4 with a finer block scale. L7b answers the only question that decides whether error compensation is
usable on the part.

**Status**: Decided, 2026-11-20. L7a is run on the same day, commit `03920ba` holds the arm code.
L7b is **Pending**. It waits for the L7a result and it must not be started on an argument.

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
