# Experiment L7a: the rounding error goes into the momentum

The protocol and the predictions in this file were written **before** the run. Every number that comes later
is added below the line, not written into it.

## 1. The question

ADR-035 ends rung L6 with a measured gap on the ruler, MNIST-1D:

| | Store | Deployed |
|-|-:|-:|
| `sr`, the mechanism kept, no residual, no extra memory | 77.20 | 75.83 |
| `f32`, the exact float residual, a master weight under a new name | 87.92 | 86.77 |
| the gap | **10.72** | 10.94 |

L7 asks one thing: **can the error that the FP4 grid cannot hold be carried inside the momentum, with no
extra tensor, and close that gap?**

The mechanism is error compensation, arXiv 2601.22101v1, Algorithm 3 line 7. ADR-029 chose it as the rung.
ADR-036 records what it costs and what is unknown.

## 2. The two arms

One switch moves between them: the store rule. Error compensation itself does not change.

| Arm | Store code | Error carried in | Residual tensor | Extra memory |
|-|-|-|-|-:|
| `eco` | nearest | `m` | none | **0** |
| `ecosr` | drawn | `m` | none | **0** |

Everything else is the closed L5 configuration and is identical between the arms and identical to the L6
runs they are compared with:

| Setting | Value | Source |
|-|-|-|
| forward block | 1D along the contraction axis | standing order |
| forward payload | round to nearest | ADR-034 |
| backward block | 16 by 16 tile | ADR-033 |
| backward payload | stochastic | ADR-034 |
| backward scale | rounded up | ADR-032 |
| scale format | UE6M2 at `amax/6` | ADR-009 |
| accumulator | 48 bits | ADR-014 |
| optimizer | Adam, float32 `m` and `v` | ADR-028, L6a |

## 3. The rule, and where it sits in the loop

The store projection already computes the error, because the residual arms needed it. The rule adds that
error to the momentum after the parameter step:

```
theta_tilde = adam(theta_hat_t)                    the step applied to the decoded store
theta_hat   = quantize(theta_tilde)                the store, nearest or drawn code
e           = theta_tilde - theta_hat              what the grid could not hold
m           = m + ((1 - b1**t) / lr) * (1 - 1/b1) * (sqrt(v / (1 - b2**t)) + eps) * e
```

| Term | Meaning |
|-|-|
| `e` | the part of this step that the store dropped |
| `(sqrt(v / (1 - b2**t)) + eps)` | the denominator Adam divides by, so the injected term arrives at the size a step can apply |
| `1 / lr` | converts a weight change into a gradient-sized quantity, because `m` is a gradient average |
| `(1 - 1/b1)` | negative, because `b1` is below one. The sign belongs to the rule, not to a choice |
| `t` | the step counter Adam just used, so the bias correction matches |

In the code: `python/l3.py`, inside `to_store` for the error, and directly after the `to_store` call in
`train_l3` for the injection. The four constants are read from `model.adam`'s signature at import, so a change
in one place cannot desynchronise the other.

## 4. The prediction, on the record before the run

The paper measures this mechanism at FP8 and INT4 on models from 30M to 2.1B, and reports near-lossless
results against a float master. Nothing in the review does it with 4-bit block scaling and 8 payload codes.

| Arm | Dataset | Prediction, store accuracy | The reason |
|-|-|-|-|
| `eco` | MNIST-1D | **82 to 87**, point 85 | the error is carried at float32 in `m`, so it should land under `f32` at 87.92 and far over `sr` at 77.20 |
| `ecosr` | MNIST-1D | **85 to 89**, point 87 | the paper's best Pareto point is error compensation with a drawn store |
| `eco` | MNIST | 96.8 to 97.2 | MNIST is saturated above 96.5, so it can only fail loudly |
| `ecosr` | MNIST | 96.8 to 97.2 | same |

**Falsifiers, also on the record:**

1. **`eco` below 77.20 on MNIST-1D store.** That is not better than the free mechanism. Error compensation
   fails in FP4 and L7 does not proceed to L7b.
2. **`eco` between 77.20 and 85.77.** Partial. The rung is decided by the paired test, not by the bar, and
   the result is recorded as a partial recovery.
3. **`eco` above 88.3, which is `f32` at seed 42.** A 4-bit grid beating the exact float residual is a red
   flag. Before believing it, check that no residual tensor exists, that the store is 4 bits with one scale
   per 16 values, and that `m` is float32. Only then is it a result.
4. **`eco` below `none`.** The sign or the scale of the injection is wrong. Stop and fix the code.

**The success bar, fixed now:** an arm passes L7a when its store accuracy on MNIST-1D is at least **85.77**,
which is 80% of the gap between `sr` and `f32`:

```
77.20 + 0.80 * (87.92 - 77.20) = 85.77
```

## 5. What is measured

1. **Store accuracy**, the weights read from the FP4 store with float activations, 10 seeds.
2. **Deployed accuracy**, the FP4 store with the FP4 forward pass. This is the number the fabric can produce.
3. **Paired comparisons**, by the rule of `docs/experiment_L4.md`: a result fires only when the sign agrees
   in 8 of 10 seeds **and** the mean difference is above 2 standard errors.

| Comparison | What it decides |
|-|-|
| `eco` against `sr` | whether error compensation beats the free mechanism at all |
| `eco` against `f32` | whether a momentum can stand in for a master weight |
| `ecosr` against `eco` | whether the random source is still needed once the error is carried |
| `eco` against `none` | whether the injection fixes naive removal, which is the paper's own claim |

## 6. The run

| Machine | Dataset | Arms | Seeds | Epochs | Workers | Runs |
|-|-|-|-:|-:|-:|-:|
| i5, 4 cores | MNIST | `eco`, `ecosr` | 10 | 10 | 4 | 20 |
| Ryzen 7 2700X, 8 cores | MNIST-1D | `eco`, `ecosr` | 10 | 10 | 8 | 20 |

| | |
|-|-|
| Command, i5 | `uv run python runs_l7.py mnist 64 4 <arm> DAW a6e6 42,4242,424242,123,456,789,1010,2020,3030,4040` |
| Command, Ryzen | the same with `mnist1d` and 8 workers |
| Output | `out/l7_w64_t16_f1d_prtn_m<arm>/<dataset>/` |
| Expected time, i5 | 2.0 h for 20 runs |
| Expected time, Ryzen | 5.6 h for 20 runs, from the L6e rate of 9,618 s per 10 runs |
| Self-report | a cron job at 01:00 writes `out/L7a_conclusion_<date>.md`, with a backup at 03:00 |

The estimates come from the finished L6e job. They are estimates and they are stated as ranges of one hour.

## 7. Cost, which is an estimate until E9

| Item | Number | Status |
|-|-|-|
| Extra memory | **0 bits** | certain, `m` and `v` already exist |
| Extra logic | one multiply and one add per weight per step | design |
| Extra cycles | 0 if fused into the store projection pass, else 13,728 cycles | estimate, E9 measures |
| The momentum must be wider than the weight store | this is the constraint, not a cost | see L7b |

**The tension that L7b will resolve.** ADR-028's L6b wants `m` and `v` at FP4, which would take the training
state from 68.5 bits per weight to 13.5. Error compensation needs `m` wide enough to hold an error that is
smaller than one weight grid step. **These two cannot both be true.** L7a measures whether the mechanism works
at all. L7b measures how wide `m` must be, and that number decides whether the part can use it.

## 8. What was verified before the run

| Check | Result |
|-|-|
| The existing arms are unchanged by the ECO patch | `srfp4` on a 12,800-sample MNIST-1D probe reproduced bit for bit |
| The injection moves in the right direction | on the same probe, `none` gives 22.02 and `eco` gives 84.58 at epoch 3 |
| The draw still matters with the error carried | same probe, `ecosr` 89.16 against `eco` 84.58, which is why both arms run |
| The constants cannot drift from `model.adam` | read from its signature at import |
