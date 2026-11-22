# Experiment L7b: the error survives only if the momentum is wide enough

The protocol and the predictions in this file were written **before** the run. Numbers go below the line,
never into it.

## 1. Why this rung exists

L7a measured error compensation with `m` and `v` at float32 and reached 85.94 on the ruler, against 77.20 for
`sr` and 87.92 for the exact float residual. **The target part XC7Z020 has no float unit**, so a float32
optimizer state is not a plan. The L7a numbers are guidance and ADR-036 labels them that way.

L7b asks the only question that decides whether error compensation is usable: **how wide must the optimizer
state be, and does the mechanism survive at a width the part can hold?**

## 2. The mechanism, in one paragraph

The residue of each weight update is `e = target - stored`, the part of the step that the FP4 weight grid
could not hold. Instead of storing `e`, the rule adds it into Adam's first moment `m`, scaled by one over
Adam's element-wise step size. `m` then exists already, so the mechanism adds no memory. But `m` is *stored*,
so every write of `m` goes through a quantizer, and an injection smaller than that quantizer's resolution is
destroyed before it can be used. That is the whole risk of this rung.

## 3. The format of the state

One block of 16 values along axis 0, the same blocking the weight store uses. One scale per block, taken
from the block maximum so that nothing can clip:

```
levels = 2 ** (bits - 1)
step   = amax(block) / (levels - 1)
value  = clip(round_half_to_even(t / step), -(levels - 1), levels - 1) * step
```

| `bits` | Levels | Resolution as a share of the block maximum |
|-:|-:|-|
| 4 | 8 | 1/7, which is 14.3% |
| 8 | 128 | 1/127, which is 0.79% |
| 16 | 32768 | 1/32767, which is 0.003% |
| 0 | float32 | the control |

The payload grid is **uniform**, not the E2M1 grid of the weights. Optimizer values are near Gaussian, so a
uniform grid spends every bit on resolution. `bits = 0` leaves the tensor untouched.

Two costs are **outside this simulation** and belong to E9: the 8-bit scale field of the real encoder, and a
fixed-point square root for `sqrt(v)`. Neither can change the sign of a 30-point effect, and both must be
counted before the state is called free.

## 4. The matrix

Ruler first, MNIST as a check that nothing breaks. 10 seeds, 10 epochs, width 64, cell DAW, `a6-e6m2`, drawn
store, error carried in `m`.

| Arm | `m` | `v` | What it answers |
|-|-|-|-|
| `m4` | 4 | 8 | the cheapest state the part could hold. ADR-028's L6b hope |
| `m8` | 8 | 8 | the middle option |
| `m16` | 16 | 16 | the widest state that is still not float |
| `m8v0` | 8 | float32 | separates a failure of `m` from a failure of `v` |
| control | float32 | float32 | L7a, already measured: 85.94 |

40 new runs on the ruler, 40 on MNIST. The i5 runs MNIST with 4 workers, the Ryzen runs the ruler with 8.

## 5. The bar

**A non-float state must reach 85.77 on the ruler, store accuracy.** That is 80% of the gap between `sr` at
77.20 and `f32` at 87.92. It is the same bar L7a used, so the two rungs are compared on equal terms.

A second, softer bar: an arm that reaches 85.77 passes, and an arm that falls below 77.20 is worse than
carrying nothing and is rejected outright.

## 6. Step 1, the resolution probe, run before the matrix

One seed of `ecosr`, one epoch, MNIST, no state quantization. For every step and every layer the probe
records

```
r = abs(injected term) / amax(m of that entry's block)
```

and keeps the median and the 5th percentile within each step.

| Output | Meaning |
|-|-|
| `r50` | the typical injection, as a share of the block maximum |
| `r5` | the injection that 95% of entries exceed |
| `bits95 = 1 + ceil(log2(1/r5))` | the payload width that keeps 95% of injections |

This makes the matrix a test of widths that a measurement supports, and it explains a failure at 4 bits with a
number instead of an opinion.

## 7. The prediction, on the record before the run

| Arm | Prediction, ruler store accuracy | Reason |
|-|-|-|
| `m16` | 85 to 86, within 1 point of the control | 1/32767 of the block maximum is far below any injection |
| `m8` | 82 to 86 | 1/127 is close to the injection size, so a share of injections rounds to zero |
| `m4` | **below 77.20** | 1/7 destroys every injection. It should fall back to `sr` or below |
| `m8v0` | 80 to 85 | `v` is the harder of the two, because it sits under a square root |

**Falsifiers, on the record:**

1. **`m4` reaches 85.77.** The resolution argument is wrong and this file says so in the conclusion.
2. **`m16` is more than 2 points under the control.** The state width is not the only cost, and something else
   in the quantizer is destroying the mechanism.
3. **Any arm at 4 bits of `v` diverges to chance.** `v` is non-negative and spans decades inside one block, so
   a block-relative grid can send `v` to zero. Then Adam divides by `eps` and the step becomes enormous. This
   is a likely failure and it is not the same failure as a lost injection.
4. **`m8v0` is above `m8` by more than 3 points.** `v` is then the binding constraint, and `m`'s width is not
   what the rung needs to report.

## 8. Cost, which is an estimate until E9

| Item | 4 bits | 8 bits | 16 bits | float32 |
|-|-:|-:|-:|-:|
| State per weight, `m` and `v` plus the weight store | 13.5 bits | 20.5 bits | 36.5 bits | 68.5 bits |
| Saving against a float32 master at 100.5 bits | 87% | 80% | 64% | 32% |
| Extra memory against `sr` | +9 bits | +16 bits | +32 bits | +64 bits |

The mechanism itself still costs no memory. L7b decides what the state it lives in costs.

## 9. The run

| Machine | Dataset | Arms | Seeds | Runs | Workers | Expected time |
|-|-|-|-:|-:|-:|-|
| i5 | MNIST | `m4`, `m8`, `m16`, `m8v0` | 10 | 40 | 4 | 4.0 h |
| Ryzen 7 2700X | MNIST-1D | `m4`, `m8`, `m16`, `m8v0` | 10 | 40 | 8 | 11.2 h |

Output directories: `out/l7b_w64_t16_f1d_prtn_mecosr_mb<B>_vb<B>/<dataset>/`.

A cron job writes `out/L7b_conclusion_<date>.md` at 07:00, with a backup at 09:00. It reads this file first.
