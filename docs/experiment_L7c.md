# L7c, the second moment on a logarithmic grid

Written before the run, 23 November 2026. The protocol, the bar, the prediction and the falsifiers all sit
above the line. Nothing here may be edited after the first run file lands.

## The question

L7b showed that `v` on a linear block grid sends 57.6% of W1 to zero at 16 bits, and that a zero in `v` makes
Adam divide by `eps` alone, which is a step 1e8 times too large.

ADR-037 answers with a logarithmic grid. This rung asks whether that grid is enough.

| Term | Definition |
|-|-|
| `m` | Adam's first moment. A decaying average of the gradient, per weight. It sets the direction |
| `v` | Adam's second moment. A decaying average of the gradient SQUARED, per weight. It sets the size of the step |
| `log7` | 8-bit shared exponent per block of 16, plus 7 offset bits at half an octave. 63.5 octaves of range |
| `log8` | 8-bit shared exponent per block of 16, plus 8 offset bits at a quarter octave. 63.8 octaves of range |
| `VK` | The argument that selects the `v` format. `0` is float32, `4`, `8` and `16` are the linear grid of L7b |
| `store accuracy` | Accuracy of the FP4 weights read with FP4 activations off. This is the number the bar is on |
| `deployed accuracy` | Accuracy with FP4 activations as well. This is the number the fabric would deliver |
| `injection` | The error correction term that error compensation adds into `m` at each step, from ADR-036 |

## The four arms

| Arm | `m` | `v` | Bits per weight in the state | Why it is on the table |
|-|-:|-|-:|-|
| `A` | 16 | float32 | 20.5 | Isolates the cost of `m` at 16 bits with the real `v`. The control for the format |
| `B` | 16 | `log7` | 28.0 | The cheap candidate |
| `C` | 16 | `log8` | 29.0 | The precise candidate |
| `D` | 8 | `log7` | 12.0 | Does a `v` that never reaches zero rescue an 8-bit `m` |

10 seeds on each arm, on each dataset. Seeds are 42, 4242, 424242, 123, 456, 789, 1010, 2020, 3030, 4040.
10 epochs, width 64, cell `DAW`, config `a6-e6m2`, drawn store, error compensation on.

MNIST-1D is the ruler. MNIST runs the same four arms because it is cheap and it checks that nothing breaks.

## The bar

**85.77 store accuracy on MNIST-1D.** It is 80% of the gap from `sr` at 77.20 to `f32` at 87.92, the same bar
as L7b, so the two rungs can be read side by side.

A result below `sr` at 77.20 is a rejection, because the state would then be paying 28 bits per weight and
delivering less than no state at all.

The starting points, all 10 seeds, store accuracy:

| Arm | MNIST-1D | MNIST | Note |
|-|-:|-:|-|
| `ecosr`, float32 state | 85.94 | 97.20 | the L7a control |
| `sr`, no error carried | 77.20 | 96.56 | the floor to beat |
| `f32`, exact float residual | 87.92 | 97.30 | the ceiling |
| `m8v0`, `m` 8 and `v` float32 | 63.73 | 96.94 | L7b. It decays from a peak of 78 |
| `m16v16`, both linear at 16 bits | 33.21 | 11.33 | L7b. The `v` cliff |

## The prediction, on the record before the run

| Arm | Predicted store accuracy on the ruler | Reasoning |
|-|-|-|
| `A`, `m` 16 and `v` float32 | **85.5 to 86.5** | 16 bits of `m` costs almost nothing. L7b measured +0.06 on the three seeds where `v` held |
| `B`, `m` 16 and `v` `log7` | **85.0 to 86.3** | A 9.1% grid on the step size should cost under one point, because a learning rate is normally chosen to a factor of two |
| `C`, `m` 16 and `v` `log8` | **85.2 to 86.4** | Half the grid of `B`. The prediction is that it is indistinguishable from `B` |
| `D`, `m` 8 and `v` `log7` | **68 to 76** | The `m` leak is a separate leak. The median injection is 1.3 steps wide at 8 bits, so the correction still drains |

The prediction that matters: **`B` passes the bar at 85.77, or comes within one point of it.**

## The four falsifiers

| Number | Claim | Falsified when |
|-|-|-|
| 1 | A zero in `v` is what killed L7b | `B` lands **below 84**. Then the zero was not the cause, and the mechanism story in ADR-036 and ADR-037 is wrong |
| 2 | The 8-bit `m` leak is caused by `m`'s own resolution | `D` lands **above 82**. Then a proper `v` rescues an 8-bit `m`, and the 16-bit `m` claim is wrong |
| 3 | `m` at 16 bits is nearly free | `A` lands **below 85.0**. Then the 16-bit `m` costs more than L7b's three survivors suggested |
| 4 | The step-size grid is a second-order knob | `C` beats `B` by **more than 1.5 points**. Then 9.1% is not fine enough, the format needs a finer grid, and the cost per weight rises |

## The run plan

| Machine | Dataset | Runs | Workers | Estimated |
|-|-|-:|-:|-|
| i5, 4 cores | MNIST | 40 | 4 | 4 hours |
| Ryzen 7 2700X, 8 cores | MNIST-1D, the ruler | 40 | 8 | 9 hours, measured at 5,855 seconds per run in L7b |

Output:

- `out/l7c_w64_t16_f1d_prtn_mecosr_mb16_vb0/` arm `A`
- `out/l7c_w64_t16_f1d_prtn_mecosr_mb16_vlog7s05/` arm `B`
- `out/l7c_w64_t16_f1d_prtn_mecosr_mb16_vlog8s025/` arm `C`
- `out/l7c_w64_t16_f1d_prtn_mecosr_mb8_vlog7s05/` arm `D`

## The paired rule

A result fires when the sign agrees in 8 of 10 seeds **and** the mean difference is above 2 standard errors.

Comparisons that matter:

1. `B` against `A`. The cost of the log format alone.
2. `B` against the L7a control at 85.94. That control lives in a different rung, so it is a comparison of two
   means and not a paired one. Report it as such.
3. `C` against `B`. Whether a finer grid buys anything.
4. `D` against `B`. Whether `m` at 8 bits was ever the problem.

## Checks that must pass before the run counts

| Check | How |
|-|-|
| No code decodes to zero except code 0 | `tests/test_state_quant.py`, every positive value stays positive |
| The error stays inside `2^(step/2)` on `v` | the same test, 18.9% at `log7` and 9.1% at `log8` |
| The default path did not move | one full MNIST run at `m` 8 and a float32 `v` must reproduce the L7b file on all eight epoch lists |
| The span is covered | 41.23 octaves measured, 63.5 covered |
