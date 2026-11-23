# ADR-037: the second moment carries an exponent, not a block scale

| | |
|-|-|
| Status | **Decided** 2026-11-23. Two candidates go to the L7c run. The run settles which one |
| Supersedes | nothing |
| Amends | ADR-036, which assumed one linear block format for both optimizer tensors |
| Code | `python/l3.py`, `quant_state_log` and `FPG4_V_LOG`; `python/runs_l7c.py` |
| Run | `docs/experiment_L7c.md` |

## The problem this answers

Adam keeps two tensors per weight, and L7b measured what happens when they are stored on the same linear
block grid that the weights use.

`m` is a gradient. Inside one block of 16 it spans a factor of tens, and a linear grid at 16 bits holds it.
Measured: +0.06 against the float state on the three seeds where the other tensor held.

`v` is a **squared** gradient. Squaring squares the ratio. Measured on one real batch of MNIST, inside one
block of 16, the spread of `v` reached 1.0e23. A linear grid anchored at the block maximum has a resolution of
`amax/(2^(B-1)-1)`, so it needs 41 bits to resolve a span that wide inside one block. At 16 bits, 57.6% of W1
rounds to zero.

**The size of a step in the loss.** Adam computes `lr * m̂ / (sqrt(v̂) + eps)` with `eps` at 1e-8. When `v̂`
rounds to zero, `sqrt(v̂)` is zero, the divisor is `eps` alone, and the step is about 1e8 times too large. L7b
measured the result: `m16v16` fell from 68 to 10 in a single epoch on 5 of 10 seeds.

So the fault is the FORMAT, not the width. A linear grid cannot hold a squared gradient at any width the part
can pay for.

## The decision

**The second moment is stored on a logarithmic grid.** One shared exponent per block of 16, and a code offset
that counts down from it in steps of a fixed number of octaves.

| Field | Bits | What it holds |
|-|-:|-|
| Base exponent `E = ceil(log2(amax))` | 8 | One per block of 16. A power of two, so it needs no mantissa. This is the E8M0 shape |
| Offset code `c` | 7 or 8 | One per value. Decodes to `v̂ = 2^(E - (c-1)*step)` |

**Two candidates go to the run, and the run decides.**

| Candidate | Code bits | Step | Octaves covered | Max error on `v` | Max error on the step size `1/sqrt(v)` | Bits per weight |
|-|-:|-:|-:|-:|-:|-:|
| `log7` | 7 | 0.5 | 63.5 | 18.9% | **9.1%** | 7.5 |
| `log8` | 8 | 0.25 | 63.8 | 9.1% | **4.4%** | 8.5 |

The bits per weight count the 8-bit shared exponent as 8/16 of a bit.

## The three rules that come with it

**Rule 1. No code may decode to zero except code 0, and code 0 means `v` is exactly zero.**
This is the rule that removes the hazard. It is checked in `tests/test_state_quant.py`: every positive value in
the input must come out positive.

**Rule 2. The grid top sits at or above the block maximum, never below.**
`E = ceil(log2(amax))`, so the largest value in a block lands on a code at or under the top, and rounding to the
nearest code is what sets the error. Rounding down the block maximum would make the step too large, which is
the dangerous direction.

**Rule 3. A value below the bottom code saturates upward, to the smallest code.**
This stores a `v` larger than the truth, so the step is smaller than the truth. The error is bounded by the
excess of the block span over the covered range, and it is the safe direction. Measured on a block spanning 80
octaves at `log7`: the deepest value is stored 2^17 times too large, so its step is 358 times too small. That
entry learns almost nothing for that step. No entry can blow up.

## The span measurement that set the width

`v` after 25 real batches of MNIST, width 64, block of 16, counting only the non-zero values.

| Layer | Share of entries with non-zero `v` | Span p50 | p95 | p99 | Max |
|-|-:|-:|-:|-:|-:|
| W1 | 67.5% | 32.33 | 39.21 | 40.58 | **41.23** |
| W2 | 96.2% | 22.47 | 31.27 | 32.51 | 32.82 |
| W3 | 98.1% | 17.80 | 28.59 | 29.93 | 30.26 |

The worst case is 41.23 octaves, in W1. Coverage at each width:

| Code bits | Step | Covered | Against 41.23 |
|-:|-:|-:|-|
| 4 | 0.5 | 7.5 | too narrow |
| 5 | 0.5 | 15.5 | too narrow |
| 6 | 0.5 | 31.5 | too narrow |
| **7** | **0.5** | **63.5** | **passes with 22 octaves of margin** |
| **8** | **0.25** | **63.8** | **passes with 22 octaves of margin** |

Six bits is not enough. Seven is the first width that covers the measured worst case with margin. That is why
the candidates are 7 and 8 and not 4 and 8.

## What this costs in fidelity, stated as a deviation

**This is not Adam. It is log-quantized Adam, and the difference is in the algorithm, not only in the
implementation.**

The step size per weight is proportional to `1/sqrt(v̂)`. With `v` on a grid, that reciprocal can only take
the values the grid allows, so the effective learning rate of each weight moves on a **multiplicative grid of
9.1% (`log7`) or 4.4% (`log8`)** instead of a continuum.

| Quantity | Adam | `log7` | `log8` |
|-|-|-|-|
| Step size | continuous | 9.1% grid | 4.4% grid |
| Step size when `v` saturates low | n/a | up to 358 times too small | up to 358 times too small |
| Direction of every error | n/a | bounded multiplicative | bounded multiplicative |

A 9.1% wobble on the learning rate is normally harmless, because a learning rate is chosen to a factor of
about two and a schedule moves it by decades. That is the argument for accepting it. **The run is the test of
that argument, not the reasoning.**

## What the datapath gains

With `v` stored as an exponent, the reciprocal square root stops being a computation.

`1/sqrt(2^x) = 2^(-x/2)`. A shift of the exponent field by one bit, and one multiply by the constant
`1/sqrt(2)` when the exponent is odd after that shift. The multiply by a constant is a shift and an add.

| Operation | Before, with a linear `v` | After, with a logarithmic `v` |
|-|-|-|
| `sqrt(v)` | fixed-point square root, several cycles, a datapath of its own | not needed |
| `1/sqrt(v)` | a divider, or a reciprocal table plus a multiply | shift of the exponent field |
| The Adam step per weight | multiply and divide | shift and multiply |

This is the reason the format is worth its fidelity cost. The injection arithmetic of ADR-036 step 3 was the
last item in the loop with no fixed-point answer. A logarithmic `v` gives it one.

## Cost of the whole state

54,912 weights at width 64. The FP4 weight store is 4.5 bits per weight. Each BRAM36 holds 36,864 bits.

| State | Bits per weight | BRAM36 | Share of the 140 on the part |
|-|-:|-:|-:|
| `m` 16 + `v` `log7` + store | 28.0 | 41.8 | **29.8%** |
| `m` 16 + `v` `log8` + store | 29.0 | 43.2 | **30.9%** |
| `m` 16 + `v` 16 linear + store, the L7b candidate that failed | 36.5 | 54.4 | 38.8% |
| `m` 32 + `v` 32 + store, the L7a guidance run | 68.5 | 102.0 | 72.9% |
| plus a float32 master weight | 100.5 | 149.7 | 106.9%, it does not fit |

## Alternatives rejected, and why

| Alternative | Why it is rejected |
|-|-|
| A wider linear grid for `v` | 41 bits are needed for the measured span. The part does not have them |
| Per-value floating point for `v` | That is a float unit, which the XC7Z020 does not have |
| One `v` per block of 16 instead of per weight | Cheaper by 16 times, but it is a different optimization algorithm, not a format choice. It needs its own experiment |
| Skip `v` and use sign-SGD or Lion | Legitimate, and it is a separate question about which optimizer to use. Recorded as open, see below |
| Keep a float32 `v` only for the first epochs, then quantize | The state must be the same size at every step or the memory has to hold both |

## The open question this ADR does not answer

**Which optimizer should FPG4 use at all.** L7b showed that the state format can decide whether a mechanism
works. That makes the state cost a first-class selection criterion, next to accuracy. Optimizers differ by
more than an order of magnitude in state cost.

| Optimizer | State per weight | Shape of the state | Needs `v` |
|-|-:|-|-|
| SGD | 0 | nothing | no |
| SGD with momentum | 16 | `m` only | no |
| Lion | 1 to 8 | sign of `m` | no |
| **Adam, log-quantized** | **28** | `m` 16 plus `v` `log7` | yes |
| Adafactor | about 0.06 on W1 | row and column sums | yes, but factored |
| Muon | 16 | momentum matrix only | no |

A shortlist of optimizers whose state the part can hold, and one measured comparison on the ruler, is the
subject of its own ADR. It is not decided here and no code for it exists.

## Consequences

1. `quant_state_log` in `python/l3.py` and `FPG4_V_LOG`, with the linear grid kept beside it so the two formats
   can be compared on the same code.
2. `python/runs_l7c.py` runs the two candidates with `m` at 16 bits, plus `m` at 8 bits to test whether a proper
   `v` rescues it, plus `m` 16 with a float32 `v` to isolate the cost of `m` alone.
3. `tests/test_state_quant.py` must hold every positive value positive, and must hold the error inside
   `2^(step/2)`.
4. The default path stays bit-identical: one full MNIST run at `m` 8 and a float32 `v` reproduced the L7b run
   on all eight epoch lists.
5. `docs/datapath.md` gains the shift-based `1/sqrt(v)` when this ADR is accepted by a run that passes.
