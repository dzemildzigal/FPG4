# Rung L10a. Does the source of the uniform draw cost accuracy?

**Question**: every stochastic rounding decision in the engine is `draw < t`, where `t` is the position of a
value inside its grid step. The RTL cannot draw a float. It has a shift register and it takes the high bits.
So the engine's draw is coarser and more regular than numpy's. **Does that cost accuracy?**

**Where it comes from**: Dzemo, 2026-11-26, in his words: "shift-reg draws in place of numpy draws that must be
simulated and tested between the two, how different or similar are they". This rung is that test.

**The mechanism is one comparison.** The quantizer never uses the draw as a number. It uses it once, as
`draw < t`. So the only property that matters is whether the fraction of draws below `t` equals `t`, for the
values of `t` the run actually produces. That is measured directly, at the draw level, before any training run.

## The four sources

| Arm | Generator | Bits per draw | Distinct levels | What it isolates |
|-|-|-:|-:|-|
| `pcg` | numpy PCG64, the control | 53 | 9.0e15 | the source every rung before L10 used |
| `xs24` | xorshift64*, high 24 bits | 24 | 1.68e7 | **the width of the draw**, with the same generator as `xs53` |
| `xs53` | xorshift64*, high 53 bits | 53 | 9.0e15 | the same generator, full width. The pair `xs24`/`xs53` is the width question alone |
| `lfsr24` | a 64-bit Galois LFSR, one output bit per step, 24 steps per draw | 24 | 1.68e7 | **the generator family**, and the cheapest form in gates |

`lfsr24` is the form the hardware would take. A 64-bit register, one XOR and one shift per step, 24 steps per
value, or 64 bits per clock if the draws are packed. It is maximal length, so its period is 1.8e19 states, and
a run of the ruler asks for about 6.2e9 draws. **The sequence does not repeat inside a run.**

## The configuration, and why it is pinned

All arms run the L8 `had0` configuration, because that arm already carries the `pcg` number:

| | |
|-|-|
| `pcg` control, ruler | **87.08** store, 86.01 deployed (L8, 10 seeds) |
| `pcg` control, MNIST | **97.41** store, 97.18 deployed (L8, 10 seeds) |

| Setting | Value |
|-|-|
| rotation | none |
| forward | 1D block along the contraction axis, payload round to nearest, scale nearest |
| backward | 16 by 16 tile, payload stochastic, scale rounded up |
| scale | UE6M2 at `amax/6` |
| `m` | 16 bits |
| `v` | 7-bit half-octave log grid on `v` |
| residual | none |
| error compensation | into `m` |
| accumulator | 48 bits |
| seeds | 42, 4242, 424242, 123, 456, 789, 1010, 2020, 3030, 4040 |

## The prediction, written on 2026-11-26 before any arm ran

| Arm | Predicted store, ruler | Predicted store, MNIST | Why |
|-|-:|-:|-|
| `xs24` | 86.6 to 87.3 | 97.2 to 97.4 | 24 bits is 16.7 million levels and every `t` the quantizer forms is a ratio of small integers, so the grid is far finer than the decision needs |
| `xs53` | 86.8 to 87.3 | 97.2 to 97.4 | the same generator at full width. **It should land within 0.1 of `xs24`, and if it does not, the width is not the mechanism** |
| `lfsr24` | 86.5 to 87.3 | 97.1 to 97.4 | a maximal-length LFSR is a uniformly distributed sequence with a flat spectrum. Its weakness is linearity, and a threshold comparison cannot see linearity |

**My honest expectation**: no arm fires against `pcg`. The draw is compared once and thrown away, and a shift
register produces a sequence that passes every test a threshold comparison makes. The risk I rate highest is
`lfsr24`, at 24 bits, because 24 overlapping bits of one linear recurrence are the least independent thing in
the set.

## The falsifiers, written before the run

| # | Falsifier | What it means if it fires |
|-:|-|-|
| 1 | any arm is more than **2 standard errors below** `pcg` on the ruler | the source is a mechanism loss and the RTL must carry a better one, a counter-based mixer for example |
| 2 | `xs53` minus `xs24` fires | the width of the draw matters and 24 bits is not enough |
| 3 | `lfsr24` fires while `xs24` does not | the family matters, and the cheapest form in gates is the wrong one |
| 4 | an arm is more than **1 point above** `pcg` | the draws are adding noise that happens to help. That is not a gain, it is a second stochastic regularizer, and it must be recorded as such and not banked |

## The limit of this rung, stated on the record

The Python model holds 65,536 independent register states and advances them together, so that one numpy call
gives 65,536 draws. The hardware holds one state per payload quantizer per lane, so 4 to 16 states. **So this
rung tests the generator and the width, and it does not test the consumption order**, that is, whether
neighbouring values in one block receive draws that are correlated.

That matters because a single hardware stream hands 16 consecutive draws to the 16 values of one block, and a
shift register's consecutive outputs are the most correlated part of its sequence. The Python arms cannot see
that at this scale. **The fix is a draw-level test at block width, and it is the next thing on this rung**: feed
the real `t` values of one block to 16 draws taken consecutively from one state, and compare the number of
up-roundings against the exact expectation. That test costs seconds and it closes the limit.

## Output

`out/l10a_w64_t16_f1d_prtn_mecosr_rng<mode>_mb16_vlog7s05/<dataset>/`

## Cost, measured before launch

| Source | Throughput of the generator alone | Extra time over `pcg`, one ruler run |
|-|-|-|
| `pcg` | 258 million draws per second | none |
| `xs24` | 96 million draws per second | about 1 minute |
| `xs53` | 96 million draws per second | about 1 minute |
| `lfsr24` | 5.1 million draws per second | **about 20 minutes** |

One ruler run asks for about 6.2 thousand million draws, so the LFSR arm costs about 3.4 hours more per arm of
ten seeds than the others. That is the price of testing the cheapest gate form, and it is paid once.
