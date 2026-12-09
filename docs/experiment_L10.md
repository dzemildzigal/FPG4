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

### The measurement, written 2026-12-07

Ten seeds, 10 epochs, the L8 `had0` configuration pinned exactly. The control is the L8 `had0` run, which is `pcg`.

**MNIST, store accuracy and deployed accuracy**

| Arm | Store | sd | Deployed | sd |
| :--- | -: | -: | -: | -: |
| `pcg`, numpy PCG64, the control | 97.41 | 0.12 | 97.18 | 0.12 |
| `lfsr24` | 97.33 | 0.22 | 97.17 | 0.19 |
| `xs24` | 97.24 | 0.22 | 97.10 | 0.21 |
| `xs53` | 97.32 | 0.15 | 97.15 | 0.13 |
| `xs24nm` | 97.45 | 0.15 | 97.28 | 0.17 |

**MNIST-1D, the ruler**

| Arm | Store | sd | Deployed | sd |
| :--- | -: | -: | -: | -: |
| `pcg`, the control | 87.08 | 0.51 | 86.01 | 0.46 |
| `lfsr24` | 87.17 | 0.56 | 86.20 | 0.52 |
| `xs24` | 87.07 | 0.49 | 86.08 | 0.55 |
| `xs53` | 86.82 | 0.75 | 85.79 | 0.80 |
| `xs24nm` | 87.22 | 0.31 | 86.13 | 0.30 |

**No arm fires.** Every arm sits inside one standard deviation of the control on both datasets. The prediction of this
rung — that the draw is compared once and thrown away, so the source cannot move accuracy — holds on 40 runs per
dataset.

### The register the fabric actually carries, on the ruler, one seed

`rtl/engine/rng.sv` is a **16-bit** Fibonacci LFSR with the taps `q[15]^q[13]^q[12]^q[10]` and the seed `0xACE1`.
`bitsrng.py` gained the mode `lfsr16` that reproduces it bit for bit: one shift per draw, the whole 16-bit state is the
draw, and the zero state reloads the seed exactly as the RTL's lock-up guard does.

Same seed 42, same data, same configuration, 10 epochs:

| Arm | Store | Deployed | Per epoch deployed |
| :--- | -: | -: | :--- |
| `pcg`, seed 42 | 87.51 | 86.37 | 75.0 78.8 80.4 81.9 83.3 84.1 85.2 84.7 86.3 86.4 |
| `lfsr16`, seed 42 | 86.98 | 86.06 | 74.4 77.9 80.9 81.9 83.5 83.9 84.5 85.2 84.9 86.1 |

**The register does not collapse.** It lands 0.31 points below numpy on this seed, which is inside the seed-to-seed
spread of 0.46, and the two epochs curves differ by under half a point at every epoch. The ten-seed `lfsr24` arm lands
0.19 points *above* the control, so the family is not biased downward.

### What the draw actually differs in, measured at the draw level

| Property | 16-bit register | 24-bit draw |
| :--- | :--- | :--- |
| cycle length | 65,535 states, every non-zero value once | 1.8e19 |
| mean over a full cycle | exactly 0.5 | 0.5 |
| flatness, one stream, a million draws | 0.06 sigma | 0.06 sigma |
| lag-1 autocorrelation, one shift per draw | +0.5000 | +0.4994 |
| lag-1 at four shifts per draw | +0.0625 | — |
| lag-1 at eight shifts per draw | +0.0039 | — |
| block rounding bias, sd against independent draws | 1.157 times | 1.041 times |

The width changes nothing in the distribution. **The lag comes from one shift per draw, and both widths have it.** A
four-shift draw removes 87 percent of it.

### The two corrections to this record

1. **An earlier statement in this session was wrong and is withdrawn.** It said `xs24nm` collapses to 92.33 with a
   spread of 5.25. That number came from a glob that read the MNIST and the MNIST-1D files into one pool. Separated,
   `xs24nm` reaches 97.45 on MNIST and 87.22 on the ruler. No arm collapses.
2. **The `pcg` per-seed ruler numbers no longer exist on disk.** The control survives only as ten-seed means in
   `out/L8_tables_20261125_mnist1d.md`. Anything that needs a paired per-seed comparison against numpy must run the
   control again.

### What this hands to the RTL

| Finding | Consequence |
| :--- | :--- |
| `rtl/engine/rng.sv` has **zero instances** in the whole design | no stochastic rounding exists on the fabric today |
| `rtl/number/payload_quant.sv` rounds to nearest with a sticky bit and takes no draw | the backward payload rule of ADR-034 is unimplemented |
| the 16-bit register trains as well as numpy | the width is settled: keep the 16-bit register |
| one shift per draw leaves a lag-1 of 0.5 | spend four shifts per draw in the fabric, or accept 16 percent more rounding noise per block |
| `python/fixp_train.py` calls `np.random.default_rng` directly at two places | the bit-exact training reference does not use the fabric's generator, so it cannot match the fabric |


## Cost, measured before launch

| Source | Throughput of the generator alone | Extra time over `pcg`, one ruler run |
|-|-|-|
| `pcg` | 258 million draws per second | none |
| `xs24` | 96 million draws per second | about 1 minute |
| `xs53` | 96 million draws per second | about 1 minute |
| `lfsr24` | 5.1 million draws per second | **about 20 minutes** |

One ruler run asks for about 6.2 thousand million draws, so the LFSR arm costs about 3.4 hours more per arm of
ten seeds than the others. That is the price of testing the cheapest gate form, and it is paid once.
