# L7d. Store the reciprocal root, so the decode is a shift

**Rung L7d sits between L7c and L9.** L7c measured the second moment on a logarithmic grid and passed the bar at
87.08. It stores `v` and decodes `v`. The update does not use `v`, it uses `1/sqrt(v)`.

**The question of this rung.** Does storing `1/sqrt(v)` directly, on a one-octave grid, keep the accuracy that
L7c measured, and does that remove the last multiplier from the optimizer datapath?

## 1. Why a two-bit code was not run, which Dzemo asked for

`v` is the second moment of Adam, a running mean of the squared gradient. The grid is a shared exponent per block
of 16 plus an offset code that counts down in fixed steps. A code of `c` bits covers `2^c - 2` steps, because
code 0 belongs to `v` exactly zero.

`v` inside one block of 16 spans up to 41 octaves, measured on 25 real steps of MNIST at width 64. So a short
code cannot reach the small values, and a value below the lowest code rounds UP. `sqrt(v)` then comes out too
large, the step comes out too small, and that weight freezes. The direction is safe, the weight never blows up,
but it stops learning.

**The measured share of non-zero `v` values that the code can hold**, on the same 25 steps:

| Code bits | Coverage at 1 octave per step | W1 holds | W2 holds | W3 holds |
|-:|-:|-:|-:|-:|
| **2** | 2 octaves | **44.1%** | **25.3%** | **17.0%** |
| 3 | 6 octaves | 80.0% | 72.9% | 70.2% |
| 4 | 14 octaves | 97.6% | 98.1% | 94.7% |
| 5 | 30 octaves | 100.0% | 100.0% | 100.0% |
| 6 | 62 octaves | 100.0% | 100.0% | 100.0% |
| 7 | 126 octaves | 100.0% | 100.0% | 100.0% |

At half an octave per step, 2 bits holds 21.8% of W1 and 3 bits holds 58.6%. The rest of the values clamp, at a
median of 5.9 to 7.1 times too large for the two-bit code.

**So a two-bit code freezes 56% of W1, 75% of W2 and 83% of W3.** That is why the answer to "why not log2" is a
coverage number and not an experiment. A five-bit code is the smallest one that holds everything.

Two notes on the measurement. It ran with `FPG4_VDUMP=25`, the state left at float32, and it was read from the
`v` the loop actually carries. The span table in the probe prints `inf` for W1 at block 16 because the MNIST
border pixels give exact zeros, and a block containing one zero has a ratio of infinity. The hold table masks the
zeros, which is why it is the table to read.

## 2. The format

Store `r = 1/sqrt(v)` on the same logarithmic grid: one 8-bit exponent per block of 16, and an offset code that
counts down in fixed octave steps.

The span halves, because `log2(r) = -log2(v)/2`. W1 spans 41.23 octaves in `v` and 20.6 in `r`.

| Arm | Code bits | Octaves per step | Error on the step size | Bits per weight | Share of the part |
|-|-:|-:|-:|-:|-:|
| `r5` | 5 | 1.0 | **41%** | 26.0 | **27.7%** |
| `r6` | 6 | 0.5 | 19% | 27.0 | 28.7% |
| `r7` | 7 | 0.25 | **9.1%** | 28.0 | 29.8% |
| `log7`, the L7c winner, stores `v` | 7 | 0.5 on `v` | 9.1% | 28.0 | 29.8% |

The step goes as `1/sqrt(v)`, so an error of `s` octaves on `v` becomes `s/2` on the step. `log7` at half an
octave on `v` and `r7` at a quarter of an octave on `r` have the same fidelity, which is why `r7` is the control.

**What the format buys is arithmetic, not bits.** Decoding `v` needs `2**(-e/2)`, and a half exponent is not a
shift, so it costs one multiply by `1/sqrt(2)` whenever `e` is odd. Decoding `r` needs `2**e`, which is a barrel
shift. `r5` and `log7` cost the same 26 to 28 bits for the same coverage, and only `r5` has no multiplier.

## 3. The measurement, written before the run

Three arms on MNIST, ten seeds, ten epochs, width 64, cell `DAW`, config `a6-e6m2`.

| Arm | Prediction |
|-|-|
| `r7` | within one standard error of 87.08, the `log7` number on the same seeds |
| `r6` | 85.5 to 87.0 |
| `r5` | 80 to 87 |

**The falsifier that voids the others.** If `r7` does not land within one standard error of 87.08, the rewrite is
not faithful, and no number from `r6` or `r5` counts. That is a check on the code, not on the format.

**The second falsifier.** If `r5` lands more than two standard errors below `r7`, then a 41% error on the step
size is too coarse, and the one-octave grid is dead while the half-octave one survives at six bits.

MNIST is the only dataset for this rung. It cannot separate these arms on accuracy, so the numbers answer "does
it break" and the datapath answers "is it cheaper". A ruler run is available if `r5` looks healthy.

## 4. How it runs

`python/runs_l7d.py` with `VK` in `r5`, `r6`, `r7` or `log7`. Output directory
`out/l7d_w64_t16_f1d_prtn_mecosr_mb16_vlogr<B>s<step>/mnist/`.

`out/run_l7d.sh` waits for `runs_l9.py` to leave the machine, runs `r7`, `r6` and `r5` in that order, and then
runs `python/l7d_report.py`, which writes the tables without spending any tokens.

`l3.py` gained `FPG4_V_LOG_R` and `quant_state_log_r`. The patch is inert for every earlier rung: ten real
training steps through the pre-patch file and the current file give a worst weight difference of **0.0**, and the
three state quantizers return identical arrays.
