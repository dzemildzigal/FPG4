# ADR-035: The FP4 training mechanism is the store draw alone, and the residual grid is the wall

**Issue**: L6 removes the master weight. Six mechanisms were built and measured for that job. The question
is which one the project keeps, and what a residual tensor actually buys on the target part.

**Decision**: **The mechanism the project keeps is stochastic rounding of the store, with no residual
tensor.** The store is projected onto the FP4 grid with a drawn code, and nothing is carried forward. Every
arrangement that keeps the leftover in a second FP4 tensor is rejected. The exact float residual is kept
only as the ceiling measurement, and its numbers are guidance only.

**Status**: Accepted, 2026-11-20. The code and the run files that decide it are in commit `03920ba`. It sits
under ADR-028 (L6 has two forms) and it sets the target of ADR-029 (L7).

**Group**: experiment protocol, format, storage.

**Assumptions**:

1. MNIST-1D is the ruler. MNIST is saturated at this width: every mechanism lands inside the float seed
   spread, so MNIST cannot rank arms. MNIST is kept because it shows a mechanism that fails outright.
2. The optimizer state stays float32. That is L6a of ADR-028. L6b, with FP4 `m` and `v`, is **not run**.
3. The float32 simulation is the measurement instrument. It measures accuracy. It does not measure area.

**Constraints**:

1. The target part XC7Z020 has no float unit. Anything that needs float arithmetic is guidance only.
2. The weight store is 54,912 weights at width 64, which is 6.7 BRAM36 at 4.5 bits per weight, or 4.8% of
   the part's 140 blocks.
3. One encoder pass over all weights is 13,728 cycles at 4 weights per cycle, which is 143 µs at 96 MHz.

**Positions**:

1. Keep a residual tensor in FP4 and refuse the master. Arms `fp4`, `srfp4`, `rtnsr`.
2. Keep no residual and draw the store. Arm `sr`.
3. Keep an exact float residual. Arm `f32`. This is a master weight under another name.
4. Draw the store and keep a drawn FP4 residual as well. Arm `srfp4`.

## Argument

Every arm is one setting of two switches: the store rule (nearest code or drawn code) and the residual rule
(no residual, exact float, nearest FP4, drawn FP4). Width 64, cell DAW, configuration `a6-e6m2`, 10 epochs.

**Every arm, store accuracy, 10 seeds.** `store` reads the weights from the FP4 store with float
activations. `deployed` is the FP4 model.

| Arm | MNIST store | MNIST deployed | MNIST-1D store | MNIST-1D deployed |
|-|-:|-:|-:|-:|
| `none` | 39.68 (1.54) | 38.02 | 27.23 (0.92) | 26.52 |
| `fp4` | 90.69 (0.41) | 89.91 | 57.06 (0.79) | 54.86 |
| `srfp4` | 96.84 (0.17) | 96.61 | 73.57 (1.21) | 72.37 |
| `rtnsr` | 96.58 (0.14) | 96.18 | 74.29 (0.64) | 71.75 |
| `sr` | 96.56 (0.15) | 96.32 | **77.20 (0.71)** | **75.83 (0.70)** |
| `srf32`, 1 seed | not run | not run | 85.42 | 84.29 |
| `f32` | 97.30 (0.12) | 97.05 | 87.92 (0.61) | 86.77 |

**The 2 by 2, MNIST-1D, seed 42, so every cell is the same seed.** One switch moves per row or column.

| | exact residual | drawn FP4 residual | nearest FP4 residual |
|-|-:|-:|-:|
| nearest store | 88.28 `f32` | 73.14 `rtnsr` | 55.48 `fp4` |
| drawn store | 85.42 `srf32` | 73.26 `srfp4` | not run |

| Switch moved | What it measures | Cost, points |
|-|-|-:|
| residual exact to drawn FP4, nearest store | the residual grid | **−15.14** |
| residual exact to drawn FP4, drawn store | the residual grid | **−12.16** |
| store nearest to drawn, exact residual | the store draw | −2.86 |
| store nearest to drawn, drawn FP4 residual | the store draw | +0.12 |

**The residual grid costs 12 to 15 points. The store draw costs 0.1 to 2.9, and with a drawn residual it
is a wash.** The cost is not an
interaction between the two switches. It is the grid applied to the leftover.

**The decisive row.** The nearest store with a drawn FP4 residual gives 74.29. The drawn store with no
residual gives 77.20.

| Comparison, MNIST-1D | Delta | se | Agree | 2 se | Fires |
|-|-:|-:|-:|-:|-|
| `rtnsr` against `sr`, store | **−2.91** | 0.26 | 10 of 10 | 0.51 | **YES, against the residual** |
| `rtnsr` against `sr`, deployed | **−4.07** | 0.27 | 10 of 10 | 0.54 | **YES, against the residual** |
| `srfp4` against `sr`, store | −3.62 | 0.47 | 10 of 10 | 0.95 | YES, against the residual |
| `rtnsr` against `srfp4`, store | +0.71 | 0.45 | 6 of 10 | 0.89 | no |

The first two rows are the argument. **An FP4 residual costs BRAM and cycles and lands below doing
nothing.** The fourth row says the store draw makes little difference once the residual is drawn, which
means the residual draw is what moves the result, not the store draw.

| Comparison against `f32`, MNIST-1D | Delta | se | Agree | 2 se | Fires |
|-|-:|-:|-:|-:|-|
| `sr` | −10.72 | 0.24 | 10 of 10 | 0.47 | YES |
| `rtnsr` | −13.63 | 0.23 | 10 of 10 | 0.46 | YES |
| `srfp4` | −14.34 | 0.52 | 10 of 10 | 1.04 | YES |
| `fp4` | −30.86 | 0.35 | 10 of 10 | 0.71 | YES |
| `none` | −60.68 | 0.31 | 10 of 10 | 0.63 | YES |

**Why the residual grid fails, measured.** A block holds 16 values and one scale, and the residual is a
second block with its own scale. The scale of a residual block is set by the largest leftover in it, so the
typical leftover sits far below that scale. The measurement at epoch 3 of a 300-step probe: 32% of residual
entries round to exactly zero, and 11% of the residual is destroyed per step. The quantizer is nearly
unbiased, with a slope of 0.99, so the loss is dispersion and not bias. **The destroyed part never comes
back, because there is no record of it.** The tracked weight, which is the store plus the residual in float,
peaks at 78.55 at epoch 4 and ends at 76.16, while the `sr` arm ends at 77.23, its highest value.

**Why the store draw survives.** A drawn store removes the bias of each step and keeps no record. It is
unbiased step by step, so the error does not compound. It costs one fit/unfit bit on the addend, which
ADR-034 already pays for.

## Implications

1. **The L6 end state is `sr`.** On the ruler it gives 77.20 store and 75.83 deployed. It costs zero
   memory and zero cycles beyond the mux that ADR-034 already needs. **FP4-usable.**
2. **The gap that remains, against the exact float residual:** 10.72 on the ruler, 10.94 on the deployed
   model. Against MNIST it is 0.74 and 0.73.
3. **Dropping the master saves 31.8% of the training state, not everything.** Per weight, the state is the
   store at 4.5 bits plus `m` at 32 plus `v` at 32, which is 68.5 bits. With a float32 master it is 100.5
   bits. The saving is 32 of 100.5 bits. The state is dominated by `m` and `v`, which is why ADR-028's
   L6b is worth more than the removal of the master.
4. **The residual question is closed for FP4.** Four arrangements were measured. None is worth its cost.
   A later rung may revisit the residual with a different residual format, and it must beat 77.20 to matter.
5. **The target of L7 is now a number.** L7 must close 10.72 points on the ruler without a residual tensor.
   That is ADR-029, and the experiment is ADR-036.

**Related decisions**: ADR-028, ADR-029, ADR-032, ADR-033, ADR-034, ADR-036.

**Related requirements**: no master weights, the fabric owns the training state, the datapath has no float
unit, area first and power second.

**Related artifacts**: `python/l3.py` (seven arms through one `to_store`), `python/runs_l6.py`,
`out/L6f_report.md`, `out/L6e_diag_report.md`, `out/L6e_conclusion_20261120.md`,
`out/L6d_conclusion_20261120.md`, `docs/experiment_L5.md` (the rung below).

**Related principles**: measure a mechanism before you trust it, and a mechanism that costs memory must
beat one that costs nothing.

**Notes**:

1. **Two predictions of mine are on the record as wrong, and both were caught by falsifiers written before
   the run.** I predicted `rtnsr` at 78 to 84 from 300 steps of a 12,800-sample probe. It gave 74.29. I
   claimed the store draw was the cause; the 2 by 2 shows the residual grid is the cause. The `srf32`
   prediction of at least 84 was correct, at 85.42.
2. **MNIST separates only the collapse.** On MNIST, `sr`, `srfp4` and `rtnsr` span 0.28 points, against a
   seed spread of 0.17. Every ranking of these arms comes from MNIST-1D.
3. **All area and cycle numbers in this record are estimates.** E9 with Vivado replaces them.
4. **`srf32` is one seed.** It exists to close one cell of the 2 by 2, not to support a decision, and no
   decision here depends on it.
