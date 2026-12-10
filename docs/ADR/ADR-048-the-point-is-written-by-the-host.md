# ADR-048. The point P is a host-written descriptor field

**Status:** Accepted 2026-12-07, from the three-seed measurement in `docs/experiment_point_training.md`. This record
replaces the open question left by ADR-047 on where P comes from during training.

## The question

Every layer's integer sums count in a power of two, and that power is the layer's point P. The encoder needs P to
compute each block's shift, and softmax needs P to convert the last layer's sums to Q16 nats. The question was who
computes it:

1. the **host**, once per calibration window, written into the descriptor, or
2. the **fabric**, every run, from the exponents it sees.

Option 2 needs a minimum-exponent tracker in hardware. Option 1 needs nothing new in the fabric, because the
descriptor already carries `p_exp` per layer and the encoder already applies it.

## What was measured

Three paired seeds, MNIST-1D, 31,250 steps each, same batch order, same 16-bit LFSR draws, rung `full`.

| Arm | Where P comes from | Accuracy, three seeds | Mean | Final training loss | Mean loss |
| :--- | :--- | ---: | ---: | ---: | ---: |
| live `lo` | recomputed every step, `max(lo, hi - 24)` | 88.00 / 87.13 / 87.47 | **87.53** | 0.3532 / 0.3661 / 0.3627 | **0.3606** |
| live `top` | recomputed every step, `hi - 24` | 87.18 / 86.85 / 86.63 | **86.89** | 0.3673 / 0.3607 / 0.3649 | **0.3643** |
| held 39 | calibrated on the 39 steps just trained, then held | 87.16 / 85.83 / 88.31 | **87.10** | 0.3769 / 0.3822 / 0.3588 | **0.3726** |

Three facts from those runs:

- **`lo` decides the point on 100.0 percent of steps in every layer of every seed.** The quietest block in the layer
  picks it, and one block crossing zero moves the point 14 bits in a single step.
- **`hi - 24` spans only 3 to 5 bits over a whole run**, and no term dropped under it: the smallest term landed at
  `E` between -13 and 0 against a drop bound of -21.
- **Holding a calibrated point costs 0.0120 nats of training loss, 3.3 percent**, and the gap opens at epoch 5 and
  never closes. The accuracy difference, -0.43 +/- 0.65 points, could not see that.

## The decision

1. **P is computed by the host and written into the layer descriptor.** The fabric reads it and shifts by it. No
   minimum-exponent tracker, no maximum-exponent tracker, no exponent register in the datapath.
2. **The host recalibrates once per epoch** with the rule `P = max(lo, hi - 24)` over the examples trained upon in
   that epoch. That is the `lo` rule, because it is the one that trains best, not the one that is most stable.
3. **A layer holds one point for the whole window.** The measured cost of that is the 0.0120 nats above, and it is
   accepted rather than removed.
4. **The rule is never fitted to a loss.** `lo` and `hi` are read from the scale codes the datapath already produces,
   and the point is a function of them.
5. **Inference does not take part.** The points of a fixed model come from one calibration pass over the training set
   and never change at run time. `export_store.py` publishes them, and it publishes the softmax input shift with them.

## What this does not decide

- How often the host should recalibrate when the learning rate changes. Continual learning is a separate measurement,
  and the 39-step window is an epoch of this dataset, not a rule about learning rates.
- Whether a percentile of the live exponents beats both rules. It was the middle option and it is not measured.
- The size of the window in wall time on the board. On the Ryzen a window is one epoch; on hardware the host has to
  stop, read the exponents, and write the descriptor, and that cost is not measured yet.

## The record of a wrong turn, kept

Two predictions were made and both are falsified: that `top` would land within 0.3 points of `lo` on every seed,
and that the held arm would land within 0.5 on every seed. The first lost 0.65 points averaged, the second spread
1.13 points across three seeds. The measurement that settled the question was the training loss, not the accuracy.
