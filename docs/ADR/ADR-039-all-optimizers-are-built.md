# ADR-039. Every optimizer rule is built, and the user picks one at run time

**Status:** Decided 2026-11-24 by Dzemo.
**Amends:** ADR-038, which recorded Adam as the one optimizer for the RTL.

## The decision

The engine carries all six rules: **Adam, Adafactor, Muon, SGD with momentum, Lion and plain SGD**. The rule is a
compile-time parameter of the optimizer block and a field in the run header, so the person using the engine
chooses it per model. The engine does not ship with a hard-wired rule.

## Why this is the right call for a general engine

L9 measured a real price list. Adam holds 87.08 on the ruler at 28.0 bits per weight. Adafactor reaches 82.18 at
20.65 bits. Muon reaches 80.80 at 20.50 bits. Lion at 8 bits reaches 73.29 at 12.50 bits. Plain SGD reaches 62.27
at 4.50 bits. **No single rule is right for every architecture, and the numbers say the price of a cheap rule is
between 4.9 and 24.8 points on the dense MLP.**

A CNN, a recurrent net or an attention block has a different loss surface, a different gradient distribution and
a different memory budget. Hiding one rule behind the hardware would force every future architecture onto the
dense-MLP answer. The scope rule of 2026-11-20 says the optimizer decision is made per architecture, and a
rule the user can choose is the only way to honour that rule in hardware.

## What it costs, in the order that matters

| Consequence | Number |
|-|-|
| The state memory must hold the LARGEST rule, so the budget is Adam's | **28.0 bits per weight, 41.7 of the 140 BRAM36 tiles, 29.8% of the part** |
| The 25% target is therefore decided by the worst rule, not by the rule in use | unless the memory map is a compile-time parameter |
| Muon needs `_newton_schulz5` per step | 5 iterations, 2 matrix multiplies each, **10 extra GEMM passes**, measured 89% overhead at batch 128 |
| Adafactor needs a row accumulator and a column accumulator | one extra adder tree on each axis of the weight tile |
| Lion refuses error compensation by construction | measured in L9. The injection block needs one bypass mux |
| Six rules share one adder array | the verification surface grows by 6, and only Adam can be signed off on silicon first |

**The state budget of a user-chosen rule is not smaller than Adam's** unless the designer recompiles the memory
map. Saying "the user picks SGD and saves 37 tiles" is false while the same memory must be able to hold Adam. That
distinction must be on the run header or it will mislead whoever reads it.

## The RTL shape this implies

One adder array, one quantizer, one shift-based second-moment decode, and a rule field that selects the update.
The rules decompose as:

| Rule | What it needs beyond one adder array | Shares with |
|-|-|-|
| SGD | nothing | all |
| SGD with momentum | `m` | Adam's `m` path |
| Lion | `sign(g)`, one buffer | SGD with momentum's `m` path |
| Adam | `m`, `v` on the log grid, `1/sqrt(v)` by shift | Adafactor's row path for `v` |
| Adafactor | row and column `v`, no square root after the decay | Adam's `v` path, minus the shift |
| Muon | `m`, plus Newton-Schulz on the fabric | Adam's `m` path, plus the GEMM array |

**Five of the six rules use no arithmetic that the engine does not already have.** Muon is the one that needs the
matrix multiply array as part of the update, and that is measured to be the expensive one.

## What is recorded and what is not

- **Recorded:** the six rules, the run-time selection, the state budget being the maximum, and Muon's extra passes.
- **Not recorded:** that every rule has been measured in hardware. Only Adam has a full accuracy measurement on
  the ruler. The other five have accuracy measurements, not silicon.
- **Not touched:** `docs/spec.md`. The format and the datapath are unchanged by this ADR.
