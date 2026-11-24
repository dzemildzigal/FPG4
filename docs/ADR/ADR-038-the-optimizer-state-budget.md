# ADR-038: the optimizer state budget, and the rule that carries it

| | |
|-|-|
| Status | **Decided** 2026-11-24. Measured on the ruler, ten seeds per arm |
| Supersedes | nothing |
| Amends | ADR-036 and ADR-037, which named the state width but never compared rules |
| Code | `python/optim.py`, `python/l3.py` behind `FPG4_OPT`, `python/runs_l9.py` |
| Run | `docs/experiment_L9.md`, `python/l9_verdict.py`, `out/L9_conclusion_20261124.md` |

## The question

The rung asked which optimizer rule gives the most accuracy for the smallest state that the part can hold.

Everything below L9 assumed Adam. That assumption costs memory. Adam keeps two tensors per weight. ADR-037
closed the format of those two tensors at 28.0 bits per weight, which is 29.8% of the XC7Z020 block memory.
The project carries a standing target of 25%.

Other rules exist. SGD keeps nothing. Heavy ball keeps one tensor. Lion keeps one coarse tensor. Muon keeps
one tensor and orthogonalizes the update. Adafactor keeps one tensor plus a row vector and a column vector.
Each was written from its published definition, not from memory, and each was checked by hand in
`python/tests/test_optim.py`, 47 checks.

The question was whether any of them buys back the memory without paying accuracy.

## The decision

**Adam carries the training loop.** Its state is 16 bits of momentum per weight plus one shared 8-bit block
exponent and a 7-bit offset code for the second moment. That is 28.0 bits per weight.

**Adafactor is the documented fallback** if the block memory ever becomes the binding constraint. It costs
4.90 points of store accuracy on the ruler and saves 10.9 of the 140 BRAM36 tiles.

**No other rule is carried.** Lion, Lion at 4 bits, SGD with momentum and Muon, at either width, all lose more
than they save.

## What was measured

MNIST-1D is the ruler. Ten seeds per arm, width 64, ten epochs, cell `DAW`, config `a6-e6m2`. The store
accuracy is the FP4 weight tensor. The deployed accuracy also rounds the activations at run time.

| Arm | Rule and state | Store | sd | Deployed | sd | Bits per weight | Share of the part |
|-|-|-:|-:|-:|-:|-:|-:|
| `adam7` | Adam, `m` 16, `v` log 7 | **87.08** | 0.51 | **86.01** | 0.46 | 28.00 | 29.8% |
| `adaf` | Adafactor, `m` 16, row and column factors | 82.18 | 0.77 | 80.98 | 0.67 | 20.65 | 22.0% |
| `muon16` | Muon, `m` 16 | 80.80 | 1.11 | 80.01 | 1.02 | 20.50 | 21.8% |
| `sgdm` | heavy ball, `m` 16 | 77.80 | 1.08 | 77.46 | 1.03 | 20.50 | 21.8% |
| `lion8` | Lion, buffer 8 | 73.29 | 1.48 | 72.24 | 1.37 | 12.50 | 13.3% |
| `muon8` | Muon, `m` 8 | 69.16 | 0.56 | 68.67 | 0.45 | 12.50 | 13.3% |
| `sgd` | plain SGD | 62.27 | 3.56 | 62.00 | 3.42 | 4.50 | 4.8% |
| `lion4` | Lion, buffer 4 | 62.08 | 1.04 | 61.50 | 0.95 | 8.50 | 9.0% |

Every arm against Adam, paired on the same ten seeds. A difference fires when the sign agrees in 8 of 10 seeds
and the mean beats twice its standard error.

| Comparison | Delta | se | Sign | Fires |
|-|-:|-:|-:|-|
| `adaf` minus `adam7` | −4.90 | 0.28 | 10/10 | yes |
| `muon16` minus `adam7` | −6.28 | 0.35 | 10/10 | yes |
| `sgdm` minus `adam7` | −9.27 | 0.37 | 10/10 | yes |
| `lion8` minus `adam7` | −13.78 | 0.59 | 10/10 | yes |
| `muon8` minus `adam7` | −17.92 | 0.25 | 10/10 | yes |
| `sgd` minus `adam7` | −24.80 | 1.14 | 10/10 | yes |
| `lion4` minus `adam7` | −25.00 | 0.46 | 10/10 | yes |

Seven arms, seven losses, every one of them 10 of 10 on the sign. **There is no tie to break.**

## The state budget, computed from the matrix shapes

The part is the XC7Z020. It has 5,160,960 bits of block memory, which is 140 blocks of 36,864 bits. At width 64
there are 54,912 weights in W1 of 64 by 784, W2 of 64 by 64 and W3 of 10 by 64.

| Component | Bits per weight | Where it comes from |
|-|-:|-|
| The weight store | 4.50 | 4 payload bits plus 8 scale bits per block of 16. Paid by every arm |
| A first moment at `B` bits | `B` | Adam, heavy ball, Lion, Muon, Adafactor momentum |
| Adam's second moment, log grid, `c` codes | `c + 0.50` | `c` per weight plus 8 bits per block of 16 |
| Adafactor's second moment | 0.15 | one 8-bit value per row and per column, 1,050 values in all |

The 25% line is 1,290,240 bits, exactly 35 of the 140 blocks. Adam needs 41.7 of them.

## Alternatives rejected

| Rule | Why rejected |
|-|-|
| Muon at 16 bits | 6.28 points for 11.2 blocks. Its update needs five Newton-Schulz iterations, and each one is two matrix multiplies. That is measured at 89% arithmetic overhead on top of the gradient work at batch 128 |
| Muon at 8 bits | 17.92 points. An orthogonalized update is sensitive to the momentum width |
| Heavy ball | 9.27 points. The second moment is what makes the step scale free |
| Lion at 8 bits | 13.78 points, and error compensation is undefined for it, because the update is a sign and does not scale with the momentum |
| Lion at 4 bits | 25.00 points |
| Plain SGD | 24.80 points, and it is the widest spread of any arm at 3.56 |
| Adafactor as the default | 4.90 points for 10.9 blocks. Kept as the fallback, not carried |

## Consequences for the datapath

1. **The square root stays out of the datapath.** With `v` on the log grid, `1/sqrt(v)` is a shift of the
   exponent field, plus at most one multiply by `1/sqrt(2)` when the field is odd. This is the reason ADR-037
   accepted the format and L9 does not change it.
2. **The optimizer needs one multiplier per weight per step**, for `m = b1*m + (1-b1)*g`. The rest of the
   update is a shift, an add and a clamp.
3. **The state is 1,537,536 bits**, which is 187.7 KiB. That is 41.7 of the 140 blocks, leaving 98.3 for
   weights, activations and the accumulators.
4. **The store is 4.5 bits per weight in every arm**, so the optimizer choice never moves the weight traffic.

## The open item this ADR does not close

**The winning arm breaks the 25% target, by 4.8 points of the part, which is 6.7 blocks.**

That target is Dzemo's, written for the generalized engine. ADR-038 records the number and does not move the
line. Moving it is his call, and no document writes a new value down until he says so.

The two options are exact and measured:

| Option | Accuracy on the ruler | Share of the part | Cost of the choice |
|-|-:|-:|-|
| Adam | 87.08 | 29.8% | 6.7 blocks over the line |
| Adafactor | 82.18 | 22.0% | 4.90 points of accuracy |

## What is not measured

| Question | Status |
|-|-|
| The area of the Adam step in LUT6 at 96 MHz | unknown until `E9` |
| The area of the Muon orthogonalization | unknown until `E9` |
| The cycle cost of Adafactor per step | unknown. It was measured for accuracy only |
| Whether the reciprocal-root store of L7d holds on the ruler | unknown. L7d ran on MNIST only, where the format is invisible |
| Whether Adafactor's 8-bit row and column factors survive a 4-bit store of their own | unknown. They were stored at 8 bits |

## The rule this ADR records for the next rung

L9 is the last rung before synthesis. The optimizer has a measured price. The engine now has a closed forward
pass, a closed backward pass, a closed accumulator, a closed encoder and a closed optimizer state. Nothing in
the training loop is undecided.

**The scope rule stands.** This decision is for the dense MLP. A convolutions, recurrent or attention model is
a different optimizer question, and it is answered per architecture, with its area measured in Vivado when the
RTL exists. No figure in this ADR transfers to those architectures.
