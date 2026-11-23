# L9, the optimizer rung

Written 23 November 2026. **This rung sits between L8 and the synthesis rung E9, so the ladder ends with a
choice of optimizer and then a chip.**

## Where it sits in the climb

| Rung | The question it answers | State |
|-|-|-|
| L5 | Can the forward and backward pass be FP4 | settled |
| L6 | Does the weight survive with no float copy outside the store | settled, stochastic rounding of the store |
| L7a | Does carrying the rounding error into the momentum work | settled, guidance only because the state was float32 |
| L7b | How wide must the optimizer state be | settled, `m` 16 holds, a linear `v` does not |
| L7c | Does a logarithmic `v` hold it | running |
| L8 | Does a Hadamard rotation remove the outlier problem | not started |
| **L9** | **Which optimizer gives the most accuracy per bit of state the part can hold** | **this document** |
| E9 | Synthesis. Every LUT6, DSP48 and cycle count becomes measured | blocked on Vivado |

The two series are separate. `L` numbers algorithmic rungs and `E` numbers engineering rungs. L9 is the last
algorithmic rung and it hands the design to E9. The numbering is not monotone across the two series, and that
is deliberate: E9 is cited in every cost table in this repository and renaming it would break the trail.

## The question, in one line

L7b proved that the **state format** decides whether a training mechanism works. That makes the size of the
state a first-class selection criterion for the optimizer, next to accuracy. No software project chooses an
optimizer this way, because 4 bytes is 4 bytes. On this part the difference is 4.8% of BRAM against 200%.

| Term | Definition |
|-|-|
| `state` | The numbers the optimizer must keep between steps. The weights are not part of it |
| `m` | The first moment. A decaying average of the gradient, one value per weight |
| `v` | The second moment. A decaying average of the gradient squared, one value per weight |
| `g` | The gradient of the loss for this batch |
| `sign(x)` | Positive becomes +1, negative becomes -1, zero stays zero. One bit of information |
| `state cost` | The state summed over all 54,912 weights at width 64, in bits, then as BRAM36 blocks |
| `value per bit` | Store accuracy divided by the share of the part the state needs. The ranking metric of this rung |

## The candidates, costed

Every row below is measured against the same 54,912 weights, and the FP4 weight store at 4.5 bits per weight is
the same in every row. 140 BRAM36 blocks are on the XC7Z020.

| Optimizer | State per weight | What it keeps | Bits per weight | BRAM36 | Share of the part | Arithmetic per step |
|-|-:|-|-:|-:|-:|-|
| SGD | 0 | nothing | 4.50 | 6.7 | **4.8%** | the gradient |
| **SGD-momentum** | 16 | `m` | 20.50 | 30.5 | **21.8%** | one multiply and add per weight |
| **Lion** | 8 | `m`, but only its sign is used | 12.50 | 18.6 | **13.3%** | one multiply and add, then a sign test |
| Lion at 4 bits | 4 | as above, coarser | 8.50 | 12.7 | **9.0%** | as above |
| **Muon** | 16 | `m` | 20.50 | 30.5 | **21.8%** | 89% on top of the layer multiplies, see below |
| **Adafactor** | 16.3 | `m` plus one row sum and one column sum per matrix | 20.81 | 31.0 | **22.1%** | one multiply and add, no per-weight `v` |
| **Adam, log-quantized** | 28 | `m` 16 and `v` 7.5 | 28.00 | 41.7 | **29.8%** | multiply and add, then a shift for `1/sqrt(v)` |
| Sophia | 24 | `m` 16 and a diagonal Hessian 8 | 28.50 | 42.5 | 30.3% | as Adam, plus a Hessian-vector product every 10 steps |
| Shampoo, SOAP | 183.9 | a preconditioner per matrix, `m² + n²` values | 188.40 | 280.6 | **200.5%** | matrix roots |

## The list, with what each one needs and what the evidence says

**1. SGD.** No state. The update is `W = W - lr * g`.
Needs nothing but the gradient, which the backward pass already produces.
Evidence: the reference point every optimizer since 2014 improves on. On this ladder it is the floor.

**2. SGD with momentum.** One buffer. `B = mu * B + g`, then `W = W - lr * B`, with `mu` about 0.9. Nesterov
uses `g + mu * B` instead of `B`.
Needs one fused multiply and add per weight, which the accumulator lane already has.
Evidence: still the standard for convolutional networks and for fast small-scale training.

**3. Lion.** One buffer, and the update is a **sign**, so the buffer can be coarse. From Chen et al.,
NeurIPS 2023, discovered by program search, which is why the name is Evolved Sign Momentum.
Rule: `c = b1 * m + (1 - b1) * g`, then `W = W - lr * sign(c)`, then `m = b2 * m + (1 - b2) * g`.
Needs one multiply and add, one sign test, and a second multiply and add to update `m`.
Evidence: the authors report that Lion **halves the optimizer memory** against AdamW because it keeps only the
momentum, that it trained a 7B language model, and that its advantage over Adam grows with batch size.
The stated cost: the sign makes the update large, so the learning rate is about ten times smaller than AdamW,
and the paper reports it needs a tuned weight decay.
For FPG4 this is the cheapest mechanism on the list that still adapts per weight.

**4. Muon.** One buffer, then a Newton-Schulz orthogonalization. Five iterations of `A = X X^T`,
`B2 = b*A + c*A@A`, `X = a*X + B2@X`, with `(a,b,c) = (3.4445, -4.7750, 2.0315)`, applied to
`X = m / (||m||_F + eps)`. Applies to 2D matrices only.
Needs matrix multiplies, which is the native operation of FPG4. Needs the whole matrix resident between
iterations, which at 64 by 784 is 3 KiB of FP4, so it fits.
**Arithmetic cost, measured on our own shapes: 3.74e7 multiplies for the orthogonalization against 4.20e7 for
all the layer GEMMs of the step. That is 89% on top, because our batch is 128.** The author's formula for the
overhead is `T * m / B`, so it falls as one over the batch. At batch 1,024 it would be 11%.
Evidence: it set the NanoGPT speed record on 15 October 2024 with a 35% speed improvement and has stayed the
optimizer through all 12 records since, set by 7 researchers. Moonlight, 3B active of 16B parameters, trained
on 5.7 trillion tokens with Muon.

**5. Adafactor.** One buffer plus one row sum and one column sum per matrix. From Shazeer and Stern, ICML 2018.
The second moment is approximated by the outer product of the row and column sums, `V = R*C / (1^T R)`, so the
memory for the second moment falls from one value per weight to `m + n` per matrix. On our three matrices that
is 1,050 values against 54,912.
Needs two extra reductions per matrix, and the update is clipped by its RMS.
Evidence: it trained T5 and it is the standard memory-lean Adam in the transformer literature.
For FPG4 the row and column sums cost 1,050 values in total, which is 0.3 bits per weight. **The state becomes
almost exactly that of SGD with momentum**, because `m` is what remains.

**6. Adam, log-quantized.** Two buffers, `m` on a linear block grid at 16 bits and `v` on a logarithmic grid.
From ADR-036 and ADR-037, measured in L7c.
This is the present candidate and the reference the other five must beat.

## Documented and rejected before the run, with the reason

| Optimizer | Why it is not an arm |
|-|-|
| Shampoo, SOAP | The state is `m² + n²` per matrix. On W1 that is 12.3 values per weight, and the total is **280.6 BRAM36, 200.5% of the part**. It cannot be stored at any precision |
| Sophia | The state is the same size as Adam's, at 28.5 bits per weight, and it needs a Hessian-vector product every 10 steps, which is an extra backward pass. It is dominated on both axes by Adam and by Muon |
| Schedule-free AdamW | It needs a second copy of the weights as a state variable, so it adds 16 to 32 bits per weight on top of `m` and `v`. Recorded, not costed in a run |
| AdaBelief, LAMB, LARS | The state is the same size as Adam's. They change the update, not the cost, so they belong in a later rung if Adam wins |
| SignSGD, 1-bit SGD | Strictly less evidence than Lion, and the same structure. Lion covers that corner |
| AdEMAMix | Two momentum buffers of different timescales, so the state is 16 bits larger. Recorded, not costed |

## The arms that go to the run

| Arm | Rule | State bits per weight | Prediction band on the ruler, provisional |
|-|-|-:|-|
| `sgd` | plain SGD | 4.5 | 20 to 40. Listed as the floor, not as a contender |
| `sgdm` | SGD with Nesterov momentum, `m` 16 | 20.5 | 70 to 82 |
| `lion8` | Lion, `m` 8 | 12.5 | 78 to 85 |
| `lion4` | Lion, `m` 4 | 8.5 | 72 to 82 |
| `muon16` | Muon, `m` 16 | 20.5 | 82 to 87 |
| `muon8` | Muon, `m` 8 | 12.5 | 80 to 86 |
| `adaf` | Adafactor, `m` 16, row and column sums at 16 | 20.8 | 83 to 86 |
| `adam7` | Adam, `m` 16, `v` log7, the L7c winner | 28.0 | the L7c number, whatever it is |

The prediction bands are provisional. They are confirmed or corrected in a dated section immediately before the
launch, and the bar is set at the same moment, because both depend on the L7c result.

**The rule for the winner.** Highest store accuracy among the arms whose state fits under 25% of the part, then
the cheaper of the arms within one standard error of the best. That prevents a 2-point gain being bought with
10% of the chip.

## The one design point that must be settled before the code, and it is not small

**Error compensation was published for optimizers that have a `v`.** ADR-036 injects the rounding error into the
momentum as `m += ((1-b1^t)/lr) * (1 - 1/b1) * (sqrt(v/(1-b2^t)) + eps) * e`. Every factor of that expression
exists to undo Adam's own normalisation, and **two of them are `v`**.

Three of the eight arms have no `v` at all: `sgdm`, `lion8`, `lion4`, `muon16`, `muon8`. Their injection cannot
use the published formula, so it needs a rule of its own, and the rule must be written down before the run.

The rule that will be used, and its justification in one line: with no `v`, the optimizer's step is not
normalised per weight, so the error is injected at unit scale, `m += e / (1 - b1)`, which is the published
formula with `sqrt(v) + eps` replaced by 1 and the learning rate cancelled. That makes the injected term the
same size as the error itself, which is the smallest injection that can cancel it.

**Consequence for the reading of the result.** The `sgdm`, `lion` and `muon` arms with error compensation on are
**an extension of the published method, not the published method**. If one of them wins, the win is real but the
mechanism needs its own confirmation before it is trusted. If one of them loses, the loss may belong to the
injection rule and not to the optimizer.

## What this rung must not do

It must not change the datapath of the forward or backward pass. Every arm above consumes the same gradients
from the same FP4 backward pass and writes the same FP4 store. If an arm needs a different gradient, it is not
an optimizer arm, it is a different rung.

## What the smoke tests found, 23 November 2026, before any matrix

Two faults in my own code, both caught by running the rules before launching 160 of them.

**Test 1, the rule in isolation.** One epoch of MNIST on a 12,800-sample slice, random initialisation, plain
float weights, no store. 100 steps of batch 128.

| Rule | Store accuracy after one epoch | Element rms of one step |
|-|-:|-:|
| `muon` | **87.7** | 2.50e-3 |
| `lion` | 87.3 | 7.83e-4 |
| `sgdm` | 86.4 | 5.18e-3 |
| `adafactor` | 85.9 | 9.40e-4 |
| `adam` | 85.6 | 7.83e-4 |
| `sgd` | 84.2 | 5.04e-3 |

Every rule learns. None diverges. The two unnormalised rules move five times further per step, so their learning
rate was set to 0.1 after sweeping 0.01, 0.03 and 0.1 on this test.

**Test 2, the whole pipeline.** Two epochs of MNIST with the FP4 store, the drawn store draw and error
compensation on, which is how the matrix will run.

| Arm | Store accuracy before the fix | After the fix |
|-|-:|-:|
| `sgdm` | not run | **95.85** |
| `lion` | **21.89** | **95.39** |
| `adafactor` | 51.87 | 93.76 |
| `muon` | 34.23 | 89.18 |
| `adam` | 94.34 | 94.34 |

**Fault 1, the injection had the wrong sign and was ninety times too large.** I wrote it as `e/(1-b1)`, which is
`+10e` for `b1` of 0.9. The rule I had written in this document is the published shape with `sqrt(v)` replaced by
1, which is `((1-b1^t)/lr)(1-1/b1)e`, and that is about `-0.111e` per step. The sign is what cancels the error
and the magnitude is what makes it a push rather than a shove. On the Lion arm the wrong version replaced the
momentum with noise.

**Fault 2, and it is architectural: error compensation is undefined for Lion.** A sign update does not scale
with the momentum, so there is no injection that changes the next update by the lost amount. The Lion arm now
refuses the injection explicitly and relies on the store draw alone. This is a property of the rule, not of the
format, and it belongs in the answer: a rule whose update is a sign cannot be error compensated.

## The arms, with the compensation rule each one uses

| Arm | Rule | State | Compensation | Why that answer |
|-|-|-|-|-|
| `sgd` | SGD | none | none | there is no buffer to inject into |
| `sgdm` | SGD with Nesterov momentum | `m` 16 | the published shape with 1 for `sqrt(v)` | the update is linear in `m` |
| `lion8` | Lion | `m` 8 | **refused** | a sign update does not scale with `m` |
| `lion4` | Lion | `m` 4 | **refused** | as above |
| `muon16` | Muon | `m` 16 | the published shape with 1 for `sqrt(v)` | the update scales with `m` through its direction |
| `muon8` | Muon | `m` 8 | the same | as above |
| `adaf` | Adafactor | `m` 16 plus `R` and `C` | the **full** published shape, with the factored `V` | `V` is available per weight after all |
| `adam7` | Adam | `m` 16 and `v` `log7` | the **full** published shape | the rule was written for Adam |

The learning rate of each arm, each one measured on the smoke test rather than assumed:

| Rule | lr | Element rms of one step |
|-|-:|-:|
| `adam` | 1e-3 | 7.8e-4 |
| `lion` | 1e-3 | 7.8e-4, because the update is exactly a sign |
| `adafactor` | 1e-3 | 9.4e-4 |
| `muon` | 0.044 | 1.0e-3, which is the reference default 0.02 rescaled by the measured element rms |
| `sgd`, `sgdm` | 0.1 | 5.0e-3 and 5.2e-3, the best of a sweep |

## The predictions and the bar, on the record before the run

Written 23 November 2026 at 12:00, before the first L9 run was launched.

**The anchors come from L7c, which is done on MNIST and part done on the ruler.** MNIST-1D is the ruler.

| Anchor | Store accuracy | What it means |
|-|-:|-|
| `f32`, an exact float residual | 87.92 | the ceiling of the whole ladder |
| the float32-state control `ecosr` | 85.94 | what L7a reached with a float state |
| **the bar** | **85.77** | 80% of the gap from `sr` to `f32` |
| `sr`, the drawn store with no compensation | 77.20 | the floor that compensation has to lift |
| `m16` with `v` at `log7`, L7c, 5 seeds so far | **87.13** | the anchor for the Adam arm |

The L7c result is the important fact of the day: on the ruler, `m` 16 with `v` on the logarithmic grid reaches
**87.13**, which is above the float32-state control at 85.94 and above the bar. Quantising `v` did not cost
accuracy, it added some.

## The predicted result on 24 November

Ten seeds per arm, ten epochs, width 64, the ruler.

| Arm | State bits per weight | Predicted store accuracy | The reasoning in one line |
|-|-:|-|-|
| `adam7` | 28.0 | **86.5 to 87.3** | L7c measured 87.13 on five seeds. This is the anchor |
| `adaf` | 20.8 | **84.5 to 87.5** | Adam's `m` plus a rank-1 `v` per matrix. The whole question is whether the rank-1 approximation costs less than a point |
| `sgdm` | 20.5 | 80 to 87 | the update is not normalised per weight, so the step varies with the gradient scale |
| `muon16` | 20.5 | 81 to 87 | the orthogonalised update needs more steps than ten epochs to show its advantage, and it is 89% more arithmetic |
| `muon8` | 12.5 | 79 to 86 | as above, with the momentum at 8 bits |
| `lion8` | 12.5 | **65 to 78** | error compensation is impossible for a sign update, so the ceiling is the `sr` floor of 77.20 |
| `lion4` | 8.5 | 58 to 74 | as above, with a coarser buffer |
| `sgd` | 4.5 | 30 to 60 | no state and no compensation at all |

**The winner rule.** Highest accuracy among the arms whose state fits under 25% of the part, then the cheaper of
the arms within one standard error of the best. `adam7` at 29.8% does not qualify, so the Adam arm can only win
by being the accuracy that the others must match.

**The single prediction I will stand behind.** `adaf` and `adam7` finish within 1.5 points of each other, and
`adaf` wins the cost rule at 22.1% of the part against Adam's 29.8%. The state per weight falls from 28 to about
21, and the ladder moves to the Hadamard rung with a cheaper optimizer than it had this morning.

**The second most likely outcome,** which I put at about one chance in three: every non-Adam arm lands more than
one standard error below `adam7`. Then Adam's normalisation is load bearing, the state cost is 28 bits per
weight, and L9 closes on a negative result that still answers the question.

## The four falsifiers

| Number | Claim | Falsified when |
|-|-|-|
| 1 | Error compensation is what carries the gap from `sr` to `f32` | any arm with no compensation, that is `sgd`, `lion8` or `lion4`, reaches **85.77** |
| 2 | A rule other than Adam cannot hold the state at 12.5 bits per weight | `muon8` or `lion8` lands within one standard error of `adam7` |
| 3 | The full second moment is at least as good as a rank-1 one | `adaf` beats `adam7` by more than **1.0 point** |
| 4 | The optimizer rule matters at all | every non-Adam arm lands below **80** |

## The work before the run

| Task | Why it is needed |
|-|-|
| Write each rule in `python/l3.py` behind `FPG4_OPT` | six rules, one arm each |
| Keep error compensation working under every rule | ADR-036 injects into `m`. A rule with no `m` cannot use it, and Lion and Muon need the injection defined separately |
| Unit test each rule against a hand-computed step | a wrong rule would look like a loss of accuracy and be blamed on quantization |
| Write the predictions and the bar in a dated section | the standing rule: on the record before the run |
| One full run per arm at seed 42 before the matrix | a rule that diverges in 3 epochs must be found before 120 runs are launched |

## The run plan, once the code is verified

| Machine | Dataset | Runs | Workers | Estimated |
|-|-|-:|-:|-:|
| i5, 4 cores | MNIST | 80 | 4 | 6.5 hours |
| Ryzen 7 2700X, 8 cores | MNIST-1D, the ruler | 80 | 8 | 17 hours |

Eight arms, 10 seeds each, on both datasets. 160 runs in total, launched the moment L7c reports and the
predictions are on the record.
