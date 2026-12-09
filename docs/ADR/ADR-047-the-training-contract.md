# ADR-047. The training contract, taken from what Python already proved

**Status:** Replaces the first draft of this record, which Dzemo rejected on 2026-12-07 for being written without reading
the Python record. Accepted in scope by Dzemo. The five decisions at the end need his yes or no.

**Wording corrected:** "foundation model training" means **training a model from scratch**, not training a large
language model. Everything below uses that meaning.

## 1. What Python already proved

The format does not need to be argued for. It trained, on the ruler, to within **0.84 points of the float ceiling**:

| Arm | Store accuracy | Deployed accuracy | Note |
| :--- | -: | -: | :--- |
| `f32`, exact float residual | 87.92 | 86.77 | the ceiling of the ladder |
| **`had0`, the format** | **87.08** | **86.01** | L7c, L8, ten seeds, se 0.16 |
| float32-state control | 85.94 | 84.89 | what a float optimizer state reaches |
| `sr`, no error carried | 77.20 | 75.83 | the floor without compensation |
| chance | 10.00 | 10.00 | |

MNIST, the same arm: **97.41 store, 97.18 deployed**, against `f32` at 97.30.

That is training from scratch, on the FPG4 store, above a float32 optimizer state, 0.84 short of an exact float
residual. The remaining gap is error compensation, not the payload format.

## 2. The configuration that reaches it, field by field

This is the configuration the fabric must implement. Every field below is measured, not chosen.

| Field | Value | Where it was proved |
| :--- | :--- | :--- |
| forward block | one block of 16 along the contraction axis | L1 to L5 |
| forward payload | round to nearest | ADR-032 |
| backward block | 16 by 16 tile | ADR-031, gradient down the n axis |
| backward payload | **stochastic**, `draw < t` | ADR-034, L6 |
| backward scale | rounded **up**, never clips | ADR-032 |
| scale format | UE6M2, chosen at `amax/6` | L1b, L1c |
| optimizer state `m` | 16 bits | L7b, L7c |
| optimizer state `v` | 7-bit half-octave **log grid**, 87.13 at five seeds, 87.08 at ten | L7c, L8 |
| error compensation | injected into `m` | ADR-036, and the injection bound below |
| accumulator | 48 bits | L1e |
| total optimizer state | 28.0 bits per weight for Adam | ADR-038, ADR-039 |
| rules available | Adam, Adafactor, Muon, SGD with momentum, Lion, plain SGD | ADR-039, all built |

Two measurements in the record that change what the fabric must do:

**The injection bound.** The specification bounds the injection at 2 payload levels. The measurement at **64 payload
levels** gives 85.04 against 83.73, **10 of 10 seeds improve**, and the clip counter reads 0.0000%. The two-level bound
clips real store errors. The amendment needs Dzemo's signature and the fabric must carry the wider bound and the clip
counter.

**The draw source.** L10 compared a 24-bit xorshift, a 53-bit xorshift, a 24-bit LFSR and numpy PCG. The decision is the
LFSR form, because it is one register and one exclusive or. **The fabric's `rng.sv` is a 16-bit LFSR**, so its draw grid
is 16 bits wide where the measurement used 24. That difference is unmeasured, and it is the smallest gap in this list.

## 3. What the fabric does not do yet

| Mechanism the theorem needs | Block that must implement it | Exists |
| :--- | :--- | :--- |
| forward dot product, 16 per block | `forward_seq`, `lane_array`, `tile_mem_bank5`, `acc_store` | yes, exact, 120,000/120,000 |
| scale choice at `amax/6`, nearest and up | `scale_snap`, `amax16p` | yes |
| stochastic rounding of the payload | `payload_quant` and `rng` | yes, but the draw is **16 bits**, the measurement used 24 |
| error compensation carried in `m` | nothing | **missing**, and it is the mechanism worth 9.88 points |
| injection bound at 64 payload levels, plus a clip counter | nothing | **missing** |
| `m` at 16 bits and `v` on a 7-bit half-octave log grid, 28 bits per weight | nothing | **missing** |
| optimizer state stored outside the store and streamed | DDR path exists (`dma_bridge`), no state schema | partial |
| gradient `dx = W dy`, weights read transposed | tile memory, transposed address arithmetic | **unproven**, see D3 |
| gradient `dW = dy x`, accumulate over a batch | accumulator ring exists, no outer product run | **missing** |
| the layer's input activation kept for the backward pass | store region, descriptor field | **missing** |
| weight update, read modify write | nothing, the store has one write port in use | **missing** |

Seven of eleven mechanisms exist. Four do not, and one of those four — error compensation — carries 9.88 of the 10.72
points between `sr` and `f32`.

## 4. The five decisions

### D1. Gradients, `m` and `v` all use the block format, with the fields section 2 names

Not a proposal: it is the configuration that produced 87.08. A gradient block is sixteen payload codes and one scale
code, exactly like a weight block. The only difference is the rounding rule and the scale rule, which are fields.

- **Test that closes it:** the fabric reproduces `python/fixp_train.py` bit exact for one step on one layer, gradients
  included.

### D2. The layer's input activation is kept, and the store holds one layer's activation, its gradient, and `m`

The activation today is consumed and dropped. A backward pass needs the input that made each output. `m` is 16 bits per
weight, which is four times the weight payload, so `m` cannot live in the store: it streams from DDR like the weights.

- **Test that closes it:** at CNN sizing, one layer's activation plus one gradient tile plus the weights fit in the
  store, and the arithmetic is written down before the CNN is built.

### D3. The tile memory must serve a transposed read, proven by a bench before the CNN

`dx = W dy` reads the weight block the other way round. The repo already decided transpose is the encoder's job for
inference; training needs the same access for weights, and a convolution needs it too.

- **Test that closes it:** a bench reads a weight block transposed for two block shapes, against the Python reference,
  at the consumer's size.

### D4. A weight update is its own run type, and the store becomes read modify write

Forward, backward and update are three runs of one engine. The update run reads a weight block, adds the scaled
gradient through `m`, and writes the block back with a new scale code.

- **Test that closes it:** one update run on the board changes a known block by a known amount, and Python reproduces
  the new payload codes and the new scale code bit exact.

### D5. The training step is three runs, and the proof is exactness, not speed

Forward costs 1,135 clocks per image today. A training step is roughly three times that, plus the DDR traffic for `m`
and `v` at 28 bits per weight.

- **Test that closes it:** the MLP trains from scratch on the board to the accuracy `fixp_train.py` reaches, with
  gradients matching at every step, and a stated clock count per step.

## 5. What the record does not cover, stated plainly

| Not covered | Why it matters | When it closes |
| :--- | :--- | :--- |
| a **convolution's** backward pass, with shared weights | the gradient of a shared weight is a sum over positions, and no run in the record does that | at the CNN, after the softmax |
| a softmax or cross entropy **gradient** | `fixp_softmax.py` proves the forward numbers only | at the softmax unit |
| the 16-bit draw against the 24-bit measurement | it is the cheapest open question in the list | one simulation |
| a continual learning bound | nothing measured forgetting yet | after D4 |
| the width of the ruler | 54,912 weights, 64 wide | grows with the CNN |

## 6. The order this imposes

1. **The 16-bit against 24-bit draw**, by simulation. One afternoon, and it either fires or it does not.
2. **D3, the transposed read bench**, because it is the only item touching RTL and both the backward pass and the CNN
   need it.
3. **The softmax unit and the small CNN**, which run in parallel with item 2 and do not depend on it.
4. **Error compensation and the injection bound**, which is the block worth 9.88 points and the largest single piece of
   missing hardware.
5. **D4, the update run**, last, so the store changes once.
