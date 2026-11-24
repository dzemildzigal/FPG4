# L8. The rotation, and where it goes

**The question.** FP4 costs accuracy because one large value inside a block of 16 raises that block's scale and
coarsens the other 15 values. A rotation mixes the values inside a block, so no single value can dominate. Does
that buy accuracy in FPG4, and where in the datapath does the rotation sit?

## 1. What the rotation is

A Hadamard matrix of size `d` has entries `+1` and `-1` and satisfies `H Hᵀ = d I`. Divided by `sqrt(d)` it is
orthogonal, so it preserves the length of a vector and it is exactly invertible. The fast transform is a radix-2
butterfly: `log2(d)` stages, `d/2` add or subtract operations per stage.

**For a block of 16 values: 4 stages, 32 add or subtract operations, 2 per value.** The random version multiplies
each column by a fixed random sign, which is a sign flip, and it costs nothing in hardware because the sign can be
folded into the first butterfly stage.

**Why it is exact.** For a GEMM `Y = X W`, rotating the contraction axis gives `(X H)(Hᵀ W) = X W`. Both operands
are rotated, the product is unchanged in exact arithmetic, and the only change is what the quantizer sees.

## 2. Where I would put it, and in what order

The engine has three GEMMs per layer. The rotation must go on the **contraction axis of each GEMM**, because the
block scale is taken along that axis.

| GEMM | Contraction axis | Block that already exists there | Rotation |
|-|-|-|-|
| Fprop, `Y = X W` | `K`, the input axis, 784 for layer 1 | one block of 16 along `K` | stage 2 |
| Weight gradient, `dW = Xᵀ dY` | **the batch axis `B`, 128** | the 16 by 16 tile, whose 16 rows ARE the batch axis | **stage 1** |
| Activation gradient, `dX = dY Wᵀ` | `N`, the output axis | one block of 16 along `N` | not proposed |

**Stage 1, which I would run first: the weight-gradient GEMM only.** Rotate the activation and the gradient along
the batch axis, in blocks of 16, before quantizing them. Nothing else changes: the forward pass, the weight, the
scale rule and the store are untouched.

The reason this stage comes first is that it needs no change to the weight at all. The weight is read in two
different bases in the two passes, and rotating only one of them is what the literature calls transform
inconsistency. A batch-axis rotation is invisible to the weight, so it cannot create that fault.

**The fit to our own datapath.** The 16 by 16 tile of ADR-033 puts 16 samples inside one scale block in the
backward pass. The batch axis is exactly 16 there, so a `d = 16` rotation lands on the tile boundary with no
partial block and no padding. That is not a coincidence: the tile exists for consistency between the two views of
the weight, and the rotation needs the same 16 samples together.

**Stage 2, if stage 1 pays: the forward activation.** Rotate the activation along `K` and pre-rotate the weight
offline, where it costs nothing. This is the placement that inference needs, see section 4. It must be tested
separately because the published evidence says adding it on top of stage 1 can make quality worse, not better.

**Where it never goes.** Not on the momentum `m`, not on the second moment `v`, not on the accumulator. None of
those three is a GEMM operand, so a rotation has no arithmetic justification there, and L7c measured that `m`
must stay on a linear grid.

## 3. Where others put it

| Work | Placement | Passes | Why there |
|-|-|-|-|
| NVIDIA, NVFP4 pretraining, arXiv 2509.25149v2, and the Transformer Engine recipe | **the operands of the weight-gradient GEMM only, along the columnwise axis, `d = 16`, tiled** | training only | "This GEMM is particularly sensitive to quantization errors". Their appendix E.4.1 says RHT on fprop and dgrad "enlarges transform inconsistency and degrades quality" |
| QuaRot, arXiv 2404.00456 | `R1` on the residual stream, fused into the weights, plus an online Hadamard before the down-projection | **inference only** | it is a post-training method. The rotation removes the outlier channels so 4-bit inference works |
| SpinQuant, arXiv 2405.16406 | `R1` and `R2` mergeable into weights at zero runtime cost, `R3` and `R4` online | inference only | the rotations are learned, and only the online ones cost time |
| DuQuant++, arXiv 2604.17789 | fine-grained rotation around the channels where outliers concentrate, for MXFP4 blocks of 32 | inference | block scaling needs the rotation to be block-aware |
| Elucidating the Design Space of FP4 training, arXiv 2509.17791 | a random Hadamard on **each block**, cost of order `log(d)` adds, fusable with shuffle operations | training | same mechanism, and it confirms the per-block cost is small |
| UE5M3 block scaling, arXiv 2609.02846 | **no rotation at all** | training | the argument is that a wider-range scale removes the need for it |

**The last row is the honest counter-argument to L8.** That paper avoids the Hadamard by widening the block scale
to UE5M3. **FPG4 already uses UE6M2, which is wider than UE5M3.** So part of what the rotation buys elsewhere may
already be paid for in our scale format, and L8 has to show a gain on top of that. This is the reason to expect a
smaller gain here than the literature reports, and it is written down before the run.

**The pattern across the literature:** the transform is placed where the quantizer is, on the axis that is
contracted, and the block size of the transform is matched to the block size of the scale. Nobody puts it on the
accumulator or on the optimizer state.

## 4. Training, or inference as well

**Both, but in different places, and for different reasons.**

| Pass | Is there a weight-gradient GEMM | What needs the rotation |
|-|-|-|
| Training | yes | stage 1, on the weight-gradient operands. That is the placement with published evidence |
| Inference | **no** | the activation side of the forward GEMM, along `K`, with the weight pre-rotated offline |
| Inference, deployed model in FPG4 | no | the deployed model reads FP4 weights AND FP4 activations, so the outlier problem is present. A weight-gradient-only rotation does nothing here |

**So a rotation that only sits on the weight-gradient path is dead weight at inference time.** The engine must
carry two placements if it is to serve both: one on the weight-gradient operands, one on the forward activation.

The cost asymmetry is worth stating: at inference the weight side is free, because it is pre-rotated once on the
host, and only the activation rotation is online. In training, the activation and the gradient are both online on
the weight-gradient path, so training pays about twice the inference cost per layer.

## 5. What it costs on the fabric

Measured arithmetic, width 64, batch 128, layer 1 which is the largest.

| Path | Values | Add or subtract ops | Cycles at 4 lanes | GEMM cycles | Share |
|-|-:|-:|-:|-:|-:|
| Fprop, activation along `K` | 100,352 | 200,704 | 50,176 | 1,605,632 | **3.1%** |
| Weight gradient, activation along the batch | 100,352 | 200,704 | 50,176 | 1,605,632 | 3.1% |
| Weight gradient, gradient along the batch | 8,192 | 16,384 | 4,096 | 25,088 | 16.3% |

The transform is **3% of the compute of a layer**, so the question is not speed. The questions are the adder array
and whether the accuracy gain survives.

**Hardware shape.** One butterfly of 16 needs 4 stages of 8 add or subtract operations, which is 32 operations on
16-bit values. At 4 lanes that is 8 operations per lane, so 8 clock cycles per block of 16, and 4 adders of 16 bits
in the array. The scaling by `1/4` is free, because it folds into the block scale, which is `amax/6` and is
computed after the transform. **The LUT6 count is not measured and is an estimate until E9.**

## 6. Which earlier rungs the rotation re-opens

The rotation changes the **data** that reaches the quantizer. It changes no format and no rule. So every conclusion
of the form "this format costs N points because one value dominates the block" can move, and every conclusion about
the format itself cannot.

| Rung | Conclusion on the record | Re-opened by L8 |
|-|-|-|
| L1b, L1c, L1d | the scale rules, the 1.68 to 2.86 dB price of rounding the scale up | **yes.** The price of up-rounding comes from the block maximum |
| L1e | the datapath options were all equal | no, they are arithmetic, not data |
| L2, L2a | QAT weights, and weights plus activations | **yes.** They carry the measured slope of 1.2 points per dB on the ruler |
| L3, L4 | the backward tile, RTN against drawn rounding | **yes.** The tile cost 2.29 points in L5b, and that cost is a data effect |
| L5a, L5b | forward block 1D against 16 by 16 | **yes, and this is the biggest one.** A rotation could make the tile affordable in the forward pass |
| L6, L7 | the store draw, the residual, error compensation | **partly.** The statistics of the dither depend on the within-block distribution |
| L7b, L7c | `m` at 16 bits, `v` on a log grid | **no.** The optimizer state is not a GEMM operand |
| L9 | the optimizer rule ranking | **no.** The state and the rule are untouched |
| L7d | the reciprocal-root store | **no**, for the same reason |

**The one that would benefit most is the backward pass**: it is where the literature puts the rotation, it is where
our own measurements say the sensitivity is (drawing and the tile are both needed there), and it is where a 16 by
16 tile already puts the batch axis in one block.

## 7. The arms this proposes, when Dzemo says go

| Arm | Transform on the weight-gradient operands | Transform on the forward activation | What it answers |
|-|-|-|-|
| `had0` | no | no | the control, and it must reproduce the L7c `log7` number 87.08 |
| `had1` | **yes** | no | the published placement, on its own |
| `had2` | yes | **yes** | whether the forward placement adds or costs |
| `had1s` | yes, with a random sign vector | no | whether the random sign matters against a plain Hadamard |

The bar and the predictions are written before the run, not here. The rule of the ladder holds: a confirmation when
the sign agrees in 8 of 10 seeds and the mean beats twice its standard error.

**The format of the transform is one more open item.** The rotation can be applied to the values before the
quantizer, which needs one extra pass over the tensor, or the block scale can be computed on the rotated values
while the payload is rounded on the original ones, which saves a pass and is not the same arithmetic. Only the
first is defensible and it is the one proposed.
