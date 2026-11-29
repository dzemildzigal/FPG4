# FPG4 specification

Version 0.18. Status: **amended on Dzemo's instruction of 2026-11-29**. It replaces 0.17 and it is the
normative version. The amendments of 0.18 are the payload tie rule of section 4.4 step 7, the fabric's NaN rule
of D1, and the exact error comparison of section 4.4 step 5. The amendments of 0.17 are the accumulator's
overflow rule in section 5.6 and the injection bound in section 5.10.

Change from 0.15: the training datapath is added, and four decisions that were open are now closed.
Section 5.9 states the optimizer state format. Section 5.10 states the optimizer arithmetic. Section 5.11
states that all six optimizer rules are built and the user chooses one at run time. Section 5.12 states the
learning rate scalar. Section 4.7 puts the forward activation rotation inside the format, which reverses the
statement in section 12 of version 0.15. Section 7.1 moves the store and the state to DDR and makes BRAM a
cache. Section 9.1 states the PS boundary. Section 1.1 records the new status. The records are ADR-037,
ADR-039, ADR-040, ADR-041, ADR-042 and ADR-043.

Change from 0.13: the scale-selection rule of section 4.4 is now **a setting per use**, not one rule for the
whole datapath. The backward operands take the smallest stored scale at or above the target, which never
clips the block maximum. The forward pass takes the nearest scale, which is worth 0.58 to 1.08 points of
accuracy against the other setting. ADR-032 holds the reason and the numbers. Version 0.14 of this document,
written earlier the same day, set one rule for every use. The forward measurement of the same day contradicts
it, and section 4.4 records both halves.

## 1. Purpose

This document defines FPG4. FPG4 is an FPGA microarchitecture for FP4 inference and training of NN's.
In this doc we define:

1. The numeric format.
2. The exact integer datapath that implements the format in 1. in FPGA fabric.
3. The error budget of that datapath.
4. The reference model and the experiments that gate the hardware work.


### 1.1 Decision status

The scale configuration and the scale rule are **decided, and both ship as packages.** The engine is built
twice: UE6M2 is the default build and UE5M3 is a second build, so a user picks the one that measures better
on their own network. The reason is that no experiment separated them at width 64, and the area difference
is one adder in the term unit. ADR-040 records the package.

The encoder rule `four6` stays as a configuration bit. `amax6` is the default, because `four6` needs more
encoder area and no measurement separates the two rules on accuracy.

The training datapath is decided and it is in this document. The pieces are the optimizer state format
(section 5.9), the integer step and the injection (section 5.10), the six rules and the user choice
(section 5.11), the learning rate scalar (section 5.12), the forward rotation (section 4.7), the memory
hierarchy (section 7.1) and the PS boundary (section 9.1).

Three things are still open. The area of the bridge from DDR is not measured, and it is a new item of
experiment E9. The continual learning mechanisms listed in `rtl-plan.md` section 13 are not built. The
novelty claim for five mechanisms is unverified until the literature review named in ADR-043 is done.

### 1.2 Cross-references

`docs/results-e8.md` is in this repository.

Three documents that this document refers to are **not** in this repository. They
are in `FPG4-archive-2026-10-18/docs/`, and they stay there because each one states
a rule that this revision no longer uses. None of them is edited, and none is
quoted here as current.

| document | what it states that is no longer current |
| :--- | :--- |
| `motivation.md` | the window as 9.91 and 19.21 decades, which the amendment of 2026-10-18 changed to 9.58 and 19.14, and a 38-bit accumulator as the design |
| `rtl-plan.md` | the reference-exponent and guard-bit form as the design, with a 38-bit accumulator, and an encoder cost. Section 5.6 of this document keeps that form as the insurance bound only, and section 9 states no encoder cost |
| `results-e1-e3.md` | tables with the pre-amendment window, and columns for the subnormal band and the scale repair, which no longer exist |

Where this document cites a number from one of those three, the number is stated
here as well, so the citation is a pointer and not the only source.

## 2. Terms


- A **payload** is the 4-bit element value.
- A **code** is the integer form of one payload value, as defined in section 5.
- A **block** is a group of 16 consecutive payload values along the contraction dimension K.
- A **block scale** is the single 8-bit scaling factor that applies to one block.
- A **contraction dimension** is the dimension that the dot product sums over.
- A **guard bit** is an extra low-order bit that keeps a small term alive when the accumulator aligns to a large one. The built datapath does not use guard bits, and section 5.6 keeps them for the insurance form only.
- A **flush** is the replacement of a value by zero when the value is too small to align.
- A **layer accumulator** is the fixed-point sum of the block terms of one output element. Its width is set by section 5.7.

## 3. Prior art and the position of this work

Parts of this format are published. FPG4 cites them.

| Work | Contribution | Relationship to FPG4 |
| :--- | :--- | :--- |
| Hu et al., arXiv 2601.19026 | Proposes UE5M3 as a hardware-friendly FP4 block scale. Shows that it removes global scaling for weights and activations. | FPG4 uses this scale format. |
| arXiv 2609.02846 | Block-16 UE5M3 FP4 recipe. Pretrains an 8B model for 188.7 billion tokens. Beats the Transformer Engine NVFP4 recipe on held-out negative log-likelihood. | FPG4 uses this recipe as the accuracy reference. |
| OCP MX specification v1.0 | MXFP4: E2M1 payload, block 32, E8M0 scale. | FPG4 keeps the E2M1 payload. |
| NVIDIA NVFP4 | E2M1 payload, block 16, E4M3 block scale, FP32 global scale. | FPG4 is compared against this format throughout. |
| Fahmy group, TRETS 2025 | MX minifloat systolic arrays on FPGA with exact accumulation. | Hardware baseline. |
| "Jack of All Scales", FPL 2026 | Versatile FPGA tensor block for MXFP precisions. | Hardware baseline. |
| arXiv 2310.10537, the MX paper | States that the principal axis of the shared scale is the reduction dimension, and that transposing an MX tensor changes that axis | FPG4 uses the same rule, and section 6 of `docs/motivation.md` records it |
| RPTQ, arXiv 2304.01089. TAGQuant. PermuQuant, arXiv 2605.09503. OCGQuant, arXiv 2609.00066. | A family that groups elements by value. It is a different model of a block. | Section 6.2 of `docs/motivation.md` states the difference. Section 3 of the MX paper states the rule that FPG4 follows. |

The claim of FPG4 is the train+inference framework. The claims are:

1. No DSP slice is used anywhere in the arithmetic path.
2. The arithmetic is exact in integers, with a provable and bounded accumulator width.
3. No tensor-level reference and no second quantization pass are needed.
4. The layout is bit-identical to the published UE5M3 block-level recipe when the UE5M3 configuration is selected.

## 4. FPG4 FP4 datatype

### 4.1 Payload

The payload is FP4 E2M1, as defined by the OCP MX specification.

| Field | Bits | Position |
| :--- | :--- | :--- |
| Sign | 1 | bit 3 |
| Magnitude index | 3 | bits 2 down to 0 |

The magnitude index is the value `(exponent << 1) | mantissa`, with a 2-bit exponent field and a 1-bit mantissa field.

| Magnitude index | E2M1 value | Code c | Sign field |
| :--- | :--- | :--- | :--- |
| 0 | 0.0 | 0 | 0 or 1 |
| 1 | 0.5 | 1 | 0 or 1 |
| 2 | 1.0 | 2 | 0 or 1 |
| 3 | 1.5 | 3 | 0 or 1 |
| 4 | 2.0 | 4 | 0 or 1 |
| 5 | 3.0 | 6 | 0 or 1 |
| 6 | 4.0 | 8 | 0 or 1 |
| 7 | 6.0 | 12 | 0 or 1 |

The format has no infinity and no NaN. A value above 6.0 saturates to 6.0. A negative zero and a positive zero represent the same real value.

The magnitude index needs no decoding step in hardware. The index is the table address.

### 4.2 Block

The block size B is 16 payload values. The block runs along the contraction dimension K. Both operands of a dot product use the same block boundaries along K.

### 4.3 Block scale

The block scale is an unsigned 8-bit value. The split of the eight bits is a parameter of the implementation. 
The parameter is called the scale configuration. Two configurations are registered, UE5M3 and UE6M2.


| Configuration | Exponent bits | Mantissa bits | Bias | Finite codes | Special code |
| :--- | ---: | ---: | ---: | :--- | :--- |
| UE5M3 | 5 | 3 | 15 | 0 to 254 | 255 is NaN |
| UE6M2 | 6 | 2 | 31 | 0 to 254 | 255 is NaN |

Let E be the number of exponent bits, M the number of mantissa bits, and B the bias.
The code splits into an exponent field e in the top E bits and a mantissa field m in the low M bits.

The scale value s is:

- Code 0 to 254: s = (1 + m / 2^M) * 2^(e - B).
- Code 255: NaN. Every value in the block is NaN, and the payload bits are ignored.

No configuration has a subnormal band and no configuration has a zero scale.

#### Amendment 2026-10-18: special codes of the block scale

Three decisions replace the old rules. Dzemo approved all three on 2026-10-18.

**Why the old rule is overridden.** The table above reserved the whole exponent
code 31 for UE5M3. That is 8 codes. The project cannot find the origin of that
rule. `ref/fpg4.py` says "as in IEEE-754", and `ref/dump_vectors.py` only tests
that the code never appears. No document gives a functional reason, and UE6M2
never had the rule. A NaN needs 1 code and not 8. The old rule may have copied
the IEEE habit of a non-finite top exponent. That is a hypothesis, not a record.

| # | Decision | Rule |
| ---: | :--- | :--- |
| D1 | The scale has a NaN code | A NaN block scale means every value in the block is NaN. The payload bits are ignored. The FP4 payload has no NaN, so a block can carry NaN only through its scale. The mark stays inside the data when blocks move between chips. On the fabric the mark is a sticky flag beside the accumulator, because a fixed point register cannot hold a NaN: `rtl/lane.sv` raises `nan` for the whole output element, clears it with `clr`, and adds nothing for the block. 102,219 checks in two formats gate that rule |
| D2 | The NaN code is 255 | Both formats. 255 is MXFP4 (E8M0) compatible. A block of zero bits decodes to zero (payload 0 times a finite scale), so zero-filled memory is a valid zero tensor. Finite codes 0 to 254 keep the same order as their values |
| D3 | No subnormal band | Both formats use `s = (1 + m / 2^M) * 2^(e - B)` for every e. UE5M3 code 0 is `2^-15`. UE6M2 code 0 is `2^-31`. No configuration has a zero scale |

The measured E1 audit (synthetic multilayer perceptron, 400 steps, bias 15) shows
a lowest exponent field of 1. That is a hint that no block comes near the bottom
of the window. It is not a proof. The MNIST scale-code histogram of L1b checks it.

A zero scale is not needed to represent a zero block. A zero block has payload
index 0 in every element, and `0 * s = 0` for any finite `s`. A zero scale is a
hazard, because the encoder divides by the scale. So the zero-scale repair rule
of section 4.4 step 6 is replaced. A block with `amax = 0` takes code 0.

Encoder rules for special input:

| Input | Scale code | Count |
| :--- | ---: | :--- |
| `amax = 0` | 0 | none |
| `amax` is finite, `amax / 6` above the top finite scale | 254 | scale saturation +1 |
| `amax` is NaN or infinite | 255 | non-finite block +1 |
| `amax / 6` below the lowest scale | 0 | none |

Values after the amendment:

| Item | UE5M3 | UE6M2 |
| :--- | ---: | ---: |
| Finite codes | 0 to 254 | 0 to 254 |
| NaN code | 255 | 255 |
| Smallest scale | 2^-15 = 3.05e-5 | 2^-31 = 4.66e-10 |
| Largest finite scale (code 254) | 1.75 * 2^16 = 114,688 | 1.5 * 2^32 = 6.44e9 |
| Window in block-maximum decades (`6 * s`) | 9.58, from 1.83e-4 to 6.88e5 | 19.14, from 2.79e-9 to 3.87e10 |
| Largest relative scale error | 5.88 percent (unchanged) | 11.1 percent (unchanged) |
| Exponent offset of section 5.3 | 38 (unchanged) | 68 (unchanged) |

The offset is `2 * (bias + M + 1)`. It does not depend on the number of codes or
on the subnormal band, because every N field is now `2^M + m`.

Name rule: the U in UE5M3 and UE6M2 means unsigned, so the code has no sign bit.
Both formats have a bias. A signed E5M3 has 9 bits and does not fit in 8.

Where this amendment applies. Every row below is now in the text of this document:

| Place | Text before the amendment | Text now |
| :--- | :--- | :--- |
| Section 4.3, the table and the definition of s | The top exponent code of UE5M3 was reserved. Two bullets described a subnormal band and a reserved code | Every code from 0 to 254 is finite, and code 255 is NaN. One formula for every e. No subnormal band |
| Section 4.3, last paragraph before 4.4 | No infinity and no NaN | NaN at code 255, no infinity |
| Section 4.4 step 6 | Zero scale repaired to code 1 | `amax = 0` takes code 0 |
| Section 5.3 | N is `2 * m` at e = 0 | N is `2^M + m` for every e |
| Section 5.3, bound on N | N at least 2 | N at least `2^M`, which is 8 for UE5M3 and 4 for UE6M2 |
| Section 9, the table that decodes N | 16 entries for UE5M3, 8 for UE6M2 | 8 entries for both formats |
| Section 8, test 3 | Repaired scale code 1 | Scale code 0 |
| `ref/fpg4.py`, `ref/dump_vectors.py` | Old rules | Archived, not repaired. The new `python/quant.py` is the live implementation |

The bias moves the window. It does not change the width of the window. Section 11 records the open decision.

The window and the largest relative scale error are in the table above: 9.58 decades and 5.88 percent for UE5M3, 19.14 decades and 11.1 percent for UE6M2. The precision follows from M alone. The width of the window follows from E alone.

Both configurations have a NaN at code 255 and no infinity. A finite scale value above the largest finite value saturates to code 254, and the encoder counts that block as saturated. A zero block is not a special case at the scale level: payload index 0 in every element gives zero for any finite scale.

### 4.4 Quantizer

The encoder reads 16 elements, called a block, and it produces one 8-bit scale code and sixteen 4-bit payload codes. The encoder sees one block only. It never reads the whole tensor, and it never sees a second block.

Two rules are registered, `four6` and `amax6`. The rule `four6` tests two candidate scale codes and keeps the better one. It is the reference rule, and steps 1 to 8 below describe it. **Neither rule is chosen.** The measurements of L1 on two datasets do not separate them, and this project does not take a default. The `amax6` rule is described after step 8.

1. Compute amax, the largest absolute value in the block.
2. Candidate `c6` is the code that the scale rule of this use gives for `amax / 6`. Candidate `c4` is the
   same for `amax / 4`. The rule is `nearest` for the forward pass and `up` for the backward operands.
   `nearest` is the table entry closest to the target. `up` is the smallest table entry at or above it.
3. Encode the block with `c6`, and then with `c4`. Step 7 defines the encoding of one candidate.
4. Compute the absolute error of each candidate. The error is the sum over the 16 elements of `|x - x_hat|`.
5. Keep the candidate with the smaller error. A tie goes to `c6`. The error is an exact integer sum in the hardware: `python/fixp.py` compares it in doubled accumulator units, and each candidate's error carries its own power of two when its scale sits below one accumulator unit, so the two totals are cross multiplied.
6. If `amax` is zero, the block takes scale code 0 and every payload code takes index 0. There is no other repair case, because no scale code is zero.
7. Encode each element against the chosen scale. Compare the absolute value against the seven thresholds of the payload grid, each one multiplied by s. Take the nearest value. A tie goes to the **lower** payload code, which is the rule `quant.payload_index` has always applied, because `numpy.argmin` returns the first minimum.
8. Count the elements with a magnitude above `6 * s` as saturated.

Step 2 uses the boundaries of the scale grid in the amax domain. The boundary between two adjacent scale
values `s_lo` and `s_hi` is `d * s_lo`, where `d` is 6 for `c6` and 4 for `c4`. A value at or below `d * s_lo`
takes `s_lo` and anything above it takes `s_hi` or a higher scale. The form is dyadic, so it is exact.

**Why the rule depends on the use, and why this changed twice on 2026-11-18.** The nearest scale can sit
below `d * s_lo`, and then the largest element of the block needs a payload code above 6 and there is none.
The block maximum clips by up to 11 percent. On 32,000 random blocks the nearest rule clips 52, 37, 51 and 35
percent of the blocks for the four configurations. The `up` rule clips none, and it keeps `amax / s <= 6` for
every block whose `amax` is inside the scale range.

What the clip costs depends on where the block sits:

- **In a softmax gradient row the clip is a bias.** The largest element of the row is the true-class element.
  The clip shrinks it with one sign in every row, so the rounded rows stop summing to zero in one direction.
  A common shift of all logits changes no probability, so the loss cannot correct it. The cell that rounds the
  backward operands went from 36.03 to 65.03 against float 64.95 when this rule was applied.
- **In the forward pass the clip is noise with no direction.** The `up` rule then only costs signal to noise
  ratio, 1.68 to 2.86 dB, and the accuracy follows it down. Measured on the quantized forward pass at 3 seeds:
  0.81, 0.84, 1.84 and 0.82 points on MNIST, and 1.17, 1.32, 0.68 and +0.85 points on MNIST-1D. Seven of the
  eight paired deltas are negative.

So the scale rule is a setting of the use, and the encoder carries both. The `nearest` form compares against
254 midpoints. The `up` form compares against 255 boundaries. The comparator tree, the cycle count and the
area are the same, and the setting is one register bit. ADR-032 holds the evidence and the two settings.

**Where the setting lives, and what it cannot touch.** The setting is a field of the GEMM instruction, so it
is chosen per pass. It is **not** a field of the block: the block stays 8 bits of scale and sixteen 4-bit
payloads, 72 bits. The decoder is unchanged, because it reads the stored scale and never re-derives the rule.
The payload grid stays `{0, 0.5, 1, 1.5, 2, 3, 4, 6}`, which is E2M1. The top payload code stays 6. A wider
top code was considered as a way to keep one scale rule for both passes, and it is refused because it would
change E2M1.

The encoder divides nowhere. Every threshold is the product of a small dyadic constant and a scale value, so every comparison is exact in binary. The RTL uses this form. Test 8 of the conformance suite proves that the fast path agrees with an encoder that uses exact rational arithmetic. Test 9 proves the scale algebra.

Decoding is `x_hat = c / 2 * s`.

An implementation may ship the rule `amax6`, which tests `c6` only and skips steps 3 to 5. The rule is cheaper and it costs 0.70 dB of signal to noise ratio on the real tensors. The accuracy cost is not yet visible: on three seeds the two rules are within 0.25 points of accuracy on MNIST in both formats, and on MNIST-1D they move in both directions, by 2.01 points for UE6M2 and 2.69 points for UE5M3. The encoder area cost of the second pass is the open question, and experiment E9 measures it.

### 4.5 Rounding modes

| Use | Mode | Reason |
| :--- | :--- | :--- |
| Weights | Round-to-nearest, ties-to-even | Deterministic and cheap. |
| Forward activations | Round-to-nearest, ties-to-even | Deterministic and cheap. |
| Saved activation for the weight-gradient GEMM | Round-to-nearest, ties-to-even | Deterministic and cheap. |
| Upstream gradient dY | Stochastic rounding, optional | Removes the bias in the expected value. |
| The block scale, forward pass | Nearest stored scale | Keeps the signal to noise ratio. The clip has no direction here. ADR-032 |
| The block scale, backward operands | Smallest stored scale at or above the target | Bounds `amax / s` by the top payload code, so no block clips and no row picks up a bias. ADR-032 |

Stochastic rounding is a design option, not a requirement. The hardware cost is one random-number source per lane. Experiment E6 in section 10 decides if the option is necessary.

### 4.6 No global scale

FPG4 has no tensor-level scale and no tensor-level amax. The encoder never reads the whole tensor. This is the main difference from the published recipe in arXiv 2609.02846, which keeps a tensor reference with a 50-step refresh.

Experiment E1 in section 10 must show that the removal is safe. If E1 fails, the specification adds a periodic tensor reference and the claim changes.

### 4.7 The forward activation rotation

The activation of a layer is rotated by a 16-point transform before it is quantized. The transform is a
Hadamard butterfly with a fixed sign vector, and it is applied to each block of 16 along the contraction
dimension K. It costs additions only.

| Item | Value |
| :--- | :--- |
| where it sits | between the elementwise unit and the encoder, on the activation path only |
| operation | 4 stages of 8 add or subtract, 32 operations per block of 16 |
| cycles | 8 at 4 adders, or 4 at 8 adders |
| area | 300 to 600 LUT6 in estimate. Experiment E9 measures it |
| extra memory | none, because the factor of one quarter folds into the block scale |
| inverse rotation | none. The forward pass runs in the rotated basis, and the contraction is invariant |
| cost in layer 1 of the MLP | 3.1 percent of the GEMM cycles |

The measurement is 0.80 points on MNIST-1D, with the sign correct in 10 of 10 seeds. The rotation of the
**weight gradient** was measured and rejected: it costs 16.3 percent of the gradient cycles for minus 0.07
points. The rotation of the forward activation carries the whole gain.

The weight store holds rotated weights. The PS rotates each block of 16 along K while it loads. That is a
layout rule and not extra arithmetic, because the 16 values of a K block already sit together.

This reverses the statement of section 12 in version 0.15, which put a randomized Hadamard transform out of
scope. The measurement changed the answer.

## 5. Exact integer datapath

This section states the integer rules. Sections 1 to 9 of `docs/motivation.md`
derive each part from the compression and give the purpose of each block.

### 5.1 Element product

The code of an element is c = 2 * value. The code set is {0, 1, 2, 3, 4, 6, 8, 12}. The product of two codes is an exact integer. The largest product is 144, so the product needs 8 bits.

The product table has 8 * 8 = 64 valid input pairs. The product is therefore a read-only memory of 64 entries with 8 bits each. In a 7-series FPGA one 6-input look-up table holds a 64 by 1 ROM. The multiplier costs 8 look-up tables plus 1 look-up table for the sign.

### 5.2 Block sum

For one block b and one output element, the block sum is

    S_b = sum over i in b of (c_w,i * c_x,i)

S_b is an integer. The bound is |S_b| <= 16 * 12 * 12 = 2304. The block accumulator is therefore 13 bits wide, signed.

### 5.3 Block scale application

Every scale value is an integer multiple of a power of two. Define the field N by

    N = 2^M + m     for every e

The scale value is then s = N * 2^(e - bias - M). There is one formula for every exponent code, because no configuration has a subnormal band.

| Format | M | bias | s | N range | exponent offset for E |
| :--- | ---: | ---: | :--- | ---: | ---: |
| UE5M3 | 3 | 15 | N * 2^(e - 18) | 8 to 15 | 38 |
| UE6M2 | 2 | 31 | N * 2^(e - 33) | 4 to 7 | 68 |

N at e = 0 is `2^M`, which is 8 for UE5M3 and 4 for UE6M2. Those are the smallest N values of a finite scale.

The exponent offset is 2 * (bias + M + 1).

Let the two block scales be s_w and s_x. The contribution of block b to the dot product is

    D_b = (s_w * s_x / 4) * S_b
        = S_b * (N_w * N_x) * 2^(e_w + e_x - offset)

The factor 4 comes from the payload code, which holds two times the value divided by the scale.

Define the product P = N_w * N_x and the exponent offset E = e_w + e_x - offset. Then

    D_b = S_b * P * 2^E

Conformance test 9 checks the identity D_b = (s_w * s_x / 4) * S_b over all 65536 pairs of scale codes in both formats. The identity is exact, and it is the whole scale algebra of the datapath.

The product P = N_w * N_x is a quantity of the algebra. It is in the range 64 to 225 for UE5M3 and 16 to 49 for UE6M2, so 8 bits covers both. The datapath does not build P. It applies the two factors in two stages, so the only constant of each stage is one N field, and each N field is at most 15. Section 5.4 gives the structure. P appears in this specification only as a bound and as a name for the exact product. The encoder never emits a zero scale code, so N is at least `2^M` in a valid stream, which is 8 for UE5M3 and 4 for UE6M2.

The project ruled on the structure of the term unit on 2026-10-09, and it selected the two-stage form. Section 11 records the ruling and its cost.

E is in the range -38 to 22 for UE5M3, which is 7 bits with a sign, and -68 to 58 for UE6M2, which is 8 bits with a sign.

### 5.4 Exactness

The product S_b * P is exact. The tight bound on T_b depends on the format, because N is at most 15 for UE5M3 and at most 7 for UE6M2.

| Format | Largest N | Bound on the absolute value of T_b | Width, signed |
| :--- | ---: | ---: | ---: |
| UE5M3 | 15 | 2304 * 225 = 518,400 | 20 bits |
| UE6M2 | 7 | 2304 * 49 = 112,896 | 18 bits |

The result is exact at either width. UE6M2 needs two bits fewer, and section 5.7 carries that saving into the layer accumulator.

The term T_b is built from conditional adds of shifted copies of S_b, and not from a multiplier resource. The unit multiplies by N_w and then by N_x, so it holds two chained constants instead of one product table. The number of conditional adders is the canonical signed-digit count of each constant. N is at most 15, so the count is at most 2 for each stage. UE5M3 needs 4 adders and UE6M2 needs 2. A single-stage form with P as the constant would need 4 adders and 32 look-up tables for UE5M3, and 3 adders and 32 look-up tables for UE6M2, because P reaches 225. Section 9 gives the structure and the size.

The shift by E is exact when E is zero or positive. When E is negative, the shift discards low-order bits. This is the only rounding point in the datapath.

### 5.5 Bit widths

| Signal | Width | Bound |
| :--- | :--- | :--- |
| Payload code | 4 bits | 12 plus sign |
| Element product | 8 bits | 144 |
| Block sum S_b | 13 bits signed | 2304 |
| Mantissa product P, a bound and not a register | 8 bits | 225 |
| Scaled block value T_b | 18 bits signed (UE6M2), 20 bits signed (UE5M3) | 112,896 or 518,400 |
| Scale exponent offset E | 7 bits signed (UE5M3), 8 bits signed (UE6M2) | -38 to 22, or -68 to 58 |
| Layer accumulator | **48 bits**, one width for the engine | section 5.7. The point is `min(y)` of the layer, or the fixed `24.24` that the experiments use |
| Guard-bit budget G | 12 insurance, 16 insurance-plus. **Not used by the built datapath** | section 5.7, insurance form only |

### 5.6 Alignment

The layer accumulator sums the block contributions, and the contributions have
different exponents. They must be brought to one binary point before they add.
There are two ways to choose that point.

**The built form: one fixed binary point per layer. Decided.**

1. **The numeric format is two's complement fixed point.** A floating-point
   accumulator rounds on every add. The fixed point rounds once per output value.
2. **The point is `p = min(y)` of the layer**, where `y = Y + K0` is the exponent of
   one term and `Y = e_A + e_W` is the sum of the two scale exponents. That is the
   bottom of the scale window, and it is a field of the layer descriptor.
   **The experiments use a fixed `24.24` point.** It is exact on all six layers of
   the two datasets, because no `min(y)` is below -24 and no sum reaches `2^23`.

Every term of one reduction must reach one common point before the add. That is
arithmetic and not a choice: terms arrive at different exponents, and a sum needs one
scale.

Measured, as data and not as a decision. These are the largest sums of each layer on
the test sets, 10,000 samples, rule `L1c`, UE5M3, with the top bit and the span that
any candidate width would have to cover:

| dataset | layer | max absolute `C` | top bit | span |
| :--- | ---: | ---: | ---: | ---: |
| MNIST | 1 | 22.70 | `2^5` | 25 |
| MNIST | 2 | 33.95 | `2^6` | 19 |
| MNIST | 3 | 28.00 | `2^5` | 16 |
| MNIST-1D | 1 | 93.99 | `2^7` | 30 |
| MNIST-1D | 2 | 139.22 | `2^8` | 20 |
| MNIST-1D | 3 | 143.00 | `2^8` | 19 |

**Applying the exponent E is one shift into that point.** There is no reference
exponent and no pre-scan. The loss is that a term whose exponent is far below the
largest term of the same reduction loses low bits, and a term that falls entirely
below the point adds zero.

**The accumulator saturates.** A register at `F` overflows when the absolute value of
`C` reaches `2^(p+47)`. An add that overflows holds the rail of the sign of the two
addends and does not wrap, and the datapath raises a sticky flag that a counter counts.

Saturate is the rule for two reasons. A wrapping accumulator corrupts the output
silently, which section 11 already said. And the saturating form measured **73 LUT6
against 97 LUT6** for the wrapping form, out of context on `xc7z020clg400-1`, with both
forms through the same 40,215-vector gate, so the safer rule is also the smaller
circuit. The saturating add costs 1.16 ns on a path of 4.344 ns, which still fits the
8 ns period with 3.7 ns to spare. The measurement is in `rtl-plan.md` section 5.5.

**The reference for this rule is `python/intmodel.py`.** The training ladder
(rungs L3 to L10b) multiplies in float32 and the L1 sweeps accumulate in float64.
Neither can overflow a 48 bit register, so no ladder run ever tested the rule. The
fixed point sweep `l1e_sweep.py` variant E3 chooses its binary point after it sees
the data, so its limit is never reached either. `intmodel.py` fixes the point per
layer, saturates at 2^47, raises the sticky flag, and clamps the shift at 27. It
agrees with exact rational arithmetic (`python/tests/test_intmodel.py`, 820 checks)
and it writes the vectors that the RTL lane reproduces bit for bit
(`python/lane_vectors.py`, 16,218 blocks, both formats).

**The insurance form: a reference exponent from a pre-scan.** The block with the
largest E in the group sets the reference, every other block aligns to it, and a
guard budget G keeps the small terms alive. When a block needs a right shift of
more than G bits the datapath flushes it to zero and sets a sticky bit. This is
what section 3 of `docs/rtl-plan.md` describes, and what experiments E5 and E8
measured. It is **not** the datapath that is built, because the fixed point meets
the requirement on the measured tensors and it costs no pre-scan.

The evidence for the insurance form is kept because it sets the bound. The
measured spread of the block exponents inside one group is one octave at the
median and five octaves in the worst real case, so G = 12 is far above the
requirement. The hard synthetic case with a 12-decade range needs G = 10 for an
aggregate cost below 0.05 dB, and its error tail falls below 0.03 percent of the
RMS at G = 16. Measurement E5 shows that G = 0 cuts the signal to noise ratio of a
real matrix product from 18.02 dB to 3.71 dB, which is why the guard budget exists
in that form. The fixed-point form does not need G, because the point sits below
the largest term instead of above the smallest one.

### 5.7 Layer accumulator width

**Decided: 48 bits, one width for the whole engine.**

    width = 20 + (max(y) - min(y)) + ceil(log2(nb))

| piece | what it counts |
| :--- | :--- |
| `20` | one term: the 19 magnitude bits of `S_b * x` plus the sign. `x` is the significand of the scale product |
| `max(y) - min(y)` | the **distance** of the scale window of that layer, in octaves. `y` is the exponent of one term |
| `ceil(log2(nb))` | the **growth** of a sum of `nb` terms of the same size. `nb` is the number of blocks in the reduction, `K / 16` |

| `nb` | growth | distance that 48 bits covers |
| ---: | ---: | ---: |
| 49 | 6 | **22 octaves**, which is 6.6 decades |
| 256 | 8 | **20 octaves**, which is 6 decades |

**The two questions stay separate, and their answers must not be added.** The first is
"can the sum overflow", and the growth term answers it. The second is "does the one
point drop low bits", and the distance term answers it.

**The evidence for the second question.** The register has one binary point for all
`nb` terms, so it must reach from the finest low bit that any term uses to the top of
the largest sum. Measured by `python/width_probe.py` on the test set of each dataset,
10,000 samples for MNIST and 20,000 for MNIST-1D, 1 seed:

| dataset | format | one term | sum of full terms | one binary point | top bit | finest low bit |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| MNIST | UE6M2 | 15 | 21 | 23 | `2^2` | `2^-20` |
| MNIST | UE5M3 | 17 | 23 | 25 | `2^2` | `2^-22` |
| MNIST-1D | UE6M2 | 15 | 21 | 28 | `2^5` | `2^-22` |
| MNIST-1D | UE5M3 | 17 | 23 | 30 | `2^5` | `2^-24` |

**The failure condition is exact and it is short.** A term loses bits if and only if
its own low bit sits below the register's low bit, which is `span - width` bits for
the smallest term. A legal tensor can exceed any built width: `python/width_probe.py`
builds one with a span of 40 and one with a span of 51, both from legal scales, and
both stay above 190 dB of signal to noise ratio, because the bits that are lost sit
that many octaves below the largest term. The failure is self-limiting. Section 4.5 of
`datapath.md` gives the one case where it is not, which needs a span above 47 and
cancellation between two large terms at the same time.

**The footprint, and the sum on top of it.** The width that drops no bit of any term
takes the top of the largest term. The register must also hold the largest sum, and
with `nb = 49` the sum reaches `ceil(log2 49) = 6` octaves higher. The requirement is
therefore `top of the largest sum - finest low bit + 1`, which is 28 bits for MNIST
layer 1 and **32 bits for MNIST-1D layer 1**. A 31-bit register would overflow
MNIST-1D. These are measurements of the data and they are not the rule.

Replacing the top of the largest sum by the bound of one term plus the growth gives the
rule above. On MNIST-1D layer 1 the footprint is 30 positions, so the data uses about
`30 - 20 = 10` octaves of distance, and the rule gives `20 + 10 + 6 = 36`. **The built
48 covers 22 octaves, so it carries 6 octaves of distance beyond the measured need.**

**A fixed width does not cover every legal input, and that is the declared distance
doing its job.** Enumerating the 255 scale codes, with 12 payload units in all 16
positions of both operands and `nb = 49`, the worst legal reduction spans:

| case | UE5M3 | UE6M2 |
| :--- | ---: | ---: |
| worst value, `nb` maximal terms at the largest scale | 24 bits | 22 bits |
| worst spread, the same plus one block at the floor of the window | **86 bits** | **148 bits** |

So 48 bits covers 48 of the 86 positions that the worst legal reduction spans, and the
rest are lost unless the encoder clamps the window. That is what a fixed point does,
and `datapath.md` 4.5 gives the two conditions under which the loss stops being
harmless. On the measured tensors the requirement is 28 to 32 bits, because a trained
network does not put the floor of the window and the top of the window in the same
layer: the block maxima of one real layer cover 4.5 decades, which is 15 octaves.

Experiment E3 measured the cost of a shortfall: 20 bits gives 103.1 dB and 24 bits
gives 148.9 dB of layer-1 signal to noise ratio, against about 20 dB of error in the
operands. A shortfall of a few bits therefore does not reach the result.

**The count is the number of blocks and not the contraction length**, so a larger block
size reduces the accumulator. The number of output columns does not change the
width. It changes the number of accumulator registers: one per output column in a fully
parallel engine, and one per lane in the 4-lane engine, reused for the other columns.

**Raising the width at run time is impossible.** The fabric cannot grow. A wider
accumulator is a new bitstream, and the distance and growth allowances inside 48 bits
are what let one bitstream serve more than one model.

The earlier form of this section was `T_bits + G + ceil(log2 n)`, with T_bits of 20
for UE5M3 and 18 for UE6M2 and G = 12, which gives 35 to 40 bits. That form keeps
the point movable and buys the small terms back with guard bits. It is kept as the
insurance bound, it is provable without measuring the data, and it costs 6 bits
more than the built form on this model.

### 5.8 The bias

The bias enters no multiply, so it has no block and no scale. It is one signed
fixed-point constant per bias value, at the binary point of the layer accumulator,
and it is **loaded as the accumulator's initial value** before the first term.
There is no decoder and no adder.

Its width is the accumulator width of section 5.7, because it is the initial value
of that register. It is 48 bits, which is 2,016 bits for the 42 bias values against a
weight store of 58,509 bits, and that is 3.4 percent of the store. Against the FP4
per-value store of 504 bits, the extra is 1,512 bits, which is 2.6 percent of the
store and 189 bytes.

An FP4 bias store was measured and rejected. One shared scale per layer loses up
to 1.14 points of accuracy, and one scale per value costs 42 extra scale constants
for at most 0.10 points. The measurements are in section 4.6 of `datapath.md`.

### 5.9 The optimizer state format

The optimizer keeps two state tensors per weight: the first moment `m` and the second moment `v`. Neither
uses the payload format of the weights. The measurement that forced this is L7b: `v` spans up to 41 octaves
inside one block, and a linear grid dies at 8 bits and at 16 bits.

**The first moment `m`.** 16 bits per value, signed, relative to the largest value of its own block column.
The reference is the block maximum, so the 16 bits sit where the momentum is.

**The second moment `v`.** The engine stores the reciprocal, `r = 1/sqrt(v)`, and it stores it on a
logarithmic grid.

| Field | Value |
| :--- | :--- |
| shared exponent | 8 bits, one per block of 16 values, in half octaves |
| offset code | 6 bits per value, counting down from the block maximum, in half octaves |
| code 0 | the value `v` is exactly zero. The block is dead and it takes no step |
| resolution | 0.5 octave |
| range below the block maximum | 31 octaves, which is 62 steps of half an octave. The measured span of `r` inside blocks of 16 is 20.6 octaves |
| state per weight | 27.0 bits, which is 8 plus 6 plus its part of the block scale |
| share of the part | 28.7 percent, 40.2 blocks of BRAM36 of the 140 on the device |

The consequence is the reason for the choice. `1/sqrt(v)` becomes an exponent shift, so the square root and
the division both leave the datapath. The measurements are `experiment_L7c.md` and `experiment_L7d.md`.

**The store error.** The error that the store discards, `err = value - store(value)`, is added into `m` at
the next step. That is the ECO mechanism. It carries the rounding part only: the injection is clipped at one
payload level, because a larger error means the store clipped the value and a clipped value has no remainder
to keep. The measurement: without the clip one block of `W1` reached 2.4576e5 and 14 entries left the
payload range, and with the clip the largest weight stayed at 0.234.

### 5.10 The optimizer arithmetic

Every operation is an add, a shift, a comparator or one small fixed point multiply. There is no divider and
no square root.

| Quantity | Format | Note |
| :--- | :--- | :--- |
| gradient | 48 bits, fixed point, the point in the descriptor | per layer |
| `b1` | 58982 / 65536 | the decay of the first moment |
| `1 - b1` | 6554 / 65536 | the two taps sum to 65536 exactly |
| `b2` | 65470 / 65536 | the decay of the second moment |
| `1 - b2` | 66 / 65536 | |
| `lr` | 1049 / 2^20 by default | one register, written by the PS |
| the step constant multiply | 16 by 20 into 36 bits | one multiplier, once per step |
| rounding of the step | arithmetic shift right | truncates toward minus infinity |
| `FRAC` | 14 | fractional bits below one payload level |
| `E_MAX` | 24 octaves, 6 bits | the clamp on the block exponent of `r` |
| `eps` | **removed** | `E_MAX` replaces it. There is no denominator to floor |
| the bound on the injection error | plus or minus **64 payload levels**, which is plus or minus 32 block scales | a runaway guard, not a model of the store. The original derivation of plus or minus 2 assumed that a store error is at most half of a grid gap. The measurement of 2026-11-29 says the store error reaches **32 block scales**, and a two-level bound clips **3.86 percent** of injection errors and costs **1.32 points** on the ruler over ten seeds, worse on **10 of 10**. At 64 levels the clip rate is **0.0000 percent**. A counter counts every hit |

**The step.** `step = m * c_t * 2^e`, where `e = -0.5 * log2(v_max)` of the block and `c_t` comes from
section 5.12. The weight moves by `p - step`, because Adam subtracts. The step lands in the payload's own
units, so the re-encode after the step is a shift and not a division.

**`E_MAX` replaces `eps`.** `eps` was a floor on the denominator, which is a ceiling on the step. There is no
denominator, so the same job is done by a clamp on the exponent. The value 24 is one octave above the widest
span that the data produced, which is 20.6 octaves inside blocks of 16 on `W1`. The clamp is not dead logic:
it fires where the injection has written into `m` while `v` stays zero, which is the dead border of the
network.

**The counters.** Six counters are kept per run, because a silent saturation is a wrong answer that looks
correct.

| Counter | Meaning |
| :--- | :--- |
| `clamp` | a block exponent reached `E_MAX` |
| `zero_step` | the step was smaller than the last bit of the update path |
| `m_clip` | a momentum value reached its 16-bit rail |
| `overflow` | the 36-bit product could not be shifted into range |
| `inj_clamp` | the injection reached `E_MAX` |
| `inj_err_clip` | the injection carried a saturation and it was clipped |

### 5.11 The optimizer rules, and the user choice

All six rules are built in the fabric, and the user chooses one at run time. The engine does not ship with a
hard wired rule.

| Rule | Store accuracy on MNIST-1D | State bits per weight | Share of the device | Within the 25 percent line |
| :--- | ---: | ---: | ---: | :--- |
| Adam | 87.08 | 28.0 | 29.8 percent | no, by 4.8 points of the device |
| Adafactor | 82.18 | 20.65 | 22.0 percent | yes |
| Muon, 16-bit state | 80.80 | 20.5 | 21.8 percent | yes |
| SGDM | 77.80 | not measured | | |
| Lion, 8-bit state | 73.29 | 12.5 | | |
| SGD | 62.27 | 4.5 | | |
| Muon, 8-bit state | 69.16 | | | |
| Lion, 4-bit state | 62.08 | | | |

The state budget is the maximum of the six, which is the Adam budget of 28.0 bits. The 25 percent line is
Dzemo's, and it is his to move. ADR-038 holds the comparison and ADR-039 holds the rule that all six are
built.

### 5.12 The learning rate scalar

The step is multiplied by one scalar per training step. That scalar is not the learning rate. It is

`c_t = lr * sqrt(1 - b2^t) / (1 - b1^t)`

where `t` is the training step, counted once per weight update and not once per epoch. The second factor is
the bias correction. It exists because `m` and `v` start at zero, so at step 1 the raw ratio `m/sqrt(v)` is
3.162 times the sign of the gradient, and the first steps would be 3.162 times too large.

The bias correction is mandatory. Measured against a run without it, at two epochs on MNIST: 95.07 with the
correction and 14.71 without, and the run without it diverges to a largest weight of 3.44e5.

**The table.** `g(t) = sqrt(1 - b2^t) / (1 - b1^t)` is held in a table that the PS writes once at setup.

| Field | Value |
| :--- | :--- |
| entries | 1,280 |
| width | 16 bits |
| size | 2.5 KiB, which is 0.40 percent of the 5,160,960 BRAM bits |
| index | the position of the top bit of `t`, then 6 bits below it |
| coverage | 31,250 steps, which is ten epochs on MNIST-1D |
| worst error of `c_t` | 0.52 percent |

**`lr` stays outside the table**, as one register. A continual learning run changes `lr` at a task boundary,
and that is then one register write instead of a table rewrite. A pretraining run that wants a decay writes a
second table, or rewrites `lr` once per epoch. Section 13 of `rtl-plan.md` places every mechanism against the
three training modes, and it records that a decay applies to pretraining and not to continual learning.

**The step counter.** If `t` restarts at a task boundary, then `g(1)` is 0.316, so the step is multiplied by
3.162 and it falls back to 1 over about 1,000 steps. That is a warm restart from the rule itself, and it is a
choice that the descriptor carries.

## 6. Error budget

The datapath has exactly three error sources.

| Source | Maximum relative error | Applies to | Notes |
| :--- | :--- | :--- | :--- |
| Payload rounding | 20 percent above one scale unit, 33.3 percent between 0.5 and 1.0, and 100 percent below 0.25 | Every element | The dominant term. The measured whole-tensor error is 9.4 percent RMS |
| Scale grid rounding | 5.88 percent | Every block | One error per block of 16. |
| Alignment and flush | One low bit of the fixed point for a term that falls below it, and zero for a term that falls entirely below it | Every block pair | The measured footprint is 25 bits on MNIST and 30 on MNIST-1D, and the accumulator is 48. Experiment E3-20 reached 103.1 dB of layer-1 signal to noise ratio, which is 80 dB above the error of the operands |
| Top-end scale saturation | Not bounded | Every block | A fault term, not a rounding term. |

The fourth line is not a rounding effect. A block whose ideal scale is above the largest scale of the format saturates, and the payload of that block saturates with it. The cost depends on the energy of the block. Experiment E3 shows a case where 2 blocks of 8192 carried 99.99 percent of the error energy.

The bottom of the range fails in the other direction and the damage is small. A block whose ideal scale is below the smallest scale of the format floors out. Values that small carry almost no energy, so the damage stays local.

The consequence is that the bias choice is not symmetric. The bias must come from the range audit in experiment E1.

The encoder must count every saturated block and report the count. A saturated block is then a visible event in a training run, and not a silent loss of accuracy.

The payload term dominates. The scale term is second order, because one scale error covers 16 elements.

The mantissa bits of the scale are the cause of the only multiplication in the datapath. Measurement E3 shows that they buy 3.5 to 6.3 dB against a scale with a power of two, which is the E8M0 format of MXFP4. Section 9 states the size of that multiplication, and section 5.4 gives the bound on the number of shift-and-add steps.

This table gives the reason for experiment E3. An E8M0 scale has a maximum relative error of 20 percent, which is equal to the payload term. A UE6M2 scale has a maximum relative error of 11.1 percent. Experiment E3 measures the cost of these two options.

The table also shows that the extra fraction bit in UE5M3 is cheap. The scale multiply happens once per block, so one extra adder in the boundary unit is the whole cost.

## 7. Storage and traffic

| Item | Bits per element | Notes |
| :--- | :--- | :--- |
| Payload | 4 | |
| Block scale | 8 / 16 = 0.5 | |
| Total | 4.5 | The same as NVFP4, without the FP32 tensor scalar. |
| Optimizer state, Adam | 27.0 | section 5.9 |

### 7.1 The memory hierarchy

The weight store and the optimizer state **stream from DDR**. BRAM is a cache and it is not the capacity
limit.

| Level | Holds | Size on the MLP |
| :--- | :--- | :--- |
| PS DDR | the FP4 weight store, 247 Kbit, and the optimizer state, 1,538 Kbit | the whole model |
| BRAM, tile A | one tile of operand A | one tile |
| BRAM, tile B | one tile of operand B | one tile |
| BRAM, state tile | one tile of the optimizer state | one tile |
| registers | the accumulators, the counters and the pointers | a few hundred bits |

A bridge moves a tile from DDR to BRAM and prefetches the next one. A tile of zeros is skipped. The area of
the bridge is not estimated in this document, and it is a new item of experiment E9. ADR-041 records the
decision. The sentence that the fabric owns the FP4 weights stays true: DDR holds the same bytes as the store
and not a second copy.

## 8. Reference model

The reference model is the authority. It is a small, readable Python module. It is bit-exact and it uses no floating-point arithmetic in the quantization path.

Requirements:

1. The quantizer accepts a float32 array and returns the payload codes, the scale codes, and a statistics record.
2. The decoder accepts payload codes and scale codes and returns float32 values.
3. The integer dot product accepts payload codes and scale codes for both operands and returns the exact integer result before the final flush.
4. The model emits and reads a test vector file, so an RTL testbench can compare bit for bit.
5. The model runs on the Zynq processor of the PYNQ-Z2 board.

Conformance tests:

1. All 256 scale codes decode to the values in section 4.3.
2. All 16 payload codes decode to the values in section 4.1.
3. A block of all zeros produces scale code 0, payload index 0 in every element, and a zero block sum.
4. A block with one outlier equals the case where the outlier is the maximum.
5. A block that saturates reports a saturation count of at least one.
6. A dot product of maximum codes equals 2304 for B = 16.
7. The integer path agrees with the float path for a tolerance of zero, for a random test set of 10^6 elements, when E is positive.
8. The threshold encoder of section 4.4 agrees with an encoder that uses exact rational arithmetic, over every block of the test vectors.
9. The identity `D_b = (s_w * s_x / 4) * S_b` holds for every pair of scale codes in both formats, which is 65,536 pairs in each format, with tolerance zero.

## 9. Hardware plan

The build plan is `docs/rtl-plan.md`. It holds the architecture, the module list, the interfaces, the time budget, the test strategy, and the acceptance criteria. This section holds the target device and the three variants that the paper compares.

| Item | Value | Source |
| :--- | :--- | :--- |
| Device | XC7Z020-1CLG400C | PYNQ-Z2 |
| Look-up tables | 53,200 | Device |
| Flip-flops | 106,400 | Device |
| DSP48E1 slices | 220 | Device |
| Block RAM | 140 blocks of 36 Kb, or 630 KB | Device |

### 9.1 The PS boundary

The PS sets the engine up and then leaves the inner loop.

| Who | Does | When |
| :--- | :--- | :--- |
| PS | writes the descriptor list, the package fields, the `g(t)` table and `lr` | at setup |
| PS | writes `lr`, and optionally restarts `t` or writes a new table | at a continual learning task boundary |
| PS | runs softmax and the cross entropy loss | for the first build |
| fabric | the GEMMs, the quantizers, the optimizer step, the store | every step, without the PS |

Softmax and the cross entropy loss move to the fabric as soon as the first board run is signed off. ADR-042
records the decision.

### 9.2 The build order

The engine is built from basic blocks, in the order 0 to 9 of `docs/rtl-plan.md`. Each block is gated by
three things: a bit exact reference in Python, a testbench in cocotb, and an out of context synthesis report.
The synthesis report must show **0 DSP48E1 slices** in every block. The datapath is pure logic.

| Block | Content |
| :--- | :--- |
| 0 | the package, the testbench kit, the bit true integer model |
| 1 | the six arithmetic parts, each measured alone |
| 2 | one lane, joined, at a target of 125 MHz |
| 3 | the encoder, the block maximum, the scale snap, the draw source, the rotation |
| 4 | four lanes, the tile memories, the GEMM core |
| 5 | the sequencer and the descriptor list |
| 6 | the two backward GEMMs, with 16 by 16 blocks and stochastic rounding |
| 7 | the store, the state, the injection and the six rules |
| 8 | the PS interface, the block design, the bitstream, the overlay |
| 9 | the place and route, and the chip area map |

| Board fact | Value | Source |
|-|-|-|
| PL clock | 125 MHz on board, target 150 to 200 MHz | Board and speed grade |
| DDR3 | 16-bit at 1050 Mbps, about 2.1 GB/s peak | Board |
| PS | 2 Cortex-A9 at 650 MHz | Board |


The processing element contains one 64 by 8 product read-only memory, one 13-bit block accumulator, and one boundary unit. The boundary unit contains the table that decodes the N field of each operand, the term unit of section 5.4, the shifter that applies the exponent E, and the layer accumulator of section 5.7. The boundary unit holds no product table.

The table that decodes the N field is a function of the mantissa field alone, so it holds 8 entries of 4 bits for UE5M3 and 8 entries of 4 bits for UE6M2. One 6-input look-up table holds a 64 by 1 read-only memory, so the whole table fits in one look-up table. Section 5 defines the table, and the count comes from the width of the mantissa field and not from synthesis.

The product of two payload elements is not a multiplication in the arithmetic sense. It is a table read of 8 look-up tables, and it stays that way.

The datum has exactly one multiplication, and it is the term unit. The term unit holds two chained scale multiplications of the kind that the format defines. It holds no multiplier resource of any kind.

Every scale code decodes to a value of the form N * 2 ** (e - bias - M). A multiplication of two scales is therefore an addition of the exponents and a multiplication of the two N fields. The exact dequantized value of one block is S_b * s_w * s_x / 4, and the datapath computes S_b * N_w * N_x * 2 ** E with E = e_w + e_x - offset. The two agree for every pair of scale codes, and conformance test 9 checks that fact.

The addition of the exponents is one 7-bit or 8-bit adder for each block. The product N_w * N_x is a small integer product of two 3-bit or 4-bit fields, and the term unit applies it to S in two stages.

    T = (S * N_w) * N_x

A multiplication by N is a group of conditional adds of shifted copies of S. The number of adders is the number of nonzero digits of the canonical signed-digit form of N, less one. The count is bound by the mantissa width, and it is not estimated.

| Format | N field values | Adders for S * N, one stage | Stages | Adders in the term unit |
| :--- | :--- | ---: | ---: | ---: |
| UE6M2 | 4 to 7 | 0 or 1 | 2 | 2 at most, 1.5 on average |
| UE5M3 | 8 to 15 | 0, 1, or 2 | 2 | 4 at most, 2.25 on average |

UE6M2 is the cheaper format in this unit, because its N field is smaller. The shift of each partial product is a fixed amount, so it costs no logic.

A DSP48E1 slice holds a hardened network of the same kind. The AMD user guide UG479 describes the slice as a 25 by 18 two's-complement multiplier followed by an accumulator. UG369 describes the multiply operation as the generation of partial products that a second stage adds. The shift-and-add network and the DSP slice are the same arithmetic, and different hardware. FPG4 uses the look-up-table form, because the unit is two adders and the look-up tables are not scarce.

| Form | Look-up tables | Cycles | Note |
| :--- | ---: | ---: | :--- |
| One adder, shared by the two stages | about 25 | 2 | Fits the 16-cycle block period many times over |
| One adder for each stage, in parallel | about 45 | 1 | The faster form, and not necessary |

The unit runs once for each block, which is once for 16 multiply operations. The datapath therefore needs no DSP48E1 slice for the term unit, and the DSP count of the design stays at zero.

Experiment E9 measures the two forms. The counts of the table above come from the format, and they do not depend on synthesis.

A boundary unit is busy for one cycle in 16. Several lanes can therefore share one boundary unit in a round-robin. That is the lever for the area of an array, and section 3.1 of `docs/rtl-plan.md` records it.

A variant with the term multiply on a DSP48E1 exists for one purpose only. It measures the area that the look-up-table form costs. It is not a fallback for the design and it is not a plan for the hardware.

The scale configuration is three parameters: the exponent bits, the mantissa bits, and the bias. A configuration change touches the decode and the constants only. The payload quantizer, the integer multiply, the shifter, the accumulator, and the two conditional-add stages are common to every configuration, because each stage takes one N field as its constant. The size of the change is a synthesis question, and it belongs to experiment E9. The change costs no extra element storage.

**The block scale encoder is not designed yet.** It is the one stage of the
pipeline with no circuit behind it, so this document states no area for it and no
count of encoders. The target is **8 cycles or fewer per block of 16 values**,
which keeps it level with a 4-lane MAC array. Section 4 of `engine.md` holds its
row in the cost scoreboard. Experiment E9 measures its area and its effect on the
clock, for the rules `amax6` and `four6`.

What is known about the encoder is the parts it must contain. A maximum tree over
the 16 values. A scale encoder that turns `amax` into an 8-bit code. Sixteen payload
quantisers. A pack of 16 payload codes and one scale code into 72 bits. And, for
the rule `four6`, an error accumulator and a second pass.

**The encoder must buffer one whole block, and the buffer holds the raw values, not
the payload codes.** `amax` must see all 16 values before any of them can be
encoded, because the scale comes from their maximum. So 16 values at the width of
the input is **512 flip-flops** per block, and it cannot be a shift register of
4-bit codes. The earlier version of this section said the buffer holds payload
codes and costs about 4 look-up tables per lane. That is wrong, because the payload
codes do not exist until after the maximum is known.

The buffer is a property of block scaling, and it stays. Experiment E8 measured the
cost of removing it. A delayed encoder uses the statistics of the previous block,
and it costs 7.48 dB on the real tensors and 30.39 dB on a 12-decade stress case.
Section 8 of `docs/results-e8.md` records the measurement.

The rule `four6` doubles the arithmetic of the encoder, because the second pass
needs a second scale encode, a second payload pass, 16 subtractions, 16 absolute
values, and a compare. Measurement E8 shows that the choice of the rule changes on
38 to 55 percent of neighbouring blocks, so the choice cannot be made one block
ahead. The encoder therefore carries the cost of the rule that is chosen, and
`four6` is close to twice the area and twice the cycles of `amax6`.

The three variants to compare are:

1. FPG4 with a look-up-table accumulator.
2. FPG4 with a DSP48E1 accumulator.
3. Pure DSP-packed INT4, as the baseline.

## 10. Experiments

Each experiment has a deliverable and a gate. A gate is the hardware decision that depends on the result.

**Two naming series are in use, and they are different plans.** The **E series** below is the format, error and synthesis plan of this document. The **L series** in `experiment_plan.md` is the numerical ladder, L0 to L10b, which measures what the format costs in accuracy on MNIST and MNIST-1D. The only name they share is `E9`, which is synthesis in both. Read "rung E9" as this table's E9.

The ladder is complete through L10b, and each rung has a document in `docs/`:
`experiment_L1.md` to `experiment_L5.md`, `experiment_L7.md`, `L7b`, `L7c`, `L7d`, `L8`, `L9`, `L10` and
`L10b`. The number that the ladder exists to produce is the **deployed accuracy** of the quantized model, and
each rung document carries it. The float reference of the same architecture is 97.45 on MNIST and 90.50 on
MNIST-1D. A rung number is quoted in this document only when it decides a format, and the accuracy
comparisons stay in the rung documents, where the seeds and the standard errors live.

| ID | Experiment | Deliverable | Gate |
| :--- | :--- | :--- | :--- |
| E1 | Range audit over weights, activations, dY, dW and dX for a full training run. | Saturation rate and the required exponent window for each tensor class. | The bias choice for the scale, the alignment width, and the validity of section 4.6. |
| E2 | Scale-rule sweep at B = 16. Rules: four6, the second largest value, the 75th percentile, the lowest block error, and the oracle. | Error per rule, the dead zone, and the worst-block error. | The specification of the scale unit. Done on 2026-10-07. The rule is `four6`. |
| E3 | Scale-format threat test at B = 16. Formats: E8M0, UE6M2, UE5M3, E4M3 with and without a tensor reference. | One error number and one table per format. | Whether the paper can defend the fraction bits in the scale. |
| E4 | Reference-model conformance. | A pass or fail record against section 8. | The authority for all RTL comparison. |
| E5 | Error attribution between payload, scale, and alignment. | The split of the total error. | The guard-bit budget G, or the fixed binary point of section 5.7. Done 2026-10-09 for the guard-bit form: G = 12 and `T_bits + G + ceil(log2 n)` bits. The built datapath uses the fixed point instead, because it meets the requirement on the measured tensors, and experiment E3 sized the loss: 20 bits gives 103.1 dB of layer-1 signal to noise ratio and 24 bits gives 148.9 dB |
| E6 | Backward signal under stochastic rounding. | The cosine between the quantized update and the float32 update, and the rate of zero updates. | Whether the hardware needs a random-number source. |
| E7 | End-to-end training of a small model against FP32, BF16, FP16, FP8, MXFP4, and NVFP4. | Loss, and tokens to reach a loss target. | The acceptance criteria for the board demonstration. |
| E8 | Delayed scaling. The encoder uses the statistics of the previous block. | Error and the area saved by the removal of the buffer. | Whether the array needs a block buffer at all. Done 2026-10-09. The delay costs 7.48 dB on the real tensors and 30.39 dB on a stress case. The buffer stays. |
| E9 | Synthesis of the block scale encoder. | Area, and the change of the clock, for the rules `amax6` and `four6`. | Whether `four6` fits the timing budget. It is the fallback gate for the rule. |

E1, E3 and E4 come first. Each one costs less than one day of work and each one can stop the project.

## 11. Open decisions

0. The structure of the term unit. Decided 2026-10-09. The term unit multiplies by N_w and then by N_x, so `T = (S * N_w) * N_x`. It holds no product table. A ruling was needed because section 5.3 and section 9 of an earlier revision described a 256 by 8 read-only memory for `P = N_w * N_x` and a single stage `T = S * P`, while section 5.4 and `rtl-plan.md` section 3.1 described the two-stage form. The two-stage form is never worse and it is better for UE6M2, and it needs no read-only memory. The computed costs are 4 conditional adders and 0 look-up tables for UE5M3, and 2 adders and 0 look-up tables for UE6M2. The single-stage form is 4 adders and 32 look-up tables for UE5M3, because P reaches 225, and 3 adders and 32 look-up tables for UE6M2. The ruling is recorded in `learn-fpg4/REVIEW.md` item F1.
1. The bias choice for the scale. The default is 15, which matches the published work. E1 decides. E3 shows that the top of the range is the dangerous end, because the largest values carry the energy.
2. The scale-selection rule. Decided by E2. The rule is `four6`, which tests the two candidate scales amax/6 and amax/4 and keeps the better one. It gains 0.17 to 2.64 dB against the largest-value rule. Clipping the top of the block is rejected. The test that chooses between the two candidates is the absolute error of the block, not the squared error, and not a saturation test. The absolute error needs no multiplier, and it loses only 0.14 dB against the squared error. The rule doubles the work of the encoder. The area and the clock effect of that doubling are open, and they come from synthesis in experiment E9. If the encoder does not close timing, the fallback is the rule `amax6`, which costs 0.70 dB on the real tensors. The measured values on the real tensors are 21.27 dB for `four6` and 20.57 dB for `amax6`, both from measurement E2 in this project.
3. The guard-bit budget G. Decided by E5 for the guard-bit form, and superseded for the built datapath. The value is 12 for the standard configuration and 16 for the insurance configuration. The measured spread of the block exponents inside one group is one octave at the median and five octaves in the worst real case, so the measured requirement is 4 to 6. The built datapath uses the fixed binary point of section 5.7 instead: `width = 20 + (max(y) - min(y)) + ceil(log2(nb))`, which is 48 bits for the engine. The guard-bit form stays as the insurance bound at 35 to 40 bits.
4. Stochastic rounding for dY. The default is off. E6 decides.
5. The tensor reference. The default is none. E1 decides.
6. The scale configuration. This decision is open until E7. Two positions are defensible, and the hardware supports both. The hardware cost is not the same for the two, and the measurements of this revision change the balance.

   Position A, UE5M3 with bias 15. It is the more accurate configuration. It costs 0.17 dB against the payload floor on the real tensors, and it matches the NVFP4 surrogate. The measured spread of block maxima in the audited run is 4.5 decades, and the window holds 9.58 decades. Its hardware is the larger of the two: the term unit holds 4 adders, and the N field is one bit wider.

   Position B, UE6M2 with bias 31. It is the safer configuration. It costs 0.38 dB against the payload floor on the real tensors, which is 0.21 dB more than position A. In exchange it holds 19.14 decades, so a tensor with a very wide dynamic range cannot push a block maximum above the window. Measurement E3 shows that such a tensor costs UE5M3 a factor of 100 in error power, and costs UE6M2 nothing. Its hardware is the smaller of the two: the term unit holds 2 adders, and the N field is one bit narrower. It needs one bit more for the exponent offset E, which the shifter uses and the accumulator does not.

   The stated reason for the open decision is the risk of a single very large activation value. That risk is not present in the audited run, and no small model will produce it. Section 1.1 records the status. The counts above come from the format, and experiment E9 measures the two builds.
## 12. Out of scope

Inference kernels for a deployed model. Weight-only quantization. Sparsity. Non-16 block sizes, except in experiment E2. Attention and normalization kernels. Multi-FPGA systems.

A randomized Hadamard transform **is in scope**, as of version 0.16. It is the answer to one case that no scale rule can repair. A block that holds one value 1000 times larger than its neighbours loses 92 percent of those neighbours to zero. A Hadamard transform spreads such an outlier across many blocks, and it uses additions only. Experiment E2 measured the case, and section 4.2 of `docs/results-e1-e3.md` records the result. Rung L8 then measured the transform inside the training loop: the forward activation rotation gains 0.80 points on MNIST-1D with the sign correct in 10 of 10 seeds, and the weight gradient rotation does not pay. Section 4.7 carries the rule.

## 13. Revision history

| Version | Date | Change |
| :--- | :--- | :--- |
| 0.18 | 2026-11-29 | Three amendments that align the document with the hardware and with what the code does. Section 4.4 step 7 now sends a payload tie to the LOWER code instead of the even mantissa bit, because `quant.payload_index` has always done that, because `python/tie_probe.py` finds ZERO exact ties on 38,112 weight payloads of three deployed models and on 64,000 activations, and because the even rule costs one parity LUT per element for a decision that never fires. Section 4.4 step 5 records that the error comparison is an exact integer sum in doubled accumulator units, cross multiplied when a candidate's scale sits below one accumulator unit. D1 records what the fabric does with a NaN block scale: a sticky flag beside the accumulator, the flag clears with `clr`, and the block adds nothing, because a fixed point register cannot hold a NaN. The gate is 102,219 checks in both formats. Nothing else changed. |
| 0.17 | 2026-11-29 | Two amendments on Dzemo's instruction. Section 5.6 decides the accumulator: it saturates and raises a sticky flag. The rule was open, and saturate is now chosen because a wrapping accumulator corrupts the output silently and because the saturating form measures 73 LUT6 against 97. The section also names the reference of the rule, `python/intmodel.py`, because no earlier Python run could overflow the register. Section 5.10 widens the injection bound from 2 payload levels to 64, which is 32 block scales, because the store error measures up to 32 block scales and the narrow bound costs 1.32 points over ten seeds, 10 of 10 worse. The bound is now a runaway guard only. |
| 0.16 | 2026-11-27 | The training datapath enters the document. Section 5.9 is the optimizer state format, which stores `r = 1/sqrt(v)` on a logarithmic grid so the square root and the division leave the datapath. Section 5.10 is the optimizer arithmetic, with `FRAC` 14, `E_MAX` 24 in place of `eps`, the 16 by 20 into 36 multiply, the arithmetic shift, and the six counters. Section 5.11 states that all six rules are built and the user chooses one, at the Adam budget. Section 5.12 is the learning rate scalar, which is `c_t` from a 1,280-entry table the PS writes, with `lr` outside the table as one register. Section 4.7 puts the forward activation rotation in the format and reverses section 12 of version 0.15. Section 7.1 streams the store and the state from DDR and makes BRAM a cache. Section 9.1 is the PS boundary. Section 9.2 is the build order. Section 1.1 records the status. The records are ADR-037, ADR-039 to ADR-043. |
| 0.1 | 2026-10-07 | The format, the exact integer datapath, the error budget, and the experiments. |
| 0.2 | 2026-10-09 | Experiment E5 sets the guard budget at 12 and the accumulator at T_bits + G + ceil(log2 NB) bits. Experiment E2 sets the rule at `four6` with the absolute-error test. Experiment E8 rejects delayed scaling and keeps the block buffer. The alignment reference is a pre-scan of the group scale codes. The RTL plan is added. |
| 0.3 | 2026-10-09 | The term unit is stated as two chained scale multiplications, and not as a multiplier. The count of adders comes from the format, and it is 2 for UE6M2 and 4 for UE5M3. The width of T_b is 18 bits for UE6M2 and 20 bits for UE5M3. Section 5.4 gains the bound table, and the width table of section 5.7 is corrected to a count of blocks and not a contraction length. |
| 0.4 | 2026-10-09 | The MX paper `arXiv 2310.10537` is added to the prior art of section 3. It states the rule that sets the block axis, and the rule that a transposed tensor changes that axis. Section 6.1 and section 6.2 of `docs/motivation.md` record the two models of a block. |
| 0.5 | 2026-10-18 | The reserved exponent 31 of UE5M3 is overridden, because its origin is not recorded. Both scales get one NaN at code 255. Neither has a subnormal band or a zero scale. The zero-scale repair rule is replaced. The UE5M3 window changes from 9.91 to 9.58 decades. The UE6M2 window changes from 19.21 to 19.14 decades. Section 4.3 carries the amendment, and the table of the affected sections. |
| 0.6 | 2026-11-09 | The amendment of 0.5 is applied to the text and the superseded text is removed. Sections 4.3, 4.4 steps 1 and 6, 5.3, 8 and 9 are rewritten to the current rules. Conformance tests 8 and 9 are added, because two places referenced test numbers that the list did not have. The revision number in the header follows the revision history. The rule `four6` is no longer stated as selected, because no measurement separates it from `amax6`. The quantity T of the old top exponent code is removed, because no code is reserved. |
| 0.13 | 2026-11-09 | The layer accumulator is decided and the stale rule is removed. Section 5.5 states 48 bits. Section 5.6 records two's complement fixed point and the point at `min(y)` of the layer, with a fixed `24.24` for the experiments that is exact on all six layers of the two datasets. Section 5.7 replaces `20 + ceil(log2(nb))` with `20 + (max(y) - min(y)) + ceil(log2(nb))`, which is the rule that has the distance term, and states the 22-octave distance that 48 bits covers at `nb = 49`. Section 5.8 carries the bias from 32 to 48 bits, so 2016 bits and 3.4 percent of the store. Section 6 and section 11 follow. The earlier rule silently assumed that every block of a layer has the same scale. |
| 0.12 | 2026-11-09 | Section 5.7 now counts the top of the largest SUM and not only the top of the largest term. The requirement is `top of the largest sum - finest low bit + 1`, which is 28 bits for MNIST layer 1 and 32 for MNIST-1D layer 1. The earlier "30 bits, two bits of margin" is withdrawn: at 32 bits MNIST-1D layer 1 has nothing spare. |
| 0.11 | 2026-11-09 | Section 5.6 is corrected. Revision 0.10 stated a rule `F = ceil(log2(max absolute C)) - 31` for the position of the binary point and treated it as decided. It was never decided. The value came from a script written to run an experiment. The section now records two open decisions: the numeric format of the accumulator, and the position of the point if it is fixed point. The measurements stay as data. |
| 0.10 | 2026-11-09 | The position of the binary point of the accumulator is now stated for the first time, as a per-layer constant `F = ceil(log2(max absolute C)) - 31`, with the measured `F` of all six layer and dataset pairs. Section 5.6 also states that overflow behaviour is not defined and is an open decision. |
| 0.9 | 2026-11-09 | Section 5.7 and `datapath.md` section 4.5 now state the exact condition under which a legal tensor defeats 32 bits, and the measurement that shows the failure is self-limiting: a span of 40 gives 191.2 dB and a span of 51 gives 230.1 dB. `python/width_probe.py` builds both. |
| 0.8 | 2026-11-09 | Section 5.7 now separates two requirements. Requirement 1 is the sum and it grows with `nb`. Requirement 2 is the single binary point and it grows with the spread of the scale products. Section 5.5 and section 6 follow. Every width number is replaced by the measurement in `python/width_probe.py` on the test sets: 25 bits on MNIST and 30 on MNIST-1D, against a built 32. The earlier 29-bit and 35-bit spans are withdrawn, because both added a bit width to a ratio of term magnitudes. |
| 0.7 | 2026-11-09 | The layer accumulator is the fixed binary point of `datapath.md`. Section 5.7 is rewritten to `width = 20 + ceil(log2(nb))` rounded up to a multiple of 8, which is 32 bits for the reference model. The guard-bit form stays as the insurance bound and is no longer the design, so sections 5.6, 6, 10 and 11 are rewritten to match. Section 5.8 is added, for the bias at the accumulator width. Section 9 states that the encoder is not designed, and removes the encoder counts that came from `rtl-plan.md`. `results-e8.md` is restored to the repository. The two naming series of section 10 are distinguished. |
