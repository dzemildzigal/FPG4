# Rung L10b. The optimizer update in integer arithmetic. The specification

**Why this rung exists.** Dzemo, 2026-11-26: "the optimizer update MUST NOT BE IN FP, so we have to settle that
I think as well before implementing it in RTL." ADR-039 claims that five of the six optimizer rules need no
arithmetic that the engine does not already have. That claim was never checked at bit level. This document is
the specification, and the rung measures whether the specification costs accuracy.

**Status**: the eight formats below were approved by Dzemo on 2026-11-26. **Two items are new**: section 7 (the replacement for `eps`) and section 8 (the fractional precision of the
step, where the first recommendation of 8 bits was wrong and the corrected recommendation is 14).
**Dzemo's correction of 2026-11-26 is recorded in section 10: both of those are parameters of the datapath
and not constants of the engine.** The defaults below are what this rung measures.

## 1. What is already decided and is not re-opened here

| Item | Value | Where |
|-|-|-|
| the momentum `m` | 16 bits per value, one 8-bit scale per block of 16 | L7b, `quant_state(m,16)` |
| the second moment, stored as `r = 1/sqrt(v)` | 6-bit code on a half-octave grid, one 8-bit exponent per block of 16 | L7d, the `r6` pick |
| the accumulator | 48 bits, two's complement, point at `min(y)` of the layer | ADR-014 |
| the weight store | 4-bit payload, one 8-bit block scale per 16 values | `spec.md` |
| the error compensation rule | into `m`, formula fixed | ADR-036 |

## 2. The eight formats, approved 2026-11-26

| # | Item | The decision | The reason |
|-:|-|-|-|
| 1 | width and point of the gradient `g` | **48 bits**, point carried in the descriptor, the same field that carries the accumulator's point | reuses the accumulator width, so no new format enters the engine |
| 2 | how `b1 = 0.9` is built | **`58982 / 65536`** for `b1`, **`6554 / 65536`** for `1-b1`. The two constants sum to exactly 65536 | a sum to exactly 65536 means the two taps of the filter are one filter and `m` cannot drift. The error on `b1` is 1.5 parts per million |
| 3 | how `b2 = 0.999` is built | **`65470 / 65536`** for `b2`, **`66 / 65536`** for `1-b2`. The two sum to exactly 65536 | the same reason as row 2 |
| 4 | how `lr = 1e-3` is built | **`1049 / 2^20`**, a per-step constant from the descriptor. 20 fractional bits give 0.002% error against `1e-3` | one register, written by the PS. It is one constant for a whole training run, so the width is free |
| 5 | width of the constant multiplier in the step | **16 bits by 20 bits into 36 bits, then a shift** | `m` is 16 bits and the per-block scalar carries 20 fractional bits. The product cannot overflow 36 bits |
| 6 | rounding of the step | **arithmetic shift right**, which truncates toward minus infinity | that is what a shift costs, zero extra gates. Round to nearest would need one adder per value |
| 8 | where the step is added | **in the payload's own units**, rescaled to the block scale of the weight before the re-encode | the weight is payload times block scale, so the step has no other place to land. The number of fractional bits below one payload level is section 8 |

## 3. The arithmetic, written out

The float rule, from `optim.py`:

```
m      = b1*m + (1-b1)*g
v      = b2*v + (1-b2)*g^2
m_hat  = m / (1 - b1^t)
v_hat  = v / (1 - b2^t)
p     -= lr * m_hat / (sqrt(v_hat) + eps)
```

With `eps` dropped and `r = 1/sqrt(v)` stored, the step becomes a product and a shift:

```
step = lr * m / (1 - b1^t) * sqrt(1 - b2^t) / sqrt(v)
     = m * C_t * r,     C_t = lr * sqrt(1 - b2^t) / (1 - b1^t)
```

`C_t` is one scalar per step. `r` is a stored code. So the step needs **one multiply and one shift per value**,
and no division.

The integer form, per block of 16 values of one weight matrix:

| Step | Operation | Width |
|-|-|-|
| 1 | `S_m = amax(block of m) / 32767` | one scale per block, the same form as `quant_state(m,16)` |
| 2 | `m_int = round(m / S_m)`, clipped to `[-32767, 32767]` | 16 bits signed |
| 3 | `G = S_m * C_t * r_block`, where `r_block = 2**(-E) * (1 or 1/sqrt(2))` and the `1 or 1/sqrt(2)` is the parity of the half-octave code | a per-block scalar |
| 4 | `G_q, shift`, with `G_q = round(G * 2**Q)` and `Q` chosen so that `G_q` lands in `[2**20, 2**21)` | 21 bits |
| 5 | `step_int = (m_int * G_q) >> shift` | 16 by 21 into 37 bits, then a shift |
| 6 | `target = payload_code * 2**FRAC + step_int`, in units of `S_w / 2**FRAC` | section 8 |

The parity term in step 3 costs nothing per value. The per-block scalar already carries the block exponent, so
the half-octave parity goes into the same constant, chosen by a two-entry table.

## 4. The error compensation injection, in integers

The float rule, ADR-036:

```
m += ((1 - b1^t) / lr) * (1 - 1/b1) * (sqrt(v / (1 - b2^t)) + eps) * e
```

With `sqrt(v_hat) = 2**e / sqrt(1 - b2^t)` and `eps` dropped, this is a multiply by a power of two, which is a
shift in the other direction:

```
m += e * A_t * 2**e,     A_t = ((1 - b1^t) / lr) * (1 - 1/b1) / sqrt(1 - b2^t)
```

So the injection is **one multiply by a per-step constant and one left shift per value**. The shift is by the
same exponent the step shifts down by, so the two share one decoder.

## 5. How many bits the step keeps below one payload level, and why it matters

The weight store is a payload code. One payload level is `0.5 * S_w`, because the payload magnitudes are
`{0, 0.5, 1, ...}`. An update smaller than one level does not move the stored weight. The mechanism that carries
it is the **store draw**: the payload is drawn with probability equal to the position inside the level
(ADR-035, measured at +8.74 points on the ruler).

For the draw to work, the step must be held finer than one level. **That is section 8 and it is open.**

## 6. What the rung measures

| Arm | Update arithmetic | Control |
|-|-|-|
| `flt` | the float rule | the existing L7d `r6` runs, store 86.92, deployed 85.88, 10 seeds |
| `int` | this specification | not run |

**The falsifier, written before the run**: `int` minus `flt` on store accuracy must not fire, that is, the mean
must not be more than two standard errors below the control. If it fires, the format is wrong and the wrong row
is named by the counters.

**The counters the run must report**, because a silent clamp is a lie:

| Counter | What it counts |
|-|-|
| clamp hits | values where the exponent clamp of section 7 was reached |
| zero steps | values whose integer step came out at zero |
| `m` clipped | values where `m_int` hit `[-32767, 32767]` |
| step overflow | values where the 37-bit product could not be shifted into range |

## 7. The replacement for `eps`, and it is a new decision

`eps = 1e-8` exists for one reason. It is a floor on the denominator, so it is a **ceiling on the step** when
`v` is zero. Without it, `1/sqrt(v)` is infinite for a value that has never seen a gradient.

The float runs survived only because `eps` was there. Dropping it needs a replacement, and the replacement is:

**An exponent clamp `E_MAX`, one constant in the descriptor. Every block exponent is clamped to it, so no r code
can ask for a step above the declared ceiling. A clamp raises the counter of section 6.**

Why it is the same guard and not a new idea: `eps` is a floor on `sqrt(v)`. A floor on `sqrt(v)` is a ceiling on
`1/sqrt(v)`, and `1/sqrt(v)` is a power of two in this format. **So `eps` has always been an exponent clamp
written in float.** Section 7 writes it as what it is: `E_MAX`, about 6 bits, one comparator per block. Cost:
about 6 LUT6 per block, which is 1.5 LUT6 per value.

### One fact that makes the clamp cheap to defend

A value whose `v` is exactly zero also has `m` exactly zero, because both are sums of the same gradient history
and both start at zero. In that case the step is zero whatever the exponent is, and the clamp is never reached.
**The clamp is reached only by a value with a non-zero `m` and a zero `v`**, which needs the injection of
section 4 to have put something into `m`. That is a measured population: the L7b probe found the dead MNIST
border, 108 of 784 rows of `W1`, at 14.4% of the entries with no error at all.

So the clamp is not dead logic. It is reached, and the run must count how often.

**This is a new width and Dzemo must approve it**: `E_MAX`, 6 bits, stored in the descriptor next to the
accumulator point.

## 8. How many fractional bits the step keeps below one payload level, and it is a new decision

The options and their cost, per value of the update path. This is a register width, not a stored width.

The arithmetic that decides it. One payload level is `unit = 0.5 * S_w`, because the payload magnitudes are
0, 0.5, 1, ... The measured anchor is `docs/engine.md` section 6: **the median optimizer update is 1.431e-3 of
the weight value.** A weight sits somewhere between one `unit` and twelve `unit` from zero, because the block
maximum is 6 payload codes. So the median step, in payload levels, is 1.4e-3 to 1.7e-2.

| Where the weight sits in its block | `abs(w)/unit` | step, in payload levels | last bits at `FRAC=8` | at `FRAC=12` | at `FRAC=14` |
|-|-:|-:|-:|-:|-:|
| a small weight | 1 | 0.00143 | **0.37** | 5.86 | 23.45 |
| the median | 3 | 0.00429 | **1.10** | 17.58 | 70.34 |
| the block maximum | 12 | 0.01717 | 4.40 | 70.34 | 281.35 |

The last three columns are the median step counted in units of the least significant bit of the update path.
**A value below one means the step truncates to zero and the update is lost before the store draw can carry
it.** A value of 1 or 2 means the step has one bit of resolution, which is 50% error on the update.

| `FRAC` | Resolution below one payload level | Small weight | Median | Cost per value |
|-:|-|-|-|-|
| 8 | 1/256 | **0.37, lost** | 1.10, one bit | 8 bits |
| 12 | 1/4096 | 5.86, two and a half bits | 17.58, four bits | 12 bits |
| **14** | **1/16384** | **23.45, four and a half bits** | **70.34, six bits** | **14 bits** |

**Recommendation: `FRAC = 14`, and the first recommendation in this document was 8. That was wrong and the
worked example above is what showed it.** At 8 the median step is one bit wide and a small weight's step is
lost. At 14 the median step is six bits wide, which is enough for the store draw to see the position inside the
level. The cost is 14 extra bits in the update path, and **zero bits in the store**, because the working value
is never written back.

**This is a new width and Dzemo must approve it.**

## 9. What this rung does not cover

| Item | Why it is out |
|-|-|
| SGD, Lion, Adafactor, Muon | only Adam is measured here. ADR-039 says the other five need no arithmetic the engine lacks, and each one is a later rung |
| the `b1` and `b2` constants as parameters | fixed at the approved values. A different `b1` is a different Adam and a different measurement |
| the state memory traffic | this rung measures accuracy, not bandwidth. The streaming bridge of `rtl-plan.md` section 10 is an E9 item |

## 10. Where every number lives, after Dzemo's correction of 2026-11-26

His words: "this is a decision to be made per network architecture, and looks like it is the same decision as
is E6M2 vs E5M3, i.e. operator dependent, like the optimizer itself."

**He is right, and this document first got it wrong.** It presented `FRAC` and `E_MAX` as decisions for the
engine. **His second correction of the same day is the sharper one**: they are not per-layer descriptor fields
either. They belong to the datapath package of ADR-040, in the same class as E6M2 against E5M3, and a network
that needs different ones gets a different package.

| Item | Per what | Where it lives | Shared by which rules |
|-|-|-|-|
| width and point of `g` | **per layer** | descriptor, the same field that carries the accumulator point | all six |
| the `b1` tap | **per rule** | the rule field, with a constant table per rule | Adam, Lion, SGD with momentum |
| the `b2` tap | **per rule** | the rule field | Adam, Adafactor |
| `lr` | **per run** | a PS register | all six |
| the multiplier, 16 by 20 into 36 | **per build** | an RTL parameter | all six, except that Lion needs no multiply by a second moment |
| rounding of the step | **per build** | an RTL parameter, a mux to select round to nearest | all six |
| where the step lands, in payload units | **per build**, fixed by the store format | not a parameter, the store has no other place | all six |
| **`FRAC`, the bits below one payload level** | **per architecture**, a package field (ADR-040) | chosen when the bitstream is built, the same class as E6M2 against E5M3 | all six |
| **`E_MAX`, the exponent clamp** | **per architecture**, a package field (ADR-040) | the same class as E6M2 against E5M3. **Not a descriptor field and not per layer** | Adam and Adafactor. The other four keep no second moment, so the field is unused for them |

### What that means for the claim this rung makes

The rung does **not** claim that 14 and 24 are the numbers for every network. It claims one thing:

**The integer form reproduces the float form on this fixture at `FRAC = 14` and `E_MAX = 24`.** The two values
are the **defaults of a parameter**, shipped with the package that also carries the scale format, and every
future architecture measures them again the way it measures E6M2 against E5M3.

### It is Adam that is measured here

The eight formats of section 2 are Adam's arithmetic. The other five rules reuse the same machinery:

| Rule | What it needs from this document | What it does not need |
|-|-|-|
| Adam | all of sections 2 to 8 | nothing |
| Adafactor | the step and the injection, with a row and a column second moment instead of a per-value one | `FRAC` on the second moment |
| SGD with momentum | the `b1` tap, the step, no second moment | `E_MAX`, `b2`, the injection |
| Lion | the two taps, the sign of `m`, no second moment | `E_MAX`, `b2`, the step's multiply by `1/sqrt(v)` |
| SGD | `lr` and an add | everything else |
| Muon | the `b1` tap, plus the Newton-Schulz passes on the GEMM array | `E_MAX`, `b2` |

**No rule needs arithmetic that this document does not contain.** That is the ADR-039 claim, and this is the
first time it has been checked at bit level for one of the six.

## 10. The injection bound, ten seeds, measured 2026-11-29

The bound is `bound = INJ_BOUND * unit` in `int_inject`, with `unit` half of the store's decoded block scale.
The specification fixes it at **2 payload levels**, which is plus or minus one block scale. The measurement
says that bound clips real store errors, so the same ten seeds ran again at **64 payload levels**.

All ten seeds, MNIST-1D, width 64, ten epochs, the deployed quantized model at its **last** epoch, which is the
metric every L10b table uses:

| bound | mean | sd | delta | se | seeds improved |
|-|-:|-:|-:|-:|-|
| 2 payload levels (specification) | **83.73** | 1.06 | | | |
| **64 payload levels** | **85.04** | 0.54 | **+1.32** | 0.27 | **10 of 10** |

Per seed, bound 2 then bound 64: 42 **82.93 to 85.26**, 123 **84.99 to 85.21**, 4242 **83.82 to 85.07**,
456 **83.08 to 84.54**, 789 **83.11 to 84.19**, 1010 **84.36 to 86.33**, 2020 **84.43 to 85.70**,
3030 **84.89 to 85.54**, 4040 **84.54 to 85.28**, 424242 **83.90 to 84.70**.

The smallest gain is seed 123 at +0.22 and the largest is seed 1010 at +1.97. **No seed loses.** The clip
counter at bound 64 reads **0.0000%**, so at that bound the injection does not clip at all.

**This is a measurement and not a decision.** The bound is a specification section 5.10 amendment and Dzemo
signs it. The evidence: a two-level bound cuts 3.86% of injection errors and costs 1.32 points, and the store
error it is cutting reaches 32 block scales, not one.

---

## ERRATUM, 2026-11-30: the arithmetic of this rung

**The rule of this rung was integer and the arithmetic around it was float32.** `python/l3.py` selects an
integer update rule through `ARMS["int"]`, and that switch reaches `intupd.py` only. The forward pass, the
backward pass, the block scales, the accumulator and the optimizer state of this rung are all float32 arrays.
So the label "integer" on this rung names the rule and not the datapath, and a reader may take the rung as
evidence that a float free datapath works, which it is not. The float free evidence is
`python/fixp_train.py --rung full` and nothing else: it trains MNIST-1D from scratch to 87.58 percent on three
seeds with zero float tokens in forty four audited datapath functions.

**What this erratum does not change.** The comparison of this rung still holds, because every arm of it ran the
same float32 datapath and differed only in the rule. The conclusion about the rule stands. The conclusion about
the datapath does not, and this document never claimed one.
