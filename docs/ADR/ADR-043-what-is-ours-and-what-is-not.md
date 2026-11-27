# ADR-043. What is ours, what is not ours, and what is not yet verified

**Issue**: the project now carries a datapath that is described in its own words, and several of its pieces look
new. Dzemo's instruction, 2026-11-27: *"document what is new what is not and what is still not verified as new,
pending review of literature."* Without a record, a later reader can mistake an inherited idea for an invention,
or an invention for an inherited one. Both errors are expensive: the first invites a paper rejection, the second
throws away the contribution.

**Decision**: every mechanism the engine carries is placed in one of three classes, and **no document in this
repository claims novelty for any item in class C until the review named in that row is done.**

| Class | Meaning |
|-|-|
| **A** | ours. Written here first, as far as this repository knows |
| **B** | not ours. Came from a paper, a standard or a well known algorithm, and the citation is in the row |
| **C** | **unverified.** It may be ours, and the review named in the row decides. No claim is made |

## Class A, ours

| Mechanism | Where it was decided | What makes it ours |
|-|-|-|
| `E_MAX`: a 6-bit exponent clamp per block replaces `eps` | ADR-040, `experiment_L10b.md` section 7 | `eps` floored a denominator. There is no denominator, so the same job is done by a clamp on the exponent, 24 octaves |
| the integer step at `FRAC` = 14 bits below one payload level | ADR-040 | the step lands in the payload's own units, so the re-encode is a shift and not a divide |
| the injection clip at one payload level | ADR-043 is the record. Found 2026-11-27 | the store error is carried into `m` only while it is a rounding error. Past the rail it is a saturation and it is dropped. Measured: without it one block of `W1` reached 2.4576e5 |
| `c_t` as a log-indexed table of 1,280 entries | this ADR, `rtl-plan.md` section 13 | the table stores the bias correction of step `t`. The index is the top bit of `t` plus six bits below it, so 31,250 steps fit in 2.5 KiB |
| the integer form of the ECO injection, `m += e * A_t * 2**-e` | ADR-036, `intupd.py` | the float idea is class B. The integer form, and the observation that one decoder serves the step and the injection, are ours |
| `xs24nm`, a xorshift64 with no multiply as the store's draw source | L10a, 2026-11-27 | the generator is class B. **Removing the multiply and measuring that the draw stays flat** is ours, and it is worth 2,000 to 4,000 LUT6 |

## Class B, not ours

| Mechanism | Citation | Note |
|-|-|-|
| Adam, `b1`, `b2`, the bias correction | Kingma and Ba, 2014 | the rule the engine implements |
| AdamW, Lion, Adafactor, Muon, SGD, SGDM | the six rules of ADR-039 | all six are the papers' rules |
| block-wise quantised optimizer state | Dettmers and others, "8-bit Optimizers via Block-wise Quantization", 2021 | **the nearest prior art to the whole state format.** See the review in class C |
| a shared exponent per block of values | OCP MX v1.1.0, and the IEEE micro scaling work | the block format itself. UE6M2 and UE5M3 are format packages, not our format |
| the E2M1 code grid `{0, 0.5, 1, 1.5, 2, 3, 4, 6}` | OCP MX, NVFP4 | fixed by the format, forever |
| stochastic rounding | the standard result, and the L4 measurement here | we measured it, we did not invent it |
| **rounding the second moment in the preconditioner space, which is the `r = 1/sqrt(v)` coordinate, with a codebook that keeps exact zero** | **arXiv 2610.12444, "Rounding in Preconditioner Space", 2026-10-08**. ZIP-SR "retains zero in the second-moment codebook and computes stochastic-rounding probabilities in preconditioner space" | **this is the mechanism of `r6`.** Found on review, 2026-11-27 |
| **a logarithmic grid for the second moment, with a reserved exact zero and a block-local range** | **arXiv 2608.22322, "Beyond Dense Adam States: Adaptive Log-Space Quantization", 2026-09-01**. It "reserves code zero exactly and places positive reconstruction levels uniformly in log space over a block-local observed interval" | the log grid and the zero code of `r6`. Found on review, 2026-11-27 |
| **a linear first moment and a logarithmic second moment** | **arXiv 2604.06836, STQuant, 2026-04-08**. It "applies linear mapping to the first moment, while using logarithmic quantization for the second moment" | the split of `m` linear and `v` logarithmic. Found on review, 2026-11-27 |
| 4-bit optimizer state | arXiv 2309.01507, "Memory Efficient Optimizers with 4-bit States", 2023 | the 4-bit arm of L7b is not new ground |
| block-wise state with a per-block maximum | arXiv 2110.02861, Dettmers and others, 2021 | the reference of `m` to its own block maximum is their block-wise rule |
| a Hadamard rotation before quantisation | QuaRot, arXiv 2404.00456, and SpinQuant, arXiv 2405.16406 | `rot16` is their idea. The measurement that the forward rotation pays +0.80 on this fixture is ours |
| ECO, error compensation into the optimizer state | arXiv 2601.22101v1 | the idea is the paper's. L7a measured `ecosr` at 85.94 on the ruler |
| xorshift | Marsaglia, 2003 | `xs24` and `xs24nm` are his generator |
| the Galois LFSR and the PCG generator | the standard constructions, and O'Neill 2014 for PCG | `lfsr24` and the `pcg` control |
| the DSP-free, shift-and-add datapath | design choice, ADR-014 and the `S` format work | unusual, and not a published technique this repository has found. **It is not claimed.** The `S` format, the exact integer multiply path and the 48-bit accumulator are our engineering of a standard technique |
| a table-driven learning rate schedule | standard practice | the `c_t` table is the standard idea applied where the bias correction already lives |

## Class C, unverified, pending the named review

| Item | What would make it ours | The review that decides it |
|-|-|-|
| `E_MAX` as the replacement for `eps` in a divide-free optimizer | if no published work states the exponent clamp rule | the same review, plus the AdaFactor paper's own treatment of `eps` |
| the injection clip at one payload level | **the ECO paper may already state that the saturated case must be excluded.** If it does, this is class B and the measurement stands | arXiv 2601.22101v1, read in full for the saturation case |
| the integer form of the step: `16 by 20 into 36`, then an arithmetic shift | if no published FP4 training engine states the widths | the NVFP4 pretraining paper, arXiv 2509.25149v2, and the FP4 design-space paper, arXiv 2509.17791 |

## The rule this ADR sets

1. **No novelty claim in any document of this repository for a class C item.** Not in `spec.md`, not in a report,
   not in a commit message.
2. A class C item becomes class A only when the named review finds no earlier statement, and the ADR is amended
   with the date and the papers read.
3. A class C item becomes class B the moment an earlier statement is found. The row moves, the measurement
   stays, and the claim goes.
4. The reviews are cheap. Five papers, and four of them are already quoted in `docs/` for other reasons.

**Status**: Accepted. The class A and class B rows are settled. The class C rows are open by construction.

# The review of 2026-11-27, and what it found

Dzemo asked for the review on the same day the three classes were written. Five papers were read, and **the
review moved two class A items to class B and closed two class C rows.** The result is smaller than the first
version of this record, and that is the point of the record.

| What was thought to be ours | What the review found | New class |
|-|-|-|
| `r6` stores `r = 1/sqrt(v)` instead of `v` | **arXiv 2610.12444** rounds in the preconditioner space and keeps zero in the second-moment codebook. That is the same coordinate, for the same reason | **B** |
| `r6` uses a logarithmic grid with a reserved zero code | **arXiv 2608.22322** places reconstruction levels uniformly in log space over a block-local interval, with code zero reserved for exact zero | **B** |
| `m` is linear and `v` is logarithmic | **arXiv 2604.06836**, STQuant, states exactly that split | **B** |
| `m` is referenced to its own block maximum | **arXiv 2110.02861**, Dettmers and others, is block-wise with a per-block maximum | **B** |

## What is still ours after the review

| Item | Why it survives |
|-|-|
| **the arithmetic consequence**: the reciprocal on a log grid means the square root and the divide leave the datapath, and the step becomes a shift | the papers compress for memory. None of the four was built to delete a divider from an FPGA datapath, and the review found no statement of that consequence |
| **`E_MAX` in place of `eps`** | no paper read states an exponent clamp as the replacement for a floored denominator. **Class C stays** |
| **the injection clip at one payload level** | the ECO paper is the source of the injection. Whether it excludes the saturated case is **not yet read**. Class C stays |
| the integer step at `FRAC` 14 below one payload level, and the widths 16 by 20 into 36 | no published FP4 engine states those widths. **Class C stays** |
| the `c_t` table, 1,280 entries, log indexed, 0.52 percent worst error | table-driven schedules are standard. The table as the home of the bias correction, in a datapath with no square root, is ours as engineering |
| `xs24nm` without the multiply | xorshift is Marsaglia's. Removing the multiply and measuring that the draw stays flat is ours |
| the integer form of the injection, where one decoder serves the step and the injection | our engineering of a published idea |

## The sentence this ADR now supports

**The state format is prior art in its ideas. The contribution of this project is the arithmetic around it:
an optimizer whose every operation is an add, a shift, a comparator or one small fixed-point multiply, on
the block format of the weights, with the measurements to show it costs 0.5 points of accuracy on the
sensitive fixture and not more.**

Any document that claims the state format as new is wrong and must be corrected. The measurements stay. The
claim goes.
