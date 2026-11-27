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
| `r6`: `r = 1/sqrt(v)` stored on a 6-bit shared exponent per block of 16, on a half-octave grid | ADR-037, L7d | the state stores **the reciprocal**, not `v`. That is what deletes the square root AND the divide from the datapath |
| `E_MAX`: a 6-bit exponent clamp per block replaces `eps` | ADR-040, `experiment_L10b.md` section 7 | `eps` floored a denominator. There is no denominator, so the same job is done by a clamp on the exponent, 24 octaves |
| the integer step at `FRAC` = 14 bits below one payload level | ADR-040 | the step lands in the payload's own units, so the re-encode is a shift and not a divide |
| the injection clip at one payload level | ADR-043 is the record. Found 2026-11-27 | the store error is carried into `m` only while it is a rounding error. Past the rail it is a saturation and it is dropped. Measured: without it one block of `W1` reached 2.4576e5 |
| `m` at 16 bits, relative to the block maximum of its own column | L7b, L7c | the reference is the block's own maximum, so the 16 bits are spent where the momentum is |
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
| a Hadamard rotation before quantisation | QuaRot, arXiv 2404.00456, and SpinQuant, arXiv 2405.16406 | `rot16` is their idea. The measurement that the forward rotation pays +0.80 on this fixture is ours |
| ECO, error compensation into the optimizer state | arXiv 2601.22101v1 | the idea is the paper's. L7a measured `ecosr` at 85.94 on the ruler |
| xorshift | Marsaglia, 2003 | `xs24` and `xs24nm` are his generator |
| the Galois LFSR and the PCG generator | the standard constructions, and O'Neill 2014 for PCG | `lfsr24` and the `pcg` control |
| the DSP-free, shift-and-add datapath | design choice, ADR-014 and the `S` format work | unusual, and not a published technique this repository has found. **It is not claimed.** The `S` format, the exact integer multiply path and the 48-bit accumulator are our engineering of a standard technique |
| a table-driven learning rate schedule | standard practice | the `c_t` table is the standard idea applied where the bias correction already lives |

## Class C, unverified, pending the named review

| Item | What would make it ours | The review that decides it |
|-|-|-|
| storing `r = 1/sqrt(v)` instead of `v`, so the square root leaves the datapath | if no published 4-bit or 8-bit optimizer stores the reciprocal on a log grid | Dettmers 2021 (the nearest prior art), then the 4-bit optimizer work, then any "log-quantized Adam" |
| `r6` on a half-octave grid, at 6 bits, one per block of 16 | if the published log-quantised optimizers use a different grid or a per-value exponent | the same review |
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
