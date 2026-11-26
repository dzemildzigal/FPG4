# ADR-040. The datapath format is a package, and it is chosen per architecture

**Issue**: the engine now carries format choices that are not universal: the block scale format, the number of
fractional bits the optimizer step keeps, and the exponent clamp that replaced `eps`. The project had no record
of where such a number lives. `docs/spec.md` fixes the block size and the payload, and nothing else. Every
other number was either a constant someone typed or an open question.

**Decision**: every format choice that changes with the network is a **field of one package**, and the package
is chosen per architecture. The package is a compile-time selectable file, exactly like a library. It holds:

| Field | Values today | Why it can move |
|-|-|-|
| block scale format | **UE6M2**, **UE5M3** | the two formats have different dynamic range and different cost. Measured, not separated at width 64 |
| payload | E2M1, fixed | the grid `{0, 0.5, 1, 1.5, 2, 3, 4, 6}` is a property of the format and never moves |
| `FRAC`, the fractional bits the update path keeps below one payload level | **14** | the typical update size differs per architecture. A network with a large update needs fewer bits than one with a small update |
| `E_MAX`, the exponent clamp on `r = 1/sqrt(v)` | **24 octaves** | the width of the second moment differs per architecture. It is the ceiling that replaces Adam's `eps` |
| the fixed-point form of `b1`, `b2`, `lr` | `58982/65536`, `65470/65536`, `1049/2^20` | a rule with different decay constants needs different constants, and a different architecture may need a different `lr` width |
| rounding of the update step | arithmetic shift, truncating | round to nearest is one adder per value, and a network that needs it can have it |
| the multiplier width, 16 by 20 into 36 | fixed by the state widths | it follows from `m` at 16 bits and the scalar at 20 fractional bits |
| which optimizer rules are built | all six, ADR-039 | a build with one rule is smaller, and a build with six is general |

**Status**: Decided 2026-11-26 by Dzemo. His words: "this is a decision like E6M2 vs E5M3 for this E_MAX and its
associated values."

**Group**: format, datapath.

**Assumptions**: a network's format needs come from its weight and gradient statistics, which are measurable
before a bitstream is built. So a package can be chosen per architecture and a new architecture is a new
package, not a new engine.

**Constraints**: no format number may be typed into the RTL as a literal. Each one is a package field with a
default. The accumulator width is already a parameter (ADR-014) and the block size is the one true constant.

**Positions**:
1. Fix every number once and ship one engine. Smallest effort, and it forces every architecture onto the
   dense-MLP answer.
2. A package per format family, chosen at build time. Larger effort, and every architecture can be served.
3. Put every number in a run-time descriptor. Rejected: a width that changes at run time is a new bitstream,
   because the fabric cannot grow.

**Argument**: L9 already decided the optimizer rule per architecture (ADR-039), and the same argument holds for
every field of this table. L7c and L7d measured what one `r` format costs and buys. That is a measurement per
format, and a measurement per format means a choice per format. Fixing `FRAC` and `E_MAX` in the engine would
force a future network with smaller updates onto the dense-MLP answer, which is the fault ADR-001 forbids.

**Implications**:
- `docs/experiment_L10b.md` section 10 records the defaults that rung measures, 14 and 24. **They are defaults,
  not the answer.**
- A descriptor does not carry `FRAC` or `E_MAX`. It carries the per-layer and per-GEMM fields: the sizes, the
  block shape, the rounding rules, the accumulator point.
- The package is part of the run header, so a result always names the format that produced it.
- The first package file is `python/intupd.py` plus the scale table, and it is the shape the RTL package takes.

**Related decisions**: ADR-002, ADR-014, ADR-037, ADR-038, ADR-039.

**Related requirements**: a general engine (ADR-001), with the smallest area for the accuracy it delivers.

**Related artifacts**: `docs/experiment_L10b.md`, `python/intupd.py`, `docs/rtl-plan.md` section 9.

**Related principles**: a decision that comes from a measurement is a decision per case, and a number without a
package is a number someone typed.

**Notes**: the block size 16 is not in the package. It is the format. Everything else that was called "a format
decision" belongs here.
