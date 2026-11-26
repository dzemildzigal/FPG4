# ADR-041. The memory streams from DDR, and BRAM is a cache for one tile

**Issue**: `docs/engine.md` section 1 says the fabric owns the weights, and ADR-035 rejected a float copy of
them. ADR-038 then found that Adam's state is 29.8% of the part for the 784-64-64-10 fixture, and every larger
network breaks the budget. `docs/rtl-plan.md` section 6 first treated BRAM as the container of the whole
model, which caps the engine at about 158,000 weights.

**Decision**: the engine **streams from DDR into BRAM**. BRAM holds one tile of the operands and one tile of
the optimizer state. DDR holds the FP4 store of the whole model and the whole optimizer state. A new block,
the bridge, moves tiles.

**Status**: Decided 2026-11-26 by Dzemo. His words: "do not worry about BRAM, we can also introduce streaming
from RAM into BRAM so it will need a bridge that does that there. same goes for ADAM state, everything."

**Group**: storage, memory.

**Assumptions**: the AXI master port of the Zynq can sustain the tile traffic. The PYNQ-Z2 DDR3 is 16 bits at
1050 Mbps, about 2.1 GB/s peak, and one tile of 16 values at 4.5 bits is 9 bytes.

**Constraints**: the lanes must not stall every tile, so the bridge prefetches the next tile while the lanes
work on this one. A tile that is entirely zero is skipped and never fetched.

**Positions**:
1. BRAM holds the whole model and the whole state. Rejected: capacity caps the model at about 158,000 weights,
   and the 25% state line of ADR-038 becomes unreachable for any larger network.
2. Stream every operand from DDR on demand, with no BRAM tile. Rejected: the lanes would stall on DDR latency
   for every block of 16.
3. A BRAM tile with a prefetching bridge. The bridge is a memory-mapped master plus a small controller.

**Argument**: the ruled-out form is the one that made the model size the limit of the engine. The fixture is
54,912 weights, which fits. The next network does not. A tile and a prefetch cost latency hiding and no
bandwidth per MAC beyond what the tile needs.

**Implications**:
- **The rule of `engine.md` section 1 changes wording and not substance.** What the fabric owns is the FP4
  store. What DDR holds is the same bytes, one copy, not a second copy. **This is not the rejected master copy
  of ADR-035**, which was a float32 value the store could not represent.
- The descriptor gains two fields: a resident-or-streamed flag, and a prefetch depth.
- `docs/rtl-plan.md` step 5 builds the fixture fully resident, and step 6 adds the bridge. That is Dzemo's
  instruction: "we only do the first MLP build for a PoC".
- **The bridge has no area estimate anywhere in the project.** It is a new rung E9 item.
- The 25% state line of ADR-038 becomes a bandwidth line as well as a memory line, because the state is now
  fetched instead of held. It is re-read in a later rung and not here.

**Related decisions**: ADR-002, ADR-035, ADR-038, ADR-039, ADR-042.

**Related requirements**: a model larger than the BRAM of the part must train without a second copy of the
weights.

**Related artifacts**: `docs/rtl-plan.md` section 10, `docs/engine.md` section 1, `docs/engine.md` section 7
(the DMA engine is no longer out of scope).

**Related principles**: change the feeder before you change the array.

**Notes**: the zero-block skip becomes cheaper as well as more valuable, because a skipped tile costs neither
power nor bandwidth.
