# ADR-042. The PS sets the architecture and leaves. Softmax runs there first.

**Issue**: the engine needs a descriptor list that says what to compute, the host has to deliver the weights,
and the softmax and cross entropy are outside the GEMM. The project had no record of what the processing system
does and what it does not do, so every later design argument could assume either.

**Decision**: the processing system has one job. It writes the descriptor list and the package fields, starts
the engine, and then it is out of the loop. It does not sit in the inner loop and it does not touch the weights
once training starts. **Softmax and cross entropy run on the PS for the first build and move to the fabric as
soon as the first board run is signed off.**

**Status**: Decided 2026-11-26 by Dzemo. His words on the PS: "I would like to keep to a minimum, just a
friendly way to set the arch and then leave the PS out of it for good." On softmax: "PS first and we will force
it to fabric AS SOON AS POSSIBLE."

**Group**: scope, control.

**Assumptions**: the descriptor list is small. A 784-64-64-10 training step needs one descriptor per GEMM, that
is 12 for the forward and the three backward GEMMs of each of the three layers.

**Constraints**: nothing in the inner loop may depend on the PS. A softmax on the PS for every sample of every
step would put an ARM round trip in the middle of a training step, so it runs **once per batch row group**, and
the fabric holds the logits until the PS returns.

**Positions**:
1. The PS drives every operation. Rejected: the inner loop becomes an ARM round trip.
2. The PS writes a descriptor list and leaves. The sequencer in the fabric walks it.
3. Softmax and cross entropy in the fabric from the first build. Rejected for now: it needs exp and a divide,
   and neither exists in the engine yet.

**Argument**: every learned operation in this project except softmax is a GEMM plus an elementwise step, and
the elementwise step is in the fabric. Softmax is 10 values per sample on the fixture, and the PS is idle
otherwise, so it is the first place to run it. The condition to move it is a signed-off board run, because that
is the first moment the cost of a fabric divide (or a table driven `exp`) can be measured against a real
workload.

**Implications**:
- The PS interface is AXI-Lite for registers and AXI master for the stream. No other traffic.
- The run header names the package (ADR-040), the optimizer rule (ADR-039) and the descriptor count. That is
  everything a reader needs to reproduce a result.
- `docs/engine.md` section 7 lists softmax as out of scope. **That stays true for the first build and it changes
  after it.** The document is not amended now, because the fabric unit does not exist.
- The descriptor list **is** the architecture. A CNN, an RNN and a transformer are different lists of the same
  descriptor, which is what makes the engine general (ADR-001).

**Related decisions**: ADR-001, ADR-039, ADR-040, ADR-041.

**Related requirements**: the host sets up a network and the fabric runs it without host involvement in the
inner loop.

**Related artifacts**: `docs/rtl-plan.md` section 5 (step 5 and step 8), `docs/rtl-plan.md` section 7,
`docs/engine.md` section 7.

**Related principles**: a control path that crosses the boundary once per step is free. One that crosses once
per sample is a bottleneck.

**Notes**: the condition to move softmax to the fabric is one sentence in a later ADR: the first board run is
signed off, and the fabric has an `exp` that costs less than the ARM round trip it replaces.
