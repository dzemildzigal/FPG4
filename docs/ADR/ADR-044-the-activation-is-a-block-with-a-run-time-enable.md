# ADR-044: the activation is a block with a run time enable

## Status

Accepted, 2026-12-04.

## Context

The engine is a general purpose block scaled GEMM engine (`docs/vision.md`). Three of the
personalities the vision names need three different answers after the bias add:

| Personality | Output element |
| :--- | :--- |
| plain GEMM, partial sum reader | the raw accumulator |
| forward pass of an MLP | `max(a*x + b, 0)` |
| backward pass | the raw accumulator again, and the activation of the forward pass as an operand |

A build time parameter would force one personality per build and would make the board prove
one of them at a time. A run time bit lets one build prove both against the same model.

## Decision

The activation is its own file, `rtl/relu.sv`, with an `en` input and no parameter that selects
the function. `out_path` instantiates one per lane **after the saturating bias add**. The enable is
`CTRL` bit 2 in the register file, address `0x04`.

Order matters and is part of the decision: saturate, then activate. A sum that overflowed is
already the largest value it can be, so ReLU keeps it. Reversing the order would let a clamp
produce a negative number that the activation then zeroes, which is the wrong answer for a
saturated positive.

## Consequences

| Effect | Consequence |
| :--- | :--- |
| One build proves both personalities | the board test runs the same 128 images twice, once with the bit clear and once set |
| The block is reusable | a second activation kind is a second file with the same two ports |
| Cost | about sixty four LUT6 and no flip flops, because the output register already existed |
| The gate must be able to fail | `tb_relu` requires vectors that change and vectors that pass through, and it rejects a deliberate wrong reference |
| Sign handling is the risk | the first vector file fed unsigned values above two to the forty seventh into a signed model and ninety six rows disagreed. The signed meaning must be taken before the model is asked |

## Alternatives rejected

| Alternative | Why not |
| :--- | :--- |
| A parameter `RELU` on `fwd_top` | one personality per build, and the board cannot compare two in one session |
| The activation inside the lane | the lane's job is the contraction. The activation belongs to the layer, and a partial sum must never be activated |
| Fold ReLU into the saturation mux | cheaper by a mux level, but it hides the activation inside a block whose name says saturation, and the vision needs the activation to be pickable |
