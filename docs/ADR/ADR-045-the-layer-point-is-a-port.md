# ADR-045: the layer point is a port, not a parameter

## Status

Accepted, 2026-12-04.

## Context

`scale_snap` and `payload_quant` took the layer point `P` as an elaboration parameter. That was fine for the
Python ladder, where one experiment ran at one point, and the vectors were made at that point. The engine holds its
point in a register at `0x20` and hands it to the lanes at run time, so a constant inside the encoder would let the
encoder and the multiplier describe different points in the same run. That is not a corner case. It is two numbers
in one datapath with no owner.

## Decision

`p_exp` is an input port on `scale_snap` and `payload_quant`. The parameter is gone, not kept beside the port, so
there is exactly one source for the value.

Their benches drive the port from the same constant the vectors were made at, and the vector files now carry the
point on every line, so a bench can sweep points without a rebuild.

## Consequences

| Effect | Consequence |
| :--- | :--- |
| One source for the point | the encoder and the lanes cannot disagree |
| The bench can sweep points | it does, four per format, and the sweep found a real fault on the first run |
| The fault the single point hid | a block of zeros returned a code that moved with the point instead of code zero. At the one point the vectors used, both answers were zero and the fault was invisible. `layer_point` skips blocks whose code is zero, so a dead block with a live code drags the whole layer's point with it |
| Cost | the exponent adder now has a port in its path instead of a constant. Measured on `enc_block` out of context: 3.2 ns of logic, and the rest of the report is unplaced routing |
