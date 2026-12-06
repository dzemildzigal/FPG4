# rtl/datapath: the contraction itself

This folder holds the arithmetic that turns a block of A and a block of B into one contribution to one output
element. It is the part of the engine that does the work: everything else in `rtl/` exists to feed it or to read
what it produced.

A **contraction** is this: to compute one output element you multiply a row of A by a column of B and add the
results. The engine walks that product 16 values at a time, because 16 is the block of the format.

## The files

| File | Module | Role |
|-|-|-|
| `lane.sv` | `lane` | **the lane.** One output element of a GEMM, six stages, one block per clock. Takes a block of A, a block of B and their two scale codes, and adds that block's contribution into a 48 bit accumulator |
| `lane_array.sv` | `lane_array` | several lanes side by side, each with its own slice of the output columns. Four today, any number by parameter |
| `term_mul.sv` | `csd_mul`, `term_mul` | turns one block sum into one term. Two chained multiplies by the two scale significands, in the canonical signed digit form: one adder per stage for UE6M2, two for UE5M3 |
| `align_shift.sv` | `align_shift` | moves one term from its own exponent to the one binary point of the layer, with saturation and an overflow flag |
| `acc48.sv` | `acc48` | adds one aligned term into a 48 bit register every clock |
| `acc_store.sv` | `acc_store` | where the finished accumulators of a layer wait, in four banks |
| `block_sum_tree.sv` | `block_sum_tree` | the sum of the sixteen complemented magnitudes that `payload_carry16` produced, in two stages |
| `block_sum16.sv` | `block_sum16` | the straightforward one stage form of that sum. **The lane no longer imports it.** Kept as the measurement it was measured for |
| `acc48_dsp.sv` | `acc48_dsp` | the DSP48E1 form of the accumulator. **Status: unverified and not built.** The datapath must hold zero DSP slices, so this file exists only as the measurement that says the LUT form is cheaper than it looks |

## The six stages of one lane, in order

| Stage | Block | What it does |
|-|-|-|
| 0 | `payload_carry16` | sixteen payload products as magnitudes, plus the count of the negative ones |
| R1 | `block_sum_tree` | the sixteen magnitudes summed, in two clocks |
| R2 | `term_mul` | the block sum multiplied by both scale significands |
| R3 | `align_shift` | the term moved onto the layer's binary point |
| R4 | `acc48` | the term added into the 48 bit accumulator |
| R5 | the output register | the accumulator handed out with its flags |

The latency is **six clocks** and the throughput is **one block per clock**. A 49 block reduction of layer one
takes 49 clocks of input and the answer is ready six clocks after the last block.

## Where this folder sits in the engine

    DDR -> stream/ -> memory/ -> engine/forward_seq -> datapath/lane_array
        -> encoder/ -> back into memory/ -> next layer -> stream/out_stream -> DDR

`engine/forward_seq` gives this folder one block per clock and an address. This folder gives back one
accumulator per output element. `encoder/` then turns those accumulators into the FP4 block the next layer
reads. This folder never sees a payload code leave the engine: its output is an integer, and quantising it is
somebody else's job.

## Why the lane count does not change this folder

`lane` knows nothing about its neighbours. It is handed a block of A, a block of B, two scale codes and a point,
and it computes. `lane_array` is the only file here that knows there is more than one, and it is a `generate`
loop over `LANES`.

Lanes divide the **output columns**, not the reduction axis. Each lane walks the whole K axis alone. There is no
merge adder anywhere, because there is nothing to merge: two lanes compute two different output elements.

**The lane count is a resource decision, not an architecture decision.** One lane is a working GEMM engine at
one output element per accumulator. Sixty four lanes is the same engine with sixty four times the throughput and
sixty four times the area.

## The three modes

| Mode | What this folder does | What it does not do |
|-|-|-|
| Inference | contracts A against W for each layer, and every answer goes to `encoder/` | nothing else |
| Foundation training | **the same contraction, run twice per layer with different operands.** The backward pass computes dW = Aᵀ dZ and dA = dZ Wᵀ, and both are GEMMs of exactly this shape | it cannot compute a gradient of an activation function, a loss or an optimizer step. Those are `backward_tile`, `softmax_q16` and `adam_step`, and **none of the four training blocks exists in SystemVerilog** |
| Continual learning | the same contraction against an updated store | it cannot update the store. That is `store_update`, **not built** |

The important sentence for training is the first one in that table. **A transposed GEMM is still a GEMM.** The
lane does not need to know whether the block of A it is multiplying came from an activation tile or from a
gradient tile, because both arrive as blocks of payloads with a scale. That is why the training datapath is
four blocks and not a second engine.

## Rules this folder carries

**The point is a port, not a parameter (ADR-040).** The layer's binary point has to change at run time, so it is
a port and it costs one subtraction that replaces a constant. A generic cannot change while the engine runs.

**A cut and its exponent move together.** Whenever a value is narrowed, the exponent that describes it narrows
with it, or the number changes meaning.

**Only one rounding act exists in the whole engine, and it is in `number/`.** This folder adds exact integers.
Nothing here rounds, so nothing here can drift.

**The NaN rule is a sticky flag, not a data value.** A fixed point register cannot hold a NaN, so a NaN block
adds nothing and the flag says why. One gate on the clock enable instead of forty eight gates on the data.
