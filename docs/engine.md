# The engine

FPG4 is a general FP4 engine for inference and training. It accepts ordinary tensors from the host or DDR, converts them to block-scaled FP4, and runs all learned operations as GEMMs plus elementwise steps.

## Model fixture

The repository uses a small 784-16-16-10 multilayer perceptron as a test fixture. It is small so that simulations and board tests finish quickly. No RTL block may depend on those sizes. The only fixed number is the block size, 16.

| Quantity | In the fixture | Rule |
|-|-:|-|
| block size | 16 | fixed format constant |
| reduction length `K` | 784, 16 | free input |
| number of output columns `k` | 16, 10 | build parameter or descriptor value |
| batch | up to 10,000 | free input |
| accumulator width | 48 bits | engine parameter |

## Design rules

- **Architecture-agnostic RTL.** A dense layer, convolution, recurrent step, and attention block all use the same lane and memory blocks. Only the sequencer and elementwise blocks change.
- **Zero DSP blocks.** All arithmetic uses LUTs and flip-flops.
- **Exact integer arithmetic.** The block sum and layer accumulator are exact integers. Rounding happens only when the encoder quantises an answer back to FP4.
- **Small blocks with benches.** Each arithmetic block has its own vector bench against the Python model.
- **Measure four things.** For every pipeline step, track area (LUT and flip-flops), clocks per block, switching power, and critical path.

## One block-scaled MAC

One lane multiplies two blocks of 16 payload values. Each payload is a small signed integer. One block pair contributes:

- 16 payload products, exact;
- one 13-bit block sum `S`;
- one scale product `P` from the two 8-bit scales;
- one aligned term `S * P` added into the 48-bit accumulator.

The lane takes one block pair per clock. The pipeline is six clocks deep. `datapath.md` gives the stages and widths.

## Inference and training

Inference runs a layer as one GEMM: weights and activations come from memory, lanes accumulate, the read-out adds bias and activation, and the encoder writes the next layer's input.

Training runs the same GEMM hardware with different operands and layouts:

1. Forward pass through every layer.
2. Softmax and cross entropy on the last layer.
3. For every layer, compute `dW`, `db`, and `dA`.
4. Run the optimizer step on every tensor.

The transpose needed by `dW` and `dA` lives in the tile store and encoder layout. The lane always reads 16 values along its own reduction axis.

## Out of scope

FPG4 does not claim a float32 master copy of weights, DSP inference, or a fixed model size. The host sets up descriptors and window data. The fabric owns the arithmetic and record writes. See `spec.md` for exact rules and `roadmap.md` for the current work.
