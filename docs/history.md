# History, experiments, decisions, and build lessons

This file replaces the old long build log, experiment reports, and ADR folder. It keeps the facts needed to understand the current design.

## Earlier milestones

| Date | Build | Result |
|-|-|-|
| 2026-12-04 | 58 | Activation in the fabric. 128 of 128 images matched Python with ReLU on and off. +0.811 ns slack, 7,416 LUT, 35 BRAM, 0 DSP. |
| 2026-12-07 | 80 | Whole MNIST test set on the board. 120,000 of 120,000 logits exact, 96.89 %, 52.2 s with one DMA transfer per image. |
| 2026-12-08 | 90 | Batch inference. Same answers in 0.4 s with one transfer per 250 images. |
| 2026-12-08 | 97/99 | LANES=4 speed work. 0.115 s for 10,000 images, about 87,000 images/s, weights in block RAM. |
| 2026-12-17 | LANES=32 | Streaming weights from DDR over three AXI ports. 3,600 of 3,600 sampled logits exact. |
| 2026-12-18 | LANES=64 `build_l64t` | First 64-lane checkpoint. 120,000 of 120,000 exact; training fixture 24 of 24 record words exact; 0.629 s wall time. |
| 2026-12-18 | LANES=64 `build_l64v` | Four-lane read-out. 120,000 of 120,000 exact; training fixture 24 of 24 record words exact; 0.562 s wall time. |
| 2026-12-19 | LANES=4 training bring-up | Serialized optimizer, softmax staging, fixed softmax row. Full two-layer step 1660 checks exact on the board; +0.120 ns slack, 41,560 LUT, 78 BRAM. |

## Training experiments

The training work moved from float32 to an integer-only loop using the same FP4 block format as the hardware.

- **L1:** FP4 after training tells how much accuracy the format costs.
- **L2:** Quantisation-aware training keeps FP4 in the forward pass.
- **Block experiment:** a 16x16 weight tile allows transposed reads for the backward pass without a copy.
- **L3 to L5:** FP4 operands in backward GEMMs. Forward uses nearest scale and round-to-nearest payloads. Backward uses rounded-up scale and stochastic payloads so small gradients survive.
- **L6:** The store draw is the mechanism that keeps small weight steps alive. An FP4 residual is worse than no residual.
- **L7:** Error compensation moves the store error into the momentum. The second moment carries an exponent instead of a wide float.
- **L8:** Forward activation rotation was tested and did not pay for its extra work in the integer loop.
- **L9:** Six optimizer rules were compared. Adam gave the best accuracy and costs about 29.8 % of the part in state storage. The engine builds all six rules and selects one at run time.
- **L10:** Adam update in integers with 16-bit moments and a log-scale second moment.
- **Final integer loop:** MNIST 96.96 %, MNIST-1D 87.58 %, three-seed mean. No float32 master copy of weights.

## Key decisions

- Payload is FP4 E2M1.
- Block size is 16 along the reduction axis.
- Block scale is 8 bits: `UE6M2` is the default, `UE5M3` is also built. Code 255 is NaN. There is no subnormal band and no zero scale.
- The block scale never clips the block maximum. Forward uses the nearest scale; backward rounds up.
- The payload rule is per pass: nearest in forward, stochastic in backward.
- The datapath uses exact integers and 0 DSP blocks. The accumulator is 48 bits.
- A transpose belongs in the encoder and tile layout. The lane always reads 16 values along its own reduction axis.
- The training store uses 16x16 tiles in 16 banks so row and column reads both cost one clock.
- Records live in DDR. BRAM holds the active tile. The processing system writes descriptors and window data, then leaves the loop to the fabric.
- All six optimizer rules are built and selected at run time.
- RTL stays architecture-agnostic. Block size 16 is the only fixed format number.

## Build lessons

- Clear signals with huge fanout become the worst timing path. Register them with limited fanout.
- Keep one source for each value. Copying a width or mode into a second place caused repeated mismatches.
- A bench must print a pass line. A simulator can return success after a fatal error.
- A block that is not instantiated in the board top is not proven on the board.
- A wide design needs its benches run at the same lane count as the board build. The LANES=64 training row address bug only appeared in the new `tb_engine_top_l64` bench.
- The shared point register `p27_q` fixed the 64-lane timing failure: -1.171 ns to +0.056 ns for 11 flip-flops.
- Double buffering the wide collector removed 2,036 clocks per batch and cut read-out stalls from 2,400 to 364 per batch.
- Four shared read-out paths cut active read-out time from 4,256 to 2,156 clocks per 16-image batch. The read-out then waited on the encoder, so stalls rose from 364 to 1,684 clocks per batch.
- A reset on the four bias output registers kept them in slice flip-flops and missed placement by 7 slices at `build_l64u`. Removing the reset let Vivado use the block RAM output registers, and removing the second group register stage saved another 192 flip-flops.
- `k_q` in `softmax_row` had two drivers: combinational `always_comb` and the reset branch of `always_ff`. Simulation let the combinational value win. Vivado let the reset value win and tied `k_q` to zero, so the board softmax returned a uniform row. A bench can pass on a multi-driver signal while the netlist is wrong. Remove the extra driver and check the netlist for a dead input path.
- Sixteen copies of the 72-bit `k` multiply cost about eight thousand LUT. Serializing the maximum and `k` to one element per clock fits the row in the 7z020.
- The 33×8 multiply in the softmax exponential measured 9.835 ns. Two 33×4 multiplies in parallel and one add in the next pipeline stage close timing.
