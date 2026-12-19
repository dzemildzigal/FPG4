# FPG4 specification

This file defines the format, the exact integer datapath, and the rules that hardware must match. The Python model in `python/` is the reference.

## 1. Terms

- **Payload:** one 4-bit FP4 value.
- **Block:** 16 consecutive payloads along a GEMM reduction axis. All 16 payloads share one scale.
- **Scale:** one unsigned 8-bit number for a block.
- **Contraction axis:** the axis a GEMM sums over.
- **Layer accumulator:** the 48-bit fixed-point sum for one output element.
- **Encoder:** the block that turns integer answers back into payloads and a scale.
- **Point `p_exp`:** the binary point of a layer. The host writes it into the layer descriptor.

## 2. Payload format

The payload is FP4 E2M1: one sign bit and a 3-bit magnitude index.

| Magnitude index | Value | Integer code (units of 0.5) |
|-:|-:|-:|
| 0 | 0.0 | 0 |
| 1 | 0.5 | 1 |
| 2 | 1.0 | 2 |
| 3 | 1.5 | 3 |
| 4 | 2.0 | 4 |
| 5 | 3.0 | 6 |
| 6 | 4.0 | 8 |
| 7 | 6.0 | 12 |

The format has no NaN and no infinity. Values above 6.0 saturate to 6.0. Positive and negative zero have the same value.

## 3. Block scale

A block holds 16 payloads along the reduction axis. Both GEMM operands use the same block boundaries along that axis.

The scale is an 8-bit unsigned code. Two formats are built:

| Format | Exponent bits | Mantissa bits | Bias | Finite codes | NaN code |
|-|-:|-:|-:|-:|-:|
| `UE6M2` (default) | 6 | 2 | 31 | 0..254 | 255 |
| `UE5M3` | 5 | 3 | 15 | 0..254 | 255 |

For a finite code, split it into exponent `e` and mantissa `m`:

`scale = (1 + m / 2^M) * 2^(e - B)`

There is no subnormal band and no zero scale. A block of zero payloads represents zero for any finite scale. Scale code 255 marks a NaN block. In hardware the NaN mark is a sticky flag beside the accumulator. Zero-filled memory decodes to zero.

## 4. Quantiser

To encode a block:

1. Find the largest magnitude in the block.
2. Choose a scale code for that magnitude. The forward pass takes the nearest scale. The backward pass rounds the scale up so the block never clips.
3. Compute the shift from the layer point to the chosen scale.
4. Quantise each value to the nearest payload code. Forward payloads round to nearest. Backward payloads use a stochastic draw so small steps survive.
5. Store 16 payload codes and the 8-bit scale code: `16 * 4 + 8 = 72 bits`.

The scale rule is per use. The forward pass uses nearest scale and round-to-nearest payloads. The backward pass uses rounded-up scale and stochastic payloads. A block scale must never clip the block maximum.

## 5. Exact integer datapath

One block-scaled multiply-add uses these stages:

1. **Payload product:** one 4-bit payload times one 4-bit payload, as sign and integer magnitude. The product uses a table, not a multiplier.
2. **Block sum `S`:** sum the 16 payload products with a tree. `S` is exact and signed, at most ±2304, stored in 13 bits.
3. **Scale product `P`:** multiply the two scale significands, add their exponents, and carry the NaN flag. The significand product is 21 bits. The first stage is 17 bits.
4. **Term:** align `S * P` to the layer point given by `p_exp`. The alignment shift saturates on overflow and flushes values that are too small. The term fits 21 bits before the shift.
5. **Accumulate:** add the aligned term into a 48-bit signed accumulator. The 48-bit width covers the largest reduction length the engine supports.

The datapath uses 0 DSP blocks. It uses logic and carry chains only.

## 6. Bias, activation, and encoder

After a layer's accumulation:

- Read the accumulator.
- Add the 48-bit bias.
- Apply ReLU when enabled: keep positive values, zero negative values.
- Send the answer to the output stream and, in model mode, to the encoder.

The encoder gathers 16 answers, computes the block maximum, picks the scale, and quantises the 16 payloads. It writes a 72-bit record (16 payloads plus one scale) into the tile memory. One encoder serves the whole engine.

The wide read-out applies a requantisation mask before the encoder when the next layer has a different point. This prevents midpoint rounding errors between layers.

## 7. Training

A training step runs:

1. Forward pass through every layer. Keep the quantised activations, gradients, and scales needed by the backward pass.
2. Softmax and cross entropy on the last layer outputs. Produce `dZ`.
3. For every layer from last to first:
   - `dW = A^T * dZ`, reduced over the batch.
   - `db = column sum of dZ`.
   - `dA = dZ * W^T`, reduced over classes, then undo the activation rotation and apply the rectifier mask.
4. Optimizer step for every weight and bias tensor.

The `dZ` tile is encoded once and read in two directions: row-wise for `dA`, column-wise for `dW`. The tile store uses 16 banks so both reads cost no copy. This is the transpose rule: the layout decides which 16 values form a record, and the lane never transposes.

### Optimizer state and records

Each saved tensor is a **record** in DDR. A record has 16 gradient values of 48 bits, packed into 12 64-bit words. The fabric writes records through `rec_axi_wr`.

Optimizer state:

- First moment `m`: 16-bit signed integer.
- Second moment `v`: 8-bit exponent and 6-bit mantissa code.
- Learning rate: `1049 / 2^20` as an integer scalar.
- Six optimizer rules are built. A register field selects one rule at run time.
- State lives in DDR records. On-chip BRAM holds the working tile.

### Rules that must not change

- All arithmetic uses integers. There is no float32 copy of weights in the datapath.
- The block scale never clips the block maximum.
- The payload rule is per pass: nearest in forward, stochastic in backward.
- The optimizer state and tensor records live in DDR. The processing system sets up the descriptors and window data, then leaves the loop to the fabric.

## 8. Memory and host boundary

- BRAM holds the active tile: weights, activations, gradients, or bias.
- DDR holds the weight store, activations, gradients, optimizer state, and records.
- The processing system writes descriptors, window data, and bias through AXI-Lite.
- The fabric streams weights from DDR through three AXI read ports.
- The fabric writes answers through AXI-Stream and training records through an AXI write master.

## 9. Known limits

- The full training step is exact on the LANES=4 board build (1660 checks). The LANES=64 training integration is not built yet.
- Streaming training stage 2 is not finished. The wide training path currently uses a host-window fallback.
- The model compiler and non-MLP architectures are not built.
- The 64-lane inference build has +0.062 ns worst slack at 100 MHz. The LANES=4 training build has +0.120 ns slack. A 125 MHz push needs area and memory cuts first.
