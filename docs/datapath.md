# GEMM datapath

A GEMM computes `C = A @ B`. `A` has shape `(i, j)`, `B` has shape `(j, k)`, and `C` has shape `(i, k)`. The reduction axis is `j`. A legal GEMM pads `j` to a multiple of 16.

## One output element

One output element `C[i, k]` is the sum over `j` of `A[i, j] * B[j, k]`. The format groups 16 values along `j` into a block.

- `nb = j / 16` is the number of block pairs.
- Each block pair produces one exact block sum `S`.
- Each block pair has one scale product `P`.
- The term `S * P` is shifted to the layer point and added into the 48-bit accumulator.

One block pair costs one scale multiply and 15 integer adds, not 16 full multiplies.

## Lane pipeline

A **lane** produces one output element. It takes one block pair per clock and has six pipeline stages:

| Stage | Block | Job |
|-|-|-|
| 0 | `payload_carry16` | Multiply 16 payload pairs as sign and magnitude; count negatives. |
| R1 | `block_sum_tree` | Sum the 16 magnitudes into the exact 13-bit block sum `S`. |
| R2 | `term_mul` | Multiply `S` by both scale significands. |
| R3 | `align_shift` | Shift the term to the layer point; saturate or flush. |
| R4 | `acc48` | Add the aligned term into the 48-bit accumulator. |
| R5 | output register | Present the answer and flags. |

Latency is six clocks. Throughput is one block pair per clock. `LANES` lanes run in parallel and share the activation operand.

## Blocks and scales

A payload is 4 bits. A block scale is 8 bits per 16 payloads. The two formats are `UE6M2` (default) and `UE5M3`.

A block record is 72 bits: 16 payload codes plus one scale code. Tile memory stores records at this width.

## Term and accumulator

The scale product `P` multiplies the two 8-bit scales: significands multiply and exponents add. Then `S * P` is shifted so its binary point matches the layer point `p_exp`. The shifted term is added to the 48-bit signed accumulator.

- `S`: 13 bits, exact, range ±2304.
- First scale-product stage: 17 bits.
- Scale significand product: 21 bits.
- Accumulator: 48 bits.
- Bias: 48 bits, same width as the accumulator.

A value that cannot align is flushed to zero. An overflow saturates. The lane reports overflow and NaN flags beside the answer.

## Bias, ReLU, and read-out

The read-out reads one accumulator word, adds the bias, applies ReLU if enabled, and presents the answer.

For `LANES <= 4`, the read-out runs four parallel arithmetic paths. For wider builds, `out_path` runs four shared 48-bit adder, saturator, and ReLU paths over `LANES/4` clocks. Four bias banks, one per lane modulo four, feed all four paths in one clock. The group stream leaves `out_path` directly from the select registers and enters the collector and output FIFO as four lane values per clock. At 64 lanes, active read-out time fell from 4,256 to 2,156 clocks per 16-image batch; read-out stalls rose to 1,684 clocks per batch because the encoder is slower than the read-out.

The read-out also feeds the encoder in model mode. The wide read-out applies the requantisation mask before the encoder so the next layer gets the right point.

## Encoder

The encoder turns 16 integer answers into one 72-bit block record:

1. Gather 16 answers.
2. Find the largest magnitude.
3. Pick the scale code.
4. Quantise the 16 values to payload codes.

One encoder is shared by the whole engine. The feed offers one block every 28 clocks and the encoder takes about 21 clocks, so the shared encoder keeps up with the lanes.

## Wide builds and weight streaming

At wide lane counts, weights do not fit in block RAM. They arrive from DDR through three AXI read ports (`weight_axi_rd`), merge into 192-bit tuples (`weight_merge3`), unpack into blocks (`pack_unpack3`), and load into a two-buffer lane window (`weight_window`, `weight_loader3`). The loader runs at up to 1.777 GB/s on the board. The whole engine uses 0 DSP blocks.

## Tiles and transposes

A tile is a square of values that shares one scale. The training store uses 16x16 tiles in 16 banks, one row per bank. A row read takes one bank. A column read takes one nibble from each bank in parallel. The lane always reads 16 values along its reduction axis, so a transpose costs no data movement.

## Where to look in RTL

- `rtl/datapath/`: lane, lane array, term multiplier, align shift, accumulator, accumulator store.
- `rtl/number/`: payload tables, scale product and snap, quantiser, normalisation, softmax.
- `rtl/encoder/`: collector, encoder block, tile encoder, shared maximum.
- `rtl/engine/`: forward sequencer, engine core, weight loader, weight window, read-out control.
- `rtl/stream/`: pack/unpack, DMA bridge, output stream, output path.
- `rtl/memory/`: tile memories and the 16-bank tile store.
