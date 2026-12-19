# Training

A training step runs the same GEMM engine as inference, with extra buffers for the batch axis and gradient records.

## One step in order

1. **Forward pass.** Run every layer. Keep the quantised activations, `dZ`, and scales needed by the backward pass.
2. **Softmax and cross entropy.** Turn the last layer answers into probabilities `p`, loss, and `dZ = p - onehot` divided by the batch.
3. **Backward pass, layer by layer from last to first:**
   - Encode `dZ` into 16x16 tiles.
   - Compute `dW = A^T * dZ` with the reduction over the batch.
   - Compute `db` as the column sum of `dZ`.
   - Compute `dA = dZ * W^T` with the reduction over classes.
   - Undo the activation rotation and apply the rectifier mask to `dA`.
4. **Optimizer step.** Update every weight and bias tensor with the selected rule.

## Tile layout makes transposes free

A block is 16 values along the reduction axis of its consumer. `dZ` has two consumers:

- `dA` reduces over classes, so it reads `dZ` rows.
- `dW` reduces over the batch, so it reads `dZ` columns.

The tile store holds a 16x16 tile in 16 banks, one row per bank. A row read takes one bank. A column read takes one nibble from each bank in parallel. No copy and no transpose buffer are needed. The encoder writes the values once in the layout the lane reads.

The batch window holds 16 images so a tile can be filled before a record is complete. It holds activations and `dZ`; it does not swap data.

## State and records

- Each tensor is stored as records in DDR. A record holds 16 values of 48 bits in 12 64-bit words.
- The weight gradient record writes through `grad_rec` and `rec_axi_wr`.
- The optimizer state is split into `m` (16-bit) and `v` (8-bit exponent, 6-bit code).
- The processing system writes descriptors, window data, and bias. The fabric sequences the record writes and optimizer walks.
- The host still acknowledges optimizer walks and fills the operand window for the training fixture.

## What is built and proven

| Block | Status |
|-|-|
| Softmax and `dZ` | `softmax_row`, `softmax_tap`: benches pass; 16-class rows exact on the board through `softmax_aux` |
| Tile encode and re-encode | `tile_encode`, `tile_reencode`: benches pass |
| Gradient writer | `grad_rec`, `rec_axi_wr`: benches pass; records land in DDR |
| Backward stage sequencer | `stage_seq`, `train_step`, `train_top`: benches pass |
| Optimizer | `opt_serial` with rotating element arrays: benches pass; 24 record blocks exact on the board |
| Full step, LANES=4 board build | `aux_run.py`: 888 optimizer checks and 180 softmax checks exact; `tr_full.py`: 1660 checks exact, 8 window requests, 2048 values, 768 dW words, 0.17 s |
| LANES=64 training fixture | `build_l64t`: 24 of 24 gradient record words exact on the board |

The LANES=4 training bring-up bitstream has md5 `23427cc2f1b72e4881461a628e5009fa`. It uses 41,560 LUT (78.12 %), 46,252 flip-flops, 78 BRAM tiles, 0 DSP, and meets timing at 100 MHz with +0.120 ns slack.

## What is still open

- The LANES=64 inference build (`build_l64v`) does not contain the serialized optimizer and softmax staging yet. Add those blocks to the LANES=64 build and close placement and timing.
- The LANES=64 training fixture uses a host-window fallback. The streaming training stage-2 path still needs fabric decode, tile re-encode for `dA`, and removal of the full training tile store.
- The host driver that trains MNIST from scratch on the board is not written.

## Current bottleneck and next work

At 64 lanes the read-out runs four shared 48-bit paths over `LANES/4` clocks and sends four lanes per clock. Over 10 profile batches, total busy time is 70,639 clocks (7,064 per batch). Read-out busy time is 38,400 clocks total, and 16,840 of those clocks are stalls where the read-out waits for the encoder.

The full training step is exact on the board at LANES=4. The next step is to put the serialized optimizer and softmax staging into the LANES=64 build, then continue with streaming training stage 2 and MNIST training from scratch.
