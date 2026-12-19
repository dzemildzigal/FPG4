# Roadmap

Current 64-lane inference build: `build_l64v`, 2026-12-18. Current training bring-up build: LANES=4 bitstream md5 `23427cc2f1b72e4881461a628e5009fa`, 2026-12-19.

## Where we are

- **Inference, LANES=64:** 120,000 of 120,000 logits exact on the full MNIST test set, 96.73 % accuracy, 0 DSP. 0.562 s wall time. 70.55 µs per 16-image batch.
- **Inference build, LANES=64:** +0.062 ns worst slack at 100 MHz, 50,191 LUT (94.34 %), 38,740 flip-flops, 138 BRAM tiles.
- **Training, LANES=4 board build:** one full two-layer training step is exact: 1660 checks, 8 window requests, 2048 values, 768 dW words, 0.17 s. Optimizer and softmax staging also pass their own board checks.
- **Training bring-up build, LANES=4:** +0.120 ns worst slack, 41,560 LUT (78.12 %), 46,252 flip-flops, 78 BRAM tiles, 0 DSP.
- **Weight loader:** 1.738 GB/s. Whole-run weight rate is 0.465 GB/s because read-out, encoder, and load do not fully overlap yet.
- **Still open:** put the training blocks into the LANES=64 build, streaming training stage 2, MNIST training from scratch, encoder speed and overlap, model compiler, convolution/recurrent/attention, frequency headroom.

## Where the batch time goes

Profile run: 160 images, 10 batches of 16, LANES=64. All 1,920 logits exact.

| Cost inside one 16-image batch | Clocks |
|-|-:|
| Total busy time | 7,064 |
| Read-out busy | 3,840 |
| Read-out stalls | 1,684 |
| Read-out active time | 2,156 |
| Weight loader | 1,898 |
| Encoder blocks | 128 (32 groups, 0 drops, 0 lost) |

The counters overlap. The read-out now waits on the encoder: stalls rose from 364 to 1,684 clocks per batch. Active read-out time fell from 4,256 to 2,156 clocks per batch.

## Order of work

1. **Make the read-out wider.** Done in `build_l64v`. Four shared 48-bit paths send four lanes per clock. Active read-out time fell from 4,256 to 2,156 clocks per batch. The read-out now waits on the encoder; encoder speed is the next cut toward 2.1 GB/s.
2. **Put the proven training step into the LANES=64 build.** The full step is exact at LANES=4. Move the serialized optimizer, rotating element arrays, and softmax staging into the 64-lane design, then close placement and timing.
3. **Finish streaming training stage 2.** Fabric decode, tile re-encode for `dA`, remove the full training tile store, then train MNIST from scratch on the board.
4. **Build the model compiler and new architectures.** Convolution, recurrent cells, and attention on the same lane array, each with a backward pass.
5. **Check clock frequency last.** The 64-lane build has +0.062 ns slack at 100 MHz and uses 94.34 % of LUT and 98.57 % of BRAM. A 125 MHz push needs area and memory cuts first.

## Earlier speed steps

- Build 90: batch inference cut the full MNIST run from 52.2 s to 0.4 s.
- Build 97/99: LANES=4 board build reached 0.115 s, about 87,000 images/s, with weights in block RAM.
- LANES=64 streaming build `build_l64p`: full MNIST exact using DDR weights through three AXI ports.
- `build_l64q`: double-buffered collector cut read-out stalls from 24,000 to 3,640 over 10 batches and busy time from 9,757 to 7,743 clocks per batch.
- `build_l64r`/`build_l64t`: early request retry and row address fix; busy time about 7,710 clocks per batch.
- `build_l64v`: four-lane read-out with four bias banks; busy time 7,064 clocks per batch, 0.562 s wall time, 120,000/120,000 logits exact, training fixture 24/24 exact.
- LANES=4 training bring-up: serialized optimizer, softmax staging, and fixed `softmax_row`; full two-layer step 1660 checks exact on the board in 0.17 s.
