# Roadmap

Current build: `build_l64t`, 2026-12-18.

## Where we are

- **Inference:** 120,000 of 120,000 logits exact on the full MNIST test set, 96.73 % accuracy, 0 DSP. 0.629 s wall time. 76.98 µs per 16-image batch.
- **Training test:** 24 of 24 gradient record words exact on the board for one two-layer step.
- **Build:** +0.189 ns worst slack at 100 MHz, 49,792 LUT (93.59 %), 38,650 flip-flops, 135.5 BRAM tiles.
- **Weight loader:** 1.777 GB/s. Whole-run weight rate is about 0.43 GB/s because the serial read-out takes most of the batch time.
- **Still open:** read-out speed, full board training loop, streaming training stage 2, model compiler, convolution/recurrent/attention, frequency headroom.

## Where the batch time goes

Profile run: 160 images, 10 batches of 16, LANES=64. All 1,920 logits exact.

| Cost inside one 16-image batch | Clocks |
|-|-:|
| Total busy time | 7,710 |
| Read-out busy | 4,620 |
| Read-out stalls | 364 |
| Serial word send (48 words × 64 clocks) | 3,072 |
| Weight loader | 1,860 |
| Encoder blocks | 128 (32 groups, 0 drops, 0 lost) |

The counters overlap. The serial read-out is the largest measured cost.

## Order of work

1. **Make the read-out wider.** Use 4 or 8 shared 48-bit add/clamp/ReLU paths instead of one. This cuts the serial send from 3,072 clocks to 768 or 384 clocks per batch. Budget: about 400 to 800 LUT. The build has about 3,408 LUT free. Target: move the whole run toward 2.1 GB/s end-to-end.
2. **Finish one whole training step on the board.** Wire the existing softmax and optimizer blocks around the working host-window fixture. Prove one full step against Python.
3. **Finish streaming training stage 2.** Fabric decode, tile re-encode for `dA`, remove the full training tile store, then train MNIST from scratch on the board.
4. **Build the model compiler and new architectures.** Convolution, recurrent cells, and attention on the same lane array, each with a backward pass.
5. **Check clock frequency last.** The build has +0.189 ns slack at 100 MHz and uses 93.59 % of LUT and 96.79 % of BRAM. A 125 MHz push needs area and memory cuts first.

## Earlier speed steps

- Build 90: batch inference cut the full MNIST run from 52.2 s to 0.4 s.
- Build 97/99: LANES=4 board build reached 0.115 s, about 87,000 images/s, with weights in block RAM.
- LANES=64 streaming build `build_l64p`: full MNIST exact using DDR weights through three AXI ports.
- `build_l64q`: double-buffered collector cut read-out stalls from 24,000 to 3,640 over 10 batches and busy time from 9,757 to 7,743 clocks per batch.
- `build_l64r`/`build_l64t`: early request retry and row address fix; busy time about 7,710 clocks per batch.
