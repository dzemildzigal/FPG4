# The 64-lane engine: inference and training on the board

Date: 2026-12-18. Bitstream: `build_l64t`. Board: PYNQ-Z2 at 100 MHz.

## What this milestone proves

The engine uses 64 lanes. A lane computes one output value. Weights stream from DDR over three 64-bit ports. The whole MNIST test set answers exactly on the board. A two-layer training step writes the correct gradient records.

| Check | Result |
|-|-|
| Whole MNIST test set, 10,000 images | 120,000 of 120,000 logits exact, 96.73 % accuracy |
| Inference wall time | 0.629 s for 10,000 images |
| Time on the chip | 76.98 µs per 16-image batch, 4,811,011 busy clocks in total |
| Weight load during the full run | 1.777 GB/s |
| Training test, `board/tr_run.py` | 24 of 24 gradient record words exact |
| Timing at 100 MHz | +0.189 ns worst slack |
| Area | 49,792 LUT (93.59 %), 38,650 flip-flops, 135.5 BRAM tiles, 0 DSP |

A logit is one raw output value before softmax. A gradient record word is one 64-bit word of training data that the chip writes to DDR. Worst slack is the time left in the 10 ns clock period. A LUT is a small logic cell. A flip-flop is a one-bit register. A BRAM tile is block RAM on the chip. A DSP is a dedicated multiply cell; this build uses none.

## What changed

1. **One shared pipeline register in the lane array.** The shared point value `p27` feeds all 64 lanes. It now goes through one register (`p27_q`). This moved worst slack from -1.171 ns to +0.056 ns at `build_l64p`.
2. **Two buffers in the wide collector.** The collector gathers answers for the encoder. It now swaps between two buffers while the encoder works. Read-out stalls fell from 24,000 to 3,640 over 10 batches. Busy time fell from 9,757 to about 7,700 clocks per batch.
3. **Early request retry in `out_stream`.** The read-out retries the next-address request on every non-last send beat. This saved about 27 clocks per batch.
4. **Training fixture above four lanes.** `stage_seq` copies encoded Z and W tiles into the lane window for lanes 0..15 when the streaming loader is idle. `forward_seq` reads Z from parity 0 for dW and W from parity 1 for dA.
5. **Row address fix at 64 lanes.** The accumulator word address divided the element index by the lane count. With 64 lanes and a 16-wide training output, rows 0 to 3 wrote the same word. `forward_seq` now uses the row index when the training output fits inside the lane count. The LANES=64 bench now matches all 24 four-lane golden words.

## Build history

| Build | Change | Worst slack | LUT | FF | BRAM | Board result |
|-|-|-:|-:|-:|-:|-|
| `build_l64n` | first placed 64-lane bitstream | -1.171 ns | 49,655 | 38,636 | 135.5 | timing failed |
| `build_l64p` | shared `p27_q` register | +0.056 ns | 49,372 | 38,643 | 135.5 | 120,000/120,000 exact |
| `build_l64q` | double-buffered collector | +0.198 ns | 49,594 | 38,652 | 135.5 | 120,000/120,000 exact, 0.567 s wall |
| `build_l64r` | early request retry | +0.168 ns | 49,577 | 38,651 | 135.5 | 1,920/1,920 exact in profile |
| `build_l64s` | training fallback only | +0.149 ns | 49,787 | 38,648 | 135.5 | wrong row address, not deployed for training |
| `build_l64t` | row address fix | +0.189 ns | 49,792 | 38,650 | 135.5 | inference exact; 24/24 training words exact |

No build uses a DSP. The device has 53,200 LUT, 106,400 flip-flops, 140 BRAM tiles, and 220 DSP.

## Where the batch time goes

Profile run: `board/profile_run.py 16 160 64`, 160 images, 10 batches of 16. All 1,920 logits were exact.

| Cost inside one 16-image batch | Clocks | Note |
|-|-:|-|
| Total busy time | 7,710 | average over 10 batches |
| Read-out busy | 4,620 | 60 % of busy time |
| Read-out stalls | 364 | down from 2,400 before double buffering |
| Serial word send | 3,072 | 48 addresses × 64 clocks |
| Weight loader | 1,860 | 32,832 bytes at 1.765 GB/s |
| Encoder blocks | 128 | 32 groups, 0 drops, 0 lost |

The counters overlap. The serial read-out is the largest measured cost. `out_path` uses one shared 48-bit adder, saturator, and ReLU over 64 clocks for each word.

The weight loader runs at 1.765–1.777 GB/s. The whole inference run moves weights at about 0.43 GB/s over busy clocks because read-out and encoder work sit around the load.

## How to repeat it

Build on the Windows host with Vivado 2024.1, from `rtl/`:

```
gate.bat
vivado -mode batch -source bd_top.tcl
```

Copy these files to `/home/xilinx/fpg4` on the board:

```
fwd.bit  fwd.hwh
wstream3_L64.bin  desc3_L64.txt  bias3_L64.txt
act10k.bin  want10k.txt  labels10k.txt
stream_run.py  profile_run.py  tr_run.py
```

Run as root, because the board needs `/dev/mem` and the XRT setup:

```
sudo -i bash -c 'cd /home/xilinx/fpg4 && python3 -u profile_run.py 16 160 64'
sudo -i bash -c 'cd /home/xilinx/fpg4 && python3 -u stream_run.py 16 10000 64'
sudo -i bash -c 'cd /home/xilinx/fpg4 && python3 -u tr_run.py'
```

The deployed bitstream md5 is `fcdc894ee0d0426c4df191eb5cd9d152`. The handoff file md5 is `b0e69909fd9339bf6163d0bddf43ff1d`.

## What is still open

- Full board training loop: connect softmax, optimizer, and step loop around the passing fixture; train MNIST from scratch on the board.
- Streaming training stage 2: fabric decode, tile re-encode for dA, remove the full training tile store.
- End-to-end throughput: target 2.1 GB/s. Loader is at 1.777 GB/s. Whole run is at 0.43 GB/s because the read-out and encoder take most of the batch time.
- Model compiler and new architectures: convolution, recurrent cells, attention.
- Clock frequency: +0.189 ns slack at 100 MHz; 93.59 % LUT and 96.79 % BRAM full. Cut area and memory before 125 MHz.

## Next step

Make the read-out wider. Send 4 or 8 lanes per clock through 4 or 8 shared add/clamp/ReLU paths. This cuts the 3,072-clock send to 768 or 384 clocks per batch. It needs about 400 to 800 LUT, and the build has about 3,400 LUT free. Then finish one whole training step on the board.
