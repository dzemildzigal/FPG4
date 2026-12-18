# The 64-lane engine: inference and training on the board

Date: 2026-12-18. Bitstream: `build_l64v`. Board: PYNQ-Z2 at 100 MHz.

## What this milestone proves

The engine uses 64 lanes. A lane computes one output value. Weights stream from DDR over three 64-bit ports. The whole MNIST test set answers exactly on the board. A two-layer training step writes the correct gradient records.

| Check | Result |
|-|-|
| Whole MNIST test set, 10,000 images | 120,000 of 120,000 logits exact, 96.73 % accuracy |
| Inference wall time | 0.562 s for 10,000 images |
| Time on the chip | 70.55 µs per 16-image batch, 4,409,647 busy clocks in total |
| Weight load during the full run | 1.738 GB/s |
| Training test, `board/tr_run.py` | 24 of 24 gradient record words exact |
| Timing at 100 MHz | +0.062 ns worst slack |
| Area | 50,191 LUT (94.34 %), 38,740 flip-flops, 138 BRAM tiles, 0 DSP |

A logit is one raw output value before softmax. A gradient record word is one 64-bit word of training data that the chip writes to DDR. Worst slack is the time left in the 10 ns clock period. A LUT is a small logic cell. A flip-flop is a one-bit register. A BRAM tile is block RAM on the chip. A DSP is a dedicated multiply cell; this build uses none.

## What changed

1. **One shared pipeline register in the lane array.** The shared point value `p27` feeds all 64 lanes. It now goes through one register (`p27_q`). This moved worst slack from -1.171 ns to +0.056 ns at `build_l64p`.
2. **Two buffers in the wide collector.** The collector gathers answers for the encoder. It now swaps between two buffers while the encoder works. Read-out stalls fell from 24,000 to 3,640 over 10 batches. Busy time fell from 9,757 to about 7,700 clocks per batch.
3. **Early request retry in `out_stream`.** The read-out retries the next-address request on every non-last send beat. This saved about 27 clocks per batch.
4. **Training fixture above four lanes.** `stage_seq` copies encoded Z and W tiles into the lane window for lanes 0..15 when the streaming loader is idle. `forward_seq` reads Z from parity 0 for dW and W from parity 1 for dA.
5. **Row address fix at 64 lanes.** The accumulator word address divided the element index by the lane count. With 64 lanes and a 16-wide training output, rows 0 to 3 wrote the same word. `forward_seq` now uses the row index when the training output fits inside the lane count. The LANES=64 bench now matches all 24 four-lane golden words.
6. **Four-lane read-out.** `out_path` now runs four shared 48-bit add/saturate/ReLU paths over `LANES/4` clocks and sends four lanes per clock. Four bias banks feed the four lanes. Over 10 profile batches, read-out active time fell from 42,560 to 21,560 clocks. Busy time fell from 77,103 to 70,639 clocks. Stalls rose from 3,640 to 16,840 because the read-out now waits for the encoder.

## Build history

| Build | Change | Worst slack | LUT | FF | BRAM | Board result |
|-|-|-:|-:|-:|-:|-|
| `build_l64n` | first placed 64-lane bitstream | -1.171 ns | 49,655 | 38,636 | 135.5 | timing failed |
| `build_l64p` | shared `p27_q` register | +0.056 ns | 49,372 | 38,643 | 135.5 | 120,000/120,000 exact |
| `build_l64q` | double-buffered collector | +0.198 ns | 49,594 | 38,652 | 135.5 | 120,000/120,000 exact, 0.567 s wall |
| `build_l64r` | early request retry | +0.168 ns | 49,577 | 38,651 | 135.5 | 1,920/1,920 exact in profile |
| `build_l64s` | training fallback only | +0.149 ns | 49,787 | 38,648 | 135.5 | wrong row address, not deployed for training |
| `build_l64t` | row address fix | +0.189 ns | 49,792 | 38,650 | 135.5 | inference exact; 24/24 training words exact |
| `build_l64u` | four-lane read-out, first try | placement failed, 7 slices short | — | — | — | no bitstream |
| `build_l64v` | four-lane read-out, lower slice use | +0.062 ns | 50,191 | 38,740 | 138 | 120,000/120,000 exact; 0.562 s; 24/24 training words exact |

No build uses a DSP. The device has 53,200 LUT, 106,400 flip-flops, 140 BRAM tiles, and 220 DSP.

## Where the batch time goes

Profile run: `board/profile_run.py 16 160 64`, 160 images, 10 batches of 16. All 1,920 logits were exact.

| Cost inside one 16-image batch | Clocks | Note |
|-|-:|-|
| Total busy time | 7,064 | average over 10 batches |
| Read-out busy | 3,840 | 54 % of busy time |
| Read-out stalls | 1,684 | waits for the encoder |
| Read-out active time | 2,156 | 1,536 stream beats plus walk |
| Weight loader | 1,898 | 32,832 bytes at 1.730 GB/s |
| Encoder blocks | 128 | 32 groups, 0 drops, 0 lost |

The counters overlap. Active read-out time fell by half, so the read-out now waits on the encoder. `out_path` uses four shared 48-bit adders, saturators, and ReLU paths over `LANES/4` clocks.

The weight loader runs at 1.730–1.738 GB/s in these runs. The whole inference run moves weights at 0.465 GB/s over busy clocks because read-out, encoder, and load do not fully overlap yet.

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

The deployed bitstream md5 is `0cb25cd808e8577dda30c0bd7bedfb8c`. The handoff file md5 is `05917df074f3a1472e76dc031cae0cb0`.

## What is still open

- Full board training loop: connect softmax, optimizer, and step loop around the passing fixture; train MNIST from scratch on the board.
- Streaming training stage 2: fabric decode, tile re-encode for dA, remove the full training tile store.
- End-to-end throughput: target 2.1 GB/s. Loader is at 1.738 GB/s. Whole run is at 0.465 GB/s. Read-out stalls now wait on the encoder.
- Model compiler and new architectures: convolution, recurrent cells, attention.
- Clock frequency: +0.062 ns slack at 100 MHz; 94.34 % LUT and 98.57 % BRAM full. Cut area and memory before 125 MHz.

## Next step

Finish one whole training step on the board. Wire the existing softmax and optimizer blocks around the passing host-window fixture. Prove one full step against the Python reference.
