# Engine milestones: 64-lane inference and training bring-up

Date: 2026-12-19. Board: PYNQ-Z2 at 100 MHz.

Two board builds carry the work:

- `build_l64v`: the best 64-lane inference bitstream, md5 `0cb25cd808e8577dda30c0bd7bedfb8c`.
- LANES=4 training bring-up bitstream: md5 `23427cc2f1b72e4881461a628e5009fa`. The board currently holds this build.

## What the 64-lane build proves

The engine uses 64 lanes. A lane computes one output value. Weights stream from DDR over three 64-bit ports. The whole MNIST test set answers exactly on the board. A two-layer training fixture writes the correct gradient records.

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

## LANES=4 training bring-up

The optimizer and softmax staging do not fit the 7z020 beside the 64-lane inference design yet. The LANES=4 board build proves the full training step on silicon before the LANES=64 integration.

| Check | Result |
|-|-|
| Board build | LANES=4, md5 `23427cc2f1b72e4881461a628e5009fa` |
| Timing at 100 MHz | +0.120 ns worst slack, 7 levels on the worst path |
| Area | 41,560 LUT (78.12 %), 46,252 flip-flops, 78 BRAM tiles, 0 DSP |
| Optimizer and softmax, `board/aux_run.py` | optimizer 888 checks 0 fail; softmax 180 checks 0 fail |
| Full training step, `board/tr_full.py` | 1660 checks exact; 8 window requests; 2048 window values; 8,731,479 clocks; 768 dW record words; 0.17 s |
| Inference record test, `board/tr_run.py` | 24 of 24 record words exact |

The full step runs this sequence on the board:

1. Sixteen hardware softmax rows produce `p`, loss, and `dz`.
2. The hardware `dz` rows fill the layer-1 Z window.
3. The fabric gradient path writes the dW records to DDR.
4. The host services each optimizer walk through the serialized optimizer blocks and writes the records back to DDR.
5. The board script compares all 1660 checks against the Python fixture.

## What the training bring-up changed

1. **Serialized optimizer.** `opt_serial.sv` computes one of the 16 elements per pass over one shared selected arithmetic path. It keeps the shipped order and clips and counters. The parallel `opt_seq` measured 428,639 LUT; the serialized path fits the device.
2. **Rotating element arrays.** Every element array read uses index 0 and shifts down by one after each element. This removes the 16-to-1 read muxes that failed timing. The out-of-context path fell from 9.696 ns to 8.229 ns.
3. **Iterative 48-bit shift inside `softmax_tap`.** `shift_seq48.sv` replaces the combinational rounded shift.
4. **Host staging register file.** `train_aux.sv` and `softmax_aux.sv` add the training window at `0x330` to `0x3A4`. The host moves records and softmax rows through the existing AXI-Lite path.
5. **Fixed `softmax_row`.** `k_q` had two drivers: a combinational assignment and a reset assignment. Simulation used the combinational value; Vivado used the reset value and tied `k_q` to zero. Removing the reset assignment fixed the row.
6. **Serialized maximum and `k`, pipelined exponential, split multiply, one divider.** The first fixed row computed sixteen 72-bit constant multiplies in one clock. The row now walks the maximum and `k` one class per clock, uses a seven-stage exponential pipeline with the exact `exp2_neg` arithmetic, splits the 33×8 multiply into two 33×4 multiplies and an add, and uses one restoring divider for all classes. Softmax latency is 852 clocks average and 876 worst per row. The block size is 4,336 LUT after this change.

## What the 64-lane inference build changed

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
| LANES=4 training bring-up | serialized optimizer, softmax staging, fixed softmax row | +0.120 ns | 41,560 | 46,252 | 78 | full step 1660 checks exact; optimizer 888 checks; softmax 180 checks |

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

The 64-lane inference bitstream md5 is `0cb25cd808e8577dda30c0bd7bedfb8c`. The LANES=4 training bring-up bitstream md5 is `23427cc2f1b72e4881461a628e5009fa`.

## What is still open

- LANES=64 training integration: add the serialized optimizer, rotating arrays, and softmax staging to the 64-lane build, then close placement and timing.
- Streaming training stage 2: fabric decode, tile re-encode for `dA`, remove the full training tile store, then train MNIST from scratch on the board.
- End-to-end throughput: target 2.1 GB/s. Loader is at 1.738 GB/s. Whole run is at 0.465 GB/s. Read-out stalls now wait on the encoder.
- Model compiler and new architectures: convolution, recurrent cells, attention.
- Clock frequency: +0.062 ns slack at 100 MHz and 94.34 % LUT in the 64-lane build. Cut area and memory before 125 MHz.

## Next step

Put the proven training step into the LANES=64 build. Then finish streaming training stage 2 and train MNIST from scratch on the board.
