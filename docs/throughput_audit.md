# Throughput audit: the path to a DDR3-bound 64-lane engine

**Rule.** The only backpressure allowed in the PL is the DDR3 path. Every internal stage must accept and
produce data at or above the lane-array rate. A stall inside the PL is a fault to fix.

## The DDR ceiling

At 100 MHz the target is 2.1 GB/s, which is 21 bytes per clock. The three 64-bit HP ports give 2.4 GB/s
raw peak. The lane data path is 64 lanes x 48 bits = 384 bytes per clock raw, 18.3 times the DDR ceiling.

## Current bottlenecks, measured from the RTL and board runs

| Stage | Current rate | Needed rate | Status |
|---|---:|---:|---|
| DDR weight loader, three HP ports | 1.738 GB/s (17.38 B/clk) | 2.1 GB/s (21 B/clk) | close, long bursts and outstanding requests next |
| Lane array | 64 lanes, one block per clock | 64 lanes | matches |
| Read-out arithmetic | 4 lanes/clock (groups of four) | 64 lanes/clock | **fault** |
| Bias read for wide path | 4 values/clock, 16 clocks per vector | 64 values/clock | **fault** |
| Streaming collector | 4 values/clock capture, 16 clocks per row | 64 values/clock capture | **fault** |
| Block encoder | one block / 21 clocks (0.76 values/clock) | one block/clock = 16 values/clock average | **fault** |
| Output stream | 4 values/clock through group FIFO | 64 values/clock capture | **fault** |
| Softmax / backward | host-window and aux microcode | DDR streams | later phases |

The block encoder is the worst current stage: one block takes 21 clocks, which is 16 values / 21 clocks =
0.76 values per clock, or about 4.6 bytes/clock at 48 bits. That is four and a half times below DDR.

## Build order

1. **`enc_block_pipe`** - one fully feed-forward block encoder, one block every clock (16 values/clock,
   96 bytes/clock raw at 48-bit values). This removes the encoder bottleneck for the worst wide layer
   (K=64, four blocks per four-clock tile).
2. **64-wide out_path** - 64 parallel bias-add, saturate and ReLU paths, registered once. Capture all 64
   results in one clock.
3. **64-wide collector** - ping-pong register banks capture all 64 results in one clock; feed four blocks
   per tile to the encoder pipeline, one block per clock.
4. **Wide bias cache** - load the current layer's 64 bias values into a register bank during the layer
   run; the read-out reads all 64 biases in one clock. Never serialize bias reads per tile.
5. **64-wide out_stream** - capture the full 64-lane result vector per address and send it over the
   AXI4-Stream output path without the four-lane group FIFO.
6. **Test every stage with a zero-wait source and sink**; record offered and accepted values per clock.
   Any stage below line rate is a fault.
7. **DDR burst masters** - keep AXI4-MM on every HP port, remove the Xilinx AXI DMA soft IP, use long
   bursts and several outstanding requests with ping-pong BRAM FIFOs.
8. **Compact optimizer and autonomous job controller** - finish the training path after the streaming
   path is clean, then run the full wide MNIST proof.

## Counter set for the board

- `lane_active_cycles`: clocks the 64-lane array consumed a block.
- `lane_wait_input_ddr`: clocks the lane array waited on an empty input FIFO.
- `lane_wait_output_ddr`: clocks the lane array waited on a full output/tile FIFO.
- `drain_wait_ddr`: clocks the drain/collector waited on the DDR write FIFO.
- `enc_in_valid_cycles`: clocks the encoder received a block.
- `enc_stall_internal`: clocks the encoder was idle while a block waited inside the PL.
- Per HP port: bytes requested, bytes granted, bursts in flight, channel busy cycles.

A memory-bandwidth-bound run shows DDR channels near their measured limit and lane wait cycles on the
DDR boundary FIFOs. Any lane wait with an empty internal path and free DDR capacity is an internal
bottleneck and fails the audit.

## First measured building blocks (2026-12-21)

| Block | Function | Gate result | OOC area (first run) |
|---|---|---|---|
| `enc_block_pipe` | one 16-value block per clock, both formats | UE6M2 2,304 checks; UE5M3 2,304 checks; 0 failures | 4,045 LUT, 4,650 FF, 0 DSP, 0 BRAM; 6.685 ns / 6 levels at the 8 ns gate |
| `collector_pipe64` | 64-lane row capture, block split, pipelined max, encoder feed | 32 rows / 128 blocks at 4-clock row cadence, 2,304 checks | 8,061 LUT, 16,394 FF, 0 DSP, 0 BRAM; 6.677 ns / 6 levels at the 8 ns gate |
| `out_path64` | 64 parallel add/saturate/ReLU outputs, one row per clock | 32 rows at one per clock, 2,080 checks | 4,609 LUT, 6,227 FF, 0 DSP, 0 BRAM |
| `bias_read64` | 4-bank bias store with 64-value parallel cache output | 192 checks, base switch reload proven | 44 LUT, 3,098 FF, 0 DSP, 4 BRAM; 3.737 ns / 3 levels |
| `collector_pipe64` with requantisation | block-level requantisation in the 16-value pipeline (fwd_shell mux removed) | `tb_collector_pipe64`, stream models, auto controller, out_stream pass | 9,440 LUT, 16,515 FF, 0 DSP, 0 BRAM; 6.677 ns / 6 levels; direct row drain added afterwards removes the 6,144-bit row store |
| `collector_pipe64` requant folded into magnitude/sign | mode/mask applied in `mag_rq`/`sgn_rq`; modes 0, 1, 2 bench added | `tb_collector_pipe64` 40 rows / 160 blocks / 2,880 checks, 0 failures | 6,765 LUT, 10,325 FF, 0 DSP, 0 BRAM; 6.685 ns / 6 levels |
| `dma_fold_core` | custom AXI4-MM stream read and write masters with 64-entry distributed-RAM FIFOs, INCR bursts up to 64 beats, four outstanding | `tb_dma_fold` 926 checks, 0 failures (read and write 300 beats, 4 KB page splits, stalls) | 884 LUT (710 logic + 174 distributed RAM), 648 FF, 0 DSP, 0 BRAM; 7.702 ns / 9 levels at the 8 ns gate |

The `enc_block_pipe` timing fix registers the scale code before `quant_shift`; the old single-clock path ran the whole
`scale_snap` ladder plus the shift adder in one clock. The out_path64 cleanup removes the middle sum register and keeps
the two-stage sum/activate pipeline.

The combined wide streaming building blocks need 16,715 LUT before the read-out store integration. The collector is the largest block because it holds the 16 parallel magnitude units and the maximum tree.

**Xilinx AXI DMA IP removed (2026-12-21).** `rtl/stream/dma_fold_bd.v` replaces the `xilinx.com:ip:axi_dma:7.1` component in `rtl/fwd.bd` at the same instance name `dma`. It exposes the same BD interface nets (`M_AXI_MM2S`, `M_AXI_S2MM`, `M_AXIS_MM2S`, `S_AXIS_S2MM`, `S_AXI_LITE`) and clock/reset pins, so the block design keeps the same HP-port wiring. The routed Xilinx IP measured 1,758 LUT / 3,342 FF; the replacement measures 884 LUT / 648 FF / 7.702 ns OOC, saving 874 LUT and 2,694 FF. Block-design validation passed with no errors or critical warnings. The host drivers (`auto_step.py`, `stream_run.py`, `stage2_run.py`, `conv_run.py`, `train_mnist.py`) use the new register map at 0x40400000: `CTRL` 0x00, `STATUS` 0x04, `ACT_BASE` 0x08, `ACT_BEATS` 0x0C, `RES_BASE` 0x10, `RES_BEATS` 0x14.


## Integrated top after the three compliant area changes (2026-12-21)

`engine_top_s2`, parameters `NLAYER=3 NLW=2 LANES=64 AW=12`, out of context, 8 ns clock, `-max_dsp 0`:

| Design | LUT | FF | BRAM | DSP | Worst path |
|---|---:|---:|---:|---:|---|
| Before DMA fold, requant move and direct drain (`int1`) | 64,949 | 65,516 | 131 | 0 | 8.422 ns / 18 levels |
| After all three (`int2`) | 61,203 | 59,377 | 130.5 | 0 | 8.422 ns / 18 levels |
| After folding requantisation into the magnitude/sign unit (`int3`) | 58,929 | 59,422 | 131 | 0 | 8.422 ns / 18 levels |

The three changes removed 3,746 LUT and 6,139 FF. The requantisation fold removed a further 2,274 LUT
(`int2` to `int3`) and kept the same worst path, 8.422 ns / 18 levels. The device has 53,200 LUT, so the
integrated wide design is still 5,729 LUT over the device and 8,529 LUT over the 50,400 LUT congestion
point before any optimizer rewrite. The board-proven bitstream before the wide path used 48,953 LUT and
routed at +0.086 ns.

`AreaOptimized_high` on `int2` measured 58,860 LUT, 59,358 FF, 131 BRAM, 0 DSP, but 10.427 ns / 17 levels.
It did not close the gap or the timing, so the build does not use it.


## On-chip activation loop contract (2026-12-21)

The requantisation path serves the layer-to-layer activation loop, not only inference. It must stay in the RTL:

- `out_path64` sends raw `o_data` (bias added, saturation and ReLU applied) to the output stream and to
  `auto_ctrl` logit capture.
- The encoder path sends the requantised copy (point difference `d = p_next - p_exp`: clear low `d` bits, or
  sign-fill when `d >= 48`) into `enc_block_pipe`.
- The encoded activation block goes to the on-chip store (`tile_we` / `st_we` in `fwd_shell`, landing in
  `act_store` through `train_s2`). The next layer reads that store at `ac_base_eff`. No DDR activation write
  or read occurs between layers.
- Training uses the same forward loop. Its backward pass reads the stored forward activation records and
  masks from the same on-chip store.
- `collector_pipe64` applies the requantisation inside its first block stage (`mag_rq`, `sgn_rq`). Moving the
  mask in from the old `fwd_shell` mux changed no stored value and removed no loop.

Area changes must preserve this loop and its output values. The loop is the reason a wide layer can run while
the DDR stream serves weights; the throughput target is to overlap the loop with maximum DDR traffic so the
only wait is on the DDR FIFOs.
