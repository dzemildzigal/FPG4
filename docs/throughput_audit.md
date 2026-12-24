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
| `out_path_row64` | 64 bias-plus-accumulator sums in one clock, all 49-bit raw sums registered | `tb_rate_out_path_row64` 10,000 beats, 0 gaps, 0 stalls; all sums checked | 3,073 LUT, 3,146 FF, 0 DSP, 0 BRAM; 3.158 ns / 14 levels at 4 ns |
| `softmax_row_stream` | one masked softmax row per clock: max tree, constant multiply, ten-lane `exp2_neg_pipe` bank, pipelined sum, 31-stage divider per class, two-logarithm loss | `tb_softmax_row_stream` 1,107 checks / 48 rows; `tb_softmax_row_stream_mask` 352 checks / 10 rows; `tb_rate_softmax_row_stream` 10,000 beats, gaps 0, stalls 0, 20.688 GB/s output, 15.000 GB/s input, latency 62 clocks | `smstr7`: 26,851 LUT, 32,547 FF, 24 BRAM, 0 DSP; 3.974 ns / 4 levels; 0 failing endpoints, +0.019 ns WNS at 4.000 ns |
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


## Stream scheduler building blocks (2026-12-22)

The 64-lane engine uses two 64-bit write ports and two 64-bit record read channels.

| Block | Function | Gate result | Data-span utilization (100 % required) | Total clocks (fixed fill included) | OOC area |
|---|---|---|---|---|---|
| `rec_axi_wr` (four buffers, early W start, same-edge AW/W chain, pend_aw ring guard) | one record write master, four 16-word buffers, pipelined AW/W/B, 4 KB split | `tb_rec_axi_wr` 128 checks | `data_bpc 8.000`, `data_span 1536`, `data_bubbles 0` = **100.0 %** | 1,553 for 1,536 beats | **396 LUT, 314 FF, 0 BRAM, 0 DSP, 7.635 ns / 13 levels (`rec3`)** |
| `rec_wr_dual` | two independent record write channels, each with its own base address and AXI4 master | `tb_rec_wr_dual` 3,335 checks | `data_span0 1536`, `data_span1 1536`, `bubbles0 0`, `bubbles1 0`, `agg_data_span 1536` = **16.000 B/clk = 100.0 %**, `producer_stalls 0` | 1,551 for 3,072 beats | second channel reuses `rec_axi_wr` |
| `rec_axi_rd` (three-stage planner, PL_PAGE folded into PL_IDLE) | one record read master, four BRAM slots, up to 8 bursts in flight, 4 KB split | `tb_rec_axi_rd` 40 checks | `data_span 2048`, `data_bubbles 0`, `consumer_gaps 0` = **8.000 B/clk = 100.0 %** | 2,088 for 2,048 beats | **290 LUT, 662 FF, 1 BRAM, 0 DSP, 4.224 ns / 3 levels (`recrd4`)** |
| `rec_rd_dual` | two independent record read channels (even/odd records); each channel delivers 1 word/clk to its consumer | `tb_rec_rd_dual` 30 checks | `data_span0 2048`, `data_span1 2048`, `bubbles0 0`, `bubbles1 0`, `agg_data_span 2048` = **16.000 B/clk = 100.0 %**, `take_span0/1 2017` (consumer zero gaps) | 2,088 for 4,096 beats | 678 LUT, 1,326 FF, 2 BRAM, 0 DSP, 4.732 ns / 7 levels (`recrdd`, before planner edit) |
| `weight_axi_rd` (`MAX_BURST 64`, `OUTSTANDING 16`) | weight read master, 64-beat bursts | `tb_weight_rate` 8 checks | `data_span 4096`, `data_bubbles 0` = **8.000 B/clk = 100.0 %** | 4,101 for 4,096 beats | built at `MAX_BURST(64)` at three top readers |
| `weight_merge3` | three input ports feed one tuple per clock | `tb_weight_rate` 8 checks | `data_span 512`, `data_bubbles 0` = **24.000 B/clk = 100.0 %** | 515 for 512 tuples | 3-port merge |
| `stream_rd_mux2` | two logical AXI4 read masters share one physical read port; valid/ready gated by select | `tb_stream_rd_mux2` 23 checks | combinational path | n/a | not yet measured OOC |
| `stream_rd_arb2` | round-robin two-client AXI4 read arbiter with response-order queue; next client AR accepted while current client R drains | `tb_stream_rd_arb2` 19 checks | handoff `data_span 8`, `bubbles 0`; long 512 beats, `data_span 512`, `bubbles 0`, **`data_bpc 8.000` = 100.0 %** | n/a per stream | **381 LUT, 160 FF, 0 BRAM, 0 DSP, 5.773 ns / 5 levels (`arb2`)** |
| `stream_mon` | per-port AXI4 counter tap: bytes requested/granted, busy cycles, stalls, bursts in flight, max bursts in flight | `tb_stream_mon` 23 checks | n/a | n/a | not yet measured OOC |

One-cycle planner attempt (rejected): combining the page subtract, length compare, and next-address update into one path gave 314 LUT, 602 FF, 9.172 ns / 11 levels (WNS -1.425 ns). Folding the idle PL_PAGE state into PL_IDLE keeps one clock saving per burst start with 290 LUT and 4.224 ns / 3 levels.

Strict utilization rule: every bench counts beats inside the active data span from the first transferred beat to the last transferred beat. A bench fails when `data_bubbles` is not zero, when the consumer has a gap after the first record, or when a continuous producer is stalled. Fixed pipeline fill before the first beat and completion after the last beat is reported in the total cycle column; it is not counted as data utilization. A port clock counts as wasted when a descriptor is queued and its data is available, and the port does not transfer a beat on that clock. The stream scheduler must start the next queued stream on the port on the clock after the last beat and overlap consumer drain with the next stream.

Block-design change for the second write port:

- `int2` is an `axi_interconnect` on `ps/S_AXI_HP3`.
- `int2/S00_AXI` carries `fwdtop/m_axi_w` (weight read).
- `int2/S01_AXI` carries `fwdtop/m_axi_rec2` (second record write).
- `int2/M00_AXI` goes through `w_pc` (`axi_protocol_converter`, AXI3) to `ps/S_AXI_HP3`.
- `FPG4_VALIDATE_ONLY=1` validates `fwd.bd` with no errors.
- `engine_top_s2` and `engine_top_bd.v` expose `m_axi_rec2_*` and instantiate `rec_wr_dual`; channel 1 is idle until the optimizer connects.

The two write channels remove the single-write-port floor: each channel accepts one 64-bit word per clock, so the record write path can move 16 bytes per clock when both producers are active. The second record read channel `rec_rd_dual` reads even and odd records in parallel and delivers 2 words per clock to the optimizer when Phase 3 connects it.

Port direction plan for zero idle clocks: each PS HP port carries independent read and write channels. HP2 carries record write 0 on AW/W/B and record read 0 on AR/R at the same time. HP3 carries record write 1 on AW/W/B and a weight read or record read 1 on AR/R. HP0 and HP1 carry weight reads, and `stream_rd_arb2` lets a record read share one of those read channels with zero R bubbles at the handoff. The scheduler must start the next queued stream on the port on the clock after the last beat of the current stream; a clock is wasted when a descriptor is queued with available data and the port moves no beat.


## Streaming optimizer out-of-context synthesis (`strm26`, 2026-12-24)

`opt_stream` (N8 = 2, PHW = 3, weight and bias) closes the 4.000 ns OOC probe at
**52,972 LUT, 106,307 FF, 13 RAMB36 + 12 RAMB18 (25 blocks, 19 tiles), 0 DSP**. The worst path is **3.958 ns / 5 levels**,
with **0 failing endpoints** out of 133,643 and **+0.035 ns WNS** (TNS 0.000). The fixed
latency is **363 clocks** for both instances, and the rate bench passes **10,000 weight beats
and 10,000 bias beats** with 0 gaps and 0 stalls. LUT is 228 under the 53,200 limit and FF
is 93 under the 106,400 limit.

`strm21` repeated `strm20` after the shared `exp2_neg_pipe` octave-limit decision moved to a
register. The `strm20` timing closure is the result of twenty rounds: the multiplier was
rebuilt as a nibble-limb pipeline with kept operand copy registers, the 55-state
`opt_compact` controller was removed, every long arithmetic stage was split into a fixed
register stage, and the reduction path uses streaming `opt_blk_core` reductions.

The differential bench then found a real bug in the final clamp: `p_fr6` indexed one bit of
the block `cap` scalar (`x.cap[i]`) instead of comparing against the full scalar. `strm22`
fixed the compare and failed timing by 0.195 ns on `p1r.cap` (5 endpoints). `strm23` moved the
`cap` pre-computation into the existing `p1rr` register stage and narrowed `Lq` to the 11 low
bits actually used by the final `ve_o` output; timing returned to 3.958 ns / +0.035 ns with
106,308 FF, but LUT was 53,397. `strm24` narrowed `cap` to 12 bits and `Lq` to 11 bits
(53,334 LUT, 106,059 FF). `strm25` tested narrowing `ec_m`, `s1w`, `q`, `fl` and `L`; it saved
only 22 LUT and moved five failing endpoints onto the `fr1`/`fr2` shift path, so that round
was reverted. `strm26` replaced the 455-bit × 24-clock `a0c_d16` shift-register delay line
(910 SRL LUTs) with a block-RAM delay line at the same 24-clock latency, giving
**52,972 LUT** and **106,307 FF** while keeping 3.958 ns / 5 levels / +0.035 ns WNS.

The final exactness evidence is `tb_opt_stream` (24 rows / 2,882 checks),
`tb_opt_stream_diff` (20 Python-generated rows, 7 hot, 7 clip, 1 injection, 4,260 checks
against both `opt_compact` and the fixture), and `tb_rate_opt_stream` (10,000 weight and
10,000 bias beats checked against the fixture with 0 gaps, 0 stalls and 363-clock latency).

## Streaming masked softmax out-of-context synthesis (`smstr7`, 2026-12-24)

`softmax_row_stream` closes the 4.000 ns OOC probe at **26,851 LUT, 32,547 FF, 24 BRAM, 0 DSP**.
The worst path is **3.974 ns / 4 levels**, with **0 failing endpoints** out of 38,354 and **+0.019 ns WNS**
(TNS 0.000). The fixed latency is **62 clocks** and the rate bench still reports 20.688 GB/s output,
15.000 GB/s input, 0 gaps and 0 stalls.

The timing trail:

| Run | LUT | FF | BRAM | Worst path | WNS | Failing |
|---|---:|---:|---:|---:|---:|---:|
| `smstr1` | 36,409 | 31,199 | 24 | 6.207 ns / 11 | −2.998 ns | 500 (capped) |
| `smstr2` | 36,407 | 31,725 | 24 | 4.678 ns / 8 | −0.685 ns | 500 (capped) |
| `smstr3` | 36,336 | 31,571 | 24 | 4.996 ns / 12 | −1.786 ns | 500 (capped) |
| `smstr4` | 26,343 | 31,710 | 24 | 4.265 ns / 12 | −0.393 ns | 325 |
| `smstr5` | 26,041 | 32,010 | 24 | 4.159 ns / 4 | −0.166 ns | 40 |
| `smstr6` | 27,076 | 31,671 | 24 | 4.013 ns / 10 | −0.020 ns | 196 |
| **`smstr7`** | **26,851** | **32,547** | **24** | **3.974 ns / 4** | **+0.019 ns** | **0** |

Key changes:
- The divider was rewritten as a **non-restoring signed-remainder divider**. The quotient bit is the sign
  bit of the new remainder, which removed the result mux and its 36-load borrow net. The LUT count fell from
  36,336 to 26,343 and the remaining divider paths closed. Quotient bits are stored in inverted polarity and
  inverted once at the probability output stage, so the adder sign bit feeds the shift register directly.
- The final 65-bit multiply add is split into three kept 33-bit adders per lane (low, high carry 0, high
  carry 1). The partial sums are registered at stage 8 and selected at stage 9 together with the `frac`
  shift, so the select mux is off the adder carry path.
- The saturation OR is split into two registered partial ORs at stage 12 and combined at stage 13.
- `exp2_neg_pipe` registers the octave-limit decision (`lim_ok_q`) at stage 9, so stage 10 uses one registered
  bit instead of a live 16-bit compare driving 31 register reset pins. `tb_exp2_neg_pipe` passes 10,000 checks.

## Masked softmax replacement sweep (2026-12-23)

`softmax_compact` replaces the aux microcode softmax path in `engine_top_s2`. The host register
window and arithmetic stay bit-exact against `tb_softmax_compact` (539 checks, all variants below
PASS the same bench before synthesis). All measurements use OOC `syn.tcl` with the 8.000 ns probe.

| Variant | Main change | LUT | FF | BRAM | Worst path | Levels |
|---|---|---:|---:|---:|---:|---:|
| `smcmp` | Baseline before rewrite | 5,027 | 3,600 | 1 | 16.448 ns | 30 |
| `sm2` | BRAM storage for z and result rows | 2,943 | 1,835 | 2 | 16.728 ns | 34 |
| `sm3` | Width and removal batch | 2,600 | 1,375 | 2 | 17.022 ns | 31 |
| `sm4` | Width and removal batch | 2,433 | 1,086 | 2 | 16.941 ns | 34 |
| `sm5` | One-bit shared shifter, shared multiplicand | 2,121 | 1,105 | 2 | 16.816 ns | 35 |
| `sm6` | `pre_share` layout | 1,941 | 1,085 | 2 | 10.785 ns | 17 |
| `sm7` | Registered shift finalize | 2,064 | 921 | 2 | 13.252 ns | 19 |
| `sm8` | Registered shift finalize | 1,993 | 1,040 | 2 | 10.426 ns | 22 |
| `sm9` | `iter1` + `log_b_q` + remove multiplier registers | 2,115 | 1,037 | 2 | 16.822 ns | 33 |
| `sm10` | `iter1` + `log_b_q` only | 2,116 | 1,112 | 2 | 16.369 ns | 33 |
| `sm11` | `iter1` plain | 2,121 | 1,105 | 2 | 16.816 ns | 35 |
| `sm12` | Variant E: registered shift result | 1,941 | 1,085 | 2 | 10.785 ns | 17 |
| `sm13` | Variant F: log pipeline + radix-2 divider | 1,760 | 1,124 | 2 | 7.707 ns | 8 |
| `sm14` | Variant G: divider uses shared subtractor | 1,742 | 1,125 | 2 | 7.920 ns | 8 |
| `sm15` | Variant H: 35-bit widths | 1,690 | 1,115 | 2 | 7.893 ns | 8 |
| `sm16` | Variant I: split log adds on shared adder | **1,678** | **1,120** | **2** | **7.337 ns** | 16 |
| `auxmin` | Aux microcode kept, minimal host window | 1,235 | 706 | 5 | 8.579 ns | 7 |
| `aux_cpu` | Aux CPU alone, OOC | 1,036 | 555 | 1 | 8.747 ns | 9 |

DSP = 0 on every row. `sm13` through `sm16` meet the 8.000 ns probe. `sm16` is the current
`rtl/top/softmax_compact.sv`: smallest LUT count of the hardwired variants and fastest probe path.
`auxmin` uses fewer LUT and FF but costs 5 BRAM, so it was not adopted.

Critical path history:
- `sm6`: `log_x_q_reg[35]/C` to `mul_a_q_reg[48]/D`, 10.785 ns, logic 3.813 ns (35.355 %), route
  6.972 ns (64.645 %), 17 levels.
- `sm7`: `log_x_q_reg[35]/C` to `sh_acc_q_reg[43]/D`, 13.252 ns, logic 4.408 ns (33.263 %), route
  8.844 ns (66.737 %), 19 levels.
- `sm8`: `cur_q_reg[0]/C` to `max_q_reg[0]/CE`, 10.426 ns, logic 5.155 ns (49.444 %), route
  5.271 ns (50.556 %), 22 levels, 167 failing endpoints, worst slack -2.679 ns.
- `sm14`: 0 failing endpoints, worst slack +0.109 ns; worst path `log_x_q_reg[34]/C` to
  `sh_cnt_q_reg[2]/D`, logic 1.822 ns (23.005 %), route 6.098 ns (76.995 %), 8 levels.

Streaming encoder defects found after the softmax swap:

1. Commit `32c1569` removed the copy bank from `enc_block_dual` and read the caller's source
   directly. The streaming collector releases its shelf when the encoder starts, so the next
   readout overwrote values during the 16 quantising clocks. Layer-0 readout, block maximum, and
   scale values stayed correct, while payload codes were wrong in several positions. The copy bank
   and rotating head pick are restored in `enc_block_dual`. Block-0 payload codes then matched the
   reference exactly.
2. The readout takes 29 clocks per block and the shared encoder takes 31 clocks. `enc_hold` covered
   only `col_full` (the sealed shelf), so the readout started block 1 while the encoder was still in
   the DONE state for block 0. The encoder ignored that start and block 1 was lost. `enc_hold` in
   `fwd_shell` now also covers `enc_running` for the small and old-wide paths. The readout waits
   while the encoder owns the shelf. `tb_stream_model_lane_s2` then passed with 195 checks, 16
   images x 12 words exact (`258810 ns`). The old-top `tb_stream_model_lane` also passed 195
   checks. The 64-lane benches `tb_stream_model_l64_s2` and `tb_stream_model_l64` both passed
   1,027 checks, 16 images x 64 words exact. The L8, L16, and L32 fixtures were copied to the build
   host for the matching stream gates.


## Flat `engine_top_s2` after softmax swap (`int24`, 2026-12-23)

`syn_int24` uses `engine_top_s2 "NLAYER=3,NLW=2,PW=7,RAW=32,AW=12,LANES=64"`, `general.maxThreads 16`:

| Metric | `int23` | `int24` |
|---|---:|---:|
| LUT | 50,521 | **50,431** |
| FF | 55,689 | **55,108** |
| BRAM | 131 | **128** |
| DSP | 0 | **0** |
| Worst path | 8.767 ns / 9 levels | **7.874 ns / 18 levels** |
| Timing report | n/a | 0 failing endpoints, worst slack **+0.151 ns** at 8.000 ns |

`int24` meets the 8.000 ns OOC probe and sits 2,769 LUT under the 7z020 device limit (31 LUT over
the ~50,400 LUT routing-congestion point). Worst path is `u_train/u_core/st_reg[1]/C` to
`u_train/u_core/bsum_q_reg[15][45]/D`: logic 3.473 ns (44.107 %), route 4.401 ns (55.893 %),
`CARRY4=12 LUT3=1 LUT6=5`.

Synthesis found one multi-driver warning in the rewritten `out_stream`: `relu_q` had a reset
assignment in the main state-machine `always_ff` and in the packer `always_ff`. The extra main
reset was removed so one always block owns `relu_q`.

`rec_wr_dual` channel 1 stays idle until the optimizer connects; `int24` includes the softmax
swap and the dual write port.

## `int25` and complete stream gate (2026-12-23)

`syn_int25` repeats `int24` with the three streaming fixes (encoder copy bank, `enc_hold`, and
`out_stream`) and gets **50,433 LUT, 55,107 FF, 128 BRAM, 0 DSP, 7.874 ns / 18 levels**, 0 failing
endpoints, worst slack **+0.151 ns** at the 8.000 ns probe. The worst path is unchanged.

`out_stream` configures one block for `LANES <= 32` and `LANES/16` blocks for `LANES > 32`.
The old wide readout delivers all 32 lanes on one valid, so `LANES=32` needs one block. Before
this change, `out_stream` waited for `o_blk == 1` forever and the L32 stream bench timed out in
weight loading because the output path never completed. LANES=64 keeps its four 16-lane blocks.

Full stream gate result:

| Bench | Result |
|---|---|
| `tb_out_stream` | PASS 456 checks |
| `tb_stream_model_lane` (L4) | PASS 195 checks, 16 images x 12 words |
| `tb_stream_model_lane_s2` (L4) | PASS 195 checks, 16 images x 12 words |
| `tb_stream_model_l8` | PASS 259 checks, 16 images x 16 words |
| `tb_stream_model_l16` | PASS 259 checks, 16 images x 16 words |
| `tb_stream_model_l32` | PASS 515 checks, 16 images x 32 words |
| `tb_stream_model_l64` | PASS 1,027 checks, 16 images x 64 words |
| `tb_stream_model_l64_s2` | PASS 1,027 checks, 16 images x 64 words |

`gate_stream_all3` log has zero implicit-net warnings.

## Port monitor and scheduler bench (2026-12-23)

`stream_mon` OOC at the 4.000 ns probe (`mon6`): **107 LUT, 424 FF, 0 BRAM, 0 DSP, 3.287 ns /
3 levels, 0 failing endpoints, +0.460 ns WNS**. One monitor holds fifteen 32-bit counters.
Four full copies cost 428 LUT and 1,696 FF. The final top level keeps only the counter outputs
that the board proof needs; unused outputs prune during synthesis.

The monitor closure trail: `mon4` measured 173 LUT, 488 FF, 8.006 ns / 13 levels, 188 failing
endpoints at 4.000 ns. The failures were the 32-bit outstanding add/sub and the 32-bit maximum
compare in one clock. `mon5` narrowed internal outstanding counters to 16 bits, kept the 32-bit
port outputs by zero extension, split the update into one increment or decrement, and moved the
maximum compare to the registered count; it measured 119 LUT, 424 FF, 4.428 ns / 6 levels,
24 failing endpoints. `mon6` removed the zero test from the count update because legal AXI
returns one R last beat and one B response for every accepted request; it closes at 3.287 ns
with 0 failing endpoints.

The first stream scheduler block (`rtl/stream/stream_sched.sv`) maps six logical read masters
and three logical write masters onto the four HP ports. HP0 shares its read channel between the
DMA activation read and weight reader 1 through `stream_rd_arb2`; HP3 shares its read channel
between weight reader 0 and record read 1 through a second `stream_rd_arb2`; HP1 carries weight
reader 2 on read and the DMA result write on write; HP2 carries record read 0 on read and record
write 0 on write; HP3 carries record write 1 on write. Every port carries one `stream_mon`.
`tb_stream_sched` passes 103 checks with all six read masters and all three write masters running
together. Every active port reports `wasted 0`, `bubbles 0`, and `data_bpc 8.000`:

| Port | Dir | Beats | Data span | Wasted | Fill | Total |
|---|---|---:|---:|---:|---:|---:|
| HP0 | read | 256 | 256 | 0 | 2 | 258 |
| HP1 | read | 128 | 128 | 0 | 2 | 130 |
| HP1 | write | 128 | 128 | 0 | 5 | 133 |
| HP2 | read | 128 | 128 | 0 | 2 | 130 |
| HP2 | write | 128 | 128 | 0 | 5 | 133 |
| HP3 | read | 256 | 256 | 0 | 2 | 258 |
| HP3 | write | 128 | 128 | 0 | 5 | 133 |

Write data checks, read data checks, B responses, and all monitor byte and stall counts match.
The scheduler with the full fifteen-counter monitor copies misses the 8.000 ns probe at
8.355 ns; the worst path sits inside `stream_mon` (`rd_out_q_reg` to `rd_max_q_reg`). The scheduler keeps the eleven byte, busy, and stall counters; the four outstanding
and maximum-outstanding counters stay open and prune. Trimmed scheduler OOC (`syn_sched2`, tag
`sched`): **907 LUT, 1,558 FF, 0 BRAM, 0 DSP, 5.783 ns / 5 levels**, 0 failing endpoints, worst
slack **+2.210 ns** at 8.000 ns. The remaining area under the 53,200 LUT device limit after
`int25` is 2,767 LUT; this scheduler block uses 907 LUT of it.

## Integrated `stream_top` out-of-context synthesis (`st1`, 2026-12-24)

`stream_top` with the current narrow `engine_top_s2` datapath, `dma_fold_core`, `rec_rd_dual`, and `stream_sched`, at the 4.000 ns probe and `-max_dsp 0`:
**56,901 LUT (106.96 % of the xc7z020), 59,907 FF, 0 DSP, 130 BRAM (129.5 tiles, 92.50 %), worst path 7.898 ns / 18 levels, 500 failing endpoints in the report (worst slack -3.873 ns)**.
The two worst paths sit in the existing sequential training core (`u_engine/u_train/u_core/st_reg[1]` to `bsum_q_reg[15][45]`, 7.898 ns) and the compact softmax divider (`u_engine/u_sm/u_tab/q_reg` to `div_q_q_reg[0]`, 7.721 ns).
The wrapper already exceeds the device LUT limit by 3,701 LUT before the wide blocks or `opt_stream` enter. `tb_stream_top` passes 275 checks with four phases at line rate and zero bubbles on every active port.

## Stream scheduler 4.000 ns closure (`sch9`, 2026-12-24)

The earlier scheduler measurement used the 8.000 ns probe. Re-running `stream_sched` at the 4.000 ns probe
gave **5.783 ns / 5 levels, −1.790 ns WNS, 354 failing endpoints, 912 LUT, 1,558 FF** (`sch4`). The fixes:

| Tag | Change | LUT | FF | Worst path | WNS | Failing |
|---|---|---:|---:|---:|---:|---:|
| `sch4` | 4.000 ns baseline | 912 | 1,558 | 5.783 ns / 5 | −1.790 ns | 354 |
| `sch5` | Head beat counter and owner move out of the queue array | 421 | 1,290 | 5.492 ns / 10 | −1.467 ns | 86 |
| `sch6` | Shift FIFO queue and pipelined monitor byte count | 783 | 1,671 | 4.372 ns / 4 | −0.625 ns | 500 (capped) |
| `sch7` | Registered physical AR request; raw `arlen` queue storage; head-last flag | 722 | 1,768 | 4.445 ns / 5 | −0.452 ns | 306 |
| `sch8` | Registered full and empty flags; pre-mux length-zero test | 736 | 1,772 | 4.158 ns / 4 | −0.165 ns | 2 |
| **`sch9`** | **Empty and pop branches use `accept_empty`** | **724** | **1,772** | **3.686 ns / 3** | **+0.061 ns** | **0** |

`stream_rd_arb2` now keeps the physical AR payload in registers and pushes a queue entry when it accepts
a client request. Its response-order queue is a shift FIFO with raw AXI `arlen` entries, and the head
last-beat flag is a register. `stream_mon` captures the request byte count in one clock and updates the
32-bit counter in the next clock, so the arbiter mux does not sit in the carry path.

Final evidence: `tb_stream_sched` 103 checks, `tb_stream_rd_arb2` 19 checks, `tb_stream_mon` 23 checks,
`tb_stream_top` 275 checks with zero bubbles on every active port. Synthesis: **724 LUT, 1,772 FF,
0 BRAM, 0 DSP, 3.686 ns / 3 levels, 0 failing endpoints, +0.061 ns WNS**.

## Full default gate after `strm26` (`full_gate_fix4`, 2026-12-24)

The default gate now includes the new streaming optimizer benches. The remote full gate
passes 162 benches with 0 failures and ends with `GATES DONE.`:

- `opt_stream` passes 2,882 checks (24 rows, 96 weight beats, 96 bias beats).
- `opt_stream_diff` passes 4,260 checks on 20 Python-generated rows (7 hot, 7 clip, 1 injection).
- `rate_opt_stream` passes 6 checks over 10,000 weight beats and 10,000 bias beats,
  with 0 gaps, 0 stalls, 13.656 GB/s weight output, 15.156 GB/s bias output, and
  363-clock fixed latency.
- `stream_top` passes 275 checks across four phases with zero bubbles on every active port.
- `softmax_row_stream` and its mask fixture pass 1,107 and 352 checks; the rate bench
  passes 200,004 checks.
