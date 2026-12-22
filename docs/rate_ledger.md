# Rate contract ledger

This ledger tracks every data component against the general engine rate contract. The contract lives in `docs/general_engine.md`.

A component passes the **line-rate test** when it moves one transfer on every clock inside the active data span: `gaps == 0`, `stalls == 0`, `span == beats`, and `bpc == width_bits / 8`.
A component passes the **general engine floor** when its internal stream reaches at least 10 GB/s at 250 MHz. A 64-bit stream reaches 2.0 GB/s at 250 MHz. A 512-bit stream reaches 16 GB/s at 250 MHz.

`GB/s at 250 MHz = bytes per clock * 0.25`.

## Backlog: baseline measurements before redesign

| Component | Interface width | Line rate at 100 % | Measured bytes per clock | Measured GB/s at 250 MHz | Line-rate result | General floor | Evidence |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| `stream_sched` HP read/write | 64 bit | 8.000 B/clk | 8.000 | 2.000 per port | PASS in standalone bench: 7 active ports, `wasted 0`, `bubbles 0` | External HP port | `tb_stream_sched`, `tb_stream_mon` |
| `rec_axi_wr` | 64 bit | 8.000 B/clk | 8.000 data-span | 2.000 | PASS: 1536 beats, span 1536, bubbles 0 | Port wrapper | `tb_rec_stream_rate` |
| `rec_axi_rd` | 64 bit | 8.000 B/clk | 8.000 data-span | 2.000 | PASS: 2048 beats, span 2048, bubbles 0, consumer gaps 0 | Port wrapper | `tb_rec_stream_rate` |
| `rec_wr_dual` aggregate | 128 bit | 16.000 B/clk | 16.000 data-span | 4.000 | PASS: both spans 1536, bubbles 0, producer stalls 0 | Below 10 GB/s | `tb_rec_wr_dual` |
| `rec_rd_dual` aggregate | 128 bit | 16.000 B/clk | 16.000 data-span | 4.000 | PASS: both spans 2048, bubbles 0, take spans 2017 | Below 10 GB/s | `tb_rec_rd_dual` |
| `weight_axi_rd` | 64 bit | 8.000 B/clk | 8.000 data-span | 2.000 | PASS: 4096 beats, span 4096, bubbles 0 | Port wrapper | `tb_weight_rate` |
| `weight_merge3` aggregate | 192 bit | 24.000 B/clk | 24.000 data-span | 6.000 | PASS: 512 tuples, span 512, bubbles 0 | Below 10 GB/s | `tb_weight_rate` |
| `stream_rd_arb2` | 64 bit | 8.000 B/clk | 8.000 data-span | 2.000 | PASS: handoff span 8, long span 512, bubbles 0 | Port wrapper | `tb_stream_rd_arb2` |
| `tile_reencode` forward tile codec | 72 bit | 9.000 B/clk | 0.240 | 0.060 | **FAIL**: 16 beats, span 601, gaps 585, stalls 270 | **FAIL** | `tb_rate_codec` |
| `opt_vpow` request stream | 56 bit | 7.000 B/clk | 7.000 | 1.750 | PASS: 10000 beats, span 10000, gaps 0, fixed latency 8 clocks | **FAIL** | `tb_rate_vpow` |
| `out_path64` block stream | 784 bit | 98.000 B/clk | 98.000 | 24.500 | PASS: 1024 beats, span 1024, gaps 0, one row every 4 clocks, fixed latency 2 clocks | PASS | `tb_rate_out_path64` |
| `collector_pipe64` block stream | 73 bit | 9.125 B/clk | 9.125 | 2.281 | PASS: 1024 blocks, span 1024, gaps 0, block order exact, fixed latency 16 clocks | **FAIL** | `tb_rate_collector64` |
| `out_stream` 64-bit stream | 64 bit | 8.000 B/clk | 6.741 | 1.685 | **FAIL**: 8192 beats, span 9722, gaps 1530, internal stalls 0 | **FAIL** | `tb_rate_out_stream` |
| `out_stream512` wide stream (new) | 512 bit | 64.000 B/clk | 64.000 | 16.000 | PASS: 1024 beats, span 1024, gaps 0, data and final marker exact, stalls 0 | PASS | `tb_rate_out_stream512` |
| `lane_array64` accumulator stream | 3072 bit | 384.000 B/clk | 384.000 | 96.000 | PASS: 512 blocks, span 512, gaps 0, fixed latency 8 clocks | PASS | `tb_rate_lane_array64` |
| `pack_unpack3` tuple stream | 192 bit | 24.000 B/clk | 24.000 | 6.000 | PASS: 768 cycles, span 768, gaps 0, 2048 records, source stalls 0 | **FAIL** | `tb_rate_pack_unpack3` |
| `opt_vpow_dual` paired request stream | 84 bit output | 10.500 B/clk | 10.500 | 2.625 | PASS: 10000 beats, span 10000, gaps 0, both signs match two `opt_vpow` references, fixed latency 8 clocks | **FAIL** | `tb_rate_vpow_dual` |
| `opt_shift_pipe` shift stream | 68 bit output | 8.500 B/clk | 8.500 | 2.125 | PASS: 10000 beats, span 10000, gaps 0, fixed latency 3 clocks | **FAIL** | `tb_rate_shift_pipe` |
| `acc_store64` read + write | 3072 bit each direction | 384.000 B/clk each | 384.000 | 96.000 | PASS: 512 reads, span 512, gaps 0; write runs at same rate every clock | PASS | `tb_rate_acc_store` |

`tile_reencode` baseline from `tb_rate_codec` at 250 MHz:

- 16 input records of 72 bits.
- 16 output records of 72 bits.
- Output data span 601 clocks, 585 gap clocks.
- Source stall cycles 270.
- Total start-to-done clocks 1030.
- Data-span rate 0.240 bytes per clock = 0.060 GB/s at 250 MHz.
- Line rate 9.000 bytes per clock = 2.250 GB/s at 250 MHz.

The current `tile_reencode` walks one scalar value per clock inside a serial state machine. It fails the line-rate test and the general engine floor. It needs a streaming tile codec design before integration.

`out_stream512` OOC synthesis at the 8.000 ns probe: **1,429 LUT, 4,235 FF, 0 DSP, 0 BRAM, 4.674 ns / 4 levels**. The path is short; one output register can remove the remaining 4.000 ns gap.

`opt_vpow_dual` OOC synthesis at the 8.000 ns probe: **2,016 LUT, 370 FF, 0 DSP, 2 BRAM, 21.234 ns / 30 levels**. Two write-through `exp2_neg` paths make the combinational path long and the block too large for direct replication to 10 GB/s. A general optimizer vector unit needs a shared or banked design, not eight copies of this block.

`exp2_neg_pipe` passes **10,000 exact-match checks** against the combinational `exp2_neg`. OOC at the 8.000 ns probe: **470 LUT, 720 FF, 0 DSP, 2 BRAM, 4.959 ns / 9 levels**. The worst path is now the 33-bit subtract `t1 - t0` (8 CARRY4 cells). It meets 8.000 ns and misses 4.000 ns by 0.959 ns; the measured fix is to split that subtract into low-16 and high-17 halves with a registered borrow.

`stream_top` integration passes `tb_stream_top` with **207 checks** and zero bubbles on every active physical port in three phases:

- Full engine weight load: 255 tiles, weight readers 0, 1 and 2 on HP3, HP0 and HP1. Each port transfers **1530 beats, span 1530, bubbles 0**.
- Record read pair: 256 records, channel 0 on HP2 and channel 1 on HP3. Each port transfers **4096 beats, span 4096, bubbles 0**.
- All four ports together: record pair (4096 beats per channel), DMA activation read (64 beats) and a 4-tile weight load (24 beats per weight port). Per-port beats/spans are HP0 88, HP1 24, HP2 4096, HP3 4120, all with **bubbles 0**; all four ports overlap for 24 clocks.

The wrapper test found and fixed one fault in `weight_axi_rd`: an AR handshake and an R-last beat can occur on the same clock. Two separate assignments to `out_q` hid one update, so the reader closed early at the first burst boundary under zero-wait memory. One combined case update now counts both events.

## Components with no rate bench yet

These components need a Phase 1 bench and a ledger row:

- `tile_reencode` decode path and `tile_encode` encode path.
- `payload_quant` and `scale_snap`.
- `softmax_compact`.
- `opt_shift_fast`, `opt_bitlen_fast`, `opt_mul_low4`, `opt_compact`.
- `lane_feeder`.
- `out_stream` block path and request overlap (the new `out_stream512` passes; integration into the top is pending).
- `axis_block_asm` beat input: a 4096-beat DMA stream through the module showed 1,575 input stall cycles because a 17-byte block boundary that falls inside an 8-byte beat forces a beat bubble. Add a continuous-beat rate test and remove the bubble with an extra beat slot.

Each bench uses the continuous source and sink rule from `docs/general_engine.md` and prints one `RATE` line.
