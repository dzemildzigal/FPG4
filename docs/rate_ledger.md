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
| `axis_block_asm` beat assembler | 64 bit input | 8.000 B/clk | 8.000 input-span | 2.000 | PASS: continuous phase 85 beats, span 85, gaps 0, stalls 0; BEAT=4 gives 170/170 | DDR port boundary | `tb_axis_block_asm` |
| `tile_reencode` legacy forward tile codec (superseded) | 72 bit | 9.000 B/clk | 0.240 | 0.060 | **FAIL**: 16 beats, span 601, gaps 585, stalls 270 | **FAIL** | `tb_rate_codec` |
| `opt_vpow` request stream | 56 bit | 7.000 B/clk | 7.000 | 1.750 | PASS: 10000 beats, span 10000, gaps 0, fixed latency 8 clocks | **FAIL** | `tb_rate_vpow` |
| `v_pow_half` sixteen-lane half-power record stream | 672 bit output | 84.000 B/clk | 84.000 | 21.000 | PASS: 10000 records, span 10000, gaps 0, stalls 0, every lane matches `opt_vpow`, fixed latency 8 clocks; the mantissa is registered so continuous records align with `valid` | **PASS** | `tb_rate_v_pow_half`, `tb_v_pow_half` |
| `out_path64` block stream | 784 bit | 98.000 B/clk | 98.000 | 24.500 | PASS: 1024 beats, span 1024, gaps 0, one row every 4 clocks, fixed latency 2 clocks | PASS | `tb_rate_out_path64` |
| `collector_pipe64` block stream | 73 bit | 9.125 B/clk | 9.125 | 2.281 | PASS: 1024 blocks, span 1024, gaps 0, block order exact, fixed latency 24 clocks | **FAIL** | `tb_rate_collector64` |
| `enc_block_pipe` block encoder stream | 73 bit output | 9.125 B/clk | 9.125 | 2.281 | PASS line rate: 10000 blocks, span 10000, gaps 0, payload/scale/clip exact, fixed latency 17 clocks | **FAIL** floor, four blocks make the 512-bit row | `tb_rate_enc_block_pipe` |
| `collector_row64` four-block row stream (new) | 512 bit output | 64.000 B/clk | 64.000 | 16.000 | PASS: 10000 beats, span 10000, gaps 0, stalls 0, four 16-value blocks match references, fixed latency 24 clocks | **PASS** | `tb_rate_collector_row` |
| `lane_feeder` four-lane operand feed (new) | 576 bit output | 72.000 B/clk | 72.000 | 18.000 | PASS: 10000 beats, span 10000, gaps 0, stalls 0, every lane matches the registered store answer | **PASS** | `tb_rate_lane_feeder`, `tb_lane_feeder` |
| `tile_codec_wide` streaming tile re-encode (new) | 1032 bit output (1024 payload + 8 scale) | 129.000 B/clk | 129.000 | 32.250 | PASS: 10000 beats, span 10000, gaps 0, stalls 0; 12 fixture tiles and 10 random tiles match legacy `tile_reencode`, fixed latency 34 clocks | **PASS** | `tb_rate_codec_wide`, `tb_tile_reencode_wide`, `tb_tile_reencode_wide_diff` |
| `weight_reencode_loader_wide` streaming weight loader (new) | 1152 bit tile output (16x72) | 144.000 B/clk | 144.000 | 36.000 | PASS: 10000 tiles, span 10000, gaps 0, stalls 0; 10 fixture tiles and 323 checks match legacy route and data, fixed latency 34 clocks | **PASS** | `tb_rate_weight_reencode_loader_wide`, `tb_weight_reencode_loader_wide` |
| `tile_encode_wide` streaming tile encoder (new) | 332 bit output (256 payload + 64 mask + 8 scale + 4 clip) | 41.500 B/clk | 41.500 | 10.375 | PASS: 10000 beats, span 10000, gaps 0, stalls 0; 40 fixture tiles and 12 random differential tiles match legacy `tile_encode`, fixed latency 31 clocks | **PASS** | `tb_rate_tile_encode_wide`, `tb_tile_encode_wide`, `tb_tile_encode_wide_diff` |
| `out_stream` 64-bit stream | 64 bit | 8.000 B/clk | 6.741 | 1.685 | **FAIL**: 8192 beats, span 9722, gaps 1530, internal stalls 0 | **FAIL** | `tb_rate_out_stream` |
| `out_stream512` wide stream (new) | 512 bit | 64.000 B/clk | 64.000 | 16.000 | PASS: 1024 beats, span 1024, gaps 0, data and final marker exact, stalls 0; integrated in `engine_top_s2` for LANES=64 | PASS | `tb_rate_out_stream512`, `tb_stream_model_l64_s2` |
| `out_stream_wide` 64-bit result port | 64 bit | 8.000 B/clk | 8.000 input-span | 2.000 | PASS: 2048 beats, span 2048, gaps 0, lane order exact, final marker once | DDR port boundary | `tb_out_stream_wide` |
| `lane_array64` accumulator stream | 3072 bit | 384.000 B/clk | 384.000 | 96.000 | PASS: 512 blocks, span 512, gaps 0, fixed latency 8 clocks | PASS | `tb_rate_lane_array64` |
| `pack_unpack3` tuple stream | 192 bit | 24.000 B/clk | 24.000 | 6.000 | PASS: 768 cycles, span 768, gaps 0, 2048 records, source stalls 0 | **FAIL** | `tb_rate_pack_unpack3` |
| `opt_vpow_dual` paired request stream | 84 bit output | 10.500 B/clk | 10.500 | 2.625 | PASS: 10000 beats, span 10000, gaps 0, both signs match two `opt_vpow` references, fixed latency 21 clocks | **FAIL** | `tb_rate_vpow_dual` |
| `opt_vpow_bank` six-lane paired stream | 504 bit output | 63.000 B/clk | 63.000 | 15.750 | PASS: 10000 beats, span 10000, gaps 0, six lanes match twelve `opt_vpow` references, fixed latency 21 clocks | **PASS** | `tb_rate_vpow_bank` |
| `opt_shift_pipe` shift stream | 68 bit output | 8.500 B/clk | 8.500 | 2.125 | PASS: 10000 beats, span 10000, gaps 0, fixed latency 6 clocks | **FAIL** floor | `tb_rate_shift_pipe` |
| `opt_mul_low4` narrow multiply stream | 100 bit output | 12.500 B/clk | 12.500 | 3.125 | PASS line rate: 10000 beats, span 10000, gaps 0, stalls 0, exact product and tag, fixed latency 9 clocks | **FAIL** floor, scalar helper | `tb_rate_mul_low4` |
| `opt_shift_bank` eight-lane shift stream | 544 bit output | 68.000 B/clk | 68.000 | 17.000 | PASS: 10000 beats, span 10000, gaps 0, eight lanes match parallel references, fixed latency 5 clocks | **PASS** | `tb_rate_shift_bank` |
| `acc_store64` read + write | 3072 bit each direction | 384.000 B/clk each | 384.000 | 96.000 | PASS: 512 reads, span 512, gaps 0; write runs at same rate every clock | PASS | `tb_rate_acc_store` |
| `dma_fold_core` result writer (integrated HP1) | 64 bit | 8.000 B/clk | 8.000 | 2.000 | PASS: 1024 beats, span 1024, bubbles 0 in `stream_top` write phase; `tb_dma_fold` 926 checks | DDR port boundary | `tb_dma_fold`, `tb_stream_top` |
| `log2_q24` scalar logarithm | 32 bit output | 4.000 B/clk | 4.000 | 1.000 | PASS line rate: 10000 beats, span 10000, gaps 0, fixed latency 7 clocks | **FAIL** floor | `tb_rate_exp2_log2`, `tb_log2` |
| `exp2_neg_pipe` scalar exponential | 31 bit output | 3.875 B/clk | 3.875 | 0.969 | PASS line rate: 10000 beats, span 10000, gaps 0, exact match, fixed latency 10 clocks | **FAIL** floor | `tb_rate_exp2_log2`, `tb_exp2_neg_pipe` |
| `payload_quant` scalar quantiser | 6 bit output | 0.750 B/clk | 0.750 | 0.188 | PASS line rate: 10000 beats, span 10000, gaps 0, value and flags exact, fixed latency 6 clocks | Scalar helper, replicated per block | `tb_rate_payload_quant` |
| `scale_snap` scalar scale chooser | 8 bit output | 1.000 B/clk | 1.000 | 0.250 | PASS line rate: 10000 beats, span 10000, gaps 0, code exact, fixed latency 8 clocks | Scalar helper, shared per tile/block | `tb_rate_scale_snap` |

`collector_row64` runs four `collector_pipe64` instances in parallel, one per 16-value block of a 64-lane row, and emits one 512-bit row vector every clock. Bits 0..291 hold four 73-bit block records: payload codes [63:0], scale [71:64], clip [72] at bit `b*73` for block `b`; bits 292..511 are zero. Measured: **10,000 beats, span 10,000, gaps 0, stalls 0, 64.000 B/clk = 16.000 GB/s at 250 MHz**, fixed latency **24 clocks** (`tb_rate_collector_row`). The row vector meets the 512-bit plan row and the 10 GB/s general floor.

The encoder path was retimed across several OOC syntheses of `collector_row64`:

- baseline `crow`: **18,236 LUT, 41,289 FF, 0 DSP, 0 BRAM, 6.427 ns / 6 levels**. The critical path was the shift-control net fanning out to sixteen quantisers.
- `sft_rep` (`keep`) and `max_fanout` experiments failed to improve the path (`crow2` 6.427 ns / 6 levels, `crow3` 6.875 ns / 8 levels) and were reverted.
- `norm_window` replaced the six-stage 2:1 barrel shift with three 2-bit 4-way stages, and the left shift with two 4-way stages (`crow5` 16,679 LUT). Splitting `scale_snap` stage two moved the path to payload quantiser (`crow6` 6.135 ns / 5 levels) and then to encoder stage B (`crow10` 5.174 ns / 4 levels).
- `scale_snap` gained an input register and moved the zero-block detect onto the registered amax (`crow13` 4.758 ns / 4 levels).
- `norm_window` gained `PIPE = 2` for `payload_quant` (registering the second right-shift stage and the first left-shift stage) and `PIPE = 1` for `scale_snap`; encoder stage B split into scale register, raw shift register, and clamp/decode register.
- final **`crow14`**: **22,043 LUT, 49,478 FF, 0 DSP, 0 BRAM, 3.749 ns / 3 levels**, which meets the 4.000 ns probe with **0.251 ns** margin. Latency grew from 15 to 24 clocks; the rate stayed at **one row per clock = 16.000 GB/s** with zero gaps and zero stalls.
- area pass **`crowopt`**: **22,057 LUT, 36,884 FF, 0 DSP, 0 BRAM, 3.749 ns / 3 levels**. Two changes: one shared three-stage threshold pack per block replaces 80 per-quantiser threshold registers, and the four value-pipeline stages inside each block move into a four-clock extension of the encoder value delay line (`PRE_DELAY=4`). This saves **12,570 FF** with **+14 LUT** and no timing loss. The value delay line still uses one SRL LUT per bit at depth 12. `tb_collector_pipe64`, `tb_enc_block_pipe`, `tb_payload_quant`, `tb_rate_collector_row`, and `tb_rate_collector64` all pass.
- area pass **`crowx`**: **20,387 LUT, 36,884 FF, 0 DSP, 0 BRAM, 3.749 ns / 3 levels**. The row wrapper sets `HAS_EXT=0`, so the four blocks contain no external-block input muxes or external delay registers. This removes another **1,670 LUT** with the same FF count, the same 24-clock latency, and the same 16.000 GB/s rate.

`tile_reencode` baseline from `tb_rate_codec` at 250 MHz:

- 16 input records of 72 bits.
- 16 output records of 72 bits.
- Output data span 601 clocks, 585 gap clocks.
- Source stall cycles 270.
- Total start-to-done clocks 1030.
- Data-span rate 0.240 bytes per clock = 0.060 GB/s at 250 MHz.
- Line rate 9.000 bytes per clock = 2.250 GB/s at 250 MHz.

The current `tile_reencode` walks one scalar value per clock inside a serial state machine. It fails the line-rate test and the general engine floor. It needs a streaming tile codec design before integration.

`tile_codec_wide` replaces the serial 0.060 GB/s `tile_reencode` with one full 16 by 16 TILE16 tile per clock. Each row has one scale code and eight possible magnitudes, so the codec builds an eight-entry decode table and an eight-entry encode map per row. It carries the tile maximum as a 13-bit `{P, norm}` key, uses one shared `scale_snap`, and converts each decision compare `m * 2^d > b` into `m > floor(b / 2^d)` or a capped `m > b * 2^(-d)`. Measured: **10,000 beats, span 10,000, gaps 0, stalls 0, 129.000 B/clk = 32.250 GB/s at 250 MHz**, fixed latency **34 clocks** (`tb_rate_codec_wide`). `tb_tile_reencode_wide` checks 12 tiles with 218 checks; `tb_tile_reencode_wide_diff` checks 10 random tiles with 200 checks against the legacy `tile_reencode`. Decoded values in the differential bench stay inside the signed 48-bit accumulator range.

The wide codec was retimed across seven OOC syntheses:

- `wide1`: **23,199 LUT, 9,098 FF, 0 DSP, 0 BRAM, 10.420 ns / 13 levels**.
- `wide2`: **27,057 LUT, 11,692 FF, 9.395 ns / 11 levels**. Row decode split into six register stages.
- `wide3`: **26,497 LUT, 11,963 FF, 6.563 ns / 8 levels**. Maximum tree split to one 13-bit key compare per clock.
- `wide4`: **14,955 LUT, 14,900 FF, 5.570 ns / 8 levels**. Threshold-form compare replaced the 14/15-bit `mpas` comparator.
- `wide5`: **15,961 LUT, 15,109 FF, 6.571 ns / 7 levels**. Shift-difference stage split into raw, clamp, and delta stages.
- `wide6`: **15,339 LUT, 16,259 FF, 4.869 ns / 4 levels**. Maximum-code tree split into four levels; row shift metadata added.
- final `wide7`: **14,449 LUT, 15,401 FF, 0 DSP, 0 BRAM, 3.749 ns / 3 levels**, which meets the 4.000 ns probe with **0.251 ns** margin. The rate stays at 32.250 GB/s with zero gaps and zero stalls.
- `widemm`: **13,665 LUT, 31,865 FF, 0 DSP, 0 BRAM, 3.749 ns / 3 levels**. The 896-bit per-row threshold tables (`mtab`) now stay in flip-flops instead of shift-register LUT memory (`shreg_extract = "no"`). This removes **784 LUTs** of shift-register memory and adds **16,464 FF**. The rate stays at 32.250 GB/s with zero gaps and zero stalls; 12 fixture tiles, 10 random tiles and 5 rate checks pass. This is the current mapping: LUT is the binding resource under `int25` (50,433 of 53,200), while FF has headroom (55,107 of 106,400 before this block).

`tile_reencode_wide` is not yet connected to `stage2_core` or `weight_reencode_loader`; the legacy `tile_reencode` still serves those blocks until integration.

`weight_reencode_loader_wide` is the integration wrapper for the wide tile codec. It accepts one full 1152-bit forward tile per clock, sends it through `tile_reencode_wide`, and writes all sixteen 72-bit output records of one tile in parallel on the output clock. For LANES >= 16 the sixteen records map to sixteen distinct lanes. Measured: **10,000 tiles, span 10,000, gaps 0, stalls 0**, **144.000 B/clk = 36.000 GB/s**, fixed latency **34 clocks**. `tb_weight_reencode_loader_wide` checks 10 fixture tiles and 323 checks; the route and payload match the legacy loader fixture. OOC synthesis `wrlw7` with the current flip-flop table mapping and nested group/block countdowns: **14,247 LUT / 34,202 FF / 0 BRAM / 0 DSP**, worst path **3.749 ns / 3 levels** at the 4.000 ns probe; the wrapper adds **582 LUT and 2,337 FF** over `tile_reencode_wide` `widemm`. The countdown rewrite removes the 16×16 tile-count multiplier and two 32-bit total counters and saves **361 LUT** over `wrlw5` (14,608 LUT). The earlier `wrlw4` run measured 15,469 LUT / 16,134 FF with the `wide7` table mapping. The lane map is static: each lane uses a fixed payload slice, one shared address, and a lane-band compare on `g_addr_q`; a registered `last_g_q` flag and a registered `in_active_q` flag keep the control paths short.

`tile_encode_wide` replaces the serial two-pass `tile_encode` (~80 clocks per 16 by 16 tile) with a streaming encoder. It accepts four columns of a tile per clock (64 signed 40-bit integers, 2560 bits per input beat) and emits four 72-bit records per clock: 256 payload bits, 64 rectifier mask bits, one 8-bit tile scale and four clip bits, for **332 bits per clock = 41.500 B/clk = 10.375 GB/s at 250 MHz**. It computes the tile maximum through a 64-value tree, uses one shared `scale_snap`, forms the shared normalized threshold packs once per tile from `N = 4 + scale[1:0]`, and sends the 64 delayed magnitudes and signs through 64 `payload_quant` units with shared threshold packs. The quantiser path is the same 8-bit normalized-window rule that `collector_row64` uses: no 40-bit threshold shifter or comparator pair is built. Measured: **10,000 beats, span 10,000, gaps 0, stalls 0**, fixed latency **31 clocks** (`tb_rate_tile_encode_wide`). `tb_tile_encode_wide` checks 40 fixture tiles (160 beats, 964 checks); `tb_tile_encode_wide_diff` checks 12 random tiles (48 beats, 290 checks) against legacy `tile_encode`.

The raw magnitude and sign delay line is a 32-entry circular memory (`2624 bits wide`, synchronous read plus output register) instead of a 56,000-FF shift register. OOC synthesis trail at the 8.000 ns probe:

- `tenc1`: **16,414 LUT, 17,652 FF, 0 DSP, 37 BRAM, 5.607 ns / 7 levels**; worst path `r9p_d[7]` to `s10_sft` (shift subtract plus clamp).
- `tenc2`: **16,362 LUT, 17,670 FF, 0 DSP, 37 BRAM, 4.453 ns / 6 levels**; split raw shift from clamp. Worst path BRAM clock-to-out to `q1_clip`.
- `tenc3`: **16,602 LUT, 17,675 FF, 0 DSP, 37 BRAM, 4.416 ns / 4 levels**; added memory-read output register and matching threshold register. Worst path `s11_sft` to `s12_thr[6][10]` (threshold high shift and saturation, 3.231 ns of route).
- `tenc4`: **16,428 LUT, 17,889 FF, 0 DSP, 37 BRAM cells (36 RAMB36 + 1 RAMB18), 3.749 ns / 3 levels**; split the threshold high shift pre-register (`s12a`) from the saturation select (`s12`) and removed the redundant threshold delay register. The block now closes the 4.000 ns probe with **0.251 ns** of positive slack; latency stays 29 clocks. The new worst path is inside `scale_snap` (`r_e` to `r_code`).
- delay-line area trade (`NBR36`): the raw delay word is 2624 bits wide for 24 clocks. BRAM width is 72 bits per RAMB36, so the full BRAM form needs 36.5 tiles. The RTL now splits the word into `NBR36` 72-bit BRAM lanes and a 24-deep SRL shift register for the remaining bits. Both paths keep the same 24-clock latency and timing stays at **3.749 ns / 3 levels**.
  - `tenc12` (default): **18,206 LUT, 19,494 FF, 0 DSP, 12 BRAM tiles**; removes 24.5 BRAM tiles for +1,778 LUT and +1,605 FF.
- `tencpq`: **15,595 LUT, 16,751 FF, 0 DSP, 12 BRAM tiles, 3.749 ns / 3 levels**; replaces the 64 wide 40-bit threshold comparators and their 40-bit threshold shifter with 64 `payload_quant` units that share one normalized threshold pack per tile. The block saves **2,611 LUT and 2,743 FF** against `tenc12`, and fixed latency becomes **31 clocks**. Both fixture and random differential benches still match legacy `tile_encode`.
  - `tenc0`: **19,026 LUT, 20,234 FF, 0 DSP, 0 BRAM**; removes all 36.5 BRAM tiles for +2,598 LUT and +2,345 FF.

`out_stream512` OOC synthesis at the 8.000 ns probe: **1,465 LUT, 4,753 FF, 0 DSP, 0 BRAM, 3.782 ns / 3 levels** (`os512r4`). The registered request decision, registered output beat and registered last-word flag cut the path from 4.674 ns / 4 levels to 3.782 ns / 3 levels, which closes the 4.000 ns target with 0.218 ns of positive slack.

`log2_q24` now has **seven clocks** of latency. It splits the mantissa shift into a multiple-of-four stage and a 0..3 stage. Each 17 by 4 multiply runs as two 17 by 2 partial products in stage five; stage six joins each pair into the 21-bit `p_lo` and `p_hi` values. The final stage uses one carry-save level plus one 32-bit adder. `log2_pair_rom` returns the 17-bit table increment (range 47,320 to 94,364) and the first table entry in one lookup. All consumers move their valid pipelines to seven clocks. `tb_log2` passes **586 vectors, 0 failures**. OOC synthesis (`log2x`): **348 LUT, 324 FF, 0 DSP, 2 BRAM, 3.692 ns / 10 levels**. The worst path is the final join; it closes 4.000 ns with **0.308 ns** of positive slack.

`opt_shift_fast` now has **four** pipeline stages: high shift, low shift plus round decision, two parallel 32-bit add halves with the carry predicted from the low half, and the final select plus left-shift bit reversal. `opt_shift_pipe` adds one input register stage before `opt_shift_fast` and delays valid and tag by five registers, so its fixed latency is **6 clocks**. `opt_compact` extends its metadata pipeline to five registers (`sh_md1` through `sh_md5`) to match. `opt_compact` synthesis after the multiplier split (`optcmp4`) measured **12,896 LUT, 9,462 FF, 0 DSP, 2 BRAM, 26.232 ns / 45 levels**; the earlier shift-only run (`optcmp3`) measured 13,044 LUT, 8,970 FF and 25.741 ns / 38 levels, down from 13,450 LUT, 8,149 FF and 29.775 ns / 49 levels. The current synthesis `optcmp57` measures **13,055 LUT, 12,111 FF, 0 DSP, 4 BRAM, 7.780 ns / 9 levels**, which meets the 8.000 ns probe with 0.213 ns of positive slack and 0 failing endpoints: the exponential now runs in `opt_vpow_pipe` (21 clocks, same arithmetic as `opt_vpow`), leading-bit counts are prepared in short states (`V1B/V1C`, `A0B/A0C`, `I1B/I1C`, `R0B/R0C`, `V5A`), the V5A stage is split into three register stages (`v5_tp*_w`, `v5b_*`, `v5c_*`), the I4 response path uses a three-stage pipeline (`i4p_*`, `i4s_*`, `i4t_*`), the `R0D` stage writes the `r1_*_w` arrays from a pipeline register, the multiplier decode computes the one-limb mode and limb count directly from the signed operand bits, the `B2` limit check compares the signed shifter value directly against a constant, and the bit-length split uses four parallel 16-bit nibble checks. The measured `opt_compact` latencies are **944 clocks weight, 553 clocks bias**. The remaining worst path is the shifter request mux from `cnt_reg` into `u_sh0/in_v_q_reg[2]` at 7.780 ns. `opt_mul_low4` is now three add/sign stages plus a split 8×8 partial-product stage; synthesis `mul7` measured **2,042 LUT, 1,209 FF, 0 DSP, 0 BRAM, 6.119 ns / 8 levels**, which meets the 8.000 ns probe with 1.906 ns of positive slack (earlier `mul5`: 2,260 LUT, 698 FF, 9.602 ns / 22 levels). Its narrow-request path takes one product per clock with fixed latency 9 clocks (`tb_rate_mul_low4`). The first `opt_shift_bank` synthesis (`shiftb`) failed 8.000 ns at **8.365 ns / 22 levels** with a 64-bit carry chain on the rounding add. After the split (`shiftb2`): **4,354 LUT, 2,541 FF, 0 DSP, 0 BRAM, 3.961 ns / 4 levels**, which is within the 4.000 ns probe. `opt_shift_bank` moves **544 bit per clock = 68.000 B/clk = 17.000 GB/s** over 10,000 continuous beats with 0 gaps and 0 stalls; with the input stage its fixed latency is **6 clocks**.

`opt_compact` now instantiates `opt_vpow_pipe`, the single-path form of the same pipeline: one input register, `log2_q24` (7 clocks), three registered key stages, and `exp2_neg_pipe` (10 clocks), fixed latency **21 clocks**, same bit-exact arithmetic as `opt_vpow`. `opt_vpow_dual` runs the two exponential paths through `exp2_neg_pipe`, registers the logarithm-to-key arithmetic across three stages, and has **21 clocks** of fixed latency. `tb_rate_vpow_dual` and `tb_rate_vpow_bank` pass **10,000 beats, span 10,000, gaps 0**. OOC synthesis (`vdual7`): **1,288 LUT, 1,946 FF, 0 DSP, 6 BRAM, 3.692 ns / 10 levels**. The worst path is the `log2_q24` final join; the block closes 4.000 ns with **0.308 ns** of positive slack. The six-lane bank (`vbank7`) gives **7,715 LUT, 11,573 FF, 0 DSP, 36 BRAM, 3.692 ns / 10 levels**; it reaches 15.750 GB/s at 250 MHz and also closes 4.000 ns.

`exp2_neg_pipe` passes **10,000 exact-match checks** against the combinational `exp2_neg`. OOC at the 8.000 ns probe: **483 LUT, 752 FF, 0 DSP, 2 BRAM, 3.391 ns / 3 levels** (`exp2p5`, latency 10 clocks). The ROM output now has a fabric copy register before the two-stage subtract; this closes 4.000 ns with 0.609 ns of positive slack.

`stream_top` integration passes `tb_stream_top` with **275 checks** and zero bubbles on every active physical port in four phases:

- Full engine weight load: 255 tiles, weight readers 0, 1 and 2 on HP3, HP0 and HP1. Each port transfers **1530 beats, span 1530, bubbles 0**.
- Record read pair: 256 records, channel 0 on HP2 and channel 1 on HP3. Each port transfers **4096 beats, span 4096, bubbles 0**.
- All four ports together: record pair (4096 beats per channel), full DMA activation read (4096 beats) and a 4-tile weight load (24 beats per weight port). Per-port beats/spans are HP0 4120, HP1 24, HP2 4096, HP3 4120, all with **bubbles 0**; all four ports overlap for 24 clocks.
- All three write clients together: DMA result write on HP1 (**1024 beats, span 1024, bubbles 0**), record write channel 0 on HP2 (**1536 beats, span 1536, bubbles 0**) and record write channel 1 on HP3 (**1536 beats, span 1536, bubbles 0**). No read traffic runs in this phase; producer stalls, overflow and AXI error are zero.

The wrapper test found and fixed three faults:

- `weight_axi_rd`: an AR handshake and an R-last beat can occur on the same clock. Two separate assignments to `out_q` hid one update, so the reader closed early at the first burst boundary under zero-wait memory. One combined case update now counts both events.
- `out_stream512`: the end-of-walk clear tested the packet-last marker instead of the last block of the walk, so a non-final layer never released the engine. The new `m_final_q` bit clears `active_q`; `m_last_q` still carries the packet marker.
- `dma_fold_core` result writer: the writer cleared `res_w_active_q` at every burst end and waited for the next AW before starting W again, giving a two-clock bubble between 64-beat bursts (30 bubbles over 1024 beats). The writer now holds one prefetched burst descriptor beside the active W burst and accepts the next AW while W streams; the write phase now has 0 bubbles.

The write-side phase also found that the bench memory model declared `awready` as an input and did not queue write bursts. The model now has a write-burst queue that accepts an AW on every clock and drains W beats with no gap between bursts; `tb_dma_fold` still passes its **926 checks** with the writer change.

## Stream assembly fault fixed (2026-12-22)

`axis_block_asm` kept one beat in use and one beat waiting, and dropped `s_axis_tready` whenever the 17-byte block boundary split an 8-byte beat. A full 4096-beat DMA read exposed 1,575 input stall clocks. The replacement keeps a 24-byte byte queue (20 bytes for BEAT=4): it appends each accepted beat, and when 17 bytes are present it moves the block to the output register and shifts the queue down by 17 in the same clock. `tb_axis_block_asm` now runs both widths (8 and 4 bytes per beat) and adds a continuous-rate phase with the sink always ready. Measured: BEAT=8 takes 85 beats in span 85 with 0 stalls and 8.000 B/clk; BEAT=4 takes 170 beats in span 170 with 0 stalls and 4.000 B/clk. The mixed phase in `tb_stream_top` now uses the full 4096-beat DMA stream and passes 207 checks with zero bubbles.

## Components with no rate bench yet

These components need a Phase 1 bench and a ledger row:

- `tile_encode` legacy encode path (superseded by `tile_encode_wide`; the wide tile encoder has its own rate bench).
- `softmax_compact`.
- `opt_shift_fast`, `opt_bitlen_fast`, `opt_compact`.
- `out_stream` block path and request overlap (the new `out_stream512` passes and is integrated in `engine_top_s2` for LANES=64; the old 64-bit `out_stream` stays on the narrow path).
- `axis_block_asm` beat input is now covered by `tb_axis_block_asm`: continuous phase has 0 stalls at both widths and `tb_stream_top` proves the full 4096-beat DMA stream through the integrated wrapper.

Each bench uses the continuous source and sink rule from `docs/general_engine.md` and prints one `RATE` line.
