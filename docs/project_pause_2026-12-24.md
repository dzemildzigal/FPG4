# Project pause: 100 MHz baseline and resume point (2026-12-24)

FPG4 pauses for product and marketing work. This note preserves the working
baseline and the exact resume point.

## What worked at 100 MHz

The 100 MHz board work produced two working results.

### 64-lane inference

- Bitstream: `build_l64v` (2026-12-18).
- Result: **120,000 of 120,000 MNIST test logits exact**, 96.73 % accuracy.
- Wall time: **0.562 s for 10,000 images**; 70.55 microseconds per 16-image batch.
- Build: **+0.062 ns worst slack at 100 MHz**, 50,191 LUT (94.34 %), 38,740 FF,
  138 BRAM tiles, 0 DSP.
- Weight load rate: 1.738 GB/s in the full run; whole-run weight rate 0.465 GB/s
  because read-out, encoder, and load do not fully overlap.

### Two-layer training bring-up

- Bitstream: LANES = 4, md5 `23427cc2f1b72e4881461a628e5009fa` (2026-12-19).
- Result: **one full two-layer training step exact**: 1660 checks, 8 window
  requests, 2048 values, 768 dW words, 0.17 s.
- Optimizer and softmax staging pass their board checks.
- Build: **+0.120 ns worst slack at 100 MHz**, 41,560 LUT (78.12 %), 46,252 FF,
  78 BRAM tiles, 0 DSP.

This training result is a bring-up baseline. The LANES = 4 build serializes the
optimizer, softmax, and encoder. It is not the final 64-lane streaming training
pipeline, and the 64-lane training path is not on the board yet.

## Current RTL state at pause

The later streaming general-engine work is in the repository and is not on the
board.

- Full default RTL gate: **162 benches pass, 0 failures** (`full_gate_fix4`).
- General engine contract: `docs/general_engine.md`.
- Standalone wide blocks close the 4.000 ns out-of-context probe and their rate
  benches: `opt_stream`, `softmax_row_stream`, `collector_row64`,
  `out_path_row64`, `tile_encode_wide`, `tile_reencode_wide`,
  `weight_reencode_loader_wide`, `stream_sched`, `stream_mon`.
- The streaming top (`stream_top`) is **not timing closed and not board
  validated**. The last synthesis measured 7.898 ns, 500 failing endpoints at
  4.000 ns, and 56,901 LUT.
- Area blocker: the standalone wide blocks total 146,790 LUT before the lane
  array enters. The xc7z020 limit is 53,200 LUT, 106,400 FF, 140 BRAM tiles, and
  0 DSP. See `docs/area_budget.md`.

## Resume point

Continue from `docs/area_budget.md`.

1. Choose the shared reconfigurable compute engine path (recommended) or relax
   a hard rule: DSP use, lane/stream width, or one-bitstream requirement.
2. Measure the submodule area of `opt_stream` and `softmax_row_stream`.
3. Design the shared arithmetic and storage array, then connect the wide path end
   to end.
4. Re-run exactness gates, 4.000 ns OOC probes, place and route, one bitstream,
   and board measurements.

The 100 MHz LANES = 4 training bring-up and the 64-lane inference build stay as
regression evidence for the arithmetic and board flow.
