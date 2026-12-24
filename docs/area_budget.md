# Area budget and integration blocker

This note records the measured area of the current blocks against the xc7z020 limit.
The limit is **53,200 LUT, 106,400 FF, 140 BRAM tiles, 0 DSP**.

## Measured blocks

| Block | Run | LUT | FF | BRAM tiles | Probe |
| --- | --- | ---: | ---: | ---: | --- |
| `engine_top_s2` narrow datapath | `int25` | 50,433 | 55,107 | 128 | 7.874 ns at 8 ns |
| `engine_top_s2` `u_lanes` only | `int25brk` | 31,856 | 30,863 | 0 | inside `int25` |
| `stream_top` narrow datapath | `st1` | 56,901 | 59,907 | 130 | 7.898 ns, 500 failing |
| `opt_stream` (weight, N8 = 2) | `strm26` | 52,972 | 106,307 | 19 | 3.958 ns |
| `softmax_row_stream` (N = 10) | `smstr7` | 26,851 | 32,547 | 24 | 3.974 ns |
| `collector_row64` (`HAS_EXT = 0`) | `crowx` | 20,387 | 36,884 | 0 | 3.749 ns |
| `tile_encode_wide` | `tencpq` | 15,595 | 16,751 | 12 | 3.749 ns |
| `tile_reencode_wide` | `widemm` | 13,665 | 31,865 | 0 | 3.749 ns |
| `weight_reencode_loader_wide` | `wrlw7` | 14,247 | 34,202 | 0 | 3.749 ns |
| `out_path_row64` | `row1` | 3,073 | 3,146 | 0 | 3.158 ns |
| `stream_sched` | `sch9` | 724 | 1,772 | 0 | 3.686 ns |
| `stream_mon` | `mon6` | 107 | 424 | 0 | 3.287 ns |

## Why the current blocks cannot enter one top level

The six new wide blocks alone total **146,790 LUT**:

```
opt_stream                  52,972
softmax_row_stream          26,851
collector_row64             20,387
tile_encode_wide            15,595
weight_reencode_loader_wide 14,247
tile_reencode_wide          13,665
out_path_row64               3,073
```

This is **2.76 times the device LUT limit** before the lane array, memory, DMA,
control, and stream blocks enter.

The same problem exists for flip-flops and BRAM:

- `opt_stream` alone uses 106,307 FF, leaving 93 FF in the whole device.
- `opt_stream` plus `softmax_row_stream` use **138,854 FF**, 30.5 % over the device FF limit.
- BRAM: `int25` uses 128 tiles, `softmax_row_stream` uses 24, `opt_stream` uses 19,
  and `tile_encode_wide` uses 12. The sum is 183 tiles before removing the narrow
  blocks they replace. The limit is 140 tiles.

A naive integration of the wide blocks into the current engine top would use about
**173,000 LUT** at the current block sizes. That is **3.25 times the device limit**.

## What this means for the plan

The Phase 1 rule that every block meets its rate contract and the 4.000 ns probe
is met by the blocks listed above. That is not enough for Phase 5. The plan also
requires one bitstream inside the xc7z020.

The current standalone block approach cannot reach that limit. The blocks share
no arithmetic, register storage, or table storage. The valid paths are:

1. **Shared reconfigurable compute engine.** Run GEMM, softmax, and the optimizer
   chain on one physical arithmetic and storage array with mode-controlled
   wiring. This matches the plan text that one elementwise engine handles the
   optimizer chain and softmax. It requires a new shared datapath design; the
   existing standalone blocks are reference models and verified helpers.
2. **Phase-separated bitstreams.** Keep separate modules in separate bitstreams
   and reload the PL between phases. This contradicts the one-bitstream rule and
   adds reconfiguration time to the step.
3. **Relax a hard rule.** Reduce lanes or stream width, allow DSPs, or raise the
   device limit. Each choice changes the agreed contract.

## Decision needed before integration

Building the shared compute engine is the only option that keeps the current
contract. It needs a concrete design pass with these steps:

- measure the arithmetic and register cost inside `opt_stream` and
  `softmax_row_stream` by submodule;
- choose the shared multiply, shift, log, exp, divide, and accumulator resources;
- define mode switching between GEMM, elementwise/softmax, and optimizer jobs;
- keep the 4.000 ns probe and the 512-bit / 1024-bit interface rates per mode;
- re-run the full exactness gate after the shared path replaces the standalone
  path.

Until this design exists, integrating the current standalone blocks into
`stream_top` cannot meet the xc7z020 limits.
