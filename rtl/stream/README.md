# rtl/stream

This folder translates between DDR or AXI-Stream bytes and 72-bit blocks.

| File | Role |
|-|-|
| `axis_gearbox.sv`, `axis_block_asm.sv`, `dma_bridge.sv` | Convert stream bytes into block records for the tile memory. |
| `pack_unpack.sv`, `pack_unpack3.sv` | Pack and unpack serialised weight blocks for the streaming loader. |
| `tile_stream_in.sv` | Loads activation windows. |
| `weight_merge.sv`, `weight_merge3.sv` | Merge weight streams from one or three AXI ports. |
| `out_path.sv` | Adds bias, saturates, and applies ReLU. Wide builds use four shared 48-bit paths over `LANES/4` clocks and send four lanes per group. |
| `out_stream.sv` | Sends read-out answers on AXI-Stream and keeps the next-address request in flight. |

A block is 72 bits in memory: 16 payload codes and one scale. The old stream format used 17 bytes; packed blocks use 9 bytes.
