# rtl/encoder

This folder turns integer answers into 72-bit block records for the next layer.

| File | Role |
|-|-|
| `collector.sv` | Narrow collector: gathers answers into one block of 16 and tracks the maximum magnitude. |
| `collector_wide.sv` | Wide collector for `LANES >= 16`. Two bank sets for ping-pong capture while the encoder works. |
| `amax16.sv`, `amax16p.sv` | Block maximum, serial and pipelined forms. |
| `enc_block.sv` | Quantises 16 answers into payloads and one scale code. |
| `enc_share.sv` | Shared encoder and maximum unit for wide builds. |
| `tile_encode.sv` | Encodes tensor tiles into the 16-bank tile store. |
| `tile_reencode.sv` | Re-encodes tiles for the backward pass. |

One encoder serves the whole engine. The feed offers one block every 28 clocks and the encoder takes about 21 clocks, so the shared encoder keeps up.
