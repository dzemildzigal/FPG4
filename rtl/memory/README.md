# rtl/memory

This folder holds the on-chip tile memories.

| File | Role |
|-|-|
| `tile_mem.sv` | One tile memory with one write port and one read port. |
| `tile_mem_bank4.sv`, `tile_mem_bank5.sv` | Multi-read-port copies of a tile memory for parallel lanes. |
| `tile_bank16.sv` | 16x16 tile store in 16 banks. One row read takes one bank; one column read takes one nibble from each bank. |

A tile is the unit the lanes consume. The 16-bank layout makes the training transpose free: the encoder writes values once, and row or column reads both take one clock. The store has one write port. A DMA write wins a tie with an encoder write because host data cannot be resent.
