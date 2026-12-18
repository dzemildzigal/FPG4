# rtl/registers

The only host-facing control path.

| File | Role |
|-|-|
| `axil_regs.sv` | AXI4-Lite register file for control, descriptors, counters, profiling, and training registers. |
| `desc_ram.sv` | Layer descriptor memory. |

The host writes descriptors, window data, bias, and control bits here. The host reads counters and status. The clear register uses limited fanout because one clear net with thousands of loads was the worst timing path in an earlier build.
