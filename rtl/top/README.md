# rtl/top

The top-level modules that connect the engine to the block design.

| File | Role |
|-|-|
| `engine_top.sv` | Board top: AXI4-Lite registers, forward shell, training top, weight ports, record writer, output stream. |
| `engine_top_bd.v` | Plain Verilog wrapper for the block design. It carries every `engine_top` parameter at the same default. |
| `train_top.sv` | Training sequence wrapper: stage sequencer, record writers, optimizer walk, host acknowledgement. |

`check_ports.py` checks that the wrapper matches `engine_top`. `check_drivers.py` checks the host driver. `check_sources.py` checks that build scripts include every source file.
