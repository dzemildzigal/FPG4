# rtl/exp

Measured experiment files that are not part of the shipped engine.

| File | What it measures |
|-|-|
| `payload_mul16_sm.sv`, `sum_path_a.sv`, `sum_path_c.sv`, `block_sum16_c.sv` | Carry-trick block sum; smaller, slower. |
| `sum_path_cr.sv`, `block_sum16_cr.sv` | Pipelined carry-trick form. |
| `lane3.sv`, `tb_lane3.sv` | Full lane with the carry trick. |

Nothing here is compiled into a board build. Keep it only as a reference measurement.
