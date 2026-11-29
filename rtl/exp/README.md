# rtl/exp: measured experiments that are NOT shipping blocks

Nothing in this directory is compiled by `syn.tcl`, which globs `*.sv` in `rtl/` only, or by `run_all.bat`.
A file here exists because it was measured and its number is quoted in `docs/rtl-plan.md`. A file here is not a
building block and no other file may import it.

| file | what it is | result |
|-|-|-|
| `payload_mul16_sm.sv`, `block_sum16_c.sv`, `sum_path_a.sv`, `sum_path_c.sv`, `tb_sum_path.sv` | the carry trick: invert the sixteen magnitudes and add the count of the negatives once | 417 to 347 LUT6, but 10.157 to 11.100 ns |
| `block_sum16_cr.sv`, `sum_path_cr.sv`, `tb_sum_path_cr.sv` | the same trick with a register inside the tree | 356 LUT6, 52 FF, 5.287 ns, gate passes |
| `lane3.sv`, `tb_lane3.sv` | the whole lane with the trick, six stages, NaN flag | 647 LUT6, 363 FF, 6.888 ns, 102,219 checks, 0 failures |

`lane3` waits on Dzemo because adopting it changes the block structure of the lane.
