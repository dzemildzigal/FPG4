# rtl/tb

Every block has a bench. The bench compares the RTL against vectors or a Python reference. `rtl/gate.bat` compiles all sources and runs the listed benches. A bench must print a ` PASS: ` line; the gate fails on `FAIL:` or `Fatal`.

Important current benches:

| Bench | Checks |
|-|-|
| `tb_lane_array_ue6m2` | Full lane array, default scale format |
| `tb_term_mul` | Exhaustive term multiplier and scale product |
| `tb_stage_seq` | Training stage sequence |
| `tb_engine_top` | Host-window two-layer training fixture, LANES=4 |
| `tb_engine_top_l64` | Same fixture at LANES=64; checks all 24 golden record words |
| `tb_stream_model_l64` | Streaming inference path at 64 lanes |
| `tb_ro_join_wide`, `tb_out_stream` | Wide read-out and output stream |
| `tb_softmax_row`, `tb_opt_engine`, `tb_optim_loop`, `tb_opt_seq` | Softmax and optimizer blocks |

Vector files (`vec_*.txt`) come from Python generators. Run the gate on the Windows build host with Vivado 2024.1.
