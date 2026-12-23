# rtl/engine

This folder sequences the layer walk and wires the blocks together. It holds no arithmetic of its own.

| File | Role |
|-|-|
| `forward_seq.sv` | Walks a GEMM tile: addresses, block valid, last marker, accumulator store address. Handles forward, streamed-weight, and training walk modes. |
| `engine_core.sv` | One `forward_seq`, one `lane_array`, and one accumulator store. |
| `fwd_shell.sv` | Layer-major streaming shell: encoder, read-out, collector, output path, weight loader control. |
| `layer_seq.sv`, `run_sel.sv` | Descriptor and layer sequencing. |
| `fwd_engine.sv` | One-layer forward wiring used by benches and small builds. |
| `weight_axi_rd.sv` | AXI4 read master for one weight port. Three instances run in parallel. |
| `weight_merge3.sv` | Merges the three weight ports into 192-bit tuples. |
| `weight_loader3.sv`, `weight_loader.sv` | Moves unpacked blocks into the lane weight window. |
| `weight_reencode_loader_wide.sv` | Streams full forward weight tiles through the wide tile codec and writes all sixteen transposed records per clock. |
| `weight_window.sv` | One block RAM per lane for the two-buffer weight window. |
| `dgemm.sv` | Lane array with training tile addressing for dW and dA. |
| `dw_addr.sv`, `da_addr.sv` | Address generators for dW and dA tiles. |
| `rec_axi_wr.sv` | AXI4 write master for DDR gradient records. |
| `relu.sv`, `rng.sv` | Activation and random draw for stochastic rounding. |

Seam rule: a new architecture changes the sequencer and elementwise blocks. The lane, block sum, scale product, and accumulator do not change.
