# rtl/datapath

This folder holds the arithmetic that computes one output element from two operand blocks.

| File | Role |
|-|-|
| `lane.sv` | One lane: payload products, block sum, scale term, alignment, 48-bit accumulator. Six pipeline stages, one block pair per clock. |
| `lane_array.sv` | `LANES` lanes side by side with one shared activation and point register. |
| `term_mul.sv` | Multiplies the block sum by the two scale significands. |
| `align_shift.sv` | Shifts a term to the layer point, with saturation and flush. |
| `acc48.sv` | Adds one aligned term into the 48-bit accumulator. |
| `block_sum_tree.sv` | Sums 16 payload products into the exact block sum. |
| `acc_store.sv` | Stores finished accumulators and reads them for the output path. |
| `grad_rec.sv` | Packs 16 gradient values into 12 64-bit record words. |
| `grad_window.sv`, `grad_relu.sv`, `rot_mask.sv`, `dz_chain.sv` | Training gradient window, rectifier mask, and rotation blocks. |
| `opt_engine.sv`, `optim_loop.sv`, `optim_seq`/`train_seq.sv`, `step_*`, `m_ema.sv`, `v_ema.sv`, `v_pow_half.sv`, `adam_delta.sv`, `inject.sv`, `store_project.sv` | Optimizer state update, record walk, and store update for training. |
| `stage_seq.sv`, `train_step.sv` | Training stage control and backward-pass wiring. |
| `tr_regs.sv` | Training descriptor register bank. |

The datapath uses 0 DSP blocks. Every block has a bench in `rtl/tb/`.
