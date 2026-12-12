# FPG4

FPG4 is a 4-bit floating-point number format and an FPGA engine that computes with it.
The engine runs inference in the fabric. No float32 copy of the weights exists anywhere in the datapath.
The target board is the PYNQ-Z2 (Zynq XC7Z020). The datapath uses logic only, and it uses 0 DSP blocks.

Status on 2026-12-08, hardware build 97.

## The results

| Result | Number |
|-|-|
| The number format carries the arithmetic | the sum of one block is exact in 48-bit integer, so no multiplier crosses a block |
| The training loop runs in integers only | MNIST 96.96, MNIST-1D 87.58, three-seed mean |
| One layer on the board | 128 of 128 test images match the Python model, 0 DSP |
| Three layers on the board, 784-64-64-10 | 128 of 128 logits exact, 8 of 8 encoder blocks bit exact |
| The whole MNIST test set on the board | **120,000 of 120,000 logits exact, 9,689 of 10,000 correct, 96.89 percent** |
| Ten thousand images, forty one transfers | 0.157 s, 63,878 images per second |
| Ten thousand images, one transfer | 0.119 s, 84,374 images per second |
| **The same, with the walk leaving no gap** | **0.115 s, 86,712 images per second, the same 120,000 exact logits** |
| **The same, with a sixty four bit result stream** | **0.115 s, 87,234 images per second, the same 120,000 exact logits** |
| **The same, with each image in its own store region** | **0.115 s, 87,311 images per second, the same 120,000 exact logits** |
| The cost of one layer, measured at twenty shapes | **160 of 160 images exact, every shape exact to the clock**: one clock per block pair, one per output group, six per layer |
| The same ten thousand, before batching work | 52.2 s |
| **One training step's optimizer, all six tensors, bit exact** | **3,449 records, 110,436 checks, 442,168 clocks = 4.6 ms at 96 MHz** |
| **The same at batch 16, 32, 64 and 128** | **4.61 ms every time; 27,636 clocks an image at 16, 3,454 at 128** |
| **A whole three-layer training step, reduction to new weights** | **3,440 weight records, 206,420 checks, 674,540 clocks = 7.0 ms at 96 MHz** |
| **A gradient tensor out of the reduction, 64 by 64** | **8,195 checks, 1,024 element sets, 8,192 feeds** |

The engine spends **881 clocks on one image**, 8.81 microseconds. That alone is 113,507 images per second, so the arithmetic
is 76 percent of the run, the idle clocks of the walks are 23 percent, and the processor is 1 percent.

| Item | Value |
|-|-|
| WNS at 100 MHz | +0.808 ns |
| LUT, flip-flop, block RAM, DSP | 10,357, 10,278, 31, **0** |
| Gate | 70 benches, 0 failures, every failure line starting `FAIL` and every pass line starting ` PASS` |
| Training datapath, proven end to end | the reduction, the gradient record, Adam, the point step, the store projection and the injection, for all three weight tensors, against `train_step` |
| Not yet sequenced | `dA`, `db` and the tiling of `dZ` between the GEMMs; `docs/train_seq_plan.md` states the order, the counts and the bench |

## The words

| Word | Meaning |
|-|-|
| payload | one 4-bit value: a sign and one of eight magnitudes (0, 0.5, 1, 1.5, 2, 3, 4, 6). The layout name is E2M1 |
| block | 16 payloads along the reduction axis. They share one scale |
| scale | one unsigned 8-bit code per block. Two layouts build: UE6M2 (the default) and UE5M3 |
| GEMM | matrix times matrix. Every layer of a network reduces to one |
| accumulator | the 48-bit integer that sums the products of one output element. It stays exact until the encoder narrows it |
| lane | the unit that makes one output element. It takes one block pair per clock. The engine has 4 lanes |
| encoder | turns a 48-bit answer back into payloads and a scale, so one layer can feed the next |
| walk, or read out | the pass that reads the accumulator store, adds the bias, applies the activation, and sends the answers on. In model mode it also feeds the next layer through the encoder |
| PS | the ARM processor on the Zynq chip |

## What comes next

`docs/roadmap.md` has the full plan, with a prediction and a falsifier for each step.

| Step | Goal |
|-|-|
| speed ladder, 6 steps | the same model from 63,694 to about 540,000 images per second on this chip: one transfer for the set, no fill clock, images interleaved across layers, two and four rows, 125 MHz |
| training in the fabric (P3, P4) | loss and the backward GEMMs are gated block by block and the optimizer runs end to end. The sequencer that joins them is the last step, and `docs/train_seq_plan.md` is its specification |
| inference blocks | convolution, recurrent cells and attention on the same lane array, each with its own backward pass |

The clock stays at 100 MHz. `docs/vision.md` holds the full target and the end condition of each phase.

## Where things live

| Folder | Holds |
|-|-|
| `docs/` | `spec.md` (the format and datapath), `vision.md` (the target), `engine.md`, `datapath.md`, `rtl-plan.md` (the build log, one section per fault), `milestone_*.md` (what reached the board), `ADR/` |
| `python/` | the simulation: the integer training loop, the integer models, the vector generators for the RTL benches, `tests/` |
| `rtl/` | SystemVerilog in nine folders, each with its own README, plus `tb/` (26 benches), `gate.bat`, `bd_top.tcl` |
| `board/` | the PYNQ driver, the board scripts, the bitstream handoff, the static checkers |

Reading order: `docs/vision.md`, `docs/engine.md`, `docs/spec.md`, then the README in each `rtl/` folder in the data path
order below.

    DDR -> stream/ -> memory/ -> engine/forward_seq -> datapath/lane_array
        -> encoder/ -> back into memory/ -> next layer -> stream/out_stream -> DDR

## Run it

```
uv sync
uv run python python/fixp_train.py --rung full --dataset mnist      # the integer loop, integers only
uv run python python/audit_float.py                                 # proves no float reaches the datapath
```

RTL, with Vivado 2024.1 on Windows, from `rtl/`: `gate.bat` runs the 26 benches, `bd_top.tcl` builds `fwd.bit`.

Board: copy `fwd.bit` and `fwd.hwh` to the PYNQ-Z2, then `out/acc10k.sh` runs the whole test set and `out/board3b.sh` runs
the three layer case. `board/README.md` has the steps.

## Rules

| Rule | Where |
|-|-|
| `docs/spec.md` is the authority for numbers | `docs/spec.md` |
| a number carries its source: the script, the command and the run directory | `docs/rtl-plan.md` |
| no float in the datapath | `python/audit_float.py` |
| no DSP block in any shipping build | `docs/vision.md` section 8 |
| every RTL block has a Python integer model and a vector file before it has RTL | `docs/vision.md` section 8 |
| every bench must be able to fail | `docs/vision.md` section 8 |
| a contract between two blocks needs a bench at the level where they are joined | `docs/rtl-plan.md` section 5.62 |
| a hardware change is measured on the board before it stays | `docs/vision.md` section 8 |

## License

MIT. See `LICENSE`.
