# FPG4

FPG4 is a 4-bit floating-point format and an FPGA engine that computes with it.
The goal is inference and training on the fabric with no float32 copy of the weights.
The target device is the PYNQ-Z2 (Zynq XC7Z020). The datapath uses logic only. It uses 0 DSP blocks.

Status on 2026-12-06, hardware build 73.

## Where the project stands

| Part | State | Source |
|-|-|-|
| Training loop in Python, integers only | **done.** MNIST 96.96, MNIST-1D 87.58 | `docs/experiment_fixp_full_grid.md` |
| Forward engine in SystemVerilog, one layer | **done.** 128 of 128 test images match the Python model on the board | `docs/rtl-plan.md` section 5.61 |
| More than one layer in the fabric | next | `docs/vision.md`, phase P2 |
| Loss, backward pass and optimizer in the fabric | not built. The Python integer models exist. The RTL blocks do not | `docs/rtl-plan.md` section 5.12 |

## The words

| Word | Meaning |
|-|-|
| payload | one 4-bit value: a sign and one of 8 magnitudes (0, 0.5, 1, 1.5, 2, 3, 4, 6). The layout name is E2M1 |
| block | 16 payloads along the reduction axis. They share one scale |
| scale | one unsigned 8-bit code per block. Two layouts exist and both build: UE6M2 (the default) and UE5M3 |
| GEMM | matrix times matrix. Every layer of a network reduces to one |
| accumulator | the 48-bit integer that sums the products of one output element. The sum stays exact until the encoder narrows it |
| store | the weights as payloads plus scales. In the training loop the store is the weight. No float master copy exists |
| lane | the hardware unit that makes one output element. It takes one block pair (16 payload products) per clock. The engine has 4 lanes |
| encoder | turns a 48-bit answer back into payloads plus a scale, so the output of one layer can feed the next |
| PS | the ARM processor on the Zynq chip |
| DDR | the board memory (512 MB). The PS and the engine share it |
| DMA | a unit that moves data between DDR and the engine without the processor |

## How the training loop works

The loop is `python/fixp_train.py`. It keeps no master weights and uses no float in the datapath.
`python/audit_float.py` parses every datapath function and stops on any float token.

| Mechanism | What it does | Record |
|-|-|-|
| forward rounding | scale and payload both round to nearest | ADR-032, ADR-034 |
| backward rounding | the scale rounds up so no value clips. The payload rounds with a random draw (stochastic rounding) | ADR-034 |
| the store is the weight | the optimizer step goes straight into the 4-bit store. A random draw rounds it, so a step below one grid gap still counts on average | ADR-035 |
| error compensation | the rounding error of the store goes into the momentum. No extra tensor exists | ADR-036 |
| optimizer state | Adam. `m` holds 16-bit mantissas with one shared power of two per block of 16. The loop stores `v` as 1/sqrt(v) on a 6-bit half-octave grid | ADR-037, `docs/experiment_L7d.md` |
| rotation | a random-sign Hadamard transform on every forward activation along the reduction axis. It spreads one large value over its block | `docs/experiment_L8.md` |
| random draws | 16-bit draws from a shift register, the kind the RTL uses | `docs/experiment_L10.md` |
| arithmetic | integers everywhere | `docs/experiment_L10b.md` |

## Results of the Python loop

Model 784-64-64-10, 10 epochs, batch 128.
The float32 column is the L0 reference of the same model. The FPG4 column averages 3 seeds.

| Dataset | float32 | FPG4 integer loop |
|-|-:|-:|
| MNIST | 97.45 | 96.96 |
| MNIST-1D | 90.50 | 87.58 |

Sources: `docs/experiment_L5.md` for float32, `docs/experiment_fixp_full_grid.md` for the FPG4 loop.

The optimizer price list on MNIST-1D (the hardest of the two datasets). The state is what the optimizer keeps between steps.

| Optimizer | State bits per weight | Accuracy |
|-|-:|-:|
| Adam | 28.0 | 87.08 |
| Adafactor | 20.65 | 82.18 |
| Muon | 20.50 | 80.80 |
| Lion, 8 bit | 12.50 | 73.29 |
| plain SGD | 4.50 | 62.27 |

Source: `docs/ADR/ADR-039-all-optimizers-are-built.md`. The decision there: the engine carries all six rules and the user picks one per model.

## The ladder

Each rung adds one change on top of the rungs above it.

| Rung | What it adds | Read |
|-|-|-|
| L0 | float32 reference, nothing quantized | `docs/experiment_plan.md` |
| L1 | FP4 after training, weights then activations | `docs/experiment_L1.md` |
| L2 | quantization-aware training, FP4 in the forward pass | `docs/experiment_L2.md` |
| block | how to block the weights so the backward pass can read a transposed tile | `docs/experiment_block.md` |
| L3 | FP4 operands in the backward GEMMs, round to nearest | `docs/experiment_L3.md` |
| L4 | the same with stochastic rounding | `docs/experiment_L4.md` |
| L5 | FP4 forward and backward together | `docs/experiment_L5.md` |
| L6 | no float master weight. The store takes the step with a random draw | `docs/ADR/ADR-035-the-store-draw-is-the-mechanism.md` |
| L7 | error compensation, then a 16-bit `m` and a 6-bit `v` | `docs/experiment_L7.md`, `_L7b`, `_L7c`, `_L7d` |
| L8 | rotation of the forward activations | `docs/experiment_L8.md` |
| L9 | six optimizer rules, compared | `docs/experiment_L9.md` |
| L10a | 16-bit shift-register draws against numpy draws | `docs/experiment_L10.md` |
| L10b | integer arithmetic for the optimizer update, then the whole loop | `docs/experiment_L10b.md`, `docs/experiment_fixp_full_grid.md` |
| L11 | continual learning. It holds the learning rate and the bias correction at a new task. The spec defines it. No run measures it yet | `docs/spec.md` |

## The engine on the board

One layer runs: 784 inputs, 16 outputs, 4 lanes, ReLU optional.

| Number | Value | What it is |
|-|-|-|
| clock | 100 MHz | the fabric clock |
| worst slack | +1.011 ns | spare time on the slowest path. Positive means timing is met |
| LUTs | 9,106 of 53,200 (17%) | lookup tables, the basic logic cells |
| flip-flops | 9,884 of 106,400 (9%) | one-bit registers |
| block RAM | 35 of 140 tiles (25%) | on-chip memory |
| DSP | 0 of 220 | hard multiplier blocks. The design uses none |
| board check | 128 of 128 images match | the board output equals the Python integer model |
| stalls and drops | 0 clocks and 0 values | the stream never waited and never lost a value |
| speed | 26,368 clocks for 128 images | 206 clocks per image. The board measured about 443,000 images per second over the whole run |

The RTL gate runs 20 benches with 1,334,944 checks. It reports 0 failures.

| Block | Folder | Job |
|-|-|-|
| lanes | `rtl/datapath` | each lane makes one output element from 16-value blocks |
| tile memory | `rtl/memory` | holds weight and activation blocks in block RAM |
| stream path | `rtl/stream` | DDR to engine through an AXI DMA, and the results back out |
| ReLU | `rtl/engine` | keeps positive values and zeroes the rest. One register bit turns it on |
| encoder | `rtl/encoder` | turns 48-bit answers into a block and writes it back to memory for the next layer |
| registers | `rtl/registers` | the only door between the PS and the engine |

The data path through the folders:

    DDR -> stream/ -> memory/ -> engine/forward_seq -> datapath/lane_array
        -> encoder/ -> back into memory/ -> next layer -> stream/out_stream -> DDR

## What comes next

| Phase | Goal |
|-|-|
| P2 | two layers on the board. The logits match Python |
| P3 | loss and accuracy in the fabric |
| P4 | training in the fabric, one block at a time: `softmax_q16`, `backward_tile`, `adam_step`, `store_update` |
| P5 | a configurable engine. The user picks the lane count, the activation and the output form |
| P6 | a second architecture that is not an MLP |

The clock stays at 100 MHz for now. 125 MHz comes later.
`docs/vision.md` holds the full target and the end condition of each phase.

## Where things live

| Folder | Holds |
|-|-|
| `docs/` | `spec.md` (the format and datapath, the authority for numbers), `vision.md` (the target), `engine.md`, `datapath.md`, `rtl-plan.md` (the RTL build log), one `experiment_*.md` per rung, `ADR/` (46 decision records) |
| `python/` | the simulation: the integer training loop, the integer models, the experiments, the vector generators for the RTL benches, `tests/` |
| `rtl/` | SystemVerilog in nine folders, each with its own README, plus `tb/` (benches), `exp/` (measured experiments, not shipped), `gate.bat`, `bd_top.tcl`, `fwd.bd` |
| `board/` | the PYNQ driver, the board scripts, the bitstream handoff and the static checkers |
| `data/`, `out/` | datasets and run logs. Git does not track them |
| root | `run_case.py`, `run_bytes.py`, `probe_state.py`: the first silicon bring-up scripts |

Reading order: `docs/vision.md`, `docs/engine.md`, `docs/spec.md`, then the README in each `rtl/` folder in the data path order above.

## Run it

Setup. Python 3.12 or newer. The last run used Python 3.14, numpy 2.5 and matplotlib 3.11.

```
uv sync
```

Python, from `python/`:

```
uv run python mnist1d.py                                          # makes MNIST-1D once, about 3 minutes
uv run python fixp_train.py --rung full --epochs 10 --batch 128   # the integer loop, MNIST-1D by default
uv run python fixp_train.py --rung full --dataset mnist            # the same on MNIST
uv run python audit_float.py                                       # proves no float reaches the datapath
```

One seed takes about 5,400 s on MNIST-1D and about 890 s on MNIST (measured on the Ryzen).
Each test file in `python/tests/` runs on its own, for example `uv run python tests/test_fixp.py`. Some take minutes.

RTL. The simulation and the build need Vivado 2024.1 on Windows. From `rtl/`:

```
gate.bat                                  # compiles every source and runs the 20 benches. Prints GATES DONE or GATES FAILED
vivado -mode batch -source bd_top.tcl     # builds fwd.bit and fwd.hwh
```

Static checks need no Vivado. They check that every source file is in both build scripts, that every instance connects every port, and that the wrapper matches the top module:

```
python3 board/check_sources.py
python3 board/check_instances.py
cd rtl && python3 check_ports.py
```

Board. Copy `fwd.bit` and `fwd.hwh` (same base name, same folder) to the PYNQ-Z2. The driver reads every register address from the `.hwh`. `board/README.md` has the steps.

## Datasets

| Dataset | Inputs | Classes | Training set | Test set | On disk |
|-|-:|-:|-:|-:|-:|
| `mnist` | 784 | 10 | 60,000 | 10,000 | 12 MB |
| `mnist1d` | 784 | 10 | 400,000 | 100,000 | 1.5 GB |

MNIST comes from the four IDX files in `data/mnist`. `python/mnist1d.py` generates MNIST-1D. It is a numpy rewrite of the public MNIST-1D generator. It resamples the 40-point signal to 784 points, so the block count along the reduction axis matches MNIST. MNIST-1D separates the arms where MNIST does not (`docs/experiment_L5.md`).

## Rules

| Rule | Where |
|-|-|
| `docs/spec.md` is the authority for numbers | `docs/spec.md` |
| a number carries its source: the script, the command and the run directory | below |
| no float in the datapath | `python/audit_float.py` |
| no DSP block in any shipping build | `docs/vision.md` section 8 |
| every RTL block has a Python integer model and a vector file before it has RTL | `docs/vision.md` section 8 |
| every bench must be able to fail | `docs/vision.md` section 8 |
| a hardware change is measured on the board before it stays | `docs/vision.md` section 8 |

A claim without a source does not enter a document, and a script draws every figure.
Name every figure `experiment_<rung>_<dataset>_<content>.png`. Its footer names its file and the run directory behind its numbers (`docs/ADR/experiment_ALL-evidence.md`).
Nobody repeats a finished run to make a figure.

## License

MIT. See `LICENSE`.
