# FPG4

FPG4 is a 4-bit floating-point number format and an FPGA engine that computes with it.
The engine runs inference on the fabric. No float32 copy of the weights exists anywhere in the datapath.
The target board is the PYNQ-Z2 (Zynq XC7Z020). The datapath uses logic only, and it uses 0 DSP blocks.

Status on 2026-12-08, hardware build 90.

## The checkpoints, largest first

| Checkpoint | Number | Read |
|-|-|-|
| The number format carries the arithmetic | the sum of one block is exact in 48-bit integer, so no multiplier crosses a block | `docs/spec.md` |
| The training loop runs in integers only | MNIST 96.96, MNIST-1D 87.58, three-seed mean | `docs/experiment_fixp_full_grid.md` |
| One layer on the board | 128 of 128 test images match the Python model, 0 DSP | `docs/rtl-plan.md` section 5.61 |
| Three layers on the board, 784-64-64-10 | 128 of 128 logits exact, 4 of 4 encoder blocks bit exact | `docs/rtl-plan.md` section 5.62 |
| The whole MNIST test set on the board | 120,000 of 120,000 logits exact, 9,689 of 10,000 correct, 96.89 percent | `docs/milestone_p2.md` |
| **Ten thousand images batched, one transfer per 250** | **0.4 s of wall time against 52.2 s, the same 120,000 exact logits** | `docs/milestone_batch.md` |

The arithmetic did not get faster in the last step. The engine still spends 913 clocks on one image. The software round trip
for each image is what left.

## The words

| Word | Meaning |
|-|-|
| payload | one 4-bit value: a sign and one of eight magnitudes (0, 0.5, 1, 1.5, 2, 3, 4, 6). The layout name is E2M1 |
| block | 16 payloads along the reduction axis. They share one scale |
| scale | one unsigned 8-bit code per block. Two layouts build: UE6M2 (the default) and UE5M3 |
| GEMM | matrix times matrix. Every layer of a network reduces to one |
| accumulator | the 48-bit integer that sums the products of one output element. It stays exact until the encoder narrows it |
| lane | the unit that makes one output element. It takes one block pair per clock. The engine has 4 lanes |
| encoder | turns a 48-bit answer back into payloads plus a scale, so one layer can feed the next |
| walk, or read out | the pass that reads the accumulator store, adds the bias, applies the activation, and sends the answers on. In model mode it also feeds the next layer through the encoder |
| PS | the ARM processor on the Zynq chip |
| DMA | a unit that moves data between DDR and the engine without the processor |

## What comes next

| Step | Goal |
|-|-|
| second output bank | read the answers of image i out of one bank while image i+1 accumulates in the other. The blocks do not wait for each other |
| streaming with the batch | the ring hands over one window per image. Batch size and stream design belong in one decision, because a batch of one cannot overlap |
| P3 | loss and accuracy in the fabric |
| P4 | training in the fabric, one block at a time |

The clock stays at 100 MHz. 125 MHz comes later. `docs/vision.md` holds the full target and the end condition of each phase.

## Where things live

| Folder | Holds |
|-|-|
| `docs/` | `spec.md` (the format and datapath, the authority for numbers), `vision.md` (the target), `engine.md`, `datapath.md`, `rtl-plan.md` (the build log, one section per fault), one `experiment_*.md` per rung, `milestone_*.md` (what reached the board), `ADR/` (decision records) |
| `python/` | the simulation: the integer training loop, the integer models, the experiments, the vector generators for the RTL benches, `tests/` |
| `rtl/` | SystemVerilog in nine folders, each with its own README, plus `tb/` (benches), `gate.bat`, `bd_top.tcl`, `fwd.bd` |
| `board/` | the PYNQ driver, the board scripts, the bitstream handoff, the static checkers |
| `data/`, `out/` | datasets and run logs. Git does not track them |

Reading order: `docs/vision.md`, `docs/engine.md`, `docs/spec.md`, then the README in each `rtl/` folder in the data path order
below.

    DDR -> stream/ -> memory/ -> engine/forward_seq -> datapath/lane_array
        -> encoder/ -> back into memory/ -> next layer -> stream/out_stream -> DDR

## Run it

Setup. Python 3.12 or newer. The last run used Python 3.14, numpy 2.5 and matplotlib 3.11.

```
uv sync
```

Python, from the repository root:

```
uv run python python/mnist1d.py                                          # makes MNIST-1D once, about 3 minutes
uv run python python/fixp_train.py --rung full --epochs 10 --batch 128    # the integer loop, MNIST-1D by default
uv run python python/fixp_train.py --rung full --dataset mnist            # the same on MNIST
uv run python python/audit_float.py                                      # proves no float reaches the datapath
```

One seed takes about 5,400 s on MNIST-1D and about 890 s on MNIST, measured on the Ryzen.

RTL. The simulation and the build need Vivado 2024.1 on Windows. From `rtl/`:

```
gate.bat                                  # compiles every source and runs the 25 benches. Prints GATES DONE or GATES FAILED
vivado -mode batch -source bd_top.tcl     # builds fwd.bit and fwd.hwh
```

The gate needs no board. It takes about six minutes on a Ryzen 9.

Static checks need no Vivado. They check that every source file is in both build scripts, that every instance connects every
port, and that the wrapper matches the top module:

```
python3 board/check_sources.py
python3 board/check_instances.py
cd rtl && python3 check_ports.py
```

Board. Copy `fwd.bit` and `fwd.hwh` (same base name, same folder) to the PYNQ-Z2. The driver reads every register address
from the `.hwh`. `board/README.md` has the steps. The two board cases are `out/board3b.sh` (three layers, one image or a
batch) and `out/acc10k.sh` (the whole test set).

## Datasets

| Dataset | Inputs | Classes | Training set | Test set | On disk |
|-|-:|-:|-:|-:|-:|
| `mnist` | 784 | 10 | 60,000 | 10,000 | 12 MB |
| `mnist1d` | 784 | 10 | 400,000 | 100,000 | 1.5 GB |

MNIST comes from the four IDX files in `data/mnist`. `python/mnist1d.py` generates MNIST-1D. It is a numpy rewrite of the
public MNIST-1D generator, and it resamples the 40-point signal to 784 points so the block count along the reduction axis
matches MNIST.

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

A claim without a source does not enter a document, and a script draws every figure. Name every figure
`experiment_<rung>_<dataset>_<content>.png`, and its footer names the file and the run directory behind its numbers.

## License

MIT. See `LICENSE`.
