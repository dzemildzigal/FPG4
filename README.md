# FPG4

> **Paused 2026-12-24 for product and marketing work.** The working 100 MHz baseline and the resume point are in `docs/project_pause_2026-12-24.md`.

FPG4 is a 4-bit floating-point format and an FPGA engine that computes with it.
The engine runs inference and training with block-scaled FP4 numbers. The datapath uses logic only, with 0 DSP blocks.

Board: PYNQ-Z2 (Zynq XC7Z020), 100 MHz. Best 64-lane inference bitstream: `build_l64v` (2026-12-18). Current board training bring-up bitstream: LANES=4, md5 `23427cc2f1b72e4881461a628e5009fa` (2026-12-19).

## Current result

- **Inference, LANES=64:** 120,000 of 120,000 logits exact on the full MNIST test set, 96.73 % accuracy. Wall time is 0.562 s for 10,000 images. The chip spends 70.55 µs per 16-image batch.
- **Inference build, LANES=64:** +0.062 ns worst slack at 100 MHz, 50,191 LUT (94.34 %), 38,740 flip-flops, 138 BRAM tiles, 0 DSP.
- **Training, LANES=4 board build:** one full two-layer training step is exact: 1660 checks, 8 window requests, 2048 values, 768 dW words, 0.17 s. Optimizer and softmax staging pass their board checks.
- **Training bring-up build, LANES=4:** +0.120 ns worst slack, 41,560 LUT (78.12 %), 46,252 flip-flops, 78 BRAM tiles, 0 DSP.
- **Weight load:** the loader runs at 1.738 GB/s in the full run. The whole inference run moves weights at 0.465 GB/s because read-out, encoder, and load do not fully overlap yet.
- **Still open:** put the training blocks into the LANES=64 build, streaming training stage 2, MNIST training from scratch, the 2.1 GB/s end-to-end target, encoder speed, a model compiler, convolution/recurrent/attention blocks, and 125 MHz work.

See `docs/README.md` for the document map.

## How the engine works

- One **payload** is 4 bits: a sign and one of `0, 0.5, 1, 1.5, 2, 3, 4, 6`.
- One **block** is 16 payloads along the reduction axis. One 8-bit **scale** covers the block.
- One **lane** computes one output element. It takes one block pair per clock and accumulates in a 48-bit integer.
- A **GEMM** is `C = A @ B`. Every dense layer, backward pass, and future convolution, recurrent, or attention block reduces to GEMMs plus small elementwise steps.
- An **encoder** turns 48-bit answers back into payloads and a scale so the next layer can read them.
- The **read-out** adds the bias, applies the activation, sends answers out, and feeds the next layer.

## Layout

| Folder | Contents |
|-|-|
| `rtl/` | SystemVerilog sources and benches. Each `rtl/<folder>/README.md` explains that folder. |
| `python/` | Integer reference model, training loop, vector generators, and tests. |
| `board/` | PYNQ board scripts, fixtures, and the hardware handoff file. |
| `docs/` | Short design, specification, roadmap, history, and current milestone documents. |
| `out/` | Local experiment output and old run data. Not part of the engine. |

The datapath order is:

`DDR -> stream/ -> memory/ -> engine/ -> datapath/ -> encoder/ -> memory/ -> stream/ -> DDR`

## Build and test

On a Windows host with Vivado 2024.1, from `rtl/`:

```
gate.bat
vivado -mode batch -source bd_top.tcl
```

On the PYNQ board, copy `fwd.bit`, `fwd.hwh`, the fixture files, and the board scripts to `/home/xilinx/fpg4`.
Run as root because the board needs `/dev/mem` and the XRT setup:

```
sudo env XILINX_XRT=/usr /usr/local/share/pynq-venv/bin/python3 -u profile_run.py 16 160 64
sudo env XILINX_XRT=/usr /usr/local/share/pynq-venv/bin/python3 -u stream_run.py 16 10000 64
sudo env XILINX_XRT=/usr /usr/local/share/pynq-venv/bin/python3 -u tr_run.py
sudo env XILINX_XRT=/usr /usr/local/share/pynq-venv/bin/python3 -u aux_run.py
sudo env XILINX_XRT=/usr /usr/local/share/pynq-venv/bin/python3 -u tr_full.py
```

## Rules

- All RTL stays architecture-agnostic. Block size 16 is the only fixed format number.
- The datapath uses 0 DSP blocks.
- Arithmetic is exact in integers. The accumulator is 48 bits.
- A circuit must pass its bench before the board build uses it.
- The Python integer model is the reference. Hardware must match it bit for bit.
