# rtl/top: the two files that name the whole engine

Everything below this folder is a block with ports. This folder is where the blocks become one engine that the
processing system and the block design can see.

It adds no arithmetic. If a file in this folder ever computes anything, that computation is in the wrong place.

## The files

| File | Module | Role |
|-|-|-|
| `fwd_top.sv` | `fwd_top` | **the whole forward engine seen from the processing system**: `fwd_engine` plus `axil_regs`. This is the module the block design instantiates |
| `fwd_top_bd.v` | `fwd_top_bd` | a thin pass through wrapper whose only job is to be **plain Verilog**. Vivado 2024.1 refuses a SystemVerilog module as the module reference of a block design, so the SystemVerilog engine is wrapped in a Verilog skin with every parameter carried at the same default |

## Why the wrapper exists

| Reason | Detail |
|-|-|
| The tool refuses SystemVerilog here | the block design's module reference must be plain Verilog |
| It must not drift | `check_ports.py` compares the wrapper's parameters against `fwd_top`'s directly, and fails the check if a default differs. A wrapper that kept `AW=10, DEPTH=1024` while the engine used a deeper ring made the ring wrap at 1,024 and write over the weights |
| It must stay thin | a wrapper that does anything is a second place for behaviour to live |

## Where this folder sits in the engine

It is the boundary:

    processing system -- AXI4-Lite --> registers/
                       -- AXI-Stream --> stream/ --> memory/ --> engine/ --> datapath/ --> encoder/
                       <-- AXI-Stream -- stream/

`fwd_top` presents the engine as one AXI4-Lite slave and two AXI-Stream ports. That is all the block design
carries. A wider engine changes the parameters here and changes no port.

## Why the lane count does not change this folder

`LANES` is a parameter of `fwd_top` and it is passed down once. Adding lanes does not add ports, because lanes
multiply throughput and not interface. The AXI-Stream widths stay the same, the register map stays the same, and
the block design stays the same.

**That is what makes the engine cross-architectural.** You pick how many lanes you need for your use case, set
one parameter, and the same top, the same driver and the same block design carry it.

## The three modes

| Mode | What this folder does | What it does not do |
|-|-|-|
| Inference | one engine, one layer wired at run time, on silicon | nothing else |
| Foundation training | **this is the file that will hold the training order.** The four training blocks do not exist, so today `fwd_top` has no backward path, no loss and no optimizer | it cannot walk backwards, compute a loss or update a store |
| Continual learning | the forward engine repeated forever is a continual learning pass. What is missing is the update between passes | there is no store update, no task switch and no per step scalar |

**The plan is one engine with the training path fused into it, not two builds.** `fwd_top` is the file where those
two become one, and it is why this file stays thin: the day `backward_tile`, `adam_step`, `store_update` and
`softmax_q16` exist, they are added as instances here and the block design does not change.

## Rules this folder carries

**The bitstream and the handoff file travel together.** Same base name, same directory, or PYNQ cannot find the
addresses. The register addresses are read from the `.hwh` and never typed into a driver.

**The `.bd` is the architecture and it is committed.** The `.tcl` only sets the project up, adds sources and reads
the `.bd`. A change to the block design is done by a one time Tcl script, and the GUI is not required.

**The GSR wait is mandatory.** Two hundred nanoseconds after the bitstream loads, before the first register write.
Without it the first write can land while the fabric is still starting and be lost.

**Do not touch a block that is proven on silicon without a reason on the record.** This folder is where the
temptation is largest, because it is the easiest place to add a feature and the hardest place to test it.
