# rtl/registers: the only door between the processing system and the engine

The fabric cannot decide anything about a layer. The processing system decides. This folder is the file the
processing system writes to make those decisions reach the engine, and the file it reads to find out what the
engine did.

It holds the AXI4-Lite register map. It holds no arithmetic.

## The files

| File | Module | Role |
|-|-|-|
| `axil_regs.sv` | `axil_regs` | the register file. It receives AXI4-Lite writes and reads, and it presents the fields as plain wires to the rest of the engine |

## What the map holds, by purpose

| Purpose | Fields | Note |
|-|-|-|
| Control | `start`, clear, activation on, encoder on, scale rule | `start` is a level the driver clears, so a run happens once even if the bit is left high |
| The layer descriptor | `d_kb`, `d_n`, `d_m`, `ac_base`, `d_wc_base`, `d_p_exp` | these describe one layer to the sequencer |
| The encoder | `enc_base`, `enc_up` | where a block is written back, and which scale rule the encoder uses |
| Counters | the six counters in `N_COUNTERS` | blocks, groups, drops, lost, stalls, encoder flags |
| The read channel | AXI4-Lite read data | every field above, addressable |

## Why the clear has its own register

`eng_clr` used to be one register bit ORed with the AXI reset, driving the clear pin of every accumulator bank,
every bias bank and every output register. On a build that one net was the worst path in the design: **9.293 ns,
of which 8.837 ns was route, at zero logic levels.** A path with no logic is a wiring problem, and one net with a
thousand loads cannot be made shorter.

It is now a register marked `max_fanout = 32`, so synthesis builds as many copies as it needs and no single net
reaches across the die. The clear is a level the driver holds, so the one clock of delay it costs changes nothing
anything can see.

## Where this folder sits in the engine

It is beside the datapath, not in it:

    processing system -> registers/ -> engine/, memory/, stream/
    engine/ -> registers/ -> processing system

Every other folder is configured from here. Nothing in this folder reads a payload, and nothing else in the
engine talks to the AXI bus.

**The processing system sets up and leaves (ADR-042).** It writes the descriptor, sets `start`, and then polls.
It is not in the loop and it cannot be, because a loop through the ARM would cost microseconds per block.

## Why the lane count does not change this folder

It does not. The map describes a **layer**, not the array. `d_n` is how many output columns the layer has, and
the sequencer divides that by the lane count itself. A wider array does not need a wider register map.

That is a deliberate boundary. If the register map had to know the lane count, then a change to the array would
change the driver, and the processing system software would have to be rebuilt with the bitstream.

## The three modes

| Mode | What this folder does | What it does not do |
|-|-|-|
| Inference | one descriptor write per layer, `start`, poll the counters | nothing else |
| Foundation training | the same fields, written more often, plus the optimizer fields that exist in the package but are not on this map yet | it cannot choose an optimizer or a learning rate at run time. The P5 generator that would turn a user choice into register writes **does not exist** |
| Continual learning | `enc_base` is a register, so the write base already changes at run time. That is the mechanism a store update would use | there is no `ct` table access, no task id and no per step scalar. The package defines `CT_*` and the block is **not built** |

**Every optimizer rule is built in RTL and the user picks one at run time.** That is the target. The map is where
a pick would arrive, and that field does not exist yet.

## Rules this folder carries

**Never hard-code a register address in the driver.** The addresses come out of the handoff file, `.hwh`, and
the bitstream and its handoff file must always travel together with the same base name in the same directory.
An address typed into a Python file is an address that will one day be wrong.

**The descriptor must be per layer.** The registers exist and they are global today. A two layer run needs the
descriptor to be indexed by layer, and that is not built.

**A counter in a register map is as wide as the thing it counts.** The drop counter once carried a block counter
in eight bits and the two disagreed. Sixteen bits, or as wide as the source.
