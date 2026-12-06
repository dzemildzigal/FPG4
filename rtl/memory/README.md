# rtl/memory: the tile memory, and the five port form of it

The engine never reads a weight directly out of DDR while it is contracting. A block of weights and a block of
activations are already in on chip memory when the lanes ask for them. This folder is that memory.

A **tile** is a rectangle of a matrix: `KB` blocks down the reduction axis by `N` output columns across. The
engine contracts one tile at a time, so the tile is the unit that has to be resident.

## The files

| File | Module | Role |
|-|-|-|
| `tile_mem.sv` | `tile_mem` | one tile of the weight store or of an activation tile, in block RAM, with one write port and one read port |
| `tile_mem_bank5.sv` | `tile_mem_bank5` | five copies of the tile memory, **one write port shared by all five, five read ports.** It exists because four lanes each want their own block of B on the same clock, and a single port memory cannot serve four readers |

## Why five ports and not four

Four lanes each read a different block of the weight tile on the same clock. That is four read ports. The fifth
port is the encoder writing its answer back, and the accumulator store reading. The write port is shared, and
**the bridge wins a tie**: when the DMA and the encoder both want to write on the same clock, the DMA goes first.

That rule is not arbitrary. A DMA write lost to the encoder is data lost from the host with no way to ask for it
again. An encoder write lost to the DMA is a block that can simply be written one clock later.

## Where this folder sits in the engine

    DDR -> stream/ -> memory/ -> engine/forward_seq -> datapath/lane_array
        -> encoder/ -> back into memory/ -> next layer -> stream/out_stream -> DDR

This folder is the arrow that appears twice. Blocks arrive from `stream/`, the lanes read them, the encoder
writes its answer back into it, and the next layer reads that answer as its activation tile. **The whole
inference of a two layer model can run without touching DDR between the layers**, which is the deployment goal:
the store loaded completely in block RAM, no weight streaming at run time.

## Why the lane count does not change this folder

It changes the **port count**, and that is the one place where the cost of more lanes is real:

| Lanes | Read ports needed | Block RAMs |
|-|-|-:|
| 4 today | 4 weight + 1 write | 35 total in the design |
| 8 | 8 weight + 1 write | about +24 for the extra ports, plus about +6 for the extra accumulator banks |

`tile_mem_bank5` is the file that has to change when the lane count changes, and it is the reason eight lanes is
a resource decision with a measured price rather than a one line parameter change.

**The memory is agnostic to what is inside it.** A weight tile, an activation tile and, one day, a gradient tile
are the same shape and the same block of payloads. The memory does not know which of the three it is holding.

## The three modes

| Mode | What this folder does | What it does not do |
|-|-|-|
| Inference | holds the weight store and the activation tile, and takes the encoder's answer back for the next layer | nothing else |
| Foundation training | **needs more of it.** Two contractions per layer in the backward pass means more accumulator banks and more read ports, and a gradient tile has to be resident alongside the weight tile | it cannot schedule a store update or a gradient accumulation. That is `engine/` and `store_update`, and the latter is **not built** |
| Continual learning | this is where the store lives, and the encoder's write base `enc_base` is a run time register, so the destination of a block already changes while the engine runs | it cannot hold the 1,280 entry continual learning table. `CT_*` describes that table and the block is **not built** |

**A store that lives entirely in block RAM is what makes continual learning possible on this device.** If weights
had to be streamed from DDR, a run time point write would mean a DDR round trip per layer. Because the store is
resident, the encoder's answer can go straight back into memory and the next pass can read it.

## Rules this folder carries

**One write port, two owners, the bridge wins a tie.** Written down because an encoder write that beats a DMA
write is silent data loss on the host side.

**A buffer is held for as long as its consumer reads it, and the consumer decides that.** Not a comment, not an
assumption. That rule came from a shelf that was released one clock too early and cost a whole build.

**Never read a buffer without invalidating the cache on the other side.** The high performance ports write DRAM
and do not snoop the ARM caches, so a raw driver must invalidate before it reads. This cost nine of one hundred
and twenty eight images on the first read out attempt.
