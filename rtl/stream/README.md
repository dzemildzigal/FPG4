# rtl/stream: getting bytes in from DDR and answers back out

The datapath works in blocks of sixteen payloads with a scale. DDR works in bytes on a wide bus. This folder is
the translation, in both directions.

It is the only place in the engine that knows what an AXI-Stream beat is.

## The files

| File | Module | Role |
|-|-|-|
| `axis_gearbox.sv` | `axis_gearbox` | turns wide AXI-Stream beats into the **one byte per clock** stream that `dma_bridge` reads |
| `axis_block_asm.sv` | `axis_block_asm` | takes that stream and hands over **whole blocks**, each with its scale, with ping pong staging so the next block can be gathered while the current one is being written |
| `dma_bridge.sv` | `dma_bridge` | takes the byte stream and turns **every seventeen bytes into one block**: sixteen payload codes and one scale code |
| `out_stream.sv` | `out_stream` | walks the accumulator store and pushes every answer out on an AXI-Stream |
| `out_path.sv` | `out_path` | the way an accumulator leaves the engine: it reads four accumulators and presents them as one word |

## Why seventeen and not sixteen

The stream carries **one payload code per byte**. The code sits in the low four bits and the high four bits are
zero. Sixteen codes take sixteen bytes and the scale takes one more, so a block is **seventeen bytes**, and that is
why the bridge counts to seventeen. A stream that is off by one byte anywhere in this chain decodes as noise, so
the count is the contract.

**Correction.** An earlier version of this paragraph said a block of payloads is eight bytes and the scale makes
seventeen. That arithmetic was wrong: eight plus one is nine. A packed block is nine bytes (16 codes of 4 bits plus
8 bits of scale). The stream today carries seventeen bytes for nine bytes of information, so 47 per cent of the
stream is padding. The block RAM stores the packed 72 bit form. Only the stream is unpacked.

## Where this folder sits in the engine

    DDR -> stream/ -> memory/ -> engine/forward_seq -> datapath/lane_array
        -> encoder/ -> back into memory/ -> next layer -> stream/out_stream -> DDR

`axis_gearbox`, `axis_block_asm` and `dma_bridge` are the left arrow. `out_path` and `out_stream` are the right
arrow. Between them the data never leaves the fabric, so a two layer model does not have to round trip through
DDR between layers.

## Why the lane count does not change this folder

It does not, at all. This folder moves blocks, and a block is sixteen payloads. Whether the engine behind it has
one lane or sixty four, the same block arrives at the same rate per block, and the same seventeen bytes make it.

The only quantity that changes is **how fast the blocks are consumed**, which shows up as back-pressure and, if
the engine is very wide, as a need for a deeper staging buffer. The protocol does not change.

**Back-pressure, not drops.** That is the rule this folder is built on. When the engine is busy the stream
stalls; it never silently discards a block. A drop counter exists and reads zero in every board run.

## The three modes

| Mode | What this folder does | What it does not do |
|-|-|-|
| Inference | streams the store in once, streams the answers out, 443,329 images per second measured | nothing else |
| Foundation training | **the same path carries gradients in and updated weights out.** A gradient block is seventeen bytes with a scale, exactly like a weight block | it cannot decide what to write back or when. The store update is **not built** |
| Continual learning | the output path is how a store update would reach DDR if the store were ever exported, and the input path is how a new sample arrives each pass | it cannot update the resident store. The store lives in `memory/` and the update is `store_update`, **not built** |

**The output path has one property training will need:** it reports every answer, not a summary. A training loop
has to compare logits against labels, and that comparison can only happen off chip until `softmax_q16` exists.

## Rules this folder carries

**A new source file must be reachable in both build scripts.** `board/check_sources.py` enforces it. Three
separate faults of this kind cost build runs before the checker existed.

**The wrapper and the module must agree on every parameter.** A wrapper that kept `AW=10, DEPTH=1024` while the
design used a deeper ring made the ring wrap at 1,024 and write over the weights. `check_ports.py` compares the
two directly now.

**Back-pressure, not drops.** A drop is silent. A stall is visible in a counter. Always choose the stall.
