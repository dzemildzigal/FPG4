# ADR-046: the activation source is a per layer choice

## Status

Accepted, 2026-12-04.

## Context

Every layer needs two operands: an input block `a` and a weight block `b`. Each is sixteen payload
codes and one scale code. Their arithmetic is identical. Their **source** is not, and that is the only
place where the architecture of the network reaches into the engine.

| Operand | Layer 1 | Layer N, N greater than 1 |
| :--- | :--- | :--- |
| `b`, weights | streamed from DDR into the tile memory | streamed from DDR into the tile memory |
| `a`, input | the data set. The host owns the only copy. It must stream | **the output of layer N-1. We computed it** |

Today `a` comes from the input stream and nothing else can supply it. That makes the engine a one
layer machine, and every deeper network needs a different answer.

Two candidate answers exist and both already work on silicon:

| Path | Evidence |
| :--- | :--- |
| DDR: the encoded block leaves over the existing S2MM stream and comes back over MM2S | build 54 put S2MM on the wire, 128 of 128 |
| BRAM: the encoded block is written into the tile memory and read back as `a` | the tile memory is already read in exactly that shape |

The choice cannot be made at build time. It follows the network the user builds, and the plan of
`docs/vision.md` P5 is that the user chooses and the generator implements. So it is a field in the
layer descriptor, not a parameter.

## Decision

`a_src` is **one bit per layer** in the layer descriptor.

| `a_src` | `a` comes from | Fabric is idle at the layer boundary |
| :--- | :--- | :--- |
| `STREAM` | the DMA input path, one block at a time | yes, the DDR round trip |
| `STORE` | the layer's own encoded output, held in the tile memory | no |

Three consequences are part of the decision and not implementation detail:

**1  What is written is the encoder's output, never the accumulator store.** The store holds raw
forty eight bit sums, one bank per lane. The lane's `a` input wants sixteen payload codes and a scale.
The encoder produces exactly that shape, so it drops into the memory in the form the lane already
reads. There is no format shifter anywhere.

**2  The mux is on the lane's operand, not on the memory.** One two to one mux per lane over
`payload_t [BLOCK]` and `scale_t`, selected by the descriptor bit. Nothing else changes.

**3  A write port has one owner per clock.** The host streams weights into the same memory. So the
write port is arbitrated, and the arbitration rule is decided separately, not here.

## Consequences

| Effect | Number |
| :--- | :--- |
| mux width, one lane | 16 payload codes at 4 bits plus one scale at 8 bits: **72** |
| mux width, four lanes | **288 bits**, about 290 LUT6 estimated, **not measured** |
| new block RAM | **none.** The block is written into the tile memory |
| new descriptor field | **1 bit per layer** |
| BRAM used today | **35 of 140**, 25 per cent |
| BRAM on the part | 4.9 Mbit, 645,120 bytes |
| layer 1 weights | 784 payloads times 16 outputs: **7,056 bytes** |
| tile memory, one copy | 2,048 words at 72 bits: **18,432 bytes** |

## What this ADR does not decide

| Open | Why it is open |
| :--- | :--- |
| the write arbitration rule between host and encoder | it needs the walk's timing first |
| where in the tile memory an activation block lives | an address range that no weight uses, or a sixth bank |
| whether `STORE` is fast enough at a layer boundary | layer 2 reads one block along the contraction axis instead of 49, so the walk's fixed cost dominates and it has not been measured |

## Correction, 2026-12-04, same day, after reading the engine

The context above says "today `a` comes from the input stream and nothing else can supply it". **That is wrong.** I
wrote it from memory and I did not read `forward_seq.sv` before I wrote it.

`forward_seq` takes `rd_block_a` and `rd_scale_a` from the **tile memory**, through `tile_mem_bank5` bank A. The bridge
writes the stream into the tile memory first. So the activation is already read from the memory, and there is no input
stream in the lane's path at all.

What follows from the correction:

| Claim above | Correct statement |
| :--- | :--- |
| a mux of 288 bits on the lane's `a` input | **no mux is needed.** The lane already reads `a` from memory |
| `a_src` selects between the stream and the store | `a_src` selects **nothing in the datapath**. The next layer's input is the descriptor's `ac_base` pointing at the block the encoder wrote |
| one descriptor bit per layer | still true, and it is the only thing that was right. Zero bits, in fact: no new field is needed |

The decision itself stands and gets cheaper: the encoder writes one word into the tile memory, and the next run's
`ac_base` points at it. The layer boundary is an address.

**What was learned.** I described a datapath from memory instead of reading the file. The file is eighty lines long.
