# Vision: FPG4 as a modular accelerator

This document states the target that every other document serves. It is not a
decision about the datapath. `spec.md` stays the authority for numbers.

## 1 The target in one sentence

A user chooses how many lanes, which non-linear block, and which output form
they need, and synthesis builds an accelerator for that choice.

Two examples of the same engine, both built from the same files:

| User | Wants | Gets |
| :--- | :--- | :--- |
| A | one block scaled GEMM lane, activation applied, activated result out | 1 lane, 1 tile memory read port, activation block, output stage |
| B | throughput, raw partial sums, no accumulator | 8 to 10 lanes, no accumulator store, wider output, same arithmetic |

The choice changes parameters and which blocks are instantiated. It does not
change the arithmetic, because the arithmetic lives in one set of files that
every variant imports.

## 2 The words

| Word | Meaning |
| :--- | :--- |
| Block | 16 payload codes that share one scale. The stored unit of FPG4 |
| Payload code | 4 bits, one value of `{0, 0.5, 1, 1.5, 2, 3, 4, 6}` with a sign |
| Lane | one row of 16 payload codes times 16 payload codes, plus the scale factor. One lane produces one output element |
| Lane array | `LANES` lanes read side by side, so one clock retires `LANES` output elements |
| Accumulator | the 48 bit running sum of one output element |
| Store | the weight image in block RAM: payload codes plus one scale byte per block |
| Activation | the non-linear step between layers. ReLU keeps positive values and zeroes the rest |
| Encoder | the block that turns a wide integer answer back into payload codes and a scale, so the answer can be an input |
| Partial sum | the accumulator after a part of the contraction, before the element is finished |
| Sequencer | the block that walks the store and drives the lanes. It holds the loop order |
| Daisy chain | layer N's output stream feeding layer N+1's input stream, with no host in the middle |
| Feature set | the parameters a user picks: `LANES`, accumulator on or off, activation kind, output form |

## 3 The layers of the design, and what each one is worth

Every box below is a set of files. Each file is one small block with its own
bench. A bigger module imports the smaller ones and adds nothing else.

| Layer | Files | Reused by every architecture |
| :--- | :--- | :--- |
| Arithmetic | `payload_dec`, `payload_mul`, `term_mul`, `align_shift`, `acc48`, `block_sum_tree`, `scale_prod` | yes |
| Lane | `lane`, `lane_array` | yes |
| Memory | `tile_mem`, `tile_mem_bank5`, `acc_store` | yes |
| Host path | `axis_block_asm`, `dma_bridge`, `out_stream`, `axil_regs` | yes |
| Encoder | `amax16`, `mag48`, `norm_window`, `payload_quant`, `scale_snap` | yes |
| Non-linear | `relu` | per architecture |
| Sequencer | `forward_seq`, `fwd_engine` | **the seam** |

The seam is the sequencer and the non-linear block. A convolution, a recurrent
cell and an attention head all reduce to block scaled GEMMs with a different
loop order and a different non-linear step. The lane does not care. The tile
memory does not care. The host path does not care.

## 4 The path, in phases, each with a number that ends it

| Phase | Goal | Ends when |
| :--- | :--- | :--- |
| **P0 done** | one lane array, one layer, accumulators out by DMA | 128 of 128 images match the Python model. Done |
| **P1 done** | activation in the fabric | a 784 by 16 ReLU result from the board matches Python element by element, not by argmax. Done 2026-12-04, build 58, 128 of 128 with the activation on and 128 of 128 with it off |
| **P2 done** | more than one layer, loop or chain | done 2026-12-07, build 80. The 784-64-64-10 logits from the board matched Python on 120,000 of 120,000 values, and 9,689 of 10,000 images classified correctly, 96.89 percent for the seed 42 checkpoint. `docs/milestone_p2.md` |
| **P3** | loss and accuracy in the fabric | the loss and the accuracy of one batch match Python |
| **P4** | training, piece by piece | one weight gradient matches the Python integer model bit for bit, then one whole step does |
| **P5** | the engine is configurable | three different user choices build through one generator script, and each one passes the same gate |
| **P6** | a second architecture | the first non MLP block passes the same gate against its own Python model |

P1 to P3 are the inference engine. P4 is the training engine. P5 is what makes
the work reusable. P6 is what makes the claim "cross architectural" true.

## 5 What the next phase needs

The encoder closed P2. A 48-bit answer now becomes sixteen payload codes and a scale, the block lands in the tile memory, and
the next layer reads it. The engine runs three layers of the real model and the whole MNIST test set on silicon.

Two jobs are next, and they belong together:

| Job | Why it belongs with the other |
| :--- | :--- |
| interleaving images across layers | the walk of image i runs while image i+1 computes. A second bank alone hides about 18 clocks an image, interleaving hides about 260. `docs/roadmap.md` |
| the streaming design | the ring hands over one window per image. A batch of one image gives nothing to overlap, so the batch size and the stream are one decision |

The board takes 0.119 s of wall time for 10,000 images, 0.091 s of which is arithmetic. `docs/milestone_batch.md` has the
measurement.

## 6 What P5 needs, and the lesson that is already paid for

A choice becomes silicon through four steps: a parameter set, a wrapper whose
ports and interface attributes match that set, a block design that reads the
wrapper, and a build that checks area and timing.

**The interface attribute is the contract, not the port.** On 2026-12-03 the
wrapper declared a 64 bit stream port while its interface attribute still said
4 bytes, and three block design migrations refused to widen it for that reason
alone. `docs/rtl-plan.md` section 5.43. A generator must write both, or it
produces a design that cannot be connected.

## 7 Where the project stands, measured

| Item | State |
| :--- | :--- |
| Lane array, 4 lanes | 206 clocks per image, 435,418 images/s compute, 344,590 end to end |
| Answers right, 128 images | 128 of 128 |
| Area, build 58 | 7,416 LUT6, 6,976 flip flops, 35 block RAM, **0 DSP** |
| Worst slack | +0.811 ns at 100 MHz |

Build 90, the three layer model with batched read out, measured on 2026-12-08:

| Item | State |
| :--- | :--- |
| The whole MNIST test set | **120,000 of 120,000 logits exact, 9,689 of 10,000 correct, 96.89 percent** |
| Wall time | 0.4 s for 10,000 images in 40 batches of 250 |
| Arithmetic | 9,130,000 clocks, 913 clocks per image, 109,529 images per second |
| Area | 9,645 LUT6, 10,050 flip flops, 31 block RAM, **0 DSP** |
| Worst slack | +0.889 ns at 100 MHz |
| Gate | 25 benches, 0 failures |
| Floats in the training loop | 0, proven by `python/audit_float.py` |
| Non-linear block in the fabric | **ReLU, CTRL bit 2, bit identical to Python** |
| Encoder wired in | **no** |
| Layers in the fabric | **one**, 784 by 16 |
| Training blocks in SystemVerilog | **none** |

## 8 The rules that keep it modular

1. One file, one block, 30 to 100 lines, readable alone.
2. A block has a Python integer model and a vector file before it has RTL.
3. A block has a bench, and the bench must be able to fail.
4. A parameter that a user may choose lives in a package or a parameter list,
   never hard coded in two places.
5. No float anywhere in the datapath. Fixed point only, bit identical to the
   Python model.
6. No DSP. The datapath is logic.
7. A change is measured on silicon before it is kept.
8. A number without its experiment does not enter a document.
