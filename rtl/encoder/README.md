# rtl/encoder: from integer answers to a block the next layer can read

The lanes produce integers. A 48 bit accumulator is not a number any other part of the engine can use, because
the next layer wants FP4 payloads with one scale per block of sixteen. This folder makes that change and nothing
else.

It does four things in order: **gather** sixteen answers, **find** the largest one, **snap** the scale that
covers it, and **quantise** all sixteen against that one scale.

## The files

| File | Module | Role |
|-|-|-|
| `collector.sv` | `collector` | four groups of four answers become one block of sixteen, and the block's largest magnitude is measured while the block is still arriving. The shelf stores magnitudes and signs, not signed values |
| `enc_block.sv` | `enc_block` | sixteen answers and their block's largest magnitude in, one FP4 block out: sixteen payload codes and one scale code. **One per engine, not one per lane** |
| `amax16.sv` | `amax16` | the largest magnitude of a block of sixteen, found as the values arrive |
| `amax16p.sv` | `amax16p` | the same maximum, taken `UNITS` values at a time. `UNITS` is 4 today. This is the fast pipelined form the collector uses |

## Why one encoder is not a bottleneck

An encoder serves every lane in the engine, and it serves them by **scheduling**, not by running in parallel with
them. The block time is what matters:

| Quantity | Clocks |
|-|-|
| The feed offers one block | every 28 |
| The encoder needs per block, in one cycle out of the build | 19 |
| The encoder needs per block, today | **21** |
| Stall clocks measured on silicon | **0** |

The encoder is never allowed to be slower than the feed, because a slower encoder would back-pressure the lanes
and the contraction would wait. Rule: **the encoder is scheduled and shared, and the schedule must be faster than
the feed, not equal to it.**

## Where this folder sits in the engine

    DDR -> stream/ -> memory/ -> engine/forward_seq -> datapath/lane_array
        -> encoder/ -> back into memory/ -> next layer -> stream/out_stream -> DDR

The arrow into this folder carries integers. The arrow out of it carries a block of payloads and one scale, and
that block is written straight back into `memory/` at `enc_base`. **What is written is the encoder's output,
never the accumulator store.** That sentence is a decision, and it is the reason a second layer can read the
first layer's result without leaving the fabric.

## Why the lane count does not change this folder

The collector takes `LANES` values per clock and fills a shelf of `BLOCK` = 16 slots. The number of clocks it
takes to fill the shelf is `16 / LANES`. The block of sixteen is fixed by the format, so **more lanes fill the
shelf faster and change nothing else.**

That is the whole scaling story for this folder. One lane fills a shelf in sixteen clocks. Four lanes fill it in
four. Sixteen lanes fill it in one. The encoder behind the shelf does not know or care, because it starts work on
a full shelf either way.

The one real limit: **the encoder is correct only when the layer has exactly sixteen outputs**, because the
collector takes four groups and does not know where an image ends. A layer with a different output width needs
the hardware guard that refuses to encode unless the width is a multiple of sixteen.

## The three modes

| Mode | What this folder does | What it does not do |
|-|-|-|
| Inference | encodes each layer's answers so the next layer can read them. On silicon, 128 of 128 images match Python bit for bit | nothing else |
| Foundation training | **the same act on gradients and on updated weights.** A gradient block needs the same scale-and-quantise as an activation block, and it needs the same error measurement for the store rule | it cannot compute an error, a loss or a step. `store_update` and `softmax_q16` are **not built** |
| Continual learning | this is the mechanism by which a block is produced for the store. The write-back into `memory/` at a run time base is already built and proven | it cannot decide what to write. That is the store projection, **not built** |

**This folder is why FP4 training is possible at all.** Every value that leaves the arithmetic passes through
here and comes out as a legal FP4 block with an integer scale. There is no float anywhere in that path, in any
mode.

## Rules this folder carries

**A block of zeros takes code zero, whatever the point.** Found as a real fault: a zero block has no magnitude,
so the scale that covers it was a value that meant nothing, and the block decoded back as something that was not
zero code.

**The shelf is released on the handover, not on `done`.** Holding it until the encoder finished cost 24
microseconds per image.

**Measure where you are waiting.** The maximum used to be measured after the block was complete. It is now
measured in the collector while the block is still arriving, which is the only time the engine was idle anyway.

**A magnitude belongs where the value arrives.** The 48 bit conditional negate lived in the quantiser and put
eleven carry cells on the critical path. It lives in the collector now, one register earlier, for free.

**A select register in front of the quantisers is mandatory.** Without it the pick multiplexer grew a sixteen
way select per quantiser instead of the two way the arithmetic actually needs.
