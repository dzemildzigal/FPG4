# rtl/engine: the sequencer that walks a layer, and the wiring that holds the layer together

The datapath knows how to contract one tile. This folder knows **in what order** to walk the tiles of a layer,
**where** each block lives in memory, **when** to fire, and **where** the answer goes.

It holds no arithmetic. That is the point of it. If a file in this folder ever computes a payload or an exponent,
that computation belongs in `number/` or `datapath/`.

## The files

| File | Module | Role |
|-|-|-|
| `forward_seq.sv` | `forward_seq` | the sequencer. It walks a GEMM tile through the tile memory and the four lanes: it produces the addresses, the block strobes and the last block marker, and it collects the finished accumulators |
| `fwd_engine.sv` | `fwd_engine` | **the whole forward engine of one layer, wired from the blocks below it.** It adds no arithmetic, no state machine of its own and no decision. It is the picture of the layer: lanes, store, collector, encoder, output path |
| `relu.sv` | `relu` | keep the positive values, zero the rest. The non-linear step between two layers, with a run time enable, so that "no activation" is a configuration and not a rebuild |
| `rng.sv` | `rng` | a sixteen bit linear feedback shift register. The draw the store rule needs: no divider, no table, one bit of state per stage |

## The walk, in one line of clocks

For each layer the sequencer repeats, once per block along the reduction axis:

1. put the address of the next block of A and the next block of B on the tile memory
2. wait for the two blocks to arrive
3. fire the lanes for one clock
4. step the reduction counter

When the reduction ends, the last block marker travels down the lane with the data, so the accumulator learns
"this was the last one" on the clock the sum is final and on no other clock. That marker replaces an older
detector which looked for a bubble in the pipeline and therefore needed the sequencer to stop firing for six
clocks after every output element.

## Where this folder sits in the engine

    DDR -> stream/ -> memory/ -> engine/forward_seq -> datapath/lane_array
        -> encoder/ -> back into memory/ -> next layer -> stream/out_stream -> DDR

`forward_seq` is the file that owns that loop. `fwd_engine` is the file that names every block in it. `relu` sits
between the accumulator store and the encoder. `rng` is only read by the store rule, so in inference it is idle.

## Why the lane count does not change this folder

The sequencer walks **output elements and blocks**, not lanes. It tells the array "contract this tile" and the
array decides how many output elements that is, in parallel.

One number does depend on the lane count: **the number of clocks per output element group**, which is
`outputs / lanes`. The sequencer computes addresses from the output index, so widening the array from four lanes
to eight halves the number of group steps and changes no address arithmetic.

This is what makes the engine cross-architectural. The sequencer is written against "some number of lanes",
`lane_array` is a `generate` over `LANES`, and `encoder/collector` fills its shelf in `16 / LANES` clocks. Pick
how many lanes you want and the same sequencer walks it.

## The three modes

| Mode | What this folder does | What it does not do |
|-|-|-|
| Inference | one forward walk per layer, in order, with `relu` where the model wants it | nothing else |
| Foundation training | a forward walk exists. **The backward walk does not.** Training needs the layers visited in reverse with two contractions each, and needs the loss at the end. `backward_tile` and `softmax_q16` are **not built**, so no training order exists in RTL yet | walk backwards, compute a loss, or hold two sets of gradients |
| Continual learning | the same forward walk, repeated forever, with the store written between walks. The write-back base `enc_base` is a register, so the destination already changes at run time | decide when to update the store, or what the update is. `store_update` is **not built** |

**The mode is a sequence of walks, not a different engine.** Inference is one walk per layer. Training is one
walk forward and two walks backward per layer, plus four blocks that do not exist yet. Continual learning is the
inference sequence plus a store update between passes. The sequencer is the file that will be extended to hold
those orders, and that extension has not been written.

## Rules this folder carries

**The activation source is one bit per layer: `STREAM` or `STORE`.** There is no source multiplexer, and it was
an error to look for one. The next layer's input is an **address** (`ac_base`), so choosing an input is choosing
where to read, not which wire to listen to.

**A layer descriptor must be per layer.** The descriptor registers exist today but they are not yet per layer, so
a two layer run cannot be configured in one pass. That is the next piece of work on this folder.

**Never hard-code a register address in the driver.** The addresses come from the handoff file, and the register
file in `registers/` is the only place that knows them.

**The step and the exponent travel together.** Any value that is narrowed is narrowed with the exponent that
describes it, in this folder as much as in `datapath/`.
