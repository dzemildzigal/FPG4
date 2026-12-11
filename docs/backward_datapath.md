# The backward pass in the fabric: one new idea, five small steps

**Date**: 2026-12-08. **Status**: plan, not built. This file replaces the `dW` plan I wrote in
`docs/rtl-plan.md` section 5.92, which was wrong and is withdrawn there.

## 1. The mistake, stated plainly

I planned a transpose buffer of 64 by 16 values, and a loop that copies `A` into it so the batch becomes the
contraction axis. That is a specialised answer, and it contradicts a decision this project already made.

`docs/ADR/experiment_ALL-transpose-is-encoder.md` (ADR-024) says, in its own words:

> The transposed blocking is a decision about the encoder and about the store. The lane, the block sum, the
> scale product and the accumulator do not change.

and

> For a 1D block and a 16 by 16 tile the device needs no mode bit, because 1D and 16 by 16 present the same
> thing to a lane.

A lane consumes sixteen values and one scale along a reduction axis. It has no idea which axis of the tensor
those sixteen values came from. So the transpose is not an operation the datapath performs. It is a decision
about **which sixteen values the encoder puts into one record**. I ignored that and designed a copy machine.

## 2. The rule that makes every transpose free

**Definition, reduction axis.** The axis a GEMM sums over. One lane sums one block of sixteen products along
it. Every GEMM in this project has exactly one.

**Definition, record.** One memory word of the store: sixteen payload codes and one scale code, which is 72
bits. The lane reads exactly one record per operand per clock.

**The rule.** A record holds sixteen values that are consecutive **along the reduction axis of the consumer**.
The encoder writes the record in the order its consumer reads it. A transpose therefore costs nothing at
runtime, because no value ever moves after it is written.

That still leaves one real problem, and it is a memory problem, not a logic problem: `dZ` has two consumers
with two different reduction axes. `dW = Aᵀ dZ` sums over the batch. `dA = dZ Wᵀ` sums over the classes. One
copy of `dZ` cannot be read both ways by a memory that returns sixteen consecutive values.

## 3. The one new idea: a tile in sixteen banks, not a tile in one memory

**Definition, tile.** A square of sixteen by sixteen values that shares one scale code. 256 values, 4.03 bits
each. This is the shape ADR-024 chose and `fixp_train.encode_tiles` implements.

Put the sixteen rows of the tile in **sixteen banks, one row per bank**. Bank `b` holds one 72-bit record: the
sixteen values of row `b`, and the tile's scale.

| Read | What it takes | Cost |
| :--- | :--- | :--- |
| a **row** of the tile, all sixteen values | one bank, all sixteen nibbles of its record | one bank read. Free |
| a **column** of the tile, all sixteen values | one nibble from each of the sixteen banks | sixteen bank reads in parallel, then a 16 to 1 nibble selector per bank |

The column read is a wire, and its price is small: sixteen selectors of four bits over sixteen nibbles, which
is about 320 LUT6 and one level of logic, so it fits an 8 ns clock without a register. The store keeps the same
number of bits it has today, because a tile is 1,032 bits whether it is read by rows or by columns.

**This is the whole change to the memory.** The lane, the block sum, the scale product and the accumulator stay
exactly as they are. This is what ADR-024 asserted and did not draw.

## 4. Where each tensor is banked, and why nothing is copied

| Tensor | Tile axes | Bank | Nibble position | Consumer and its reduction axis | Read |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `W` | output row n, input feature k | `n mod 16` | `k mod 16` | forward: sixteen k for one n | row |
| `W` | the same tile | the same | the same | `dA`: sixteen n for one k | column |
| `dZ` | batch m, class c | `m mod 16` | `c mod 16` | `dA`: sixteen c for one m | row |
| `dZ` | the same tile | the same | the same | `dW`: sixteen m for one c | column |
| `A` | batch m, feature j | `m mod 16` | `j mod 16` | `dW`: sixteen m for one j | column |
| `x` | one image, features | not tiled | not tiled | forward: sixteen k for one image | record |

**Both consumers of `dZ` read the same tile, one by row and one by column.** Both consumers of `W` read the
same tile. `A` is read by column only, so it needs one coding. No tensor is stored twice.

## 5. The one buffer the batch axis needs

The engine streams one image at a time. A tile of the batch needs sixteen images before any record is
complete, so the encoder needs a window of sixteen images.

| Window | Contents | Size |
| :--- | :--- | :--- |
| activations `A` | 16 images by 64 features, 40 bit integers | 5,120 B |
| loss gradients `dZ` | 16 images by 64 classes, 32 bit integers | 4,096 B |

Both are one block RAM each and both are written once per sixteen images. This is not a transpose buffer: the
values arrive in image order and are read in feature order, which is what a window does. Nothing is swapped.

## 6. The four walks, with clocks for the 784-64-64-10 fixture

Each row is one walk of the existing sequencer with a different address pattern and a different reduction
length. The lane count is four.

| Walk | Reduction | Blocks per output | Outputs | Clocks per batch of 128 |
| :--- | :--- | :--- | :--- | :--- |
| forward, layer 1 | k = 784 | 49 | 64 | measured 881 per image, so 112,768 |
| forward, layers 2 and 3 | k = 64, 64 | 4, 4 | 64, 10 | inside the same 881 |
| softmax and `dZ` | classes | 1 | 10 | 117 per image, so 14,976 |
| `dW` layer 3 | batch = 128 | 8 | 640 | 1,280 |
| `dW` layers 1 and 2 | batch = 128 | 8 | 4,096 each | 8,192 each |
| `dA` layers 2 and 1 | classes = 64, 64 | 4, 4 | 64 each | 2,048 each |
| `db`, all layers | batch | exact sum, `dz_colsum` | 64, 64, 10 | 128 each |
| re-encode `W` into tiles | none | 54,912 values at 4 per clock | | 13,728 |
| Adam update | none | 54,912 values at 4 per clock | | 14,224 |

**One training step on 128 images is about 177,000 clocks**, which is 1,385 clocks per image, and 1.85 ms at
96 MHz. The forward pass is 64 % of it. The encoder pass over the weights and the Adam update together are
16 %.

## 7. Build order. Five steps, each with the bench that proves it

Each step is small, each step has vectors from the Python function it must match, and each step leaves the gate
green.

**Step 1. `tile_bank16`: one tile store, sixteen banks, two read modes. BUILT 2026-12-08.**
`PASS: tile_bank16 220 tiles, 183042 checks, 0 failures, 7040 reads in 7040 clocks`. The vectors are the real
weight tiles of the shipped store through the reference's own `encode_tiles`: 196 tiles for layer 1, 16 for layer
2, 4 for layer 3, plus four tiles with one live cell each so a swapped bank or nibble reads a zero instead of a
plausible number. 17 distinct scale codes. The bench writes every tile through the write port, reads every row and
every column against Python cell by cell, and then checks the transpose identity inside itself, all 256 pairs of
every tile. 7,040 reads in 7,040 clocks proves the one clock latency and the one per clock throughput.
Ports: one write port of 72 bits, one address, broadcast; a row read that returns one bank's record; a column
read that returns sixteen nibbles selected by an index. No arithmetic.
Bench: write tiles with known payloads, read every row and every column, compare against the Python tile.
Vectors: `python/tile_bank_vectors.py`, from `encode_tiles` on the real fixture weights.

**Step 2. `amax256`: the tile's maximum. BUILT 2026-12-08, and it needed no new block.**
`amax16p` already streams groups of `UNITS` values until `in_last`, so the tile maximum is sixteen units and sixteen
groups. `PASS: amax256 39 tiles of 256 values, 156 checks, 0 failures, 624 clocks of input, latency 19`. The
latency is 256/16 + 3 = 19 clocks against the module's documented tail. Twenty of the 39 tiles are real weight tiles
decoded at the store's own point; the rest are a single spike at sixteen different positions including the first and
last value of a tile, a negative spike of the same magnitude, a tile of zeros, and a magnitude at the top of the 48
bit port. Tiles run back to back with `start` on the clock after `done`, so a `start` that cleared nothing would
answer with an earlier tile's maximum and the bench would say so.
Sixteen `amax16` blocks and a max tree, so the scale of a tile comes from 256 values and not from 16. This is
the only arithmetic the coarse tile adds.
Bench: 200 tiles against `np.abs(T.reshape(...)).max(axis=(1,3))`, with the extremes first.

**Step 3. `grad_window`: the sixteen-image window. BUILT 2026-12-08.**
`PASS: grad_window two sizes, 3748 checks, 0 failures, 2720 write clocks`. One module serves both windows: 64
features of 40 bits for the layer's input, 16 classes of 40 bits for the loss gradient, and the bench runs both so
the parameterisation is proved and not assumed. No vector file, on purpose: the block has no arithmetic, so every
cell holds `100000 * image + position` and a misplaced row, a misplaced column, an off-by-one position or a stale
cell all produce a wrong number with the cell named in the failure. Two full passes with different and negative
patterns, a `col_valid` timing check, a pipelined run of sixteen reads on consecutive clocks, and one image
overwritten to prove the other fifteen are untouched.
Write one image's vector, read one feature's column of sixteen. Two read modes, one write port.
Bench: write 16 vectors of 64 values, read 64 columns, every value exact and in the right place. This is where
a bank index written backwards would hide, so the bench uses distinct values everywhere.

**Step 4. `dgemm`: one walk that serves `dW` and `dA`.**
`dA` reduces over classes, `dW` reduces over the batch. The sequencer differs only in which address it adds:
the record index or the nibble index.
Bench at the join: one layer's `dW` and `dA` for one batch of 128, against `fixp_train.backward_fp4` on the
same integers, element by element, including the `fit_bits` cut and the `rot_bwd` rotation.

**Step 5. The store update. BUILT 2026-12-08.**
`PASS: store_step 23 cases, 275326 checks, 0 failures, 110120 clocks, 0 saturations reported`. Three of the cases are
whole weight matrices of the shipped store, 55,040 values, with the target and the error from `store_project` itself,
plus twenty synthetic shifts against `shift_rn`. The block owns the shift, the two saturating subtracts and the
counters. **The real projection shifts by zero**, because `train_step` puts the step at the store's point with
`step_at` before `store_project`; the conversion belongs to the Adam step. The rounding shift is now one function in
`fpg4_pkg`, shared with `softmax_tap`. Faults 103 to 106 are in `rtl-plan` section 5.94, and one of them is a
concatenation being unsigned, which made both saturation bounds compare unsigned.

**Step 5, what is still missing: the Adam step itself.** It is its own step and it is not built.
`dW` to Adam to a drawn store code to a write. `intupd` already holds the forms and `python/optim.py` holds the
measured settings. The read-modify-write of one record per clock, with `m` at sixteen bits and `r` on the half
octave grid.
Bench: three Adam steps against `fixp_train`, bit for bit, on a 64 by 64 matrix.

## 8. What does not change

- `rtl/datapath/lane.sv`, `term_mul`, `block_sum16`, `acc48`: untouched. ADR-024 says so and this plan keeps it.
- The forward store and the forward walk: untouched, so the published 120,000 of 120,000 logits and 96.73 %
  accuracy stay exactly as measured.
- `softmax_tap`, `hadamard16`, `dz_colsum`, `grad_relu`: built, gated, and they are the joints this plan feeds.

## 9. The three questions, and Dzemo's answers of 2026-12-08

**1. One copy of `W` or two? Two for now**, with a note to check whether one is enough. The check is one board
run with the tiled store only: 10,000 images, then compare the 120,000 logits and the accuracy against
96.73 %.

**2. Three more point fields per layer? Yes**, and watch the memory. Three nine bit fields per layer is 27
bits of descriptor, which is nothing. The memory to watch is the weight and gradient store, and section 11
gives it: the optimizer state is three quarters of it and ADR-038 already fixed that.

**3. How wide is `dZ`? 40 bits.** Section 10 holds the measurement and the bound.

The questions this section asked are answered. The build order in section 7 stands.

## 9b. The questions as first written

1. **One copy of `W` or two?** A tiled `W` serves the forward pass and `dA` from one copy, and the forward pass
   then holds one scale per 256 weights instead of one per 16. `docs/experiment_block.md` measures that cost:
   1.02 to 2.67 dB of SQNR, and on MNIST it decided nothing (−0.056). A second tiled copy costs 30.9 kB and
   keeps the proven forward path bit for bit. **Recommendation: two copies for now, because the forward path
   is the only thing on the board that is exact today.
   **Dzemo, 2026-12-08: two copies for now, and a note to check whether one is enough.** The check is one board
   run: build with the tiled store only, run the 10,000 image test, and compare the 120,000 logits and the
   accuracy against 96.73 %. `docs/experiment_block.md` predicts about −0.06 points on MNIST and no decision.**
2. **Where does the backward pass get its point?** ADR-048 makes `P` a host field per layer per epoch. The
   gradients carry their own points (`pdz`, `pg`, `pa2` in the reference) and no gradient is shifted onto
   another tensor's point. So the fabric needs **three more point fields per layer**, written by the host. Is
   that inside ADR-048, or does it need its own record?
3. ~~Does the fabric keep the reference's `dZ` at 32 bits?~~ **Answered by measurement on 2026-12-08. See
   section 10.**

## 10. Why the reference cuts at all, and how wide a gradient really is

`fit_bits(a, p, bits=40)` is a **cap, not an operation**. It reads the widest element of a tensor, and when
that element needs more than forty bits it shifts the whole tensor right and raises the point by the same
count. The real value stays the same to within half a unit of the new point. Three facts set the number:

| Fact | Bits |
| :--- | :--- |
| the accumulator path is 48 bits wide | 48 |
| the encoder's stochastic draw allows | 46 |
| a gradient summed over 128 samples can reach | 54 |
| the cap the reference applies to every tensor that enters an encoder or the optimizer | **40** |

The cap exists because an integer tensor has **one point for all of its values**. A tensor that outgrows its
container overflows, and there is no exponent per value to rescue it. So the reference caps the width and
publishes the point it moved to.

**What the fixture actually holds.** One batch of 128 real MNIST images, points from the store, measured with
`fixp_train` itself:

| Tensor | Bits | Point |
| :--- | ---: | ---: |
| `input_int` | 24 | 52 |
| layer 1 activation | 29 | 50 |
| logits of layer 3 | 19 | 61 |
| `zq`, the logits in Q16 nats | 28 | 68 |
| `dZ` at the softmax, Q30 | **24** | 38 |
| `db`, the column sum over 128 images | 29 | 38 |
| `dA` of layer 3 before the rotation | 13 | 49 |
| `dZ` entering layer 2 | 15 | 47 |
| `dA` of layer 2 | 15 | 48 |
| `dZ` entering layer 1 | 17 | 46 |
| times the forty bit cut fired, in any layer | **0** | |

**The disparity was mine and it is now explained.** `softmax_ce_int` returns `p - onehot` in Q30. Each
probability is at most `2^30` and the onehot is `2^30`, so every entry of the last layer's `dZ` lies in
`[-2^30, +2^30]`, which is **32 bits signed, for any data whatsoever**. That is where the 32 in `dz_colsum`
came from, and for the last layer it is exact.

The layers below the last get their `dZ` from `relu_mask(dA)`, and `dA` carries its own point, so nothing
bounds it at 32. The cap is 40. **Therefore the `dZ` tile store and the `dz_colsum` port are 40 bits wide, not
32.** `dz_colsum` needs its `W` parameter raised to 40 and a vector file at that width before it is wired. The
current 32 bit vectors stay as one case, because they are still legal.

## 11. The memory budget, in BRAM36 tiles of the XC7Z020

| Item | Bits | Tiles | Share of 140 |
| :--- | ---: | ---: | ---: |
| Adam state, `m` 16 bits and `v` on the log grid, 28.0 bits per weight (ADR-038) | 1,537,536 | **41.7** | 29.8 % |
| tiled copy of `W`, 54,912 weights, 16 bank tiles | 248,832 | 6.8 | 4.9 % |
| `A` window, 16 images by 64 features at 40 bits | 40,960 | 1.1 | 0.8 % |
| `dZ` window, 16 images by 64 values at 40 bits | 40,960 | 1.1 | 0.8 % |
| the design as built at build 99 | | 31 | 22 % |
| **total** | | **81** | **58 %** |

The optimizer state is three quarters of the added memory and ADR-038 already fixed its format and measured its
fallback: Adafactor gives up 4.90 points on the ruler and saves 10.9 tiles. The tiles and the two windows cost
**9 tiles**, which is 6.4 % of the part, and the two windows can share one memory because no layer needs both
at the same time. That saves one tile.

**Verified arithmetic.** 28.0 bits per weight times 54,912 weights is 1,537,536 bits, which is 41.7 tiles of
36,864 bits, and 41.7 of 140 is 29.8 %, which is the figure ADR-038 prints.

## 12. The wiring pass, and the loop order I got wrong

`dgemm` runs one output element per pass: it clears the lane, feeds every block of the reduction, and reads the
accumulator. That works **when every block of one element's reduction is available at the same time**, and it decides
the order the stores must answer in.

**`dA` fits.** Its reduction is the classes, which is one image's own vector: four blocks of sixteen from one image, all
of them already in `dZ`, one image at a time. The lanes hold the accumulators, four output features at a time, and
`dgemm` as built drives it end to end. Nothing needs to persist between element sets.

**`dW` does not fit.** Its reduction is the batch, and the batch does not sit in one image. With a sixteen image window
the eight blocks of a 128 image batch arrive one window at a time, so the loop order has to be:

    for each batch block of sixteen    (fill the window, 8 windows for a batch of 128)
        for every output pair (m, n0)
            accumulate ONE term

and the accumulators then have to persist across the eight windows. Six hundred and forty of them for the last layer,
four thousand and ninety six for a hidden layer, which means the accumulator store and a read-modify-write per window.
`dgemm`'s order is the other way round: it finishes an element before it starts the next.

**Two ways out, and the choice is memory against complexity.**

| Option | Window | Accumulators | Memory |
| :--- | :--- | :--- | :--- |
| a batch deep window, one pass | 128 images x 64 features x 40 bits | in the lanes, as `dgemm` does | **41 kB, about 9 BRAM36** |
| sixteen image window, eight passes | 16 images x 64 features x 40 bits | in the accumulator store, read and written 8 times | 5 kB, about 2 BRAM36 |

**Recommendation: the batch deep window, 128 images.** It costs seven more block RAM tiles than the sixteen image
window, it keeps `dgemm` unchanged and already gated, and it keeps the accumulator store out of the loop. The vectors in
`rtl/tb/vec_dgemm.txt` are already in exactly that layout, so the wiring pass can be proved against numbers that
already exist. The sixteen image window stays as the documented low memory variant, and the parameter that chooses is
the window depth, not a mode bit.

**This is a correction to section 5, which sized the window at sixteen images and did not check that the loop order it
implied was the one `dgemm` runs.** The sizes in section 11 move by one line: the two windows become one 41 kB window,
which is 9 tiles in place of the 2.2 the sixteen image pair cost, so the total becomes about 88 of 140 tiles.

**What the wiring pass still needs, in order of size:**

1. `dgemm` gains an address phase: the coordinates one clock before `feed`, because `tile_bank16` answers one clock
   after it is asked. Small, and its own bench proves the two coordinate sets are the same.
2. The address generator for one layer's `dW`: `(m, n0, b)` to the activation record, the gradient record and their two
   scale codes. One layer, one bench, against `vec_dgemm` case 0.
3. The same for `dA`, against case 1, which needs the tile store's column read for `W`.
4. Then the loop over layers, and the training step itself.

## 13. The window to the tile store, and the axis assignment that makes the write free

The window holds **integers** at 40 bits. The lane needs **payload codes and one scale code**, which is what a tile is.
So the `dW` path needs an encoder between the two, and the encoder is the piece that decides the tile's axis
assignment.

**Bank = feature, nibble = batch position.** That one choice makes both ends free:

| Step | With banks on the features |
| :--- | :--- |
| fill a tile from the window | the window's COLUMN read is sixteen batch values of one feature, which is exactly one record: bank = feature, nibbles = the sixteen batch positions. One record per column read, **no transpose and no scatter** |
| read the tile for the lane | the tile's ROW read is sixteen batch values of one feature, which is exactly the lane's operand |

The other assignment, banks on the batch, needs a scatter of sixteen nibbles into sixteen banks to write one record and
sixteen records to read one operand. Same arithmetic, sixteen times the traffic.

**The amax spans the tile, so the encoder passes over the window twice.** One scale for 256 values means reading sixteen
columns to find the maximum, then reading them again to code and write. Thirty two clocks per tile at one column per
clock, then four clocks per column for the payloads. For the last layer that is 32 tiles, which is 2,560 clocks; for a
hidden layer at 64 features and 128 images it is 32 tiles as well.

### The numbers, from the real operand

`python/tile_encode_vectors.py` runs the reference on one batch of 128 real images and codes both operands of the last
layer's `dW` with the nearest payload, so the file reproduces to the byte:

| Operand | Shape | Point | Widest integer | Tiles | Distinct tile scales |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `A`, the layer's input | 128 by 64 | 42 | **37 bits** | 32 | 7 |
| `dZ` | 128 by 16 | 38 | **24 bits** | 8 | **1** |

**A fault the fixture caught before any RTL existed.** The first run decoded the activation at the *weight's* point, 32,
instead of the activation's own point, 42, and the integers came out **47 bits** wide against a 40 bit window. The width
is what said so. `backward_fp4` derives the activation's point from its own scale codes (`PA = decode_point(c["asc"])`),
and no code path shared that line with the fixture.

**`dZ` uses ONE scale code for all eight of its tiles**, which says the last layer's loss gradient has a uniform
magnitude across the batch. It is a fact about this model on this data and not a property of the format, so nothing may
rely on it.

### The build, in order

1. **`tile_encode`**: window column in, tile records out, through `amax16p` at sixteen units, `scale_snap` and
   `payload_quant`. Bench against `rtl/tb/vec_tile_encode.txt`, all 40 tiles, every code and every scale.
2. The `dW` address generator: `(m, n0, b)` to one activation record and four gradient records, driven from `ahead`.
3. The `dA` path: the per image `dZ` vector, and the weight tile's COLUMN read for the classes.
4. The layer loop, then the training step.
