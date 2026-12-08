# Roadmap: from one MLP to a general inference and training engine

Status on 2026-12-08, hardware build 93. `python/roadmap_numbers.py` prints every number in this document. The rest come from
`docs/rtl-plan.md`. Each prediction names the measurement that proves it wrong. Where I infer a number and did not
measure it, the text says so.

## 1 The short version

The arithmetic core works at 94 percent of its peak. The whole run works at 74 percent. Three things take the other 26
percent: the read out walks (15 points), the layer boundaries (7), and the layer start, drain and one fill clock (2). The
processor is 1 point, because build 94 deleted forty of the forty one batch setups that used to cost 25, and build 96 removed
the clock the walk wasted between two output elements.

The cost model of one layer was a guess fitted to two runs until 2026-12-08. It is measured now, at twenty shapes from 16 by
16 to 2048 by 16, every answer exact and every case exact to the clock (`rtl-plan` 5.63).

Six steps take the same 784-64-64-10 model from 63,694 to about 540,000 images per second on this chip. Each step has a
prediction, a cost and a falsifier. Every step also speeds up every later model, because none of them touches anything that is
specific to MNIST.

Training in the fabric comes before convolution, recurrent cells and attention. The training step is the first workload that
needs a tensor blocked along a second axis. That decision sets the memory layout of every later block, so I recommend taking it once,
with the smallest model that needs it.

## 2 Words used here

| Word | Meaning |
| :--- | :--- |
| output group | four outputs that the four lanes make together. `forward_seq` calls it a tile |
| fill clock | the one clock at the start of each output group where the sequencer asks the memory for the first block and fires nothing. It is the memory's one clock of read latency, not a lane clear |
| drain | the clocks a layer spends after its last block pair, which is the lane pipeline emptying and the write landing. The run's start plus the drain is the six per layer |
| handshake | the clocks the layer loop spends per image outside the arithmetic and outside the walk: the read out flush and the step to the next image |
| walk | the pass that reads the accumulators, adds the bias, and feeds the next layer through the encoder or sends the answers out |
| boundary | the wait between the end of one layer's walk and the start of the next layer |
| in flight | an image that has started its first layer and has not finished its last walk |
| row | one activation block that uses the weight block that is being read. Today the engine has one row |
| epilogue | everything that happens to an accumulator after the last block pair: bias, activation, residual add, pooling, encoding |
| tile | in chapter 9: a 16 by 16 square of values that shares one scale. Not the `forward_seq` tile of the first row |
| `K`, `N` | the inputs and the outputs of one layer. `K` is the reduction axis |

## 3 Where the time goes

One image takes 1,153 clocks of 10 ns in the 0.1153 s run, which is reported as 0.115 s. Build 94 made one transfer carry the
whole test set, so the four hundred clocks of processor work per image that the previous version of this table carried are now
eleven. Build 96 removed the clock that the walk used to waste between two output elements.

| Part | Clocks | Share | How I know |
| :--- | -: | -: | :--- |
| block pairs, 49 x 16 + 4 x 16 + 4 x 3 | 860 | 74.6 % | formula |
| fill clock, ONE per layer and not one per group | 3 | 0.3 % | measured, `rtl-plan` 5.66 |
| layer start and drain, 6 per layer | 18 | 1.6 % | measured, `rtl-plan` 5.63 |
| read out walks, 35 addresses at 5 clocks | 175 | 15.2 % | measured, `rtl-plan` 5.63. Build 98 halved the beats and this did not move: the cost is `max(beats, latency) + 1`, the latency is four, and the beats fitted inside it (`rtl-plan` 5.69) |
| layer boundaries: 3 handshakes at 6.9, and 59 waiting for the encoder | 86 | 7.5 % | measured idle 261 minus 175 |
| the processor: one transfer, one arm, one poll | 11 | 0.9 % | 0.001 s measured, which is ten register clocks, plus the arm |

**The shape sweep measured the first four rows on 2026-12-08.** Twenty shapes of one layer, from 16 by 16 to 2048 by 16,
every answer exact, and the cost model holds to the clock: one clock per output group, one clock per block pair, six per
layer, and five clocks per address walked. The section is `rtl-plan` 5.63.

That sweep also splits the 86 clocks of the layer boundary, which this table could only measure as a leftover. Three
handshakes at 8.9 clocks are 27, and the other 59 clocks are 19.8 per layer waiting for the encoder, which takes 21 clocks
a block. **The boundary is the encoder.** Section 5.4 is the same fact from the other side.

Images per second does not compare across models, so I use MAC per clock. A MAC is one multiply and one add. The peak is 64
a clock: 4 lanes times 16 products.

| Measurement | Clocks per image | MAC per clock | Share of peak | GMAC per second |
| :--- | -: | -: | -: | -: |
| arithmetic only, 784-64-64-10 | 913 | 60.1 | 94.0 % | 6.01 |
| the chip with its idle clocks | 1,174 | 46.8 | 73.1 % | 4.68 |
| the whole run, build 93, forty one batches | 1,570 | 35.0 | 54.6 % | 3.50 |
| the whole run, build 94, one transfer | 1,185 | 46.3 | 72.4 % | 4.63 |
| **the whole run, build 96, no fill clock** | **1,153** | **47.6** | **74.4 %** | **4.76** |
| builds 57 and 58, one layer 784 x 16, end to end | 290 | 43.2 | 67.5 % | 4.32 |

The 344,590 images per second of build 57 (`rtl-plan.md` section 5.44) and the 63,694 of today measure different jobs. The three layer model has 4.38 times
the MACs of the one layer model and takes 5.39 times as long per image. The per MAC cost grew by 23 percent. The 109,529 images
per second that I quoted earlier is the arithmetic ceiling of the three layer model, with the fill clock and the drain inside
it. The whole run now reaches 86,712 images per second, so the arithmetic is 76 per cent of it, the idle clocks of the walks
are 23 per cent, and the processing system is one per cent.

## 4 Corrections to my earlier proposal

I checked the proposal against the log. Five numbers failed. `docs/rtl-plan.md` records them with the rule that follows.

| What I proposed | Verdict | Reason |
| :--- | :--- | :--- |
| 16 bit image count, one transfer, 0.157 s to 0.119 s | **done, build 94: measured 0.119 s and 84,374 images per second against a prediction of 0.118 s** | 0.0396 s was measured and 0.038 of it is gone. Every image counter is sixteen bits now, and `rtl-plan` 5.64 records the build and the bench |
| a second accumulator bank takes the idle from 0.026 s to 0.003 s | wrong | a second bank hides only the last layer's walk, about 18 clocks an image. The walks of layers 0 and 1 feed the next layer of the same image |
| `milestone_batch.md`: the bank hides 111 clocks | wrong | same reason. Corrected in the file |
| a 64 bit result stream cuts the walk to 2.5 clocks | wrong target | only the last layer leaves on the stream, 12 of 140 words an image. The other walks end in the collector, and the encoder needs 21 clocks a block |
| eight lanes halve the arithmetic | stands, with a better form | rows do it without more weight bandwidth. Section 5.2 |
| packing outputs below 16 saves 37 percent of the head | withdrawn | the last layer is never encoded, so nothing packs |
| 125 MHz saves 20 percent | stands, and it is not a setting | build 95: the worst path is 8.805 ns inside the interconnect and 8.995 ns in the datapath, and the two need different answers (5.65) |
| remove the clock at the start of each output group with a `first` flag, 120 LUT6 | withdrawn, wrong mechanism | the lanes already clear themselves. That clock is the memory's one clock of read latency, so a flag cannot remove it. `rtl-plan` 5.63 measures it at exactly one per group |
| about 105,000 images per second after the overlap | right number, wrong mechanism | interleaving images gives 909 clocks an image in the model, which is 110,000 |
| `engine.md` section 8 split layer 0 into 785 and 80 clocks | wrong | the parts did not sum to 913. Replaced by the table in section 3 |

## 5 What I add

### 5.1 The idle clocks sit on a dependency chain, and only other images can fill them

Inside one image, layer 1 needs the walk of layer 0, and layer 2 needs the walk of layer 1. The 261 idle clocks sit on that
chain. No bank and no faster walk removes the wait. Work from other images fills it. While image j walks layer 0, the lanes
compute layer 0 of image j + 1.

The model in `python/roadmap_numbers.py` schedules the jobs greedily. For today's order it gives 1,145 clocks an image against
1,174 measured. It misses the 29 clocks of the end of image wait. With images in flight:

| Images in flight | Clocks an image, fill clock kept | Fill clock removed |
| -: | -: | -: |
| 1, today | 1,145 | 1,110 |
| 2 | 996 | 972 |
| 3 | 909 | 882 |
| 4 | 909 | 875 |

Three images in flight reach the arithmetic bound. The change needs three things. Each image in flight needs its own
accumulator region: `acc_write_base` already exists and model mode resets it to 0. The encoder write address `enc_idx` needs an
image term: it has none today. The layer sequencer must start the arithmetic of the next image while a walk runs. The bench
comes first, at the size the consumer runs, because fault 24 happened when a bench proved one block and silicon ran four.

### 5.2 Scale with rows, not with lanes

A lane makes one more output. A row makes the same outputs for one more image, with the weight block that is already being
read. The weight blocks are the scarce part: four lanes read 36 bytes of weights a clock, which is 3.6 GB/s at 100 MHz. A row
adds one activation read and no weight read. Two rows do the work of eight lanes with the weight traffic of four.

Rows also avoid padding. The 10 output head pads to 12 outputs on four lanes and to 16 on eight. With rows it stays at 12.
Four rows need three more copies of the lane array, 2,583 LUT6 each as measured out of context. That brings the design to about
17,500 LUT6, a third of the chip. That figure is an estimate.

### 5.3 The clock at the start of each output group is a read fill clock, and the flag that was going to remove it cannot

`forward_seq` takes `kb_count + 1` clocks for an output group of `kb_count` block pairs. The extra clock is step 0, where the
sequencer presents the first read and fires nothing, because the memory is registered. The shape sweep measured that clock
at exactly one per group over twenty shapes (`rtl-plan` 5.63). It costs 35 clocks an image here, 3.8 percent of the
arithmetic, and on a layer with `K = 64` the group takes 5 clocks for 4 clocks of work.

The earlier proposal was a `first` flag that loads instead of clearing, worth 30 LUT6 a lane. **I withdraw it.** The lanes
clear themselves on the marker of their last block, so there is no clear to replace. The clock goes away only if the closing
fire of one group also presents the first read of the next group: the memory port is idle on that clock, so the next
group's first fire can land one clock later. That is a change to the two address paths in the sequencer, which is where this
design's longest path already runs, and I have no area estimate for it.

The gain stays 35 clocks an image. For a model of thin layers it is much more, because a group of a 64 input layer is five
clocks and one of them is this.

### 5.4 The encoder rate limits thin layers and sets the speed of training

The encoder makes one block of 16 values in 21 clocks, which is 0.76 values a clock. A wide layer hides that. Two cases do not.

A thin layer produces a block every `K / (4R)` clocks. For `K = 64` and one row that is 16, so the encoder at 21 is the
limit. With four rows it is 4.

One training step of the fixture at batch 128 encodes 195,200 values: the activation tiles for the weight gradient, the
gradient tiles, the weight tiles for the gradient down, and the store projection of every weight. At 0.76 values a clock that
takes 256,200 clocks, which is more than the 232,704 clocks of arithmetic in the step. At 4 values a clock it takes 48,800,
21 percent. The encoder must accept a block every 4 clocks before training can run at the speed of the lanes.
`rtl-plan.md` section 5.50 measured the shapes of the current encoder. None of them is pipelined. A new encoder with an
initiation interval of 4 is a new design, not a faster state machine.

### 5.5 The DDR rule

One weight block is 9 bytes: 64 bits of payload and 8 bits of scale. Four lanes read 36 bytes a clock. The DDR3 of the board
gives 2.1 GB/s at peak (ADR-041), which is 21 bytes a clock at 100 MHz. So every weight block fetched from DDR must serve 1.7
rows at peak and 2.4 rows at 70 percent of peak. Plan for four. The current model never meets this, because all 54,912 weights
sit in block RAM. The store holds 4,096 blocks, which is 65,536 weights. Everything above that streams from DDR and obeys the
rule. Interleaving images and adding rows both raise the number of rows that share a fetch.

### 5.6 The second ruler, and it is done

ADR-001 calls the 784-64-64-10 model a test fixture and a ruler. The speed work above now optimises against that one ruler. I
propose a second one: a shape sweep. Run one layer for each `(K, N)` that fits in 4,096 blocks, for example `K` in 16, 64,
256, 784 and `N` in 16, 64. Report clocks, MAC per clock and the share of peak. The formulas predict every cell. The sweep needs
no hardware change and no build. It tests the inferred `a = 1` and `b = 6` of section 3, and it shows where the engine loses
on the shapes that convolutions, recurrent cells and attention will produce.

Prediction: arithmetic clocks of one layer are `(N/4) x (K/16 + 1) + 6`. Falsifier: any cell off by more than 3 clocks.

**Run on 2026-12-08, `rtl-plan` 5.63.** Twenty shapes, 160 of 160 images exact, and every case is exact to the clock, so the
largest residual is 0.00 against a falsifier of 3. The sweep also measured the read out at 5.000 clocks per address, the
handshake at 8.9 clocks per image, and the encoder's 19.8 clocks per layer boundary. It found one thing this document had
wrong: the clock it called a clear clock is a read fill clock. Section 5.3 is corrected.

### 5.7 Zero block skipping is data dependent

`engine.md` section 5 measured that 41.5 percent of the input blocks of the first layer on MNIST are all zero, because the border of
every image is blank. Skipping them cuts layer 0 from 784 to about 460 clocks. That number belongs to MNIST, so I keep it
out of every headline figure. The skip is general in two places: the zero padding of convolutions and the masks of attention.
Build it when convolution needs it, and measure the skip rate on each workload first.

### 5.8 A model compiler

Every fixture so far has a hand made memory map in `model3_board.py`: the weights at 960, the ring at 304, the encoder blocks
at 892 and 896. Faults 11, 14, 19 and 23 are wrong addresses, wrong units or wrong strides in this kind of code. A general
engine needs a program that takes a list of layers and produces the weight image, the descriptors, the bias image, the
expected outputs and a check that no regions overlap. The descriptor list is the architecture (ADR-042), so the program that
writes it is part of the product. I recommend writing it before convolution, because convolution multiplies the number of regions.

## 6 The speed ladder

Chip clocks come from the model of section 5.1 and the rows model of section 5.2. A run is 10,000 images, and the host now
costs 0.001 s for the whole run, which is one arm and one poll.

| Step | Change | Chip clocks an image | Run | Images per second | Cost | Falsifier |
| -: | :--- | -: | -: | -: | :--- | :--- |
| 0 | build 93, forty one batches | 1,174 | 0.157 s | 63,694 | | |
| 1 | 16 bit image counters, one transfer for the set | 1,174 | **0.119 s** | **84,374** | 33 LUT6, 49 flip-flops, measured | **done**: the prediction was 0.118 s |
| 1b | the clear fanned out by a tree (`rtl-plan` 5.65) | 1,174 | 0.119 s | 84,285 | 7 flip-flops, measured, and +0.473 ns of slack | **done**: no clock moves |
| 2 | no fill clock: the closing fire presents the next group's first read | **1,142** | **0.115 s** | **86,712** | 121 LUT6, 35 flip-flops, 0.486 ns of slack, measured | **done**: the prediction was 1,139 clocks, and the three that remain are one per layer |
| 3 | interleave, 4 images in flight | 875 | 0.0885 s | 113,047 | regions and a sequencer change, no new memory | above 1,000 clocks with 4 in flight |
| 4 | two rows | 438 | 0.0448 s | 223,455 | about 2,600 LUT6, one more read port, a second accumulator set | above 520 clocks |
| 5 | clock 125 MHz | 438 | 0.036 s | 277,767 | two clocks and a crossing on the register interface, and one register between the sequencer's address add and the tile memory (`rtl-plan` 5.67) | WNS below 0 at 8.0 ns |
| 6 | four rows, encoder 4 values a clock, walk 2 clocks | 219 | 0.0185 s | 539,990 | about 5,200 LUT6 more, the encoder redesign | above 260 clocks |

Step 6 reaches 540,000 images per second at 125 MHz and 437,000 at 100 MHz. I treat 17,500 LUT6 and about 540,000 images per
second as the ceiling of this chip for this model. Each step is a separate build with its own measurement before the next
starts.

### Where the walk speed matters

After step 3 the walk speed does not matter for this model. It matters when the arithmetic of a layer is shorter than its walk.

| Clocks an image | walk 5 | walk 2 | walk 1 |
| :--- | -: | -: | -: |
| the fixture, 1 row | 875 | 876 | 876 |
| the fixture, 4 rows | 219 | 219 | 219 |
| four layers of 64 x 64, 1 row | 319 | 280 | 280 |
| four layers of 64 x 64, 4 rows | 319 | 128 | 70 |

The arithmetic of the four thin layers alone is 256 clocks at one row and 64 at four rows. A thin network on a wide array needs
a fast walk and a fast encoder. The fixture does not show this, which is why the second ruler in section 5.6 matters.

### The clock

100 MHz is the project setting, and it was Dzemo's decision. 125 MHz needs a period of 8.0 ns, so every routed path above 8.0 ns
stands in its way, and **build 95 changed which paths those are** (`rtl-plan` 5.65).

| Path, build 97 | Delay | Where it lives |
| :--- | -: | :--- |
| the weight address add into the tile memory | **8.090 ns** | the datapath, and the one that argues with 125 MHz |
| the encoder window to its scale | 9.030 ns in build 96 | the datapath |
| AXI read address into the interconnect | 8.805 ns in build 96 | the interconnect's clock, not the datapath's |

The first one does not need a faster clock at all: it is an address crossing a switch, and the switch can stay at 100 MHz while
the datapath runs at 125. **So step 5 is two clocks and a small crossing on the register interface, not a pipeline through the
datapath.** What the datapath owes 125 MHz is about one nanosecond off the tile memory's clock to out, and that is a real job:
one level of the lane's first decode, or a memory read address that arrives earlier. Builds 63 to 73 took about 1.3 ns off the
worst path with ten levers, so the size of the job is known and it is ten levers again, not one. It pays 25 percent for every
model. I recommend doing it last, because every RTL change in steps 2 to 4 moves the paths again.

## 7 Four balance rules

These rules say when a part of the engine stays hidden behind the arithmetic. Each one is a formula that the board can check.

| Rule | Formula | Today |
| :--- | :--- | :--- |
| the walk hides behind the arithmetic | `K / 16 + c >= w x R`, with `c` the fill clock, `w` the walk clocks an address and `R` the rows | `c = 1`, `w = 5`, `R = 1`: needs `K >= 64` |
| the encoder keeps up | encoder clocks a block `<= K / (4R)` with `c = 0` | 21, so `K >= 84` at one row |
| a weight fetch from DDR serves enough rows | rows per fetch `>= 4` | not reached, nothing streams yet |
| training does not wait for the encoder | `>= 4` values a clock | 0.76 |

Smallest `K` for which the walk hides, with `c = 0`:

| Rows | walk 5 | walk 2 | walk 1 |
| -: | -: | -: | -: |
| 1 | 80 | 32 | 16 |
| 2 | 160 | 64 | 32 |
| 4 | 320 | 128 | 64 |

## 8 Inference building blocks

Convolution, recurrent cells and attention are all GEMMs with a different address pattern and a different epilogue. `vision.md`
section 3 says the same: the seam is the sequencer and the non-linear block. I split the missing parts into eight primitives.

| # | Primitive | What it does | State |
| -: | :--- | :--- | :--- |
| 1 | block GEMM | the lane array | built |
| 2 | address pattern | a loop nest with strides, windows and zero padding in the sequencer | three counters in `forward_seq` |
| 3 | epilogue chain | bias, activation, residual add, gate multiply, max pool, encode | bias, ReLU and encode built |
| 4 | table activation | one 256 entry table in one block RAM gives sigmoid, tanh, GELU, SiLU, exp and log | not built. `fixp_softmax.py` has the exp and log tables |
| 5 | row reduction | a sum, a maximum or a sum of squares along one row: softmax, norms, average pool | not built |
| 6 | transposing tile encoder | writes a tensor blocked along another axis | not built |
| 7 | wide state registers | the cell state of a recurrent layer and running statistics, at 16 bits and more | not built |
| 8 | streaming bridge | DDR to block RAM tiles, ahead of the lanes (ADR-041) | not built, no area estimate |

| Model family | Needs beyond what is built | Size |
| :--- | :--- | :--- |
| convolution: LeNet, AlexNet, VGG, ResNet | 2 for windows, with the zero padding as zero blocks. 3 for max pool and the residual add. 8 from AlexNet up | medium, bridge large |
| YOLO | the convolution set, 4 for SiLU or leaky ReLU, 2 for upsample and concat (addressing only). Decoding and non-maximum suppression stay on the PS | medium after convolution |
| recurrent: LSTM, GRU | 4 for sigmoid and tanh, 3 for the gate multiply and the cell update, 7 for the cell state | small |
| transformer | 2 for head slicing and the key value cache, 4 for GELU and exp, 5 for softmax and LayerNorm, 6 because V needs blocks along the tokens, 8 for long caches | large |
| training of any of them | 6, the backward sequencer and the optimizer sweep | chapter 9 |

A convolution needs a clean channel layout. Keep channels as the fastest axis and pad them to a multiple of 16. The encoder block
that the walk produces is then 16 channels of one pixel, and the next layer reads it unchanged. Padding costs the first layer
of an RGB network 5 times its work, which is cheap because that layer is small.

LayerNorm and RMSNorm need a sum of squares, an inverse square root from a table, and one scale per row. The per channel gain
folds into the weights of the next layer offline. The per row scale needs one multiply per row, or a rounding to a power of two
that the block scale absorbs. That rounding costs accuracy, and Python must measure the cost before any hardware exists.

### Fixtures and end conditions

Each block gets a model that fits in block RAM, as the MNIST model did. Each ends when every logit of the test set is exact
against the Python integer model.

| Fixture | Weights | It proves |
| :--- | -: | :--- |
| LeNet-5 on MNIST | about 61,000 | window addressing, max pool |
| GRU over the 28 rows of an MNIST image | about 18,000 | table activation, gate multiply, state registers |
| one attention layer over 49 patches of 16 values, width 64 | about 35,000 | softmax, norm, the tile encoder, V blocked along tokens |
| the first convolution and one fully connected layer of AlexNet, from DDR | 34,944 and 37.7 million | the streaming bridge |

### What AlexNet and YOLO cost

AlexNet has 61 million weights and 724 million MACs. Its weights take about 34 MB at 4.5 bits each, which fits in the 512 MB of
DDR. On four lanes at 100 MHz at full speed it needs 113 ms an image. With 16 lanes at 125 MHz (step 6) the peak is 32 GMAC per
second and the bound is 23 ms, or 44 images a second. At 70 percent that is 31 images a second.

YOLOv8n at 640 by 640 has 3.2 million weights and 8.7 GFLOPs by the Ultralytics count. I take one MAC as two FLOPs, so that is
about 4.4 GMAC. At step 6 and 70 percent that is about 200 ms, 5 images a second. At 320 by 320 it is 20 images a second.
These are estimates of the arithmetic bound. They ignore the feature maps, which exceed block RAM and also stream from DDR.

## 9 The training pipeline

### 9.1 What a step is

`python/fixp_train.py` holds the loop. It trains MNIST from scratch to 96.96 percent, the mean of three seeds, with no float
anywhere. One step does these things for each batch:

1. The forward pass in FP4 blocks along `K`, with the rotation of rung L8.
2. Softmax and cross entropy, in integers, giving the gradient of the last layer.
3. For each layer from the last to the first: the weight gradient `dW = A^T dZ`, which reduces over the batch, and the
   gradient down `dA = dZ W^T`, which reduces over `N`. The operands are 16 by 16 tiles with drawn payloads and scales
   rounded up (ADR-032, ADR-033).
4. Integer Adam: `m` at 16 bits with a block exponent, `r = 1/sqrt(v)` on a 6 bit half octave grid, bias correction from the
   `c_t` table.
5. The store projection: the weights minus the step, encoded again with a drawn payload, and the rounding error injected back
   into `m` (ADR-035, ADR-036).

The fabric runs step 1 only. No training block exists in SystemVerilog.

### 9.2 The stages

Each stage follows the project rule: a Python integer model and a vector file first, then the bench, then the board.

| Stage | Block | Python reference | Gate |
| :--- | :--- | :--- | :--- |
| T0 | encoder with an initiation interval of 4, and a holding slot in the collector | `encode_blocks` | 26 benches stay green. The 4 block bench passes at 4 clocks an address |
| T1 | transposing tile encoder, 16 by 16, drawn payload, scale rounded up | `encode_tiles` | tiles of A, dZ and W bit exact |
| T2 | backward sequencer: loop orders for `dW` and `dA`, micro batch of 16 images as one block along the batch | the GEMM parts of `backward_fp4` | `dW` and `dA` of 3 layers bit exact |
| T3 | softmax and cross entropy in the fabric: a 256 entry exp table of 31 bits and a log table | `fixp_softmax.softmax_ce_int` | `dZ` in Q30 and the loss exact |
| T4 | rotation 16: 4 stages of add and subtract in the encoder front | `rot_fwd`, `rot_bwd` | exact |
| T5 | optimizer sweep: `m` and `r` update, `adam_delta`, `step_at`, store projection, injection, state rounding | the inner loop of `train_step` | one layer, one step: store and state bit exact |
| T6 | step controller: the descriptor list of a whole step, the batch loop, the `lr` register | `train_step` | one step bit exact, then ten, then an epoch |
| T7 | P4: MNIST from scratch on the board | `run_train` | weights after steps 1, 10 and 100 equal Python bit for bit. Final accuracy inside the seed spread 96.77 to 97.22 |

Three design facts keep this small. The weight gradient `dW` of a layer is computed for one weight tile with the whole batch
in the reduction, and the walk feeds the optimizer directly. Nothing stores a gradient tensor. The ADR-038 state memory is 28
bits a weight, which is 41.7 block RAM tiles for the fixture. The tile encoder is the same block that attention needs for V.

### 9.3 Budget and speed, estimated

| Item | Estimate | Source |
| :--- | :--- | :--- |
| block RAM now | 31 of 140 | build 93 |
| optimizer state | +42 | ADR-038 |
| activations and tiles of one batch of 128 | +17 to 29 | 17 if the input images stream in a second time for the backward pass, 29 if the whole forward cache stays on chip. 116,736 activation values at 4.5 bits are 14 tiles |
| tables for exp, log and `c_t` | +3 | `fixp_softmax.py`, rtl-plan 13.1 |
| total | about 93 to 105 of 140 | sum |
| arithmetic clocks of one step, batch 128 | 232,704 | forward 112,384, `dW` 110,080, `dA` 10,240 |
| encoder clocks at 4 values a clock | 48,800 | section 5.4 |
| optimizer sweep at 4 weights a clock | 13,728 | 54,912 weights |
| time of an epoch of 469 steps at 100 MHz | 1.09 to 1.38 s | overlapped and serial |
| Python, one epoch | about 89 s | `experiment_fixp_full_grid.md` |

That is about 65 to 80 times faster than the Python loop, if the encoder and the optimizer overlap with the lanes. LUT counts
for T1, T3 and T5 do not exist in the project yet. The two multipliers of `adam_step` (32 by 6 and 24 by 20 bits) decide the
area, and they must be built in logic under the rule of zero DSP blocks.

### 9.4 Why training comes before convolution, recurrent cells and attention

1. A training step uses three GEMMs with three reduction axes. That forces the transposing tile encoder and the loop orders of
   T1 and T2. Every later block inherits that layout. If convolution comes first, its layout has no transposed copy and
   needs rework later.
2. The smallest model that uses all of the machinery is the MLP we already run. A new architecture mixes two new problems.
3. The Python loop and its vectors exist, so each stage has a bit exact reference today.
4. The board then trains the model that it serves.
5. Each new block afterwards ships with its forward pass and its backward pass together. The backward of a convolution is two
   GEMMs with address patterns: a convolution with flipped kernels for `dA`, and a reduction over batch and positions for `dW`.
   A recurrent layer needs a longer reduction axis for `dW`. Attention adds a softmax backward, which is a row reduction.

The costs are real. It is a long road with no new architecture on the board for a while. The optimizer state also grows with the
model. ADR-038 puts Adam at 29.8 percent of the block RAM for the fixture, and a model above about 158,000 weights needs the DDR
bridge (ADR-041) or Adafactor, which costs 4.9 points of accuracy on the MNIST-1D ruler. Two risks stay open. A micro batch below 16 cannot fill a
block along the batch. The rotation of rung L8 is in the Python recipe and not in the fabric, and its gain in the ruler was 0.80
points.

What does not need to wait: the table activation, which T3 needs anyway, and the design of the streaming bridge, which has no
dependency on training.

## 10 Order of work

| # | Work | Ends when | Build |
| -: | :--- | :--- | :--- |
| 1 | shape sweep on build 93 | **done 2026-12-08**: twenty shapes, 1.0000 and 6.0000, residual nought (`rtl-plan` 5.63) | none |
| 2 | ~~step 1: 16 bit counters, one transfer~~ | **done in build 94: 0.119 s, 84,374 images per second, 120,000 of 120,000 exact** | 94 |
| 3 | ~~the clear fanout, before anything else~~ | **done in build 95: +0.856 ns, seven more flip-flops, no LUT6, answers unchanged** | 95 |
| 4 | ~~step 2: no fill clock~~ | **done in build 96: 1,142 chip clocks, 0.115 s, 86,712 images per second** | 96 |
| 4b | ~~the encoder's pick counter, which was the worst path and sits at the layer boundary~~ | **done in build 97: +0.808 ns, the encoder is out of the worst ten, 473 LUT6 spent, clocks did not move** | 97 |
| 4c | ~~the result stream, sixty four bits and two words a beat~~ | **done in build 98: FALSIFIED. The walk still costs 5.000 clocks an address, because `max(beats, latency) + 1` and the latency is four. 87,234 images per second against 86,702. Kept for the stream's occupancy, not for the speed** | 98 |
| 4d | ~~each image gets its own words in the accumulator store~~ | **done in build 99: no clock moved, no answer moved, 120,000 exact. It is the permission the overlap spends, not a speed change. 23 LUTs and 0.104 ns of slack** | 99 |
| 5 | step 3: interleave, bench first at the 4 block size | 1,000 clocks or fewer with 4 images in flight | 98 and up |
| 6 | T0 and T1: the encoder with interval 4, the tile encoder | benches, then 4 clocks an address on silicon | 100 and up |
| 7 | T2 and T3: backward GEMMs, softmax in fabric | `dW`, `dA` and `dZ` bit exact | |
| 8 | step 4: two rows | 520 clocks or fewer | |
| 9 | T4 to T6: rotation, optimizer, step controller | one step bit exact | |
| 10 | T7, which is P4 | MNIST trained on the board | |
| 11 | model compiler, then primitives 2 to 5 and the LeNet and GRU fixtures | every logit exact | |
| 12 | the streaming bridge, tested with the AlexNet layers | exact logits and a time | |
| 13 | attention fixture, then steps 5 and 6 | exact logits, then clocks | |

**The order changed on 2026-12-08, and the reason is in the numbers.** Build 94 left the design with +0.383 ns of slack, its
worst path 9.313 ns from the CTRL clear bit to one of seventy five copies of the clear register, and **8.857 ns of that is
one routed net with seventy five loads and no logic on it.** That path is the clear of the engine, which the software sets
and holds, so it has all the time in the world and it must not be the design's limit. The fanout fix comes first for three
reasons. It touches one file and it changes no behaviour that a bench or a driver can see. It costs one clock of latency on a
signal that is already held for microseconds. And it is **the cheapest of the three jobs that stand between this design and
125 MHz**, which step 5 needs; a datapath pipeline would cost area and a rerun of every bench, and it would still be behind a
9 ns net. Step 2, the fill clock, comes after it and reaches the sequencer's address path, which is easier to judge with the
slack restored.

**Build 95 confirms the reasoning and sharpens the third reason.** The clear is gone from the worst-path list, the slack is
+0.856 ns, and the list now says something the order could not say before: the design's worst path is an AXI address crossing
the interconnect, so **the 125 MHz job is a clock domain split and about one nanosecond of the lane's first decode, which is
two jobs and not one.** That is why the fanout came first: it was the only one of the three that could be done without
touching arithmetic.

Rows 2 to 4 are the only ones that touch no new concept. Row 1 is software only. I recommend starting with it, because it tests the
model that every later number rests on.

## 11 Decisions for Dzemo

| # | Decision | My recommendation |
| -: | :--- | :--- |
| 1 | remove the fill clock by letting the closing fire present the next group's first read | yes for the cycles. It is a sequencer address change, not a flag, so it needs a timing plan and no area number yet |
| 2 | training before convolution, recurrent cells and attention | yes, with T0 to T3 first and the optimizer after |
| 3 | the shape sweep as a second ruler | **done**: it confirmed the model exactly and corrected the name and the mechanism of the per group clock |
| 4 | keep 100 MHz until step 4 ends, then a timing sprint | yes |
| 5 | the first fixtures: LeNet-5, a GRU on MNIST rows, one attention layer | yes, all inside block RAM |

I do not recommend more lanes before interleaving, a wider result stream, a second bank alone, or zero block skipping as a
headline number.
