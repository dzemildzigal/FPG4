# Batch inference on the board, build 90

This document records the run that took the wall time of one full MNIST test pass from 52.2 s to 0.4 s without changing a
single logit. It holds the mechanism, the three faults that stood in the way, the numbers, and the commands that repeat it.

Run date 2026-12-08. Bitstream build 90. Board PYNQ-Z2 at 100 MHz.

## 1 The job

The engine runs the model 784-64-64-10 from a checkpoint trained with the Python integer loop. One image means three walks.
A walk is one pass of the forward sequencer over the layer: it fires every tile, the four lanes accumulate, and the answers
leave the accumulator store through the way out. The way out adds the bias, applies the activation (ReLU on the first two
layers, none on the last), and hands four answers per address to whatever reads the store.

The earlier run (P2, build 80) armed one DMA transfer per image and read that image's twelve logits out of the accumulator
store. It was correct and it was slow: 52.2 s of wall time for 10,000 images against 0.113 s of engine time. The difference
was the processor.

The goal of this work was to remove that difference. Python dumps all 10,000 encoded windows into DDR once, arms one
transfer per batch, and gathers every answer from memory at the end.

## 2 What a batch is

`start` with `0xBC` set to N runs N images back to back. Inside one run:

| Step | What happens |
|-|-|
| one window | the ring hands over the activation window of the image, 49 blocks of 16 payloads |
| three walks | layer 0 reads the ring, layer 1 reads the block the encoder wrote, layer 2 does the same |
| the answers | leave through the way out after each walk, at store address 0 upward |
| the batch end | after the last layer of the last image, one DMA packet closes |

The accumulator store holds no state between images. Each image writes addresses 0 to 15 (layers 0 and 1, which feed the
encoder) and 0 to 2 (layer 2, which is the answer), and the way out has emptied them before the next image starts.

## 3 The mechanism, in three parts

### 3.1 The way out runs after every layer, because it is the input of the next layer

In model mode a walk does two jobs. It moves answers out of the chip, and it feeds the next layer. The collector gathers
four answers into a group, the encoder turns sixteen groups into one block of payloads plus a scale, and the next layer
reads that block out of the tile memory.

So the start of a walk is not a read-out detail. It is part of the layer schedule. `fwd_top` starts it on `run_done`, the
engine's own one-clock pulse that says the walk finished and its last accumulator write landed.

### 3.2 One packet per batch, and `tlast` is what makes it one

`out_stream` walks one image per layer. Only the walk of the last layer of the last image raises the last beat of the
transfer. The engine exports `batch_last_img`, a level that says the current walk belongs to the last image of the batch, and
`fwd_top` combines it with `e_last`, the descriptor's last-layer flag:

```systemverilog
assign ro_tlast = model_en ? (e_last && batch_last_img) : 1'b1;
```

The DMA therefore sees 12 words per image with gaps between them, and one last beat at the very end. One armed transfer
covers 250 images and the processing system has nothing to do per image.

### 3.3 The answer base is zero in model mode

`acc_img_off` steps by `r_acc_words` per image. In model mode the write path uses `acc_write_base`, latched at the start of
the last layer's walk, and that latch takes the value zero. The store is empty between images, so every image may use
address 0.

Single layer mode keeps the step, because there the processing system reads once at the end and every image needs its own
slot. The counter still steps in both modes; nothing that writes reads it live.

## 4 The three faults that stood in the way

### Fault 21: the walk is the input of the next layer

Builds 82 to 89 started the walk once per batch. That reads layer 0's answers, then layer 1's answers over the top, then
layer 2's, and the encoder sees one block instead of one per layer. Every layer above zero then reads stale memory.

The evidence was on the board for seven builds and it was in a line I had filtered out of my own greps:

| Reading, three layers, one image | Build 80 | Build 89 |
|-|-:|-:|
| `COUNTERS blocks, groups` | 4 blocks | **0 blocks, 0 groups** |
| the twelve logits | 128 of 128 exact | the bias alone |

The fix restores build 80's start and keeps the batch with `tlast`, as sections 3.1 and 3.2 describe.

### Fault 22: a walk end is not a last beat

I folded "this walk is over" into "mark the transfer's last beat" in `out_stream`. The walk of a middle layer then never
returned to idle: `ro_sent` reached 87,648 words, the boundary never went quiet, and the run hung. Two signals now do two
jobs. `walk_end` stops the machine. `last_word` marks the beat, and it is true only when `ends_packet` was latched at the
start of that walk.

### Fault 23: the software read the wrong layer's stride

`board/run3b.py` read the descriptor stride from word index five, which is layer 1's word, instead of index eight, which is
layer 2's. Layer 1 is 16 addresses, layer 2 is 3, so the packet was armed for 64 words per image instead of 12 and the rows
unpacked 64 wide. Image 0 matched and every image after it read zero.

The script now reads word eight and stops if `stride * 4` differs from the model's output count. A wrong stride in software
wears the same clothes as a wrong address in hardware, and this one cost an hour of looking at the fabric.

## 5 The numbers

| Case | Result | Clocks | Encoder blocks |
|-|-:|-:|-:|
| 1 image | 1 of 1 exact | 913 | 8 |
| 3 images | 3 of 3 exact | 2,739 | 24 |
| 12 images | 12 of 12 exact | 10,956 | 96 |
| 32 images | 32 of 32 exact | 29,216 | 256 |
| 10,000 images, 40 batches of 250 | **10,000 of 10,000** | 9,130,000 | 2,000 |

| Measurement | Value |
|-|-|
| logits compared | **120,000 of 120,000 exact**, 0 wrong |
| classification | **9,689 of 10,000 correct, 96.89 percent** |
| arithmetic | 9,130,000 clocks, 913 per image, 109,529 images per second |
| wall time | **0.4 s**, against 52.2 s for the per-image run |
| transfers | 40, against 10,000 |
| drops, lost blocks, stalls | 0, 0, 0 |
| padded columns | answer zero on 10,000 of 10,000 images |

Area and timing of the same bitstream:

| Item | Value |
|-|-|
| worst slack | +0.889 ns at 100 MHz |
| LUT | 9,645 of 53,200 |
| flip-flops | 10,050 of 106,400 |
| block RAM | 31 of 140 tiles |
| DSP | **0 of 220** |
| gate | 25 benches, 0 failures |

The accuracy 96.89 percent belongs to the seed 42 checkpoint. The three-seed mean of the training loop is 96.96 percent, and
that number is a property of the loop, not of this bitstream.

## 6 How to repeat it

The bitstream comes from the build script on a Windows host with Vivado 2024.1, from `rtl/`:

```
gate.bat
vivado -mode batch -source bd_top.tcl
```

Then, from the repository root, with the board at 192.168.0.123:

```
./out/board3b.sh     # three layers, one image, then a batch of 12 with run3b.py 12
./out/acc10k.sh      # the whole test set, 40 batches of 250
```

Both scripts copy their fixture files, verify every copy against a local digest, and refuse to run against a stale file.
`out/acc10k.sh` accepts the batch size as its argument, defaulting to 250.

The fixture files come from `python/model3_board.py`, and the window file from `python/model3_full.py`.

## 7 Where the wall time goes, measured before anything is redesigned

The step after this one is the streaming design, and a design decision needs a measurement of the thing it is supposed to
fix. So the full test set was run with the wall time cut into four parts: the arithmetic, the processing system copying the
activations, feeding the data and waiting for the answer, and the register work around each batch.

| Part | Seconds | Share |
| :--- | -: | -: |
| arithmetic on the chip | 0.091 | 21 % |
| copying the activations on the processor | 0.069 | 16 % |
| feeding and waiting | 0.125 | 28 % |
| register work around each batch | 0.158 | 36 % |
| **whole run, 10,000 images, 40 batches** | **0.443** | |

**The chip was a fifth of the job.** The register work is the largest part, and it was almost all waste: the bias of the
three layers was written again before every batch, seventy one register accesses out of about eighty, and the bias never
changes. The activation copy was waste too: eight megabytes copied out of a buffer that already held them, then flushed,
once per batch, into a per batch buffer that only existed to give the transfer an address.

Both are fixed in `board/acc10k.py` and neither is a hardware change: one staging buffer of the whole test set filled once,
the bias written once before the loop, and each batch fed straight out of that buffer with no copy.

Measured after the change, same bitstream, same answers:

| Part | Before | After | Build 94 |
| :--- | -: | -: | -: |
| arithmetic on the chip | 0.091 | 0.091 | 0.091 |
| copying the activations on the processor | 0.069 | **0.000** | 0.000 |
| waiting for the chip beyond its arithmetic | 0.034 | 0.028 | 0.026 |
| register work around each batch | 0.158 | **0.038** | **0.001** |
| **10,000 images, start to last completion** | **0.443** | **0.157** | **0.119** |
| logits exact | 120,000 | **120,000** | **120,000** |
| images per second | 22,574 | 63,878 | **84,374** |

The chip was 58 per cent of the run after the harness was fixed and the processing system 42. **Build 94 makes the image count
sixteen bits, so one transfer carries the whole test set: the chip is 77 per cent, the idle clocks of the walks are 22, and the
processor is 1.** `docs/rtl-plan.md` section 5.64 has the build and the bench that proved the count.

**What the second accumulator bank is worth, in the same units.** The idle clocks are 261 per image, which is 0.026 s over the
test set. A second bank lets the walk of image i run while image i+1 computes. It hides only the last layer's walk, which is
about 18 clocks an image or 0.002 s. The walks of layers 0 and 1 feed the next layer of the same image, so no bank can hide
them. Another image's arithmetic can hide them, and `docs/roadmap.md` calls that interleaving. An earlier version of this
paragraph said 111 clocks and 0.011 s. That number assumed the next image could start before the last two layers of the
current image had their inputs. It could not.

## 8 What this does not do yet

The engine and the way out still take turns. The way out reads the store after the last layer of image i, and the engine
starts image i+1 only after the boundary goes quiet. Interleaving removes most of that turn: image i+1 computes while the
walks of image i run. `docs/roadmap.md` has the prediction.

The ring is also still fed one window per image. Batch size and the streaming design belong in one decision, because a batch
of one image gives nothing to overlap and a batch of 250 needs the ring to hold windows the engine has not asked for yet.
The ring holds twelve windows and a batch may be two hundred and fifty five images, because `img_n` is eight bits, so the
ring is the limit on how far the feed can run ahead and the width of `img_n` is the limit on the batch. Those two numbers
are the streaming decision and the measurement above says how much of the wall they can reach: register work and copies
first, because they are three times the size of everything the hardware can still win.
