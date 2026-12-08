# P2, the whole MNIST test set on silicon, build 80

This document records the run that closed phase P2 of `docs/vision.md`: the real model, trained with the Python integer
loop, answering the whole MNIST test set on the fabric. It holds what was measured, how the measurement was taken, the four
faults found on the way, and the commands that repeat it.

Run date 2026-12-07. Bitstream build 80. Board PYNQ-Z2 at 100 MHz.

## 1 What P2 asked for

`docs/vision.md` ends P2 when the logits of the 784-64-64-10 model from the board match Python, and the argmax accuracy of
the board matches the trained model on MNIST. The model is 784 inputs, two hidden layers of 64 with ReLU, and 10 outputs.

One image is three walks:

| Walk | Reads | Writes | Activation |
|-|-|-|-|
| layer 0 | the ring window, 49 blocks of weights per output tile | 64 answers through the encoder, 4 blocks | ReLU |
| layer 1 | the block the encoder wrote | 64 answers through the encoder, 4 blocks | ReLU |
| layer 2 | the second encoded block | 10 answers, 12 with padding | none |

The bias belongs to the way out (`out_path`), not to the lane. The engine adds it after the accumulator, before the
activation.

## 2 The result

| Measurement | Value |
|-|-|
| logits compared | **120,000 of 120,000 exact**, 0 wrong |
| classification | **9,689 of 10,000 correct, 96.89 percent** |
| arithmetic | 9,130,000 clocks, 913 clocks per image, 109,529 images per second |
| wall time | 52.2 s for 10,000 images, one transfer per image |
| drops, lost blocks, stalls | 0, 0, 0 |
| padded columns | answer zero on 10,000 of 10,000 images |

The 96.89 percent belongs to the seed 42 checkpoint used for this bitstream. The three-seed mean of the training loop is
96.96 percent, and that number describes the loop, not this board run.

Area and timing for build 80:

| Item | Value |
|-|-|
| worst slack | +0.267 ns at 100 MHz |
| LUT | 9,810 of 53,200 |
| flip-flops | 10,013 of 106,400 |
| block RAM | 31 of 140 tiles |
| DSP | **0 of 220** |

## 3 How one image was measured

The processing system wrote the activation window, loaded the store and the descriptors once, then ran this loop 10,000
times:

| Step | Register or block |
|-|-|
| arm the transfer for twelve words | `S2MM_DA`, `S2MM_LENGTH`, `S2MM_DMASR` |
| start the run | `0x04` with bit 5 set, model mode |
| wait for the DMA completion | `S2MM_DMASR` bit 12 |
| compare twelve logits | against `board/want10k.txt` |

The bitstream, the store, the descriptors and the bias came from `python/model3_board.py`. The 10,000 windows came from
`python/model3_full.py`, which writes `board/act10k.bin`.

## 4 The four faults

**Fault 13: one last beat per image is a deadline the processor cannot meet.** With `img_n` forced to one in model mode, the
stream raised its last beat at the end of every image and the DMA closed a transfer per image. The processor then had about
nine microseconds to re-arm before the next image finished. Two transfers in nine thousand five hundred reported a slave
error, status `0x00005011`. The lesson: when a deadline cannot be met, remove the deadline and not the speed.

**Fault 14: `run_sel` counted words where the stream counts addresses.** The descriptor stride is addresses, four answers to
an address, and one field was multiplied by four on the way to the stream. The read out asked for four times the addresses it
needed and walked padding.

**Fault 15: build 79 broke model mode while the single layer case passed.** The single layer bench drives `fwd_engine`
directly, so it never exercised the join in `fwd_top`. Every change to the read-out contract is now re-proven with the three
layer case, and from build 90 the join has its own bench, `tb/tb_ro_join.sv`.

**Fault 16: the bias was addressed by the flat batch address.** The way out walks one flat address across every image, and
the bias belongs to one image. `out_stream` now exports `o_addr_in`, the same walk with the image boundary taken out, and the
bias store reads `o_addr_in` plus its base.

## 5 How to repeat it

On a Windows host with Vivado 2024.1, from `rtl/`:

```
gate.bat
vivado -mode batch -source bd_top.tcl
```

On the board, from the repository root:

```
./out/board3b.sh     # three layers, one image, 128 of 128 logits exact
./out/acc10k.sh      # the whole test set, one transfer per image at this build
```

`board/acc3.py` is the per-image driver that produced the numbers in section 2. `board/acc10k.py` is the batched driver,
which needs the read out of build 90 and later.

## 6 What came after

The 52.2 s in section 2 is almost all processor time. The arithmetic is 0.113 s of it. Build 90 removed the per-image transfer
and took the same 10,000 images to 0.4 s with the same 120,000 exact logits. `docs/milestone_batch.md` records that work.
