# ADR-049 — The optimizer state is a DDR record per block, at a fixed stride

Status: accepted, 2026-12-08.

## The decision

Every optimizer tensor lives in DDR as a run of **fixed-size block records**, one record per block of sixteen along K.
A record holds the seven things `step_walk` reads and writes, in this order, each padded up to a sixty-four-bit word:

| Field | Bits per element | Bits per record | Words, weight | Words, bias |
| :--- | ---: | ---: | ---: | ---: |
| `mm` the momentum mantissas | 16 or 40 | 256 or 640 | 4 | 10 |
| `me` the momentum's block exponent | 11 once per block | 16 | 1 | 1 |
| `vm` the second-moment mantissas | 40 | 640 | 10 | 10 |
| `ve` the second-moment exponents | 11 | 176 | 3 | 3 |
| `wc` the store codes | 4 | 64 | 1 | 1 |
| `ws` the store's scale | 8 once per block | 16 | 1 | 1 |
| `g` the gradient | 48 | 768 | 12 | 12 |
| **record** | | | **32 words = 256 B** | **38 words = 304 B** |

The address of block `k` of a tensor is `base + k * stride`, with `stride` 256 B for a weight tensor and 304 B for a bias
column. Nothing is interleaved between tensors and nothing is packed across records.

## Why a fixed stride and not a packed run

A walk walks. Every block is read once and written once, in address order, and the arithmetic does not care what came
before. A fixed stride makes the address of block `k` a multiply, makes a prefetch a fixed offset, and makes a bad
address visible as a misaligned record instead of as a silently shifted tensor. Packing across records would save the
padding — a few hundred bytes a tensor — and cost the property that reads the guide the host wrote.

## The sizes

| Tensor | Blocks | Bytes |
| :--- | ---: | ---: |
| `W0` 64 x 784 | 3,136 | 802,816 |
| `b0` 64 x 1 | 4 | 1,216 |
| `W1` 64 x 64 | 256 | 65,536 |
| `b1` 64 x 1 | 4 | 1,216 |
| `W2` 16 x 64 (10 rows padded) | 64 | 16,384 |
| `b2` 16 x 1 (10 padded) | 1 | 304 |
| **total** | **3,465** | **887,472 ≈ 867 kB** |

This does not fit the fabric. One hundred and forty block RAMs of thirty-six kilobits hold six hundred and thirty
kilobytes in total, and the forward datapath already spends thirty-one of them. The state lives in DDR, which is ADR-041
and now has a shape.

## What this decision says about the schedule, and it is the important part

One block's record is 32 words to read and 32 to write. At sixty-four bits a beat that is **64 clocks of memory against
63 clocks of arithmetic**. A walk that reads, computes, then writes waits for the memory half of every block.

So the DMA must **run ahead**: the record for block `n+k` is in flight while block `n` is in the optimizer, and the write
of block `n` overlaps block `n+1`. The slack is one record per block and it is small, which means the prefetch depth is
not a comfort margin, it is the schedule. A design that fetches on demand is correct and half speed.

## What this ADR does not decide

The burst shape. A record is 32 words, which is four eight-beat bursts at sixty-four bits, and whether the DMA issues one
long burst per record or four short ones is a question for the DMA, not for this layout. The layout fixes only the
stride, the field order, and the padding.
