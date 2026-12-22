# General engine contract

This document defines the FPG4 general engine interface and the rules that every RTL block follows. The plan lives in `/home/dzemo/Desktop/PROJECTS/final_target_plan_general.md`.

## 1. Terms

- **Job**: one complete inference or training run that the PS starts with one descriptor and one start bit.
- **Job descriptor**: a fixed record in DDR that gives the command list, loop counts, status address, and option flags.
- **Command list**: an array of fixed command records in DDR.
- **Command**: one tensor operation with addresses, shapes, strides, formats, point, and flags.
- **Tensor format**: the physical packing of one tensor in DDR and in the stream path.
- **Data component**: a block that moves tensor, weight, activation, gradient, state, or result bytes.
- **Rate contract**: one accepted or produced transfer on every clock at the component interface while data is available. Fixed latency is legal. A steady-state stall or a slower initiation interval is a fault.
- **Backpressure**: `ready` low because a FIFO is full or empty. Only FIFOs coupled to DDR can cause backpressure.
- **Stage counter record**: a fixed DDR record that reports one data component's beats, stalls, gaps, and bytes.

## 2. Hard rules

1. DSP = 0 everywhere.
2. Every data component meets its rate contract at 250 MHz. Its continuous physical rate is at least 10 GB/s for tensor and vector streams.
3. Only DDR-coupled FIFOs cause backpressure. Internal stall counters must equal zero in a continuous source and sink test.
4. Every nonlinear or helper unit serves a wide stream at the stream rate. Pipeline it, bank it, or replicate it. A single request per clock unit must not limit a multi-element stream.
5. The PS writes one job descriptor and one start bit. The PL runs the command list, batch loops, epoch loops, forward, backward, optimizer, and final writes. The PS reads status after `done`.
6. Fixed-point arithmetic, rounding, clamps, encoder rules, and tile/state layouts match `python/fixp_train.py`.
7. The AXI4-MM boundary stays portable. A board wrapper maps logical streams to physical ports.
8. The target clock is 250 MHz. Every block meets the 4.000 ns out-of-context probe before top-level integration.

## 3. Confirmed scale contract

`python/fixp_train.py` defines three different layouts.

### 3.1 Backward operands: 16 by 16 tile scale

`encode_tiles` at `python/fixp_train.py:502-534` computes one scale code per 16 by 16 tile. The tile covers both axes. `backward_fp4` uses this rule for `dZ` at line 625, `A` at line 629, and `W` at line 646.

### 3.2 Gradient result: scalar point

`backward_fp4` computes `dw` with `block_gemm`. Line 640 applies `fit_bits(dw, pg)`. The weight gradient leaves as an integer matrix at one scalar point `pg`. Python does not attach per-16-element scales to `g`.

### 3.3 Adam state: block of 16 rows per column

`wide_sum` and `bfp_round` at `python/fixp_train.py:699-730` keep one exponent per 16 rows per column. `m_ema` and `v_ema` at lines 732-785 use the same block exponent. `new_state` at line 931 gives `me` shape `(R / 16, C)`. `bias_column` at line 937 uses the same rule.

The old 32-word record and `opt_compact` assume one scalar exponent per 16-element block. That matches the Adam state layout for one column block. It does not store the 16 by 16 tile scale that backward operands use. New RTL uses typed tensor formats and command descriptors.

## 4. Job descriptor

The job descriptor holds 16 words of 64 bits (128 bytes). The base address is 64-byte aligned. All fields are little-endian.

| Word | Bits | Field |
| --- | --- | --- |
| W0 | 31:0 | magic `0x46504734` |
| W0 | 39:32 | version `0x01` |
| W0 | 47:40 | descriptor bytes / 8 (`16`) |
| W0 | 63:48 | job flags: bit 0 training, bit 1 inference, bit 2 reset status, bit 3 stop on error |
| W1 | 63:0 | command list base byte address |
| W2 | 31:0 | command count |
| W2 | 63:32 | reserved, zero |
| W3 | 63:0 | status block base byte address |
| W4 | 31:0 | default batch count |
| W5 | 31:0 | default epoch count |
| W6 | 63:0 | option flags, layout defined with the model compiler |
| W7 | 63:0 | stage counter table base byte address |
| W8 | 31:0 | stage counter count |
| W8 | 63:32 | reserved, zero |
| W9-W15 | 63:0 | reserved, zero |

The command processor loads W1, W2, W3, W4, W5, W7, and W8 at job start. It writes status before it raises `done`.

## 5. Command record

One command holds 16 words of 64 bits (128 bytes). The command list base address is 64-byte aligned.

| Word | Bits | Field |
| --- | --- | --- |
| W0 | 7:0 | opcode |
| W0 | 15:8 | command version `0x01` |
| W0 | 23:16 | input format code |
| W0 | 31:24 | output format code |
| W0 | 63:32 | command flags |
| W1 | 63:0 | source 0 byte address |
| W2 | 63:0 | source 1 byte address |
| W3 | 63:0 | source 2 byte address |
| W4 | 63:0 | source 3 byte address |
| W5 | 63:0 | destination byte address |
| W6 | 31:0 | dimension 0 |
| W6 | 63:32 | dimension 1 |
| W7 | 31:0 | dimension 2 |
| W7 | 63:32 | dimension 3 |
| W8 | 31:0 | dimension 4 |
| W8 | 63:32 | dimension 5 |
| W9 | 31:0 | byte stride 0 |
| W9 | 63:32 | byte stride 1 |
| W10 | 31:0 | byte stride 2 |
| W10 | 63:32 | byte stride 3 |
| W11 | 31:0 | byte stride 4 |
| W11 | 63:32 | byte stride 5 |
| W12 | 31:0 | signed fixed-point point |
| W12 | 63:32 | auxiliary scalar 0 |
| W13 | 63:0 | auxiliary block byte address |
| W14 | 63:0 | scratch byte address |
| W15 | 63:0 | reserved, zero |

The auxiliary block at W13 holds scale addresses, bias addresses, optimizer state addresses, and layer parameters that do not fit in the command words. Each opcode section below defines its fields.

Command flag bits:

| Bit | Name | Meaning |
| --- | --- | --- |
| 0 | TRANSPOSE_A | transpose the first matrix operand |
| 1 | TRANSPOSE_B | transpose the second matrix operand |
| 2 | TRANSPOSE_OUT | write the result transposed |
| 3 | ACCUMULATE | add into the destination |
| 4 | BIAS_ENABLE | add the bias tensor in source 3 or the auxiliary address |
| 5 | RELU_ENABLE | apply the rectifier |
| 6 | MASK_ENABLE | apply the class mask |
| 7 | BACKWARD | operation belongs to a backward pass |
| 8 | UPDATE | write the updated weight or state |
| 9 | CLEAR_ACC | clear the accumulator before the first term |
| 10 | STOCHASTIC | use the stochastic payload draw |
| 11 | INT_MODE | use the integer tile input path |

## 6. Tensor formats

Format code layout: low nibble selects the layout. High nibble selects the element width for layouts that need one.

| Low nibble | Name | Meaning |
| --- | --- | --- |
| 0x0 | TILE16 | 16 by 16 tile, 4-bit payload codes, one scale code per tile |
| 0x1 | POINT | signed integer tensor, element width in the high nibble |
| 0x2 | STATE_BLK16 | Adam state bundle, block of 16 rows per column, per-element variance |
| 0x3 | STORE16 | weight store payload codes and one scale per 16 values along the reduction axis |
| 0x4 | VECTOR | packed vector of values, width in the high nibble |

Element width codes in the high nibble: `0` means the layout default, `1` 16 bits, `2` 32 bits, `3` 40 bits, `4` 48 bits, `5` 64 bits.

### 6.1 TILE16

TILE16 stores a matrix in 16 by 16 tiles. Each tile has 256 signed payload codes of 4 bits and one scale code of 8 bits. The payload array holds 64 bits per tile row (16 codes). The scale array holds one 8-bit scale per tile. The auxiliary block gives the payload base, scale base, and row and column strides in tiles.

TILE16 serves `dZ`, `A`, `W`, forward activations, weight tiles, convolution operands, and attention operands.

### 6.2 POINT

POINT stores signed integers directly at the point in command word W12 or in an auxiliary point. It serves a gradient matrix at `pg`, a bias gradient at `pgb`, and intermediate integer results. The element width is 16, 32, 40, 48, or 64 bits.

### 6.3 STATE_BLK16

STATE_BLK16 stores one Adam state bundle for a matrix. The auxiliary block gives pointers for the momentum mantissa, momentum block exponent, variance mantissa, variance exponent, and any optional scale array. Momentum exponent has shape `(rows / 16, columns)`. Variance has per-element mantissa and exponent. This layout matches `m_ema`, `v_ema`, `bfp_round`, and `v_store_r6`.

### 6.4 STORE16

STORE16 stores weight payload codes and one scale code per 16 elements along the reduction axis for each output column. It matches the forward weight store and `decode_store`.

### 6.5 VECTOR

VECTOR stores a packed one-dimensional array with an element width from the high nibble. The elementwise engine, softmax, loss, bias vector, and state vectors use VECTOR.

## 7. Opcodes

| Code | Name | Function |
| --- | --- | --- |
| 0x00 | NOP | no operation |
| 0x01 | GEMM | general matrix multiply with optional transpose, accumulate, bias, activation, and format conversion |
| 0x02 | COPY | tensor copy and format conversion |
| 0x03 | VECTOR_OP | elementwise operation selected by auxiliary word 0 |
| 0x04 | SOFTMAX | masked softmax forward on rows |
| 0x05 | LOSS | softmax cross entropy loss and logit gradient |
| 0x06 | OPTIMIZER | Adam walk over one tensor with state, store projection, injection, and state write |
| 0x07 | CONV | convolution through the tile address generator and the GEMM primitive |
| 0x08 | FILL | fill a tensor with zero or a constant |
| 0x09 | LOOP_BEGIN | open a loop with counter id and count |
| 0x0A | LOOP_END | close the loop and decrement its counter |
| 0x0B | BARRIER | wait for all prior writes and command completion |
| 0x0C | END | finish the job, write status, and raise done |
| 0x0D | CALL | reserved for command-list subroutine call |

GEMM uses W1 for A, W2 for B, W5 for the result. Its auxiliary block holds A scale address, B scale address, result scale address, bias address, and any row or tile parameter.

SOFTMAX uses W1 for logits, W5 for probabilities, W3 for the class mask, and W12 for the softmax point or scale. LOSS uses W1 for probabilities, W2 for labels, W5 for logit gradient, and W12 for the output point.

OPTIMIZER uses W1 for the gradient, W2 for the weight store, W5 for the new weight store, and W12 for the gradient point. Its auxiliary block holds pointers for the old and new momentum state, variance state, store scales, and the step constants.

CONV uses W1 for the input feature map, W2 for the kernel, W5 for the output. Its auxiliary block holds kernel size, stride, dilation, padding, group count, and the input/output tensor strides.

LOOP_BEGIN uses W6 low word as the count and flags bits 0 to 1 as the loop id. W12 low word holds the command offset to the matching LOOP_END. LOOP_END decrements the loop counter and returns to the saved command index while the counter is nonzero. Two nested loop levels cover batch and epoch loops.

## 8. Stream map

The scheduler keeps the current physical map. Logical read clients:

| Id | Client | Physical port |
| --- | --- | --- |
| RD0 | DMA activation read | HP0, shared with RD1 |
| RD1 | weight reader 1 | HP0, shared with RD0 |
| RD2 | weight reader 2 | HP1 |
| RD3 | record read channel 0 | HP2 |
| RD4 | weight reader 0 | HP3, shared with RD5 |
| RD5 | record read channel 1 | HP3, shared with RD4 |

Logical write clients:

| Id | Client | Physical port |
| --- | --- | --- |
| WR0 | DMA result write | HP1 |
| WR1 | record write channel 0 | HP2 |
| WR2 | record write channel 1 | HP3 |

Each physical HP port carries one `stream_mon`. Read and write channels are independent on each HP port. HP2 and HP3 therefore run record write and record read in parallel.

The board wrapper declares port count, port width, and port frequency. The scheduler policy and logical stream ids stay the same when the wrapper changes.

## 9. Status block

The status block holds 64 words of 64 bits (512 bytes) at the job status base. The PL writes it before `done`.

| Word | Field |
| --- | --- |
| W0 | magic `0x53544734`, version, done bit, error bit, error code |
| W1 | last command index and commands done count |
| W2 | error code and error information |
| W3-W4 | total job cycles, 64 bits |
| W5-W6 | read bytes requested, 64 bits |
| W7-W8 | read bytes received, 64 bits |
| W9-W10 | write bytes requested, 64 bits |
| W11-W12 | write bytes received, 64 bits |
| W13-W14 | internal stall cycles, 64 bits |
| W15 | number of stage counter records |
| W16-W19 | read bytes received on HP0 to HP3 |
| W20-W23 | read busy cycles on HP0 to HP3 |
| W24-W27 | read request stall cycles on HP0 to HP3 |
| W28-W31 | read master stall cycles on HP0 to HP3 |
| W32-W35 | write bytes received on HP0 to HP3 |
| W36-W39 | write busy cycles on HP0 to HP3 |
| W40-W43 | write request stall cycles on HP0 to HP3 |
| W44-W47 | write master stall cycles on HP0 to HP3 |
| W48-W51 | write response stall cycles on HP0 to HP3 |
| W52-W63 | reserved, zero |

## 10. Stage counter record

The stage counter table at job descriptor W7 holds one 16-word record per data component. The PL stores it at job end and optionally at a `BARRIER`.

| Word | Field |
| --- | --- |
| W0 | stage id and instance number |
| W1 | accepted input beats |
| W2 | produced output beats |
| W3 | input valid cycles |
| W4 | input ready low cycles |
| W5 | internal stall cycles |
| W6 | DDR FIFO stall cycles |
| W7 | data span cycles from first beat to last beat |
| W8 | data gap cycles inside the span |
| W9 | bytes moved |
| W10 | maximum FIFO occupancy |
| W11-W15 | reserved, zero |

Required stage ids cover the four scheduler read ports, the four scheduler write ports, tile reader, tile codec decoder, tile codec encoder, lane feed, accumulator store read and write, output packer, vector engine, softmax engine, optimizer engine, and result stream.

A bench fails a stage when W5 is nonzero, when W8 is nonzero, or when W3 is nonzero and W4 is nonzero without a DDR FIFO cause.

## 11. Rate contract test rule

Every data component has one standalone bench and one rate ledger row.

The bench drives one valid transfer on every clock for at least 10,000 clocks. The sink accepts one transfer on every clock after the fixed fill latency. The bench counts:

- input beats and output beats,
- data span from first beat to last beat,
- gap cycles inside the span,
- internal ready low cycles,
- bytes per clock and bytes per second at 250 MHz,
- LUT, FF, BRAM, DSP, worst path delay, and logic levels from synthesis.

The bench prints one line per component:

`RATE <name> width_bits <n> beats <n> span <n> gaps <n> bpc <n> gbps <n> stalls <n>`

The component passes the rate gate when `gaps == 0`, `stalls == 0`, `span == beats`, and `bpc == width_bits / 8`. The expected rate at 250 MHz is `width_bits * 250e6 / 8` bytes per second.

## 12. Frequency and external memory facts

- PYNQ-Z2 board: 50 MHz PS reference, 125 MHz external PL reference, 512 MB DDR3 on a 16-bit bus at 1050 Mbps.
- External DDR3 peak rate: 2.1 GB/s.
- Maximum supported PS fabric clock FCLK0 to FCLK3: 250 MHz.
- Four 64-bit HP ports at 250 MHz: 8.0 GB/s raw port capacity.
- 512-bit internal stream at 250 MHz: 16 GB/s.
- 1024-bit internal stream at 250 MHz: 32 GB/s.
- Current top meets the 8.000 ns probe. The 250 MHz target uses a 4.000 ns probe.
