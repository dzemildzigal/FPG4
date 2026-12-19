# Vision

FPG4 is a configurable FP4 accelerator for inference and training. A user chooses the lane count, memory, activation, and output form. Synthesis builds that engine from the same arithmetic blocks.

## Words

| Word | Meaning |
|-|-|
| Block | 16 payload codes that share one scale. The stored unit of FPG4. |
| Payload | 4 bits: one sign and one magnitude code (`0, 0.5, 1, 1.5, 2, 3, 4, 6`). |
| Lane | One unit that computes one output element. A lane array runs `LANES` lanes side by side. |
| Accumulator | The 48-bit integer sum for one output element. |
| Store | On-chip or DDR memory holding blocks of weights, activations, or gradients. |
| Encoder | Turns 48-bit answers into payloads and a scale for the next layer. |
| Sequencer | Holds the loop order and feeds addresses and blocks to the lanes. |
| Read-out | Adds bias, applies activation, sends answers out, and feeds the next layer. |

## Phases

| Phase | Goal | Status |
|-|-|-|
| P0 | One lane array, one layer, answers out by DMA. | Done. 128 of 128 images matched Python. |
| P1 | Activation in the fabric. | Done. ReLU matched Python element by element. |
| P2 | Multi-layer model on the board. | Done, build 80. Whole MNIST test set exact, 52.2 s. |
| P3 | Loss and accuracy in the fabric. | Softmax and loss rows exact on the board through the LANES=4 staging block. |
| P4 | Training on the board. | Full two-layer training step exact on the board at LANES=4 (1660 checks). LANES=64 training integration is open. |
| P5 | One parameterised engine for several builds. | LANES=4, 8, 16, 32, and 64 build. Full parameter sweep and wrapper checks still need work. |
| P6 | Second architecture. | Not started. Convolution, recurrent cells, and attention come after training. |

## Rules that keep it modular

- The lane, block sum, scale product, and accumulator never depend on the layer or model shape.
- A transpose is a layout decision in the encoder and store. The lane reads 16 values along the reduction axis and does not care which tensor axis they came from.
- Each block has one bench and one job. A larger module wires smaller blocks and adds no arithmetic of its own.
- The Python integer model is the reference. A block proves itself against that model before integration.

## Current target

The LANES=64 inference build reaches 120,000 exact logits. The LANES=4 training bring-up build runs one full training step on the board with 1660 exact checks. The next targets are the LANES=64 training build, a faster encoder, and end-to-end flow toward 2.1 GB/s weight throughput. See `roadmap.md`.
