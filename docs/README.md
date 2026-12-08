# The documents

Read `vision.md` first. It states the target and the number that ends each phase. Then `engine.md` for the rule every circuit
obeys, then `spec.md` for the format and the datapath numbers. The rest are records: one per rung of the experiment ladder,
one per milestone that reached the board, one per decision.

## Start here

| Document | Holds |
|-|-|
| `vision.md` | the target, the phases P0 to P6, and what ends each one |
| `engine.md` | what the engine is, what every circuit must obey, what is out of scope |
| `spec.md` | the normative definition of the format and the datapath. The authority for numbers |
| `datapath.md` | one GEMM, stage by stage, with widths and circuits |
| `roadmap.md` | where the time goes, the speed ladder, the inference building blocks, the training pipeline, the order of work |

## Milestones, what reached the board

| Document | Holds |
|-|-|
| `milestone_p2.md` | the whole MNIST test set on silicon, build 80. 120,000 of 120,000 logits exact, 96.89 percent, 52.2 s |
| `milestone_batch.md` | batch inference, build 90. The same 10,000 images in 0.4 s, one transfer per 250 images |

## The build log

`rtl-plan.md` is the plan and the record of every build. Sections 5.1 to 5.62 run in time order. Each fault gets a section
that states the fault, the measurement that found it, and the rule it adds. Section 5.62 is the current one and holds the
descriptor, the layer walk, the batched read out, and faults 1 to 23.

## The experiment ladder

Each document adds one change on top of the ones above it.

| Document | Adds |
|-|-|
| `experiment_plan.md` | the ladder itself, and rung L0, the float32 reference |
| `experiment_L1.md` | FP4 after training, weights then activations |
| `experiment_L2.md` | quantization-aware training, FP4 in the forward pass |
| `experiment_block.md` | how to block the weights so the backward pass can read a transposed tile |
| `experiment_L3.md` | FP4 operands in the backward GEMMs, round to nearest |
| `experiment_L4.md` | the same with stochastic rounding |
| `experiment_L5.md` | FP4 forward and backward together |
| `experiment_L7.md`, `_L7b`, `_L7c`, `_L7d` | error compensation, then a 16-bit `m` and a 6-bit `v` |
| `experiment_L8.md` | rotation of the forward activations |
| `experiment_L9.md` | six optimizer rules, compared |
| `experiment_L10.md`, `_L10b` | 16-bit shift-register draws, then integer arithmetic for the whole loop |
| `experiment_fixp_full_grid.md` | the finished integer loop on both datasets, three seeds |
| `experiment_fwd_engine_gate.md` | the gate of the forward engine |
| `results-e8.md` | the ledger of what each claim rests on |

## Decisions

`ADR/` holds one record per decision. Each one states the decision, the measurements behind it, and what it rules out. The
ones the engine stands on:

| Record | Decision |
|-|-|
| ADR-032, ADR-034 | the scale never clips, and the rounding rule is per pass |
| ADR-035, ADR-036 | the store takes the optimizer step directly, and the rounding error goes into the momentum |
| ADR-037 | the second moment carries an exponent |
| ADR-039 | all six optimizer rules are built, the user picks one per model |
| ADR-040 | the datapath format is a package |
| ADR-041, ADR-042, ADR-043 | the memory streams from DDR, the PS sets up and leaves, and what is ours |

## How a number enters a document

A claim carries its source: the script that produced it and the run directory behind it. A figure names its file in the
footer. Nobody repeats a finished run to redraw a figure.
