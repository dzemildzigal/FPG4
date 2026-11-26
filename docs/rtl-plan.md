# The RTL plan

This is the plan `docs/spec.md` section 9 cites and did not have. It is a review of an earlier draft of the
plan, the corrections, and the build order. Every number below names the document it comes from or the script
that produced it.

**Status**: proposed, not signed. Sections 5 and 8 are open for Dzemo's comment.

**Date**: 2026-11-26.

**Language**: SystemVerilog. Closed by Dzemo on 2026-11-26.

**The one graph in the source message is reproduced as a Mermaid chart in section 4.** It was an ASCII
diagram there. The content is the same.

---

Dzemo, the order of the earlier plan is sound. Its scope is too small, and its block 1 has five arithmetic errors. I checked it against `datapath.md`, `engine.md`, `spec.md` section 9 and ADR-001 to 039. Below is the corrected plan. I wrote no repo file for it.

## 1. Verdict on the earlier plan

| Item of the earlier plan | Verdict |
|-|-|
| Python test vectors first | Sound |
| One MAC node first | Sound. Split it into six parts and measure each alone |
| Encoder second | Sound. It has no area number anywhere in the docs |
| Optimizer last | Sound order. The plan has no design of the optimizer arithmetic (section 3) |
| SystemVerilog or VHDL | Closed, SystemVerilog |
| Block 1 numbers | Five errors (section 2) |
| Scope | Six pieces missing (section 3) |

## 2. Five errors in block 1

| The earlier plan said | The docs say | Source |
|-|-|-|
| The only real multiplier is `(S/4) × P`, 11 bits by 14 bits | The multiplier is `S × x`. `S` has 13 bits. `x` is the significand of `P`, with 8 bits (UE5M3) or 6 bits (UE6M2). The exponent of `P` is a shift | `datapath.md` 4.5, 9.4 |
| `S/4` is a shift | The 1/4 sits inside the format constant `K0` (−36 for UE5M3, −66 for UE6M2). No hardware exists for it. A real shift would delete the two low bits of `S` and break exactness | 4.5 |
| Term is 21 bits because 11 + 14 | 11 + 14 is 25. The term significand is 13 + 8 = 21 bits | 4.5 |
| "About 28 LUT6 per node" | 28 is LUT6 per payload-MAC. One lane has 16 payload-MACs. It costs about 450 LUT6 (range 350 to 550) plus about 275 for its accumulator | `engine.md` 4, `datapath.md` 4.5 |
| 10.4 ns, about 96 MHz | That estimate belongs to the 4-term tile, which L5 dropped. The one-term estimate is 125 MHz, and it is an assumption until E9 | `engine.md` 8 |

The plan was right on these points: the payload integers `{0,1,2,3,4,6,8,12}` are 2× the E2M1 values, the product is at most 144, `S` has 13 bits, and the datapath uses no DSP.

**Two document faults I found.** `spec.md` section 9 cites `docs/rtl-plan.md`, and that file did not exist until this one. `engine.md` section 2 says "assume 32" accumulator bits, and ADR-014 decided 48. I did not touch `spec.md`.

## 3. Six pieces the earlier plan leaves out

| Missing piece | Why the engine needs it |
|-|-|
| **Memory system** | It holds the weight store (4.5 bits per weight), the optimizer state (28.0 bits), and the activations for the backward pass. The backward GEMMs read the same tensors along another axis (ADR-024). BRAM is the scarce resource (section 6) |
| **Sequencer and descriptors** | A **descriptor** is one record of numbers (sizes, addresses, rule bits) that defines one GEMM. The **sequencer** is the state machine that reads it and drives memory and lanes. A list of descriptors is the architecture. Without this, the engine is an MLP engine, which ADR-001 forbids |
| **Encoder with three modes** | Forward activations use round-to-nearest and scale `nearest`. Backward operands use stochastic rounding and scale `up` (ADR-032, 034). The weight store uses stochastic rounding and scale `nearest` (`to_store` in `l3.py`). That is two mode bits on one encoder |
| **Random source** | The backward pass and the store both need it. No document gives an area. Python draws from numpy. The RTL will use a shift-register generator. Nobody has measured that the two give the same accuracy |
| **Optimizer arithmetic** | Python stores `m` and `r` on the FP4 and log grids, but the update math runs in float32: `optim.py` lines 207 to 215 (`beta1*m`, `g**2`, `np.sqrt`, divide) and line 224 (ECO injection). The multiplies by 0.9 and 0.999, `g²`, and the log quantizer need integer designs. ADR-039 says five of the six rules need no arithmetic the engine lacks. Nobody has checked that at bit level |
| **PS interface** | AXI-Lite registers and a DMA to the ARM side (`engine.md` section 1: weights come in through RAM) |

## 4. The engine as building blocks

```mermaid
flowchart TD
    PS["PS, ARM Cortex-A9 650 MHz"]
    DESC["descriptor registers<br/>M, N, K, kind, block shape,<br/>payload rule, scale rule, acc point, activation"]
    SEQ["sequencer<br/>reads the descriptor list"]
    STREAM["stream in / out<br/>DMA to PS DDR"]
    MEM["BRAM<br/>weight store 4.5 bit per weight<br/>optimizer state 28.0 bit per weight<br/>activations for the backward pass"]
    LANE["lane x4<br/>payload product, S tree, P, term,<br/>shift, acc 48 bits"]
    ELEM["elementwise<br/>bias as the accumulator start value<br/>ReLU, ReLU mask, batch sum"]
    ENC["encoder, 3 modes<br/>forward activations: nearest, scale nearest<br/>backward operands: stochastic, scale up<br/>weight store: stochastic, scale nearest"]
    RNG["random source"]
    NEXT["BRAM, next A and gradients"]
    OPT["optimizer rule<br/>Adam, SGD, SGDM, Lion, Adafactor, Muon"]

    PS -->|"AXI-Lite"| DESC
    PS -->|"DMA"| STREAM
    DESC --> SEQ
    SEQ --> MEM
    STREAM --> MEM
    MEM -->|"blocks of 16 with one scale each"| LANE
    LANE --> ELEM
    ELEM --> ENC
    RNG --> ENC
    ENC --> NEXT
    NEXT -->|"gradients"| OPT
    OPT --> ENC
    OPT --> MEM
```

## 5. The build steps

A **step** is one piece of RTL with three parts. A Python reference model gives bit-exact test vectors. A testbench checks the RTL against them. Vivado measures it alone with out-of-context synthesis, which synthesizes one module without chip pins and reports LUT6 and flip-flops.

```mermaid
flowchart TD
    S0["step 0<br/>package, testbench kit,<br/>bit-true integer Python model"]
    S1["step 1<br/>six parts measured alone"]
    S2["step 2<br/>one lane joined"]
    S3["step 3<br/>encoder, three modes"]
    S4["step 4<br/>four lanes, tile memory, GEMM core"]
    S5["step 5<br/>sequencer, descriptors, elementwise"]
    S6["step 6<br/>backward GEMMs, 16x16 blocks, stochastic rounding"]
    S7["step 7<br/>store, state memory, ECO, then six rules"]
    S8["step 8<br/>PS interface, block design, bitstream, board"]
    S9["step 9<br/>place and route, timing, power, chip map"]

    S0 --> S1 --> S2 --> S3 --> S4 --> S5 --> S6 --> S7 --> S8 --> S9
```

| Step | We build | Gate before the next step |
|-:|-|-|
| **0** | `fpg4_pkg` (formats, widths, parameters), testbench kit, one integer bit-true Python model. The pieces exist in `quant.py`, `datapath_probe.py` and `l1e_sweep.py` | The integer model equals the float simulation on one layer |
| **1** | `payload_mul16`, `block_sum16`, `scale_prod`, `term_mul`, `align_shift`, `acc48`, each synthesized alone | Exact match, including all 37 payload products, `S = ±2304`, and the scale code extremes. **DSP = 0 in every report** |
| **2** | `lane`: the six parts joined, bias as the accumulator start value | One layer-1 output element over 49 block pairs matches. Measure LUT6, FF and Fmax against 725 LUT6 and 125 MHz |
| **3** | `amax16`, `scale_snap`, `payload_quant`, `rng`, `encoder` with mode bits and a cycles-per-block parameter | The 500,000-`amax` check shows zero disagreements. Codes match in all three modes. All four cycle counts 8, 4, 2, 1 are measured (ADR-018) |
| **4** | `lane_array` (4 lanes), `tile_mem`, the GEMM core | A GEMM of shape 37×200×50 matches Python. This proves the core knows nothing about the MLP |
| **5** | `sequencer`, descriptor registers, `elementwise` | The 784-64-64-10 forward pass runs from a descriptor list and matches. Then a network with other shapes runs with **no RTL change** |
| **6** | Backward GEMMs, 16×16 operand blocks, stochastic rounding on | One step of gradients matches Python bit for bit, with Python using the same shift-register draws |
| **7** | `store_proj`, state memory, ECO injection. Then rules: Adam first, then SGD, SGDM, Lion, Adafactor, Muon last | One training step matches. Then a 10-epoch run lands within one standard error of 87.08 on the ruler |
| **8** | `ps_if`, the Vivado block design (the PYNQ-Z2 board files are installed), bitstream, overlay. Files go to `192.168.0.123:9090`, noted for this step | Board logits equal Python logits on the same weights. One training epoch runs on the board |
| **9** | Full place and route: utilization, timing, power, our own chip map | Every estimate in the scoreboard becomes a measured number |

**Python work that must come first.** It is two short experiments. I propose one rung called L10, and the name is yours.

| Experiment | Must finish before | Question |
|-|-|-|
| Shift-register draws in place of numpy draws | Step 3 | Does accuracy stay inside the seed spread? |
| Optimizer update in integer arithmetic | Step 7 | Does the ruler stay at 87.08? |

## 6. Area on the PYNQ-Z2, step by step

The part has 53,200 LUT6, 106,400 FF, 140 BRAM36 and 220 DSP. All logic numbers are **estimates** from the docs, and the script is `/tmp/hunt/rtl_budget.py`.

| After step | LUT6 added | Cumulative LUT6 | Share of part |
|-|-:|-:|-:|
| 2, one lane | 725 | 725 | 1.4% |
| 3, encoder at 4 cycles per block | 1,005 | 1,730 | 3.3% |
| 4, four lanes | 2,175 | 3,905 | 7.3% |
| 5 | no estimate | | |
| 6, second encoder if encoding must overlap | 1,005 | 4,910 | 9.2% |
| 6, random source | no estimate | | |
| 7, optimizer logic | no estimate | | |
| 8, PS glue | Xilinx IP, no estimate | | |

**BRAM is the limit on this part.** The 784-64-64-10 net has 54,912 weights.

| Memory | BRAM36 tiles | Share of part |
|-|-:|-:|
| FP4 store | 6.7 | 4.8% |
| Adam state | 41.7 | 29.8% |
| Activations, batch 128, upper bound | 14.2 | 10.2% |
| **Total** | **62.7** | **44.8%** |

Adam state is 86% of the weight memory. If all BRAM held only store and state, the part fits **158,799 weights**. At 60% of the BRAM it fits **95,279 weights**.

## 7. What stays customizable

| Set where | What |
|-|-|
| **SystemVerilog parameter** (new bitstream) | lane count, accumulator width, scale format (exponent bits, mantissa bits, bias), encoder cycles, which optimizer rules are built, memory depths |
| **Descriptor** (run time, per GEMM) | M, N, K, kind (forward, grad-down, grad-weight), block shape (1D or 16×16), payload rule, scale rule, accumulator point, activation, zero skip |
| **Software on the PS** | the descriptor list, which is the architecture, plus the optimizer rule and learning rate |

| Architecture | Maps to |
|-|-|
| Dense | One descriptor |
| Convolution | One GEMM per patch group. It needs an address generator, as an extension of step 5 |
| Recurrent | The same descriptors repeated per time step |
| Attention | Two GEMMs. The softmax unit is not designed (`engine.md` section 7) |

No constant of 784, 64 or 10 may appear in the RTL.

## 8. Decisions for you

| # | Question | My recommendation |
|-:|-|-|
| 1 | Scale format: ADR-011 is still Pending, and all L5 and later runs used UE6M2 | Make it a parameter now, default UE6M2. It costs nothing |
| 2 | Softmax and cross entropy: PS or fabric | PS first, because it handles 10 values per sample. The fabric later |
| 3 | Capacity: BRAM only, or stream weights from DDR | BRAM only for the first build. DDR breaks "the fabric owns the weights" |
| 4 | Approve the two Python experiments (rung L10) | Yes |
| 5 | Write `docs/rtl-plan.md` from this plan and fix the two stale lines in `engine.md` | Yes. `spec.md` stays untouched |

**Tools.** The i5 has no SystemVerilog simulator (verilator, iverilog, yosys and ghdl are all absent). The Ryzen has Vivado 2024.1 with `xsim`, so testbenches run there in batch.

## Housekeeping on `had2`

I found a miss of mine. No watcher was running for the Ryzen half, so nothing would have copied the files back or written the table. Old buggy `had2` files also sat in `out/remote_l8/` and would have mixed with the new ones. I started `watch_l8_ryzen.sh` and moved the buggy files to `out/buggy_had2/`.

The i5 half finished at 08:52 and its tables are written. The Ryzen has 8 workers alive and 1 of 10 files after 75 minutes. The earlier arms took 43 minutes per batch, so my 10:20 ETA is probably low. I will quote a new one when the first batch lands.

### Checked at 10:50, both halves are finished and the fix is good

| Item | Result |
|-|-|
| Ryzen half | **complete at 10:33**, `[10/10]`, 60 of 60 run files copied back, tables written 10:37 |
| i5 half, MNIST | `had2` deployed **96.93 (0.16)**, against `had0` 97.18 and `had1` 97.21 |
| **Ruler, MNIST-1D** | `had2` deployed **86.75 (0.62)**, against `had0` **86.01** and `had1` **85.94** |
| `had2` minus `had0` | **+0.74**, se 0.19, **9 of 10 seeds**, 3.9 standard errors. **FIRES** |
| `had2` minus `had1` | **+0.81**, se 0.21, **10 of 10 seeds**. **FIRES** |
| Paired file count | 10 files per arm, each 10 epochs, all with `had: wf`. Read from the files, not from the log |
| Before the fix | 24.65 on the ruler and 82.49 on MNIST. **The fault is gone** |

Two things follow, and the second is not a result.

1. **The forward placement pays 0.74 points on the ruler and the bug is dead.** That is the largest single mechanism gain measured since L7c, and it is larger than the 0.3 to 0.8 points the prediction expected, so the prediction was right and the L8 verdict of 2026-11-26 needs a second half. **The weight-gradient rotation alone still does not pay** (`had1` minus `had0` is −0.07). The forward placement is what pays.
2. **No arm isolates the forward rotation.** `had2` turns on stage 1 and stage 2 together. `had1` is stage 1 alone. So the 0.74 is the forward rotation **in the presence of** stage 1, and the arm that would separate them, a forward rotation with no weight-gradient rotation, **has no number**. It is one more arm and about 2.4 hours on the Ryzen.

**On the store column.** `had2`'s store accuracy reads 10.88, which is chance. That column is not comparable and the report says so, because the float forward does not apply the rotation. Only the deployed column compares `had2`.
