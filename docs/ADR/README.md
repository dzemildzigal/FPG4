# Architecture decision records

Every architectural decision of this project, in the template of Jeff Tyree and Art Akerman:
[decision-record-template-by-jeff-tyree-and-art-akerman](https://github.com/architecture-decision-record/architecture-decision-record/blob/main/locales/en-001/templates/decision-record-template-by-jeff-tyree-and-art-akerman/index.md).

The template fields are used with these names: Issue, Decision, Status, Group, Assumptions, Constraints,
Positions, Argument, Implications, Related decisions, Related requirements, Related artifacts, Related
principles, Notes. Two fields are added: Date, inside Status, and the commit hash, because a decision in
this project must be traceable to a diff.

**Naming rule**: `experiment_<rung>-<title>.md`. The rung is the experiment the decision was made in, or
`ALL` for a rule that holds for every experiment. The title is short and says the decision, not the topic.

A decision that is not settled is still recorded, with status **Pending**. A pending record exists so that
the option set and the reason for waiting are not lost. It is not a decision.

## Index

| ADR | File | Rung | Group | Status | Date | Commit |
|-|-|-|-|-|-|-|
| 001 | `experiment_E-engine-scope.md` | E, engine | scope | Decided | 2026-11-09 | `4ed9dce` |
| 002 | `experiment_E-target-device.md` | E, engine | scope | Decided | 2026-11-16 | `237f74f` |
| 003 | `experiment_E-multiplier-in-logic.md` | E, engine | datapath | Decided | 2026-10-09 | spec section 9 |
| 004 | `experiment_E-four-lanes.md` | E, engine | datapath | Decided | 2026-11-11 | `6240628` |
| 005 | `experiment_L0-float32.md` | L0 | protocol | Decided | 2026-11-12 | `aea728b` |
| 006 | `experiment_L1-payload-e2m1.md` | L1 | format | Decided | 2026-10-29 | `0e0b13b` |
| 007 | `experiment_L1-block-16.md` | L1 | format | Decided | 2026-10-29 | `0e0b13b` |
| 008 | `experiment_L1-special-codes.md` | L1 | format | Decided | 2026-11-11 | `a8f1e58` |
| 009 | `experiment_L1b-scale-amax6.md` | L1b | format | Decided | 2026-10-29 | `0e0b13b` |
| 010 | `experiment_L1c-four6.md` | L1c | format | Decided | 2026-10-29 | `f621008` |
| 011 | `experiment_L1-two-scale-formats.md` | L1 | format | Pending | 2026-11-14 | `b21d0b6` |
| 012 | `experiment_L1e-two-stage-multiply.md` | L1e | datapath | Decided | 2026-10-09 | spec section 9 |
| 013 | `experiment_L1e-exact-integer.md` | L1e | datapath | Decided | 2026-11-11 | `b7b8001` |
| 014 | `experiment_L1e-accumulator-48.md` | L1e | datapath | Decided | 2026-11-11 | `6240628` |
| 015 | `experiment_L1e-bias-accumulator.md` | L1e | datapath | Decided | 2026-11-11 | `c899d81` |
| 016 | `experiment_ENC-no-division.md` | ENC | datapath | Decided | 2026-11-11 | `f621008` |
| 017 | `experiment_ENC-window-and-amax.md` | ENC | datapath | Decided | 2026-11-11 | `18bf3ab` |
| 018 | `experiment_ENC-cycles-open.md` | ENC | datapath | Pending | 2026-11-11 | `f621008` |
| 019 | `experiment_L2-scope.md` | L2 | protocol | Decided | 2026-11-12 | `aea728b` |
| 020 | `experiment_L2a-prequantized-input.md` | L2a | protocol | Decided | 2026-11-12 | `aea728b` |
| 021 | `experiment_ALL-paired-rule.md` | ALL | protocol | Decided | 2026-11-12 | `aea728b` |
| 022 | `experiment_ALL-deployed-model.md` | ALL | protocol | Decided | 2026-11-14 | `490ba9a` |
| 023 | `experiment_L2-format-open.md` | L2 | protocol | Pending | 2026-11-14 | `b21d0b6` |
| 024 | `experiment_ALL-transpose-is-encoder.md` | ALL | datapath | Decided, amended 2026-11-16 | 2026-11-15 | `0e58015` |
| 025 | `experiment_block-two-copies.md` | block | format | Decided | 2026-11-15 | `0e58015` |
| 026 | `experiment_block-tile-dial.md` | block | format | Deferred to L5, two shapes carried, logic cost on the record | 2026-11-16 | `7744edf` |
| 027 | `experiment_L3-scope.md` | L3 | protocol | Decided, measured | 2026-11-16 | `237f74f` |
| 028 | `experiment_L6-optimizer-forms.md` | L6 | protocol | Decided | 2026-11-15 | `863110b` |
| 029 | `experiment_L7-eco.md` | L7 | format | Decided | 2026-11-15 | `863110b` |
| 030 | `experiment_ALL-evidence.md` | ALL | tooling | Decided | 2026-11-16 | `be568b1` |
| 031 | `ADR-031-gradient-down-n-axis.md` | L4 | format | Superseded by 032 | 2026-11-17 | this commit |
| 032 | `ADR-032-block-scale-never-clips.md` | L4 | format | **Decided** | 2026-11-18 | amends: the rule is per use |
| 033 | `ADR-033-what-goes-into-L5.md` | L5 | configuration | **Decided, amended** | 2026-11-19 | the closed L5 configuration, amended by 034 |
| 034 | `ADR-034-payload-rule-is-per-pass.md` | L5 | format | **Decided** | 2026-11-19 | nearest forward, stochastic backward |
| 035 | `ADR-035-the-store-draw-is-the-mechanism.md` | L6 | format, storage | **Decided** | 2026-11-20 | `03920ba` |
| 036 | `ADR-036-l7-error-compensation.md` | L7 | protocol, datapath | **L7a measured, guidance only, float32 state. L7b Decided** | 2026-11-22 | `03920ba`, amended |
| 037 | `ADR-037-the-second-moment-carries-an-exponent.md` | L7c | format, datapath | **Decided. Two candidates go to L7c** | 2026-11-23 | this commit |
| 038 | `ADR-038-the-optimizer-state-budget.md` | L9 | optimizer, state, area | **Decided. Adam carries the loop at 29.8% of the part, over the 25% target. Adafactor is the fallback at 22.0% and minus 4.90 points** | 2026-11-24 | this commit |
| 039 | [Every optimizer rule is built, and the user picks one at run time](ADR-039-all-optimizers-are-built.md) | L9 | optimizer, state | **Decided** | 2026-11-24 | six rules, one rule field, the budget is the maximum of the six |
| 040 | [The datapath format is a package](ADR-040-the-datapath-format-is-a-package.md) | E, engine | format, datapath | **Decided** | 2026-11-26 | the scale format, FRAC 14 and E_MAX 24 are package fields, chosen per architecture |
| 041 | [The memory streams from DDR](ADR-041-the-memory-streams-from-ddr.md) | E, engine | storage, memory | **Decided** | 2026-11-26 | BRAM holds one tile, DDR holds the store and the state, a bridge moves tiles |
| 042 | [The PS sets up and leaves](ADR-042-the-ps-sets-up-and-leaves.md) | E, engine | scope, control | **Decided** | 2026-11-26 | the PS writes the descriptor list and stops. softmax moves to the fabric after the first board run |
| 043 | [What is ours and what is not](ADR-043-what-is-ours-and-what-is-not.md) | E, record | claims, literature | **Accepted** | 2026-11-27 | three classes: ours, not ours, and unverified. No novelty claim is made for an unverified item |
| 044 | [The activation is a block with a run time enable](ADR-044-the-activation-is-a-block-with-a-run-time-enable.md) | E, engine | datapath, scope | **Accepted** | 2026-12-04 | ReLU is its own file, one per lane, after the saturating bias add. CTRL bit 2 chooses it. Saturation first, then activation. One build proves both personalities on the board |
| 045 | [The layer point is a port, not a parameter](ADR-045-the-layer-point-is-a-port.md) | E, engine | datapath, scope | **Accepted** | 2026-12-04 | `p_exp` is an input on `scale_snap` and `payload_quant`. The parameter is deleted so one point has one source. The vector files carry the point per line, and the sweep that became possible found that a block of zeros returned a code that moved with the point |
| 046 | [The activation source is a per layer choice](ADR-046-the-activation-source-is-a-per-layer-choice.md) | E, engine | architecture, memory | **Accepted** | 2026-12-04 | `a_src` is one bit per layer: `STREAM` from the DMA path, or `STORE` from the layer's own encoded output held in the tile memory. What is written is the encoder's output, never the accumulator store, because only the encoder's output has the shape the lane reads. Zero new block RAM and NO MUX: the lane already reads `a` from the tile memory, so the next layer's input is an address. The 288 bit mux in the first version of this ADR was written from memory and is retracted |

## What is not recorded here

A number. A number lives in the document of its experiment, next to the script and the seed that produced
it. A decision record says what was decided and why, and it points at the artifacts that hold the numbers.

## Reading order

If you read nothing else, read 001 (what the engine is for), 007 (the block), 014 (the accumulator), 032
(the block scale must never clip the block maximum, which corrects the scale rule of 009 and 010 and
supersedes 031), 033 (what goes into L5, which closes 026's tile and the three open dials), 034 (the
payload rule is per pass, which corrects 033's payload row) and 035 (what rung L6 settled: the store draw is
the mechanism, and an FP4 residual is worse than no residual at all). Then 036 and 037, which close the
optimizer state format, and 038, which compares seven optimizer rules and finds that the one that holds the
accuracy costs 29.8% of the part, 4.8 points over the 25% target. 038 also names the one number in the
design that is still Dzemo's to move. 039 then says every rule is built and the user chooses one at run
time, which keeps the engine general but fixes the memory budget at Adam's 29.8%, the worst of the six.
