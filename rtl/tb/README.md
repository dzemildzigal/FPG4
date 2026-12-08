# rtl/tb: the benches and the vectors they are checked against

Every block in this tree is proven by comparing it against a **Python integer model**, not against a hope. This
folder holds the two halves of that proof: the bench, which is SystemVerilog, and the vector file, which Python
wrote.

A **vector file** is one line per case, the inputs and the expected outputs, produced by the same Python function
the training loop calls. A **bench** drives one line, waits for the block, and compares every output bit.

## The two kinds of file

| Kind | Names | What it is |
|-|-|-|
| Bench | `tb_<block>.sv` | one file per block. It drives inputs and compares outputs. Some files hold two benches, one per scale format |
| Vector | `vec_<block>[_<format>].txt` | the expected answers, written by `python/*_vectors.py` before the RTL existed |

Twenty three vector files. A bench that needs no vector file builds its stimulus itself, and the best of those
are exhaustive.

## The twenty five benches the gate runs

`rtl/gate.bat` runs these twenty five tops and stops the line on the first failure. The counts are from the last green
run, build 90, 2026-12-08.

| Top | What it gates | Checks |
|-|-|-:|
| `tb_term_mul` | the term unit, **exhaustive**: every block sum from −2304 to +2304 against every reachable significand pair, both stages, both formats | 737,447 |
| `tb_lane_ue6m2` | the whole lane, both formats | 54,102 |
| `tb_lane_ue5m3` | " | 48,117 |
| `tb_lane_array_ue6m2` | four lanes side by side, so the column split and the shared activation | 216,408 |
| `tb_lane_array_ue5m3` | " | 192,468 |
| `tb_pquant_ue6m2` | the quantiser, depth agnostic | 28,331 |
| `tb_pquant_ue5m3` | " | 27,941 |
| `tb_qshift_ue6m2` | the shift amount, sixteen thousand cases per format | 8,128 |
| `tb_qshift_ue5m3` | " | 8,144 |
| `tb_enc_block_ue6m2` | the whole encoder, sixteen payloads per block, with an injected fault case | 2,562 |
| `tb_enc_block_ue5m3` | " | 2,562 |
| `tb_collector` | the gather order, the shelf, the maximum, the handover, and the sign path | 2,777 |
| `tb_relu` | the activation, on and off, with negative answers present so the comparison can fail | 2,540 |
| `tb_dma_bridge` | seventeen bytes into one block, both beat widths | 1,633 |
| `tb_tile_mem` | one tile, one write port, five read ports | 748 |
| `tb_axis_block_asm` | whole blocks out of a byte stream, both widths | 684 |
| `tb_amax16p` | the maximum, `UNITS` at a time | 103 |
| `tb_out_stream` | walking the store onto an AXI-Stream, three channel speeds, back pressure, and one request per address | 381 |
| `tb_fwd_engine` | the whole layer, engine against a reference encoder | 62 |
| `tb_axis_gearbox` | wide beats into one byte per clock | 60 |
| `tb_tile_mem_bank4` | four rotated banks in place of one memory, swept over every base | 55,493 |
| `tb_desc_ram` | the descriptor table, three words per layer, one entry read per layer | 48 |
| `tb_layer_seq` | the layer and image loop, and the quiet rule at a boundary | 56 |
| `tb_fwd_model` | two layers joined: the engine, the shipped mux, the encoder writing a block the next layer reads | 37 |
| `tb_ro_join` | `fwd_engine` and `out_stream` joined the way `fwd_top` joins them: a walk after every layer, one last beat per batch | 25 |
| `tb_ro_join_wide` | the same join on a layer with **sixty four outputs**: sixteen groups, four encoder blocks, and every one of them has to land | 29 |

**Total: 1,390,886 comparisons, 0 failures.**

`tb_ro_join_wide` exists because a bench can prove a contract at the wrong SIZE. `tb_ro_join` asks the encoder for one block
per layer; the model on silicon asks for four. Build 91 made the read out walk faster and lost half of those four blocks
while every bench passed, because no case in the directory had a layer wider than sixteen outputs. Sixty four is the
smallest width that asks for four blocks, and `python/model3_wide.py` builds it. A change to anything that sets the rate of
the walk is now proved against that case and not against one block.

`tb_ro_join` is the older of the two and it exists because of a fault no other bench could see. In model mode the read out
is the input of the next layer, so a walk that does not run after every layer leaves every layer above zero reading stale
memory. `tb_fwd_model` plays the read out itself, so it passes either way. The new bench instantiates both blocks with
`fwd_top`'s own wiring and fails on the design that shipped without the walk. `docs/rtl-plan.md` section 5.62 has the
record.

## The twelve benches that are not in the gate

These exist and pass when run by hand, but the gate does not run them. Some are covered indirectly, some are
not. They are listed so nobody assumes they are running.

| File | Bench | Covered by the gate through | Honest status |
|-|-|-|-|
| `tb_mag48.sv` | `tb_mag48` | `tb_pquant_*` and `tb_collector` | 207 checks, standalone |
| `tb_norm_window.sv` | `tb_norm_window` | `tb_pquant_*` | 3,342 checks, standalone |
| `tb_payload_dec.sv` | `tb_payload_dec` | `tb_lane_*` | 51 checks, standalone |
| `tb_payload_mul16.sv` | `tb_payload_mul16` | nothing, that block is not in the lane any more | kept as the measurement |
| `tb_block_sum16.sv` | `tb_block_sum16` | nothing, that block is not in the lane any more | kept as the measurement |
| `tb_scale_prod.sv` | `tb_scale_prod` | `tb_lane_*` | 131,072 checks, standalone |
| `tb_scale_snap.sv` | `tb_scale_snap`, `tb_snap_ue6m2`, `tb_snap_ue5m3` | `tb_enc_block_*` | 243,432 checks both formats, standalone |
| `tb_align_shift.sv` | `tb_align_shift` | `tb_lane_*` | 442,464 checks, standalone |
| `tb_acc48.sv` | `tb_acc48` | `tb_lane_*` | 40,215 checks, standalone |
| `tb_rng.sv` | `tb_rng` | nothing, the store rule is not built | 514 checks, standalone |
| `tb_pkg.sv` | `tb_pkg` | nothing, the package has no behaviour | sanity only |
| `tb_dsp_internals.sv`, `tb_dsp_probe.sv` | probe benches | nothing | they measure what a DSP48E1 does, not a block |

`tb_scale_snap` and `tb_align_shift` are the two strongest standalone benches in the tree, and neither is in the
gate. Adding them is a small job with a large return.

## Where this folder sits in the engine

It is outside the engine. It is the thing that says the engine is right. A bench instantiates one block
directly, or several at once when the contract lives between them: `tb_lane_array` for four lanes, `tb_fwd_engine` for the
sequencer and one layer, `tb_fwd_model` for two layers, and `tb_ro_join` for the engine joined with the read out.

The rule that came out of builds 82 to 89: **a contract between two blocks needs a bench at the level where they are
joined.** A bench that plays one side of the contract itself cannot see that side being wired wrongly in the design.

## Why the lane count does not change this folder

`tb_lane_array` is written against `LANES` and checks every lane's answer against the same reference. A wider
array is elaborated by overriding the parameter and the same bench checks it.

The benches that would have to change for a wider array are `tb_fwd_engine` and `tb_collector`, because both
hard-code the number of groups they expect. Four lanes means four groups. Eight lanes means two groups for the
same sixteen values, and both benches would need the number as a parameter.

## Rules this folder carries

**A test that cannot fail is not a test.** The streaming fixture once had zero negative answers, so the ReLU
comparison could not fail. That is a bench that always passes and proves nothing.

**Stimulus moves on the negedge only.** Driving on the posedge races the block and the race moves when the tool
changes.

**A bench must not hard-code the latency of the block it checks.** `tb_payload_quant` used to read the answer
exactly one clock later, which tied it to a two stage pipeline. It now drives one value, polls for `out_valid`,
and passes at two stages and at three. A bench that hard-codes latency cannot be used to measure a change to
that latency.

**A poll must look before it waits.** `do..while` runs its body first, so it waits a clock before the first look,
and a two stage block has already answered by then. That mistake reported 5,666 failures on a correct design.

**Every bench should carry one injected fault.** `tb_enc_block` flips one case to a wrong expected value and
requires the bench to notice. A gate that has never gone red is a gate nobody has ever tested.

**A bench the gate runs must be on the gate's compile line.** `board/check_sources.py` enforces it, because a
bench in the run loop but not on the `xvlog` line prints `Cannot find design unit work.<bench>` and that cost a
thirteen minute gate run.

**A bench the gate runs must be in this tree and in the build scripts.** Same checker, same reason.
