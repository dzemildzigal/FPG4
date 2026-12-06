# rtl/package: the contract every other folder imports

This folder holds one file. It has no logic, no clock and no ports. It declares the widths and the names that
the rest of the engine agrees on, so that a payload is the same four bits in the lane, in the encoder and in the
register file.

If a "width" is a number of wires that carry a value, this file is where every width in the engine is written
down once.

## The files

| File | Module | Role |
|-|-|-|
| `fpg4_pkg.sv` | none, it is a package | every type, every width, every format constant and every training constant the engine uses |

The important contents, and why each one exists:

| Name | Value | Why |
|-|-|-|
| `BLOCK` | 16 | one block is sixteen payloads. Every scale in the engine belongs to one block of sixteen |
| `payload_t` | 4 bits | one FP4 payload code: one sign bit and three magnitude bits |
| `scale_t` | 8 bits | one block scale code, shared by a whole block |
| `SCALE_NAN` | `8'hFF` | a scale code of all ones means "this block is not a number" |
| `s_t`, `S_W` | 13 bits | the block sum of sixteen payload products, `|s| <= 2304` |
| `term_t`, `TERM_W` | 21 bits | one term's significand after the two scale significands multiply in |
| `u_t`, `U_W` | 17 bits | the first stage of the term unit |
| `ACC_W` | 48 bits | the layer accumulator |
| `K0_UE6M2`, `K0_UE5M3` | −66, −36 | the format's own exponent base |
| `OFFSET_UE6M2`, `OFFSET_UE5M3` | 68, 38 | the format's exponent offset. The offset cancels in every difference the engine takes, which is why the datapath never adds it |
| `scale_fmt_e` | two values | `SCALE_UE6M2` is the default and `SCALE_UE5M3` is also built |
| `M_BITS`, `V_EXP_W`, `V_CODE_W` | 16, 8, 6 | the first moment and the second moment of the optimizer |
| `LR_Q`, `LR_SHIFT` | 1049, 20 | the learning rate as an integer, 1049 / 2^20 |
| `CT_ENTRIES` | 1,280 | the continual learning table: 20 octaves at 64 entries per octave |
| `N_COUNTERS` | 6 | the counters the register file exposes |

The last four rows are the point of this file for the modes. **The package already carries the training and the
continual learning constants.** Nothing about them is inference specific, and no other folder may declare its
own copy of any of them.

## Where this folder sits in the engine

It sits under all of them. The chain a tile walks is:

    DDR -> stream/ -> memory/ -> engine/forward_seq -> datapath/lane_array
        -> encoder/ -> back into memory/ -> next layer -> stream/out_stream -> DDR

and every arrow in that chain moves a `payload_t` or a `scale_t` that is defined here. `registers/` writes the
point and the bases defined here. `top/` wires the two together.

## Why the lane count does not change this folder

Nothing in the package counts lanes. `BLOCK` is 16 because the format says so, not because of how many lanes
exist. A design with one lane, four lanes, eight lanes or sixty four lanes imports this file unchanged.

## The three modes

| Mode | What this folder does | What it does not do |
|-|-|-|
| Inference | supplies every width the forward chain uses | nothing mode specific |
| Foundation training | supplies `M_BITS`, `V_*`, `LR_*`, `E_MAX`, the clip rails | it holds no arithmetic, so it cannot train anything by itself |
| Continual learning | supplies `CT_*`, the table geometry | the table itself is not built |

A constant in this file is a decision, and a decision belongs in one place. That is the whole job.

## The rule for adding to this file

Put a value here only when **more than one folder** needs it. A width that one block uses belongs in that block.
A width that two blocks must agree on belongs here, because the alternative is two copies that drift.
