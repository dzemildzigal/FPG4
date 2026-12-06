# rtl/number: how one FP4 number is read, multiplied and written back

This folder holds the number system. Every file here answers one question about a single payload or a single
block scale: what does this code mean, what is it worth, what does it become after a shift, and what code should
the answer be written as.

None of these blocks knows which layer it is in, how many lanes exist, or why the numbers are being produced.
That is deliberate. A payload decode in layer one is the same decode in layer nine.

## The files

| File | Module | Role |
|-|-|-|
| `payload_dec.sv` | `payload_dec` | one 4 bit payload code in, its sign, its zero flag and its magnitude out. No clock, no memory |
| `payload_mul.sv` | `payload_mul` | one payload times one payload, as sign and magnitude. No multiplier, no adder, a table |
| `payload_carry16.sv` | `payload_carry16` | sixteen payload pairs in, sixteen magnitudes the adder tree can sum out, plus the count of the negatives |
| `payload_mul16.sv` | `payload_mul16` | the straightforward sixteen product form. **The lane no longer imports it.** Kept as the measurement it was measured for |
| `scale_prod.sv` | `scale_prod` | two 8 bit block scale codes in, one scale product out: significands multiplied, exponents added, NaN carried |
| `scale_snap.sv` | `scale_snap` | the largest magnitude of a block in, the 8 bit scale code that covers it out |
| `quant_shift.sv` | `quant_shift` | the block's scale code and the layer point in, the number of bits to shift out |
| `norm_window.sv` | `norm_window` | a 48 bit value and a shift in, the eleven bits that sit at the top of the window out, plus sticky and high flags |
| `mag48.sv` | `mag48` | the magnitude of a signed 48 bit value. Used by the collector, **not** by the quantiser any more |
| `payload_quant.sv` | `payload_quant` | one value and its block's scale code in, the 4 bit FP4 payload code out |

## The two halves, and why they are separate

**Reading a number** is `payload_dec`, `scale_prod` and the exponent sums. It is pure table lookup, it runs in
zero clocks, and its cost is measured in a handful of LUTs.

**Writing a number** is `scale_snap`, `quant_shift`, `norm_window`, `mag48` and `payload_quant`. It is the harder
half because it has to choose the scale from the data and then round to the nearest legal payload. That is why
it has a pipelined part: `payload_quant` is two stages, and `quant_shift` is computed once per block for both
quantiser instances rather than twice.

## Where this folder sits in the engine

    DDR -> stream/ -> memory/ -> engine/forward_seq -> datapath/lane_array
        -> encoder/ -> back into memory/ -> next layer -> stream/out_stream -> DDR

`datapath/` uses the reading half on every block it contracts. `encoder/` uses the writing half on every block
of answers it produces. Nothing in `engine/`, `memory/`, `stream/` or `registers/` reads or writes a payload
directly, so this folder is the only place where a payload code turns into a value and back.

## Why the lane count does not change this folder

Every file here works on ONE value or ONE pair. `payload_carry16` and `payload_mul16` work on one block of
sixteen, and sixteen is the format's number, not the lane count. Four lanes means four copies of the same
block, and the tool builds four copies without this folder knowing.

The one place where lane count appears is that `encoder/` carries two `payload_quant` instances behind a
register, so that the block's scale is computed once and used by both. That is an encoder decision, not a
number decision.

## The three modes

| Mode | What this folder does | What it does not do |
|-|-|-|
| Inference | decodes weights and activations, quantises the answers of each layer | nothing mode specific |
| Foundation training | the same decode and the same quantise, applied to gradients and to weights as well as activations. A gradient is just another block of numbers | it cannot choose a learning rate, add a momentum or update a store. Those are `adam_step` and `store_update`, which are **not built** |
| Continual learning | quantises the update before it goes into the store, which is exactly the same act as quantising an activation | the store projection and the error feedback are **not built** |

**The writing half is what makes FP4 training possible at all.** If a value could not be turned back into a
legal payload without a float, no part of training could run on the fabric. That is why `payload_quant` and its
Python integer model are the most tested blocks in the project.

## Rules this folder carries

**A block of zeros takes code zero, whatever the point.** A zero block has no magnitude, so the scale that
covers it is not a value, and `scale_snap` answers with the zero code so that the block decodes back to zeros.

**The shift is hoisted.** `quant_shift` depends only on the block's scale code and the layer point, so it is
computed once per block in `enc_block` and handed to both quantisers. Two copies of the same seven level chain
became one.

**A magnitude belongs where the value arrives.** `mag48` used to sit inside `payload_quant`, which put eleven
carry cells on the encoder's critical path. It now sits in `encoder/collector`, one register earlier, where it
costs no clock.
