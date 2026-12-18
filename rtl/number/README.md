# rtl/number

This folder holds the number format blocks: decode a payload, multiply scales, snap a scale to a block maximum, and quantise an answer back to FP4.

| File | Role |
|-|-|
| `payload_dec.sv`, `payload_mul.sv`, `payload_carry16.sv` | Payload decode, product, and 16-pair carry form. |
| `scale_prod.sv`, `scale_snap.sv` | Scale product and scale selection. |
| `quant_shift.sv`, `norm_window.sv`, `mag48.sv`, `payload_quant.sv` | Quantiser shift, normalisation window, magnitude, and payload rounding. |
| `div_seq.sv`, `exp2_neg.sv`, `exp2_rom.sv`, `log2_q24.sv`, `log2_rom.sv` | Small arithmetic helpers for division, exponent, and logarithm. |
| `hadamard16.sv` | 16-point rotation used in the training activation path. |
| `softmax_row.sv`, `softmax_tap.sv` | Softmax, loss, and `dZ` for training. |

The payload is FP4 E2M1. The block scale is 8 bits: `UE6M2` or `UE5M3`. No block has a subnormal band; scale code 255 means NaN.
