// block_sum16_flat.sv
//
// The same sixteen products in ONE statement. Max is 2304, which needs 12 bits, and the 4-bit zero
// extension gives 12-bit addends.
`timescale 1ns/1ps

module block_sum16_flat
  import fpg4_pkg::*;
(
  input  prod_t p[BLOCK],
  output sum_t  sum
);

    assign sum = {4'b0000, p[0]}  + {4'b0000, p[1]}  + {4'b0000, p[2]}  + {4'b0000, p[3]}  +
                 {4'b0000, p[4]}  + {4'b0000, p[5]}  + {4'b0000, p[6]}  + {4'b0000, p[7]}  +
                 {4'b0000, p[8]}  + {4'b0000, p[9]}  + {4'b0000, p[10]} + {4'b0000, p[11]} +
                 {4'b0000, p[12]} + {4'b0000, p[13]} + {4'b0000, p[14]} + {4'b0000, p[15]};

endmodule
