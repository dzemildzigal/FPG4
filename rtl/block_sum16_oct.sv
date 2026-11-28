// block_sum16_oct.sv
//
// The same sixteen products, grouped in TWO statements of EIGHT addends each. It exists to answer one
// question with a number instead of an argument: does a wider group win, and how far.
// Max of a group is 8 times 144 = 1152, which needs 11 bits. The final sum is 2304, which needs 12.
`timescale 1ns/1ps

module block_sum16_oct
  import fpg4_pkg::*;
(
  input  prod_t p[BLOCK],
  output sum_t  sum
);

    logic [10:0] h[2];

    assign h[0] = {3'b000, p[0]} + {3'b000, p[1]} + {3'b000, p[2]} + {3'b000, p[3]} +
                  {3'b000, p[4]} + {3'b000, p[5]} + {3'b000, p[6]} + {3'b000, p[7]};
    assign h[1] = {3'b000, p[8]} + {3'b000, p[9]} + {3'b000, p[10]} + {3'b000, p[11]} +
                  {3'b000, p[12]} + {3'b000, p[13]} + {3'b000, p[14]} + {3'b000, p[15]};

    assign sum = {1'b0, h[0]} + {1'b0, h[1]};

endmodule
