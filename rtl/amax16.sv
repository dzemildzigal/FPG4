// amax16.sv
//
// One building block: the largest magnitude of a block of sixteen values, found as the values arrive.
//
// WHERE IT SITS. The encoder of spec 4.4 step 5 needs `amax`, the largest |v| of a block, before it can choose
// the scale of that block. The values of a block arrive over sixteen clocks, so the maximum is kept in a
// register and compared against each new value, and `done` marks the clock where the register holds the answer.
//
// WHY ONE COMPARATOR AND NOT A TREE. A tree over sixteen inputs needs fifteen comparators of forty eight bits,
// about 180 LUT6. This block needs one comparator, one register and one clock enable, about 110 LUT6, and it
// lends itself to the two pass order that the store already uses: pass one finds the sixteen scales of a tile,
// pass two quantizes against them.
//
// THE MAGNITUDE COMES FROM `mag48`, so the compare works on unsigned values and a negative value is as large as
// its positive twin. That is what the scale rule needs: the scale is chosen from |v|.
`timescale 1ns/1ps

module amax16
  import fpg4_pkg::*;
(
    input  logic                    clk,
    input  logic                    clr,        // 1 clears the running maximum, one clock, synchronous
    input  logic                    in_valid,   // 1 when v carries a value of the block
    input  logic                    last,       // 1 with the sixteenth value of the block
    input  logic signed [ACC_W-1:0] v,          // one value of the block
    output logic        [ACC_W-1:0] amax,       // the largest magnitude seen since clr
    output logic                    done        // 1 on the clock after `last`, when amax is the answer
);

    logic [ACC_W-1:0] mag;
    mag48 u_mag (.v(v), .mag(mag));

    always_ff @(posedge clk) begin
        if (clr)                 amax <= '0;
        else if (in_valid & (mag > amax)) amax <= mag;
    end

    always_ff @(posedge clk) begin
        if (clr) done <= 1'b0;
        else     done <= in_valid & last;
    end

endmodule
