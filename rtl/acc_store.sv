// acc_store.sv
//
// One building block: where the finished accumulators of a layer wait.
//
// FOUR BANKS AND NOT ONE WIDE WORD. The four lanes finish together, so the store takes four numbers in one clock
// and gives four numbers back in one clock. A memory of four times the width at a quarter of the depth does the
// same job and asks the tool for a forty eight bit times four word, which it will not infer as a block RAM. Four
// banks of forty eight bits infer perfectly, cost one address each and no logic at all.
//
// The address is the element index divided by four: the store holds the row times the output count, and each
// address covers four output elements of one row.
`timescale 1ns/1ps

module acc_store
  import fpg4_pkg::*;
#(
    parameter int unsigned AW    = 8,           // address width in elements divided by four
    parameter int unsigned LANES = 4,
    parameter int unsigned DEPTH = 256
)(
    input  logic                    clk,

    input  logic                    wr_en,
    input  logic [AW-1:0]           wr_addr,
    input  logic signed [ACC_W-1:0] wr_data[LANES],

    input  logic                    rd_en,
    input  logic [AW-1:0]           rd_addr,
    output logic signed [ACC_W-1:0] rd_data[LANES]
);

    // One bank per lane. The read answers one clock after the address, the same shape as the tile memory, so a
    // reader can pipeline the two the same way.
    logic signed [ACC_W-1:0] bank[LANES][DEPTH];

    always_ff @(posedge clk) begin
        if (wr_en) begin
            for (int k = 0; k < LANES; k++) bank[k][wr_addr] <= wr_data[k];
        end
    end

    always_ff @(posedge clk) begin
        if (rd_en) begin
            for (int k = 0; k < LANES; k++) rd_data[k] <= bank[k][rd_addr];
        end
    end

endmodule
