// acc_store.sv
//
// One building block: where the finished accumulators of a layer wait.
//
// One bank per lane. The read answers one clock after the address. Each bank is its own array inside a generate
// block: Vivado rejects a two-dimensional bank array as a distributed RAM (`incorrect usage` on the 2-D variable),
// while one DEPTH x ACC_W array per lane infers LUT RAM cleanly and stays far below the synthesis variable limit.
// Small banks use distributed RAM (`DISTRIB=1`); the dirty deep training store keeps block RAM.
`timescale 1ns/1ps

module acc_store
  import fpg4_pkg::*;
#(
    parameter int unsigned AW      = 8,
    parameter int unsigned LANES   = 4,
    parameter int unsigned DEPTH   = 256,
    parameter bit          DISTRIB = 1'b0
)(
    input  logic                    clk,
    input  logic                    wr_en,
    input  logic [AW-1:0]           wr_addr,
    input  logic signed [ACC_W-1:0] wr_data[LANES],
    input  logic                    rd_en,
    input  logic [AW-1:0]           rd_addr,
    output logic signed [ACC_W-1:0] rd_data[LANES]
);

    generate
        for (genvar g = 0; g < LANES; g++) begin : g_bank
            (* ram_style = "distributed" *) logic signed [ACC_W-1:0] mem_d [0:DEPTH-1];
            logic signed [ACC_W-1:0] mem_b [0:DEPTH-1];
            always_ff @(posedge clk) begin
                if (DISTRIB) begin
                    if (wr_en) mem_d[wr_addr] <= wr_data[g];
                    if (rd_en) rd_data[g] <= mem_d[rd_addr];
                end else begin
                    if (wr_en) mem_b[wr_addr] <= wr_data[g];
                    if (rd_en) rd_data[g] <= mem_b[rd_addr];
                end
            end
        end
    endgenerate

endmodule
