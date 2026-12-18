// acc_store.sv
//
// One building block: where the finished accumulators of a layer wait.
//
// One bank per lane. The read answers one clock after the address. Each bank is its own array inside a generate
// block: Vivado rejects a two-dimensional bank array as a distributed RAM (`incorrect usage` on the 2-D variable),
// while one DEPTH x ACC_W array per lane infers LUT RAM cleanly and stays far below the synthesis variable limit.
// Small banks use distributed RAM (`DISTRIB=1`); the dirty deep training store keeps block RAM.
//
// WIDE LANES (LANES > 16): the distributed store is 2,048 LUTs at LANES=64 (the largest fixed block after the
// shared encoder). A single wide block-RAM array holds all lanes for one address and maps to 43 RAMB36 tiles
// (3072 bits across 72-bit BRAM ports), which saves the 2,048 LUTRAM and fits the 140-tile device (89.5 + 43).
// The narrow path keeps the per-lane distributed arrays because the training bias store and small lane counts
// rely on the combinational small-bank behaviour.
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

    logic signed [ACC_W-1:0] rd_wide[LANES];
    logic signed [ACC_W-1:0] rd_narrow[LANES];

    generate
        if (LANES > 16) begin : g_wide_block
            localparam int unsigned WW = LANES * ACC_W;
            (* ram_style = "block" *) logic [WW-1:0] mem [0:DEPTH-1];
            logic [WW-1:0] wr_pack;
            logic [WW-1:0] rd_q;
            always_comb begin
                for (int k = 0; k < LANES; k++) wr_pack[k*ACC_W +: ACC_W] = wr_data[k];
            end
            always_ff @(posedge clk) begin
                if (wr_en) mem[wr_addr] <= wr_pack;
                if (rd_en) rd_q <= mem[rd_addr];
            end
            always_comb begin
                for (int k = 0; k < LANES; k++) rd_wide[k] = signed'(rd_q[k*ACC_W +: ACC_W]);
            end
        end else begin : g_bank
            for (genvar g = 0; g < LANES; g++) begin : g_bank_lane
                (* ram_style = "distributed" *) logic signed [ACC_W-1:0] mem_d [0:DEPTH-1];
                logic signed [ACC_W-1:0] mem_b [0:DEPTH-1];
                always_ff @(posedge clk) begin
                    if (DISTRIB) begin
                        if (wr_en) mem_d[wr_addr] <= wr_data[g];
                        if (rd_en) rd_narrow[g] <= mem_d[rd_addr];
                    end else begin
                        if (wr_en) mem_b[wr_addr] <= wr_data[g];
                        if (rd_en) rd_narrow[g] <= mem_b[rd_addr];
                    end
                end
            end
        end
    endgenerate

    always_comb begin
        for (int k = 0; k < LANES; k++)
            rd_data[k] = (LANES > 16) ? rd_wide[k] : rd_narrow[k];
    end

endmodule
