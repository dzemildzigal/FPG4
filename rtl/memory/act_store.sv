`timescale 1ns/1ps

// act_store: the stage-2 activation and tile record store.
//
// One flat 72-bit record per address (64 payload bits + 8 scale bits) and one 16-bit sign/positive mask per
// record.  It replaces the 16-bank tile store and the 16-image operand window: forward activations, re-encoded
// 16x16 tiles and dZ tiles all live in one flat address space.
//
// ONE WRITE PORT AND ONE READ PORT, both block RAM, one clock of read latency.  Callers do not read and write
// the same address in the same clock.
module act_store
  import fpg4_pkg::*;
#(
    parameter int unsigned DEPTH = 2048,
    parameter int unsigned AW    = 11
)(
    input  logic            clk,
    input  logic            clr,

    input  logic            wr_en,
    input  logic [AW-1:0]   wr_addr,
    input  logic [71:0]     wr_data,
    input  logic [15:0]     wr_msk,

    input  logic            rd_en,
    input  logic [AW-1:0]   rd_addr,
    output logic [71:0]     rd_data,
    output logic [15:0]     rd_msk,
    output logic            rd_valid
);

    (* ram_style = "block" *) logic [71:0] mem [0:DEPTH-1];
    (* ram_style = "block" *) logic [15:0] msk [0:DEPTH-1];

    always_ff @(posedge clk) begin
        if (wr_en) begin
            mem[wr_addr] <= wr_data;
            msk[wr_addr] <= wr_msk;
        end
        if (rd_en) begin
            rd_data <= mem[rd_addr];
            rd_msk  <= msk[rd_addr];
        end
    end

    always_ff @(posedge clk) begin
        if (clr) rd_valid <= 1'b0;
        else     rd_valid <= rd_en;
    end

endmodule
