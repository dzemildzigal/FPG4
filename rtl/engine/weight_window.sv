// weight_window.sv
//
// The lane-private weight window of docs/rtl-plan.md 5.191. Each lane owns one 72-bit memory: 64 payload bits and
// one 8-bit block scale code, the same record shape as `tile_bank16`.
//
// WHY ONE MEMORY PER LANE. The forward walker reads one weight record per lane per clock. A shared memory would
// need LANES read ports, and Vivado refuses more than one read port on a block RAM for LANES above two. Separate
// lane memories keep one read port each and make the lane count an independent synthesis parameter: L lanes cost L
// weight-window blocks, and nothing else in the window scales with L.
//
// The window holds the two supergroup buffers. The address is `{buffer_parity, group_in_supergroup, kb}` from the
// loader and walker; this module only stores and returns the record. Write and read can happen in the same clock.
// Read latency is one clock, the same shape as `tile_bank16`, so `forward_seq` reads it unchanged.
`timescale 1ns/1ps

module weight_window
  import fpg4_pkg::*;
#(
    parameter int unsigned LANES = 4,
    parameter int unsigned AW    = 9,       // 512 records per lane is one RAMB36 at 72 bits
    parameter int unsigned DEPTH = 512
)(
    input  logic              clk,

    // One write port per lane. The loader routes each arriving record to its lane.
    input  logic              wr_en[LANES],
    input  logic [AW-1:0]     wr_addr[LANES],
    input  logic [71:0]       wr_data[LANES],

    // One read port per lane. A shared enable and one address per lane.
    input  logic              rd_en,
    input  logic [AW-1:0]     rd_addr[LANES],
    output logic [71:0]       rd_data[LANES]
);

    // ONE ARRAY PER LANE IN A GENERATE BLOCK. Vivado has a per-variable synthesis limit of 1,000,000 bits
    // ([Synth 8-4556]); a single [LANES][DEPTH] variable exceeded it at 32 lanes (1,179,648 bits). Separate
    // per-lane arrays are also the honest shape: these are independent memories, not one wide memory.
    generate
        for (genvar g = 0; g < LANES; g++) begin : g_lane
            logic [71:0] mem [0:DEPTH-1];
            always_ff @(posedge clk) begin
                if (wr_en[g]) mem[wr_addr[g]] <= wr_data[g];
                if (rd_en)    rd_data[g] <= mem[rd_addr[g]];
            end
        end
    endgenerate

endmodule
