`timescale 1ns/1ps

// ans_store: one layer's activation gradient, held between the reduction that makes it and the rotation that consumes it.
//
// WHY THIS BLOCK EXISTS. The reduction issues four values of one image per clock and cannot pause; the rotation reads sixteen
// images of one feature per clock. Neither shape is the other's, and the value has to sit somewhere between them. That
// somewhere is this store.
//
// THE TWO SHAPES, and both are properties of the reduction and the butterfly, not of this file:
//
//     write: four features of ONE image      `wr_v[LANES]` at `wr_img`, features `wr_f0` upward
//     read:  sixteen images of ONE feature   `col_vec[BLOCK]` at `col_pos`
//
// A transpose is not an operation here. The write puts a value in `mem[feature][image]` and the read walks the images of one
// feature along its low index, so the two shapes are two walks of the same array and no value ever moves twice.
//
// THE SIZE IS THE TENSOR, not the block. Eight image blocks of sixteen images and sixty four features is what a layer of one
// hundred and twenty eight images carries; the caller sends its own shape and the array is as large as the index space
// (fault 186's rule, applied at the declaration).

module ans_store
  import fpg4_pkg::*;
  #(
    parameter int unsigned BLOCK = 16,      // images per block, the rotation's unit
    parameter int unsigned LANES = 4,       // values written per clock
    parameter int unsigned W     = 48,      // the value width
    parameter int unsigned NB    = 8,       // image blocks held
    parameter int unsigned NF    = 64,      // features held
    parameter int unsigned AW    = 6,       // position width, log2 of NF
    parameter int unsigned BAW   = 3,        // block width, log2 of NB
    // A ZERO-MEMORY INSTANCE keeps the same handshake, ready and valid timing but stores nothing and reads
    // zero. The training top uses it while the rotation's dz output has no consumer in the chip: the memory
    // was trimmed at the end of synthesis, but only AFTER the preliminary block-RAM report counted its eleven
    // RAMB36 tiles and pushed real memories (four grad_window images and the store mask) into distributed RAM.
    parameter bit          ZERO_MEM = 1'b0
)(
    input  logic                 clk,
    input  logic                 clr,

    // THE REDUCTION'S SHAPE: one image, four features, one clock per take
    input  logic                 wr_en,
    input  logic [BAW-1:0]       wr_blk,
    input  logic [3:0]           wr_img,
    // THE FEATURE IDEX IS AS WIDE AS THE FEATURE SPACE, not as wide as a block: the reduction's group start runs to sixty,
    // and four bits hold fifteen (fault 197).
    input  logic [AW-1:0]        wr_f0,
    input  logic signed [W-1:0]  wr_v[LANES],

    // THE ROTATION'S SHAPE: one feature, sixteen images, one clock of latency
    input  logic                 col_en,
    input  logic [BAW-1:0]       col_blk,
    input  logic [AW-1:0]        col_pos,
    output logic signed [W-1:0]  col_vec[BLOCK],
    output logic                 col_valid,

    output logic [31:0]          n_written,
    output logic                 ready
);

    // ONE WORD IS ONE COLUMN: sixteen images of one feature, 16 x 48 = 768 bits. The old shape kept one word per
    // image and served the column with sixteen parallel reads of sixteen different words, and the write with four
    // part-select writes in one clock: a block RAM has one read and one write, so Vivado dissolved 393,216 bits
    // and crashed (EXCEPTION_ACCESS_VIOLATION, no message). One word per (block, feature) is 512 words = 11 RAMB36.
    localparam int unsigned WW    = BLOCK * W;
    localparam int unsigned DEPTH = NB * NF;
    localparam int unsigned IW    = BAW + AW;

    logic [WW-1:0] rd_q;

    // THE WRITE IS SERIALISED: four lanes, one read-modify-write per clock, four clocks per take.
    logic                 wr_busy;
    logic [1:0]           lane_q;
    logic [BAW-1:0]       blk_q;
    logic [3:0]           img_q;
    logic [AW-1:0]        f0_q;
    logic signed [W-1:0]  vq [LANES];
    logic signed [W-1:0]  vsel;
    logic [IW-1:0]        waddr, raddr;
    logic [31:0]          cnt_q;

    assign waddr = IW'(blk_q) * IW'(NF) + IW'(f0_q) + IW'(lane_q);
    assign raddr = wr_busy  ? IW'(blk_q) * IW'(NF) + IW'(f0_q) + IW'(lane_q) + IW'(1)
                 : wr_en    ? IW'(wr_blk) * IW'(NF) + IW'(wr_f0)
                 :            IW'(col_blk) * IW'(NF) + IW'(col_pos);

    always_comb begin
        case (lane_q)
            2'd0:    vsel = vq[0];
            2'd1:    vsel = vq[1];
            2'd2:    vsel = vq[2];
            default: vsel = vq[3];
        endcase
    end

    function automatic [WW-1:0] ins(input [WW-1:0] w, input [3:0] k, input logic signed [W-1:0] v);
        ins = w;
        ins[int'(k) * W +: W] = v;
    endfunction

    logic [WW-1:0] mem [0:DEPTH-1];
    always_ff @(posedge clk) begin
        if (ZERO_MEM) begin
            rd_q <= '0;
        end else begin
            rd_q <= mem[raddr];
            if (!clr && wr_busy) mem[waddr] <= ins(rd_q, img_q, vsel);
        end
    end

    always_ff @(posedge clk) begin
        if (clr) begin
            cnt_q   <= '0;
            wr_busy <= 1'b0;
            lane_q  <= 2'd0;
            blk_q   <= '0;
            img_q   <= '0;
            f0_q    <= '0;
            for (int l = 0; l < LANES; l++) vq[l] <= '0;
        end else if (wr_busy) begin
            if (lane_q == 2'(LANES - 1)) begin
                wr_busy <= 1'b0;
                cnt_q   <= cnt_q + 32'(LANES);
            end else begin
                lane_q <= lane_q + 2'd1;
            end
        end else if (wr_en) begin
            wr_busy <= 1'b1;
            lane_q  <= 2'd0;
            blk_q   <= wr_blk;
            img_q   <= wr_img;
            f0_q    <= wr_f0;
            for (int l = 0; l < LANES; l++) vq[l] <= wr_v[l];
        end
    end

    // THE READ IS REGISTERED, one clock, and the address travels with it: a caller that asks for (block, feature) on one
    // clock reads it on the next, and `col_valid` says when.
    logic col_v_q;
    always_ff @(posedge clk) begin
        if (clr) col_v_q <= 1'b0;
        else     col_v_q <= col_en;
    end

    always_comb begin
        for (int i = 0; i < BLOCK; i++)
            col_vec[i] = $signed(rd_q[int'(i) * W +: W]);
    end

    assign col_valid = col_v_q;
    assign n_written = cnt_q;
    assign ready     = !wr_busy;

endmodule
