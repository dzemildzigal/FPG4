// dz_chain.sv
//
// THE HANDOFF FROM ONE LAYER'S ACTIVATION GRADIENT TO THE NEXT LAYER'S GRADIENT OPERAND.
//
//     da, pa2 = rot_bwd(da), pa2 - 2                    `rot_mask` does this, one 16 by 16 block at a time
//     dz      = where(caches[i-1]["z"] > 0, da, 0)      ... and the rectifier, from the stored mask
//     (next layer) zc, ztc = encode_tiles(pad16(dz), pdz)   the encoder tiles THIS, through the same window
//
// The reduction answers four features of one image per `take`, which is exactly the shape `rot_mask`'s answer port takes, so
// this file forwards the takes straight into the block with no buffer of its own: the answer block inside `rot_mask` IS the
// buffer, and it holds one image block of sixteen images by sixteen features.
//
// THE ANSWERS COME FROM A WINDOW, NOT FROM THE LIVE REDUCTION. `dgemm` cannot pause mid-run, so its takes are written into an
// answer window (`grad_window`, the same block the encoder reads, `DW` bits wide) during the activation-gradient pass, and
// this file reads them back afterwards. One window read is sixteen IMAGES at one feature, which is one bank of the block
// filled in one clock through the row write; sixteen reads fill the block, and then the block rotates.
//
// THE WINDOW IS THE PARENT'S. The rectified rows leave through `out_*` and the parent writes them into the same
// `grad_window` the encoder reads, so the next layer's encode needs no copy: the values are already where the window port
// looks, with `wr_blk` = the image block, `wr_img` = the image inside it, and `wr_pos` = the feature.

`timescale 1ns/1ps

module dz_chain
  import fpg4_pkg::*;
#(
    parameter int unsigned BLOCK = 16,
    parameter int unsigned LANES = 4,
    parameter int unsigned W     = 48,
    parameter int unsigned OW    = W + 4,
    parameter int unsigned GW    = 48,
    parameter int unsigned AW    = 6,          // the answer window's position width
    parameter int unsigned BAW   = 3           // its block width
)(
    input  logic                 clk,
    input  logic                 clr,

    input  logic                 start,
    input  logic [15:0]          nb_img,       // image blocks to walk, eight for a layer of 128 images
    input  logic [15:0]          ngrp,         // feature groups per image, four for 64 features
    input  logic [15:0]          base_a,       // the activation tensor's first tile, for the mask read
    input  logic [15:0]          ng_a,         // activation tiles per image block
    output logic                 busy,
    output logic                 done,

    // THE ANSWER WINDOW, read one feature at a time: sixteen images per read
    output logic                 an_col_en,
    output logic [BAW-1:0]       an_col_blk,
    output logic [AW-1:0]        an_col_pos,
    input  logic signed [W-1:0]  an_col_vec[BLOCK],
    input  logic                 an_col_valid,

    // THE MASK, from the store
    output logic                 mk_en,
    output logic [15:0]          mk_tile,
    output logic [3:0]           mk_bank,
    input  logic [BLOCK-1:0]     mk_bits,
    input  logic                 mk_valid,

    // THE RECTIFIED ROWS, for the parent's window
    output logic                 out_en,
    output logic [15:0]          out_img,
    output logic [15:0]          out_f0,
    output logic signed [OW-1:0] out_v[BLOCK],

    output logic [31:0]          ntake_q,
    output logic [31:0]          clocks
);

    // ------------------------------------------------------------------ the rotation block, one call per 16 by 16
    logic                 rm_start = 1'b0, rm_busy, rm_done;
    logic [15:0]          rm_img_base, rm_f_base;
    // `blk_q * ng_a` as a running base: it steps by `ng_a` when the image block advances. A multiply here inferred a
    // DSP48E1 in the block design's module-reference synthesis.
    logic [15:0] blk_off_q;
    logic [15:0]          rm_groups;

    logic                 aw_row_en;
    logic [3:0]           aw_row_f;
    logic signed [GW-1:0] aw_row_v[BLOCK];

    rot_mask #(.BLOCK(BLOCK), .LANES(LANES), .W(W), .OW(OW), .GW(GW)) u_rm (
        .clk(clk), .clr(clr), .start(rm_start),
        .f_base(rm_f_base), .base_a(base_a), .img_off(16'(blk_off_q)), .img_base(rm_img_base),
        .busy(rm_busy), .done(rm_done),
        .aw_en(1'b0), .aw_img(4'd0), .aw_f0(4'd0), .aw_v('{default: '0}),
        .aw_row_en(aw_row_en), .aw_row_f(aw_row_f), .aw_row_v(aw_row_v),
        .mk_en(mk_en), .mk_tile(mk_tile), .mk_bank(mk_bank), .mk_bits(mk_bits), .mk_valid(mk_valid),
        .out_en(out_en), .out_img(out_img), .out_f0(out_f0), .out_v(out_v),
        .groups(rm_groups), .clocks());

    // ------------------------------------------------------------------ the order
    typedef enum logic [2:0] {S_IDLE, S_LOAD, S_GRP, S_GRP_W, S_NEXT, S_DONE} state_e;
    state_e st;

    logic [15:0] blk_q, fg_q;
    logic [4:0]  k_q;              // which of the sixteen features is being read
    logic [4:0]  k_qq;             // the feature asked for on the PREVIOUS clock, which is the one being answered
    logic [31:0] ntake, clk_q;
    logic        busy_seen;

    // ONE READ IS ONE BANK: the window answers sixteen images at the feature the address names, and the block's row write
    // takes exactly that shape.
    assign an_col_en  = (st == S_LOAD);
    assign an_col_blk = BAW'(blk_q);
    assign an_col_pos = AW'(16'(fg_q) * 16'(BLOCK) + 16'(k_q));

    always_comb begin
        for (int i = 0; i < BLOCK; i++) aw_row_v[i] = GW'(an_col_vec[i]);
    end

    // THE WINDOW IS REGISTERED, so the answer arriving now belongs to the feature asked for on the previous clock. Filing it
    // under `k_q` labels every bank one feature late (fault 191: a registered source answers the previous question).
    assign aw_row_en = (st == S_LOAD) && an_col_valid;
    assign aw_row_f  = k_qq[3:0];

    assign busy     = (st != S_IDLE) && (st != S_DONE);
    assign done     = (st == S_DONE);
    assign ntake_q  = ntake;
    assign clocks   = clk_q;

    always_ff @(posedge clk) begin
        if (clr) clk_q <= '0;
        else if (busy) clk_q <= clk_q + 32'd1;
    end

    always_ff @(posedge clk) begin
        if (clr) k_qq <= '0;
        else if (an_col_en) k_qq <= k_q;
    end

    always_ff @(posedge clk) begin
        if (clr) begin
            st         <= S_IDLE;
            blk_q      <= '0;
            fg_q       <= '0;
            blk_off_q  <= '0;
            ntake      <= '0;
            rm_start   <= 1'b0;
            rm_img_base <= '0;
            rm_f_base  <= '0;
            busy_seen  <= 1'b0;
        end else begin
            rm_start <= 1'b0;
            case (st)
                S_IDLE: begin
                    if (start) begin
                        blk_q <= '0;
                        fg_q  <= '0;
                        blk_off_q <= '0;
                        k_q   <= '0;
                        ntake <= '0;
                        st    <= S_LOAD;
                    end
                end
                // SIXTEEN READS FILL ONE FEATURE GROUP, one bank per read.
                S_LOAD: begin
                    if (k_q == 5'd16) begin k_q <= '0; st <= S_GRP; end
                    else if (an_col_valid) begin
                        k_q   <= k_q + 5'd1;
                        ntake <= ntake + 32'd1;
                    end
                end
                S_GRP: begin
                    rm_img_base <= 16'(blk_q << 4);
                    rm_f_base   <= 16'(fg_q << 4);
                    rm_start    <= 1'b1;
                    busy_seen   <= 1'b0;
                    st          <= S_GRP_W;
                end
                S_GRP_W: begin
                    busy_seen <= busy_seen || rm_busy;
                    if ((busy_seen || rm_busy) && rm_done) begin
                        if (fg_q + 16'd1 >= ngrp) begin
                            fg_q <= '0;
                            if (blk_q + 16'd1 >= nb_img) st <= S_DONE;
                            else begin blk_q <= blk_q + 16'd1; blk_off_q <= blk_off_q + ng_a; st <= S_LOAD; end
                        end else begin
                            fg_q <= fg_q + 16'd1;
                            st   <= S_LOAD;
                        end
                    end
                end
                S_DONE: st <= S_IDLE;
                default: st <= S_IDLE;
            endcase
        end
    end

endmodule
