// rot_mask.sv
//
// THE TWO STAGES BETWEEN THE ACTIVATION GRADIENT AND THE NEXT LAYER'S: `rot_bwd` and the rectifier.
//
//     if rot: da, pa2 = rot_bwd(da), pa2 - 2      the signs first, then the butterfly (hadamard16 as gated)
//     dz      = where(caches[i-1]["z"] > 0, da, 0)  the rectifier, masked by the previous pre-activation
//
// THE TRANSPOSE THAT IS NOT AN OPERATION. The butterfly mixes sixteen FEATURES of one image; the reduction answers sixteen
// IMAGES of one feature. `ans_block16` holds the answers as sixteen banks (features) by sixteen entries (images), so the
// value the butterfly needs is one entry from each bank — a wire each, read in one clock. Nothing is copied.
//
// THE MASK COMES OUT OF THE STORE, not out of the payload. A payload of nought is not a negative pre-activation and a sign
// bit is not the sign of `z`: 602 of 7,897 positive pre-activations in one batch encode to a zero payload
// (docs/rtl-plan.md 5.130). So the encoder stored one bit per value beside the record, and this block reads the sixteen
// bits of a feature at one image block on the mask port. Bit `i` of the mask of bank `f` is image `i` of feature `f`,
// which is exactly the bit the rectifier needs for a value the butterfly has just rotated for that same image and feature.
//
// THE ORDER INSIDE A GROUP. Per image and per group of sixteen features: read the answers (one clock), start the butterfly
// (four clocks), read sixteen mask rows (sixteen clocks, longer than the butterfly, so the two overlap), then present
// sixteen masked values. The butterfly's output is captured when its own valid arrives, because that is the only clock on
// which `y` is defined.

`timescale 1ns/1ps

module rot_mask
  import fpg4_pkg::*;
#(
    parameter int unsigned BLOCK = 16,
    parameter int unsigned LANES = 4,
    parameter int unsigned W     = 48,
    parameter int unsigned OW    = W + 4,
    parameter int unsigned GW    = 48
)(
    input  logic                 clk,
    input  logic                 clr,

    // THE RUN
    input  logic                 start,
    input  logic [15:0]          f_base,       // the first feature of this block, a multiple of sixteen
    input  logic [15:0]          base_a,
    input  logic [15:0]          img_off,      // (img_base >> 4) * ng_a, stepped by the caller: no multiply here
    // ONE IMAGE BLOCK AT A TIME. `ans_block16` holds sixteen images by sixteen features, so a run covers one block of
    // images and `img_base` says which: the mask tile and the output image both need the absolute image, and the answer
    // entries are the block's own sixteen.
    input  logic [15:0]          img_base,
    output logic                 busy,
    output logic                 done,

    // THE ANSWERS ARRIVE HERE, four features of one image per clock
    input  logic                 aw_en,
    input  logic [3:0]           aw_img,
    input  logic [3:0]           aw_f0,
    input  logic signed [GW-1:0] aw_v[LANES],

    // THE ROW WRITE, sixteen images of one feature, for a caller that reads its answers out of a window
    input  logic                 aw_row_en,
    input  logic [3:0]           aw_row_f,
    input  logic signed [GW-1:0] aw_row_v[BLOCK],

    // THE MASK, READ FROM THE STORE: one feature's sixteen bits at one image block
    output logic                 mk_en,
    output logic [15:0]          mk_tile,
    output logic [3:0]           mk_bank,
    input  logic [BLOCK-1:0]     mk_bits,
    input  logic                 mk_valid,

    // THE RECTIFIED ROW, sixteen features of one image
    output logic                 out_en,
    output logic [15:0]          out_img,
    output logic [15:0]          out_f0,
    output logic signed [OW-1:0] out_v[BLOCK],

    output logic [31:0]          groups,
    output logic [31:0]          clocks
);

    // THE SIGNS COME FIRST, and this is `fixp_train.HAD_SIGNS` exactly: value i is negated before the butterfly when bit i
    // is set. The pattern is the reference's own, copied from `HAD_SIGNS = [-1, 1, -1, 1, 1, -1, 1, -1, 1, 1, -1, 1, -1,
    // 1, -1, -1]`, so a bench that changes it changes the rotation.
    localparam logic [15:0] HAD_SIGN_BITS = 16'hd4a5;

    // ------------------------------------------------------------------ the answers, transposed by the bank they sit in
    logic                 aws_en;
    logic                 ans_rd_en = 1'b0;
    logic [3:0]           ans_rd_img = '0;
    logic signed [W-1:0]  ans_vec[BLOCK];
    logic                 ans_valid;

    ans_block16 #(.BLOCK(BLOCK), .LANES(LANES), .AW(W)) u_ans (
        .clk(clk), .clr(clr),
        .wr_en(aws_en), .wr_img(aw_img), .wr_f0(aw_f0), .wr_v(aw_v),
        .wr_row_en(aw_row_en & ~busy), .wr_row_f(aw_row_f), .wr_row_v(aw_row_v),
        .rd_en(ans_rd_en), .rd_img(ans_rd_img), .rd_vec(ans_vec), .rd_valid(ans_valid),
        .n_written());

    // The answer port is gated by the sequence, so a caller cannot write in the middle of a run.
    assign aws_en = aw_en & ~busy;

    // ------------------------------------------------------------------ the butterfly
    logic                 had_valid = 1'b0;
    logic signed [W-1:0]  had_x[BLOCK];
    logic                 had_valid_o;
    logic signed [OW-1:0] had_y[BLOCK];
    logic signed [OW-1:0] y_q[BLOCK];

    hadamard16 #(.W(W), .OW(OW)) u_had (
        .clk(clk), .clr(clr), .valid(had_valid),
        .x(had_x), .in_sign(HAD_SIGN_BITS), .sign_after(1'b0),
        .valid_o(had_valid_o), .y(had_y));

    always_ff @(posedge clk) begin
        if (clr) begin
            for (int f = 0; f < BLOCK; f++) y_q[f] <= '0;
        end else if (had_valid_o) begin
            for (int f = 0; f < BLOCK; f++) y_q[f] <= had_y[f];
        end
    end

    // ------------------------------------------------------------------ the mask rows of one feature group
    logic [BLOCK-1:0] mk_q[BLOCK];
    // THE MASK PORT IS REGISTERED, so the bits that arrive belong to the bank asked for on the PREVIOUS clock. Capturing
    // them under the current `k_q` loses the first bank and files the last one under the wrong feature (fault 191).
    logic [3:0]       mk_bank_q;

    // ------------------------------------------------------------------ the order
    typedef enum logic [2:0] {S_IDLE, S_RD, S_RD_W, S_MK, S_OUT, S_NEXT, S_DONE} state_e;
    state_e st;

    logic [15:0] img_q, g_q;         // the image and the feature group
    logic [4:0]  k_q;                // which of the sixteen mask rows, and one clock past the last
    logic [31:0] grp_q, clk_q;

    assign busy    = (st != S_IDLE) && (st != S_DONE);
    assign done    = (st == S_DONE);
    assign groups  = grp_q;
    assign clocks  = clk_q;

    // Sixteen requests, then one idle clock so the sixteenth answer can come back through a registered port.
    assign mk_en   = (st == S_MK) && (k_q < 5'd16);
    assign mk_bank = k_q[3:0];
    // THE MASK OF FEATURE f SITS IN THE SAME TILE THE LANES READ THE ACTIVATION FROM: base + image block * tiles per block
    // + the group. It is the same number `dw_addr` computes, and it is computed once here.
    // ONE BLOCK IS SIXTEEN IMAGES BY SIXTEEN FEATURES, so this file walks the images of one block and nothing else.
    assign mk_tile = 16'(base_a) + 16'(img_off) + 16'(f_base >> 4);

    always_ff @(posedge clk) begin
        if (clr) begin
            clk_q <= '0;
        end else if (busy) begin
            clk_q <= clk_q + 32'd1;
        end
    end

    always_ff @(posedge clk) begin
        if (clr) begin
            mk_bank_q <= '0;
        end else if (mk_en) begin
            mk_bank_q <= k_q[3:0];
        end
    end

    always_ff @(posedge clk) begin
        if (clr) begin
            for (int f = 0; f < BLOCK; f++) mk_q[f] <= '0;
        end else if ((st == S_MK) && mk_valid) begin
            mk_q[mk_bank_q] <= mk_bits;
        end
    end

    always_ff @(posedge clk) begin
        if (clr) begin
            had_valid <= 1'b0;
            for (int f = 0; f < BLOCK; f++) had_x[f] <= '0;
        end else begin
            had_valid <= 1'b0;
            if ((st == S_RD_W) && ans_valid) begin
                had_valid <= 1'b1;
                for (int f = 0; f < BLOCK; f++) had_x[f] <= ans_vec[f];
            end
        end
    end

    always_ff @(posedge clk) begin
        if (clr) begin
            out_en  <= 1'b0;
            out_img <= '0;
            out_f0  <= '0;
            for (int f = 0; f < BLOCK; f++) out_v[f] <= '0;
        end else begin
            out_en <= 1'b0;
            if (st == S_OUT) begin
                out_en  <= 1'b1;
                out_img <= 16'(img_base) + 16'(img_q);
                out_f0  <= f_base;
                for (int f = 0; f < BLOCK; f++) begin
                    // THE RECTIFIER: keep the rotated value where the pre-activation was positive, drop it otherwise.
                    out_v[f] <= mk_q[f][img_q[3:0]] ? y_q[f] : '0;
                end
            end
        end
    end

    always_ff @(posedge clk) begin
        if (clr) begin
            st    <= S_IDLE;
            img_q <= '0;
            g_q   <= '0;
            k_q   <= '0;
            grp_q <= '0;
            ans_rd_en  <= 1'b0;
            ans_rd_img <= '0;
        end else begin
            ans_rd_en <= 1'b0;
            case (st)
                S_IDLE: begin
                    if (start) begin
                        img_q <= '0;
                        g_q   <= '0;
                        grp_q <= '0;
                        k_q   <= '0;
                        st    <= S_RD;
                    end
                end
                S_RD: begin
                    ans_rd_en  <= 1'b1;
                    ans_rd_img <= img_q[3:0];
                    st <= S_RD_W;
                end
                S_RD_W: if (ans_valid) begin k_q <= '0; st <= S_MK; end
                // SEVENTEEN CLOCKS: sixteen requests and one more for the last answer to come back through a registered
                // port. Leaving on the sixteenth request drops the sixteenth answer (fault 191, second half).
                S_MK: begin
                    // `5'd16`, not `4'd16`: four bits cannot hold sixteen, and the literal silently becomes nought,
                    // which ends the phase on its first clock (docs/rtl-plan.md, fault 192).
                    if (k_q == 5'd16) st <= S_OUT;
                    else k_q <= k_q + 5'd1;
                end
                S_OUT: begin
                    grp_q <= grp_q + 32'd1;
                    st    <= S_NEXT;
                end
                S_NEXT: begin
                    // THE BLOCK IS SIXTEEN IMAGES; a feature group is a call, not a loop (the block holds one group).
                    if (img_q + 16'd1 >= 16'd16) st <= S_DONE;
                    else begin img_q <= img_q + 16'd1; g_q <= '0; st <= S_RD; end
                end
                S_DONE: st <= S_IDLE;
                default: st <= S_IDLE;
            endcase
        end
    end

endmodule
