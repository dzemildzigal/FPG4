// collector_row64.sv
//
// Wide 64-lane collector row. Four collector_pipe64 instances run in parallel, one for each
// 16-value block of the 64-lane row, and one 512-bit row vector leaves every clock.
// The vector carries four 73-bit block records in lanes 0..291:
//   record b at bit b*73: payload codes [63:0], scale [71:64], clip [72].
// Bits 292..511 are zero. The 512-bit width is the internal vector stream width.
`timescale 1ns/1ps

module collector_row64
  import fpg4_pkg::*;
#(
    parameter scale_fmt_e        FMT   = SCALE_UE6M2,
    parameter int unsigned       LANES = 64,
    parameter int unsigned       BLOCK = 16,
    parameter int unsigned       VEC_W = 512
)(
    input  logic                    clk,
    input  logic                    clr,
    input  logic                    in_valid,
    input  logic signed [ACC_W:0]   in_sum[LANES],
    input  logic                    in_relu,
    input  logic signed [8:0]       p_exp,
    input  logic                    up,
    input  logic [1:0]              rq_mode,
    input  logic [ACC_W-1:0]        rq_mask,
    output logic                    out_valid,
    output logic [VEC_W-1:0]        out_vec,
    output logic [31:0]             overflow
);

    localparam int unsigned NBLK = LANES / BLOCK;
    localparam int unsigned RECW = BLOCK * 4 + 8 + 1;

    logic [NBLK-1:0]    lane_valid;
    logic [1:0]         lane_block[NBLK];
    payload_t           lane_p[NBLK][BLOCK];
    scale_t             lane_scale[NBLK];
    logic               lane_clip[NBLK];
    logic [31:0]        lane_ovf[NBLK];

    generate
        for (genvar g = 0; g < NBLK; g++) begin : g_blk
            logic signed [ACC_W:0]   blk_sum[BLOCK];
            logic signed [ACC_W-1:0] ext_v_z[BLOCK];
            logic                    ext_vs_z[BLOCK];
            logic                    ext_out_valid;
            payload_t                ext_out_p[BLOCK];
            scale_t                  ext_out_scale;
            logic                    ext_out_clip;

            always_comb begin
                for (int i = 0; i < BLOCK; i++) begin
                    blk_sum[i] = in_sum[g*BLOCK + i];
                    ext_v_z[i] = '0;
                    ext_vs_z[i] = 1'b0;
                end
            end

            collector_pipe64 #(.FMT(FMT), .LANES(LANES), .BLOCK(BLOCK), .HAS_EXT(1'b0)) u_col (
                .clk(clk), .clr(clr),
                .in_valid(in_valid), .in_block(2'(g)), .in_sum(blk_sum), .in_relu(in_relu),
                .p_exp(p_exp), .up(up), .rq_mode(rq_mode), .rq_mask(rq_mask),
                .out_valid(lane_valid[g]), .out_block(lane_block[g]),
                .out_p(lane_p[g]), .out_scale(lane_scale[g]),
                .out_clip(lane_clip[g]), .overflow(lane_ovf[g]),
                .ext_start(1'b0), .ext_p_exp(9'sd0), .ext_up(1'b0),
                .ext_v(ext_v_z), .ext_vs(ext_vs_z), .ext_amax('0),
                .ext_out_valid(ext_out_valid), .ext_out_p(ext_out_p),
                .ext_out_scale(ext_out_scale), .ext_out_clip(ext_out_clip));
        end
    endgenerate

    assign out_valid = lane_valid[0];

    always_comb begin
        out_vec = '0;
        for (int g = 0; g < NBLK; g++) begin
            for (int i = 0; i < BLOCK; i++)
                out_vec[g*RECW + i*4 +: 4] = 4'(lane_p[g][i]);
            out_vec[g*RECW + BLOCK*4 +: 8] = 8'(lane_scale[g]);
            out_vec[g*RECW + BLOCK*4 + 8] = lane_clip[g];
        end
        overflow = 32'd0;
        for (int g = 0; g < NBLK; g++) overflow = overflow + lane_ovf[g];
    end

endmodule
