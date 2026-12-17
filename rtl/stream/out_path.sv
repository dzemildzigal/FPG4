// out_path.sv
//
// The way an accumulator leaves the engine: bias add, saturation, activation, and the LANES-wide answer.
//
// For LANES <= 4 the original parallel datapath is used (one adder/saturator/relu per lane, two clocks latency).
// For LANES > 4 ONE shared adder/saturator/relu runs for LANES clocks, filling the LANES-wide output register from
// the held accumulator/bias read data. The interface is identical; the read-out arithmetic stays single as
// docs/rtl-plan.md 5.191.3 requires, instead of duplicating a 48-bit datapath for every lane.
`timescale 1ns/1ps

module out_path
  import fpg4_pkg::*;
#(
    parameter int unsigned AW    = 8,
    parameter int unsigned LANES = 4
)(
    input  logic                    clk,
    input  logic                    clr,
    input  logic                    relu_en,
    input  logic                    req,
    input  logic [AW-1:0]           req_addr,
    input  logic signed [ACC_W-1:0] bias[LANES],
    input  logic signed [ACC_W-1:0] bias_ser,
    input  logic signed [ACC_W-1:0] acc[LANES],
    output logic                    o_valid,
    output logic [AW-1:0]           o_addr,
    output logic signed [ACC_W-1:0] o_data[LANES],
    // Serial lane stream for the wide collector. Valid for one clock per lane, registered with the lane value.
    output logic                    ser_valid,
    output logic [7:0]              ser_idx,
    output logic signed [ACC_W-1:0] ser_data
);

    localparam int unsigned IW = (LANES > 2) ? $clog2(LANES) : 1;

    function automatic logic signed [ACC_W-1:0] do_lane(
        input logic signed [ACC_W-1:0] a,
        input logic signed [ACC_W-1:0] b,
        input logic                    relu_en
    );
        logic signed [ACC_W:0] sum;
        logic signed [ACC_W-1:0] sat;
        logic                    neg;
        sum = {a[ACC_W-1], a} + {b[ACC_W-1], b};
        if (sum > $signed({1'b0, {ACC_W{1'b1}}}))       sat = {1'b0, {ACC_W-1{1'b1}}};
        else if (sum < $signed({1'b1, {ACC_W{1'b0}}}))  sat = {1'b1, {ACC_W-1{1'b0}}};
        else                                               sat = sum[ACC_W-1:0];
        neg = relu_en && sat[ACC_W-1];
        do_lane = sat & {ACC_W{~neg}};
    endfunction

    // Parallel combinational results (LANES <= 4 only).
    logic signed [ACC_W-1:0] act_par[LANES];
    always_comb begin
        for (int k = 0; k < LANES; k++) act_par[k] = do_lane(acc[k], bias[k], relu_en);
    end

    // Serial datapath selection. The lane mux is separated from the add/relu path by one register so a
    // 64-lane mux and the 48-bit saturating add do not share a clock.
    logic                    busy_q;
    logic [IW-1:0]           idx_q;
    logic                    sel_v_q;
    logic [IW-1:0]           sel_idx_q;
    logic signed [ACC_W-1:0] sel_acc_q, sel_bias_q;
    logic                    ser_v_q;
    logic [7:0]              ser_idx_q;
    logic signed [ACC_W-1:0] ser_data_q;
    logic signed [ACC_W-1:0] act_ser;
    always_comb begin
        act_ser = do_lane(sel_acc_q, sel_bias_q, relu_en);
    end

    // Parallel pipeline registers.
    logic                    v1;
    logic [AW-1:0]           a1;
    logic signed [ACC_W-1:0] d1[LANES];
    logic signed [ACC_W-1:0] b1[LANES];
    logic signed [ACC_W-1:0] act_p1[LANES];

    // ONE always_ff BLOCK PER OUTPUT SIGNAL GROUP (parse check and hardware agree on single drivers).
    always_ff @(posedge clk) begin
        if (clr) begin
            v1     <= 1'b0;
            a1     <= '0;
            busy_q <= 1'b0;
            idx_q  <= '0;
            sel_v_q <= 1'b0;
            sel_idx_q <= '0;
            sel_acc_q <= '0;
            sel_bias_q <= '0;
            ser_v_q <= 1'b0;
            ser_idx_q <= '0;
            ser_data_q <= '0;
            o_valid <= 1'b0;
            o_addr  <= '0;
            for (int k = 0; k < LANES; k++) o_data[k] <= '0;
            for (int k = 0; k < LANES; k++) begin
                d1[k] <= '0;
                b1[k] <= '0;
                act_p1[k] <= '0;
            end
        end else begin
            o_valid <= 1'b0;
            ser_v_q <= 1'b0;
            if (LANES <= 4) begin
                v1 <= req;
                a1 <= req_addr;
                for (int k = 0; k < LANES; k++) begin
                    d1[k] <= acc[k];
                    b1[k] <= bias[k];
                    act_p1[k] <= act_par[k];
                end
                o_valid <= v1;
                o_addr  <= a1;
                for (int k = 0; k < LANES; k++) o_data[k] <= act_p1[k];
            end else begin
                // STAGE A: choose one lane and register it. STAGE B: add, saturate, relu and write the lane.
                if (sel_v_q) begin
                    // The lanes arrive in order 0..LANES-1. Shifting them down places
                    // lane k at index k when the last lane lands; no 64-way write
                    // decoder or per-lane write mux is needed.
                    for (int k = 0; k < LANES-1; k++) o_data[k] <= o_data[k+1];
                    o_data[LANES-1] <= act_ser;
                    ser_v_q     <= 1'b1;
                    ser_idx_q   <= 8'(sel_idx_q);
                    ser_data_q  <= act_ser;
                    if (int'(sel_idx_q) == int'(LANES - 1)) o_valid <= 1'b1;
                end
                sel_v_q <= 1'b0;
                if (!busy_q) begin
                    if (req) begin
                        o_addr      <= req_addr;
                        sel_acc_q   <= acc[0];
                        sel_bias_q  <= bias_ser;
                        sel_idx_q   <= '0;
                        sel_v_q     <= 1'b1;
                        busy_q      <= 1'b1;
                        idx_q       <= IW'(1);
                    end
                end else begin
                    sel_acc_q  <= acc[int'(idx_q)];
                    sel_bias_q <= bias_ser;
                    sel_idx_q  <= idx_q;
                    sel_v_q    <= 1'b1;
                    if (int'(idx_q) == int'(LANES - 1)) begin
                        busy_q <= 1'b0;
                        idx_q  <= '0;
                    end else begin
                        idx_q <= idx_q + IW'(1);
                    end
                end
            end
        end
    end

    assign ser_valid = ser_v_q;
    assign ser_idx   = ser_idx_q;
    assign ser_data  = ser_data_q;

endmodule
