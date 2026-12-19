// out_path.sv
//
// The way an accumulator leaves the engine: bias add, saturation, activation, and the LANES-wide answer.
//
// For LANES <= 4 the original parallel datapath is used (one adder/saturator/relu per lane, two clocks latency).
// For LANES > 4 FOUR shared adder/saturator/relu paths run over LANES/4 clocks, filling the LANES-wide output
// register and sending one group of four lane values on the group stream. This keeps the read-out arithmetic
// narrow while making the read-out four times faster than the old one-lane-per-clock path.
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
    input  logic signed [ACC_W-1:0] bias_grp[4],
    input  logic signed [ACC_W-1:0] acc[LANES],
    output logic                    o_valid,
    output logic [AW-1:0]           o_addr,
    output logic signed [ACC_W-1:0] o_data[LANES],
    // Group lane stream for the wide collector and stream. Valid for one clock per group of four lanes.
    output logic                    ser_valid,
    output logic [7:0]              ser_idx,
    output logic signed [ACC_W-1:0] ser_data[4]
);

    localparam int unsigned W  = 4;
    localparam int unsigned NG = (LANES > W) ? (LANES / W) : 1;
    localparam int unsigned IW = (NG > 1) ? $clog2(NG) : 1;

    function automatic logic signed [ACC_W-1:0] do_lane(
        input logic signed [ACC_W-1:0] a,
        input logic signed [ACC_W-1:0] b,
        input logic                    relu_en
    );
        logic signed [ACC_W:0] sum;
        logic signed [ACC_W-1:0] sat;
        logic                    neg, ovf;
        sum = {a[ACC_W-1], a} + {b[ACC_W-1], b};
        // A 49-bit sum holds every 48-bit add exactly. Overflow is the top two bits disagreeing.
        ovf = sum[ACC_W] ^ sum[ACC_W-1];
        if (ovf) sat = {sum[ACC_W], {(ACC_W-1){~sum[ACC_W]}}};
        else     sat = sum[ACC_W-1:0];
        neg = relu_en && sat[ACC_W-1];
        do_lane = sat & {ACC_W{~neg}};
    endfunction

    // Parallel combinational results (LANES <= 4 only).
    logic signed [ACC_W-1:0] act_par[LANES];
    always_comb begin
        for (int k = 0; k < LANES; k++) act_par[k] = do_lane(acc[k], bias[k], relu_en);
    end

    // Wide path: select a group of four lanes, register it, then compute four results in parallel.
    logic                    busy_q;
    logic [IW-1:0]           idx_q;
    logic                    sel_v_q;
    logic [IW-1:0]           sel_grp_q;
    logic signed [ACC_W-1:0] sel_acc_q[4], sel_bias_q[4];
    logic signed [ACC_W-1:0] act_ser[4];
    always_comb begin
        for (int k = 0; k < W; k++) act_ser[k] = do_lane(sel_acc_q[k], sel_bias_q[k], relu_en);
    end
    logic [LANES*ACC_W-1:0]  acc_pack;
    logic [W*ACC_W-1:0]      acc_group;
    logic [IW-1:0]           pick_grp;
    assign pick_grp = busy_q ? idx_q : '0;
    always_comb begin
        for (int k = 0; k < LANES; k++) acc_pack[k*ACC_W +: ACC_W] = acc[k];
        acc_group = acc_pack[int'(pick_grp) * (W*ACC_W) +: W*ACC_W];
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
            sel_grp_q <= '0;
            for (int k = 0; k < W; k++) begin
                sel_acc_q[k] <= '0;
                sel_bias_q[k] <= '0;
            end
            o_valid <= 1'b0;
            o_addr  <= '0;
            for (int k = 0; k < LANES; k++) begin
                o_data[k] <= '0;
                d1[k] <= '0;
                b1[k] <= '0;
                act_p1[k] <= '0;
            end
        end else begin
            o_valid <= 1'b0;
            if (LANES <= W) begin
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
                // STAGE A: choose four lanes and register them. STAGE B: four add/saturate/relu paths write
                // one group of four. Shifting the output by four places puts the groups in lane order.
                // WRITE THE FOUR LANES OF THE CURRENT GROUP DIRECTLY. The old form shifted all 60 lane
                // words on every group, so one flop drove 2,057 clock-enable pins and measured 11.28 ns of
                // route in build_l64aux3. Each group now has its own local write enable (48 bits x 4 = 192
                // pins), and the source register sel_v_q drives only the 16 group decoders.
                for (int g = 0; g < NG; g++) begin
                    if (sel_v_q && (int'(sel_grp_q) == g)) begin
                        for (int k = 0; k < W; k++) o_data[g*W + k] <= act_ser[k];
                    end
                end
                if (sel_v_q && (int'(sel_grp_q) == int'(NG - 1))) o_valid <= 1'b1;
                sel_v_q <= 1'b0;
                if (!busy_q) begin
                    if (req) begin
                        o_addr <= req_addr;
                        for (int k = 0; k < W; k++) begin
                            sel_acc_q[k]  <= signed'(acc_group[k*ACC_W +: ACC_W]);
                            sel_bias_q[k] <= bias_grp[k];
                        end
                        sel_grp_q <= '0;
                        sel_v_q   <= 1'b1;
                        busy_q    <= 1'b1;
                        idx_q     <= (NG > 1) ? IW'(1) : '0;
                    end
                end else begin
                    for (int k = 0; k < W; k++) begin
                        sel_acc_q[k]  <= signed'(acc_group[k*ACC_W +: ACC_W]);
                        sel_bias_q[k] <= bias_grp[k];
                    end
                    sel_grp_q <= idx_q;
                    sel_v_q   <= 1'b1;
                    if (int'(idx_q) == int'(NG - 1)) begin
                        busy_q <= 1'b0;
                        idx_q  <= '0;
                    end else begin
                        idx_q <= idx_q + IW'(1);
                    end
                end
            end
        end
    end

    // THE GROUP STREAM LEAVES DIRECTLY FROM THE SELECT REGISTERS. The old version registered the group
    // again in ser_data_q, which cost 192 flip-flops at 64 lanes. The collector and the FIFO sample these
    // values on the same clock that o_data takes them, so the extra register bought nothing.
    always_comb begin
        if (LANES <= W) begin
            ser_valid = 1'b0;
            ser_idx   = 8'd0;
            for (int k = 0; k < W; k++) ser_data[k] = '0;
        end else begin
            ser_valid = sel_v_q;
            ser_idx   = 8'(int'(sel_grp_q) * W);
            for (int k = 0; k < W; k++) ser_data[k] = act_ser[k];
        end
    end

endmodule
