`timescale 1ns/1ps

// exp2_neg_pipe: pipelined form of exp2_neg with the same arithmetic and the same bit-exact result.
//
// The combinational exp2_neg puts the ROM lookup, signed difference, 33 by 8 multiply, add, and
// 62-bit octave shift in one path. This block splits that path across ten clocks while keeping every
// intermediate value identical to the original expression. The multiply runs as an eight-term
// shift-add tree: term register, pair sum, quad sum, final sum.

module exp2_neg_pipe
#(
    parameter int unsigned OCTAVE_LIMIT = 32
)(
    input  logic        clk,
    input  logic        clr,
    input  logic [31:0] k,      // the count of 1/65536 of an octave, non negative
    output logic [30:0] e       // 2^(-k/65536) in Q30, zero below the limit; ten clocks after k
);

    // ------------------------------------------------------------------ stage 1: ROM and fields
    // The ROM stage has one output register and one fabric copy stage; the 33-bit subtract has
    // two stages. The total latency is ten clocks.
    logic [8:0] hi0, hi1;
    assign hi0 = {1'b0, k[15:8]};
    assign hi1 = {1'b0, k[15:8]} + 9'd1;

    logic [30:0] t0_c, t1_c;
    exp2_rom u_lo (.i(hi0), .q(t0_c));
    exp2_rom u_hi (.i(hi1), .q(t1_c));

    logic [30:0] t0_q, t1_q;
    logic [7:0]  w_q;
    logic [15:0] whole_q;
    always_ff @(posedge clk) begin
        if (clr) begin
            t0_q    <= 31'd0;
            t1_q    <= 31'd0;
            w_q     <= 8'd0;
            whole_q <= 16'd0;
        end else begin
            t0_q    <= t0_c;
            t1_q    <= t1_c;
            w_q     <= k[7:0];
            whole_q <= k[31:16];
        end
    end

    // ------------------------------------------------------------------ stage 2: fabric copy
    // The ROM outputs are registered inside the block RAM. A second register moves the rest of
    // the pipeline into the logic fabric so the subtract does not start from a block RAM pin.
    logic [30:0] t0_s, t1_s;
    logic [7:0]  w_s;
    logic [15:0] whole_s;
    always_ff @(posedge clk) begin
        if (clr) begin
            t0_s    <= 31'd0;
            t1_s    <= 31'd0;
            w_s     <= 8'd0;
            whole_s <= 16'd0;
        end else begin
            t0_s    <= t0_q;
            t1_s    <= t1_q;
            w_s     <= w_q;
            whole_s <= whole_q;
        end
    end

    // ------------------------------------------------------------------ stage 3: low half and borrow
    logic [15:0] lo_diff_c;
    logic        borrow_c;
    assign lo_diff_c = t1_s[15:0] - t0_s[15:0];
    assign borrow_c  = (t1_s[15:0] < t0_s[15:0]);

    logic [15:0] lo_q;
    logic        borrow_q;
    logic [15:0] hi_a_q, hi_b_q;
    logic [30:0] t0_2;
    logic [7:0]  w_2;
    logic [15:0] whole_2;
    always_ff @(posedge clk) begin
        if (clr) begin
            lo_q     <= 16'd0;
            borrow_q <= 1'b0;
            hi_a_q   <= 16'd0;
            hi_b_q   <= 16'd0;
            t0_2     <= 31'd0;
            w_2      <= 8'd0;
            whole_2  <= 16'd0;
        end else begin
            lo_q     <= lo_diff_c;
            borrow_q <= borrow_c;
            hi_a_q   <= {1'b0, t1_s[30:16]};
            hi_b_q   <= {1'b0, t0_s[30:16]};
            t0_2     <= t0_s;
            w_2      <= w_s;
            whole_2  <= whole_s;
        end
    end

    // ------------------------------------------------------------------ stage 4: high half and join
    logic signed [16:0] hi_diff_c;
    assign hi_diff_c = $signed({1'b0, hi_a_q}) - $signed({1'b0, hi_b_q}) - $signed({16'd0, borrow_q});

    logic signed [32:0] diff_c;
    assign diff_c = {hi_diff_c[15], hi_diff_c, lo_q};

    logic signed [32:0] diff_q;
    logic [30:0]        t0_3;
    logic [7:0]         w_3;
    logic [15:0]        whole_3;
    always_ff @(posedge clk) begin
        if (clr) begin
            diff_q  <= 33'sd0;
            t0_3    <= 31'd0;
            w_3     <= 8'd0;
            whole_3 <= 16'd0;
        end else begin
            diff_q  <= diff_c;
            t0_3    <= t0_2;
            w_3     <= w_2;
            whole_3 <= whole_2;
        end
    end

    // ------------------------------------------------------------------ stage 5: shifted terms
    // The 33 by 8 multiply runs as an eight-term shift-add tree: term registers, pair sums,
    // quad sums, final sum. Each stage has one short 42-bit add path instead of one long carry chain.
    logic signed [41:0] d42;
    logic signed [41:0] term_c [0:7];
    always_comb begin
        d42 = {{9{diff_q[32]}}, diff_q};
        for (int k = 0; k < 8; k++)
            term_c[k] = w_3[k] ? (d42 <<< k) : 42'sd0;
    end

    logic signed [41:0] term_q [0:7];
    logic [30:0]        t0_4;
    logic [15:0]        whole_4;
    always_ff @(posedge clk) begin
        if (clr) begin
            for (int k = 0; k < 8; k++) term_q[k] <= 42'sd0;
            t0_4    <= 31'd0;
            whole_4 <= 16'd0;
        end else begin
            for (int k = 0; k < 8; k++) term_q[k] <= term_c[k];
            t0_4    <= t0_3;
            whole_4 <= whole_3;
        end
    end

    // ------------------------------------------------------------------ stage 6: pair sums
    logic signed [42:0] pair_c [0:3];
    logic signed [42:0] pair_q [0:3];
    always_comb begin
        for (int k = 0; k < 4; k++)
            pair_c[k] = {term_q[2*k][41], term_q[2*k]} +
                        {term_q[2*k+1][41], term_q[2*k+1]};
    end

    logic [30:0] t0_5;
    logic [15:0] whole_5;
    always_ff @(posedge clk) begin
        if (clr) begin
            for (int k = 0; k < 4; k++) pair_q[k] <= 43'sd0;
            t0_5    <= 31'd0;
            whole_5 <= 16'd0;
        end else begin
            for (int k = 0; k < 4; k++) pair_q[k] <= pair_c[k];
            t0_5    <= t0_4;
            whole_5 <= whole_4;
        end
    end

    // ------------------------------------------------------------------ stage 7: quad sums
    logic signed [42:0] quad_c [0:1];
    logic signed [42:0] quad_q [0:1];
    always_comb begin
        quad_c[0] = pair_q[0] + pair_q[1];
        quad_c[1] = pair_q[2] + pair_q[3];
    end

    logic [30:0] t0_6;
    logic [15:0] whole_6;
    always_ff @(posedge clk) begin
        if (clr) begin
            quad_q[0] <= 43'sd0;
            quad_q[1] <= 43'sd0;
            t0_6    <= 31'd0;
            whole_6 <= 16'd0;
        end else begin
            quad_q[0] <= quad_c[0];
            quad_q[1] <= quad_c[1];
            t0_6    <= t0_5;
            whole_6 <= whole_5;
        end
    end

    // ------------------------------------------------------------------ stage 8: final sum
    logic signed [42:0] prod_sum;
    assign prod_sum = quad_q[0] + quad_q[1];

    logic signed [41:0] prod_q;
    logic [30:0]        t0_7;
    logic [15:0]        whole_7;
    always_ff @(posedge clk) begin
        if (clr) begin
            prod_q  <= 42'sd0;
            t0_7    <= 31'd0;
            whole_7 <= 16'd0;
        end else begin
            prod_q  <= prod_sum[41:0];
            t0_7    <= t0_6;
            whole_7 <= whole_6;
        end
    end

    // ------------------------------------------------------------------ stage 9: interpolation add
    logic signed [32:0] interp_s;
    assign interp_s = prod_q >>> 8;

    logic [30:0] interp_q;
    logic [15:0] whole_8;
    always_ff @(posedge clk) begin
        if (clr) begin
            interp_q <= 31'd0;
            whole_8  <= 16'd0;
        end else begin
            interp_q <= t0_7 + interp_s[30:0];
            whole_8  <= whole_7;
        end
    end

    // ------------------------------------------------------------------ stage 10: octave shift and limit
    logic [61:0] shifted_c;
    always_comb begin
        shifted_c = {31'd0, interp_q} >> whole_8[5:0];
    end

    always_ff @(posedge clk) begin
        if (clr) e <= 31'd0;
        else if (whole_8 > OCTAVE_LIMIT[15:0]) e <= 31'd0;
        else e <= shifted_c[30:0];
    end

endmodule
