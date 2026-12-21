`timescale 1ns/1ps

// amax16p.sv
//
// One building block: the largest magnitude of a block, taken UNITS values at a time AS THEY ARRIVE.
//
// WHAT CHANGED FROM THE PREVIOUS VERSION AND WHY. The previous version took all BLOCK values on one clock and selected
// them with a `step` counter and a multiplexer. That multiplexer and the magnitude unit and the comparator and the
// clock enable all sat in one clock, and it was the worst path in the whole design at build 63: 9.672 ns over 17 levels,
// slack 0.058 ns.
//
// The caller never needed the block on one clock. The collector receives FOUR values per clock and holds the block for
// a whole encode afterwards. So the values are here as they arrive, each group of UNITS on its own clock, and the
// multiplexer disappears completely: unit u simply looks at v[u].
//
// THE THREE STAGES, ONE CLOCK EACH.
//
//   stage one   magnitude unit, on the group that is on the port.          `m_d`
//   stage two   comparator against the unit's running maximum.            `unit_mag`
//   stage three the unit maxima folded down to one answer, over TWO clocks. `p1`, then `mag`
//
// Stage three is two clocks on purpose. A four way fold in one clock is three comparators deep, and at build 64 that
// fold was the worst path in the block: 7.980 ns over 17 levels out of context, 0.923 ns of slack in the routed
// design. One pairwise clock takes it to a single comparator deep, and the caller has the clocks to spare because it
// waits for the read out anyway.
//
// `start` IS ONE CLOCK WITH THE FIRST GROUP OF A BLOCK. It clears the running maxima. Without it the previous block's
// maximum would still be there and every block would report the largest value of every block before it.
//
// THE CONTRACT. Assert `start` with the first group. Assert `in_valid` with every group. Assert `in_last` with the
// last group. `done` rises BLOCK/UNITS + 3 clocks after the FIRST group, and `mag` is the answer on that clock.
module amax16p
  import fpg4_pkg::*;
#(
    parameter int unsigned UNITS = 4                  // values per arriving group, one unit per value
)(
    input  logic                    clk,
    input  logic                    clr,          // 1 clears everything, one clock, synchronous
    input  logic                    start,        // 1 with the first group: clears the running maxima
    input  logic                    in_valid,     // one group of UNITS values is on v this clock
    input  logic                    in_last,      // this group is the last of the block
    input  logic signed [ACC_W-1:0] v[UNITS],     // the group
    output logic        [ACC_W-1:0] mag_now_o[UNITS], // |v| of the current group, combinational
    output logic        [ACC_W-1:0] mag,          // the largest magnitude of the block
    output logic                    done          // 1 when mag is the answer
);

    // THE FOLD HALVES THE UNITS, SO IT NEEDS HALF OF THEM. One unit is the smallest case the arithmetic allows.
    localparam int unsigned HALF = (UNITS > 1) ? (UNITS / 2) : 1;

    logic [ACC_W-1:0] unit_mag[UNITS];            // one running maximum per position in the group
    logic [ACC_W-1:0] m_now[UNITS];               // stage one: the magnitude of this group, combinational
    logic [ACC_W-1:0] m_d[UNITS];                 // stage one, registered
    logic [ACC_W-1:0] p1[HALF];                   // stage three, first clock: the pairwise maxima
    logic [ACC_W-1:0] rr[HALF];                   // stage three, second clock: the fold in progress
    logic [ACC_W-1:0] tree;                       // stage three, second clock: the answer
    logic             vd;                         // `m_d` carries a group this clock
    logic             lq;                         // the group in `m_d` was the last of its block
    logic [1:0]       fold;                       // 0 idle, 1 pairwise, 2 finish

    // ================================================================================================================
    // STAGE ONE. One magnitude unit per position in the group. There is no multiplexer, because the group arrives on
    // the port in the order the units expect.
    genvar u;
    generate
        for (u = 0; u < UNITS; u++) begin : g_unit
            mag48 u_mag (.v(v[u]), .mag(m_now[u]));
            assign mag_now_o[u] = m_now[u];
        end
    endgenerate

    // The pairwise selects use the packed LUT6_2 pair (two mux bits per LUT). This is the same
    // form the collector max tree uses.
    logic [ACC_W-1:0] p1_c[HALF];
    for (genvar k = 0; k < HALF; k++) begin : g_p1sel
        if ((2*k + 1) < UNITS) begin : g_pair
            logic gt;
            assign gt = (unit_mag[2*k + 1] > unit_mag[2*k]);
            for (genvar p = 0; p < ACC_W/2; p++) begin : g_p
                mux2_pair u_m (.sel(gt),
                    .a0(unit_mag[2*k][2*p]),     .a1(unit_mag[2*k][2*p+1]),
                    .b0(unit_mag[2*k+1][2*p]),   .b1(unit_mag[2*k+1][2*p+1]),
                    .y0(p1_c[k][2*p]),           .y1(p1_c[k][2*p+1]));
            end
        end else begin : g_one
            assign p1_c[k] = unit_mag[2*k];
        end
    end

    // ================================================================================================================
    // STAGE THREE, second clock. Fold `p1` down to one value. For four units that is one comparator. The loop is
    // unrolled by the parameter, so the depth is log2 of HALF and never more.
    generate
        if (HALF == 2) begin : g_tree_pair
            logic gt_t;
            logic [ACC_W-1:0] t_c;
            assign gt_t = (p1[1] > p1[0]);
            for (genvar p = 0; p < ACC_W/2; p++) begin : g_p
                mux2_pair u_m (.sel(gt_t),
                    .a0(p1[0][2*p]), .a1(p1[0][2*p+1]),
                    .b0(p1[1][2*p]), .b1(p1[1][2*p+1]),
                    .y0(t_c[2*p]),   .y1(t_c[2*p+1]));
            end
            assign tree = t_c;
        end else begin : g_tree_generic
            always_comb begin
                for (int k = 0; k < HALF; k++) rr[k] = p1[k];
                for (int span = HALF / 2; span >= 1; span = span / 2)
                    for (int k = 0; k < span; k++)
                        rr[k] = (rr[2*k + 1] > rr[2*k]) ? rr[2*k + 1] : rr[2*k];
                tree = rr[0];
            end
        end
    endgenerate

    // ================================================================================================================
    always_ff @(posedge clk) begin
        if (clr) begin
            vd   <= 1'b0;
            lq   <= 1'b0;
            fold <= 2'd0;
            mag  <= '0;
            done <= 1'b0;
            for (int k = 0; k < UNITS; k++) begin
                unit_mag[k] <= '0;
                m_d[k]      <= '0;
            end
            for (int k = 0; k < HALF; k++) p1[k] <= '0;
        end else begin
            done <= 1'b0;

            // STAGE ONE. The magnitude unit answers into a register, and nothing else is in this path.
            // `vd` says the register holds a group on the NEXT clock, which is when the comparator runs.
            vd <= in_valid;
            lq <= in_last;
            if (in_valid) for (int k = 0; k < UNITS; k++) m_d[k] <= m_now[k];

            if (start) begin
                // THE FIRST GROUP OF A BLOCK. The running maxima start empty, not from the last block's answer.
                // `fold` is deliberately left alone here: a start arriving during a fold must not cancel it, and
                // nothing else in this block drives `fold`, so holding is what the branch does.
                for (int k = 0; k < UNITS; k++) unit_mag[k] <= '0;
            end else if (vd) begin
                // STAGE TWO. One comparator per unit, against registers only.
                for (int k = 0; k < UNITS; k++) if (m_d[k] > unit_mag[k]) unit_mag[k] <= m_d[k];
                if (lq) fold <= 2'd1;
            end else if (fold == 2'd1) begin
                // STAGE THREE, first clock. Pairwise, so one comparator deep whatever the unit count.
                //
                // THE CONDITION COMPARES THE TWO UNIT MAXIMA AND NOT `p1[k]`. My first version wrote
                // `p1[k] <= unit_mag[2*k];` and then `if (unit_mag[2*k+1] > p1[k]) p1[k] <= unit_mag[2*k+1];`, which
                // reads the OLD `p1[k]` because a non-blocking assignment does not take effect until the end of the
                // clock. The block then answered with the second unit's maximum whenever the new first unit's maximum
                // was larger. Measured in `tb_collector`: the answer was 7fffffffffff where the block held
                // 800000000000, and the first block of every run was wrong.
                for (int k = 0; k < HALF; k++) p1[k] <= p1_c[k];
                fold <= 2'd2;
            end else if (fold == 2'd2) begin
                mag  <= tree;
                done <= 1'b1;
                fold <= 2'd0;
            end
        end
    end

endmodule
