`timescale 1ns/1ps

// amax16p.sv
//
// One building block: the largest magnitude of a block of sixteen values, taken several at a time.
//
// WHY THIS BLOCK EXISTS AT ALL, WHEN `amax16` ALREADY DOES THE SAME JOB. `amax16` takes ONE value per clock and needs
// sixteen clocks. It was written that way because the first caller offered one value per clock. The collector does not
// offer one value per clock: it holds all sixteen at once in `q[0..15]`, so the walk was never needed. Measured on
// silicon at build 60, the whole encoder took about fifty three clocks per block and the read out offers one block
// every twenty eight clocks, so the collector refused half of its groups.
//
// `max` OF SIXTEEN NUMBERS HAS NO DEPENDENCY CHAIN. Every value can be compared at the same time. The only reason to
// walk is to reuse one comparator, and a comparator is not what this design runs short of.
//
// `UNITS` IS THE ONLY CHOICE, AND IT TRADES CLOCKS AGAINST COMPARATORS.
//
//   UNITS = 1   sixteen clocks of comparing, one magnitude unit. The old shape, for comparison.
//   UNITS = 4   four clocks of comparing, four magnitude units.
//   UNITS = 16  one clock of comparing, sixteen magnitude units.
//
// Each unit keeps its OWN running maximum, so a clock costs one forty eight bit comparator per unit and no tree.
//
// THE CONTRACT. `start` IS ONE CLOCK PULSE, with all sixteen values valid on that clock. `done` rises BLOCK/UNITS + 1
// clocks later, which is the comparing clocks plus one to fold the unit maxima together, and `mag` is the answer on
// that clock. Held high, `start` holds the block in its clear and no answer
// ever comes, which is deliberate: a block that keeps clearing cannot report a maximum that belongs to no block.
module amax16p
  import fpg4_pkg::*;
#(
    parameter int unsigned UNITS = 4                  // magnitude units, BLOCK/UNITS comparing clocks
)(
    input  logic                    clk,
    input  logic                    clr,          // 1 clears everything, one clock, synchronous
    input  logic                    start,        // 1 while the sixteen values in v are valid
    input  logic signed [ACC_W-1:0] v[BLOCK],     // the block
    output logic        [ACC_W-1:0] mag,          // the largest magnitude of the block
    output logic                    done          // 1 when mag is the answer
);

    localparam int unsigned STEPS = BLOCK / UNITS;

    logic [4:0] step;                             // which group of UNITS values is being compared
    logic       run;                              // a walk is in progress

    logic [ACC_W-1:0] unit_mag[UNITS];            // one running maximum per unit
    logic [ACC_W-1:0] m_now[UNITS];               // the magnitude of this unit's value on this clock
    logic [ACC_W-1:0] tree;                       // the largest of the unit maxima
    logic             fold;                       // one clock: turn the unit maxima into the answer

    // EACH UNIT TAKES A FIXED POSITION OF EACH GROUP: unit u looks at value step * UNITS + u, and `step` never leaves
    // the range 0 to BLOCK/UNITS-1.
    //
    // THE MUX IS WRITTEN AS A LOOP OVER THE LEGAL STEPS AND NOT AS AN INDEX EXPRESSION. `v[step * UNITS + u]` looks the
    // same and is not: synthesis cannot prove that `step * UNITS + u` stays under BLOCK, so it builds a SIXTEEN to one
    // multiplexer for every unit instead of a four to one. Measured out of context: 2,027 LUT6 and a worst path of
    // 16.719 ns over 40 levels from `val_reg[0][1]` to `u_max/mag_reg[0]`. A loop with constant indices gives the mux
    // the size the arithmetic asks for.
    genvar u;
    generate
        for (u = 0; u < UNITS; u++) begin : g_unit
            logic signed [ACC_W-1:0] pick;
            always_comb begin
                pick = '0;
                for (int st_i = 0; st_i < STEPS; st_i++)
                    if (step == 5'(st_i)) pick = v[st_i * UNITS + u];
            end
            mag48 u_mag (.v(pick), .mag(m_now[u]));
        end
    endgenerate

    // THE TREE OVER THE UNITS RUNS IN ITS OWN CLOCK. Folding it into the last comparing clock put the mux, the magnitude
    // unit, the comparator and a four level tree in one path. One clock later it is a tree over registers and nothing
    // else. It costs one clock per block, which this block has to spare.
    always_comb begin
        tree = unit_mag[0];
        for (int k = 1; k < UNITS; k++) if (unit_mag[k] > tree) tree = unit_mag[k];
    end

    always_ff @(posedge clk) begin
        if (clr) begin
            step <= '0;
            run  <= 1'b0;
            fold <= 1'b0;
            mag  <= '0;
            done <= 1'b0;
        end else begin
            done <= 1'b0;
            if (start) begin
                for (int k = 0; k < UNITS; k++) unit_mag[k] <= '0;
                step <= '0;
                run  <= 1'b1;
                fold <= 1'b0;
            end else if (run) begin
                for (int k = 0; k < UNITS; k++) if (m_now[k] > unit_mag[k]) unit_mag[k] <= m_now[k];
                if (step == 5'(STEPS - 1)) begin
                    run  <= 1'b0;
                    fold <= 1'b1;
                end else begin
                    step <= step + 5'd1;
                end
            end else if (fold) begin
                fold <= 1'b0;
                mag  <= tree;
                done <= 1'b1;
            end
        end
    end

endmodule
