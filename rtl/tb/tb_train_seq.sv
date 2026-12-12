`timescale 1ns/1ps

// tb_train_seq: the six walks of one step, in order, each with its own descriptor.
//
// DIRECTED, AND THAT IS ENOUGH HERE, because the module holds no arithmetic. What can be wrong is the ORDER and the
// ROUTING, and both are checked value by value: six descriptors carry a recognisable number each, the two walks are
// stubs that record what they were started with, and the bench compares the recorded sequence against the sequence
// `train_step` uses - layer nought's weight, its bias, layer one's weight, its bias, layer two's weight, its bias.
//
// THE STUBS OWN THEIR `done`. The bench never drives a port the module drives; a stub asserts `done` a few clocks after
// its own `start`, records the descriptor it saw, and stops.

module tb_train_seq
  import fpg4_pkg::*;
  ();

    localparam int NL = 3;
    localparam int PW = 7;
    localparam int AW = 48;

    logic clk = 1'b0;
    always #5 clk = ~clk;
    logic clr = 1'b1;

    logic [31:0]          nblk_w[NL], nblk_b[NL];
    logic [PW-1:0]        P_w[NL], pg_w[NL], P_b[NL], pg_b[NL];
    logic signed [AW-1:0] ct_w[NL], at_w[NL], ct_b[NL], at_b[NL];

    logic         start = 1'b0, w_start, b_start, w_done, b_done, busy, done;
    logic [31:0]  nblk_o;
    logic [PW-1:0] P_o, pg_o;
    logic signed [AW-1:0] ct_o, at_o;
    logic [1:0]   layer_o;
    logic         phase_o;

    train_seq #(.NLAYER(NL), .PW(PW), .AW(AW)) dut (
        .clk(clk), .clr(clr), .start(start),
        .nblk_w(nblk_w), .nblk_b(nblk_b), .P_w(P_w), .pg_w(pg_w), .P_b(P_b), .pg_b(pg_b),
        .ct_w(ct_w), .at_w(at_w), .ct_b(ct_b), .at_b(at_b),
        .w_start(w_start), .b_start(b_start), .nblk_o(nblk_o), .P_o(P_o), .pg_o(pg_o), .ct_o(ct_o), .at_o(at_o),
        .w_done(w_done), .b_done(b_done), .layer_o(layer_o), .phase_o(phase_o), .busy(busy), .done(done));

    // ---------------------------------------------------------------- the two stubs: record, wait, answer
    int           nrec = 0;
    logic [31:0]  rec_n[16];
    logic [PW-1:0] rec_P[16], rec_pg[16];
    logic signed [AW-1:0] rec_ct[16], rec_at[16];
    logic [1:0]   rec_lay[16];
    logic         rec_ph[16];

    logic w_run = 1'b0, b_run = 1'b0;
    int   w_cnt = 0, b_cnt = 0;

    always_ff @(posedge clk) begin
        w_done <= 1'b0;
        if (clr) begin
            w_run <= 1'b0;
            w_cnt <= 0;
        end else if (w_start) begin
            rec_n[nrec]   <= nblk_o;
            rec_P[nrec]   <= P_o;
            rec_pg[nrec]  <= pg_o;
            rec_ct[nrec]  <= ct_o;
            rec_at[nrec]  <= at_o;
            rec_lay[nrec] <= layer_o;
            rec_ph[nrec]  <= phase_o;
            nrec          <= nrec + 1;
            w_run         <= 1'b1;
            w_cnt         <= 0;
        end else if (w_run) begin
            w_cnt <= w_cnt + 1;
            // five clocks of work, then the answer
            if (w_cnt == 4) begin
                w_done <= 1'b1;
                w_run  <= 1'b0;
            end
        end
    end

    always_ff @(posedge clk) begin
        b_done <= 1'b0;
        if (clr) begin
            b_run <= 1'b0;
            b_cnt <= 0;
        end else if (b_start) begin
            rec_n[nrec]   <= nblk_o;
            rec_P[nrec]   <= P_o;
            rec_pg[nrec]  <= pg_o;
            rec_ct[nrec]  <= ct_o;
            rec_at[nrec]  <= at_o;
            rec_lay[nrec] <= layer_o;
            rec_ph[nrec]  <= phase_o;
            nrec          <= nrec + 1;
            b_run         <= 1'b1;
            b_cnt         <= 0;
        end else if (b_run) begin
            b_cnt <= b_cnt + 1;
            if (b_cnt == 3) begin
                b_done <= 1'b1;
                b_run  <= 1'b0;
            end
        end
    end

    int checks = 0, fails = 0;

    initial begin
        // distinct, recognisable descriptors: weight k carries 100 + layer, bias 200 + layer
        for (int i = 0; i < NL; i++) begin
            nblk_w[i] = 32'(1000 + i);  P_w[i] = PW'(10 + i);  pg_w[i] = PW'(20 + i);
            ct_w[i]   = AW'(100 + i);   at_w[i] = AW'(200 + i);
            nblk_b[i] = 32'(2000 + i);  P_b[i] = PW'(30 + i);  pg_b[i] = PW'(40 + i);
            ct_b[i]   = AW'(300 + i);   at_b[i] = AW'(400 + i);
        end

        repeat (3) @(negedge clk);
        clr = 1'b0;
        repeat (2) @(negedge clk);

        start = 1'b1;
        @(negedge clk);
        start = 1'b0;
        begin
            int c;
            c = 0;
            while (done !== 1'b1 && c < 500) begin @(negedge clk); c++; end
            $display("NOTE train_seq: %0d clocks for %0d layers", c, NL);
        end

        checks += 2;
        if (done !== 1'b1) begin fails++; $display("FAIL: the sequence never finished"); end
        if (nrec != 2 * NL) begin fails++; $display("FAIL: %0d walks were started, the step has %0d", nrec, 2 * NL); end

        // THE ORDER: weight of layer nought, its bias, weight of layer one, and so on
        for (int k = 0; k < 2 * NL; k++) begin
            int lay, isb;
            lay = k / 2;
            isb = k % 2;
            checks += 7;
            if (int'(rec_lay[k]) != lay) begin
                fails++; $display("FAIL: walk %0d belongs to layer %0d, the sequence put it in layer %0d", k, lay, int'(rec_lay[k]));
            end
            if (int'(rec_ph[k]) != isb) begin
                fails++; $display("FAIL: walk %0d is %0s, the sequence made it %0s", k, isb == 0 ? "a weight" : "a bias", rec_ph[k] == 0 ? "a weight" : "a bias");
            end
            if (rec_n[k] !== (isb == 0 ? 32'(1000 + lay) : 32'(2000 + lay))) begin
                fails++; $display("FAIL: walk %0d nblk %0d", k, rec_n[k]);
            end
            if (rec_P[k] !== (isb == 0 ? PW'(10 + lay) : PW'(30 + lay))) begin
                fails++; $display("FAIL: walk %0d P %0d", k, int'(rec_P[k]));
            end
            if (rec_pg[k] !== (isb == 0 ? PW'(20 + lay) : PW'(40 + lay))) begin
                fails++; $display("FAIL: walk %0d pg %0d", k, int'(rec_pg[k]));
            end
            if (longint'(rec_ct[k]) !== longint'(isb == 0 ? AW'(100 + lay) : AW'(300 + lay))) begin
                fails++; $display("FAIL: walk %0d ct %0d", k, longint'(rec_ct[k]));
            end
            if (longint'(rec_at[k]) !== longint'(isb == 0 ? AW'(200 + lay) : AW'(400 + lay))) begin
                fails++; $display("FAIL: walk %0d at %0d", k, longint'(rec_at[k]));
            end
        end

        if (fails == 0)
            $display(" PASS: train_seq %0d walks in order, %0d checks, 0 failures", 2 * NL, checks);
        else
            $display("FAIL: train_seq %0d checks, %0d failures", checks, fails);
        $finish;
    end

endmodule
