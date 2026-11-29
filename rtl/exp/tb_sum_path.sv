// tb_sum_path.sv   EXPERIMENT ONLY. The shipping pair is the reference. The carry trick pair must match it on
// every block. The shipping pair is itself gated bit for bit against python/intmodel.py, so this bench does
// not need a reference model of its own.
`timescale 1ns/1ps

module tb_sum_path;
    import fpg4_pkg::*;

    payload_t a[BLOCK], b[BLOCK];
    s_t       ref_sum, cut_sum;
    int       checks = 0, fails = 0;

    sum_path_a u_ref (.a(a), .b(b), .sum(ref_sum));
    sum_path_c u_cut (.a(a), .b(b), .sum(cut_sum));

    task automatic drive(input payload_t av, input payload_t bv);
        for (int i = 0; i < BLOCK; i++) begin
            a[i] = av;
            b[i] = bv;
        end
        #1;
        checks++;
        if (cut_sum !== ref_sum) begin
            fails++;
            if (fails <= 10) $display("FAIL a=%h b=%h got %0d want %0d", av, bv, cut_sum, ref_sum);
        end
    endtask

    initial begin
        // The four corners: all zero, all largest positive, all largest negative, and a mixed pattern.
        drive(4'h0, 4'h0);                                   // every product zero
        drive(4'h7, 4'h7);                                   // all sixteen at +144, the positive rail
        drive(4'hF, 4'h7);                                   // all sixteen at -144, the negative rail
        drive(4'hF, 4'hF);                                   // negative times negative is positive
        for (int c = 0; c < 16; c++) begin                   // every code against every code
            for (int d = 0; d < 16; d++) drive(payload_t'(c), payload_t'(d));
        end
        for (int t = 0; t < 20000; t++) begin                // and 20,000 random blocks
            for (int i = 0; i < BLOCK; i++) begin
                a[i] = payload_t'($urandom);
                b[i] = payload_t'($urandom);
            end
            #1;
            checks++;
            if (cut_sum !== ref_sum) begin
                fails++;
                if (fails <= 10) $display("FAIL at block %0d got %0d want %0d", t, cut_sum, ref_sum);
            end
        end
        if (fails == 0) $display("SUM_PATH PASS: %0d checks, 0 failures", checks);
        else            $display("SUM_PATH FAIL: %0d checks, %0d failures", checks, fails);
        $finish;
    end
endmodule
