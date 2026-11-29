// tb_sum_path_cr.sv   EXPERIMENT ONLY. The registered pair must give the same block sum as the shipping pair,
// one clock cycle later, on every block of a long random run.
`timescale 1ns/1ps

module tb_sum_path_cr;
    import fpg4_pkg::*;

    logic     clk = 1'b0;
    payload_t a[BLOCK], b[BLOCK];
    s_t       ref_sum, reg_sum;
    int       checks = 0, fails = 0;

    always #5 clk = ~clk;
    sum_path_a  u_ref (.a(a), .b(b), .sum(ref_sum));
    sum_path_cr u_cut (.clk(clk), .en(1'b1), .a(a), .b(b), .sum(reg_sum));

    // The driver changes the inputs on the falling edge, the monitor reads one nanosecond after the rising
    // edge, and it compares against the reference that the same inputs produced in the PREVIOUS cycle.
    s_t ref_prev;
    initial begin
        foreach (a[i]) begin
            a[i] = '0;
            b[i] = '0;
        end
        repeat (2) @(negedge clk);
        ref_prev = ref_sum;
        for (int t = 0; t < 30000; t++) begin
            // corners first, then random blocks
            case (t)
                0:       begin foreach (a[i]) begin a[i] = 4'h7; b[i] = 4'h7; end end
                1:       begin foreach (a[i]) begin a[i] = 4'hF; b[i] = 4'h7; end end
                2:       begin foreach (a[i]) begin a[i] = 4'hF; b[i] = 4'hF; end end
                3:       begin foreach (a[i]) begin a[i] = 4'h0; b[i] = 4'h8; end end
                default: begin foreach (a[i]) begin a[i] = payload_t'($urandom); b[i] = payload_t'($urandom); end end
            endcase
            ref_prev = ref_sum;            // the combinational answer for THIS block
            @(negedge clk);
            checks++;
            if (reg_sum !== ref_prev) begin
                fails++;
                if (fails <= 10) $display("FAIL block %0d: got %0d want %0d", t, reg_sum, ref_prev);
            end
        end
        if (fails == 0) $display("SUM_PATH_CR PASS: %0d checks, 0 failures", checks);
        else            $display("SUM_PATH_CR FAIL: %0d checks, %0d failures", checks, fails);
        $finish;
    end
endmodule
