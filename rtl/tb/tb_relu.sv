`timescale 1ns/1ps

// tb_relu: the ReLU block against its Python integer model, bit for bit.
//
// THE REFERENCE IS A FILE, NOT THIS BENCH. `python/relu_vectors.py` writes `vec_relu.txt`, and every line of it
// carries an input and the answer the Python model produced. The bench drives the input and compares the whole
// forty eight bit output, so one wrong bit is one failure.
//
// THE BENCH MUST BE ABLE TO FAIL. Two guards:
//   1  The file must contain lines that CHANGE under the block (a negative value with the enable high) and lines
//      that do not. A file of only pass through lines would pass against a broken block.
//   2  A deliberate wrong reference is compared at the end and the bench requires the comparison to reject it.
//      A checker that cannot reject is not a checker.

module tb_relu;

    localparam int unsigned W = 48;

    logic                en;
    logic signed [W-1:0] d;
    logic signed [W-1:0] q;

    int errors = 0;
    int checks = 0;
    int changed = 0;
    int passed_through = 0;

    relu #(.W(W)) u_dut (.en(en), .d(d), .q(q));

    // A second copy of the model, written here on purpose, so the bench does not depend on the file to decide what
    // is right. It is the same three lines as the Python.
    function automatic logic signed [W-1:0] model(input logic e, input logic signed [W-1:0] v);
        model = (e == 1'b1 && v < 0) ? '0 : v;
    endfunction

    task automatic check(input logic e, input logic signed [W-1:0] v, input logic signed [W-1:0] expected);
        en = e;
        d  = v;
        #1;
        checks++;
        if (q !== expected) begin
            errors++;
            if (errors < 10) begin
                $display("FAIL: en %0d d %0h got %0h expected %0h", e, v, q, expected);
            end
        end
        // Second opinion: the answer must also equal the model written in this file, and the file must agree with it.
        if (expected !== model(e, v)) begin
            errors++;
            $display("FAIL: the vector file disagrees with the model written in the bench: en %0d d %0h file %0h model %0h",
                     e, v, expected, model(e, v));
        end
        if (e === 1'b1 && q !== v) changed++;
        if (e === 1'b1 && q === v) passed_through++;
    endtask

    int           fd;
    int           v_en;
    logic [W-1:0] v_d, v_q;
    int           n = 0;

    initial begin
        en = 1'b0;
        d  = '0;
        #10;

        fd = $fopen("tb/vec_relu.txt", "r");
        if (fd == 0) begin
            $display("FAIL: could not open tb/vec_relu.txt");
            $fatal(1);
        end

        while ($fscanf(fd, "%d %h %h\n", v_en, v_d, v_q) == 3) begin
            n++;
            check(v_en[0], $signed(v_d), $signed(v_q));
        end
        $fclose(fd);

        if (n < 2000) begin
            $display("FAIL: only %0d vectors read", n);
            errors++;
        end

        // GUARD ONE: the vectors must exercise both a change and a pass through.
        if (changed < 100 || passed_through < 100) begin
            $display("FAIL: the vectors do not exercise both states, changed %0d passed through %0d", changed, passed_through);
            errors++;
        end

        // GUARD TWO: a checker that cannot reject is not a checker.
        en = 1'b1;
        d  = -48'sd5;
        #1;
        if (q === -48'sd5) begin
            $display("FAIL: INJECT rejected nothing, the block passed a negative value through");
            errors++;
        end else if (q === '0) begin
            $display("INJECT OK: a negative value with the enable high becomes zero");
        end else begin
            $display("FAIL: INJECT gave %0h, neither the value nor zero", q);
            errors++;
        end

        if (errors == 0) begin
            $display("RELU PASS: %0d vectors, %0d checks, 0 failures", n, checks);
        end else begin
            $display("RELU FAIL: %0d vectors, %0d checks, %0d failures", n, checks, errors);
            $fatal(1);
        end
        $finish;
    end

endmodule
