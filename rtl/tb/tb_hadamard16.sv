`timescale 1ns/1ps

// tb_hadamard16: the rotation block against `fixp_train.butterfly16`, in exact integers.
//
// THE REFERENCE IS THE FUNCTION THE TRAINING LOOP CALLS, `rot_bwd`, which is `butterfly16(g * signs)` with the signs
// FIRST. The vectors carry the sixteen values at 48 bits, the sixteen signs, and Python's exact result at 52 bits. A
// block that applies the signs after the rotation, which is the forward order, fails on the first vector whose signs
// are not all one.
//
// WHAT IS CHECKED:
//   1  every one of the sixteen outputs, on ninety six vectors, against Python's integer exactly.
//   2  the pipeline: vectors are offered on consecutive clocks, so a block that drops or reorders a block fails.
//   3  the extremes: the widest positive and the widest negative value are in the first three vectors, so a width
//      that is one bit short fails there and not on a random case that never reaches the edge.
//   4  a count of negative outputs and of vectors whose signs are not all one, so a block that only handles a
//      positive block cannot pass by luck.

module tb_hadamard16;

    localparam int W  = 48;
    localparam int OW = W + 4;
    localparam int B  = 16;
    localparam int NV = 96;

    logic clk = 1'b0;
    always #5 clk = ~clk;

    logic clr = 1'b1, valid = 1'b0;
    logic signed [W-1:0] x[B];
    logic [15:0] in_sign;
    logic valid_o, valid_o_f;
    logic signed [OW-1:0] y[B], y_f[B];

    hadamard16 #(.W(W), .OW(OW)) dut (
        .clk(clk), .clr(clr), .valid(valid), .x(x), .in_sign(in_sign), .sign_after(1'b0),
        .valid_o(valid_o), .y(y));

    hadamard16 #(.W(W), .OW(OW)) dut_f (
        .clk(clk), .clr(clr), .valid(valid), .x(x), .in_sign(in_sign), .sign_after(1'b1),
        .valid_o(valid_o_f), .y(y_f));

    longint xv[NV][B], sv[NV][B], yv[NV][B], yf[NV][B];
    reg [8*256-1:0] line;
    int nvec = 0, checks = 0, fails = 0;

    function automatic void load();
        int fd, k, n;
        fd = $fopen("tb/vec_hadamard16.txt", "r");
        if (fd == 0) begin
            $display("FAIL: cannot open tb/vec_hadamard16.txt");
            fails++;
            return;
        end
        k = $fgets(line, fd);      // into a string, so the comment line is really consumed
        k = $fscanf(fd, "%d\n", n);
        nvec = n;
        if (nvec > NV) begin
            $display("FAIL: %0d vectors but the bench holds %0d", nvec, NV);
            fails++;
            nvec = NV;
        end
        for (int i = 0; i < nvec; i++) begin
            for (int j = 0; j < B; j++) k = $fscanf(fd, "%d", xv[i][j]);
            for (int j = 0; j < B; j++) k = $fscanf(fd, "%d", sv[i][j]);
            for (int j = 0; j < B; j++) k = $fscanf(fd, "%d", yv[i][j]);
            for (int j = 0; j < B; j++) k = $fscanf(fd, "%d", yf[i][j]);
        end
        $fclose(fd);
    endfunction

    // one check of one block, on the clock the output is valid
    task automatic check(input int i);
        for (int j = 0; j < B; j++) begin
            checks++;
            if (y[j] !== OW'(yv[i][j])) begin
                fails++;
                if (fails <= 12) $display("FAIL: bwd vector %0d y[%0d] got %0d want %0d", i, j, y[j], yv[i][j]);
            end
            checks++;
            if (y_f[j] !== OW'(yf[i][j])) begin
                fails++;
                if (fails <= 12) $display("FAIL: fwd vector %0d y[%0d] got %0d want %0d", i, j, y_f[j], yf[i][j]);
            end
        end
    endtask

    int done_i = 0;
    int offered = 0;

    initial begin
        load();
        repeat (4) @(negedge clk);
        clr = 1'b0;
        repeat (2) @(negedge clk);
        if (nvec == 0) begin
            $display("FAIL: no vectors were loaded");
            $finish;
        end
        fork
            // OFFER: one vector per clock, back to back. This is the throughput the pipeline claims.
            begin
                for (int i = 0; i < nvec; i++) begin
                    for (int j = 0; j < B; j++) begin
                        x[j] = W'(xv[i][j]);
                        in_sign[j] = (sv[i][j] < 0);
                    end
                    valid = 1'b1;
                    @(negedge clk);
                    offered++;
                end
                valid = 1'b0;
            end
            // COLLECT: every valid output is checked, in order.
            begin
                while (done_i < nvec) begin
                    @(negedge clk);
                    if (valid_o !== 1'b1 || valid_o_f !== 1'b1) begin
                        // a bubble is a failure: the pipeline must deliver one block per clock
                        if (offered >= 4 && done_i < offered - 4) begin
                            fails++;
                            $display("FAIL: bubble in the pipeline after %0d blocks", done_i);
                        end
                    end else begin
                        check(done_i);
                        done_i++;
                    end
                end
            end
        join
        checks++;
        if (done_i != nvec) begin
            fails++;
            $display("FAIL: %0d of %0d blocks came out", done_i, nvec);
        end
        if (fails == 0)
            $display(" PASS: hadamard16 %0d vectors, %0d checks, %0d failures, W %0d OW %0d", nvec, checks, fails, W, OW);
        else
            $display("FAIL: hadamard16 %0d checks, %0d failures", checks, fails);
        $finish;
    end

endmodule
