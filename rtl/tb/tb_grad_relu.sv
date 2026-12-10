`timescale 1ns/1ps

// tb_grad_relu: the mask against `np.where(z > 0, da, 0)`.
//
// WHAT THE VECTORS CARRY. Sixty four blocks of sixteen values, each with a `z` at 48 bits and a `da` at 52 bits. The
// `z` values include zero and minus one, because a `>` that is written `>=` passes every vector whose sums never sit
// on zero, and a rectifier's sum sits on zero constantly.
//
// THE CHECK IS EXACT AND AT FULL WIDTH: the output is compared with Python's integer, and the two counters with the
// number of values on each side of the mask.

module tb_grad_relu;

    localparam int N  = 64;
    localparam int ZW = 48;
    localparam int DW = 52;
    localparam int NB = 64;

    logic clk = 1'b0;
    always #5 clk = ~clk;

    logic clr = 1'b1, valid = 1'b0;
    logic signed [ZW-1:0] z[N];
    logic signed [DW-1:0] da[N];
    logic valid_o;
    logic signed [DW-1:0] dz[N];
    logic [31:0] kept, masked;

    grad_relu #(.N(N), .ZW(ZW), .DW(DW)) dut (
        .clk(clk), .clr(clr), .valid(valid), .z(z), .da(da),
        .valid_o(valid_o), .dz(dz), .kept(kept), .masked(masked));

    longint zv[NB][N], dav[NB][N], dzv[NB][N];
    int nblk = 0, checks = 0, fails = 0;

    function automatic void load();
        int fd, k, n;
        fd = $fopen("tb/vec_grad_relu.txt", "r");
        if (fd == 0) begin
            $display("FAIL: cannot open tb/vec_grad_relu.txt");
            fails++;
            return;
        end
        k = $fscanf(fd, "%d\n", n);
        nblk = n;
        if (nblk > NB) begin
            $display("FAIL: %0d blocks but the bench holds %0d", nblk, NB);
            fails++;
            nblk = NB;
        end
        for (int b = 0; b < nblk; b++) begin
            for (int j = 0; j < N; j++) k = $fscanf(fd, "%d", zv[b][j]);
            for (int j = 0; j < N; j++) k = $fscanf(fd, "%d", dav[b][j]);
            for (int j = 0; j < N; j++) k = $fscanf(fd, "%d", dzv[b][j]);
        end
        $fclose(fd);
    endfunction

    initial begin
        load();
        repeat (4) @(negedge clk);
        clr = 1'b0;
        repeat (2) @(negedge clk);
        if (nblk == 0) begin
            $display("FAIL: no blocks were loaded");
            $finish;
        end
        for (int b = 0; b < nblk; b++) begin
            for (int j = 0; j < N; j++) begin
                z[j]  = ZW'(zv[b][j]);
                da[j] = DW'(dav[b][j]);
            end
            valid = 1'b1;
            @(negedge clk);
            valid = 1'b0;
            if (valid_o !== 1'b1) begin
                fails++;
                $display("FAIL: block %0d produced no valid output one clock later", b);
            end
            for (int j = 0; j < N; j++) begin
                checks++;
                if (dz[j] !== DW'(dzv[b][j])) begin
                    fails++;
                    if (fails <= 12) $display("FAIL: block %0d dz[%0d] got %0d want %0d", b, j, dz[j], dzv[b][j]);
                end
            end
            @(negedge clk);
        end
        checks += 2;
        if (kept !== 32'(nblk * N - masked)) begin
            fails++;
            $display("FAIL: kept %0d and masked %0d do not add up to %0d", kept, masked, nblk * N);
        end
        if (fails == 0)
            $display(" PASS: grad_relu %0d blocks, %0d checks, 0 failures, %0d kept and %0d masked", nblk, checks, kept, masked);
        else
            $display("FAIL: grad_relu %0d checks, %0d failures", checks, fails);
        $finish;
    end

endmodule
