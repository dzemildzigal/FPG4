`timescale 1ns/1ps

// tb_enc_block_pipe: the streaming encoder against the same vector file as `enc_block`.
// It feeds one block every clock, with no gap, and checks every output block in order. This proves both the
// arithmetic and the initiation interval of one block per clock.
module tb_enc_block_pipe
  import fpg4_pkg::*;
#(
    parameter scale_fmt_e FMT  = SCALE_UE6M2,
    parameter string      VEC  = "tb/vec_enc_block.txt",
    parameter string      NAME = "ENC_BLOCK_PIPE UE6M2"
)();

    localparam int MAXB = 256;
    logic clk = 1'b0;
    always #5 clk = ~clk;

    logic clr = 1'b1;
    logic in_valid = 1'b0;
    logic signed [8:0] p_exp = '0;
    logic up = 1'b0;
    logic signed [ACC_W-1:0] v[BLOCK];
    logic vs[BLOCK];
    logic [ACC_W-1:0] amax = '0;
    logic out_valid;
    payload_t p[BLOCK];
    scale_t scale;
    logic clip;

    enc_block_pipe #(.FMT(FMT), .LANES(BLOCK)) dut (
        .clk(clk), .clr(clr), .in_valid(in_valid), .p_exp(p_exp), .up(up),
        .v(v), .vs(vs), .amax(amax), .out_valid(out_valid), .p(p), .scale(scale), .clip(clip));

    logic signed [8:0] pe_mem [0:MAXB-1];
    logic              up_mem [0:MAXB-1];
    logic signed [ACC_W-1:0] val_mem [0:MAXB-1][BLOCK];
    scale_t            sc_mem [0:MAXB-1];
    payload_t          p_mem  [0:MAXB-1][BLOCK];
    logic              cl_mem [0:MAXB-1];
    int nblocks = 0;
    int out_idx = 0;
    int checks = 0;
    int errors = 0;
    int seen = 0;

    function automatic logic [ACC_W-1:0] amax_of(input logic signed [ACC_W-1:0] a[BLOCK]);
        logic [ACC_W-1:0] w, m;
        w = '0;
        for (int i = 0; i < BLOCK; i++) begin
            m = a[i][ACC_W-1] ? (~a[i] + 48'd1) : a[i];
            if (m > w) w = m;
        end
        return w;
    endfunction

    int fd, pe_i, u_i, cl_i;
    logic [47:0] raw;
    logic [7:0] ws;
    logic [3:0] wc;
    string line;

    always @(posedge clk) begin
        if (!clr && out_valid) begin
            if (out_idx >= nblocks) begin
                errors++;
                $display("FAIL: extra output block %0d", out_idx);
            end else begin
                checks++;
                if (scale !== sc_mem[out_idx]) begin
                    errors++;
                    if (errors < 20) $display("FAIL: block %0d scale got %0h want %0h", out_idx, scale, sc_mem[out_idx]);
                end
                checks++;
                if (clip !== cl_mem[out_idx]) begin
                    errors++;
                    if (errors < 20) $display("FAIL: block %0d clip got %0b want %0b", out_idx, clip, cl_mem[out_idx]);
                end
                for (int k = 0; k < BLOCK; k++) begin
                    checks++;
                    if (p[k] !== p_mem[out_idx][k]) begin
                        errors++;
                        if (errors < 20) $display("FAIL: block %0d code %0d got %0h want %0h", out_idx, k, p[k], p_mem[out_idx][k]);
                    end
                end
                out_idx++;
            end
            seen++;
        end
    end

    initial begin
        for (int k = 0; k < BLOCK; k++) begin v[k] = '0; vs[k] = 1'b0; end
        fd = $fopen(VEC, "r");
        if (fd == 0) begin $display("FAIL: cannot open %s", VEC); $fatal(1); end
        if ($fgets(line, fd) == 0) begin $display("FAIL: empty vector"); $fatal(1); end
        // no header in enc_block vectors; the first line is data, so rewind by parsing it now
        $fclose(fd);
        fd = $fopen(VEC, "r");
        while ($fscanf(fd, "%d", pe_i) == 1 && nblocks < MAXB) begin
            if ($fscanf(fd, "%d", u_i) != 1) break;
            for (int i = 0; i < BLOCK; i++) begin
                if ($fscanf(fd, "%h", raw) != 1) begin $display("FAIL: short vector block %0d", nblocks); $fatal(1); end
                val_mem[nblocks][i] = $signed(raw);
            end
            if ($fscanf(fd, "%h", ws) != 1) begin $display("FAIL: no scale"); $fatal(1); end
            sc_mem[nblocks] = ws;
            for (int i = 0; i < BLOCK; i++) begin
                if ($fscanf(fd, "%h", wc) != 1) begin $display("FAIL: no code"); $fatal(1); end
                p_mem[nblocks][i] = wc[3:0];
            end
            if ($fscanf(fd, "%d", cl_i) != 1) begin $display("FAIL: no clip"); $fatal(1); end
            pe_mem[nblocks] = 9'(pe_i);
            up_mem[nblocks] = u_i[0];
            cl_mem[nblocks] = cl_i[0];
            nblocks++;
        end
        $fclose(fd);
        $display("NOTE %s: %0d blocks, streaming one per clock", NAME, nblocks);

        repeat (3) @(posedge clk);
        @(negedge clk);
        clr = 1'b0;

        for (int i = 0; i < nblocks; i++) begin
            p_exp = pe_mem[i];
            up    = up_mem[i];
            for (int k = 0; k < BLOCK; k++) begin
                v[k]  = val_mem[i][k][ACC_W-1] ? (~val_mem[i][k] + 48'd1) : val_mem[i][k];
                vs[k] = val_mem[i][k][ACC_W-1];
            end
            amax = amax_of(val_mem[i]);
            in_valid = 1'b1;
            @(negedge clk);
        end
        in_valid = 1'b0;
        repeat (40) @(negedge clk);

        if (out_idx != nblocks) begin
            errors++;
            $display("FAIL: got %0d output blocks, want %0d", out_idx, nblocks);
        end
        if (errors == 0) $display(" PASS: %s, %0d blocks at one per clock, %0d checks, 0 failures", NAME, nblocks, checks);
        else             $display("FAIL: %s, %0d errors of %0d checks", NAME, errors, checks);
        $finish;
    end
endmodule

module tb_enc_block_pipe_ue6m2;
    tb_enc_block_pipe #(.FMT(fpg4_pkg::SCALE_UE6M2), .VEC("tb/vec_enc_block.txt"), .NAME("ENC_BLOCK_PIPE UE6M2")) a();
endmodule
module tb_enc_block_pipe_ue5m3;
    tb_enc_block_pipe #(.FMT(fpg4_pkg::SCALE_UE5M3), .VEC("tb/vec_enc_block_ue5m3.txt"), .NAME("ENC_BLOCK_PIPE UE5M3")) a();
endmodule
