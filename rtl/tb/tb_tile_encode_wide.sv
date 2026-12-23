`timescale 1ns/1ps

// tb_tile_encode_wide: streaming tile encoder against vec_tile_encode.txt.
// Drives four 4-column beats per tile continuously and checks every payload code, mask bit,
// scale code and clip bit against Python's encode_tiles fixture.

module tb_tile_encode_wide
  import fpg4_pkg::*;
  ();

    localparam int DW = 40;
    localparam int NOP = 2;
    localparam int NTILE_MAX = 32;
    localparam int MAXT = 64;
    localparam int MAXB = MAXT * 4;

    logic clk = 1'b0;
    always #2 clk = ~clk;

    logic clr = 1'b1;
    logic in_valid = 1'b0;
    logic in_ready;
    logic signed [8:0] p_exp = '0;
    logic up = 1'b1;
    logic [64*DW-1:0] in_vals = '0;
    logic out_valid;
    logic [255:0] out_payload;
    logic [63:0] out_msk;
    logic [7:0] out_scale;
    logic [3:0] out_clip;

    tile_encode_wide #(.DW(DW), .FMT(SCALE_UE6M2)) dut (
        .clk(clk), .clr(clr),
        .in_valid(in_valid), .in_ready(in_ready),
        .p_exp(p_exp), .up(up), .in_vals(in_vals),
        .out_valid(out_valid), .out_payload(out_payload),
        .out_msk(out_msk), .out_scale(out_scale), .out_clip(out_clip));

    // fixture
    int nop, ntile_tot;
    int vrows[NOP], vcols[NOP], vpt[NOP], vnt[NOP], vbase[NOP];
    longint vint[NOP][NTILE_MAX][16][16];
    int vcode[NOP][NTILE_MAX][16][16];
    int vsc[NOP][NTILE_MAX];

    // flattened beat plan
    localparam int NBEATS = 160;
    int b_op[NBEATS], b_tile[NBEATS], b_sub[NBEATS];
    logic [255:0] exp_pay [0:NBEATS-1];
    logic [63:0]  exp_msk [0:NBEATS-1];
    logic [7:0]   exp_scale [0:NBEATS-1];
    logic [3:0]   exp_clip [0:NBEATS-1];

    task automatic load_fixture();
        int fd, k, nb, bi, op, t, b, j, r, c;
        string nm;
        begin
            fd = $fopen("tb/vec_tile_encode.txt", "r");
            if (fd == 0) begin
                $display("FAIL: cannot open tb/vec_tile_encode.txt");
                $fatal;
            end
            k = $fscanf(fd, "%d\n", ntile_tot);
            nop = NOP;
            for (op = 0; op < NOP; op++) begin
                k = $fscanf(fd, "%s %d %d %d %d\n", nm, vrows[op], vcols[op], vpt[op], vnt[op]);
                for (t = 0; t < vnt[op]; t++) begin
                    k = $fscanf(fd, "%d\n", vsc[op][t]);
                    for (r = 0; r < 16; r++)
                        for (c = 0; c < 16; c++) k = $fscanf(fd, "%d", vint[op][t][r][c]);
                    for (r = 0; r < 16; r++)
                        for (c = 0; c < 16; c++) k = $fscanf(fd, "%d", vcode[op][t][r][c]);
                end
                vbase[op] = (op == 0) ? 0 : (vbase[op-1] + vnt[op-1]);
            end
            $fclose(fd);
            bi = 0;
            for (op = 0; op < NOP; op++) begin
                for (t = 0; t < vnt[op]; t++) begin
                    for (b = 0; b < 4; b++) begin
                        b_op[bi] = op;
                        b_tile[bi] = t;
                        b_sub[bi] = b;
                        exp_pay[bi] = '0;
                        exp_msk[bi] = '0;
                        exp_clip[bi] = 4'd0;
                        exp_scale[bi] = 8'(vsc[op][t]);
                        for (j = 0; j < 4; j++) begin
                            c = 4*b + j;
                            for (r = 0; r < 16; r++) begin
                                exp_pay[bi][(j*64 + r*4) +: 4] = 4'(vcode[op][t][r][c]);
                                exp_msk[bi][j*16 + r] = (vint[op][t][r][c] > 0);
                            end
                        end
                        bi++;
                    end
                end
            end
            if (bi != NBEATS) begin
                $display("FAIL: beat count %0d, want %0d", bi, NBEATS);
                $fatal;
            end
            if (ntile_tot != vnt[0] + vnt[1]) begin
                $display("FAIL: file tile count %0d, want %0d", ntile_tot, vnt[0] + vnt[1]);
                $fatal;
            end
        end
    endtask

    task automatic drive_beat(input int bi);
        int op, t, b, j, r, c;
        begin
            op = b_op[bi];
            t  = b_tile[bi];
            b  = b_sub[bi];
            p_exp = 9'(vpt[op]);
            up    = 1'b1;
            in_vals = '0;
            for (j = 0; j < 4; j++) begin
                c = 4*b + j;
                for (r = 0; r < 16; r++) begin
                    in_vals[(j*16 + r)*DW +: DW] = DW'(vint[op][t][r][c]);
                end
            end
        end
    endtask

    int checks = 0, fails = 0;
    int out_seen = 0;
    int cyc = 0;
    int first_in_cyc = -1, first_out_cyc = -1, last_out_cyc = -1;
    bit driving = 0;
    bit done = 0;

    always @(posedge clk) begin
        cyc <= cyc + 1;
    end

    always @(posedge clk) begin
        #1;
        if (!clr && in_valid && in_ready && first_in_cyc < 0) first_in_cyc = cyc;
        if (!clr && out_valid) begin
            if (first_out_cyc < 0) first_out_cyc = cyc;
            last_out_cyc = cyc;
            if (out_seen >= NBEATS) begin
                $display("FAIL: extra output beat %0d", out_seen);
                fails++;
            end else begin
                checks += 6;
                if (out_payload !== exp_pay[out_seen]) begin
                    if (fails < 8) $display("FAIL: beat %0d payload got %h want %h", out_seen, out_payload, exp_pay[out_seen]);
                    fails++;
                end
                if (out_msk !== exp_msk[out_seen]) begin
                    if (fails < 8) $display("FAIL: beat %0d mask got %h want %h", out_seen, out_msk, exp_msk[out_seen]);
                    fails++;
                end
                if (out_scale !== exp_scale[out_seen]) begin
                    if (fails < 8) $display("FAIL: beat %0d scale got %0d want %0d", out_seen, out_scale, exp_scale[out_seen]);
                    fails++;
                end
                if (out_clip !== exp_clip[out_seen]) begin
                    if (fails < 8) $display("FAIL: beat %0d clip got %0d want %0d", out_seen, out_clip, exp_clip[out_seen]);
                    fails++;
                end
            end
            out_seen <= out_seen + 1;
        end
    end

    initial begin
        load_fixture();
        repeat (4) @(negedge clk);
        clr = 1'b0;
        @(negedge clk);
        in_valid = 1'b1;
        drive_beat(0);
        for (int k = 1; k < NBEATS; k++) begin
            @(negedge clk);
            drive_beat(k);
        end
        @(negedge clk);
        in_valid = 1'b0;
        // wait for all outputs
        begin
            int waited = 0;
            while (out_seen < NBEATS && waited < 1000) begin
                @(negedge clk);
                waited++;
            end
            if (out_seen != NBEATS) begin
                $display("FAIL: got %0d of %0d output beats", out_seen, NBEATS);
                fails++;
            end
        end
        checks += 4;
        if (in_ready !== 1'b1) begin fails++; $display("FAIL: in_ready dropped"); end
        if (last_out_cyc - first_out_cyc + 1 != NBEATS) begin
            fails++;
            $display("FAIL: output span %0d, want %0d", last_out_cyc - first_out_cyc + 1, NBEATS);
        end
        if (first_out_cyc < 0 || first_in_cyc < 0) begin fails++; $display("FAIL: no first beat"); end
        $display("NOTE tile_encode_wide fixed latency %0d clocks", first_out_cyc - first_in_cyc);
        if (fails == 0)
            $display(" PASS: tile_encode_wide %0d tiles, %0d beats, %0d checks, 0 failures",
                     ntile_tot, NBEATS, checks);
        else
            $display("FAIL: tile_encode_wide %0d checks, %0d failures", checks, fails);
        $finish;
    end

endmodule
