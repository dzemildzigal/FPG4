`timescale 1ns/1ps

module tb_tile_reencode_wide;
    import fpg4_pkg::*;

    localparam int NTOT = 12;   // 2 fixture orientations + 10 loader tiles

    logic clk = 1'b0;
    always #5 clk = ~clk;
    logic clr = 1'b1;
    logic in_valid = 1'b0, in_ready;
    logic signed [8:0] p_exp = 9'sd40;
    logic up = 1'b1, transpose = 1'b0;
    logic [1151:0] in_tile = '0;
    logic out_valid;
    logic [1023:0] out_payload;
    logic [7:0] out_scale;
    logic out_clip;

    tile_reencode_wide dut (
        .clk(clk), .clr(clr),
        .in_valid(in_valid), .in_ready(in_ready),
        .p_exp(p_exp), .up(up), .transpose(transpose), .in_tile(in_tile),
        .out_valid(out_valid), .out_payload(out_payload),
        .out_scale(out_scale), .out_clip(out_clip));

    logic [1151:0] exp_in [NTOT];
    logic [1023:0] exp_pay [NTOT];
    logic [7:0]    exp_scale [NTOT];
    logic          exp_clip [NTOT];
    logic signed [8:0] exp_p [NTOT];
    logic          exp_up [NTOT];
    logic          exp_tr [NTOT];

    int checks = 0, fails = 0;
    task automatic chk(input bit c, input string msg);
        checks++;
        if (!c) begin fails++; $display("FAIL: %s", msg); end
    endtask

    int got = 0;
    always @(posedge clk) begin
        if (!clr && out_valid) begin
            if (got < NTOT) begin
                chk(out_scale === exp_scale[got],
                    $sformatf("tile %0d scale %0d want %0d", got, out_scale, exp_scale[got]));
                chk(out_clip === exp_clip[got],
                    $sformatf("tile %0d clip %0b want %0b", got, out_clip, exp_clip[got]));
                for (int r = 0; r < 16; r++) begin
                    if (out_payload[r*64 +: 64] !== exp_pay[got][r*64 +: 64])
                        chk(1'b0, $sformatf("tile %0d row %0d payload %016x want %016x", got, r,
                            out_payload[r*64 +: 64], exp_pay[got][r*64 +: 64]));
                    else
                        chk(1'b1, "");
                end
            end else begin
                chk(1'b0, $sformatf("unexpected extra output tile %0d", got));
            end
            got <= got + 1;
        end
    end

    initial begin
        int fd, k, tscale;
        int p0, up0;
        int fsc [16];
        int fcode [16][16];
        int want_row [16][16];
        int want_tr [16][16];
        int l_p, l_up, l_tr, l_no, l_nk;
        int tile_sc [10];
        int tile_isc [10][16];
        int tile_icode [10][16][16];
        int tile_ecode [10][16][16];
        logic [1151:0] tvec;
        logic [1023:0] evec;

        for (int t = 0; t < NTOT; t++) begin
            exp_in[t] = '0;
            exp_pay[t] = '0;
            exp_scale[t] = 8'd0;
            exp_clip[t] = 1'b0;
            exp_p[t] = 9'sd40;
            exp_up[t] = 1'b1;
            exp_tr[t] = 1'b0;
        end

        // fixture 1: vec_reencode.txt, row then transposed orientation
        fd = $fopen("tb/vec_reencode.txt", "r");
        if (fd == 0) $fatal(1, "no vec_reencode.txt");
        k = $fscanf(fd, "%d %d", p0, up0);
        for (int i = 0; i < 16; i++) begin
            k = $fscanf(fd, "%d", fsc[i]);
            for (int j = 0; j < 16; j++) k = $fscanf(fd, "%d", fcode[i][j]);
        end
        k = $fscanf(fd, "%d", tscale);
        for (int i = 0; i < 16; i++)
            for (int j = 0; j < 16; j++) k = $fscanf(fd, "%d", want_row[i][j]);
        for (int i = 0; i < 16; i++)
            for (int j = 0; j < 16; j++) k = $fscanf(fd, "%d", want_tr[i][j]);
        $fclose(fd);

        tvec = '0;
        for (int r = 0; r < 16; r++) begin
            tvec[r*72 + 64 +: 8] = 8'(fsc[r]);
            for (int c = 0; c < 16; c++) tvec[r*72 + c*4 +: 4] = 4'(fcode[r][c]);
        end
        exp_in[0] = tvec;
        exp_p[0] = 9'(p0); exp_up[0] = 1'(up0); exp_tr[0] = 1'b0;
        exp_scale[0] = 8'(tscale); exp_clip[0] = 1'b0;
        for (int r = 0; r < 16; r++)
            for (int c = 0; c < 16; c++)
                exp_pay[0][r*64 + c*4 +: 4] = 4'(want_row[r][c]);

        exp_in[1] = tvec;
        exp_p[1] = 9'(p0); exp_up[1] = 1'(up0); exp_tr[1] = 1'b1;
        exp_scale[1] = 8'(tscale); exp_clip[1] = 1'b0;
        for (int r = 0; r < 16; r++)
            for (int c = 0; c < 16; c++)
                exp_pay[1][r*64 + c*4 +: 4] = 4'(want_tr[r][c]);

        // fixture 2: vec_reencode_loader.txt, ten transposed tiles
        fd = $fopen("tb/vec_reencode_loader.txt", "r");
        if (fd == 0) $fatal(1, "no vec_reencode_loader.txt");
        k = $fscanf(fd, "%d %d %d %d %d\n", l_p, l_up, l_tr, l_no, l_nk);
        for (int t = 0; t < 10; t++) begin
            k = $fscanf(fd, "%d\n", tile_sc[t]);
            for (int i = 0; i < 16; i++) begin
                k = $fscanf(fd, "%d", tile_isc[t][i]);
                for (int j = 0; j < 16; j++) k = $fscanf(fd, "%d", tile_icode[t][i][j]);
            end
            for (int i = 0; i < 16; i++)
                for (int j = 0; j < 16; j++) k = $fscanf(fd, "%d", tile_ecode[t][i][j]);
        end
        $fclose(fd);

        for (int t = 0; t < 10; t++) begin
            tvec = '0;
            evec = '0;
            for (int r = 0; r < 16; r++) begin
                tvec[r*72 + 64 +: 8] = 8'(tile_isc[t][r]);
                for (int c = 0; c < 16; c++) begin
                    tvec[r*72 + c*4 +: 4] = 4'(tile_icode[t][r][c]);
                    evec[r*64 + c*4 +: 4] = 4'(tile_ecode[t][r][c]);
                end
            end
            exp_in[t+2] = tvec;
            exp_pay[t+2] = evec;
            exp_scale[t+2] = 8'(tile_sc[t]);
            exp_clip[t+2] = 1'b0;
            exp_p[t+2] = 9'(l_p);
            exp_up[t+2] = 1'(l_up);
            exp_tr[t+2] = 1'(l_tr);
        end

        repeat (3) @(posedge clk);
        @(negedge clk); clr = 1'b0;

        for (int t = 0; t < NTOT; t++) begin
            in_valid = 1'b1;
            p_exp = exp_p[t];
            up = exp_up[t];
            transpose = exp_tr[t];
            in_tile = exp_in[t];
            @(negedge clk);
        end
        in_valid = 1'b0;

        begin : wait_done
            int w = 0;
            while ((got < NTOT) && (w < 1000)) begin
                @(posedge clk);
                w++;
            end
        end
        repeat (4) @(posedge clk);
        chk(got == NTOT, $sformatf("output tiles %0d want %0d", got, NTOT));
        chk(in_ready === 1'b1, "in_ready low");

        if (fails == 0) $display(" PASS: tile_reencode_wide %0d tiles, %0d checks, 0 failures", NTOT, checks);
        else            $display("FAIL: tile_reencode_wide %0d failures of %0d checks", fails, checks);
        $finish;
    end
endmodule
