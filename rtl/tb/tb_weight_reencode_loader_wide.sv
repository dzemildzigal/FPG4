`timescale 1ns/1ps
// tb_weight_reencode_loader_wide: forward weight tiles into transposed wide loader records.
// One fixture: P=40, transpose=1, n_out_blocks=2 (class blocks), n_kb=5 (feature groups), 10 tiles.
module tb_weight_reencode_loader_wide;
    import fpg4_pkg::*;

    localparam int LANES = 64;
    localparam int NT    = 10;

    logic clk = 1'b0;
    always #2 clk = ~clk;
    logic clr = 1'b1;
    logic start = 1'b0;
    logic signed [8:0] p_exp = 9'sd40;
    logic up = 1'b1, transpose = 1'b1;
    logic [15:0] n_out_blocks = 16'd2, n_kb = 16'd5;
    logic in_valid = 1'b0, in_ready;
    logic [1151:0] in_tile = '0;

    logic wr_en[LANES];
    logic [8:0] wr_addr[LANES];
    logic [71:0] wr_data[LANES];
    logic busy, done;
    logic [31:0] tiles_done, clips;

    weight_reencode_loader_wide #(.LANES(LANES), .AW(9)) dut (
        .clk(clk), .clr(clr), .start(start), .p_exp(p_exp), .up(up), .transpose(transpose),
        .n_out_blocks(n_out_blocks), .n_kb(n_kb),
        .in_valid(in_valid), .in_ready(in_ready), .in_tile(in_tile),
        .wr_en(wr_en), .wr_addr(wr_addr), .wr_data(wr_data),
        .busy(busy), .done(done), .tiles_done(tiles_done), .clips(clips));

    int checks = 0, fails = 0;
    int in_sc[NT][16];
    int in_codes[NT][16][16];
    int exp_sc[NT];
    int exp_codes[NT][16][16];
    logic [71:0] got[LANES][128];
    bit [LANES-1:0] got_v[128];
    int nwr = 0;

    always @(posedge clk) begin
        if (!clr) begin
            int nw;
            nw = 0;
            for (int l = 0; l < LANES; l++) begin
                if (wr_en[l]) begin
                    got[l][int'(wr_addr[l])] <= wr_data[l];
                    got_v[int'(wr_addr[l])][l] <= 1'b1;
                    nw = nw + 1;
                end
            end
            nwr <= nwr + nw;
        end
    end

    task automatic chk(input bit c, input string msg);
        checks++;
        if (!c) begin fails++; if (fails <= 20) $display("FAIL: %s", msg); end
    endtask

    initial begin
        int fd, k;
        fd = $fopen("tb/vec_reencode_loader.txt", "r");
        if (fd == 0) $fatal(1, "no vec_reencode_loader.txt");
        k = $fscanf(fd, "%d %d %d %d %d\n", p_exp, up, transpose, n_out_blocks, n_kb);
        for (int t = 0; t < NT; t++) begin
            k = $fscanf(fd, "%d\n", exp_sc[t]);
            for (int i = 0; i < 16; i++) begin
                k = $fscanf(fd, "%d", in_sc[t][i]);
                for (int j = 0; j < 16; j++) k = $fscanf(fd, "%d", in_codes[t][i][j]);
            end
            for (int i = 0; i < 16; i++)
                for (int j = 0; j < 16; j++) k = $fscanf(fd, "%d", exp_codes[t][i][j]);
        end
        $fclose(fd);
        for (int a = 0; a < 128; a++) got_v[a] = '0;

        repeat (3) @(posedge clk);
        @(negedge clk); clr = 1'b0;
        repeat (2) @(posedge clk);
        @(negedge clk); start = 1'b1;
        @(negedge clk); start = 1'b0;

        for (int t = 0; t < NT; t++) begin
            logic [1151:0] tile;
            tile = '0;
            for (int r = 0; r < 16; r++) begin
                tile[r*72 + 64 +: 8] = 8'(in_sc[t][r]);
                for (int j = 0; j < 16; j++)
                    tile[r*72 + j*4 +: 4] = 4'(in_codes[t][r][j]);
            end
            in_valid = 1'b1;
            in_tile  = tile;
            @(posedge clk);
            while (!in_ready) @(posedge clk);
            @(negedge clk);
            in_valid = 1'b0;
        end

        begin : wait_done
            int w = 0;
            while ((done !== 1'b1) && w < 300000) begin @(posedge clk); w++; end
            chk(done === 1'b1, "loader never finished");
        end
        repeat (4) @(posedge clk);

        chk(nwr == 160, $sformatf("write count %0d want 160", nwr));
        chk(tiles_done == 32'd10, $sformatf("tiles_done %0d want 10", tiles_done));

        for (int t = 0; t < NT; t++) begin
            int b, g;
            b = t / 5; g = t % 5;
            for (int r = 0; r < 16; r++) begin
                int f, lane, sg, addr;
                logic [71:0] want;
                f = g * 16 + r;
                lane = f % LANES;
                sg = f / LANES;
                addr = (sg << 3) | b;
                want = 72'd0;
                want[71:64] = 8'(exp_sc[t]);
                for (int j = 0; j < 16; j++) want[j*4 +: 4] = 4'(exp_codes[t][r][j]);
                chk(got_v[addr][lane] === 1'b1,
                    $sformatf("t %0d r %0d lane %0d addr %0d not written", t, r, lane, addr));
                chk(got[lane][addr] === want,
                    $sformatf("t %0d r %0d lane %0d addr %0d got %018x want %018x",
                              t, r, lane, addr, got[lane][addr], want));
            end
        end

        if (fails == 0) $display(" PASS: weight_reencode_loader_wide %0d tiles, %0d checks, 0 failures", NT, checks);
        else            $display("FAIL: weight_reencode_loader_wide %0d failures of %0d checks", fails, checks);
        $finish;
    end
endmodule
