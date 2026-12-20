`timescale 1ns/1ps

// tb_weight_reencode_loader: forward weight tiles -> transposed tile records routed into lane-window addresses.
// One fixture: P=40, transpose=1, n_out_blocks=2 (class blocks), n_kb=5 (feature groups), 10 tiles.
// Each tile writes 16 transposed records to the lane and address the dA walk reads.
module tb_weight_reencode_loader;
    import fpg4_pkg::*;

    localparam int LANES = 64;
    localparam int NT    = 10;

    logic clk = 1'b0;
    always #5 clk = ~clk;
    logic clr = 1'b1;
    logic start = 1'b0;
    logic signed [8:0] p_exp = 9'sd40;
    logic up = 1'b1, transpose = 1'b1;
    logic [15:0] n_out_blocks = 16'd2, n_kb = 16'd5;
    logic in_valid = 1'b0, in_ready;
    logic [71:0] in_rec = 72'd0;

    logic wr_en[LANES];
    logic [8:0] wr_addr[LANES];
    logic [71:0] wr_data[LANES];
    logic busy, done;
    logic [31:0] tiles_done, clips;

    logic enc_start_o, enc_amax_ok_o, enc_clip_i, enc_done_i;
    logic signed [8:0] enc_p_exp_o;
    logic enc_up_o;
    logic signed [ACC_W-1:0] enc_v_o[BLOCK], enc_amax_o;
    logic enc_vs_o[BLOCK];
    payload_t enc_p_i[BLOCK];
    scale_t enc_scale_i;
    logic amax_start_o, amax_valid_o, amax_last_o, amax_done_i;
    logic signed [ACC_W-1:0] amax_v_o[4], amax_mag_i;

    weight_reencode_loader #(.LANES(LANES), .AW(9)) dut (
        .clk(clk), .clr(clr), .start(start), .p_exp(p_exp), .up(up), .transpose(transpose),
        .n_out_blocks(n_out_blocks), .n_kb(n_kb),
        .in_valid(in_valid), .in_ready(in_ready), .in_rec(in_rec),
        .wr_en(wr_en), .wr_addr(wr_addr), .wr_data(wr_data),
        .busy(busy), .done(done), .tiles_done(tiles_done), .clips(clips),
        .enc_start_o(enc_start_o), .enc_p_exp_o(enc_p_exp_o), .enc_up_o(enc_up_o),
        .enc_v_o(enc_v_o), .enc_vs_o(enc_vs_o), .enc_amax_o(enc_amax_o), .enc_amax_ok_o(enc_amax_ok_o),
        .enc_p_i(enc_p_i), .enc_scale_i(enc_scale_i), .enc_clip_i(enc_clip_i), .enc_done_i(enc_done_i),
        .amax_start_o(amax_start_o), .amax_valid_o(amax_valid_o), .amax_last_o(amax_last_o),
        .amax_v_o(amax_v_o), .amax_mag_i(amax_mag_i), .amax_done_i(amax_done_i));

    logic signed [ACC_W-1:0] s_v[BLOCK], s_max_v[4];
    logic s_vs[BLOCK];
    always_comb begin
        for (int i = 0; i < BLOCK; i++) begin s_v[i] = '0; s_vs[i] = 1'b0; end
        for (int i = 0; i < 4; i++) s_max_v[i] = '0;
    end
    enc_share #(.FMT(SCALE_UE6M2), .LANES(BLOCK), .QUNITS(2), .UNITS(4)) u_enc (
        .clk(clk), .clr(clr), .s_clr(1'b0), .s_max_clr(1'b0), .sel_train(1'b1),
        .s_p_exp('0), .s_start(1'b0), .s_up(1'b0), .s_v(s_v), .s_vs(s_vs),
        .s_amax('0), .s_amax_ok(1'b0), .s_amax_take(), .s_p(), .s_scale(), .s_clip(), .s_done(),
        .s_max_start(1'b0), .s_max_valid(1'b0), .s_max_last(1'b0), .s_max_v(s_max_v),
        .s_amax_mag(), .s_amax_done(),
        .t_p_exp(enc_p_exp_o), .t_start(enc_start_o), .t_up(enc_up_o),
        .t_v(enc_v_o), .t_vs(enc_vs_o), .t_amax(enc_amax_o), .t_amax_ok(enc_amax_ok_o),
        .t_p(enc_p_i), .t_scale(enc_scale_i), .t_clip(enc_clip_i), .t_done(enc_done_i),
        .t_max_start(amax_start_o), .t_max_valid(amax_valid_o), .t_max_last(amax_last_o),
        .t_max_v(amax_v_o), .t_amax_mag(amax_mag_i), .t_amax_done(amax_done_i),
        .max_mag_now(),
        .seed_back('0), .seed_store('0), .seed_load(1'b0), .store_sel(1'b0));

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
            for (int l = 0; l < LANES; l++) begin
                if (wr_en[l]) begin
                    got[l][int'(wr_addr[l])] <= wr_data[l];
                    got_v[int'(wr_addr[l])][l] <= 1'b1;
                    nwr <= nwr + 1;
                end
            end
        end
    end

    task automatic chk(input bit c, input string msg);
        checks++;
        if (!c) begin fails++; $display("FAIL: %s", msg); end
    endtask

    initial begin
        int fd, k, v;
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

        // feed all tiles in forward order: b outer, g inner; each tile 16 forward records
        for (int t = 0; t < NT; t++) begin
            for (int r = 0; r < 16; r++) begin
                logic [71:0] rec;
                rec = 72'd0;
                rec[71:64] = 8'(in_sc[t][r]);
                for (int j = 0; j < 16; j++) rec[j*4 +: 4] = 4'(in_codes[t][r][j]);
                in_valid = 1'b1; in_rec = rec;
                @(posedge clk);
                while (!in_ready) @(posedge clk);
                @(negedge clk);
                in_valid = 1'b0;
            end
        end

        // wait for the last tile to finish
        begin : wait_done
            int w = 0;
            while ((done !== 1'b1) && w < 300000) begin @(posedge clk); w++; end
            chk(done === 1'b1, "loader never finished");
        end
        repeat (4) @(posedge clk);

        chk(nwr == 160, $sformatf("write count %0d want 160", nwr));
        chk(tiles_done == 32'd10, $sformatf("tiles_done %0d want 10", tiles_done));

        // expected route and data: tile t = b*5+g, output record r -> f=g*16+r, lane=f%64, sg=f/64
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

        if (fails == 0) $display(" PASS: weight_reencode_loader %0d tiles, %0d checks, 0 failures", NT, checks);
        else            $display("FAIL: weight_reencode_loader %0d failures of %0d checks", fails, checks);
        $finish;
    end
endmodule
