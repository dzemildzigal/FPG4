`timescale 1ns/1ps
// tb_enc_share_sr: two independent LFSR streams in the shared encoder.
module tb_enc_share_sr;
    import fpg4_pkg::*;
    localparam int LANES = 16;
    localparam int QU = 1;

    logic clk = 1'b0;
    always #5 clk = ~clk;

    logic clr = 1'b1;
    logic s_clr = 1'b0, s_max_clr = 1'b0;
    logic sel_train = 1'b1;
    logic store_sel = 1'b0;
    logic seed_load = 1'b0;
    logic [16*QU-1:0] seed_back = '0, seed_store = '0;

    logic signed [8:0] s_p_exp = '0;
    logic s_start = 1'b0, s_up = 1'b0;
    logic signed [ACC_W-1:0] s_v[LANES];
    logic s_vs[LANES];
    logic signed [ACC_W-1:0] s_amax = '0;
    logic s_amax_ok = 1'b0, s_amax_take;
    payload_t s_p[LANES];
    scale_t s_scale;
    logic s_clip, s_done;
    logic s_max_start = 1'b0, s_max_valid = 1'b0, s_max_last = 1'b0;
    logic signed [ACC_W-1:0] s_max_v[4];
    logic signed [ACC_W-1:0] s_amax_mag;
    logic s_amax_done;

    logic signed [8:0] t_p_exp = '0;
    logic t_start = 1'b0, t_up = 1'b0;
    logic signed [ACC_W-1:0] t_v[LANES];
    logic t_vs[LANES];
    logic signed [ACC_W-1:0] t_amax = '0;
    logic t_amax_ok = 1'b1;
    payload_t t_p[LANES];
    scale_t t_scale;
    logic t_clip, t_done;
    logic t_max_start = 1'b0, t_max_valid = 1'b0, t_max_last = 1'b0;
    logic signed [ACC_W-1:0] t_max_v[4];
    logic signed [ACC_W-1:0] t_amax_mag;
    logic t_amax_done;
    logic signed [ACC_W-1:0] max_mag_now[4];

    enc_share #(.FMT(SCALE_UE6M2), .LANES(LANES), .QUNITS(QU), .UNITS(4), .STOCH(1'b1)) dut (
        .clk(clk), .clr(clr), .s_clr(s_clr), .s_max_clr(s_max_clr), .sel_train(sel_train),
        .seed_back(seed_back), .seed_store(seed_store), .seed_load(seed_load), .store_sel(store_sel),
        .s_p_exp(s_p_exp), .s_start(s_start), .s_up(s_up), .s_v(s_v), .s_vs(s_vs),
        .s_amax(s_amax), .s_amax_ok(s_amax_ok), .s_amax_take(s_amax_take), .s_p(s_p), .s_scale(s_scale),
        .s_clip(s_clip), .s_done(s_done),
        .s_max_start(s_max_start), .s_max_valid(s_max_valid), .s_max_last(s_max_last),
        .s_max_v(s_max_v), .s_amax_mag(s_amax_mag), .s_amax_done(s_amax_done),
        .t_p_exp(t_p_exp), .t_start(t_start), .t_up(t_up), .t_v(t_v), .t_vs(t_vs),
        .t_amax(t_amax), .t_amax_ok(t_amax_ok), .t_p(t_p), .t_scale(t_scale),
        .t_clip(t_clip), .t_done(t_done),
        .t_max_start(t_max_start), .t_max_valid(t_max_valid), .t_max_last(t_max_last),
        .t_max_v(t_max_v), .t_amax_mag(t_amax_mag), .t_amax_done(t_amax_done),
        .max_mag_now(max_mag_now));

    int checks = 0, errors = 0, blocks = 0, moved = 0;
    task automatic check(input string what, input logic [63:0] got, input logic [63:0] want);
        checks++;
        if (got !== want) begin
            errors++;
            if (errors < 20) $display("FAIL: block %0d %s got %0h want %0h", blocks, what, got, want);
        end
    endtask

    logic [15:0] back_seed, store_seed;
    int fd, n, pe, vup, vclip, sc;
    int stream_r;
    logic [47:0] vraw[LANES];
    logic [15:0] want_codes[LANES];
    logic [47:0] mag, amax_v;
    int tmo;

    initial begin
        for (int i = 0; i < LANES; i++) begin
            s_v[i] = '0; s_vs[i] = 1'b0; t_v[i] = '0; t_vs[i] = 1'b0;
        end
        for (int i = 0; i < 4; i++) begin s_max_v[i] = '0; t_max_v[i] = '0; end
        fd = $fopen("tb/vec_enc_share_sr_UE6M2.txt", "r");
        if (fd == 0) $fatal(1, "no vec_enc_share_sr_UE6M2.txt");
        n = $fscanf(fd, "%h %h", back_seed, store_seed);
        if (n != 2) $fatal(1, "bad seed header");
        seed_back  = back_seed;
        seed_store = store_seed;

        repeat (3) @(negedge clk);
        clr = 1'b0;
        @(negedge clk);
        seed_load = 1'b1;
        @(negedge clk);
        seed_load = 1'b0;
        repeat (2) @(negedge clk);

        while (!$feof(fd)) begin
            n = $fscanf(fd, "%d %d %d", stream_r, pe, vup);
            if (n != 3) break;
            for (int i = 0; i < LANES; i++) begin
                n = $fscanf(fd, "%h", vraw[i]);
            end
            n = $fscanf(fd, "%h", sc);
            for (int i = 0; i < LANES; i++) begin
                n = $fscanf(fd, "%h", want_codes[i]);
            end
            n = $fscanf(fd, "%d", vclip);

            blocks++;
            store_sel = stream_r[0];
            t_p_exp = 9'(pe);
            t_up = vup[0];
            amax_v = 48'd0;
            for (int i = 0; i < LANES; i++) begin
                t_vs[i] = vraw[i][47];
                mag = vraw[i][47] ? (~vraw[i] + 48'd1) : vraw[i];
                t_v[i] = $signed(mag);
                if (mag > amax_v) amax_v = mag;
            end
            t_amax = $signed(amax_v);

            @(negedge clk);
            t_start = 1'b1;
            @(negedge clk);
            t_start = 1'b0;
            tmo = 0;
            while ((t_done !== 1'b1) && (tmo < 500)) begin
                @(negedge clk);
                tmo++;
            end
            if (tmo >= 500) begin
                $display("FAIL: block %0d timeout", blocks);
                errors++;
            end
            check("scale", {56'd0, t_scale}, {56'd0, sc[7:0]});
            check("clip", {63'd0, t_clip}, {63'd0, vclip[0]});
            for (int i = 0; i < LANES; i++) begin
                logic [3:0] c;
                c = t_p[i];
                check($sformatf("code %0d", i), {60'd0, c}, {60'd0, want_codes[i][3:0]});
            end
        end
        $fclose(fd);
        $display("ENC_SHARE_SR %0d blocks, %0d checks, %0d failures", blocks, checks, errors);
        if (errors == 0) $display(" PASS: enc_share stochastic two streams, %0d checks, 0 failures", checks);
        else $display("FAIL: enc_share stochastic, %0d failures", errors);
        $finish;
    end
endmodule
