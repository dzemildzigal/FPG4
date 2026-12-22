`timescale 1ns/1ps
// tb_stream_path: packed 8+1 weight beats -> loader -> lane-private window -> forward_seq -> lanes -> acc_store.
// Shape LANES=4, kb=4, n=32 (two 16-output supergroups), m=3 images.
// All scales are code 1 (N=5, exponent 0); payloads are constant within a block, so one block sum is
// 400 * MAG[a] * MAG[w] at p_exp=0 (16 payload products, two mutiplies by N=5, alignment shift zero).
module tb_stream_path;
    import fpg4_pkg::*;
    localparam int LANES = 4;
    localparam int AW    = 10;
    localparam int KB    = 4;
    localparam int NC    = 32;
    localparam int MC    = 3;
    localparam int NTILES = 2 * KB;          // 2 supergroups of 16 outputs
    localparam int NREC   = NTILES * 16;

    logic clk = 1'b0;
    always #5 clk = ~clk;
    logic clr = 1'b1;

    // ------------------------------ loader + window + activation model
    logic start = 1'b0;
    logic [31:0] n_tiles = 32'(NTILES);
    logic [7:0]  kb_count = 8'(KB);
    logic beat_valid = 1'b0, beat_ready;
    logic [63:0] beat_data = 64'd0;
    logic wr_en[LANES];
    logic [8:0] wr_addr[LANES];
    logic [71:0] wr_data[LANES];
    logic wl_busy, wl_done;
    logic [31:0] wl_recs, wl_tiles, wl_beats, wl_super;
    logic wl_free0, wl_free1;

    weight_loader #(.LANES(LANES), .AW(9)) u_loader (
        .clk(clk), .clr(clr), .start(start), .n_tiles(n_tiles), .kb_count(kb_count), .buf_release(1'b0),
        .beat_valid(beat_valid), .beat_ready(beat_ready), .beat_data(beat_data),
        .wr_en(wr_en), .wr_addr(wr_addr), .wr_data(wr_data),
        .busy(wl_busy), .done(wl_done), .recs_written(wl_recs), .tiles_done(wl_tiles), .beats_in(wl_beats),
        .super_loaded(wl_super), .buf_free0(wl_free0), .buf_free1(wl_free1));

    // ------------------------------ forward_seq
    logic seq_start = 1'b0;
    logic rd_en;
    logic [AW-1:0] rd_addr_a;
    logic [AW-1:0] rd_addr_w[LANES];
    payload_t rd_block_a[BLOCK];
    payload_t rd_block_w[LANES][BLOCK];
    scale_t rd_scale_a;
    scale_t rd_scale_w[LANES];
    logic lane_clr, lane_valid, lane_last;
    logic acc_last_w;
    logic lane_last_acc;
    payload_t ia[LANES][BLOCK], iw[LANES][BLOCK];
    scale_t sc_a[LANES], sc_w[LANES];
    logic acc_we;
    logic [AW-1:0] acc_addr;
    logic seq_busy, seq_done;
    logic [7:0] seq_fires;
    logic [2:0] seq_phase;
    logic super_done;

    forward_seq #(.LANES(LANES), .AW(AW)) u_seq (
        .clk(clk), .clr(clr), .start(seq_start), .kb_count(8'(KB)), .n_count(8'(NC)), .m_count(8'(MC)),
        .ac_base('0), .wc_base('0), .w_swap(1'b0), .w_stream(1'b1), .wbuf_loaded(32'hFFFF_FFFF), .w_nst_in('0),
        .st_mode(1'b0), .ac_blk_st('0), .ac_row_st('0), .w_blk_st('0), .w_col_st('0),
        .ac_grp_st('0), .w_grp_st('0),
        .rd_en(rd_en), .rd_addr_a(rd_addr_a), .rd_addr_w(rd_addr_w),
        .rd_block_a(rd_block_a), .rd_scale_a(rd_scale_a),
        .rd_block_w(rd_block_w), .rd_scale_w(rd_scale_w),
        .lane_clr(lane_clr), .lane_valid(lane_valid), .lane_last(lane_last),
        .ia(ia), .iw(iw), .sc_a(sc_a), .sc_w(sc_w),
        .acc_last(acc_last_w), .acc_we(acc_we), .acc_addr(acc_addr), .acc_base('0),
        .busy(seq_busy), .done(seq_done), .fires(seq_fires), .phase(seq_phase), .super_done(super_done));

    // ------------------------------ lane window reads
    logic [8:0] win_addr[LANES];
    logic [71:0] win_data[LANES];
    always_comb for (int k = 0; k < LANES; k++) win_addr[k] = rd_addr_w[k][8:0];
    weight_window #(.LANES(LANES), .AW(9)) u_win (
        .clk(clk), .wr_en(wr_en), .wr_addr(wr_addr), .wr_data(wr_data),
        .rd_en(rd_en), .rd_addr(win_addr), .rd_data(win_data));
    always_comb begin
        for (int k = 0; k < LANES; k++) begin
            for (int i = 0; i < BLOCK; i++) rd_block_w[k][i] = payload_t'(win_data[k][i*4 +: 4]);
            rd_scale_w[k] = scale_t'(win_data[k][64 +: 8]);
        end
    end

    // ------------------------------ activation memory model: one clock latency
    function automatic logic [63:0] rep4(input logic [3:0] c);
        logic [63:0] w;
        for (int i = 0; i < 16; i++) w[i*4 +: 4] = c;
        rep4 = w;
    endfunction
    function automatic logic [3:0] mag(input logic [2:0] c);
        case (c)
            3'd0: mag = 4'd0; 3'd1: mag = 4'd1; 3'd2: mag = 4'd2; 3'd3: mag = 4'd3;
            3'd4: mag = 4'd4; 3'd5: mag = 4'd6; 3'd6: mag = 4'd8; default: mag = 4'd12;
        endcase
    endfunction
    function automatic logic [1:0] acode(input int addr);
        int m, kb, v;
        m = addr / KB;
        kb = addr % KB;
        v = 1 + ((m + kb) % 3);
        acode = 2'(v);
    endfunction
    logic [AW-1:0] a_addr_q;
    always_ff @(posedge clk) begin
        if (rd_en) begin
            a_addr_q <= rd_addr_a;
            for (int i = 0; i < BLOCK; i++) rd_block_a[i] <= payload_t'(acode(int'(rd_addr_a)));
            rd_scale_a <= scale_t'(8'd1);
        end
    end

    // ------------------------------ lanes and accumulator store
    logic signed [ACC_W-1:0] lane_acc[LANES];
    logic lane_valid_o;
    logic ovf[LANES], nan[LANES];
    lane_array #(.FMT(SCALE_UE6M2), .LANES(LANES)) u_lanes (
        .clk(clk), .clr(lane_clr), .in_valid(lane_valid), .in_last(lane_last),
        .ia(ia), .iw(iw), .sc_a(sc_a), .sc_w(sc_w), .p_exp(9'sd0),
        .acc(lane_acc), .ovf(ovf), .nan(nan), .acc_valid(lane_valid_o), .acc_last(lane_last_acc));
    assign acc_last_w = lane_last_acc;
    logic acc_rd_en = 1'b0;
    logic [AW-1:0] acc_rd_addr = '0;
    logic signed [ACC_W-1:0] acc_rd_data[LANES];
    acc_store #(.AW(AW), .LANES(LANES), .DEPTH(256)) u_acc (
        .clk(clk), .wr_en(acc_we), .wr_addr(acc_addr), .wr_data(lane_acc),
        .rd_en(acc_rd_en), .rd_addr(acc_rd_addr), .rd_data(acc_rd_data));

    int checks = 0, fails = 0;
    task automatic chk(input logic c, input string msg);
        checks++;
        if (!c) begin fails++; $display("FAIL: %s", msg); end
    endtask

    task automatic send_beat(input logic [63:0] d);
        begin
            beat_valid = 1'b1; beat_data = d;
            @(posedge clk);
            while (!beat_ready) @(posedge clk);
            @(negedge clk);
            beat_valid = 1'b0;
        end
    endtask

    function automatic logic [3:0] wcode(input int n, input int kb);
        wcode = 4'(2 + ((n + kb) % 3));
    endfunction

    int busy_cycles;
    always @(posedge clk) if (seq_busy) busy_cycles <= busy_cycles + 1;

    initial begin
        repeat (3) @(posedge clk);
        @(negedge clk); clr = 1'b0;
        @(negedge clk); start = 1'b1;
        @(negedge clk); start = 1'b0;

        // Send NREC records: tile t=bo*kb_count+kb, row r = n within supergroup.
        begin
            int t, r, kb, bo, n, idx, j;
            logic [63:0] sw;
            idx = 0;
            t = 0;
            while (t < NTILES) begin
                kb = t % KB;
                bo = t / KB;
                r = 0;
                while (r < 16) begin
                    // groups of 8 records
                    sw = 64'd0;
                    for (j = 0; j < 8; j++) begin
                        n = bo * 16 + r + j;
                        send_beat(rep4(wcode(n, kb)));
                        sw[8*j +: 8] = 8'd1;
                    end
                    send_beat(sw);
                    r += 8;
                    idx += 8;
                end
                t += 1;
            end
        end
        repeat (20) @(posedge clk);
        chk(wl_recs == 32'(NREC), $sformatf("loader wrote %0d records, want %0d", wl_recs, NREC));
        chk(wl_super == 32'd2, $sformatf("loader supergroups %0d", wl_super));

        // Start the streamed walk.
        @(negedge clk);
        busy_cycles = 0;
        seq_start = 1'b1;
        @(negedge clk);
        seq_start = 1'b0;
        while (!seq_done) @(posedge clk);
        repeat (2) @(posedge clk);
        chk(seq_fires == 8'(8 * MC * KB), $sformatf("fires %0d", seq_fires));
        // One start clock, one block-fill clock, seven lane-marker clocks and one done clock.
        chk(busy_cycles == 8 * MC * KB + 8, $sformatf("clocks %0d, want %0d", busy_cycles, 8 * MC * KB + 8));

        // Read every accumulator word and compare against the MAG formula.
        for (int m = 0; m < MC; m++) begin
            for (int g = 0; g < NC / LANES; g++) begin
                @(negedge clk);
                acc_rd_addr = AW'(m * (NC / LANES) + g);
                acc_rd_en = 1'b1;
                @(negedge clk);
                acc_rd_en = 1'b0;
                for (int k = 0; k < LANES; k++) begin
                    int n, want;
                    n = g * LANES + k;
                    want = 0;
                    for (int kb = 0; kb < KB; kb++) begin
                        int a, w;
                        a = int'(mag(3'(acode(m * KB + kb))));
                        w = int'(mag(wcode(n, kb)));
                        want += 400 * a * w;
                    end
                    chk($signed(acc_rd_data[k]) === ACC_W'(want),
                        $sformatf("m%0d n%0d got %0d want %0d", m, n, $signed(acc_rd_data[k]), want));
                end
            end
        end

        if (fails == 0) $display(" PASS: stream_path %0d checks", checks);
        else $display("FAIL: stream_path %0d failures of %0d", fails, checks);
        $finish;
    end
endmodule
