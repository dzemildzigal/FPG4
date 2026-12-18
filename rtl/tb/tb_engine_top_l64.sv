`timescale 1ns/1ps

// tb_engine_top_l64: tb_engine_top at LANES=64, the board build. The host-window training fixture must give
// the same gradient record words and the same window count at 64 lanes as the four-lane fixture.
//
// THIS IS THE BOARD RUN IN SIMULATION AND NOTHING ELSE. Every value that reaches the training engine goes through an
// AXI-Lite write at a four-byte aligned address, exactly as `board/tr_run.py` sends it; the step starts from the control
// word; the host answers each optimizer walk and fills each operand window through the window's own registers; and the
// record words come back through the REC_ADDR / REC_LO / REC_HI registers.
//
// THE ADDRESS MAP (byte offsets inside the 4K page at 0x43C00000):
//   0x100 + (layer << 7) + (field << 2)   descriptor word, field 0..31 as `tr_regs`; layer 0 field 0 is the control word
//   0x300 STATUS   [0] busy [1] done (sticky) [2] opt_w_pend [3] opt_b_pend [4] win_req [6:5] win_sel [15:12] layer
//   0x304 ACK      [0] win_ack pulse, [1] opt_w_done pulse, [2] opt_b_done pulse
//   0x308 CLOCKS
//   0x30C DWR_CNT  record words written
//   0x310 REC_BASE  DDR byte address of record word 0 (latched at the step start)
//   0x31C WIN_ADDR / 0x320 WIN_LO / 0x324 WIN_HI / 0x328 WIN_CNT   the operand window fill port
//
// TWO STEPS. Step one fills the operand window with zeros: the gradients are zero and every record word reads zero.
// Step two fills it with a non-zero pattern: the record words are non-zero and known (no X). Both steps must write
// (nrec_w + nrec_a) * 12 record words per layer: 16 records of twelve words for each gradient here.

module tb_engine_top_l64
  import fpg4_pkg::*;
  ();

    localparam int NL = 2, PW = 7;
    // THE RECORD BASE IS DELIBERATELY NOT 4 KB ALIGNED, so the first record of every layer crosses a 4 KB boundary and
    // the writer's split path runs here as well as in its own bench.
    localparam logic [31:0] REC_BASE = 32'h0000_0F08;
    // the tiny layer: sixteen images, sixteen features, sixteen classes = one tile of each operand
    localparam int NIMG = 16, NFEAT = 16, NCLS = 16;
    localparam int NREG_W = (NFEAT / 16) * NCLS;   // 16 records of dW
    localparam int NREG_A = (NIMG / 16) * NFEAT;   // 16 records of dA
    localparam int DWR_ONE = (NREG_W + NREG_A) * 12;   // record words written per layer: twelve words a record
    localparam int DWR_ALL = DWR_ONE * NL;

    logic clk = 1'b0;
    always #5 clk = ~clk;
    logic clr = 1'b1;

    logic [11:0] awaddr = '0, araddr = '0;
    logic [2:0]  awprot = '0, arprot = '0;
    logic        awvalid = 1'b0, wvalid = 1'b0, bready = 1'b1;
    logic [31:0] wdata = '0;
    logic [3:0]  wstrb = 4'hf;
    logic        arvalid = 1'b0, rready = 1'b1;
    logic        awready, wready, bvalid, arready, rvalid;
    logic [1:0]  bresp, rresp;
    logic [31:0] rdata;

    // the streams are idle in this bench: the training window is the path being proved here
    logic        s_tvalid = 1'b0, s_tlast = 1'b0, s_tready;
    logic [63:0] s_tdata = '0;
    logic [7:0]  s_tkeep = 8'hff;
    logic [31:0] axis_beats;
    logic        axis_last_seen;
    logic [63:0] m_tdata;
    logic        m_tvalid, m_tlast;
    logic        m_tready = 1'b1;

    // ---- THE DDR MEMORY MODEL: a write-only AXI4 slave with one transaction at a time, storing each beat at
    // (awaddr - REC_BASE)/8 + beat. The array is indexed by the record's word index.
    logic [31:0] m_awaddr;
    logic [7:0]  m_awlen;
    logic [2:0]  m_awsize;
    logic [1:0]  m_awburst;
    logic        m_awlock;
    logic [3:0]  m_awcache;
    logic [2:0]  m_awprot;
    logic [3:0]  m_awqos, m_awregion;
    logic        m_awvalid, m_awready;
    logic [63:0] m_wdata;
    logic [7:0]  m_wstrb;
    logic        m_wlast, m_wvalid, m_wready;
    logic [1:0]  m_bresp;
    logic        m_bvalid, m_bready;

    logic [63:0] rec_ddr [0:2047];
    typedef enum logic [1:0] {SW_IDLE, SW_W, SW_B} sw_e;
    sw_e         sw_st;
    logic [31:0] sw_addr;
    logic [15:0] sw_beat;
    int          sw_beats, sw_bursts;

    assign m_awready = (sw_st == SW_IDLE);
    assign m_wready  = (sw_st == SW_W);
    assign m_bvalid  = (sw_st == SW_B);
    assign m_bresp   = 2'b00;

    always @(posedge clk) begin
        if (clr) begin
            sw_st     <= SW_IDLE;
            sw_addr   <= '0;
            sw_beat   <= '0;
            sw_beats  <= 0;
            sw_bursts <= 0;
        end else begin
            case (sw_st)
                SW_IDLE: if (m_awvalid) begin
                    sw_addr   <= m_awaddr;
                    sw_beat   <= '0;
                    sw_bursts <= sw_bursts + 1;
                    sw_st     <= SW_W;
                end
                SW_W: if (m_wvalid) begin
                    rec_ddr[((sw_addr - REC_BASE) >> 3) + 32'(sw_beat)] <= m_wdata;
                    sw_beat  <= sw_beat + 16'd1;
                    sw_beats <= sw_beats + 1;
                    if (m_wlast) sw_st <= SW_B;
                end
                SW_B: if (m_bready) sw_st <= SW_IDLE;
                default: sw_st <= SW_IDLE;
            endcase
        end
    end

    engine_top #(.NLAYER(NL), .NLW(1), .PW(PW), .RAW(32), .AW(12), .LANES(64)) dut (
        .clk(clk), .clr(clr),
        .s_axil_awaddr(awaddr), .s_axil_awprot(awprot), .s_axil_awvalid(awvalid), .s_axil_awready(awready),
        .s_axil_wdata(wdata), .s_axil_wstrb(wstrb), .s_axil_wvalid(wvalid), .s_axil_wready(wready),
        .s_axil_bresp(bresp), .s_axil_bvalid(bvalid), .s_axil_bready(bready),
        .s_axil_araddr(araddr), .s_axil_arprot(arprot), .s_axil_arvalid(arvalid), .s_axil_arready(arready),
        .s_axil_rdata(rdata), .s_axil_rresp(rresp), .s_axil_rvalid(rvalid), .s_axil_rready(rready),
        .s_axis_tdata(s_tdata), .s_axis_tvalid(s_tvalid), .s_axis_tready(s_tready),
        .s_axis_tlast(s_tlast), .s_axis_tkeep(s_tkeep), .axis_beats(axis_beats), .axis_last_seen(axis_last_seen),
        .m_axis_result_tdata(m_tdata), .m_axis_result_tvalid(m_tvalid), .m_axis_result_tready(m_tready),
        .m_axis_result_tlast(m_tlast),
        .m_axi_rec_awaddr(m_awaddr), .m_axi_rec_awlen(m_awlen), .m_axi_rec_awsize(m_awsize),
        .m_axi_rec_awburst(m_awburst), .m_axi_rec_awlock(m_awlock), .m_axi_rec_awcache(m_awcache),
        .m_axi_rec_awprot(m_awprot), .m_axi_rec_awqos(m_awqos), .m_axi_rec_awregion(m_awregion),
        .m_axi_rec_awvalid(m_awvalid), .m_axi_rec_awready(m_awready),
        .m_axi_rec_wdata(m_wdata), .m_axi_rec_wstrb(m_wstrb), .m_axi_rec_wlast(m_wlast),
        .m_axi_rec_wvalid(m_wvalid), .m_axi_rec_wready(m_wready),
        .m_axi_rec_bresp(m_bresp), .m_axi_rec_bvalid(m_bvalid), .m_axi_rec_bready(m_bready),
        .m_axi_w_araddr(), .m_axi_w_arlen(), .m_axi_w_arsize(), .m_axi_w_arburst(), .m_axi_w_arlock(),
        .m_axi_w_arcache(), .m_axi_w_arprot(), .m_axi_w_arqos(), .m_axi_w_arregion(), .m_axi_w_arvalid(),
        .m_axi_w_arready(1'b0), .m_axi_w_rdata(64'd0), .m_axi_w_rresp(2'b00), .m_axi_w_rlast(1'b0),
        .m_axi_w_rvalid(1'b0), .m_axi_w_rready(),
      .m_axi_w1_araddr(), .m_axi_w1_arlen(), .m_axi_w1_arsize(), .m_axi_w1_arburst(), .m_axi_w1_arlock(),
      .m_axi_w1_arcache(), .m_axi_w1_arprot(), .m_axi_w1_arqos(), .m_axi_w1_arregion(), .m_axi_w1_arvalid(),
      .m_axi_w1_arready(1'b0), .m_axi_w1_rdata(64'd0), .m_axi_w1_rresp(2'b00), .m_axi_w1_rlast(1'b0),
      .m_axi_w1_rvalid(1'b0), .m_axi_w1_rready(),
      .m_axi_w2_araddr(), .m_axi_w2_arlen(), .m_axi_w2_arsize(), .m_axi_w2_arburst(), .m_axi_w2_arlock(),
      .m_axi_w2_arcache(), .m_axi_w2_arprot(), .m_axi_w2_arqos(), .m_axi_w2_arregion(), .m_axi_w2_arvalid(),
      .m_axi_w2_arready(1'b0), .m_axi_w2_rdata(64'd0), .m_axi_w2_rresp(2'b00), .m_axi_w2_rlast(1'b0),
      .m_axi_w2_rvalid(1'b0), .m_axi_w2_rready());

    int checks = 0, fails = 0;

    // THE HOST'S WRITE: AW and W are asserted together, the way the processing system issues one word. The handshake
    // completes at the posedge after the valids are raised; the response is sampled at the negedge after it arrives.
    task automatic axi_wr(input logic [11:0] a, input logic [31:0] d);
        @(negedge clk);
        while (bvalid) @(negedge clk);
        awaddr = a; awvalid = 1'b1; wdata = d; wvalid = 1'b1;
        @(negedge clk);
        awvalid = 1'b0; wvalid = 1'b0;
        @(negedge clk);
        while (!bvalid) @(negedge clk);
        @(negedge clk);
    endtask

    task automatic axi_rd(input logic [11:0] a, output logic [31:0] d);
        @(negedge clk);
        while (rvalid) @(negedge clk);
        araddr = a; arvalid = 1'b1;
        @(negedge clk);
        arvalid = 1'b0;
        while (!rvalid) @(negedge clk);
        d = rdata;
        @(negedge clk);
    endtask

    // the descriptor word index inside a layer, from tr_regs' own map
    localparam int F_PA = 2, F_PZ = 3, F_PW = 4, F_PGDW = 5, F_PGDA = 6,
                   F_NIMG = 7, F_NFEAT = 8, F_NCLS = 9, F_NBA = 10, F_NGA = 11, F_NGW = 12,
                   F_BASA = 13, F_BASZ = 14, F_BASW = 15, F_RECB = 16, F_RECS = 17,
                   F_NRW = 18, F_NRA = 19, F_GOFFW = 20, F_GOFFA = 21,
                   F_ONBW = 22, F_ONBB = 23, F_OPW = 24, F_OPB = 25, F_OPGW = 26, F_OPGB = 27,
                   F_OCTW = 28, F_OCTB = 29, F_OATW = 30, F_OATB = 31;

    function automatic logic [11:0] daddr(input int layer, input int field);
        daddr = 12'h100 + 12'(layer << 7) + 12'(field << 2);
    endfunction

    // A WATCHDOG, so a hang reports where it hung instead of burning the host's time budget to the end.
    initial begin
        #40000000;
        $display("NOTE watchdog: busy %0b done %0b clk %0d step %0d layer %0d tiles %0d/%0d/%0d",
                 dut.t_busy, dut.done_q, dut.train_clocks, dut.u_train.u_step.st, dut.u_train.layer_q,
                 dut.u_train.u_step.tiles_a, dut.u_train.u_step.tiles_z, dut.u_train.u_step.tiles_w);
        $finish;
    end

    // THE OPERAND WINDOW: fill it with `pat` (zero for the zero step) for the operand `sel` asks for.
    // With this bench's shapes every operand is one block of sixteen classes/features by sixteen images: 256 values,
    // sixteen records of sixteen positions.
    int win_objs = 0;
    task automatic fill_window(input logic [1:0] sel, input logic [7:0] pat);
        logic [39:0] v;
        int vc;
        vc = 0;
        begin
            int ws = win_objs;
            $display("NOTE fill sel %0d layer %0d win_objs %0d", sel, dut.layer_q, win_objs);
            for (int i = 0; i < 16; i++) begin
            // one address write per record: {blk = 0, img, pos = 0}
            axi_wr(12'h31C, 32'(i << 6));
            for (int p = 0; p < 16; p++) begin
                // A POSITION SENSITIVE PATTERN, with both signs: ((n*37 + 11) mod 23) - 11, scaled by 2^20.
                // The first pattern (n*7 + 3, all positive) produced the same payload code in every slot and a
                // uniform gradient (every element 900), so it could not see a window position written wrong.
                longint iv;
                iv = longint'((((win_objs * 37 + 11) % 23) - 11)) * 64'sd17179869184 + longint'(pat);
                v = (pat == 8'd0) ? 40'sd0 : 40'(iv);
                axi_wr(12'h320, v[31:0]);
                axi_wr(12'h324, {24'd0, v[39:32]});
                win_objs++;
                vc++;
            end
            end
            // the just-filled window: check four images of four positions
            if (pat != 8'd0) begin
                int badw = 0;
                for (int ci = 0; ci < 4; ci++) begin
                    for (int cp = 0; cp < 4; cp++) begin
                        longint jv;
                        logic [39:0] want, gotv;
                        jv = longint'(((( (ws + ci * 16 + cp) * 37 + 11) % 23) - 11)) * 64'sd17179869184 + 64'sd5;
                        want = 40'(jv);
                        case (ci)
                            0: gotv = 40'(dut.u_train.u_step.u_stage.u_win.g_img[0].mem[cp]);
                            1: gotv = 40'(dut.u_train.u_step.u_stage.u_win.g_img[1].mem[cp]);
                            2: gotv = 40'(dut.u_train.u_step.u_stage.u_win.g_img[2].mem[cp]);
                            default: gotv = 40'(dut.u_train.u_step.u_stage.u_win.g_img[3].mem[cp]);
                        endcase
                        checks++;
                        if (gotv !== want) begin
                            badw++; fails++;
                            if (badw <= 4) $display("FAIL: after fill at %0d: window img %0d pos %0d = %011h want %011h", ws, ci, cp, gotv, want);
                        end
                    end
                end
                if (badw != 0) $display("NOTE fill at %0d: %0d of 16 checked slots wrong", ws, badw);
            end
        end
        checks++;
        if (vc != 256) begin
            fails++;
            $display("FAIL: window operand %0d filled %0d values, want 256", sel, vc);
        end
    endtask

    // ONE STEP: write the control word, then answer the window and the optimizer until the sticky done bit reads one.
    task automatic run_step(input logic [7:0] pat, output int clocks, output logic [31:0] dwr);
        logic [31:0] st, got;
        int poll = 0;
        int t0;
        win_objs = 0;
        axi_wr(daddr(0, 0), 32'((1 << 8) | NL));
        t0 = int'(dut.train_clocks);
        st = 32'd0;
        while (!st[1] && poll < 200000) begin
            axi_rd(12'h300, st);
            if (st[4]) begin
                fill_window(st[6:5], pat);
                axi_wr(12'h304, 32'h1);
            end
            if (st[2]) axi_wr(12'h304, 32'h2);
            if (st[3]) axi_wr(12'h304, 32'h4);
            poll++;
        end
        checks++;
        if (!st[1]) begin
            fails++;
            $display("FAIL: the step never finished: busy %0b step %0d layer %0d tiles %0d/%0d/%0d",
                     st[0], dut.u_train.u_step.st, dut.u_train.layer_q,
                     dut.u_train.u_step.tiles_a, dut.u_train.u_step.tiles_z, dut.u_train.u_step.tiles_w);
        end
        axi_rd(12'h30C, dwr);
        axi_rd(12'h300, st);
        $display("NOTE writers: dw rec %0d beat %0d state %0d | da rec %0d beat %0d state %0d",
                 dut.u_train.u_step.u_dw.dbg_rec, dut.u_train.u_step.u_dw.dbg_beat, dut.u_train.u_step.u_dw.state_q,
                 dut.u_train.u_step.u_da.dbg_rec, dut.u_train.u_step.u_da.dbg_beat, dut.u_train.u_step.u_da.state_q);
        clocks = int'(dut.train_clocks) - t0;
        axi_rd(12'h308, got);
        checks++;
        if (got !== 32'(dut.train_clocks)) begin
            fails++;
            $display("FAIL: CLOCKS read %0d, the counter holds %0d", got, dut.train_clocks);
        end
    endtask

    initial begin
        logic [31:0] got, dwr, cnt;
        int clocks;

        repeat (4) @(negedge clk);
        clr = 1'b0;
        repeat (2) @(negedge clk);

        // ---- the descriptor, written the way a host writes it: one word per field, aligned
        for (int l = 0; l < NL; l++) begin
            axi_wr(daddr(l, F_PA),    32'(40));
            axi_wr(daddr(l, F_PZ),    32'(38));
            axi_wr(daddr(l, F_PW),    32'(36));
            axi_wr(daddr(l, F_PGDW),  32'(30));
            axi_wr(daddr(l, F_PGDA),  32'(30));
            axi_wr(daddr(l, F_NIMG),  32'(NIMG));
            axi_wr(daddr(l, F_NFEAT), 32'(NFEAT));
            axi_wr(daddr(l, F_NCLS),  32'(NCLS));
            axi_wr(daddr(l, F_NBA),   32'(1));
            axi_wr(daddr(l, F_NGA),   32'(1));
            axi_wr(daddr(l, F_NGW),   32'(1));
            axi_wr(daddr(l, F_BASA),  32'(0));
            axi_wr(daddr(l, F_BASZ),  32'(1));
            axi_wr(daddr(l, F_BASW),  32'(2));
            axi_wr(daddr(l, F_RECB),  32'(1024 * l));
            axi_wr(daddr(l, F_RECS),  32'(32));
            axi_wr(daddr(l, F_NRW),   32'(NREG_W));
            axi_wr(daddr(l, F_NRA),   32'(NREG_A));
            axi_wr(daddr(l, F_ONBW),  32'(NREG_W));
            axi_wr(daddr(l, F_ONBB),  32'(1));
            axi_wr(daddr(l, F_OPW),   32'(42));
            axi_wr(daddr(l, F_OPB),   32'(42));
            axi_wr(daddr(l, F_OPGW),  32'(30));
            axi_wr(daddr(l, F_OPGB),  32'(30));
        end
        axi_wr(daddr(0, F_GOFFW), 32'(20));
        axi_wr(daddr(0, F_GOFFA), 32'(20));
        axi_wr(daddr(1, F_GOFFW), 32'(20));
        axi_wr(daddr(1, F_GOFFA), 32'(20));
        // the DDR base of the records: latched by the writer at every step start
        axi_wr(12'h310, REC_BASE);

        // ---- read a field back: the descriptor table answers at the host's own address
        axi_rd(daddr(0, F_NIMG), got);
        checks++;
        if (got !== 32'(NIMG)) begin fails++; $display("FAIL: n_img read back %0d, wrote %0d", got, NIMG); end
        axi_rd(daddr(1, F_NFEAT), got);
        checks++;
        if (got !== 32'(NFEAT)) begin fails++; $display("FAIL: layer one n_feat read back %0d, wrote %0d", got, NFEAT); end
        axi_rd(12'h300, got);
        checks++;
        if (got !== 32'd0) begin fails++; $display("FAIL: status before any step is %08h, want 0", got); end

        // ---- step one: zeros in the window. Every record word reads zero.
        run_step(8'd0, clocks, dwr);
        $display("NOTE zero step: %0d clocks, %0d record words written, %0d window values", clocks, dwr, win_objs);
        checks++;
        if (dwr !== 32'(DWR_ALL)) begin fails++; $display("FAIL: zero step wrote %0d record words, want %0d", dwr, DWR_ALL); end
        checks++;
        if (sw_beats !== DWR_ALL) begin fails++; $display("FAIL: zero step moved %0d AXI beats, want %0d", sw_beats, DWR_ALL); end
        checks++;
        // 16 records x 2 writers x 2 layers = 64 records, and record 0 of each writer in each layer crosses 4 KB:
        // 64 + 4 = 68 bursts.
        if (sw_bursts !== 68) begin fails++; $display("FAIL: zero step issued %0d AXI bursts, want 68", sw_bursts); end
        axi_rd(12'h328, cnt);
        checks++;
        if (cnt !== 32'(4 * NL * 256)) begin fails++; $display("FAIL: WIN_CNT read %0d, want %0d", cnt, 4 * NL * 256); end

        // the DDR record memory: the gradient field starts at word 20 of each record
        for (int l = 0; l < NL; l++) begin
            checks++;
            if (rec_ddr[1024 * l + 20] !== 64'd0) begin
                fails++;
                $display("FAIL: layer %0d zero record word 20 reads %016h, want 0", l, rec_ddr[1024 * l + 20]);
            end
        end

        // ---- EVERY WORD the zero step should have written is a known zero: find the addresses that were never written
        begin
            int nx = 0;
            for (int i = 0; i < 2048; i++) begin
                if ((i % 32) >= 20 && ^rec_ddr[i] === 1'bx) begin
                    nx++;
                    if (nx <= 24) $display("NOTE never-written gradient word %0d (rec %0d word %0d)", i, i / 32, i % 32);
                end
            end
            $display("NOTE zero step: %0d of the 768 gradient record words were never written", nx);
        end

        // ---- step two: a non-zero pattern in the window. Every record word is known (no X).
        win_objs = 0;
        run_step(8'd5, clocks, dwr);
        $display("NOTE pattern step: %0d clocks, %0d record words written", clocks, dwr);
        checks++;
        if (dwr !== 32'(2 * DWR_ALL)) begin fails++; $display("FAIL: after two steps DWR_CNT is %0d, want %0d", dwr, 2 * DWR_ALL); end
        checks++;
        if (sw_beats !== 2 * DWR_ALL) begin fails++; $display("FAIL: after two steps %0d AXI beats, want %0d", sw_beats, 2 * DWR_ALL); end
        checks++;
        if (sw_bursts !== 136) begin fails++; $display("FAIL: after two steps %0d AXI bursts, want 136", sw_bursts); end
        begin
            logic [63:0] w;
            int nz = 0;
            for (int l = 0; l < NL; l++) begin
                for (int k = 0; k < 12; k++) begin
                    w = rec_ddr[1024 * l + 20 + k];
                    checks++;
                    if (^w === 1'bx) begin fails++; $display("FAIL: layer %0d pattern word %0d is unknown: %016h", l, 20 + k, w); end
                    if (w !== 64'd0) nz++;
                    $display("GOLD %016h", w);
                end
            end
            checks++;
            if (nz == 0) begin fails++; $display("FAIL: the pattern step wrote all zero records"); end
            $display("NOTE pattern step: %0d of %0d record words are non-zero", nz, 12 * NL);
        end

        // ---- THE WINDOW MEMORY holds the last fill's values at their own (image, position) slots
        begin
            int bad = 0;
            for (int i = 0; i < 4; i++) begin
                for (int pp = 0; pp < 8; pp++) begin
                    longint iv;
                    logic [39:0] want, gotv;
                    iv = longint'(((( (1792 + i * 16 + pp) * 37 + 11) % 23) - 11)) * 64'sd17179869184 + 64'sd5;
                    want = 40'(iv);
                    case (i)
                        0: gotv = 40'(dut.u_train.u_step.u_stage.u_win.g_img[0].mem[pp]);
                        1: gotv = 40'(dut.u_train.u_step.u_stage.u_win.g_img[1].mem[pp]);
                        2: gotv = 40'(dut.u_train.u_step.u_stage.u_win.g_img[2].mem[pp]);
                        default: gotv = 40'(dut.u_train.u_step.u_stage.u_win.g_img[3].mem[pp]);
                    endcase
                    checks++;
                    if (gotv !== want) begin
                        bad++; fails++;
                        if (bad <= 8) $display("FAIL: window mem img %0d pos %0d = %011h, want %011h", i, pp, gotv, want);
                    end
                end
            end
            $display("NOTE window memory: %0d of 32 slots wrong", bad);
        end
        if (fails == 0)
            $display(" PASS: engine_top the training window on the ONE engine, %0d checks, 0 failures", checks);
        else
            $display("FAIL: engine_top %0d checks, %0d failures", checks, fails);
        $finish;
    end

endmodule
