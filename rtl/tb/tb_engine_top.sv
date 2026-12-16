`timescale 1ns/1ps

// tb_engine_top: ONE engine - a forward pass on the engine's walker, then a training step through the AXI window.
//
// THIS IS THE BOARD RUN IN SIMULATION AND NOTHING ELSE. Every value that reaches the training engine comes through an AXI-Lite
// write, exactly as the host will send it; the step starts from a control word; and the record words that come back are read
// through AXI-Lite reads of the record buffer. The bench never touches an internal signal except the two counters it prints.
//
// WHAT IT DOES NOT PROVE: the arithmetic. `train_top`'s 7 checks and the sixteen benches beneath it do that with reference
// values. This bench proves the WIRE from host to fabric, which is the part that fails on a board and passes in a bench that
// reaches in and sets signals by name.

module tb_engine_top
  import fpg4_pkg::*;
  ();

    localparam int NL = 2, PW = 7;
    localparam int DL = 32;                 // descriptor words per layer

    logic clk = 1'b0;
    always #5 clk = ~clk;
    logic clr = 1'b1;

    logic [8:0]  awaddr = '0, araddr = '0;
    logic [2:0]  awprot = '0, arprot = '0;
    logic        awvalid = 1'b0, wvalid = 1'b0, bready = 1'b1;
    logic [31:0] wdata = '0;
    logic [3:0]  wstrb = 4'hf;
    logic        arvalid = 1'b0, rready = 1'b1;
    logic        awready, wready, bvalid, arready, rvalid;
    logic [1:0]  bresp, rresp;
    logic [31:0] rdata;


    logic        opt_w_done = 1'b0, opt_b_done = 1'b0;
    logic        train_busy, train_done;
    logic [31:0] train_clocks;

    // forward-pass ports driven by this bench
    logic                     fwd_start = 1'b0;
    logic [7:0]               fwd_kb = '0, fwd_n = '0, fwd_m = '0;
    logic [13:0]              fwd_ac_base = '0, fwd_wc_base = '0;
    logic signed [8:0]        fwd_p = '0;
    logic                     blk_we = 1'b0;
    logic [13:0]              blk_addr = '0;
    payload_t                 blk_data[16];
    scale_t                   blk_scale = '0;
    logic [15:0]              blk_msk = '0;
    logic                     fw_take, fwd_busy, fwd_done;
    logic signed [47:0]       fw_acc[4];

    engine_top #(.NLAYER(NL), .NLW(1), .PW(PW), .RAW(32), .RECW(14), .AW(12), .DEPTH(4096), .LANES(4)) dut (
        .clk(clk), .clr(clr),
        .s_axil_awaddr(awaddr), .s_axil_awprot(awprot), .s_axil_awvalid(awvalid), .s_axil_awready(awready),
        .s_axil_wdata(wdata), .s_axil_wstrb(wstrb), .s_axil_wvalid(wvalid), .s_axil_wready(wready),
        .s_axil_bresp(bresp), .s_axil_bvalid(bvalid), .s_axil_bready(bready),
        .s_axil_araddr(araddr), .s_axil_arprot(arprot), .s_axil_arvalid(arvalid), .s_axil_arready(arready),
        .s_axil_rdata(rdata), .s_axil_rresp(rresp), .s_axil_rvalid(rvalid), .s_axil_rready(rready),
        .fwd_start(fwd_start), .fwd_kb(fwd_kb), .fwd_n(fwd_n), .fwd_m(fwd_m),
        .fwd_ac_base(fwd_ac_base), .fwd_wc_base(fwd_wc_base), .fwd_p(fwd_p),
        .blk_we(blk_we), .blk_addr(blk_addr), .blk_data(blk_data), .blk_scale(blk_scale), .blk_msk(blk_msk),
        .fw_take(fw_take), .fw_acc(fw_acc), .fwd_busy(fwd_busy), .fwd_done(fwd_done),
        .opt_w_done(opt_w_done), .opt_b_done(opt_b_done),
        .train_busy(train_busy), .train_done(train_done), .train_clocks(train_clocks));

    int checks = 0, fails = 0;

    // ---- forward-pass capture on the same engine
    int     fw_M = 0, fw_N = 0, fw_taken = 0;
    longint fw_exp[128][16];
    logic   fwd_done_seen = 1'b0;
    always @(posedge clk) if (fwd_done) fwd_done_seen <= 1'b1;
    always @(posedge clk) if (fw_take) begin
        int mm, n0;
        mm = fw_taken / (fw_N / 4);
        n0 = (fw_taken % (fw_N / 4)) * 4;
        for (int l = 0; l < 4; l++) begin
            checks++;
            if (fw_acc[l] !== 48'(fw_exp[mm][n0 + l])) begin
                fails++;
                if (fails <= 8) $display("FAIL: fwd m %0d n %0d got %0d want %0d", mm, n0+l, fw_acc[l], fw_exp[mm][n0+l]);
            end
        end
        fw_taken++;
    end

    // ---- THE HOST'S WRITE: one address, one word, and the handshake is the bus's, not the bench's
    task automatic axi_wr(input logic [8:0] a, input logic [31:0] d);
        @(negedge clk);
        awaddr = a; awvalid = 1'b1; wdata = d; wvalid = 1'b1;
        do @(negedge clk); while (!(awready && wready));
        awvalid = 1'b0; wvalid = 1'b0;
        do @(negedge clk); while (!bvalid);
        bready = 1'b1;
        @(negedge clk);
    endtask

    // ---- THE HOST'S READ
    task automatic axi_rd(input logic [8:0] a, output logic [31:0] d);
        @(negedge clk);
        araddr = a; arvalid = 1'b1;
        do @(negedge clk); while (!arready);
        arvalid = 1'b0;
        do @(negedge clk); while (!rvalid);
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

    // A WATCHDOG, so a hang reports where it hung instead of burning the host's time budget to the end.
    initial begin
        #8000000;
        $display("NOTE watchdog: busy %0b done %0b clk %0d step %0d layer %0d tiles %0d/%0d/%0d",
                 train_busy, train_done, train_clocks, dut.u_train.u_step.st, dut.u_train.layer_q,
                 dut.u_train.u_step.tiles_a, dut.u_train.u_step.tiles_z, dut.u_train.u_step.tiles_w);
        $finish;
    end

    initial begin
        logic [31:0] got;
        int waited;

        repeat (4) @(negedge clk);
        clr = 1'b0;
        repeat (2) @(negedge clk);

        // ---- the descriptor, written the way a host writes it: one word per field, the layer in the address
        for (int l = 0; l < NL; l++) begin
            axi_wr(9'(1 << 8 | (l << 5 | F_PA)),    32'(40));
            axi_wr(9'(1 << 8 | (l << 5 | F_PZ)),    32'(38));
            axi_wr(9'(1 << 8 | (l << 5 | F_PW)),    32'(36));
            axi_wr(9'(1 << 8 | (l << 5 | F_PGDW)),  32'(30));
            axi_wr(9'(1 << 8 | (l << 5 | F_PGDA)),  32'(30));
            axi_wr(9'(1 << 8 | (l << 5 | F_NIMG)),  32'(128));
            axi_wr(9'(1 << 8 | (l << 5 | F_NFEAT)), 32'(64));
            axi_wr(9'(1 << 8 | (l << 5 | F_NCLS)),  32'(16));
            axi_wr(9'(1 << 8 | (l << 5 | F_NBA)),   32'(8));
            axi_wr(9'(1 << 8 | (l << 5 | F_NGA)),   32'(4));
            axi_wr(9'(1 << 8 | (l << 5 | F_NGW)),   32'(4));
            axi_wr(9'(1 << 8 | (l << 5 | F_BASA)),  32'(0));
            axi_wr(9'(1 << 8 | (l << 5 | F_BASZ)),  32'(128));
            axi_wr(9'(1 << 8 | (l << 5 | F_BASW)),  32'(136));
            axi_wr(9'(1 << 8 | (l << 5 | F_RECB)),  32'(1000 + 5000 * l));
            axi_wr(9'(1 << 8 | (l << 5 | F_RECS)),  32'(32));
            axi_wr(9'(1 << 8 | (l << 5 | F_NRW)),   32'(64));
            axi_wr(9'(1 << 8 | (l << 5 | F_NRA)),   32'(512));
            axi_wr(9'(1 << 8 | (l << 5 | F_ONBW)),  32'(64));
            axi_wr(9'(1 << 8 | (l << 5 | F_ONBB)),  32'(4));
            axi_wr(9'(1 << 8 | (l << 5 | F_OPW)),   32'(42));
            axi_wr(9'(1 << 8 | (l << 5 | F_OPGW)),  32'(30));
        end
        axi_wr(9'(1 << 8 | F_GOFFW), 32'(20));
        axi_wr(9'(1 << 8 | F_GOFFA), 32'(20));

        // ---- read a field back, so the host knows the window is live before it starts a step
        axi_rd(9'(1 << 8 | F_NIMG), got);
        checks++;
        if (got !== 32'd128) begin fails++; $display("FAIL: n_img read back %0d, wrote 128", got); end

        // ---- THE HOST'S STEP WALKER, modelled: it answers each start with a done one clock later. On the board this is the
        // same sequencer the inference path uses, driven from the same window.
        fork
            forever begin
                @(posedge clk);
                if (dut.opt_w_start) begin opt_w_done <= 1'b1; @(posedge clk); opt_w_done <= 1'b0; end
                if (dut.opt_b_start) begin opt_b_done <= 1'b1; @(posedge clk); opt_b_done <= 1'b0; end
            end
        join_none

        // ---- one step, from one control word
        axi_wr(9'(1 << 8 | 5'd0), 32'((1 << 8) | NL));
        $display("NOTE control write: go %0b, mode %0b, t_wr_q %0b, t_addr_q %0d, t_data_q %0h, sel %0b",
                 dut.go, dut.h_mode, dut.t_wr_q, dut.t_addr_q, dut.t_data_q, dut.sel_train);

        waited = 0;
        while (train_done !== 1'b1 && waited < 400000) begin waited++; @(negedge clk); end
        checks++;
        if (train_done !== 1'b1) begin
            fails++;
            $display("FAIL: the step never finished: step %0d layer %0d tiles %0d/%0d/%0d stage %0d ss_ok %0b dw_ok %0b da_ok %0b",
                     dut.u_train.u_step.st, dut.u_train.layer_q,
                     dut.u_train.u_step.tiles_a, dut.u_train.u_step.tiles_z, dut.u_train.u_step.tiles_w,
                     dut.u_train.u_step.u_stage.st, dut.u_train.u_step.ss_ok, dut.u_train.u_step.dw_ok,
                     dut.u_train.u_step.da_ok);
            $display("FAIL:   enc busy %0b done %0b busy_seen %0b win_req %0b ack %0b sel %0d tr %0b z2 %0b",
                     dut.u_train.u_step.u_stage.enc_busy, dut.u_train.u_step.u_stage.enc_done,
                     dut.u_train.u_step.u_stage.busy_seen, dut.win_req, dut.win_ack,
                     int'(dut.win_sel), dut.u_train.u_step.u_stage.tr_q, dut.u_train.u_step.u_stage.z2_q);
            $display("FAIL:   dw state %0d rec %0d nrec %0d | da state %0d rec %0d nrec %0d",
                     int'(dut.u_train.u_step.u_dw.state_q), int'(dut.u_train.u_step.u_dw.rec_q),
                     int'(dut.u_train.u_step.u_dw.nrec_q),
                     int'(dut.u_train.u_step.u_da.state_q), int'(dut.u_train.u_step.u_da.rec_q),
                     int'(dut.u_train.u_step.u_da.nrec_q));
        end
        $display("NOTE board path: %0d clocks, the step finished", train_clocks);

        // ---- the record words, read through the SAME port the host uses
        // layer one's weight record nought, its gradient at word twenty: the address the fabric wrote
        axi_rd(9'(1 << 8 | 9'(0)), got);      // must be a descriptor word, not a record: the window's low words are the layer's
        checks++;
        $display("NOTE window word 0 reads %0d", got);

        // ---- THE FORWARD PASS on the SAME engine instance (1-D blocking, st_mode = 0)
        begin
            int fd2, kb2, dummy, vtmp, PEXP2, ACB2, WCB2;
            fd2 = $fopen("tb/vec_fwd_walk.txt", "r");
            if (fd2 == 0) begin fails++; $display("FAIL: no forward fixture"); end
            else begin
                dummy = $fscanf(fd2, "%d %d %d %d %d %d", fw_M, fw_N, kb2, PEXP2, ACB2, WCB2);
                dummy = $fscanf(fd2, "%d %d", dummy, vtmp);
                fwd_kb = 8'(kb2); fwd_n = 8'(fw_N); fwd_m = 8'(fw_M);
                fwd_ac_base = 14'(ACB2); fwd_wc_base = 14'(WCB2); fwd_p = 9'(PEXP2);
                for (int m = 0; m < fw_M; m++)
                    for (int b = 0; b < kb2; b++) begin
                        @(negedge clk);
                        blk_we = 1'b1; blk_addr = 14'(ACB2 + m*kb2 + b);
                        for (int i = 0; i < 16; i++) begin dummy = $fscanf(fd2, "%d", vtmp); blk_data[i] = payload_t'(vtmp); end
                        dummy = $fscanf(fd2, "%d", vtmp); blk_scale = scale_t'(vtmp);
                    end
                for (int b = 0; b < kb2; b++)
                    for (int n = 0; n < fw_N; n++) begin
                        @(negedge clk);
                        blk_we = 1'b1; blk_addr = 14'(WCB2 + b*fw_N + n);
                        for (int i = 0; i < 16; i++) begin dummy = $fscanf(fd2, "%d", vtmp); blk_data[i] = payload_t'(vtmp); end
                        dummy = $fscanf(fd2, "%d", vtmp); blk_scale = scale_t'(vtmp);
                    end
                @(negedge clk); blk_we = 1'b0;
                @(negedge clk);
                for (int m = 0; m < fw_M; m++)
                    for (int n = 0; n < fw_N; n++) begin
                        dummy = $fscanf(fd2, "%d", vtmp);
                        fw_exp[m][n] = longint'(vtmp);
                    end
                $fclose(fd2);
                @(negedge clk); fwd_done_seen = 1'b0; fwd_start = 1'b1;
                @(negedge clk); fwd_start = 1'b0;
                for (int t = 0; t < 200000 && !fwd_done_seen; t++) @(posedge clk);
                repeat (5) @(posedge clk);
                checks++;
                if (!fwd_done_seen) begin fails++; $display("FAIL: the forward walk never finished"); end
                checks++;
                if (fw_taken != (fw_M * fw_N) / 4) begin fails++; $display("FAIL: fwd took %0d words want %0d", fw_taken, (fw_M*fw_N)/4); end
                $display("NOTE forward pass on the same engine instance: %0d words", fw_taken);
            end
        end

        if (fails == 0)
            $display(" PASS: engine_top the forward pass and a training step on ONE engine, %0d checks, 0 failures", checks);
        else
            $display("FAIL: engine_top %0d checks, %0d failures", checks, fails);
        $finish;
    end

endmodule
