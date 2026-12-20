`timescale 1ns/1ps
module tb_auto_ctrl;
    localparam int BATCH = 16;
    localparam int NCLS  = 16;

    logic clk = 0;
    logic clr = 1;
    always #5 clk = ~clk;

    logic        tw_we;
    logic [11:0] aw_addr;
    logic [31:0] w_data;
    logic        auto_active, auto_fwd_start, auto_fwd_clr, auto_train_start;
    logic        fwd_done, eng_last;
    logic        ser_valid;
    logic [7:0]  ser_idx;
    logic [47:0] ser_d0, ser_d1, ser_d2, ser_d3;
    logic        train_done;
    logic        auto_aux_active, auto_aux_we;
    logic [11:0] auto_aux_waddr, auto_aux_raddr;
    logic [31:0] auto_aux_wdata, aux_rdata;
    logic        auto_wn_en;
    logic [3:0]  auto_wn_img;
    logic [5:0]  auto_wn_pos;
    logic signed [39:0] auto_wn_val;
    logic [11:0] rd_addr;
    logic [31:0] rd_data;
    logic        rd_sel;

    auto_ctrl dut (
        .clk(clk), .clr(clr),
        .tw_we(tw_we), .aw_addr(aw_addr), .w_data(w_data),
        .auto_active(auto_active), .auto_fwd_start(auto_fwd_start), .auto_fwd_clr(auto_fwd_clr),
        .fwd_done(fwd_done), .eng_last(eng_last),
        .ser_valid(ser_valid), .ser_idx(ser_idx),
        .ser_d0(ser_d0), .ser_d1(ser_d1), .ser_d2(ser_d2), .ser_d3(ser_d3),
        .train_done(train_done), .auto_train_start(auto_train_start),
        .auto_aux_active(auto_aux_active), .auto_aux_we(auto_aux_we),
        .auto_aux_waddr(auto_aux_waddr), .auto_aux_wdata(auto_aux_wdata),
        .auto_aux_raddr(auto_aux_raddr), .aux_rdata(aux_rdata),
        .auto_wn_en(auto_wn_en), .auto_wn_img(auto_wn_img),
        .auto_wn_pos(auto_wn_pos), .auto_wn_val(auto_wn_val),
        .rd_addr(rd_addr), .rd_data(rd_data), .rd_sel(rd_sel));

    int checks = 0;
    int fails = 0;
    task automatic chk(input logic cond, input string msg);
        checks++;
        if (cond !== 1'b1) begin
            fails++;
            $display("FAIL: %s", msg);
        end
    endtask

    function automatic logic signed [47:0] exp_logit(input int img, input int col);
        exp_logit = 48'((img * 100 + col * 3) - 900);
    endfunction

    function automatic logic signed [31:0] exp_dz(input int img, input int col);
        exp_dz = 32'((img * 17 + col * 5) - 130);
    endfunction

    function automatic logic signed [39:0] exp_dz40(input int img, input int col);
        logic signed [31:0] v;
        v = exp_dz(img, col);
        exp_dz40 = {{8{v[31]}}, v};
    endfunction

    function automatic logic [31:0] exp_loss(input int img);
        exp_loss = 32'(img * 7 + 3);
    endfunction

    // ---------------------------------------------------------------- host write helper
    task automatic host_wr(input logic [11:0] a, input logic [31:0] d);
        @(negedge clk);
        tw_we = 1'b1;
        aw_addr = a;
        w_data = d;
        @(negedge clk);
        tw_we = 1'b0;
    endtask

    // ---------------------------------------------------------------- mock aux engine
    logic [15:0] mask_m;
    logic [31:0] cfg_m;
    logic [31:0] sm_lo;
    logic [3:0]  sm_widx;
    logic [4:0]  sm_ridx;
    logic [47:0] sm_z[0:15];
    logic [3:0]  row_idx, rows_done;
    int          rows_total;
    logic [1:0]  status_wait;
    logic        status_done;
    logic        started;

    // expected writes from auto_ctrl
    int dz_seen;
    logic [15:0] dzw_mask;

    always_ff @(posedge clk) begin
        if (clr) begin
            mask_m <= 16'd0; cfg_m <= 32'd0; sm_lo <= 32'd0; sm_widx <= 4'd0; sm_ridx <= 5'd0;
            row_idx <= 4'd0; rows_done <= 4'd0; rows_total <= 0;
            status_wait <= 2'd0; status_done <= 1'b0; started <= 1'b0;
            dzw_mask <= 16'd0; dz_seen <= 0;
            for (int i = 0; i < 16; i++) sm_z[i] <= 48'd0;
        end else begin
            if (auto_aux_we) begin
                case (auto_aux_waddr)
                    12'h37C: mask_m <= auto_aux_wdata[15:0];
                    12'h380: cfg_m <= auto_aux_wdata;
                    12'h384: sm_widx <= 4'd0;
                    12'h388: sm_lo <= auto_aux_wdata;
                    12'h38C: begin
                        sm_z[sm_widx] <= {auto_aux_wdata[15:0], sm_lo};
                        if (sm_widx != 4'd15) sm_widx <= sm_widx + 4'd1;
                    end
                    12'h398: sm_ridx <= auto_aux_wdata[4:0];
                    12'h390: begin
                        started <= 1'b1;
                        status_done <= 1'b0;
                        status_wait <= 2'd2;
                        row_idx <= 4'(rows_total);
                        // verify the row just loaded against the expected image
                        chk(mask_m == 16'h03FF, "SM_MASK written as 0x03FF");
                        chk(cfg_m[7:0] == 8'h00, "cfg shift 0");
                        chk(cfg_m[15:8] == 8'd16, "cfg frac 16");
                        chk(cfg_m[23:16] == 8'(rows_total * 3 + 1), "cfg target label");
                        chk(cfg_m[31:24] == 8'd4, "cfg batch shift 4");
                        chk(sm_widx == 4'd15, "16 logits loaded before start");
                        for (int k = 0; k < 16; k++) begin
                            chk(sm_z[k] == exp_logit(rows_total, k),
                                $sformatf("logit row %0d col %0d got %0d want %0d",
                                          rows_total, k, sm_z[k], exp_logit(rows_total, k)));
                        end
                    end
                    default: ;
                endcase
            end
            if (status_wait != 2'd0) begin
                status_wait <= status_wait - 2'd1;
                if (status_wait == 2'd1) status_done <= 1'b1;
            end
            if (auto_wn_en) begin
                chk(auto_wn_img == row_idx, "dZ write image index");
                chk(auto_wn_pos[3:0] == dz_seen[3:0], "dZ write column index");
                chk(auto_wn_val == exp_dz40(int'(row_idx), dz_seen),
                    $sformatf("dZ value row %0d col %0d got %0d want %0d",
                              row_idx, dz_seen, auto_wn_val, exp_dz(int'(row_idx), dz_seen)));
                dzw_mask[dz_seen[3:0]] <= 1'b1;
                if (dz_seen == 15) begin
                    chk(dzw_mask[14:0] == 15'h7FFF, "all previous dZ columns written");
                    dzw_mask <= 16'd0;
                    dz_seen <= 0;
                    rows_total <= rows_total + 1;
                    rows_done <= rows_done + 4'd1;
                end else begin
                    dz_seen <= dz_seen + 1;
                end
            end
        end
    end

    // mock aux read port: combinational from current read address and state
    always_comb begin
        aux_rdata = 32'd0;
        case (auto_aux_raddr)
            12'h394: aux_rdata = {30'd0, status_done, 1'b0};
            12'h3A4: aux_rdata = exp_loss(int'(row_idx));
            12'h39C: begin
                if (sm_ridx[4]) aux_rdata = exp_dz(int'(row_idx), int'(sm_ridx[3:0]));
                else            aux_rdata = 32'hABCD0000 + sm_ridx;
            end
            default: aux_rdata = 32'd0;
        endcase
    end

    // ---------------------------------------------------------------- forward done / train done
    logic got_fwd_clr, got_fwd_start, got_train_start;
    logic [5:0] train_cnt;
    always_ff @(posedge clk) begin
        if (clr) begin
            train_done <= 1'b0;
            got_fwd_clr <= 1'b0; got_fwd_start <= 1'b0; got_train_start <= 1'b0;
            train_cnt <= 6'd0;
        end else begin
            if (auto_fwd_clr)   got_fwd_clr <= 1'b1;
            if (auto_fwd_start) got_fwd_start <= 1'b1;
            if (auto_train_start) begin
                got_train_start <= 1'b1;
                train_cnt <= 6'd10;
            end
            if (train_cnt != 6'd0) begin
                train_cnt <= train_cnt - 6'd1;
                if (train_cnt == 6'd1) train_done <= 1'b1;
            end
        end
    end

    // ---------------------------------------------------------------- serial readout driver
    task automatic send_group(input int img, input int g, input logic last_flag);
        @(negedge clk);
        ser_valid = 1'b1;
        ser_idx = 8'(g * 4);
        ser_d0 = exp_logit(img, g * 4 + 0);
        ser_d1 = exp_logit(img, g * 4 + 1);
        ser_d2 = exp_logit(img, g * 4 + 2);
        ser_d3 = exp_logit(img, g * 4 + 3);
        eng_last = last_flag;
        @(negedge clk);
        ser_valid = 1'b0;
    endtask

    initial begin
        tw_we = 0; aw_addr = 0; w_data = 0;
        ser_valid = 0; ser_idx = 0; ser_d0 = 0; ser_d1 = 0; ser_d2 = 0; ser_d3 = 0;
        eng_last = 0;
        rd_addr = 12'h000;
        repeat (4) @(posedge clk);
        clr = 0;
        repeat (2) @(posedge clk);

        // host configuration: labels 0..15 -> byte pattern (3*i+1)
        host_wr(12'h428, 32'h0000_0000);  // shift
        host_wr(12'h42C, {16'h03FF, 8'd4, 8'd16});
        for (int w = 0; w < 4; w++) begin
            logic [31:0] lw;
            lw = 32'd0;
            for (int b = 0; b < 4; b++) lw[8*b +: 8] = 8'((w * 4 + b) * 3 + 1);
            host_wr(12'h418 + 12'(w * 4), lw);
        end
        rd_addr = 12'h428; #1;
        chk(rd_data[7:0] == 8'h00, "readback shift");
        rd_addr = 12'h42C; #1;
        chk(rd_data == {16'h03FF, 8'd4, 8'd16}, "readback frac/batch/valid");

        // start the autonomous segment
        host_wr(12'h400, 32'h1);
        repeat (4) @(posedge clk);
        chk(got_fwd_clr, "forward clear pulse seen");
        chk(got_fwd_start, "forward start pulse seen");

        // drive last-layer serial readout for 16 images, four useful groups each and sixteen groups total
        for (int img = 0; img < BATCH; img++) begin
            for (int g = 0; g < 16; g++) begin
                send_group(img, g, 1'b1);
            end
        end
        @(negedge clk);
        eng_last = 1'b0;
        fwd_done = 1'b1;
        @(negedge clk);
        fwd_done = 1'b0;

        // wait for stage2 start and completion
        repeat (4000) @(posedge clk);
        chk(got_train_start, "stage2 start pulse seen");
        chk(dut.done_q, "controller done flag set");
        chk(!dut.err_q, "controller error flag clear");
        chk(rows_total == 16, $sformatf("sixteen softmax rows written, got %0d", rows_total));
        @(negedge clk);
        rd_addr = 12'h400; #1;
        chk(rd_data[1] == 1'b1, "status done bit");
        chk(rd_data[2] == 1'b0, "status error bit clear");
        chk(rd_data[11:8] == 5'd14, "status state DONE");

        // read back a few logits and dZ words through the host readback port
        rd_addr = 12'h40C;
        // select logits
        host_wr(12'h40C, 32'd0);
        for (int idx = 0; idx < 256; idx += 37) begin
            int img, col;
            logic [47:0] got48;
            img = idx / 16;
            col = idx % 16;
            host_wr(12'h408, 32'(idx));
            rd_addr = 12'h410; #1;
            got48[31:0] = rd_data;
            rd_addr = 12'h414; #1;
            got48[47:32] = rd_data[15:0];
            chk(got48 == exp_logit(img, col),
                $sformatf("readback logit %0d got %0h want %0h", idx, got48, exp_logit(img, col)));
        end

        $display("AUTO_CTRL PASS: %0d checks, %0d failures", checks, fails);
        if (fails != 0) $fatal(1, "auto_ctrl bench failed");
        $finish;
    end

    initial begin
        #2000000;
        $fatal(1, "auto_ctrl bench timeout");
    end
endmodule
