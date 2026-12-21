`timescale 1ns/1ps
// auto_ctrl: the autonomous training segment controller inside the fabric.
//
// One host write starts a complete segment:
//   1. clear the streaming forward shell and start the three-layer forward model;
//   2. capture the last layer's logits for the sixteen images from the serial readout;
//   3. run the existing masked aux microcode softmax on each image's logits;
//   4. write each dZ row into the stage-2 host dZ buffer;
//   5. start the stage-2 backward step and wait for its DDR records to finish.
//
// The controller adds no arithmetic of its own. The softmax is the aux engine's masked microcode, the forward
// pass is `fwd_shell`, and the backward pass is `train_s2`. It only sequences them.
module auto_ctrl
  import fpg4_pkg::*;
(
    input  logic        clk,
    input  logic        clr,

    // host writes observed on the training window
    input  logic        tw_we,
    input  logic [11:0] aw_addr,
    input  logic [31:0] w_data,

    // forward path taps
    output logic        auto_active,
    output logic        auto_fwd_start,
    output logic        auto_fwd_clr,
    input  logic        fwd_done,
    input  logic        eng_last,
    input  logic        row_valid,
    input  logic        row_relu,
    input  logic signed [48:0] row_d[16],

    // stage-2 completion and start pulse
    input  logic        train_done,
    output logic        auto_train_start,

    // aux engine host-bus mux and read data
    output logic        auto_aux_active,
    output logic        auto_aux_we,
    output logic [11:0] auto_aux_waddr,
    output logic [31:0] auto_aux_wdata,
    output logic [11:0] auto_aux_raddr,
    input  logic [31:0] aux_rdata,

    // dZ row write port into stage-2 hz_mem
    output logic        auto_wn_en,
    output logic [3:0]  auto_wn_img,
    output logic [5:0]  auto_wn_pos,
    output logic signed [39:0] auto_wn_val,

    // host readback
    input  logic [11:0] rd_addr,
    output logic [31:0] rd_data,
    output logic        rd_sel
);

    localparam logic [11:0] A_CTRL   = 12'h400;
    localparam logic [11:0] A_CLOCKS = 12'h404;
    localparam logic [11:0] A_RD_ADDR= 12'h408;
    localparam logic [11:0] A_RD_SEL = 12'h40C;
    localparam logic [11:0] A_RD_LO  = 12'h410;
    localparam logic [11:0] A_RD_HI  = 12'h414;
    localparam logic [11:0] A_LABEL0 = 12'h418;
    localparam logic [11:0] A_LABEL1 = 12'h41C;
    localparam logic [11:0] A_LABEL2 = 12'h420;
    localparam logic [11:0] A_LABEL3 = 12'h424;
    localparam logic [11:0] A_SHIFT  = 12'h428;
    localparam logic [11:0] A_FRACB  = 12'h42C;

    typedef enum logic [4:0] {
        S_IDLE,
        S_FWD_CLR,
        S_FWD_START,
        S_FWD_WAIT,
        S_SM_MASK,
        S_SM_CFG,
        S_SM_LOAD,
        S_SM_POLL,
        S_SM_LOSS,
        S_SM_DZ_WR,
        S_SM_DZ_RD,
        S_SM_NEXT,
        S_TRIG,
        S_TRAIN_WAIT,
        S_DONE
    } st_e;
    st_e st;

    // ------------------------------------------------------------------ configuration registers
    logic [31:0] label_w[0:3];
    logic [7:0]  cfg_shift, cfg_frac, cfg_batch;
    logic [15:0] cfg_valid;
    logic [7:0]  rd_idx_q;
    logic [1:0]  rd_sel_q;
    logic [24:0] clocks_q;
    logic [23:0] to_cnt;
    logic        err_q;
    logic        busy_q, fwd_seen_q, sm_done_q, train_trig_q, train_seen_q, done_q;

    // ------------------------------------------------------------------ logits, dZ and loss storage
    // Four banks of 64 words of 48 bits: lane k of a four-lane group is in bank k. The read port is
    // synchronous so the arrays map to block RAM. Losses stay in sixteen small distributed words.
    (* ram_style = "block" *) logic [47:0] zb0 [0:63];
    (* ram_style = "block" *) logic [47:0] zb1 [0:63];
    (* ram_style = "block" *) logic [47:0] zb2 [0:63];
    (* ram_style = "block" *) logic [47:0] zb3 [0:63];
    (* ram_style = "block" *) logic [31:0] dzmem [0:255];
    logic [31:0] lossmem [0:15];
    logic [47:0] zb0_q, zb1_q, zb2_q, zb3_q;
    logic [31:0] dz_q;
    logic signed [48:0] row_q[0:15];
    logic               row_relu_q;
    logic        cap_wr_active;
    logic [3:0]  cap_idx;

    logic [3:0]  cap_img;
    logic        cap_done;
    logic [5:0]  zb_raddr;
    logic        host_rd_mode;
    logic [2:0]  step_grp;

    // ------------------------------------------------------------------ run counters and step
    logic [3:0]  img_idx;
    logic [5:0]  step_q;
    logic [3:0]  dz_k;
    logic [7:0]  wait_q;

    // ------------------------------------------------------------------ capture the last-layer logits
    // The wide read-out delivers all sixteen logits in one clock. A row holding register
    // then writes the four groups into the four block-RAM banks on four following clocks.
    assign host_rd_mode = (st == S_IDLE) || (st == S_DONE);

    // During S_SM_LOAD the synchronous logit read is issued one group ahead of its use: the group
    // changes at steps 8, 16 and 24 so the data for logits 4, 8 and 12 is ready at steps 9, 17 and 25.
    always_comb begin
        if (step_q <= 6'd7)       step_grp = 3'd0;
        else if (step_q <= 6'd15) step_grp = 3'd1;
        else if (step_q <= 6'd23) step_grp = 3'd2;
        else                      step_grp = 3'd3;
        zb_raddr = host_rd_mode ? {rd_idx_q[7:4], rd_idx_q[3:2]}
                                : {img_idx, step_grp[1:0]};
    end

    // The capture stores the raw sums and the rectifier choice. One activator walks the sixteen
    // logits over sixteen clocks, so one bank is written per clock in its lane order. The readout
    // rows arrive at least thirty clocks apart, so the extra capture time never blocks a row.
    logic signed [47:0] cap_act;
    always_comb cap_act = act_sat(row_q[cap_idx], row_relu_q);
    always_ff @(posedge clk) begin
        if (cap_wr_active) begin
            case (cap_idx[1:0])
                2'd0: zb0[{cap_img, cap_idx[3:2]}] <= cap_act;
                2'd1: zb1[{cap_img, cap_idx[3:2]}] <= cap_act;
                2'd2: zb2[{cap_img, cap_idx[3:2]}] <= cap_act;
                default: zb3[{cap_img, cap_idx[3:2]}] <= cap_act;
            endcase
        end
        zb0_q <= zb0[zb_raddr];
        zb1_q <= zb1[zb_raddr];
        zb2_q <= zb2[zb_raddr];
        zb3_q <= zb3[zb_raddr];
    end

    // ------------------------------------------------------------------ softmax logit select
    // During the load step n is 0..15; group n/4, lane n%4.
    logic [3:0]  logit_n;
    logic [47:0] logit_v;
    always_comb begin
        logit_n = 4'd0;
        logit_v = 48'd0;
        if (step_q >= 6'd1 && step_q <= 6'd32) begin
            logit_n = 4'((step_q - 6'd1) >> 1);
            case (logit_n[1:0])
                2'd0: logit_v = zb0_q;
                2'd1: logit_v = zb1_q;
                2'd2: logit_v = zb2_q;
                default: logit_v = zb3_q;
            endcase
        end
    end

    // ------------------------------------------------------------------ target label for this image
    logic [7:0] target_byte;
    always_comb begin
        logic [31:0] lw;
        lw = label_w[img_idx[3:2]];
        case (img_idx[1:0])
            2'd0: target_byte = lw[7:0];
            2'd1: target_byte = lw[15:8];
            2'd2: target_byte = lw[23:16];
            default: target_byte = lw[31:24];
        endcase
    end

    // ------------------------------------------------------------------ combinational aux bus and dZ write
    // The aux bus outputs are registered. In the unplaced netlist the combinational state decode
    // through the aux port mux into the block-RAM address pin measured 7.547 ns. Every S_SM state
    // dwells at least three clocks, so a one-clock output register keeps the read/write sequence
    // aligned (the registered active also holds the mux for the last delayed write).
    logic auto_aux_active_c, auto_aux_we_c;
    logic [11:0] auto_aux_waddr_c, auto_aux_raddr_c;
    logic [31:0] auto_aux_wdata_c;
    logic [31:0] aux_rdata_q;
    always_ff @(posedge clk) aux_rdata_q <= aux_rdata;
    always_comb begin
        auto_aux_active_c = (st == S_SM_MASK) || (st == S_SM_CFG) || (st == S_SM_LOAD) ||
                            (st == S_SM_POLL) || (st == S_SM_LOSS) || (st == S_SM_DZ_WR) ||
                            (st == S_SM_DZ_RD) || (st == S_SM_NEXT);
        auto_aux_we_c    = 1'b0;
        auto_aux_waddr_c = 12'd0;
        auto_aux_wdata_c = 32'd0;
        auto_aux_raddr_c = 12'd0;
        auto_wn_en     = 1'b0;
        auto_wn_img    = img_idx;
        auto_wn_pos    = {2'd0, dz_k};
        auto_wn_val    = $signed({{8{aux_rdata_q[31]}}, aux_rdata_q});

        case (st)
            S_SM_MASK: begin
                auto_aux_we_c    = 1'b1;
                auto_aux_waddr_c = 12'h37C;
                auto_aux_wdata_c = {16'd0, cfg_valid};
            end
            S_SM_CFG: begin
                auto_aux_we_c    = 1'b1;
                auto_aux_waddr_c = 12'h380;
                auto_aux_wdata_c = {cfg_batch, target_byte, cfg_frac, cfg_shift};
            end
            S_SM_LOAD: begin
                auto_aux_we_c    = 1'b1;
                if (step_q == 6'd0) begin
                    auto_aux_waddr_c = 12'h384;
                    auto_aux_wdata_c = 32'd0;
                end else if (step_q >= 6'd33) begin
                    auto_aux_waddr_c = 12'h390;
                    auto_aux_wdata_c = 32'd1;
                end else if (step_q[0]) begin
                    auto_aux_waddr_c = 12'h388;
                    auto_aux_wdata_c = logit_v[31:0];
                end else begin
                    auto_aux_waddr_c = 12'h38C;
                    auto_aux_wdata_c = {16'd0, logit_v[47:32]};
                end
            end
            S_SM_POLL: auto_aux_raddr_c = 12'h394;
            S_SM_LOSS: auto_aux_raddr_c = 12'h3A4;
            S_SM_DZ_WR: begin
                auto_aux_we_c    = 1'b1;
                auto_aux_waddr_c = 12'h398;
                auto_aux_wdata_c = {27'd0, 1'b1, dz_k};
            end
            S_SM_DZ_RD: begin
                auto_aux_raddr_c = 12'h39C;
                if (wait_q == 8'd3) auto_wn_en = 1'b1;
            end
            default: ;
        endcase
    end
    always_ff @(posedge clk) begin
        if (clr) begin
            auto_aux_active <= 1'b0;
            auto_aux_we     <= 1'b0;
            auto_aux_waddr  <= 12'd0;
            auto_aux_wdata  <= 32'd0;
            auto_aux_raddr  <= 12'd0;
        end else begin
            auto_aux_active <= auto_aux_active_c;
            auto_aux_we     <= auto_aux_we_c;
            auto_aux_waddr  <= auto_aux_waddr_c;
            auto_aux_wdata  <= auto_aux_wdata_c;
            auto_aux_raddr  <= auto_aux_raddr_c;
        end
    end

    // ------------------------------------------------------------------ main state machine
    logic start_wr;
    assign start_wr = tw_we && (aw_addr == A_CTRL) && w_data[0];

    always_ff @(posedge clk) begin
        if (clr) begin
            st <= S_IDLE;
            for (int i = 0; i < 4; i++) label_w[i] <= 32'd0;
            cfg_shift <= 8'd0; cfg_frac <= 8'd16; cfg_batch <= 8'd4;
            cfg_valid <= 16'h03FF;
            rd_idx_q <= 8'd0;
            rd_sel_q <= 2'd0;
            clocks_q <= 25'd0;
            to_cnt <= 24'd0;
            err_q <= 1'b0;
            busy_q <= 1'b0;
            fwd_seen_q <= 1'b0;
            sm_done_q <= 1'b0;
            train_trig_q <= 1'b0;
            train_seen_q <= 1'b0;
            done_q <= 1'b0;
            cap_img <= 4'd0;
            cap_done <= 1'b0;
            cap_wr_active <= 1'b0;
            cap_idx <= 4'd0;
            for (int i = 0; i < 16; i++) row_q[i] <= '0;
            row_relu_q <= 1'b0;
            img_idx <= 4'd0;
            step_q <= 6'd0;
            dz_k <= 4'd0;
            wait_q <= 8'd0;
        end else begin
            clocks_q <= clocks_q + 25'd1;

            // host configuration writes
            if (tw_we) begin
                case (aw_addr)
                    A_RD_ADDR: rd_idx_q <= w_data[7:0];
                    A_RD_SEL:  rd_sel_q <= w_data[1:0];
                    A_LABEL0:  label_w[0] <= w_data;
                    A_LABEL1:  label_w[1] <= w_data;
                    A_LABEL2:  label_w[2] <= w_data;
                    A_LABEL3:  label_w[3] <= w_data;
                    A_SHIFT:   cfg_shift <= w_data[7:0];
                    A_FRACB: begin
                        cfg_frac   <= w_data[7:0];
                        cfg_batch  <= w_data[15:8];
                        cfg_valid  <= w_data[31:16];
                    end
                    default: ;
                endcase
            end

            // capture a full 16-lane row, then write its four groups into the banks
            if ((st == S_FWD_WAIT) && row_valid && eng_last && !cap_wr_active && !cap_done) begin
                for (int i = 0; i < 16; i++) row_q[i] <= row_d[i];
                row_relu_q <= row_relu;
                cap_wr_active <= 1'b1;
                cap_idx       <= 4'd0;
            end else if (cap_wr_active) begin
                if (cap_idx == 4'd15) begin
                    cap_wr_active <= 1'b0;
                    cap_idx       <= 4'd0;
                    if (cap_img == 4'd15) cap_done <= 1'b1;
                    else                  cap_img  <= cap_img + 4'd1;
                end else begin
                    cap_idx <= cap_idx + 4'd1;
                end
            end

            case (st)
                S_IDLE: begin
                    busy_q <= 1'b0;
                    if (start_wr) begin
                        st <= S_FWD_CLR;
                        busy_q <= 1'b1;
                        fwd_seen_q <= 1'b0;
                        sm_done_q <= 1'b0;
                        train_trig_q <= 1'b0;
                        train_seen_q <= 1'b0;
                        done_q <= 1'b0;
                        err_q <= 1'b0;
                        to_cnt <= 24'd0;
                        cap_img <= 4'd0;
                        cap_done <= 1'b0;
                        cap_wr_active <= 1'b0;
                        cap_idx <= 4'd0;
                        img_idx <= 4'd0;
                        step_q <= 6'd0;
                        dz_k <= 4'd0;
                    end
                end
                S_FWD_CLR: begin
                    st <= S_FWD_START;
                end
                S_FWD_START: begin
                    st <= S_FWD_WAIT;
                    to_cnt <= 24'd0;
                end
                S_FWD_WAIT: begin
                    to_cnt <= to_cnt + 24'd1;
                    if (fwd_done) begin
                        fwd_seen_q <= 1'b1;
                        if (!cap_done) begin
                            err_q <= 1'b1;
                            st <= S_DONE;
                        end else begin
                            st <= S_SM_MASK;
                            img_idx <= 4'd0;
                            to_cnt <= 24'd0;
                        end
                    end else if (to_cnt == 24'hFFFFFF) begin
                        err_q <= 1'b1;
                        st <= S_DONE;
                    end
                end
                S_SM_MASK: st <= S_SM_CFG;
                S_SM_CFG: begin
                    step_q <= 6'd0;
                    st <= S_SM_LOAD;
                    to_cnt <= 24'd0;
                end
                S_SM_LOAD: begin
                    if (step_q == 6'd33) begin
                        st <= S_SM_POLL;
                        wait_q <= 8'd0;
                    end else begin
                        step_q <= step_q + 6'd1;
                    end
                end
                S_SM_POLL: begin
                    to_cnt <= to_cnt + 24'd1;
                    if (to_cnt == 24'hFFFFFF) begin
                        err_q <= 1'b1;
                        st <= S_DONE;
                    end else if ((wait_q == 8'd3) && aux_rdata_q[1] && !aux_rdata_q[0]) begin
                        st <= S_SM_LOSS;
                        wait_q <= 8'd0;
                    end else if (wait_q < 8'd3) begin
                        wait_q <= wait_q + 8'd1;
                    end
                end
                S_SM_LOSS: begin
                    if (wait_q == 8'd3) begin
                        lossmem[img_idx] <= aux_rdata_q;
                        dz_k <= 4'd0;
                        st <= S_SM_DZ_WR;
                    end else begin
                        wait_q <= wait_q + 8'd1;
                    end
                end
                S_SM_DZ_WR: begin
                    st <= S_SM_DZ_RD;
                    wait_q <= 8'd0;
                end
                S_SM_DZ_RD: begin
                    if (wait_q == 8'd3) begin
                        st <= S_SM_NEXT;
                    end else begin
                        wait_q <= wait_q + 8'd1;
                    end
                end
                S_SM_NEXT: begin
                    if (dz_k == 4'd15) begin
                        if (img_idx == 4'd15) begin
                            sm_done_q <= 1'b1;
                            st <= S_TRIG;
                        end else begin
                            img_idx <= img_idx + 4'd1;
                            st <= S_SM_CFG;
                        end
                    end else begin
                        dz_k <= dz_k + 4'd1;
                        st <= S_SM_DZ_WR;
                    end
                end
                S_TRIG: begin
                    train_trig_q <= 1'b1;
                    st <= S_TRAIN_WAIT;
                    to_cnt <= 24'd0;
                end
                S_TRAIN_WAIT: begin
                    to_cnt <= to_cnt + 24'd1;
                    if (train_done) begin
                        train_seen_q <= 1'b1;
                        done_q <= 1'b1;
                        busy_q <= 1'b0;
                        st <= S_DONE;
                    end else if (to_cnt == 24'hFFFFFF) begin
                        err_q <= 1'b1;
                        done_q <= 1'b1;
                        busy_q <= 1'b0;
                        st <= S_DONE;
                    end
                end
                S_DONE: begin
                    busy_q <= 1'b0;
                    if (start_wr) begin
                        st <= S_FWD_CLR;
                        busy_q <= 1'b1;
                        fwd_seen_q <= 1'b0;
                        sm_done_q <= 1'b0;
                        train_trig_q <= 1'b0;
                        train_seen_q <= 1'b0;
                        done_q <= 1'b0;
                        err_q <= 1'b0;
                        to_cnt <= 24'd0;
                        cap_img <= 4'd0;
                        cap_done <= 1'b0;
                        cap_wr_active <= 1'b0;
                        cap_idx <= 4'd0;
                        img_idx <= 4'd0;
                        step_q <= 6'd0;
                        dz_k <= 4'd0;
                    end
                end
                default: st <= S_IDLE;
            endcase
        end
    end

    // ------------------------------------------------------------------ outputs
    assign auto_active     = (st != S_IDLE) && (st != S_DONE);
    assign auto_fwd_start  = (st == S_FWD_START);
    assign auto_fwd_clr    = 1'b0;
    assign auto_train_start = (st == S_TRIG);

    // status word
    logic [31:0] status_word;
    always_comb begin
        status_word = 32'd0;
        status_word[0] = busy_q;
        status_word[1] = done_q;
        status_word[2] = err_q;
        status_word[3] = fwd_seen_q;
        status_word[4] = sm_done_q;
        status_word[5] = train_trig_q;
        status_word[6] = train_seen_q;
        status_word[11:8] = st;
    end

    // dZ write port for the block RAM and its synchronous host read output
    always_ff @(posedge clk) begin
        if ((st == S_SM_DZ_RD) && (wait_q == 8'd3))
            dzmem[{img_idx, dz_k}] <= aux_rdata_q;
        dz_q <= dzmem[rd_idx_q];
    end

    // readback mux
    logic [47:0] rd_logit;
    always_comb begin
        case (rd_idx_q[1:0])
            2'd0: rd_logit = zb0_q;
            2'd1: rd_logit = zb1_q;
            2'd2: rd_logit = zb2_q;
            default: rd_logit = zb3_q;
        endcase
    end

    always_comb begin
        rd_sel = (rd_addr >= 12'h400) && (rd_addr < 12'h440);
        rd_data = 32'd0;
        case (rd_addr)
            A_CTRL:   rd_data = status_word;
            A_CLOCKS: rd_data = {7'd0, clocks_q};
            A_RD_LO: begin
                case (rd_sel_q)
                    2'd0: rd_data = rd_logit[31:0];
                    2'd1: rd_data = dz_q;
                    2'd2: rd_data = lossmem[rd_idx_q[3:0]];
                    default: rd_data = 32'd0;
                endcase
            end
            A_RD_HI: begin
                case (rd_sel_q)
                    2'd0: rd_data = {16'd0, rd_logit[47:32]};
                    default: rd_data = 32'd0;
                endcase
            end
            A_RD_ADDR: rd_data = {24'd0, rd_idx_q};
            A_RD_SEL:  rd_data = {30'd0, rd_sel_q};
            A_LABEL0:  rd_data = label_w[0];
            A_LABEL1:  rd_data = label_w[1];
            A_LABEL2:  rd_data = label_w[2];
            A_LABEL3:  rd_data = label_w[3];
            A_SHIFT:   rd_data = {24'd0, cfg_shift};
            A_FRACB:   rd_data = {cfg_valid, cfg_batch, cfg_frac};
            default:   rd_data = 32'd0;
        endcase
    end

endmodule
