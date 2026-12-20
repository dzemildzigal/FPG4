`timescale 1ns/1ps

// softmax_aux: host staging for one 16-class softmax row and the result readback.
//
// The row unit is the existing softmax_tap (N=16, LANES=4, Q=30). The host writes sixteen 48-bit logits
// through the training window, starts one row, and reads the sixteen probabilities and sixteen gradients.

module softmax_aux (
    input  logic        clk,
    input  logic        clr,
    input  logic        tw_we,
    input  logic [11:0] aw_addr,
    input  logic [31:0] w_data,
    input  logic [11:0] ar_addr,
    output logic [31:0] aux_rdata,
    output logic        aux_sel
);

    localparam int N = 16;
    localparam int LANES = 4;
    localparam int Q = 30;

    logic signed [47:0] sm_logits[0:N-1];
    logic [31:0] sm_res[0:31];
    logic [3:0]  sm_widx;
    logic [4:0]  sm_ridx;
    logic [31:0] sm_lo_q;
    logic signed [7:0] cfg_shift;
    logic [7:0] cfg_frac, cfg_target, cfg_batch;
    logic go_q, done_q, dead_q, tiny_q;
    logic [31:0] loss_q, sat_q;

    typedef enum logic [2:0] {A_IDLE, A_START, A_BEAT, A_RUN} ast_t;
    ast_t ast;
    logic [1:0] beat;

    logic signed [47:0] v_data[LANES];
    logic v_valid;
    logic sm_start, sm_busy, sm_done, sm_dead, sm_tiny;
    logic [Q:0]          sm_p[N];
    logic signed [Q+1:0] sm_dz[N];
    logic [31:0]         sm_loss, sm_sat;
    logic [63:0]         sm_loss_sum;
    logic [31:0]         sm_rows, sm_dead_rows, sm_tiny_rows;

    assign sm_start = (ast == A_START);
    assign v_valid  = (ast == A_BEAT);
    always_comb begin
        for (int l = 0; l < LANES; l++) begin
            v_data[l] = sm_logits[2'(beat) * 4 + l];
        end
    end

    softmax_tap #(.N(N), .LANES(LANES), .ZW(48), .Q(Q)) u_sm (
        .clk(clk), .clr(clr), .start(sm_start), .shift(cfg_shift), .frac(cfg_frac),
        .target(cfg_target), .batch_shift(cfg_batch),
        .v_valid(v_valid), .v_data(v_data), .valid({N{1'b1}}),
        .z(), .saturations(sm_sat), .row_start(),
        .p(sm_p), .dz(sm_dz), .busy(sm_busy), .done(sm_done),
        .dead(sm_dead), .tiny_true(sm_tiny), .loss_q24(sm_loss),
        .loss_sum(sm_loss_sum), .rows(sm_rows), .dead_rows(sm_dead_rows), .tiny_rows(sm_tiny_rows));

    always_ff @(posedge clk) begin
        if (clr) begin
            sm_widx <= '0; sm_ridx <= '0; sm_lo_q <= '0;
            cfg_shift <= '0; cfg_frac <= '0; cfg_target <= '0; cfg_batch <= '0;
            go_q <= 1'b0; done_q <= 1'b0; dead_q <= 1'b0; tiny_q <= 1'b0;
            loss_q <= '0; sat_q <= '0;
            ast <= A_IDLE; beat <= '0;
            for (int i = 0; i < N; i++) sm_logits[i] <= '0;
            for (int i = 0; i < 32; i++) sm_res[i] <= '0;
        end else begin
            go_q <= 1'b0;
            // the row controller
            case (ast)
                A_IDLE: begin
                    if (go_q) begin
                        ast <= A_START;
                    end
                end
                A_START: begin
                    beat <= 2'd0;
                    ast <= A_BEAT;
                end
                A_BEAT: begin
                    if (beat == 2'd3) ast <= A_RUN;
                    else beat <= beat + 2'd1;
                end
                A_RUN: begin
                    if (sm_done) begin
                        for (int i = 0; i < N; i++) begin
                            sm_res[i]      <= 32'(sm_p[i]);
                            sm_res[16 + i] <= sm_dz[i];
                        end
                        loss_q <= sm_loss;
                        sat_q  <= sm_sat;
                        dead_q <= sm_dead;
                        tiny_q <= sm_tiny;
                        done_q <= 1'b1;
                        ast <= A_IDLE;
                    end
                end
                default: ast <= A_IDLE;
            endcase

            if (tw_we) begin
                case (aw_addr)
                    12'h380: begin
                        cfg_shift  <= $signed(w_data[7:0]);
                        cfg_frac   <= w_data[15:8];
                        cfg_target <= w_data[23:16];
                        cfg_batch  <= w_data[31:24];
                    end
                    12'h384: sm_widx <= w_data[3:0];
                    12'h388: sm_lo_q <= w_data;
                    12'h38C: begin
                        sm_logits[sm_widx] <= $signed({w_data[15:0], sm_lo_q});
                        if (sm_widx != 4'd15) sm_widx <= sm_widx + 4'd1;
                    end
                    12'h390: if (w_data[0]) begin
                        go_q <= 1'b1;
                        done_q <= 1'b0; dead_q <= 1'b0; tiny_q <= 1'b0;
                    end
                    12'h398: sm_ridx <= w_data[4:0];
                    default: ;
                endcase
            end
        end
    end

    assign aux_sel = (ar_addr >= 12'h380) && (ar_addr < 12'h3C0);
    always_comb begin
        aux_rdata = 32'd0;
        case (ar_addr)
            12'h394: aux_rdata = {28'd0, tiny_q, dead_q, done_q,
                                  (sm_busy || (ast != A_IDLE))};
            12'h39C: aux_rdata = sm_res[sm_ridx];
            12'h3A0: aux_rdata = sat_q;
            12'h3A4: aux_rdata = loss_q;
            default: aux_rdata = 32'd0;
        endcase
    end
endmodule
