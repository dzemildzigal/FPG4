`timescale 1ns/1ps

// aux_engine: host staging plus the tiny microcoded optimizer/softmax engine.
module aux_engine
  import fpg4_pkg::*;
(
    input  logic        clk,
    input  logic        clr,

    input  logic        tw_we,
    input  logic [11:0] aw_addr,
    input  logic [31:0] w_data,
    input  logic [11:0] ar_addr,       // registered training window address (engine_top)
    input  logic [11:0] ar_addr_raw,   // raw accepted AR address for synchronous host port B read
    output logic [31:0] aux_rdata,
    output logic        aux_sel,

    input  logic        opt_w_start,
    input  logic        opt_b_start,
    input  logic [31:0] opt_nblk,
    input  logic [6:0]  opt_P,
    input  logic [6:0]  opt_pg,
    input  logic signed [47:0] opt_ct,
    input  logic signed [47:0] opt_at,
    input  logic [1:0]  opt_layer,
    input  logic        opt_phase,

    output logic        enc_start,
    output logic [8:0]  enc_p_exp,
    output logic signed [47:0] enc_v[16],
    output logic        enc_vs[16],
    output logic signed [47:0] enc_amax,
    output logic        enc_active,
    output logic [15:0] seed_back,     // host seed for the backward LFSR stream (0x3B4)
    output logic [15:0] seed_store,    // host seed for the store LFSR stream (0x3B8)
    input  payload_t    enc_p_i[16],
    input  logic [7:0]  enc_scale_i,
    input  logic        enc_clip_i,
    input  logic        enc_done_i
);

    localparam logic [7:0] A_DW=8'h30, REC=8'h60, SM_Z=8'h00, SM_RES=8'h10,
        SM_CFG=8'hF0, SM_STAT=8'hF1, SM_SAT=8'hF2, SM_LOSS=8'hF3,
        OPT_STAT=8'hF4, OPT_ST2=8'hF5, SM_MASK=8'hFA,
        SP_CTRL=8'hF6, SP_CFG=8'hF7, SP_CT=8'hF8, SP_AT=8'hF9,
        SP_ENC_STAT=8'hFE, SP_ENC_CODES=8'hFF;

    // ------------------------------------------------------------------ program / CPU / RAM
    logic [11:0] prog_addr;
    logic        prog_en;
    logic [17:0] prog_d;
    logic [7:0]  cpu_addr;
    logic        cpu_we;
    logic [63:0] cpu_wdata, cpu_rdata;
    logic [7:0]  spec_addr;
    logic [63:0] spec_rdata;
    logic        enc_wr;
    logic [7:0]  enc_wr_idx;
    logic [63:0] enc_wr_data;
    logic        cpu_halted;

    aux_prog_rom u_prog (.clk(clk), .en(prog_en), .a(prog_addr), .d(prog_d));

    // wrapper registers
    logic [5:0]  opt_widx, opt_ridx;
    logic [3:0]  dw_ridx;
    logic [3:0]  sm_widx;
    logic [4:0]  sm_ridx;
    logic [31:0] opt_lo_q, sm_lo_q;
    logic        cmd_valid, cmd_bias, cmd_kind;
    logic [6:0]  reg_P, reg_PG;
    logic [47:0] reg_CT, reg_AT;
    logic [15:0] seed_back_q, seed_store_q;
    logic [15:0] sm_mask_q;
    assign seed_back  = seed_back_q;
    assign seed_store = seed_store_q;
    logic [31:0] reg_nblk;
    logic [1:0]  reg_layer;
    logic        reg_phase;

    logic        enc_start_q, enc_active_q, enc_done_q, enc_clip_q;
    logic [7:0]  enc_scale_q;
    logic [63:0] enc_codes_q;
    // Only the low 48 magnitude bits and bit 63 sign are consumed; keeping the full 64 bits cost 240 FFs.
    logic [48:0] enc_in[16];
    logic [47:0] enc_amax_q;
    logic [6:0]  enc_p_q;

    // ------------------------------------------------------------------ unified 256 x 64 dual-port BRAM
    (* ram_style = "block" *) logic [63:0] mem [0:255];
    (* keep = "true" *) logic [7:0] host_b_addr, host_b_raddr, host_b_waddr;
    (* keep = "true" *) logic       host_b_we, host_b_wr_sel;
    logic [63:0] host_b_wdata, host_b_rdata;

    always_comb begin
        // host read address from the raw AR address currently on the bus
        host_b_raddr = 8'd0;
        case (ar_addr_raw)
            12'h340, 12'h344: host_b_raddr = 8'(REC + opt_ridx);
            12'h3AC, 12'h3B0: host_b_raddr = 8'(A_DW + {4'd0, dw_ridx});
            12'h39C:          host_b_raddr = 8'(SM_RES + {4'd0, sm_ridx[3:0]});
            12'h350:          host_b_raddr = OPT_STAT;
            12'h358:          host_b_raddr = OPT_ST2;
            12'h394:          host_b_raddr = SM_STAT;
            12'h3A0:          host_b_raddr = SM_SAT;
            12'h3A4:          host_b_raddr = SM_LOSS;
            default:          host_b_raddr = 8'd0;
        endcase
    end

    // host write mapping (port B)
    always_comb begin
        host_b_we = 1'b0; host_b_wr_sel = 1'b0; host_b_waddr = 8'd0; host_b_wdata = 64'd0;
        if (tw_we) begin
            case (aw_addr)
                12'h338: begin
                    host_b_wr_sel = 1'b1; host_b_we = 1'b1;
                    host_b_waddr = 8'(REC + opt_widx);
                    host_b_wdata = {w_data, opt_lo_q};
                end
                12'h348: begin
                    host_b_wr_sel = 1'b1; host_b_we = w_data[0]; host_b_waddr = OPT_STAT; host_b_wdata = 64'd0;
                end
                12'h34C: begin
                    host_b_wr_sel = 1'b1; host_b_we = w_data[0]; host_b_waddr = OPT_STAT; host_b_wdata = 64'd0;
                end
                12'h380: begin
                    host_b_wr_sel = 1'b1; host_b_we = 1'b1; host_b_waddr = SM_CFG; host_b_wdata = {32'd0, w_data};
                end
                12'h38C: begin
                    host_b_wr_sel = 1'b1; host_b_we = 1'b1;
                    host_b_waddr = 8'(SM_Z + {4'd0, sm_widx});
                    host_b_wdata = {16'd0, w_data[15:0], sm_lo_q};
                end
                12'h390: begin
                    host_b_wr_sel = 1'b1; host_b_we = w_data[0]; host_b_waddr = SM_STAT; host_b_wdata = 64'd0;
                end
                default: ;
            endcase
        end
    end
    assign host_b_addr = host_b_wr_sel ? host_b_waddr : host_b_raddr;

    // two separate clocked processes so Vivado infers one true dual-port block RAM
    always_ff @(posedge clk) begin
        if (cpu_we) mem[cpu_addr] <= cpu_wdata;
        cpu_rdata <= mem[cpu_addr];
    end
    always_ff @(posedge clk) begin
        if (host_b_we) mem[host_b_addr] <= host_b_wdata;
        host_b_rdata <= mem[host_b_addr];
    end

    // ------------------------------------------------------------------ CPU special reads
    always_comb begin
        spec_rdata = 64'd0;
        case (spec_addr)
            SP_CTRL:  spec_rdata = {60'd0, 1'b0, cmd_kind, cmd_bias, cmd_valid};
            SP_CFG:   spec_rdata = {49'd0, reg_PG, 1'b0, reg_P};
            SP_CT:    spec_rdata = {16'd0, reg_CT};
            SP_AT:    spec_rdata = {{16{reg_AT[47]}}, reg_AT};
            SM_MASK:  spec_rdata = {48'd0, sm_mask_q};
            SP_ENC_STAT: spec_rdata = {48'd0, enc_scale_q, 6'd0, enc_clip_q, enc_done_q};
            SP_ENC_CODES: spec_rdata = enc_codes_q;
            default: spec_rdata = 64'd0;
        endcase
    end

    aux_cpu u_cpu (
        .clk(clk), .clr(clr),
        .prog_addr(prog_addr), .prog_en(prog_en), .prog_d(prog_d),
        .mem_addr(cpu_addr), .mem_we(cpu_we), .mem_wdata(cpu_wdata), .mem_rdata(cpu_rdata),
        .spec_addr(spec_addr), .spec_rdata(spec_rdata),
        .enc_wr(enc_wr), .enc_wr_idx(enc_wr_idx), .enc_wr_data(enc_wr_data),
        .halted(cpu_halted)
    );

    // ------------------------------------------------------------------ host/CPU state
    always_ff @(posedge clk) begin
        if (clr) begin
            opt_widx <= '0; opt_ridx <= '0; dw_ridx <= '0; sm_widx <= '0; sm_ridx <= '0;
            opt_lo_q <= '0; sm_lo_q <= '0;
            cmd_valid <= 1'b0; cmd_bias <= 1'b0; cmd_kind <= 1'b0;
            reg_P <= '0; reg_PG <= '0; reg_CT <= '0; reg_AT <= '0;
            reg_nblk <= '0; reg_layer <= '0; reg_phase <= 1'b0;
            enc_start_q <= 1'b0; enc_active_q <= 1'b0; enc_done_q <= 1'b0;
            enc_clip_q <= 1'b0; enc_scale_q <= '0; enc_codes_q <= '0;
            enc_amax_q <= '0; enc_p_q <= '0;
            seed_back_q <= '0; seed_store_q <= '0;
            sm_mask_q <= 16'hFFFF;
            for (int i = 0; i < 16; i++) enc_in[i] <= '0;
        end else begin
            enc_start_q <= 1'b0;

            // internal engine config pulse (old train_aux latched these on the start pulses)
            if (opt_w_start || opt_b_start) begin
                reg_nblk  <= opt_nblk;
                reg_P     <= opt_P;
                reg_PG    <= opt_pg;
                reg_CT    <= opt_ct;
                reg_AT    <= opt_at;
                reg_layer <= opt_layer;
                reg_phase <= opt_phase;
            end

            // host writes
            if (tw_we) begin
                case (aw_addr)
                    12'h330: opt_widx <= w_data[5:0];
                    12'h334: opt_lo_q <= w_data;
                    12'h338: if (opt_widx < 6'd37) opt_widx <= opt_widx + 6'd1;
                    12'h33C: opt_ridx <= w_data[5:0];
                    12'h3A8: dw_ridx <= w_data[3:0];
                    12'h348: if (w_data[0]) begin
                        cmd_valid <= 1'b1; cmd_bias <= 1'b0; cmd_kind <= 1'b0;
                    end
                    12'h34C: if (w_data[0]) begin
                        cmd_valid <= 1'b1; cmd_bias <= 1'b1; cmd_kind <= 1'b0;
                    end
                    12'h360: reg_P <= w_data[6:0];
                    12'h364: reg_PG <= w_data[6:0];
                    12'h368: reg_CT[31:0] <= w_data;
                    12'h36C: reg_CT[47:32] <= w_data[15:0];
                    12'h370: reg_AT[31:0] <= w_data;
                    12'h374: reg_AT[47:32] <= w_data[15:0];
                    12'h384: sm_widx <= w_data[3:0];
                    12'h388: sm_lo_q <= w_data;
                    12'h38C: if (sm_widx != 4'd15) sm_widx <= sm_widx + 4'd1;
                    12'h390: if (w_data[0]) begin
                        cmd_valid <= 1'b1; cmd_bias <= 1'b0; cmd_kind <= 1'b1;
                    end
                    12'h398: sm_ridx <= w_data[4:0];
                    12'h37C: sm_mask_q    <= w_data[15:0];
                    12'h3B4: seed_back_q  <= w_data[15:0];
                    12'h3B8: seed_store_q <= w_data[15:0];
                    default: ;
                endcase
            end

            // CPU acks its command by writing SP_CTRL
            if (cpu_we && (cpu_addr == SP_CTRL)) cmd_valid <= 1'b0;

            // CPU writes ENCWR bank
            if (enc_wr) begin
                if (enc_wr_idx < 8'd16) enc_in[enc_wr_idx[3:0]] <= {enc_wr_data[63], enc_wr_data[47:0]};
                else if (enc_wr_idx == 8'd16) enc_amax_q <= enc_wr_data[47:0];
                else if (enc_wr_idx == 8'd17) enc_p_q <= enc_wr_data[6:0];
            end

            // CPU starts the encoder by writing 1 to SP_ENC_STAT
            if (cpu_we && (cpu_addr == SP_ENC_STAT) && cpu_wdata[0]) begin
                enc_start_q <= 1'b1;
                enc_active_q <= 1'b1;
                enc_done_q <= 1'b0;
            end
            if (enc_done_i) begin
                enc_active_q <= 1'b0;
                enc_done_q <= 1'b1;
                enc_clip_q <= enc_clip_i;
                enc_scale_q <= enc_scale_i;
                for (int i = 0; i < 16; i++) enc_codes_q[i*4 +: 4] <= enc_p_i[i];
            end
        end
    end

    // ------------------------------------------------------------------ encoder client signals
    assign enc_start = enc_start_q;
    assign enc_active = enc_active_q;
    assign enc_p_exp = {{2{enc_p_q[6]}}, enc_p_q};
    assign enc_amax = $signed(enc_amax_q);
    always_comb begin
        for (int i = 0; i < 16; i++) begin
            enc_v[i]  = $signed(enc_in[i][47:0]);
            enc_vs[i] = enc_in[i][48];
        end
    end

    // ------------------------------------------------------------------ host read data
    assign aux_sel = (ar_addr >= 12'h330) && (ar_addr < 12'h3C0);
    always_comb begin
        aux_rdata = 32'd0;
        case (ar_addr)
            12'h340: aux_rdata = host_b_rdata[31:0];
            12'h344: aux_rdata = host_b_rdata[63:32];
            12'h3AC: aux_rdata = host_b_rdata[31:0];
            12'h3B0: aux_rdata = host_b_rdata[63:32];
            12'h354: aux_rdata = reg_nblk;
            12'h35C: aux_rdata = {29'd0, reg_phase, reg_layer};
            12'h3B4: aux_rdata = {16'd0, seed_back_q};
            12'h37C: aux_rdata = {16'd0, sm_mask_q};
            12'h3B8: aux_rdata = {16'd0, seed_store_q};
            12'h39C: aux_rdata = sm_ridx[4] ? host_b_rdata[63:32] : host_b_rdata[31:0];
            12'h350, 12'h358, 12'h394, 12'h3A0, 12'h3A4: aux_rdata = host_b_rdata[31:0];
            default: aux_rdata = 32'd0;
        endcase
    end

endmodule
