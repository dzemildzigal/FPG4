`timescale 1ns/1ps
// hadamard16_ser: serial 16-point Sylvester Hadamard transform with a distributed-RAM bank.
//
// One shared add/subtract unit and one 16-entry LUTRAM bank replace the 64 parallel adders of the pipelined block.
// The external controller streams the sixteen inputs one per clock with load_en/load_idx/load_x, pulses start, waits
// for done_o, then reads the sixteen results one per clock with rd_idx/rd_y. A block takes 16 load + 128 butterfly
// + 16 read clocks. The result is bit-identical to hadamard16 with the same sign order.
module hadamard16_ser
  import fpg4_pkg::*;
#(
    parameter int W  = 48,
    parameter int OW = W + 4
)(
    input  logic                 clk,
    input  logic                 clr,
    input  logic                 load_en,
    input  logic [3:0]           load_idx,
    input  logic signed [W-1:0]  load_x,
    input  logic [15:0]          in_sign,
    input  logic                 start,
    output logic                 busy,
    output logic                 done_o,
    input  logic [3:0]           rd_idx,
    output logic signed [OW-1:0] rd_y
);

    localparam int B = 16;
    // D = distributed LUTRAM: single write port per clock; asynchronous read port. No reset, so synthesis infers memory.
    (* ram_style = "distributed" *) logic signed [OW-1:0] arr[0:B-1];
    logic signed [OW-1:0] t_a, t_b;
    logic [1:0] stage;
    logic [2:0] pair;
    logic active;
    logic done_q;

    typedef enum logic [2:0] {
        S_IDLE = 3'd0, S_RA = 3'd1, S_RB = 3'd2, S_SUM = 3'd3, S_DIF = 3'd4
    } st_e;
    st_e st;

    // pair (i, i + h) for h = 1, 2, 4, 8: insert a zero bit at position `stage`
    logic [3:0] a_idx, b_idx;
    always_comb begin
        unique case (stage)
            2'd0: a_idx = {pair[2:0], 1'b0};
            2'd1: a_idx = {pair[2], pair[1], 1'b0, pair[0]};
            2'd2: a_idx = {pair[2], 1'b0, pair[1:0]};
            default: a_idx = {1'b0, pair[2:0]};
        endcase
        b_idx = a_idx | (4'b0001 << stage);
    end

    // shared single-port write path: load writes one input; SUM/DIF writes the butterfly result
    logic [3:0] bf_idx;
    assign bf_idx = (st == S_DIF) ? b_idx : a_idx;
    // One add/subtract carry chain replaces two adders and a 52-bit mux. The subtraction enters `t_b` inverted with a
    // carry of one, the same two's complement rule the lane tree uses. The low OW bits are identical to a - b.
    logic signed [OW:0] add_ext;
    logic signed [OW-1:0] wdata_bf;
    always_comb begin
        add_ext = {t_a[OW-1], t_a}
                + ({t_b[OW-1], t_b} ^ {(OW+1){(st == S_DIF)}})
                + {{OW{1'b0}}, (st == S_DIF)};
        wdata_bf = add_ext[OW-1:0];
    end
    logic bf_we;
    assign bf_we = (st == S_SUM) || (st == S_DIF);

    logic signed [OW-1:0] load_ext, load_val;
    always_comb begin
        load_ext = OW'(load_x);
        load_val = in_sign[load_idx] ? -load_ext : load_ext;
    end
    logic arr_we;
    logic [3:0] arr_waddr;
    logic signed [OW-1:0] arr_wdata;
    always_comb begin
        if (load_en) begin
            arr_we    = 1'b1;
            arr_waddr = load_idx;
            arr_wdata = load_val;
        end else begin
            arr_we    = bf_we;
            arr_waddr = bf_idx;
            arr_wdata = wdata_bf;
        end
    end
    always_ff @(posedge clk) begin
        if (arr_we) arr[arr_waddr] <= arr_wdata;
    end

    // single asynchronous read port: external read when idle, butterfly read during RA/RB
    logic [3:0] raddr;
    logic signed [OW-1:0] rd;
    always_comb begin
        if (st == S_IDLE) raddr = rd_idx;
        else              raddr = (st == S_RB) ? b_idx : a_idx;
        rd = arr[raddr];
    end
    assign rd_y = rd;

    always_ff @(posedge clk) begin
        if (clr) begin
            st <= S_IDLE;
            t_a <= '0; t_b <= '0;
            stage <= 2'd0; pair <= 3'd0;
            active <= 1'b0; done_q <= 1'b0;
        end else begin
            done_q <= 1'b0;
            case (st)
                S_IDLE: begin
                    if (start) begin
                        stage  <= 2'd0;
                        pair   <= 3'd0;
                        active <= 1'b1;
                        st     <= S_RA;
                    end
                end
                S_RA: begin
                    t_a <= rd;
                    st  <= S_RB;
                end
                S_RB: begin
                    t_b <= rd;
                    st  <= S_SUM;
                end
                S_SUM: st <= S_DIF;
                S_DIF: begin
                    if ((stage == 2'd3) && (pair == 3'd7)) begin
                        active <= 1'b0;
                        done_q <= 1'b1;
                        st     <= S_IDLE;
                    end else if (pair == 3'd7) begin
                        pair  <= 3'd0;
                        stage <= stage + 2'd1;
                        st    <= S_RA;
                    end else begin
                        pair <= pair + 3'd1;
                        st   <= S_RA;
                    end
                end
                default: st <= S_IDLE;
            endcase
        end
    end

    assign busy   = active;
    assign done_o = done_q;

endmodule
