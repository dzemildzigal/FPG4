`timescale 1ns/1ps

// step_walk: every block of one tensor through `optim_loop`, in address order, once each.
//
// THE UNIT IS ONE TENSOR. `optim_loop` answers one block of sixteen along K; a tensor is `blocks x columns` of those, and
// layer nought's weight alone is three thousand one hundred and thirty-six of them. This block is the walk: it puts one
// block address on the memory, holds the record while the loop works, and writes the four moved records back at the
// same address.
//
// THE MEMORY ANSWERS ONE CLOCK LATE, which is what a block RAM does. The address goes out, the record comes back
// registered, and the walk unpacks it. Nothing here is combinational on a memory output.
//
// THE STORE IS A RECORD, NOT A TENSOR. `wc` and `ws` arrive packed exactly as `store_project` answers them: sixteen
// four-bit codes and one eight-bit scale in seventy-two bits. The optimizer never transposes anything — the sixteen
// codes in a record are sixteen consecutive K values of one column, which is the read the tile bank already does.
//
// A BLOCK IS WRITTEN WHETHER OR NOT IT MOVED. A skipped write would be an optimisation only if the memory were told
// which blocks changed, and nothing tracks that; a write is one clock against sixty-one for the arithmetic.

module step_walk
  import fpg4_pkg::*;
  #(
    parameter int unsigned N    = 16,
    parameter int unsigned MW   = 16,      // momentum mantissa: sixteen for a weight, forty for a bias
    parameter int unsigned VW   = 40,
    parameter int unsigned EW   = 11,
    parameter int unsigned GW   = 48,
    parameter int unsigned PW   = 7,
    parameter int unsigned WW   = 8,
    parameter int unsigned AW   = 48,
    parameter int unsigned QUNITS = 2,
    parameter bit          STOCH = 1'b0,
    parameter bit          R6    = 1'b1,
    parameter bit          BIAS  = 1'b0
  ) (
    input  logic                 clk,
    input  logic                 clr,
    input  logic                 start,
    input  logic [31:0]          nblk,       // blocks in this tensor
    input  logic [PW-1:0]        P,
    input  logic [PW-1:0]        pg,
    input  logic signed [AW-1:0] ct,
    input  logic signed [AW-1:0] at_in,
    input  logic [63:0]          seed_bus,

    // the state, read as one record a block
    output logic                 rd_en,
    output logic [31:0]          rd_addr,
    input  logic [N*MW-1:0]      rd_mm,
    input  logic signed [EW-1:0] rd_me,
    input  logic [N*VW-1:0]      rd_vm,
    input  logic [N*EW-1:0]      rd_ve,
    input  logic [WW-1:0]        rd_ws,
    input  logic [N*4-1:0]       rd_wc,
    input  logic [N*GW-1:0]      rd_g,

    // the same records, moved
    output logic                 wr_en,
    output logic [31:0]          wr_addr,
    output logic [N*MW-1:0]      wr_mm,
    output logic signed [EW-1:0] wr_me,
    output logic [N*VW-1:0]      wr_vm,
    output logic [N*EW-1:0]      wr_ve,
    output logic [WW-1:0]        wr_ws,
    output logic [N*4-1:0]       wr_wc,
    output logic [N*64-1:0]      dw_o,       // the step of the block being written
    output logic [N*64-1:0]      err_o,
    output logic [31:0]          nwalk,
    output logic [15:0]          hot_o, clip_o, inj_o,
    output logic                 busy,
    output logic                 done
  );

    typedef enum logic [2:0] {S_IDLE, S_RD, S_LOAD, S_WAIT, S_WR, S_LAST} state_t;
    state_t st;

    logic [PW-1:0]        P_q, pg_q;
    logic signed [AW-1:0] ct_q, at_q;
    logic [31:0]          addr_q, last_q, walked_q;
    logic                 took;

    // unpacked forms of the incoming record
    logic signed [MW-1:0]   mm_i[N];
    logic signed [EW-1:0]   me_i, ve_i[N];
    logic [VW-1:0]          vm_i[N];
    logic [3:0]             wc_i[N];
    logic [WW-1:0]          ws_i;
    logic signed [GW-1:0]   g_i[N];

    always_comb begin
        for (int i = 0; i < N; i++) begin
            mm_i[i] = rd_mm[i*MW +: MW];
            vm_i[i] = rd_vm[i*VW +: VW];
            wc_i[i] = rd_wc[i*4 +: 4];
            g_i[i]  = rd_g[i*GW +: GW];
            ve_i[i] = rd_ve[i*EW +: EW];
        end
        me_i = rd_me;
        ws_i = rd_ws;
    end

    // the loop
    logic                 l_start;
    logic signed [MW-1:0] l_mm_o[N];
    logic signed [EW-1:0] l_me_o, l_ve_o[N];
    logic [VW-1:0]        l_vm_o[N];
    logic [WW-1:0]        l_ws_o;
    logic [3:0]           l_wc_o[N];
    logic signed [63:0]   l_dw[N], l_err[N];
    logic [4:0]           l_hot, l_inj;
    logic [5:0]           l_clip;
    logic                 l_eclip, l_busy, l_done;

    optim_loop #(.N(N), .MW(MW), .VW(VW), .EW(EW), .GW(GW), .PW(PW), .WW(WW), .AW(AW),
                 .QUNITS(QUNITS), .STOCH(STOCH), .R6(R6), .BIAS(BIAS)) u_loop (
        .clk(clk), .clr(clr), .start(l_start), .P(P_q), .pg(pg_q), .ct(ct_q), .at(at_q),
        .me(me_i), .mm(mm_i), .ve_i(ve_i), .vm_i(vm_i), .g(g_i), .ws(ws_i), .wc(wc_i), .seed_bus(seed_bus),
        .mm_o(l_mm_o), .me_o(l_me_o), .ve_o(l_ve_o), .vm_o(l_vm_o), .ws_o(l_ws_o), .wc_o(l_wc_o),
        .dw_o(l_dw), .err_o(l_err), .hot_o(l_hot), .clip_o(l_clip), .inj_o(l_inj),
        .enc_clip_o(l_eclip), .busy(l_busy), .done(l_done));

    always_ff @(posedge clk) begin
        if (clr) begin
            st       <= S_IDLE;
            rd_en    <= 1'b0;
            wr_en    <= 1'b0;
            rd_addr  <= '0;
            wr_addr  <= '0;
            addr_q   <= '0;
            last_q   <= '0;
            walked_q <= '0;
            l_start  <= 1'b0;
            took     <= 1'b0;
            done     <= 1'b0;
            P_q      <= '0;
            pg_q     <= '0;
            ct_q     <= '0;
            at_q     <= '0;
            hot_o    <= '0;
            clip_o   <= '0;
            inj_o    <= '0;
            wr_mm <= '0;
            wr_wc <= '0;
            wr_vm <= '0;
            wr_ve <= '0;
            dw_o  <= '0;
            err_o <= '0;
            wr_me <= '0;
            wr_ws <= '0;
        end else begin
            l_start <= 1'b0;
            rd_en   <= 1'b0;
            wr_en   <= 1'b0;
            done    <= 1'b0;
            case (st)
                S_IDLE: begin
                    if (start) begin
                        P_q     <= P;
                        pg_q    <= pg;
                        ct_q    <= ct;
                        at_q    <= at_in;
                        last_q  <= nblk;
                        addr_q  <= '0;
                        walked_q <= '0;
                        st      <= S_RD;
                    end
                end
                // one address out; the record comes back on the next clock
                S_RD: begin
                    rd_addr <= addr_q;
                    rd_en   <= 1'b1;
                    st      <= S_LOAD;
                end
                // THE RECORD LANDS HERE. The memory answered during `S_RD`, and the register that holds it is
                // written at the end of this clock, so firing the loop in this state would feed it the PREVIOUS
                // block - which is exactly what the first run of this bench saw: every second moment unknown,
                // because the register that held block nought was never written.
                S_LOAD: begin
                    st <= S_WAIT;
                end
                // THE RECORD LANDS HERE. The memory answered during `S_RD` and the register that holds it is written
                // at the end of this clock, so firing the loop in `S_LOAD` would feed it the PREVIOUS block. The first
                // run of this bench did exactly that: every second moment came back unknown, because the register
                // that held block nought had never been written when block nought's loop started.
                S_WAIT: begin
                    if (!took) begin
                        l_start <= 1'b1;
                        took    <= 1'b1;
                    end
                    if (l_done) begin
                        wr_addr <= addr_q;
                        for (int i = 0; i < N; i++) begin
                            // A PACKED RECORD TAKES AN ELEMENT SLICE, NOT AN INDEX. `wr_mm[i] <= l_mm_o[i]` assigns
                            // ONE BIT - bit i - and truncates the sixteen-bit value into it, so element nought got a
                            // zero and every later element stayed unknown.
                            wr_mm[i*MW +: MW] <= l_mm_o[i];
                            wr_wc[i*4  +: 4]  <= l_wc_o[i];
                            wr_vm[i*VW +: VW] <= l_vm_o[i];
                            wr_ve[i*EW +: EW] <= l_ve_o[i];
                            dw_o[i*64  +: 64] <= l_dw[i];
                            err_o[i*64 +: 64] <= l_err[i];
                        end
                        wr_me    <= l_me_o;
                        wr_ws    <= l_ws_o;
                        hot_o    <= hot_o + 16'(l_hot);
                        clip_o   <= clip_o + 16'(l_clip);
                        inj_o    <= inj_o + 16'(l_inj);
                        walked_q <= walked_q + 32'd1;
                        took     <= 1'b0;
                        st       <= S_WR;
                    end
                end
                S_WR: begin
                    wr_en <= 1'b1;
                    if (addr_q + 32'd1 >= last_q) st <= S_LAST;
                    else begin
                        addr_q <= addr_q + 32'd1;
                        st     <= S_RD;
                    end
                end
                S_LAST: begin
                    done <= 1'b1;
                    st   <= S_IDLE;
                end
                default: st <= S_IDLE;
            endcase
        end
    end

    assign nwalk = walked_q;
    assign busy  = (st != S_IDLE);

endmodule
