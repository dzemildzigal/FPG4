// weight_merge3.sv
//
// THREE-PORT PARALLEL WEIGHT MERGE (docs/rtl-plan.md 5.191.5a).
//
// One port carries one chunk of every 9-beat weight group. The compiler stripes group g into three 3-beat chunks:
//   port 0: beats 0,1,2   port 1: beats 3,4,5   port 2: beats 6,7,8
// so port p's DDR substream is all its chunks back to back. A serial 9-to-1 merge would cap the fabric at one
// 64-bit beat per clock (800 MB/s at 100 MHz). This block instead keeps one small FIFO per port and emits ONE BEAT
// FROM EACH PORT IN THE SAME CLOCK, after all three FIFOs hold a beat. The output is therefore 192 bits per clock
// (2.4 GB/s raw at 100 MHz), in the exact lockstep order the parallel unpacker expects.
//
// Backpressure is per port: `in_ready[p]` is low when that port's FIFO is full and no pop frees a slot this clock.
// The read master connects its `beat_ready` directly, so a full FIFO stalls only its own AXI channel.
// `n_tuples` is the number of lockstep triples to transfer: 3 * groups = 6 * tiles = each port's beat count.
`timescale 1ns/1ps

module weight_merge3 #(
    parameter int unsigned PORTS = 3,
    parameter int unsigned DEPTH = 32,
    parameter int unsigned AW    = 5       // DEPTH = 2**AW
)(
    input  logic              clk,
    input  logic              clr,
    input  logic              start,
    input  logic [31:0]       n_tuples,

    input  logic              in_valid[PORTS],
    output logic              in_ready[PORTS],
    input  logic [63:0]       in_data[PORTS],

    output logic              out_valid,
    input  logic              out_ready,
    output logic [63:0]       out_data[PORTS],
    output logic              out_last,

    output logic              busy,
    output logic              done,
    output logic [31:0]       tuples_done
);

    // THREE ONE-DIMENSIONAL DISTRIBUTED RAMS, NOT ONE REGISTER BANK.
    // A register bank with a 32:1 read mux per port cost 1,931 LUT and 6,144 flip-flops.
    // The same storage as LUTRAM uses roughly 200 LUT and no flip-flops for the memory bits.
    (* ram_style = "distributed" *) logic [63:0] fmem0 [0:DEPTH-1];
    (* ram_style = "distributed" *) logic [63:0] fmem1 [0:DEPTH-1];
    (* ram_style = "distributed" *) logic [63:0] fmem2 [0:DEPTH-1];
    logic [AW-1:0] wp[PORTS];
    logic [AW-1:0] rp[PORTS];
    logic [AW:0]   cnt[PORTS];

    logic          active_q, done_q;
    logic [31:0]   total_q, td_q, left_q;

    wire all_nonempty = (cnt[0] != '0) && (cnt[1] != '0) && (cnt[2] != '0);
    assign out_valid  = active_q && all_nonempty;
    assign out_last   = out_valid && out_ready && ((td_q + 32'd1) == total_q);
    assign busy       = active_q;
    assign done       = done_q;
    assign tuples_done = td_q;

    always_comb begin
        out_data[0] = fmem0[rp[0]];
        out_data[1] = fmem1[rp[1]];
        out_data[2] = fmem2[rp[2]];
        for (int p = 0; p < PORTS; p++) begin
            in_ready[p] = active_q && ((cnt[p] < (AW+1)'(DEPTH)) || (out_valid && out_ready));
        end
    end

    always_ff @(posedge clk) begin
        if (clr) begin
            for (int p = 0; p < PORTS; p++) begin
                wp[p] <= '0;
                rp[p] <= '0;
                cnt[p] <= '0;
            end
            active_q <= 1'b0;
            done_q   <= 1'b0;
            total_q  <= 32'd0;
            td_q     <= 32'd0;
            left_q   <= 32'd0;
        end else begin
            done_q <= 1'b0;
            if (start && !active_q) begin
                for (int p = 0; p < PORTS; p++) begin
                    wp[p] <= '0;
                    rp[p] <= '0;
                    cnt[p] <= '0;
                end
                total_q <= n_tuples;
                td_q    <= 32'd0;
                left_q  <= n_tuples;
                if (n_tuples == 32'd0) begin
                    active_q <= 1'b0;
                    done_q   <= 1'b1;
                end else begin
                    active_q <= 1'b1;
                end
            end else if (active_q) begin
                if (out_valid && out_ready) begin
                    td_q <= td_q + 32'd1;
                    if (left_q == 32'd1) begin
                        left_q   <= 32'd0;
                        active_q <= 1'b0;
                        done_q   <= 1'b1;
                    end else begin
                        left_q <= left_q - 32'd1;
                    end
                end
                // Explicit per-port writes keep the three arrays simple dual-port
                // distributed RAMs: one synchronous write, one asynchronous read.
                if (in_valid[0] && in_ready[0]) fmem0[wp[0]] <= in_data[0];
                if (in_valid[1] && in_ready[1]) fmem1[wp[1]] <= in_data[1];
                if (in_valid[2] && in_ready[2]) fmem2[wp[2]] <= in_data[2];
                for (int p = 0; p < PORTS; p++) begin
                    logic push_p, pop_p;
                    push_p = in_valid[p] && in_ready[p];
                    pop_p  = out_valid && out_ready;
                    if (push_p) wp[p] <= wp[p] + 1'b1;
                    if (pop_p)  rp[p] <= rp[p] + 1'b1;
                    case ({push_p, pop_p})
                        2'b10: cnt[p] <= cnt[p] + 1'b1;
                        2'b01: cnt[p] <= cnt[p] - 1'b1;
                        default: ;
                    endcase
                end
            end
        end
    end

endmodule
