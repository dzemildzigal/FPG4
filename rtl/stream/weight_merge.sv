// weight_merge.sv
//
// The three-port weight read merge of docs/rtl-plan.md 5.191.5. The compiler splits a layer's 9-beat weight groups
// across N parallel HP read ports in round-robin order: group g lives in port p = g mod N. Each port streams groups
// in order; this block buffers each port in a small FIFO and emits the global beat stream in group order.
//
// The FIFO depth is in beats. Two groups (18 beats) per port let a non-selected port absorb a full group while the
// output consumes another port. `in_ready` goes low when a port FIFO is full, which backpressures that port's AXI
// read master directly.
`timescale 1ns/1ps

module weight_merge
#(
    parameter int unsigned PORTS       = 3,
    parameter int unsigned GROUP_BEATS = 9,
    parameter int unsigned DEPTH       = 16,
    parameter int unsigned AW          = 4       // pointer width; DEPTH must equal 2**AW
)(
    input  logic              clk,
    input  logic              clr,
    input  logic              start,
    input  logic [31:0]       total_groups,

    input  logic              in_valid[PORTS],
    output logic              in_ready[PORTS],
    input  logic [63:0]       in_data[PORTS],

    output logic              out_valid,
    input  logic              out_ready,
    output logic [63:0]       out_data,
    output logic              out_last,

    output logic              busy,
    output logic              done,
    output logic [31:0]       groups_done,
    output logic [31:0]       beats_done
);

    logic [63:0]  fmem [PORTS][DEPTH];
    logic [AW-1:0] wp [PORTS];
    logic [AW-1:0] rp [PORTS];
    logic [AW:0]   cnt [PORTS];

    logic        active_q, done_q;
    logic [31:0] total_q, gdone_q, bdone_q;
    logic [1:0]  port_q;       // current global group's port (PORTS <= 4)
    logic [4:0]  beat_q;       // beat inside a group, 0..GROUP_BEATS-1

    wire cur_ok = (PORTS == 1) ? 1'b1 : (port_q < 2'(PORTS));
    wire [1:0] cur_port = cur_ok ? port_q : 2'd0;

    assign out_valid = active_q && (cnt[cur_port] != '0);
    assign out_data  = fmem[cur_port][rp[cur_port]];
    assign out_last  = out_valid && (beat_q + 5'd1 == 5'(GROUP_BEATS)) &&
                       ((gdone_q + 32'd1) == total_q);
    assign busy      = active_q;
    assign done      = done_q;
    assign groups_done = gdone_q;
    assign beats_done  = bdone_q;

    always_comb begin
        for (int p = 0; p < PORTS; p++) in_ready[p] = active_q && (cnt[p] < (AW+1)'(DEPTH));
    end

    // Push and pop for each port in one block, with count unchanged when both happen together.
    always_ff @(posedge clk) begin
        if (clr) begin
            for (int p = 0; p < PORTS; p++) begin
                wp[p]  <= '0;
                rp[p]  <= '0;
                cnt[p] <= '0;
            end
            active_q <= 1'b0;
            done_q   <= 1'b0;
            total_q  <= 32'd0;
            gdone_q  <= 32'd0;
            bdone_q  <= 32'd0;
            port_q   <= 2'd0;
            beat_q   <= 5'd0;
        end else begin
            done_q <= 1'b0;

            if (start && !active_q) begin
                for (int p = 0; p < PORTS; p++) begin
                    wp[p]  <= '0;
                    rp[p]  <= '0;
                    cnt[p] <= '0;
                end
                total_q  <= total_groups;
                gdone_q  <= 32'd0;
                bdone_q  <= 32'd0;
                port_q   <= 2'd0;
                beat_q   <= 5'd0;
                if (total_groups == 32'd0) begin
                    active_q <= 1'b0;
                    done_q   <= 1'b1;
                end else begin
                    active_q <= 1'b1;
                end
            end else if (active_q) begin
                // Input side.
                for (int p = 0; p < PORTS; p++) begin
                    if (in_valid[p] && in_ready[p]) begin
                        fmem[p][wp[p]] <= in_data[p];
                        wp[p] <= wp[p] + 1'b1;
                    end
                end

                // Output side.
                if (out_valid && out_ready) begin
                    rp[cur_port] <= rp[cur_port] + 1'b1;
                    bdone_q <= bdone_q + 32'd1;
                    if (beat_q + 5'd1 == 5'(GROUP_BEATS)) begin
                        beat_q <= 5'd0;
                        if ((gdone_q + 32'd1) == total_q) begin
                            active_q <= 1'b0;
                            done_q   <= 1'b1;
                            gdone_q  <= gdone_q + 32'd1;
                        end else begin
                            gdone_q <= gdone_q + 32'd1;
                            port_q  <= (cur_port == 2'(PORTS - 1)) ? 2'd0 : (cur_port + 2'd1);
                        end
                    end else begin
                        beat_q <= beat_q + 5'd1;
                    end
                end

                // Per-port counts, after push and pop decisions.
                for (int p = 0; p < PORTS; p++) begin
                    logic push_p, pop_p;
                    push_p = in_valid[p] && in_ready[p];
                    pop_p  = out_valid && out_ready && (cur_port == 2'(p));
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
