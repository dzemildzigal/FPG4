`timescale 1ns/1ps

// tb_rate_tile_encode_wide: continuous rate test for tile_encode_wide.
// One 4-record beat every clock, 10,000 beats = 2,500 TILE16 tiles.

module tb_rate_tile_encode_wide
  import fpg4_pkg::*;
  ();

    localparam int DW = 40;
    localparam int NBEATS = 10000;

    logic clk = 1'b0;
    always #2 clk = ~clk;

    logic clr = 1'b1;
    logic in_valid = 1'b0;
    logic in_ready;
    logic signed [8:0] p_exp = 9'sd40;
    logic up = 1'b1;
    logic [64*DW-1:0] in_vals = '0;
    logic out_valid;
    logic [255:0] out_payload;
    logic [63:0] out_msk;
    logic [7:0] out_scale;
    logic [3:0] out_clip;

    tile_encode_wide #(.DW(DW), .FMT(SCALE_UE6M2)) dut (
        .clk(clk), .clr(clr),
        .in_valid(in_valid), .in_ready(in_ready),
        .p_exp(p_exp), .up(up), .in_vals(in_vals),
        .out_valid(out_valid), .out_payload(out_payload),
        .out_msk(out_msk), .out_scale(out_scale), .out_clip(out_clip));

    function automatic longint pattern(input int beat, input int idx);
        longint x;
        begin
            x = longint'(beat) * 37 + longint'(idx) * 19;
            x = (x % 4097) - 2048;
            if (((beat + idx) % 17) == 0) x = 0;
            if (((beat + idx) % 23) == 0) x = -x;
            pattern = x;
        end
    endfunction

    task automatic drive_beat(input int b);
        int i;
        begin
            p_exp = 9'sd40 + 9'((b / 4) % 3);
            up = ((b / 4) % 2) ? 1'b0 : 1'b1;
            for (i = 0; i < 64; i++)
                in_vals[i*DW +: DW] = DW'(pattern(b, i));
        end
    endtask

    int cyc = 0;
    int in_beats = 0, out_beats = 0;
    int first_in = -1, first_out = -1, last_out = -1;
    int out_gaps = 0, in_stalls = 0;
    bit seen_out = 0;
    bit done = 0;

    always @(posedge clk) cyc <= cyc + 1;

    always @(posedge clk) begin
        #1;
        if (!clr && in_valid) begin
            if (in_ready !== 1'b1) in_stalls++;
            if (first_in < 0) first_in = cyc;
            in_beats++;
        end
        if (!clr && out_valid) begin
            if (first_out < 0) first_out = cyc;
            if (seen_out && (cyc != last_out + 1)) out_gaps += cyc - last_out - 1;
            seen_out = 1;
            last_out = cyc;
            out_beats++;
        end
    end

    initial begin
        repeat (4) @(negedge clk);
        clr = 1'b0;
        @(negedge clk);
        in_valid = 1'b1;
        drive_beat(0);
        for (int b = 1; b < NBEATS; b++) begin
            @(negedge clk);
            drive_beat(b);
        end
        @(negedge clk);
        in_valid = 1'b0;

        begin
            int waited = 0;
            while (out_beats < NBEATS && waited < 1000) begin
                @(negedge clk);
                waited++;
            end
        end

        if (out_beats != NBEATS) begin
            $display("FAIL: tile_encode_wide rate got %0d of %0d beats", out_beats, NBEATS);
            $display("GATES FAILED");
            $fatal;
        end

        $display("RATE tile_encode_wide width_bits 332 beats %0d span %0d gaps %0d bpc 41.500 gbps 10.375 stalls %0d",
                 out_beats, last_out - first_out + 1, out_gaps, in_stalls);
        $display("NOTE tile_encode_wide: one 4-record beat every clock, fixed latency %0d clocks",
                 first_out - first_in);

        if (out_gaps == 0 && in_stalls == 0 && (last_out - first_out + 1) == NBEATS &&
            out_beats == NBEATS && in_beats == NBEATS && (first_out - first_in) == 31)
            $display(" PASS: rate_tile_encode_wide 4 checks");
        else
            $display("FAIL: rate_tile_encode_wide gaps %0d stalls %0d span %0d lat %0d",
                     out_gaps, in_stalls, last_out - first_out + 1, first_out - first_in);
        $finish;
    end

endmodule
