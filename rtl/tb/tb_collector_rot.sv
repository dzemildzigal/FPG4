`timescale 1ns/1ps
// tb_collector_rot: collector_wide forward rotation against Python fixp_train.rot_fwd.
module tb_collector_rot;
    import fpg4_pkg::*;
    localparam int LANES = 64;
    localparam int BLOCK = 16;
    localparam int ROWS = 2;

    logic clk = 1'b0;
    always #5 clk = ~clk;

    logic clr = 1'b1;
    logic rot = 1'b1;
    logic v_valid = 1'b0;
    logic ser_valid = 1'b0;
    logic [7:0] ser_idx = '0;
    logic signed [ACC_W-1:0] ser_data[4];
    logic signed [ACC_W-1:0] q[BLOCK];
    logic qs[BLOCK];
    logic [BLOCK-1:0] qpos;
    logic signed [ACC_W-1:0] amax = '0;
    logic amax_ok, amax_take = 1'b0, amax_done;
    logic max_start, max_valid, max_last;
    logic signed [ACC_W-1:0] max_v[4];
    logic signed [ACC_W-1:0] mag_now[4];
    logic full, start, send;
    logic done = 1'b0;
    logic [1:0] groups;
    logic [31:0] drops;

    collector_wide #(.LANES(LANES), .BLOCK(BLOCK)) dut (
        .clk(clk), .clr(clr), .rot(rot),
        .v_valid(v_valid), .ser_valid(ser_valid), .ser_idx(ser_idx), .ser_data(ser_data),
        .q(q), .qs(qs), .qpos(qpos),
        .amax(amax), .amax_ok(amax_ok), .amax_take(amax_take), .amax_done(amax_done),
        .max_start(max_start), .max_valid(max_valid), .max_last(max_last),
        .max_v(max_v), .mag_now(mag_now),
        .full(full), .start(start), .done(done), .send(send),
        .groups(groups), .drops(drops));

    // behavioural magnitude and maximum unit, same contract as enc_share's amax16p
    function automatic logic [ACC_W-1:0] mag_of(input logic signed [ACC_W-1:0] v);
        logic [ACC_W-1:0] m;
        m = v[ACC_W-1] ? (~v + 48'd1) : v;
        return m;
    endfunction
    logic [ACC_W-1:0] max_acc;
    always_comb begin
        for (int k = 0; k < 4; k++) mag_now[k] = $signed(mag_of(max_v[k]));
    end
    always_ff @(posedge clk) begin
        if (clr) begin
            max_acc  <= '0;
            amax_done <= 1'b0;
        end else begin
            amax_done <= 1'b0;
            if (max_start) max_acc <= '0;
            if (max_valid) begin
                logic [ACC_W-1:0] m;
                m = max_acc;
                for (int k = 0; k < 4; k++) if (mag_of(max_v[k]) > m) m = mag_of(max_v[k]);
                max_acc <= m;
                if (max_last) amax_done <= 1'b1;
            end
        end
    end

    int checks = 0, errors = 0, blocks = 0;
    task automatic check(input string what, input logic [63:0] got, input logic [63:0] want);
        checks++;
        if (got !== want) begin
            errors++;
            if (errors < 20) $display("FAIL: block %0d %s got %0h want %0h", blocks, what, got, want);
        end
    endtask

    logic signed [47:0] row_vals[LANES];
    logic [47:0] em_all[ROWS*4][BLOCK];
    logic [15:0] ep_all[ROWS*4], es_all[ROWS*4];
    logic [47:0] exp_mag[BLOCK];
    logic [15:0] exp_pos, exp_sgn;
    int fd, n, r, vp;
    logic [47:0] got_mag[BLOCK];
    logic [15:0] got_pos, got_sgn;

    // capture and check one block on start, then acknowledge done
    always @(negedge clk) begin
        if (!clr && (start === 1'b1)) begin
            got_pos = '0; got_sgn = '0;
            for (int i = 0; i < BLOCK; i++) begin
                got_mag[i] = q[i];
                if (qs[i]) got_sgn[i] = 1'b1;
                got_pos[i] = qpos[i];
            end
            // expected values for this block from the fixture
            check("pos", {48'd0, got_pos}, {48'd0, ep_all[blocks]});
            check("signs", {48'd0, got_sgn}, {48'd0, es_all[blocks]});
            for (int i = 0; i < BLOCK; i++) check($sformatf("mag %0d", i), {16'd0, got_mag[i]}, {16'd0, em_all[blocks][i]});
            blocks++;
            done <= 1'b1;
        end
    end


    initial begin
        for (int k = 0; k < 4; k++) ser_data[k] = '0;
        fd = $fopen("tb/vec_collector_rot.txt", "r");
        if (fd == 0) $fatal(1, "no vec_collector_rot.txt");
        n = $fscanf(fd, "%d", r);
        repeat (4) @(negedge clk);
        clr = 1'b0;
        repeat (2) @(negedge clk);
        for (int row = 0; row < ROWS; row++) begin
            // read row values
            for (int i = 0; i < LANES; i++) begin
                logic [47:0] t;
                n = $fscanf(fd, "%h", t);
                row_vals[i] = $signed(t);
            end
            // read the four expected blocks into the global expected arrays
            for (int b = 0; b < 4; b++) begin
                for (int i = 0; i < BLOCK; i++) begin
                    logic [47:0] t;
                    n = $fscanf(fd, "%h", t);
                    em_all[row * 4 + b][i] = t;
                end
                n = $fscanf(fd, "%h %h", ep_all[row * 4 + b], es_all[row * 4 + b]);
            end
            // feed the row as sixteen groups of four lanes
            for (int g = 0; g < 16; g++) begin
                @(negedge clk);
                ser_valid = 1'b1;
                ser_idx   = 8'(g * 4);
                for (int k = 0; k < 4; k++) ser_data[k] = row_vals[g * 4 + k];
            end
            @(negedge clk);
            ser_valid = 1'b0;
            v_valid = 1'b1;
            @(negedge clk);
            v_valid = 1'b0;
            // wait for the four blocks of this row; expected values change per block
            for (int b = 0; b < 4; b++) begin
                int tmo;
                tmo = 0;
                while ((blocks <= row * 4 + b) && (tmo < 40000)) begin
                    @(negedge clk);
                    tmo++;
                end
                if (tmo >= 40000) begin
                    $display("FAIL: row %0d block %0d timeout blocks=%0d", row, b, blocks);
                    errors++;
                end
            end
        end
        check("drops", {32'd0, drops}, 64'd0);
        $display("COLLECTOR_ROT %0d blocks, %0d checks, %0d failures", blocks, checks, errors);
        if (errors == 0) $display(" PASS: collector_wide rotation, %0d blocks, %0d checks, 0 failures", blocks, checks);
        else $display("FAIL: collector_wide rotation, %0d failures", errors);
        $finish;
    end
endmodule
