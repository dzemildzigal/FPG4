// tb/tb_axis_gearbox.sv
//
// The gate for `axis_gearbox`: four bytes per beat in, the same bytes out in order, one per clock.
//
// WHAT THIS BENCH DOES NOT DO. It does not test back pressure for long runs, because the gearbox holds one beat and
// the only stall it can see is `m_ready` low for a few clocks. That case is the second half of the run.
`timescale 1ns/1ps

module tb_axis_gearbox;
    logic        clk = 1'b0;
    logic        clr = 1'b1;
    logic [31:0] tdata = '0;
    logic        tvalid = 1'b0;
    logic        tready;
    logic        tlast = 1'b0;
    logic [3:0]  tkeep = 4'hF;
    logic [7:0]  m_byte;
    logic        m_valid;
    logic        m_ready = 1'b1;
    logic [31:0] beats;
    logic        last_seen;

    always #5 clk = ~clk;

    axis_gearbox dut (
        .clk(clk), .clr(clr),
        .s_axis_tdata(tdata), .s_axis_tvalid(tvalid), .s_axis_tready(tready), .s_axis_tlast(tlast), .s_axis_tkeep(tkeep),
        .m_byte(m_byte), .m_valid(m_valid), .m_ready(m_ready),
        .beats(beats), .last_seen(last_seen));

    int checks = 0, fails = 0;

    // The predicted byte sequence: a beat of four bytes delivers them low byte first, which is the order the store
    // needs because the bridge takes payload codes 0 to 15 and then the scale.
    int unsigned exp_q[$];

    // A BEAT IS TAKEN ON THE FIRST POSEDGE where valid and ready are both high, and a bench that guesses when that
    // edge arrives gets it wrong: my first version set `tvalid` and then waited a negedge, so the gearbox sampled the
    // beat ONE CLOCK BEFORE the task began checking, took it twice, and the last beat never arrived. The design
    // already counts beats, so the bench watches that counter and cannot disagree with the hardware.
    task automatic send(input logic [31:0] d, input logic last, input logic [3:0] keep = 4'hF);
        logic [31:0] n0;

        @(negedge clk);                       // align to a negedge, so nothing is sampled mid drive
        tdata  = d;
        tlast  = last;
        tkeep  = keep;
        tvalid = 1'b1;
        n0 = beats;
        // THE BEAT COUNTER IS READ AFTER THE NON-BLOCKING UPDATE LANDS, NOT AT THE EDGE. Verilog runs every process in
        // the active region and applies non-blocking updates afterwards, so `while (beats == n0) @(posedge clk)` reads
        // the OLD count at the very edge the beat was taken, waits one clock more, and TAKES THE SAME BEAT TWICE. The
        // single beat design hid this because `tready` fell after the first take, and a queue of four exposed it.
        @(posedge clk);
        #1;
        while (beats == n0) begin
            @(posedge clk);
            #1;
        end
        tvalid = 1'b0;
           tlast  = 1'b0;
           tkeep  = 4'hF;
        for (int b = 0; b < 4; b++) if (keep[b]) exp_q.push_back((d >> (8*b)) & 32'hFF);
    endtask

    // THE BYTES ARE CAPTURED AS THEY COME, not collected afterwards. A consumer that runs only between sends sees
    // nothing, because the gearbox delivers a byte on the clocks the sender is idle.
    logic [7:0] got_q[$];
    always @(posedge clk) if (m_valid && m_ready && !clr) got_q.push_back(m_byte);

    // One clock at a time, take whatever the gearbox offers and compare against the queue.
    task automatic collect(input int n);
        int guard = 0;
        while (got_q.size() < n && guard < 2000) begin
            @(negedge clk);
            guard++;
        end
        if (got_q.size() < n) begin
            fails++;
            $display("FAIL the gearbox delivered %0d bytes of %0d", got_q.size(), n);
            return;
        end
        for (int i = 0; i < n; i++) begin
            checks++;
            if (exp_q.size() == 0 || got_q[i] !== 8'(exp_q[i])) begin
                fails++;
                if (fails <= 8) $display("FAIL byte %0d got %02h want %02h", i, got_q[i],
                                         exp_q.size() ? 8'(exp_q[i]) : 8'hxx);
            end
        end
        repeat (n) if (exp_q.size() != 0) void'(exp_q.pop_front());
        got_q.delete();
    endtask

    initial begin
        repeat (3) @(negedge clk);
        clr = 1'b0;
        repeat (2) @(negedge clk);

        // 1: five beats, twenty bytes, no stall under run
        send(32'h44332211, 1'b0);
        send(32'h88776655, 1'b0);
        send(32'hCCBBAA99, 1'b0);
        send(32'h00FF00FF, 1'b0);
        send(32'h5A5A5A5A, 1'b1);
        collect(20);
        checks++;
        if (exp_q.size() != 0) begin fails++; $display("FAIL %0d bytes were never delivered", exp_q.size()); end
        checks++;
        if (beats != 32'd5) begin fails++; $display("FAIL beat count %0d want 5", beats); end
        checks++;
        if (!last_seen) begin fails++; $display("FAIL the last flag never stuck"); end

        // 2: a stall in the middle. m_ready low for seven clocks, and the byte must survive it.
        m_ready = 1'b0;
        send(32'h04030201, 1'b0);
        repeat (7) @(negedge clk);
        m_ready = 1'b1;
        collect(4);
        checks++;
        if (exp_q.size() != 0) begin fails++; $display("FAIL a byte was lost across the stall"); end

        // 3: WITH A QUEUE, READY STAYS HIGH. One beat in a queue of four must leave room for three more.
        send(32'h0D0C0B0A, 1'b0);
        @(negedge clk);
        checks++;
        if (tready !== 1'b1) begin fails++; $display("FAIL tready went low with room in the queue"); end
        collect(4);

        // 3b: FOUR BEATS WITH THE CONSUMER STOPPED, THEN ALL SIXTEEN BYTES IN ORDER. This is the case the queue exists
        // for: the DMA streams while the store packs. The fifth beat must find no room.
        m_ready = 1'b0;
        send(32'h04030201, 1'b0);
        send(32'h08070605, 1'b0);
        send(32'h0C0B0A09, 1'b0);
        send(32'h100F0E0D, 1'b1);
        @(negedge clk);
        checks++;
        if (tready !== 1'b0) begin fails++; $display("FAIL the queue took a fifth beat, it only holds four"); end
        m_ready = 1'b1;
        collect(16);
        checks++;
        if (exp_q.size() != 0) begin
            fails++;
            $display("FAIL %0d bytes were lost while the consumer was stopped", exp_q.size());
        end
        checks++;
        if (!last_seen) begin fails++; $display("FAIL the last flag was lost with the queue full"); end

        // 4: a partial last beat. The store is 374 bytes, so the final beat carries two live bytes. Without the byte
        // enables the gearbox delivers two phantom bytes and the bridge counts 376 instead of 374.
        send(32'hAABBCCDD, 1'b0);
        send(32'h11223344, 1'b1, 4'h3);          // only bytes 44 and 33 are live
        collect(6);
        checks++;
        if (exp_q.size() != 0) begin
            fails++;
            $display("FAIL %0d bytes were never delivered after the partial beat", exp_q.size());
        end
        checks++;
        if (got_q.size() != 0) begin
            fails++;
            $display("FAIL %0d phantom bytes were delivered after the partial beat", got_q.size());
        end

        if (checks == 0) begin fails++; $display("FAIL nothing was compared"); end
        if (fails == 0) $display("AXIS_GEARBOX PASS: %0d checks, 0 failures", checks);
        else            $display("AXIS_GEARBOX FAIL: %0d checks, %0d failures", checks, fails);
        if (fails != 0) $fatal(1, "gate failed");
        $finish;
    end

endmodule
