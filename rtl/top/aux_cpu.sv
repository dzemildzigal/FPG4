`timescale 1ns/1ps

// aux_cpu: the 18-bit microcoded aux engine.
module aux_cpu (
    input  logic        clk,
    input  logic        clr,
    output logic [11:0] prog_addr,
    output logic        prog_en,
    input  logic [17:0] prog_d,
    output logic [7:0]  mem_addr,
    output logic        mem_we,
    output logic [63:0] mem_wdata,
    input  logic [63:0] mem_rdata,
    output logic [7:0]  spec_addr,
    input  logic [63:0] spec_rdata,
    output logic        enc_wr,
    output logic [7:0]  enc_wr_idx,
    output logic [63:0] enc_wr_data,
    output logic        halted
);

    // opcodes -- must match python/aux_model.py
    localparam logic [5:0] O_NOP=0, O_HALT=1, O_LDI=2, O_LDBI=3, O_LDC=4, O_LDCB=5,
        O_LD=6, O_LDB=7, O_ST=8, O_STB=9, O_MOVBA=10, O_XCHG=11,
        O_ADD=12, O_SUB=13, O_AND=14, O_OR=15, O_XOR=16, O_CMP=17, O_TST=18,
        O_SHLB=19, O_SHRB=20, O_SARB=21, O_SHLI=22, O_SHRI=23, O_SARI=24,
        O_BITLEN=25, O_EXP=26, O_LOG=27,
        O_SETX=28, O_SETY=29, O_INCX=30, O_INCY=31, O_CMPXI=32, O_CMPYI=33, O_GETX=34, O_GETY=35,
        O_JMP=36, O_CALL=37, O_RET=38,
        O_BZ=39, O_BNZ=40, O_BN=41, O_BNN=42, O_BLT=43, O_BGE=44, O_BGT=45, O_BLE=46, O_BLO=47, O_BHS=48,
        O_NEG=49, O_ABS=50, O_MOVXA=51, O_MOVYA=52, O_ENCWR=53;

    localparam logic [2:0] M_ABS=0, M_X=1, M_Y=2, M_XY=3, M_B=4, M_IMM=5;

    logic        boot, mem_wait, tab_wait;
    logic [11:0] pc;
    logic [7:0]  read_addr_q;
    logic        read_spec_q;
    logic [63:0] A, B;
    logic [7:0]  X, Y;
    logic        fz, fn, flts;
    logic [11:0] stk [0:7];
    logic [2:0]  sp;

    logic [17:0] ir;
    logic [5:0]  op;
    logic [11:0] payload;
    logic [2:0]  mode;
    logic [7:0]  addr;
    logic [11:0] target;
    logic [7:0]  eff_addr;

    // Execute stage. The ROM output is a block-RAM registered output; its clock-to-out plus the decode and
    // the 64-bit add measured 12.25 ns in build_l64aux3. Stage every normal instruction into these
    // registers, then run the ALU and writeback from registered operands. Shift and bitlen keep their own
    // iterative states.
    logic        ex_valid;
    logic [5:0]  ex_op;
    logic [11:0] ex_payload;
    logic [2:0]  ex_mode;
    logic [7:0]  ex_x, ex_y, ex_eff_addr;
    logic [63:0] ex_a, ex_b, ex_src, ex_const, ex_exp, ex_log;
    logic [63:0] ex_alu_a, ex_alu_b;
    (* max_fanout = 16 *) logic ex_is_sub;
    logic        ex_negabs;

    assign ir = prog_d;
    assign op = ir[17:12];
    assign payload = ir[11:0];
    assign mode = payload[10:8];
    assign addr = payload[7:0];
    assign target = payload[11:0];
    assign halted = 1'b0;

    function automatic logic [63:0] sx12(input logic [11:0] v);
        sx12 = {{52{v[11]}}, v};
    endfunction
    // Balanced four-input zero tree: three LUT4 levels instead of the carry-chain reduction the tool built.
    function automatic logic z64(input logic [63:0] v);
        logic [15:0] a;
        logic [3:0]  b;
        begin
            for (int i = 0; i < 16; i++) a[i] = ~(|v[4*i +: 4]);
            for (int i = 0; i < 4; i++)  b[i] = &a[4*i +: 4];
            z64 = &b;
        end
    endfunction
    function automatic logic is_special(input logic [7:0] a);
        is_special = (a == 8'hF6) || (a == 8'hF7) || (a == 8'hF8) || (a == 8'hF9)
                  || (a == 8'hFA) || (a == 8'hFE) || (a == 8'hFF);
    endfunction

    // table / constant ROMs
    logic [17:0] const_addr;
    logic [63:0] const_data;
    logic [30:0] exp_data;
    logic [24:0] log_data;
    assign const_addr = {12'd0, payload[5:0]};
    aux_const_rom u_const (.a(const_addr[5:0]), .d(const_data));
    aux_tables u_tab (.clk(clk), .i(A[8:0]), .exp_q(exp_data), .log_q(log_data));

    // effective address: only absolute, X-indexed and Y-indexed forms are used by the program
    always_comb begin
        logic [7:0] base;
        base = addr;
        if (mode == M_X)      base = base + X;
        else if (mode == M_Y) base = base + Y;
        eff_addr = base;
    end
    assign mem_addr = ex_valid ? ex_eff_addr : eff_addr;
    assign spec_addr = read_addr_q;

    // source operand: mode bit 2 marks B (100) or immediate (101); low bit picks immediate
    logic [63:0] src;
    always_comb begin
        if (mode[2])       src = mode[0] ? {56'd0, addr} : B;
        else if (mem_wait) src = read_spec_q ? spec_rdata : mem_rdata;
        else               src = 64'd0;
    end

    // need a data memory read? Address modes 0..3 have bit 2 clear.
    logic need_rd;
    always_comb begin
        need_rd = 1'b0;
        if ((op == O_LD) || (op == O_LDB) ||
            (op == O_ADD) || (op == O_SUB) || (op == O_AND) || (op == O_OR) ||
            (op == O_CMP)) begin
            if (!mode[2]) need_rd = 1'b1;
        end
    end

    logic need_tab;
    assign need_tab = (op == O_EXP) || (op == O_LOG);

    // branch decision
    logic branch_taken;
    always_comb begin
        branch_taken = 1'b0;
        case (op)
            O_BZ:  branch_taken = fz;
            O_BNZ: branch_taken = !fz;
            O_BN:  branch_taken = fn;
            O_BNN: branch_taken = !fn;
            O_BLT: branch_taken = flts;
            O_BGE: branch_taken = !flts;
            O_BGT: branch_taken = !flts && !fz;
            O_BLE: branch_taken = flts || fz;
            default: branch_taken = 1'b0;
        endcase
    end
    logic [11:0] next_pc;
    always_comb begin
        next_pc = pc + 12'd1;
        if (op == O_JMP || op == O_CALL) next_pc = target;
        else if (op == O_RET) next_pc = (sp != 0) ? stk[sp - 3'd1] : pc + 12'd1;
        else if (branch_taken) next_pc = target;
    end

    // ------------------------------------------------------------------ iterative one-bit shifter
    logic        is_shift, is_bitlen;
    logic        sh_busy, sh_left_q, sh_fill_q, sh_bl;
    logic [5:0]  sh_cnt;
    logic        sh_finish;
    logic [5:0]  sh_start_amt;
    logic        sh_start_left, sh_start_fill;
    logic [63:0] sh_one;
    assign is_shift = (op == O_SHLB) || (op == O_SHRB) || (op == O_SARB) ||
                      (op == O_SHLI) || (op == O_SHRI) || (op == O_SARI);
    assign is_bitlen = (op == O_BITLEN);
    assign sh_start_left = (op == O_SHLB) || (op == O_SHLI);
    assign sh_start_fill = ((op == O_SARB) || (op == O_SARI)) ? A[63] : 1'b0;
    assign sh_start_amt  = ((op == O_SHLB) || (op == O_SHRB) || (op == O_SARB)) ? B[5:0] : payload[5:0];
    always_comb begin
        if (sh_left_q)       sh_one = {A[62:0], 1'b0};
        else if (sh_fill_q)  sh_one = {A[63], A[63:1]};
        else                 sh_one = {1'b0, A[63:1]};
    end
    always_comb begin
        if (!sh_busy)       sh_finish = 1'b0;
        else if (sh_bl)     sh_finish = (A[63:1] == 63'd0);
        else                sh_finish = (sh_cnt <= 6'd1);
    end

    // program fetch control
    always_comb begin
        if (clr || boot) begin
            prog_en = 1'b1; prog_addr = 12'd0;
        end else if (ex_valid) begin
            prog_en = 1'b0; prog_addr = pc;
        end else if (!mem_wait && !tab_wait && (need_rd || need_tab)) begin
            prog_en = 1'b0; prog_addr = pc;
        end else if (((is_shift || is_bitlen) && !sh_busy) || (sh_busy && !sh_finish)) begin
            prog_en = 1'b0; prog_addr = pc;
        end else begin
            prog_en = 1'b1; prog_addr = next_pc;
        end
    end

    // memory write and ENCWR strobes (execute-cycle only)
    assign mem_we = (!clr) && (!boot) && ex_valid && (ex_op == O_ST || ex_op == O_STB) && !ex_mode[2];
    assign enc_wr = (!clr) && (!boot) && ex_valid && (ex_op == O_ENCWR);
    assign enc_wr_idx = ex_x;
    assign enc_wr_data = ex_a;

    // Operands for the execute stage. The live decode computes the adder operands once, at capture time.
    logic [63:0] alu_a_live, alu_b_live;
    logic        is_sub_live;
    always_comb begin
        alu_a_live = A;
        alu_b_live = src;
        is_sub_live = (op == O_SUB) || (op == O_CMP);
    end

    // ONE 64-bit add/subtract unit serves ADD/SUB/CMP, NEG/ABS in execute and the
    // live absolute value that starts BITLEN. The three functions never run together.
    // The operand select uses only registered state (ex_valid and ex_op). The raw program
    // word never enters the carry chain: the block-RAM clock-to-out plus decode plus a
    // 64-bit carry measured 12.009 ns when is_bitlen selected the live operand.
    logic [63:0] add_a, add_b, add_res;
    logic        add_sub, negabs_ex;
    logic [63:0] abs_a;
    assign negabs_ex = ex_negabs;
    always_comb begin
        if (!ex_valid) begin
            add_a = 64'd0; add_b = A; add_sub = 1'b1;
        end else if (negabs_ex) begin
            add_a = 64'd0; add_b = ex_a; add_sub = 1'b1;
        end else begin
            add_a = ex_alu_a; add_b = ex_alu_b; add_sub = ex_is_sub;
        end
        add_res = add_a + (add_sub ? ~add_b : add_b) + {63'd0, add_sub};
    end
    assign abs_a = A[63] ? add_res : A;
    logic add_zero;
    assign add_zero = z64(add_res);

    // Execute-stage arithmetic, decoded from the registered instruction and operands.
    logic [63:0] ex_addsub_res, ex_bit_res, ex_neg_a, ex_abs_a, ex_cmp_res;
    logic        ex_cmp_lt_s;
    always_comb begin
        ex_addsub_res = add_res;
        unique case (ex_op)
            O_AND:   ex_bit_res = ex_a & ex_src;
            O_OR:    ex_bit_res = ex_a | ex_src;
            default: ex_bit_res = 64'd0;
        endcase
        ex_neg_a  = add_res;
        ex_abs_a  = ex_a[63] ? add_res : ex_a;
        ex_cmp_res = ex_addsub_res;
        ex_cmp_lt_s = (ex_alu_a[63] ^ ex_alu_b[63]) ? ex_alu_a[63] : ex_cmp_res[63];
    end

    // ------------------------------------------------------------------ execute-stage combinational results
    // ONE RESULT BUS FOR A, B AND MEMORY WRITES. Every instruction writes at most one of A/B except XCHG;
    // XCHG writes A from the bus and B directly from ex_a. Store data rides the same bus.
    // The adder result takes one 2:1 mux level, not the full opcode mux, because its carry chain is the
    // longest input of the bus; res_other covers every other opcode.
    logic        do_wr_a, do_wr_b, do_wr_x, do_wr_y;
    logic [63:0] res, res_other;
    logic [7:0]  wx, wy;
    logic        upd_res, upd_cmp;
    logic        adder_res_sel, adder_op_all;
    assign adder_op_all  = (ex_op == O_ADD) || (ex_op == O_SUB) || (ex_op == O_NEG) || (ex_op == O_ABS);
    assign adder_res_sel = (ex_op == O_ADD) || (ex_op == O_SUB) || (ex_op == O_NEG) ||
                           ((ex_op == O_ABS) && ex_a[63]);
    assign res = adder_res_sel ? add_res : res_other;
    logic res_other_zero;
    assign res_other_zero = z64(res_other);

    always_comb begin
        do_wr_a = 0; do_wr_b = 0; do_wr_x = 0; do_wr_y = 0;
        res_other = 0; wx = 0; wy = 0;
        upd_res = 0; upd_cmp = 0;
        case (ex_op)
            O_LDI:  begin res_other = sx12(ex_payload); do_wr_a = 1; upd_res = 1; end
            O_LDBI: begin res_other = sx12(ex_payload); do_wr_b = 1; end
            O_LDC:  begin res_other = ex_const; do_wr_a = 1; upd_res = 1; end
            O_LDCB: begin res_other = ex_const; do_wr_b = 1; end
            O_LD:   begin res_other = ex_src; do_wr_a = 1; upd_res = 1; end
            O_LDB:  begin res_other = ex_src; do_wr_b = 1; end
            O_MOVBA:begin res_other = ex_a; do_wr_b = 1; end
            O_XCHG: begin res_other = ex_b; do_wr_a = 1; do_wr_b = 1; end
            O_ADD, O_SUB: begin do_wr_a = 1; upd_res = 1; end
            O_AND, O_OR: begin res_other = ex_bit_res; do_wr_a = 1; upd_res = 1; end
            O_CMP:  begin upd_cmp = 1; end
            O_EXP:  begin res_other = ex_exp; do_wr_a = 1; upd_res = 1; end
            O_LOG:  begin res_other = ex_log; do_wr_a = 1; upd_res = 1; end
            O_SETX: begin wx = ex_payload[7:0]; do_wr_x = 1; end
            O_SETY: begin wy = ex_payload[7:0]; do_wr_y = 1; end
            O_INCX: begin wx = ex_x + 8'd1; do_wr_x = 1; end
            O_INCY: begin wy = ex_y + 8'd1; do_wr_y = 1; end
            O_CMPXI: begin upd_cmp = 1; end
            O_GETX: begin res_other = {56'd0, ex_x}; do_wr_a = 1; upd_res = 1; end
            O_NEG:  begin do_wr_a = 1; upd_res = 1; end
            O_ABS:  begin res_other = ex_a; do_wr_a = 1; upd_res = 1; end
            O_MOVYA: begin wy = ex_a[7:0]; do_wr_y = 1; end
            O_ST:   begin res_other = ex_a; end
            O_STB:  begin res_other = ex_b; end
            default: ;
        endcase
    end
    assign mem_wdata = res;

    // ------------------------------------------------------------------ sequential
    always_ff @(posedge clk) begin
        if (clr) begin
            boot <= 1'b1; mem_wait <= 1'b0; tab_wait <= 1'b0;
            pc <= 12'd0; read_addr_q <= 8'd0; read_spec_q <= 1'b0;
            A <= 64'd0; B <= 64'd0; X <= 8'd0; Y <= 8'd0;
            fz <= 1'b0; fn <= 1'b0; flts <= 1'b0;
            sh_busy <= 1'b0; sh_cnt <= 6'd0; sh_left_q <= 1'b0; sh_fill_q <= 1'b0; sh_bl <= 1'b0;
            sp <= 3'd0;
            ex_valid <= 1'b0; ex_op <= '0; ex_payload <= '0; ex_mode <= '0;
            ex_x <= '0; ex_y <= '0; ex_eff_addr <= '0;
            ex_a <= '0; ex_b <= '0; ex_src <= '0; ex_const <= '0; ex_exp <= '0; ex_log <= '0;
            ex_alu_a <= '0; ex_alu_b <= '0; ex_is_sub <= 1'b0; ex_negabs <= 1'b0;
            for (int i = 0; i < 8; i++) stk[i] <= 12'd0;
        end else if (boot) begin
            boot <= 1'b0; pc <= 12'd0; ex_valid <= 1'b0;
        end else if (ex_valid) begin
            // Execute the registered instruction and write back. pc and the stack already moved at capture.
            mem_wait <= 1'b0; tab_wait <= 1'b0;
            ex_valid <= 1'b0;
            if (do_wr_a) A <= res;
            if (do_wr_b) B <= (ex_op == O_XCHG) ? ex_a : res;
            if (do_wr_x) X <= wx;
            if (do_wr_y) Y <= wy;
            if (upd_cmp) begin
                if (ex_op == O_CMPXI) begin
                    fz   <= (ex_x == ex_payload[7:0]);
                    fn   <= (ex_x <  ex_payload[7:0]);
                    flts <= (ex_x <  ex_payload[7:0]);
                end else begin
                    fz <= add_zero;
                    fn <= ex_cmp_res[63];
                    flts <= ex_cmp_lt_s;
                end
            end else if (upd_res) begin
                fz <= adder_op_all ? add_zero : res_other_zero;
                fn <= res[63];
                flts <= res[63];
            end
        end else if (sh_busy) begin
            if (sh_bl) begin
                if (A == 64'd0) begin
                    sh_busy <= 1'b0;
                    A <= 64'd0;
                    fz <= 1'b0; fn <= 1'b0; flts <= 1'b0;
                    pc <= pc + 12'd1;
                end else if (A[63:1] == 63'd0) begin
                    sh_busy <= 1'b0;
                    A <= {56'd0, 8'd1 + {2'b0, sh_cnt}};
                    fz <= 1'b0; fn <= 1'b0; flts <= 1'b0;
                    pc <= pc + 12'd1;
                end else begin
                    A <= {1'b0, A[63:1]};
                    sh_cnt <= sh_cnt + 6'd1;
                end
            end else if (sh_cnt == 6'd0) begin
                sh_busy <= 1'b0;
                fz <= (A == 64'd0); fn <= A[63]; flts <= A[63];
                pc <= pc + 12'd1;
            end else begin
                A <= sh_one;
                if (sh_cnt == 6'd1) begin
                    sh_busy <= 1'b0;
                    fz <= (sh_one == 64'd0); fn <= sh_one[63]; flts <= sh_one[63];
                    pc <= pc + 12'd1;
                end else begin
                    sh_cnt <= sh_cnt - 6'd1;
                end
            end
        end else if (is_bitlen) begin
            sh_busy <= 1'b1;
            sh_bl <= 1'b1;
            sh_cnt <= 6'd0;
            sh_left_q <= 1'b0;
            sh_fill_q <= 1'b0;
            A <= abs_a;
        end else if (is_shift) begin
            sh_busy <= 1'b1;
            sh_bl <= 1'b0;
            sh_cnt <= sh_start_amt;
            sh_left_q <= sh_start_left;
            sh_fill_q <= sh_start_fill;
        end else if (!mem_wait && !tab_wait && need_rd) begin
            mem_wait <= 1'b1;
            read_addr_q <= eff_addr;
            read_spec_q <= is_special(eff_addr);
        end else if (!mem_wait && !tab_wait && need_tab) begin
            tab_wait <= 1'b1;
        end else begin
            // CAPTURE STAGE: operands are ready. Register them for the execute cycle, and advance pc now.
            mem_wait <= 1'b0; tab_wait <= 1'b0;
            ex_valid   <= 1'b1;
            ex_op      <= op;
            ex_payload <= payload;
            ex_mode    <= mode;
            ex_x       <= X;
            ex_y       <= Y;
            ex_eff_addr <= eff_addr;
            ex_a       <= A;
            ex_b       <= B;
            ex_src     <= src;
            ex_const   <= const_data;
            ex_exp     <= {33'd0, exp_data};
            ex_log     <= {39'd0, log_data};
            ex_alu_a   <= alu_a_live;
            ex_alu_b   <= alu_b_live;
            ex_is_sub  <= is_sub_live;
            ex_negabs  <= (op == O_NEG) || (op == O_ABS);
            if (op == O_CALL) begin
                stk[sp] <= pc + 12'd1;
                sp <= sp + 3'd1;
            end else if (op == O_RET) begin
                if (sp != 3'd0) sp <= sp - 3'd1;
            end
            pc <= next_pc;
        end
    end

endmodule
