#!/usr/bin/env python3
"""Microcode program generator for the aux engine (optimizer + softmax)."""
import sys, os, random, math
sys.path.insert(0, os.path.dirname(__file__))
from aux_model import Program, Sim, OP, M_ABS, M_X, M_Y, M_XY, M_B, M_IMM, MASK64, s64, u64

# memory layout (256 words, 8-bit address) --------------------------------
A_S    = 0x00   # 16: wide momentum S
A_V    = 0x10   # 16: vm[39:0] | ve[50:40] | meta[63:51]
A_A    = 0x20   # 16: phase array (mm/TGT/P2/mm out)
A_DW   = 0x30   # 16: step
A_ERR  = 0x40   # 16: error
A_G    = 0x50   # 16: gradient
REC    = 0x60   # 38 words host record in/out (g words REC+20..REC+37 stay untouched)
SM_CFG   = 0xF0
SM_STAT  = 0xF1
SM_SAT   = 0xF2
SM_LOSS  = 0xF3
OPT_STAT = 0xF4
OPT_ST2  = 0xF5
SP_CTRL  = 0xF6  # wrapper special [0]cmd_valid [1]bias [3:2]kind
SP_CFG   = 0xF7  # wrapper special P | PG<<8
SP_CT   = 0xF8
SP_AT   = 0xF9
SM_MASK     = 0xFA
SP_ENC_STAT  = 0xFE
SP_ENC_CODES = 0xFF
SM_Z   = A_S    # softmax logits reuse S
SM_RES = A_V    # softmax results p low32 | dz high32 per class
SCAL_START = 0x86
SCAL_END   = 0xF0

class Gen:
    def __init__(self):
        self.p = Program()
        self.next_scal = SCAL_START
        self.nlab = 0
        self.addr = {}
        self.used_scal = set()
        self._free = None
        self._ptr = 0
    def new_label(self, base='L'):
        self.nlab += 1
        return f'{base}_{self.nlab}'
    def alloc(self, name='s'):
        a = self.next_scal; self.next_scal += 1
        if self.next_scal > SCAL_END:
            raise RuntimeError(f'scalar pool overflow at {name} ({hex(a)})')
        self.addr[name] = a; self.used_scal.add(a)
        return a
    def _build_free(self):
        free = []
        for a in range(SCAL_START, SCAL_END):
            if a not in self.used_scal: free.append(a)
        for a in range(REC, REC + 20):
            if a not in self.used_scal: free.append(a)
        self._free = free; self._ptr = 0
    def begin_phase(self):
        if self._free is None: self._build_free()
        self._ptr = 0
    def salloc(self, name='t'):
        if self._free is None: self._build_free()
        if self._ptr >= len(self._free):
            raise RuntimeError(f'scratch overflow at {name}')
        a = self._free[self._ptr]; self._ptr += 1
        self.addr[name] = a
        return a

# ---------------------------------------------------------------------------
def emit_shift_rn64(g):
    """SHIFT_RN64: A=v, B=s -> A=shift_rn64(v,s). Preserves X,Y."""
    p = g.p
    V=g.alloc('srn_v'); S=g.alloc('srn_s'); N=g.alloc('srn_n'); H=g.alloc('srn_h'); R=g.alloc('srn_r')
    p.label('SHIFT_RN64')
    p.ST(V); p.STB(S)
    p.LD(S); p.CMPI(0); p.branch('BLT','srn_neg')
    p.LD(S); p.LDBI(62); p.CMP(('B',)); p.branch('BLE','srn_pos_ok')
    p.LDBI(62); p.LD(V); p.SHLB(); p.RET()
    p.label('srn_pos_ok')
    p.LDB(S); p.LD(V); p.SHLB(); p.RET()
    p.label('srn_neg')
    p.LD(S); p.NEG(); p.SUBI(63); p.branch('BN','srn_n_ok')
    p.LDI(62); p.ST(N); p.JMP('srn_n_have')
    p.label('srn_n_ok')
    p.LD(S); p.NEG(); p.ST(N)
    p.label('srn_n_have')
    p.LD(N); p.CMPI(0); p.branch('BNZ','srn_round')
    p.LDI(0); p.ST(H); p.JMP('srn_do')
    p.label('srn_round')
    p.LD(N); p.SUBI(1); p.MOVBA(); p.LDI(1); p.SHLB(); p.ST(H)
    p.label('srn_do')
    p.LD(V); p.ABS(); p.LDB(H); p.ADD(('B',)); p.ST(R)
    p.LDB(N); p.LD(R); p.SARB(); p.ST(R)
    p.LD(V); p.branch('BNN','srn_posres')
    p.LD(R); p.NEG(); p.RET()
    p.label('srn_posres')
    p.LD(R); p.RET()
    return 'SHIFT_RN64'

def emit_rhe_shift64(g):
    """RHE_SHIFT64: A=v, B=s(unsigned 0..62) -> A=rhe_shift64(v,s). Preserves X,Y."""
    p = g.p
    V=g.alloc('rhe_v'); S=g.alloc('rhe_s'); Q=g.alloc('rhe_q'); R=g.alloc('rhe_r'); H=g.alloc('rhe_h'); SU=g.alloc('rhe_su')
    p.label('RHE_SHIFT64')
    p.ST(V); p.STB(S)
    p.LD(S); p.CMPI(0); p.branch('BNZ','rhe_nz')
    p.LD(V); p.RET()
    p.label('rhe_nz')
    p.LD(S); p.LDBI(62); p.CMP(('B',)); p.branch('BLE','rhe_su_ok')
    p.LDI(62); p.ST(SU); p.JMP('rhe_su_have')
    p.label('rhe_su_ok')
    p.LD(S); p.ST(SU)
    p.label('rhe_su_have')
    p.LDB(SU); p.LD(V); p.SARB(); p.ST(Q)
    p.LDB(SU); p.SHLB(); p.NEG(); p.LDB(V); p.ADD(('B',)); p.ST(R)
    p.LD(SU); p.SUBI(1); p.MOVBA(); p.LDI(1); p.SHLB(); p.ST(H)
    p.LD(R); p.LDB(H); p.CMP(('B',)); p.branch('BGT','rhe_up'); p.branch('BNZ','rhe_down')
    p.LD(Q); p.ANDI(1); p.branch('BZ','rhe_down')
    p.label('rhe_up')
    p.LD(Q); p.ADDI(1); p.RET()
    p.label('rhe_down')
    p.LD(Q); p.RET()
    return 'RHE_SHIFT64'

def emit_mul64_scalar(g):
    """MUL64: A=mcand, B=mplier -> A=low64 product. Early exit when mplier==0. Preserves X,Y."""
    p = g.p
    MC=g.alloc('m64_mc'); MP=g.alloc('m64_mp'); AC=g.alloc('m64_ac')
    p.label('MUL64')
    p.ST(MC); p.STB(MP); p.LDI(0); p.ST(AC)
    p.label('m64_loop')
    p.LD(MP); p.branch('BZ','m64_done')
    p.ANDI(1); p.branch('BZ','m64_noadd')
    p.LD(AC); p.LDB(MC); p.ADD(('B',)); p.ST(AC)
    p.label('m64_noadd')
    p.LD(MC); p.SHLI(1); p.ST(MC)
    p.LD(MP); p.SHRI(1); p.ST(MP)
    p.JMP('m64_loop')
    p.label('m64_done')
    p.LD(AC); p.RET()
    return 'MUL64'

def emit_log2_q24(g):
    """LOG2_Q24: A=x>0 -> A=Q24 log2. Preserves X,Y."""
    p = g.p
    X=g.alloc('l2_x'); B=g.alloc('l2_b'); M=g.alloc('l2_m'); IDX=g.alloc('l2_idx'); W=g.alloc('l2_w')
    LO=g.alloc('l2_lo'); HI=g.alloc('l2_hi'); R=g.alloc('l2_r'); Y=g.alloc('l2_y')
    p.label('LOG2_Q24')
    p.ST(X); p.BITLEN(); p.SUBI(1); p.ST(B)
    p.CMPI(24); p.branch('BLT','l2_shl')
    p.LD(B); p.SUBI(24); p.MOVBA(); p.LD(X); p.SHRB(); p.ST(M); p.JMP('l2_mhave')
    p.label('l2_shl')
    p.LDI(24); p.LDB(B); p.SUB(('B',)); p.MOVBA(); p.LD(X); p.SHLB(); p.ST(M)
    p.label('l2_mhave')
    p.LD(M); p.SHRI(16); p.ANDI(0xFF); p.ST(IDX)
    p.LD(M); p.SHRI(8); p.ANDI(0xFF); p.ST(W)
    p.LD(IDX); p.LOG(); p.ST(LO)
    p.LD(IDX); p.ADDI(1); p.LOG(); p.ST(HI)
    p.LD(HI); p.LDB(LO); p.SUB(('B',)); p.MOVBA(); p.LD(W); p.XCHG(); p.CALL('MUL64')
    p.SARI(8); p.ST(R)
    p.LD(B); p.SHLI(24); p.ST(Y)
    p.LD(Y); p.LDB(LO); p.ADD(('B',)); p.LDB(R); p.ADD(('B',)); p.RET()
    return 'LOG2_Q24'

def emit_exp2_neg(g):
    """EXP2_NEG: A=k -> A=Q30 exp_neg(k). Preserves X,Y."""
    p = g.p
    K=g.alloc('ex_k'); WHOLE=g.alloc('ex_whole'); HI=g.alloc('ex_hi'); W=g.alloc('ex_w')
    T0=g.alloc('ex_t0'); T1=g.alloc('ex_t1'); R=g.alloc('ex_r')
    p.label('EXP2_NEG')
    p.ST(K)
    p.SHRI(16); p.ST(WHOLE)
    p.LD(K); p.SHRI(8); p.ANDI(0xFF); p.ST(HI)
    p.LD(K); p.ANDI(0xFF); p.ST(W)
    p.LD(HI); p.EXP(); p.ST(T0)
    p.LD(HI); p.ADDI(1); p.EXP(); p.ST(T1)
    p.LD(T1); p.LDB(T0); p.SUB(('B',)); p.MOVBA(); p.LD(W); p.XCHG(); p.CALL('MUL64')
    p.SARI(8); p.ST(R)
    p.LD(T0); p.LDB(R); p.ADD(('B',)); p.ST(R)
    p.LD(WHOLE); p.CMPI(32); p.branch('BLE','ex_sh')
    p.LDI(0); p.RET()
    p.label('ex_sh')
    p.LDB(WHOLE); p.LD(R); p.SHRB(); p.RET()
    return 'EXP2_NEG'

def emit_vpow(g):
    """VPOW: A=vm (40b). Scalar args VP_SIGN (0 rsqrt, 1 sqrt), VP_VE (signed 11 in 64).
    Returns A=mant Q30; stores VP_RE = I - 29. Calls LOG2_Q24, EXP2_NEG, MUL64.
    Preserves X,Y."""
    p = g.p
    VM=g.alloc('vp_vm'); VE=g.alloc('vp_ve'); SG=g.alloc('vp_sign')
    L24=g.alloc('vp_l24'); Y=g.alloc('vp_y'); I=g.alloc('vp_i'); F=g.alloc('vp_f')
    K=g.alloc('vp_k'); RE=g.alloc('vp_re')
    p.label('VPOW')
    p.ST(VM)
    # log2(max(vm,1))
    p.CMPI(0); p.branch('BNZ','vp_nz')
    p.LDI(1)
    p.label('vp_nz')
    p.CALL('LOG2_Q24')
    p.ST(L24)
    # L24 += ve <<24 (signed 64; ve value in VP_VE)
    p.LD(VE); p.SHLI(24); p.LDB(L24); p.ADD(('B',)); p.ST(L24)
    # y = sign ? L24>>>1 : (-L24)>>>1
    p.LD(SG); p.CMPI(0); p.branch('BZ','vp_neg')
    p.LD(L24); p.SARI(1); p.ST(Y); p.JMP('vp_yhave')
    p.label('vp_neg')
    p.LD(L24); p.NEG(); p.SARI(1); p.ST(Y)
    p.label('vp_yhave')
    # I = y >>24 arithmetic; F = y - (I<<24)
    p.SARI(24); p.ST(I)
    p.SHLI(24); p.MOVBA(); p.LD(Y); p.SUB(('B',)); p.ST(F)
    # K = ((1<<24) - F) >>8
    p.LDC(1 << 24); p.LDB(F); p.SUB(('B',)); p.SHRI(8); p.ST(K)
    p.LD(K); p.CALL('EXP2_NEG')
    p.ST(VM)  # save mant temporarily in VM? return A at end; compute RE first
    p.LD(I); p.SUBI(29); p.ST(RE)
    p.LD(VM); p.RET()
    return 'VPOW'

# ---------------------------------------------------------------------------
if __name__ == '__main__':
    g = Gen(); p = g.p; p.HALT()
    sh = emit_shift_rn64(g)
    rhe = emit_rhe_shift64(g)
    mul = emit_mul64_scalar(g)
    log = emit_log2_q24(g)
    ex = emit_exp2_neg(g)
    vp = emit_vpow(g)
    p.resolve()
    print("instrs", len(p.rom), "scalars used", g.next_scal - SCAL_START)
    import fixp_softmax as fs, fixp_train as ft
    sim = Sim(p, exp_rom=list(fs.EXP2), log_rom=list(fs.LOG2))
    lp = p.lab_pc
    def call(label, A=0, B=0):
        sim.A=u64(A); sim.B=u64(B); sim.X=0; sim.Y=0; sim.pc=lp[label] if isinstance(label,str) else label
        sim.stack=[0]; sim.halted=False; n=0
        while sim.pc != 0 and n < 200000:
            sim.step(); n+=1
        return sim.A, n
    random.seed(3)
    # sanity shift/rhe/mul/log/exp
    def ref_shift(v,s):
        v=u64(v); s=s64(s)
        if s>=0:
            su=62 if s>62 else s
            return u64(v<<su)
        su=62 if (-s>63 or s==-63) else -s
        n=su
        mag=(-u64(v))&MASK64 if (v>>63) else v
        smag=s64(mag); half=0 if n==0 else (1<<(n-1))
        t=s64((smag+half)&MASK64); mag2=(t>>n)&MASK64
        return ((-mag2)&MASK64) if (v>>63) else mag2
    for _ in range(200):
        v=random.getrandbits(64); s=random.randint(-63,62)
        got,_=call('SHIFT_RN64',v,s)
        assert got==ref_shift(v,s),(hex(v),s,hex(got),hex(ref_shift(v,s)))
    def ref_rhe(v,s):
        v=s64(v)
        if s==0: return u64(v)
        su=min(s,62); q=v>>su; r=(v-(q<<su))&MASK64; half=(1<<(su-1))&MASK64
        up=1 if (r>half or (r==half and (q&1))) else 0
        return u64(q+up)
    for _ in range(200):
        v=random.getrandbits(64); s=random.randint(0,62)
        got,_=call('RHE_SHIFT64',v,s); assert got==ref_rhe(v,s),(hex(v),s,hex(got),hex(ref_rhe(v,s)))
    for _ in range(100):
        a=random.getrandbits(64); b=random.getrandbits(64)
        got,_=call('MUL64',a,b); assert got==(a*b)&MASK64
    for _ in range(100):
        x=random.randint(1,1<<40); got,_=call('LOG2_Q24',x); assert got==int(fs.log2_q24(x))
    for _ in range(100):
        k=random.randint(0,(1<<24)-1); got,_=call('EXP2_NEG',k); assert got==int(fs.exp_neg(k))
    # vpow test: compare to fixp_train.v_pow_half (scalars)
    VP_SIGN=g.addr['vp_sign']; VP_VE=g.addr['vp_ve']; VP_RE=g.addr['vp_re']
    for _ in range(200):
        vm=random.randint(0,(1<<40)-1)
        if random.random()<0.2: vm=0
        ve=random.randint(-200,200)
        sign=random.randint(0,1)
        sim.mem[VP_SIGN]=sign; sim.mem[VP_VE]=u64(ve)
        got,n=call('VPOW',vm)
        re_got=s64(sim.mem[VP_RE])
        # reference uses numpy functions; vector of 1
        import numpy as np
        vm_arr=np.array([vm],dtype=np.int64)
        ve_arr=np.array([ve],dtype=np.int64)
        want_mant=int(ft.v_pow_half(vm_arr,ve_arr,1 if sign else -1)[0][0])
        want_re=int(ft.v_pow_half(vm_arr,ve_arr,1 if sign else -1)[1][0])
        if got!=u64(want_mant) or re_got!=want_re:
            print('VPOW FAIL',vm,ve,sign,hex(got),hex(want_mant),re_got,want_re); break
    else:
        print('vpow test pass')
    print("subroutine tests passed; prog", len(p.rom))
