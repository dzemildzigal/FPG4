#!/usr/bin/env python3
"""Optimizer microcode for the aux CPU."""
import sys, os, random
sys.path.insert(0, os.path.dirname(__file__))
from aux_model import Sim, M_ABS, M_X, M_Y, M_XY, M_B, M_IMM, MASK64, s64, u64
import aux_prog as ap
from aux_prog import (Gen, A_S, A_V, A_A, A_DW, A_ERR, A_G,
                      REC, SM_CFG, SM_STAT, SM_SAT, SM_LOSS, OPT_STAT, OPT_ST2, SM_MASK,
                      SP_CTRL, SP_CFG, SP_CT, SP_AT, SP_ENC_STAT, SP_ENC_CODES,
                      emit_shift_rn64, emit_rhe_shift64, emit_mul64_scalar,
                      emit_log2_q24, emit_exp2_neg, emit_vpow)

MASK40 = (1 << 40) - 1
MASK48 = (1 << 48) - 1
MASK11 = 0x7FF
MASK51 = (1 << 51) - 1
V_ONE = 1 << 40
NEG_E = -512

# ---------------------------------------------------------------------------


def emit_unpack_field(g):
    """UNPACK_FIELD: X=dest base, Y=source word offset. Fixed scalars configure width/mask/sign/dstshift."""
    p=g.p
    W=g.alloc('uf_w'); M=g.alloc('uf_mask'); SG=g.alloc('uf_signed'); SS=g.alloc('uf_signsh')
    DS=g.alloc('uf_dstsh'); SH=g.alloc('uf_shift'); CNT=g.alloc('uf_cnt')
    W0=g.alloc('uf_w0'); W1=g.alloc('uf_w1'); LIM=g.alloc('uf_lim')
    p.label('UNPACK_FIELD')
    p.LDI(0); p.ST(SH)
    p.LDI(16); p.ST(CNT)
    p.LDI(64); p.LDB(W); p.SUB(('B',)); p.ST(SS)
    p.LDI(1); p.LDB(W); p.SHLB(); p.SUBI(1); p.ST(M)
    loop=g.new_label('uf_loop'); ns=g.new_label('uf_ns'); nospan=g.new_label('uf_nosp')
    nosign=g.new_label('uf_nosign'); done=g.new_label('uf_done'); nobranch=g.new_label('uf_nob')
    p.label(loop)
    # w0 = REC[Y]
    p.LD(('Y', REC)); p.ST(W0)
    # w0 >>= shift
    p.LDB(SH); p.LD(W0); p.SHRB(); p.ST(W0)
    # span if shift > (64-W) = SS
    p.LD(SH); p.LDB(SS); p.CMP(('B',)); p.branch('BLE', nospan)
    # w1 = REC[Y+1] << (64-shift)
    p.LD(('Y', REC+1)); p.ST(W1)
    p.LDI(64); p.LDB(SH); p.SUB(('B',)); p.MOVBA()
    p.LD(W1); p.SHLB(); p.ST(W1)
    p.LD(W0); p.LDB(W1); p.OR(('B',)); p.ST(W0)
    p.label(nospan)
    # mask
    p.LD(W0); p.LDB(M); p.AND(('B',)); p.ST(W0)
    # sign extend if SG !=0
    p.LD(SG); p.CMPI(0); p.branch('BZ', nosign)
    p.LDB(SS); p.LD(W0); p.SHLB(); p.SARB(); p.ST(W0)
    p.label(nosign)
    # write dest: overwrite if DS==0 else merge OR
    p.LD(DS); p.CMPI(0); p.branch('BNZ', ns)
    p.LD(W0); p.STX(0)
    p.JMP(done)
    p.label(ns)
    p.LDB(DS); p.LD(W0); p.SHLB(); p.ST(W1)
    p.LDX(0); p.LDB(W1); p.OR(('B',)); p.STX(0)
    p.label(done)
    p.INCX()
    # shift += W; if shift>=64 {shift-=64; INCY}
    p.LD(SH); p.LDB(W); p.ADD(('B',)); p.ST(SH)
    p.LD(SH); p.CMPI(64); p.branch('BLT', nobranch)
    p.LD(SH); p.SUBI(64); p.ST(SH)
    p.INCY()
    p.label(nobranch)
    p.LD(CNT); p.SUBI(1); p.ST(CNT); p.CMPI(0); p.branch('BNZ', loop)
    p.RET()
    return 'UNPACK_FIELD'

def emit_pack_field(g):
    """PACK_FIELD: X=source array pointer, Y=dest word offset (REC). Fixed scalars configure width/mask/srcshift."""
    p=g.p
    W=g.alloc('pf_w'); M=g.alloc('pf_mask'); SS=g.alloc('pf_signsh'); SRC=g.alloc('pf_srcsh')
    SH=g.alloc('pf_shift'); CNT=g.alloc('pf_cnt'); W0=g.alloc('pf_w0'); W1=g.alloc('pf_w1'); W2=g.alloc('pf_w2')
    p.label('PACK_FIELD')
    p.LDI(0); p.ST(SH)
    p.LDI(16); p.ST(CNT)
    p.LDI(64); p.LDB(W); p.SUB(('B',)); p.ST(SS)
    p.LDI(1); p.LDB(W); p.SHLB(); p.SUBI(1); p.ST(M)
    loop=g.new_label('pf_loop'); nospan=g.new_label('pf_nosp'); nob=g.new_label('pf_nob')
    p.label(loop)
    # w0 = mem[X] >> SRC, mask
    p.LDX(0); p.ST(W0)
    p.LDB(SRC); p.LD(W0); p.SHRB(); p.ST(W0)
    p.LD(W0); p.LDB(M); p.AND(('B',)); p.ST(W0)
    # w1 = w0 << SHIFT
    p.LDB(SH); p.LD(W0); p.SHLB(); p.ST(W1)
    # REC[Y] |= w1
    p.LD(('Y', REC)); p.ST(W2); p.LD(W2); p.LDB(W1); p.OR(('B',)); p.ST(REC, mode=M_Y)
    # span if shift > 64-W
    p.LD(SH); p.LDB(SS); p.CMP(('B',)); p.branch('BLE', nospan)
    # w1 = w0 >> (64-shift); REC[Y+1] |= w1
    p.LDI(64); p.LDB(SH); p.SUB(('B',)); p.MOVBA()
    p.LD(W0); p.SHRB(); p.ST(W1)
    p.LD(('Y', REC+1)); p.ST(W2); p.LD(W2); p.LDB(W1); p.OR(('B',)); p.ST(REC+1, mode=M_Y)
    p.label(nospan)
    p.INCX()
    p.LD(SH); p.LDB(W); p.ADD(('B',)); p.ST(SH)
    p.LD(SH); p.CMPI(64); p.branch('BLT', nob)
    p.LD(SH); p.SUBI(64); p.ST(SH)
    p.INCY()
    p.label(nob)
    p.LD(CNT); p.SUBI(1); p.ST(CNT); p.CMPI(0); p.branch('BNZ', loop)
    p.RET()
    return 'PACK_FIELD'


def emit_div_u64(g):
    """DIV_U64: A=num (unsigned64), B=den (unsigned>0) -> A=floor(num/den). Preserves X,Y."""
    p=g.p
    NUM=g.alloc('dv_num'); DEN=g.alloc('dv_den'); Q=g.alloc('dv_q'); R=g.alloc('dv_r')
    CNT=g.alloc('dv_cnt'); BIT=g.alloc('dv_bit')
    p.label('DIV_U64')
    p.ST(NUM); p.STB(DEN)
    p.LDI(0); p.ST(Q); p.ST(R)
    p.LDI(64); p.ST(CNT)
    loop=g.new_label('dv_loop'); nosub=g.new_label('dv_nosub'); nxt=g.new_label('dv_next')
    p.label(loop)
    # bit = num>>63
    p.LD(NUM); p.SHRI(63); p.ANDI(1); p.ST(BIT)
    # r = (r<<1)|bit
    p.LD(R); p.SHLI(1); p.LDB(BIT); p.OR(('B',)); p.ST(R)
    # num <<=1
    p.LD(NUM); p.SHLI(1); p.ST(NUM)
    # if r >= den
    p.LD(R); p.LDB(DEN); p.CMP(('B',)); p.branch('BLT', nosub)
    p.LD(R); p.LDB(DEN); p.SUB(('B',)); p.ST(R)
    p.LD(Q); p.SHLI(1); p.ADDI(1); p.ST(Q)
    p.JMP(nxt)
    p.label(nosub)
    p.LD(Q); p.SHLI(1); p.ST(Q)
    p.label(nxt)
    p.LD(CNT); p.SUBI(1); p.ST(CNT); p.CMPI(0); p.branch('BNZ', loop)
    p.LD(Q); p.RET()
    return 'DIV_U64'

def emit_mag4(g):
    """MAG4: A low3 code -> A=mag4(code). Preserves X,Y."""
    p=g.p
    p.label('MAG4')
    p.ANDI(7)
    p.CMPI(4); p.branch('BLE','mag4_le4')
    p.CMPI(6); p.branch('BLE','mag4_le6')
    p.LDI(12); p.RET()
    p.label('mag4_le6')
    p.MOVBA()
    p.CMP(('B',)) if False else None
    # A=c; want 2*c-4
    p.SHLI(1); p.SUBI(4); p.RET()
    p.label('mag4_le4')
    p.RET()

class Opt:
    def __init__(self, g):
        self.g = g; self.p = g.p
        V = {}
        self.V = V
        for name in ('P','PG','CT2','AT','ME','WS','WSNEW','EC','EC2','ECLIP',
                     'HOT','CLIP','INJ','WCPACK','BIAS','MBM1','CAP'):
            V[name] = g.alloc('opt_'+name)
        self.sub_done = True
        self.loop_back = False
    def setup_persist(self):
        p = self.p; V = self.V
        p.label('OPT_SETUP')
        # initialise counters and derived constants
        p.LDI(0)
        for n in ('ECLIP','HOT','CLIP','INJ'):
            p.ST(V[n])
        # WS old -> WSNEW = WS (bias keeps old scale; weight overwrites)
        p.LD(V['WS']); p.ST(V['WSNEW'])
        # MB_M1 / CAP depend on BIAS (persistent addresses)
        T = V['MBM1']; C = V['CAP']
        p.LD(V['BIAS']); p.CMPI(0); p.branch('BNZ','opt_bias_setup')
        p.LDI(15); p.ST(T)
        p.LDC(32767); p.ST(C)
        p.JMP('opt_setup_have')
        p.label('opt_bias_setup')
        p.LDI(39); p.ST(T)
        p.LDC((1<<39)-1); p.ST(C)
        p.label('opt_setup_have')
        self.MBM1, self.CAP = T, C

    # ---- helpers with X index
    def get_vm(self, arr=A_V):
        p = self.p
        p.LDX(arr); p.SHLI(24); p.SHRI(24)
    def get_ve(self, arr=A_V):
        p = self.p
        p.LDX(arr); p.SHRI(40); p.SHLI(53); p.SARI(53)
    def put_v(self, vm_scalar, ve_scalar, arr=A_V):
        """store packed V[X] = vm (low40) | (ve&0x7ff)<<40, clearing meta. Preserves scalars."""
        p = self.p
        p.LD(vm_scalar); p.SHLI(24); p.SHRI(24)  # mask40
        p.ST(self.TMPV)
        p.LD(ve_scalar); p.SHLI(53); p.SHRI(53)  # mask11
        p.SHLI(40); p.LDB(self.TMPV); p.OR(('B',)); p.STX(arr)

    # ------------------------------------------------------------------
    def emit_m_ema(self):
        p = self.p; V = self.V; g = self.g
        g.begin_phase()
        e1 = g.salloc('me_e1'); e2e = g.salloc('me_e2e')
        t1 = g.salloc('me_t1'); t2 = g.salloc('me_t2')
        bl1 = g.salloc('me_bl1'); bl2 = g.salloc('me_bl2')
        tv1 = g.salloc('me_tv1'); tv2 = g.salloc('me_tv2')
        top = g.salloc('me_top'); ec = V['EC']
        s1 = g.salloc('me_s1'); s2 = g.salloc('me_s2')
        term = g.salloc('me_term'); tmpv = g.salloc('me_tmp')
        self.TMPV = tmpv
        # e1 = me - 16; e2e = pg - 68 - 16
        p.LD(V['ME']); p.SUBI(16); p.ST(e1)
        p.LD(V['PG']); p.SUBI(68+16); p.ST(e2e)
        p.LDC(NEG_E); p.ST(top)
        # pass 1: topmax
        loop = g.new_label('me_p1'); nz1 = g.new_label(); nz2 = g.new_label()
        p.SETX(0); p.label(loop)
        # t1 = mm*58982
        p.LDX(A_A); p.LDCB(58982); p.CALL('MUL64'); p.ST(t1)
        p.CMPI(0)
        p.branch('BZ', nz1)
        # tv1 = e1 + bitlen(t1)
        p.BITLEN(); p.LDB(e1); p.ADD(('B',)); p.ST(tv1)
        p.JMP(nz2)
        p.label(nz1)
        p.LDC(NEG_E); p.ST(tv1)
        p.label(nz2)
        # t2 = g*6554
        p.LDX(A_G); p.LDCB(6554); p.CALL('MUL64'); p.ST(t2)
        p.CMPI(0); p.branch('BZ', g.new_label('me_z2'))
        lbl_z2 = p.items[-1].target
        p.BITLEN(); p.LDB(e2e); p.ADD(('B',)); p.ST(tv2)
        lbl_h2 = g.new_label()
        p.JMP(lbl_h2)
        p.label(lbl_z2)
        p.LDC(NEG_E); p.ST(tv2)
        p.label(lbl_h2)
        # update top max
        p.LD(tv1); p.LDB(top); p.CMP(('B',)); p.branch('BLE','me_t1skip')
        p.LD(tv1); p.ST(top)
        p.label('me_t1skip')
        p.LD(tv2); p.LDB(top); p.CMP(('B',)); p.branch('BLE','me_t2skip')
        p.LD(tv2); p.ST(top)
        p.label('me_t2skip')
        p.INCX(); p.CMPXI(16); p.branch('BLT', loop)
        # ec = top==NEG_E ? 0 : top-60
        self._emit_ec_from_top(top, ec)
        # pass 2: s1 = clipv(e1-ec), s2=clipv(e2e-ec)
        p.LD(e1); p.LDB(ec); p.SUB(('B',)); self._emit_clipv_to(s1)
        p.LD(e2e); p.LDB(ec); p.SUB(('B',)); self._emit_clipv_to(s2)
        loop2 = g.new_label('me_p2'); skip1 = g.new_label(); have1 = g.new_label()
        p.SETX(0); p.label(loop2)
        # t1 = mm*58982; shift by s1
        p.LDX(A_A); p.LDCB(58982); p.CALL('MUL64')
        p.ST(t1)
        p.LDB(s1); p.CALL('SHIFT_RN64'); p.ST(term)
        # t2 = g*6554; shift by s2; add
        p.LDX(A_G); p.LDCB(6554); p.CALL('MUL64')
        p.ST(t2)
        p.LDB(s2); p.CALL('SHIFT_RN64')
        p.LDB(term); p.ADD(('B',)); p.STX(A_S)
        p.INCX(); p.CMPXI(16); p.branch('BLT', loop2)


    # ------------------------------------------------------------------
    def emit_v_ema(self):
        p = self.p; V = self.V; g = self.g
        g.begin_phase()
        vm = g.salloc('ve_vm'); ve = g.salloc('ve_ve')
        a = g.salloc('ve_a'); bl_a = g.salloc('ve_bla'); bl2 = g.salloc('ve_bl2')
        gn = g.salloc('ve_gn'); t1 = g.salloc('ve_t1'); t2 = g.salloc('ve_t2')
        e1v = g.salloc('ve_e1v'); e2v = g.salloc('ve_e2v')
        bl1 = g.salloc('ve_bl1'); bl2b = g.salloc('ve_bl2b')
        tp1 = g.salloc('ve_tp1'); tp2 = g.salloc('ve_tp2')
        topv = g.salloc('ve_topv'); zero = g.salloc('ve_zero'); hi = g.salloc('ve_hi')
        ecv = g.salloc('ve_ecv'); th = g.salloc('ve_th'); tl = g.salloc('ve_tl')
        eh = g.salloc('ve_eh'); el = g.salloc('ve_el')
        s1 = g.salloc('ve_s1'); s2 = g.salloc('ve_s2'); tmp = g.salloc('ve_tmp')
        tot = g.salloc('ve_sum'); bls = g.salloc('ve_bls'); q = g.salloc('ve_q')
        carry = g.salloc('ve_carry'); vmnew = g.salloc('ve_vmnew'); venew = g.salloc('ve_venew')
        self.TMPV = g.salloc('ve_tmpv')
        loop = g.new_label('ve_loop')
        p.SETX(0); p.label(loop)
        # extract vm/ve
        self.get_vm(); p.ST(vm)
        self.get_ve(); p.ST(ve)
        # a = abs(g)
        p.LDX(A_G); p.ABS(); p.ST(a)
        # bl_a = bitlen(a)
        p.BITLEN(); p.ST(bl_a)
        # bl2 = bl_a>23 ? bl_a-23 : 0
        p.CMPI(23); p.branch('BLE','ve_bl2z')
        p.LD(bl_a); p.SUBI(23); p.ST(bl2); p.JMP('ve_bl2h')
        p.label('ve_bl2z'); p.LDI(0); p.ST(bl2)
        p.label('ve_bl2h')
        # gn = shift_rn64(a, -bl2)
        p.LDI(0); p.LDB(bl2); p.SUB(('B',)); p.MOVBA()
        p.LD(a); p.CALL('SHIFT_RN64'); p.ST(gn)
        # t1 = vm * 65470
        p.LD(vm); p.LDCB(65470); p.CALL('MUL64'); p.ST(t1)
        # t2 = (66*gn)*gn
        p.LD(gn); p.LDCB(66); p.CALL('MUL64'); p.LDB(gn); p.CALL('MUL64'); p.ST(t2)
        # e1v = ve -16
        p.LD(ve); p.SUBI(16); p.ST(e1v)
        # e2v = 2*(pg -68 + bl2) -16
        p.LD(V['PG']); p.SUBI(68); p.LDB(bl2); p.ADD(('B',)); p.SHLI(1); p.SUBI(16); p.ST(e2v)
        # bl1=bitlen(t1), bl2b=bitlen(t2), tp1/tp2
        p.LD(t1); p.BITLEN(); p.ST(bl1)
        p.LD(t2); p.BITLEN(); p.ST(bl2b)
        p.LD(t1); p.CMPI(0); p.branch('BZ','ve_tp1z')
        p.LD(e1v); p.LDB(bl1); p.ADD(('B',)); p.ST(tp1); p.JMP('ve_tp1h')
        p.label('ve_tp1z'); p.LDC(NEG_E); p.ST(tp1)
        p.label('ve_tp1h')
        p.LD(t2); p.CMPI(0); p.branch('BZ','ve_tp2z')
        p.LD(e2v); p.LDB(bl2b); p.ADD(('B',)); p.ST(tp2); p.JMP('ve_tp2h')
        p.label('ve_tp2z'); p.LDC(NEG_E); p.ST(tp2)
        p.label('ve_tp2h')
        # topv = max; zero; hi=(tp1>=tp2)
        p.LD(tp1); p.LDB(tp2); p.CMP(('B',)); p.branch('BLT','ve_hi0')
        # tp1 >= tp2
        p.LD(tp1); p.ST(topv); p.LDI(1); p.ST(hi); p.JMP('ve_hih')
        p.label('ve_hi0')
        p.LD(tp2); p.ST(topv); p.LDI(0); p.ST(hi)
        p.label('ve_hih')
        p.LD(topv); p.LDCB(NEG_E); p.CMP(('B',)); p.branch('BNZ','ve_nz')
        p.LDI(1); p.ST(zero); p.LDI(0); p.ST(ecv); p.JMP('ve_ech')
        p.label('ve_nz')
        p.LDI(0); p.ST(zero); p.LD(topv); p.SUBI(60); p.ST(ecv)
        p.label('ve_ech')
        # select th,tl,eh,el
        p.LD(hi); p.CMPI(0); p.branch('BZ','ve_sel2')
        # hi=1
        p.LD(t1); p.ST(th); p.LD(t2); p.ST(tl)
        p.LD(t1); p.CMPI(0); p.branch('BZ','ve_eh_neg')
        p.LD(e1v); p.ST(eh); p.JMP('ve_ehh')
        p.label('ve_eh_neg'); p.LDC(NEG_E); p.ST(eh)
        p.label('ve_ehh')
        p.LD(e2v); p.ST(el); p.JMP('ve_selh')
        p.label('ve_sel2')
        p.LD(t2); p.ST(th); p.LD(t1); p.ST(tl)
        p.LD(e2v); p.ST(eh)
        p.LD(t1); p.CMPI(0); p.branch('BZ','ve_el_neg')
        p.LD(e1v); p.ST(el); p.JMP('ve_selh')
        p.label('ve_el_neg'); p.LDC(NEG_E); p.ST(el)
        p.label('ve_selh')
        # s1=clipv(eh-ecv), s2=clipv(el-ecv)
        p.LD(eh); p.LDB(ecv); p.SUB(('B',)); self._emit_clipv_to(s1)
        p.LD(el); p.LDB(ecv); p.SUB(('B',)); self._emit_clipv_to(s2)
        # tmp = (zero || th==0)?0:shift(th,s1)
        p.LD(zero); p.CMPI(0); p.branch('BNZ','ve_tz')
        p.LD(th); p.CMPI(0); p.branch('BNZ','ve_tshift')
        p.label('ve_tz'); p.LDI(0); p.ST(tmp); p.JMP('ve_tmph')
        p.label('ve_tshift')
        p.LD(th); p.LDB(s1); p.CALL('SHIFT_RN64'); p.ST(tmp)
        p.label('ve_tmph')
        # tlow -> use tl shifted; store in q temporarily
        p.LD(zero); p.CMPI(0); p.branch('BNZ','ve_lz')
        p.LD(tl); p.CMPI(0); p.branch('BNZ','ve_lshift')
        p.label('ve_lz'); p.LDI(0); p.ST(q); p.JMP('ve_lh')
        p.label('ve_lshift')
        p.LD(tl); p.LDB(s2); p.CALL('SHIFT_RN64'); p.ST(q)
        p.label('ve_lh')
        p.LD(tmp); p.LDB(q); p.ADD(('B',)); p.ST(tot)
        # if sum==0 vmnew=venew=0 else normalize
        p.CMPI(0); p.branch('BNZ','ve_sum_nz')
        p.LDI(0); p.ST(vmnew); p.ST(venew); p.JMP('ve_put')
        p.label('ve_sum_nz')
        # bls=bitlen(sum); shift amount=40-bls
        p.LD(tot); p.BITLEN(); p.ST(bls)
        p.LDI(40); p.LDB(bls); p.SUB(('B',)); p.MOVBA()
        p.LD(tot); p.CALL('SHIFT_RN64'); p.ST(q)
        # carry = q >= V_ONE
        p.LDC(V_ONE); p.LDB(q); # CMP? need A vs B: A should be q or V_ONE
        p.LD(q); p.LDCB(V_ONE); p.CMP(('B',)); p.branch('BLT','ve_noc')
        p.LDI(1); p.ST(carry); p.LD(q); p.SHRI(1); p.ST(vmnew); p.JMP('ve_nch')
        p.label('ve_noc')
        p.LDI(0); p.ST(carry); p.LD(q); p.ST(vmnew)
        p.label('ve_nch')
        # venew = ecv + bls - 40 + carry
        p.LD(ecv); p.LDB(bls); p.ADD(('B',)); p.SUBI(40); p.LDB(carry); p.ADD(('B',)); p.ST(venew)
        p.label('ve_put')
        self.put_v(vmnew, venew)
        p.INCX(); p.CMPXI(16); p.branch('BLT', loop)


    # ------------------------------------------------------------------
    def emit_adam(self):
        p = self.p; V = self.V; g = self.g
        g.begin_phase()
        sw = g.salloc('ad_sw'); vm = g.salloc('ad_vm'); ve = g.salloc('ad_ve')
        live = g.salloc('ad_live'); hot = g.salloc('ad_hot')
        bls = g.salloc('ad_bls'); k1 = g.salloc('ad_k1')
        rm = g.salloc('ad_rm'); re = g.salloc('ad_re')
        rmu = g.salloc('ad_rmu'); reu = g.salloc('ad_reu')
        rm2 = g.salloc('ad_rm2'); mn2 = g.salloc('ad_mn2')
        p1 = g.salloc('ad_p1'); comb = g.salloc('ad_comb')
        e2v = g.salloc('ad_e2v'); e2cl = g.salloc('ad_e2cl')
        ebmax = g.salloc('ad_ebmax'); shstep = g.salloc('ad_shstep')
        sd = g.salloc('ad_sd'); dw = g.salloc('ad_dw')
        e2a = g.salloc('ad_e2a'); livem = g.salloc('ad_livem')
        tmp = g.salloc('ad_tmp'); tmp2 = g.salloc('ad_tmp2')
        tmpv = g.salloc('ad_tmpv'); self.TMPV = tmpv
        # pass 1
        p.LDC(NEG_E); p.ST(ebmax)
        loop = g.new_label('ad_p1'); p.SETX(0); p.label(loop)
        # sw, vm, ve
        p.LDX(A_S); p.ST(sw)
        self.get_vm(); p.ST(vm)
        self.get_ve(); p.ST(ve)
        # live = sw!=0 && vm!=0
        p.LDI(0); p.ST(live)
        p.LD(sw); p.CMPI(0); p.branch('BZ','ad_notlive')
        p.LD(vm); p.CMPI(0); p.branch('BZ','ad_notlive')
        p.LDI(1); p.ST(live)
        p.label('ad_notlive')
        # hot = live && ((((-ve)-39)>>>1) >=24)
        p.LDI(0); p.ST(hot)
        p.LD(live); p.CMPI(0); p.branch('BZ','ad_nothot')
        p.LD(ve); p.NEG(); p.SUBI(39); p.SARI(1)
        p.LDBI(24); p.CMP(('B',)); p.branch('BLT','ad_nothot')
        p.LDI(1); p.ST(hot)
        # hot count ++
        p.LD(V['HOT']); p.ADDI(1); p.ST(V['HOT'])
        p.label('ad_nothot')
        # bls = bitlen(S); k1 = bls>32 ? bls-32:0
        p.LD(sw); p.BITLEN(); p.ST(bls)
        p.CMPI(32); p.branch('BLE','ad_k1z')
        p.LD(bls); p.SUBI(32); p.ST(k1); p.JMP('ad_k1h')
        p.label('ad_k1z'); p.LDI(0); p.ST(k1)
        p.label('ad_k1h')
        # vpow rsqrt: set VP_SIGN=0, VP_VE=ve, A=vm
        p.LDI(0); p.ST(g.addr['vp_sign'])
        p.LD(ve); p.ST(g.addr['vp_ve'])
        p.LD(vm); p.CALL('VPOW'); p.ST(rm)
        p.LD(g.addr['vp_re']); p.ST(re)
        # rmu/reu for hot
        p.LD(hot); p.CMPI(0); p.branch('BZ','ad_nohot2')
        p.LDC(1<<30); p.ST(rmu)
        p.LDC(-6); p.ST(reu); p.JMP('ad_hot2h')
        p.label('ad_nohot2')
        p.LD(rm); p.ST(rmu); p.LD(re); p.ST(reu)
        p.label('ad_hot2h')
        # rm2 = shift_rn64(rmu, -24)
        p.LDBI(-24); p.LD(rmu); p.CALL('SHIFT_RN64'); p.ST(rm2)
        # mn2 = shift_rn64(sw, -k1)
        p.LDI(0); p.LDB(k1); p.SUB(('B',)); p.MOVBA()
        p.LD(sw); p.CALL('SHIFT_RN64'); p.ST(mn2)
        # comb = (mn2*rm2)*ct2
        p.LD(mn2); p.LDB(rm2); p.CALL('MUL64'); p.ST(p1)
        p.LD(p1); p.LDB(V['CT2']); p.CALL('MUL64'); p.ST(comb)
        # W = comb -> G[X]
        p.STX(A_G)
        # e2v = ec + k1 + reu + 4
        p.LD(V['EC']); p.LDB(k1); p.ADD(('B',)); p.LDB(reu); p.ADD(('B',)); p.ADDI(4); p.ST(e2v)
        # clip check live && (e2v < -96 || e2v > 80)
        p.LD(live); p.CMPI(0); p.branch('BZ','ad_noclip')
        p.LDCB(-96); p.LD(e2v); p.CMP(('B',)); p.branch('BLT','ad_doclip')
        p.LDBI(80); p.CMP(('B',)); p.branch('BLE','ad_noclip')
        p.label('ad_doclip')
        p.LD(V['CLIP']); p.ADDI(1); p.ST(V['CLIP'])
        p.label('ad_noclip')
        # e2cl = clamp(e2v,-96,80)
        p.LD(e2v); p.LDCB(-96); p.CMP(('B',)); p.branch('BGE','ad_cl_hi')
        p.LDC(-96); p.ST(e2cl); p.JMP('ad_cl_done')
        p.label('ad_cl_hi')
        p.LD(e2v); p.LDBI(80); p.CMP(('B',)); p.branch('BLE','ad_cl_ok')
        p.LDI(80); p.ST(e2cl); p.JMP('ad_cl_done')
        p.label('ad_cl_ok')
        p.LD(e2v); p.ST(e2cl)
        p.label('ad_cl_done')
        # ebmax = max(ebmax,e2cl)
        p.LD(e2cl); p.LDB(ebmax); p.CMP(('B',)); p.branch('BLE','ad_ebskip')
        p.LD(e2cl); p.ST(ebmax)
        p.label('ad_ebskip')
        # pack meta into V: low51 | (e2cl&0x7ff)<<51 | live<<62
        p.LDX(A_V); p.MOVBA(); p.LDC((1<<51)-1); p.AND(('B',)); p.ST(tmp)
        p.LD(e2cl); p.SHLI(53); p.SHRI(53); p.SHLI(51); p.ST(tmp2)
        p.LD(live); p.LDBI(62); p.SHLB(); p.LDB(tmp2); p.OR(('B',)); p.LDB(tmp); p.OR(('B',)); p.STX(A_V)
        p.INCX(); p.CMPXI(16); p.branch('BLT', loop)
        # shstep = ebmax + 68 - P
        p.LD(ebmax); p.ADDI(68); p.LDB(V['P']); p.SUB(('B',)); p.ST(shstep)
        # pass 2: dw
        loop2 = g.new_label('ad_p2'); p.SETX(0); p.label(loop2)
        # extract e2a/live from V meta
        p.LDX(A_V); p.SHRI(51); p.SHLI(53); p.SARI(53); p.ST(e2a)
        p.LDX(A_V); p.SHRI(62); p.ANDI(1); p.ST(livem)
        # sd = live ? shift_rn64(W, e2a-ebmax) : 0
        p.LD(livem); p.CMPI(0); p.branch('BZ','ad_sdz')
        p.LD(e2a); p.LDB(ebmax); p.SUB(('B',)); p.MOVBA()
        p.LDX(A_G); p.CALL('SHIFT_RN64'); p.ST(sd); p.JMP('ad_sdh')
        p.label('ad_sdz'); p.LDI(0); p.ST(sd)
        p.label('ad_sdh')
        # dw = shift_rn64(sd, shstep)
        p.LDB(shstep); p.LD(sd); p.CALL('SHIFT_RN64'); p.ST(dw)
        p.STX(A_DW)
        p.INCX(); p.CMPXI(16); p.branch('BLT', loop2)


    # ------------------------------------------------------------------
    def emit_bfp(self):
        p = self.p; V = self.V; g = self.g
        g.begin_phase()
        amax = g.salloc('bf_amax'); absq = g.salloc('bf_absq')
        bl = g.salloc('bf_bl'); s0 = g.salloc('bf_s0'); over = g.salloc('bf_over')
        s1b = g.salloc('bf_s1b'); q = g.salloc('bf_q'); tmp = g.salloc('bf_tmp')
        p.LDI(0); p.ST(amax)
        loop = g.new_label('bf_max'); p.SETX(0); p.label(loop)
        p.LDX(A_S); p.ABS(); p.ST(absq)
        p.LD(absq); p.LDB(amax); p.CMP(('B',)); p.branch('BLE','bf_maxskip')
        p.LD(absq); p.ST(amax)
        p.label('bf_maxskip')
        p.INCX(); p.CMPXI(16); p.branch('BLT', loop)
        # s0 = max(bitlen(amax) - (MBITS-1), 0)
        p.LD(amax); p.BITLEN(); p.ST(bl)
        p.LDB(V['MBM1']); p.CMP(('B',)); p.branch('BLE','bf_s0z')
        p.LD(bl); p.LDB(V['MBM1']); p.SUB(('B',)); p.ST(s0); p.JMP('bf_s0h')
        p.label('bf_s0z'); p.LDI(0); p.ST(s0)
        p.label('bf_s0h')
        # over pass
        p.LDI(0); p.ST(over)
        loop2 = g.new_label('bf_ov'); p.SETX(0); p.label(loop2)
        p.LDX(A_S); p.LDB(s0); p.CALL('RHE_SHIFT64'); p.ABS(); p.ST(absq)
        p.LD(absq); p.LDB(V['CAP']); p.CMP(('B',)); p.branch('BLE','bf_ovskip')
        p.LDI(1); p.ST(over)
        p.label('bf_ovskip')
        p.INCX(); p.CMPXI(16); p.branch('BLT', loop2)
        # s1b = s0 + over
        p.LD(s0); p.LDB(over); p.ADD(('B',)); p.ST(s1b)
        # quant pass -> A_A
        loop3 = g.new_label('bf_q'); p.SETX(0); p.label(loop3)
        p.LDX(A_S); p.LDB(s1b); p.CALL('RHE_SHIFT64'); p.STX(A_A)
        p.INCX(); p.CMPXI(16); p.branch('BLT', loop3)
        # me = ec + s1b
        p.LD(V['EC']); p.LDB(s1b); p.ADD(('B',)); p.ST(V['ME'])

    def emit_vstore(self):
        p = self.p; V = self.V; g = self.g
        g.begin_phase()
        vm = g.salloc('vs_vm'); ve = g.salloc('vs_ve'); bl = g.salloc('vs_bl')
        fl = g.salloc('vs_fl'); flmin = g.salloc('vs_flmin'); cap = g.salloc('vs_cap')
        k = g.salloc('vs_k'); thr = g.salloc('vs_thr'); ge = g.salloc('vs_ge')
        lv = g.salloc('vs_lv'); lq = g.salloc('vs_lq'); vmnew = g.salloc('vs_vmnew')
        venew = g.salloc('vs_venew'); tmp = g.salloc('vs_tmp'); tmp2 = g.salloc('vs_tmp2')
        self.TMPV = tmp
        # pass 1: flmin over nonzero vm
        p.LDI(1023); p.ST(flmin)
        loop = g.new_label('vs_min'); p.SETX(0); p.label(loop)
        self.get_vm(); p.ST(vm)
        self.get_ve(); p.ST(ve)
        p.CMPI(0); p.branch('BZ','vs_min_nz')
        p.LD(vm); p.BITLEN(); p.ST(bl)
        p.SUBI(1); p.LDB(ve); p.ADD(('B',)); p.ST(fl)
        p.LD(fl); p.LDB(flmin); p.CMP(('B',)); p.branch('BGE','vs_min_nz')
        p.LD(fl); p.ST(flmin)
        p.label('vs_min_nz')
        p.INCX(); p.CMPXI(16); p.branch('BLT', loop)
        # cap = 62 + 2*(flmin >>> 1)
        p.LD(flmin); p.SARI(1); p.SHLI(1); p.ADDI(62); p.ST(cap)
        # pass 2
        loop2 = g.new_label('vs_out'); p.SETX(0); p.label(loop2)
        self.get_vm(); p.ST(vm)
        p.CMPI(0); p.branch('BNZ','vs_nz')
        p.LDI(0); p.ST(vmnew); p.ST(venew); p.JMP('vs_put')
        p.label('vs_nz')
        self.get_ve(); p.ST(ve)
        p.LD(vm); p.BITLEN(); p.ST(bl)
        p.SUBI(1); p.ST(k)
        p.LDB(ve); p.ADD(('B',)); p.ST(fl)  # A currently k? wait: after SUBI(1), A=k; need A=ve+k
        # fix: load ve before add; currently A=k then LDB ve ADD B -> A=k+ve correct! yes A is k.
        # threshold = SQRT2_Q62 >> (62-k) logical
        p.LDI(62); p.LDB(k); p.SUB(('B',)); p.MOVBA()
        p.LDC(6521908912666391106); p.SHRB(); p.ST(thr)
        # ge = vm > thr
        p.LD(vm); p.LDB(thr); p.CMP(('B',)); p.branch('BLE','vs_ge0')
        p.LDI(1); p.ST(ge); p.JMP('vs_ge1')
        p.label('vs_ge0'); p.LDI(0); p.ST(ge)
        p.label('vs_ge1')
        p.LD(fl); p.LDB(ge); p.ADD(('B',)); p.ST(lv)
        # lq = min(lv, cap)
        p.LD(lv); p.LDB(cap); p.CMP(('B',)); p.branch('BLT','vs_lq_lv')
        p.LD(cap); p.ST(lq); p.JMP('vs_lqh')
        p.label('vs_lq_lv'); p.LD(lv); p.ST(lq)
        p.label('vs_lqh')
        p.LDC(1<<39); p.ST(vmnew)
        p.LD(lq); p.SUBI(39); p.ST(venew)
        p.label('vs_put')
        self.put_v(vmnew, venew)
        p.INCX(); p.CMPXI(16); p.branch('BLT', loop2)


    # ------------------------------------------------------------------
    def emit_store_project(self):
        p = self.p; V = self.V; g = self.g
        g.begin_phase()
        wcwork = g.salloc('sp_wcw'); code = g.salloc('sp_code'); mag = g.salloc('sp_mag')
        decsh = g.salloc('sp_decsh'); n = g.salloc('sp_n'); a = g.salloc('sp_a')
        dec = g.salloc('sp_dec'); dw48 = g.salloc('sp_dw48'); diff = g.salloc('sp_diff')
        tgt = g.salloc('sp_tgt'); tmag = g.salloc('sp_tmag'); amax = g.salloc('sp_amax')
        encstat = g.salloc('sp_estat'); t = g.salloc('sp_t')
        # dec_sh_old = (WS>>2)+34-P
        p.LD(V['WS']); p.SHRI(2); p.ADDI(34); p.LDB(V['P']); p.SUB(('B',)); p.ST(decsh)
        p.LD(V['WCPACK']); p.ST(wcwork)
        p.LDI(0); p.ST(amax)
        loop = g.new_label('sp_tgt'); p.SETX(0); p.label(loop)
        # code = wcwork & 0xF ; wcwork >>=4
        p.LD(wcwork); p.ANDI(0xF); p.ST(code)
        p.LD(wcwork); p.SHRI(4); p.ST(wcwork)
        # mag = mag4(code&7)
        p.LD(code); p.CALL('MAG4'); p.ST(mag)
        # n = (4 + (WS&3))*mag
        p.LD(V['WS']); p.ANDI(3); p.ADDI(4); p.MOVBA()
        p.LD(mag); p.CALL('MUL64'); p.ST(n)
        # a = shift_rn64(n, decsh)
        p.LDB(decsh); p.LD(n); p.CALL('SHIFT_RN64'); p.ST(a)
        # sign from code bit3
        p.LD(code); p.ANDI(8); p.CMPI(0); p.branch('BZ','sp_old_pos')
        p.LD(a); p.NEG(); p.ST(a)
        p.label('sp_old_pos')
        # dec = signextend48(a)
        p.LD(a); p.SHLI(16); p.SARI(16); p.ST(dec)
        # dw48 = signextend48(DW[X])
        p.LDX(A_DW); p.SHLI(16); p.SARI(16); p.ST(dw48)
        # diff = dec - dw48
        p.LD(dec); p.LDB(dw48); p.SUB(('B',)); p.ST(diff)
        # clamp to signed 48
        p.LDC((1<<47)-1); p.LDB(diff); p.CMP(('B',)); p.branch('BGE','sp_cl_hi')
        p.LDC((1<<47)-1); p.ST(tgt); p.JMP('sp_cl_done')
        p.label('sp_cl_hi')
        p.LDC(-(1<<47)); p.LDB(diff); p.CMP(('B',)); p.branch('BLE','sp_cl_ok')
        p.LDC(-(1<<47)); p.ST(tgt); p.JMP('sp_cl_done')
        p.label('sp_cl_ok')
        p.LD(diff); p.ST(tgt)
        p.label('sp_cl_done')
        # store TGT in A[X]
        p.LD(tgt); p.STX(A_A)
        # tmag = abs(tgt); update amax
        p.ABS(); p.ST(tmag)
        p.LDB(amax); p.CMP(('B',)); p.branch('BLE','sp_am_skip')
        p.LD(tmag); p.ST(amax)
        p.label('sp_am_skip')
        # pack sign|mag into encoder input X
        # signbit = (tgt>>63)&1 <<63
        p.LD(tgt); p.SARI(63); p.ANDI(1); p.LDBI(63); p.SHLB(); p.ST(t)
        p.LD(tmag); p.LDB(t); p.OR(('B',)); p.ENCWR()
        p.INCX(); p.CMPXI(16); p.branch('BLT', loop)
        # write amax and P to encoder
        p.SETX(16); p.LD(amax); p.ENCWR()
        p.SETX(17); p.LD(V['P']); p.ENCWR()
        # start encoder: write 1 to SP_ENC_STAT
        p.LDI(1); p.ST(SP_ENC_STAT)
        # poll done
        poll = g.new_label('sp_poll'); p.label(poll)
        p.LD(SP_ENC_STAT); p.ANDI(1); p.branch('BZ', poll)
        p.LD(SP_ENC_STAT); p.ST(encstat)
        # clip bit1 -> ECLIP
        p.LD(encstat); p.SHRI(1); p.ANDI(1); p.ST(V['ECLIP'])
        # scale bits15:8 -> WSNEW
        p.LD(encstat); p.SHRI(8); p.ANDI(0xFF); p.ST(V['WSNEW'])
        # codes -> WCPACK
        p.LD(SP_ENC_CODES); p.ST(V['WCPACK'])
        # decode new codes -> E (ERR array)
        p.LD(V['WSNEW']); p.SHRI(2); p.ADDI(34); p.LDB(V['P']); p.SUB(('B',)); p.ST(decsh)
        p.LD(V['WCPACK']); p.ST(wcwork)
        loop2 = g.new_label('sp_err'); p.SETX(0); p.label(loop2)
        p.LD(wcwork); p.ANDI(0xF); p.ST(code)
        p.LD(wcwork); p.SHRI(4); p.ST(wcwork)
        p.LD(code); p.CALL('MAG4'); p.ST(mag)
        p.LD(V['WSNEW']); p.ANDI(3); p.ADDI(4); p.MOVBA()
        p.LD(mag); p.CALL('MUL64'); p.ST(n)
        p.LDB(decsh); p.LD(n); p.CALL('SHIFT_RN64'); p.ST(a)
        p.LD(code); p.ANDI(8); p.CMPI(0); p.branch('BZ','sp_new_pos')
        p.LD(a); p.NEG(); p.ST(a)
        p.label('sp_new_pos')
        p.LD(a); p.SHLI(16); p.SARI(16); p.ST(dec)
        # errv = clamp48(signextend48(TGT) - dec)
        p.LDX(A_A); p.SHLI(16); p.SARI(16); p.LDB(dec); p.SUB(('B',)); p.ST(diff)
        p.LDC((1<<47)-1); p.LDB(diff); p.CMP(('B',)); p.branch('BGE','sp_e_hi')
        p.LDC((1<<47)-1); p.ST(tgt); p.JMP('sp_e_done')
        p.label('sp_e_hi')
        p.LDC(-(1<<47)); p.LDB(diff); p.CMP(('B',)); p.branch('BLE','sp_e_ok')
        p.LDC(-(1<<47)); p.ST(tgt); p.JMP('sp_e_done')
        p.label('sp_e_ok')
        p.LD(diff); p.ST(tgt)
        p.label('sp_e_done')
        p.LD(tgt); p.STX(A_ERR)
        p.INCX(); p.CMPXI(16); p.branch('BLT', loop2)

    def emit_inject(self):
        p = self.p; V = self.V; g = self.g
        g.begin_phase()
        sw = g.salloc('in_sw'); vm = g.salloc('in_vm'); ve = g.salloc('in_ve')
        bnd = g.salloc('in_bnd'); nbnd = g.salloc('in_nbnd')
        e = g.salloc('in_e'); bl = g.salloc('in_bl'); sn = g.salloc('in_sn')
        en = g.salloc('in_en'); e2p = g.salloc('in_e2p'); sq = g.salloc('in_sq')
        re = g.salloc('in_re'); m1 = g.salloc('in_m1'); tmp = g.salloc('in_tmp')
        p2 = g.salloc('in_p2'); topmax = g.salloc('in_topmax'); ec2 = g.salloc('in_ec2')
        t1 = g.salloc('in_t1'); t2 = g.salloc('in_t2'); bl1 = g.salloc('in_bl1')
        bl2 = g.salloc('in_bl2'); s1 = g.salloc('in_s1'); s2 = g.salloc('in_s2')
        tmpv = g.salloc('in_tmpv'); tmp2 = g.salloc('in_tmp2'); self.TMPV = tmpv
        # bound = 64 * shift_rn64(2 + (WSNEW&3), (WSNEW>>2)+34-P)
        p.LD(V['WSNEW']); p.SHRI(2); p.ADDI(34); p.LDB(V['P']); p.SUB(('B',)); p.MOVBA()
        p.LD(V['WSNEW']); p.ANDI(3); p.ADDI(2); p.CALL('SHIFT_RN64')
        p.SHLI(6); p.ST(bnd); p.NEG(); p.ST(nbnd)
        # reload X? SHIFT preserved X but we weren't in loop; set later
        p.LDC(NEG_E); p.ST(topmax)
        # pass 1
        loop = g.new_label('in_p1'); p.SETX(0); p.label(loop)
        p.LDX(A_ERR); p.ST(e)
        # clamp e to [-bnd,bnd]
        p.LD(e); p.LDB(bnd); p.CMP(('B',)); p.branch('BLE','in_gt_ok')
        p.LD(bnd); p.ST(e); p.LD(V['INJ']); p.ADDI(1); p.ST(V['INJ']); p.JMP('in_cl_ok')
        p.label('in_gt_ok')
        p.LD(e); p.LDB(nbnd); p.CMP(('B',)); p.branch('BGE','in_cl_ok')
        p.LD(nbnd); p.ST(e); p.LD(V['INJ']); p.ADDI(1); p.ST(V['INJ'])
        p.label('in_cl_ok')
        # save e in tmp2 for live check
        p.LD(e); p.ST(tmp2)
        # bl = bitlen(e); sn = bl>24 ? bl-24 : 0
        p.BITLEN(); p.ST(bl)
        p.CMPI(24); p.branch('BLE','in_snz')
        p.LD(bl); p.SUBI(24); p.ST(sn); p.JMP('in_snh')
        p.label('in_snz'); p.LDI(0); p.ST(sn)
        p.label('in_snh')
        # en = signextend26(shift_rn64(e, -sn))
        p.LDI(0); p.LDB(sn); p.SUB(('B',)); p.MOVBA()
        p.LD(e); p.CALL('SHIFT_RN64'); p.SHLI(38); p.SARI(38); p.ST(en)
        # vpow sqrt: VP_SIGN=1, A=vm, VP_VE=ve
        self.get_vm(); p.ST(vm)
        self.get_ve(); p.ST(ve)
        p.LDI(1); p.ST(g.addr['vp_sign']); p.LD(ve); p.ST(g.addr['vp_ve'])
        p.LD(vm); p.CALL('VPOW'); p.ST(sq)
        p.LD(g.addr['vp_re']); p.ST(re)
        # p2 = tmp*AT if vm!=0 && e!=0 else 0
        # first compute m1 = en*sq
        p.LD(en); p.LDB(sq); p.CALL('MUL64'); p.ST(m1)
        # shift_rn64(m1, -24) -> tmp
        p.LDBI(-24); p.LD(m1); p.CALL('SHIFT_RN64'); p.ST(tmp)
        # * AT (signed48 signextended in V['AT'])
        p.LD(tmp); p.LDB(V['AT']); p.CALL('MUL64'); p.ST(p2)
        # mask p2 if vm==0 || e==0
        p.LD(vm); p.CMPI(0); p.branch('BZ','in_p2z')
        p.LD(tmp2); p.CMPI(0); p.branch('BNZ','in_p2ok')
        p.label('in_p2z'); p.LDI(0); p.ST(p2)
        p.label('in_p2ok')
        # store P2 in A_A[X]
        p.LD(p2); p.STX(A_A)
        # e2p = (P -68 + sn +4) + re ; truncate 11 bits for storage/meta
        p.LD(V['P']); p.SUBI(68); p.LDB(sn); p.ADD(('B',)); p.ADDI(4); p.LDB(re); p.ADD(('B',)); p.ST(e2p)
        # pack e2p low11 into V meta bits51..61, clearing old meta; keep low51
        p.LDX(A_V); p.MOVBA(); p.LDC((1<<51)-1); p.AND(('B',)); p.ST(tmpv)
        p.LD(e2p); p.SHLI(53); p.SHRI(53); p.SHLI(51); p.ST(tmp2)
        p.LD(tmpv); p.LDB(tmp2); p.OR(('B',)); p.STX(A_V)
        # topmax update: t1 from S, t2 from P2/e2p
        p.LDX(A_S); p.ST(sw)
        p.CMPI(0); p.branch('BZ','in_t1z')
        p.BITLEN(); p.LDB(V['EC']); p.ADD(('B',)); p.ST(t1); p.JMP('in_t1h')
        p.label('in_t1z'); p.LDC(NEG_E); p.ST(t1)
        p.label('in_t1h')
        p.LD(p2); p.CMPI(0); p.branch('BZ','in_t2z')
        p.BITLEN(); p.ST(bl2)
        p.LD(e2p); p.SHLI(53); p.SARI(53); p.LDB(bl2); p.ADD(('B',)); p.ST(t2); p.JMP('in_t2h')
        p.label('in_t2z'); p.LDC(NEG_E); p.ST(t2)
        p.label('in_t2h')
        p.LD(t1); p.LDB(topmax); p.CMP(('B',)); p.branch('BLE','in_tskip1')
        p.LD(t1); p.ST(topmax)
        p.label('in_tskip1')
        p.LD(t2); p.LDB(topmax); p.CMP(('B',)); p.branch('BLE','in_tskip2')
        p.LD(t2); p.ST(topmax)
        p.label('in_tskip2')
        p.INCX(); p.CMPXI(16); p.branch('BLT', loop)
        # ec2 = topmax==NEG_E ? 0 : topmax-60
        p.LD(topmax); p.LDCB(NEG_E); p.CMP(('B',)); p.branch('BNZ','in_ec2nz')
        p.LDI(0); p.ST(ec2); p.JMP('in_ec2h')
        p.label('in_ec2nz'); p.LD(topmax); p.SUBI(60); p.ST(ec2)
        p.label('in_ec2h')
        # pass 2: compute S_new = shift_rn64(S, ec-ec2) + shift_rn64(P2, e2p-ec2)
        loop2 = g.new_label('in_p2'); p.SETX(0); p.label(loop2)
        # s1
        p.LDX(A_S); p.ST(sw)
        p.LD(V['EC']); p.LDB(ec2); p.SUB(('B',)); p.MOVBA()
        p.LD(sw); p.CALL('SHIFT_RN64'); p.ST(s1)
        # extract e2p from V meta
        p.LDX(A_V); p.SHRI(51); p.SHLI(53); p.SARI(53); p.ST(e2p)
        p.LD(e2p); p.LDB(ec2); p.SUB(('B',)); p.MOVBA()
        p.LDX(A_A); p.CALL('SHIFT_RN64'); p.ST(s2)
        p.LD(s1); p.LDB(s2); p.ADD(('B',)); p.STX(A_S)
        p.INCX(); p.CMPXI(16); p.branch('BLT', loop2)
        # EC = ec2
        p.LD(ec2); p.ST(V['EC'])


    # ------------------------------------------------------------------
    def _u_call(self, dest, word, width, signed, dstsh=0):
        p=self.p; g=self.g
        W = g.addr['uf_w']; M = g.addr['uf_mask']; SG = g.addr['uf_signed']
        SS = g.addr['uf_signsh']; DS = g.addr['uf_dstsh']; SH = g.addr['uf_shift']; CNT = g.addr['uf_cnt']
        p.SETX(dest); p.SETY(word)
        p.LDI(width); p.ST(W)
        p.LDI(1 if signed else 0); p.ST(SG)
        p.LDI(dstsh); p.ST(DS)
        p.CALL('UNPACK_FIELD')
    def _p_call(self, src, word, width, srcsh=0):
        p=self.p; g=self.g
        W = g.addr['pf_w']; M = g.addr['pf_mask']; SS = g.addr['pf_signsh']
        SRC = g.addr['pf_srcsh']; SH = g.addr['pf_shift']; CNT = g.addr['pf_cnt']
        p.SETX(src); p.SETY(word)
        p.LDI(width); p.ST(W)
        p.LDI(srcsh); p.ST(SRC)
        p.CALL('PACK_FIELD')
    def emit_unpack(self):
        p=self.p; V=self.V; g=self.g
        # bias branch
        p.LD(V['BIAS']); p.CMPI(0); p.branch('BNZ','unpack_bias')
        # weight: mm(16 signed) word0; vm word5 w40; ve word15 w11 dstsh40; g word20 w48 signed; wc word18; me word4; ws word19
        self._u_call(A_A, 0, 16, True)
        self._u_call(A_V, 5, 40, False, 0)
        self._u_call(A_V, 15, 11, False, 40)
        self._u_call(A_G, 20, 48, True)
        p.LD(REC+18); p.ST(V['WCPACK'])
        p.LD(REC+4); p.ANDI(0xFF); p.MOVBA()  # me low11 signextend needs 0x7ff
        # do me with shifts to signextend 11 from low bits
        p.LD(REC+4); p.SHLI(53); p.SARI(53); p.ST(V['ME'])
        p.LD(REC+19); p.ANDI(0xFF); p.ST(V['WS'])
        p.JMP('unpack_done')
        p.label('unpack_bias')
        # bias: mm(40 signed) word0; vm word11 w40; ve word21 w11 dstsh40; g word26 w48 signed; wc word24; me word10; ws word25
        self._u_call(A_A, 0, 40, True)
        self._u_call(A_V, 11, 40, False, 0)
        self._u_call(A_V, 21, 11, False, 40)
        self._u_call(A_G, 26, 48, True)
        p.LD(REC+24); p.ST(V['WCPACK'])
        p.LD(REC+10); p.SHLI(53); p.SARI(53); p.ST(V['ME'])
        p.LD(REC+25); p.ANDI(0xFF); p.ST(V['WS'])
        p.label('unpack_done')
    def emit_pack(self):
        p=self.p; V=self.V; g=self.g
        p.LD(V['BIAS']); p.CMPI(0); p.branch('BNZ','pack_bias')
        # zero REC words0..19
        p.LDI(0); p.MOVYA()
        zc = g.salloc('pk_zc'); p.LDI(20); p.ST(zc)
        zl = g.new_label('pk_zero'); p.label(zl)
        p.LDI(0); p.ST(REC, mode=M_Y)
        p.INCY(); p.LD(zc); p.SUBI(1); p.ST(zc); p.CMPI(0); p.branch('BNZ', zl)
        # pack weight fields
        self._p_call(A_A, 0, 16, 0)
        p.LD(V['ME']); p.SHLI(53); p.SHRI(53); p.ST(REC+4)
        self._p_call(A_V, 5, 40, 0)
        self._p_call(A_V, 15, 11, 40)
        p.LD(V['WCPACK']); p.ST(REC+18)
        p.LD(V['WSNEW']); p.ANDI(0xFF); p.ST(REC+19)
        p.JMP('pack_done')
        p.label('pack_bias')
        # zero REC words0..25
        p.LDI(0); p.MOVYA()
        zc2 = g.salloc('pk_zc2'); p.LDI(26); p.ST(zc2)
        zl2 = g.new_label('pk_zero2'); p.label(zl2)
        p.LDI(0); p.ST(REC, mode=M_Y)
        p.INCY(); p.LD(zc2); p.SUBI(1); p.ST(zc2); p.CMPI(0); p.branch('BNZ', zl2)
        self._p_call(A_A, 0, 40, 0)
        p.LD(V['ME']); p.SHLI(53); p.SHRI(53); p.ST(REC+10)
        self._p_call(A_V, 11, 40, 0)
        self._p_call(A_V, 21, 11, 40)
        p.LD(V['WCPACK']); p.ST(REC+24)
        p.LD(V['WSNEW']); p.ANDI(0xFF); p.ST(REC+25)
        p.label('pack_done')
    def emit_status(self):
        p=self.p; V=self.V; g=self.g
        g.begin_phase()
        st = g.salloc('st_opt'); st2 = g.salloc('st_opt2')
        # build the whole status in scratch; write it once so host polling never sees a partial done word
        p.LDI(1); p.SHLI(2); p.ST(st)
        p.LD(V['BIAS']); p.SHLI(3); p.LDB(st); p.OR(('B',)); p.ST(st)
        p.LD(V['HOT']); p.SHLI(8); p.LDB(st); p.OR(('B',)); p.ST(st)
        p.LD(V['INJ']); p.SHLI(13); p.LDB(st); p.OR(('B',)); p.ST(st)
        p.LD(V['CLIP']); p.SHLI(18); p.LDB(st); p.OR(('B',)); p.ST(st)
        p.LD(V['HOT']); p.ST(st2)
        p.LD(V['CLIP']); p.SHLI(5); p.LDB(st2); p.OR(('B',)); p.ST(st2)
        p.LD(V['INJ']); p.SHLI(11); p.LDB(st2); p.OR(('B',)); p.ST(st2)
        p.LD(V['ECLIP']); p.SHLI(16); p.LDB(st2); p.OR(('B',)); p.ST(st2)
        p.LD(st2); p.ST(OPT_ST2)
        p.LD(st); p.ST(OPT_STAT)
    def emit_entry(self):
        p=self.p; V=self.V; g=self.g
        p.label('OPT_ENTER')
        # ack/clear command and read config specials
        p.LD(SP_CTRL); p.ST(V['WCPACK'])  # temporary hold ctrl? WCPACK later overwritten; okay use? better use CT2? use free? use V['BIAS'] after extract
        p.LDI(0); p.ST(SP_CTRL)
        p.LD(V['WCPACK']); p.SHRI(1); p.ANDI(1); p.ST(V['BIAS'])
        # P/PG
        p.LD(SP_CFG); p.ST(V['WCPACK'])
        p.ANDI(0xFF); p.ST(V['P'])
        p.LD(V['WCPACK']); p.SHRI(8); p.ANDI(0x7F); p.ST(V['PG'])
        # CT2 = (ct>>20)&0xFFF
        p.LD(SP_CT); p.SHRI(20); p.SHLI(52); p.SHRI(52); p.ST(V['CT2'])
        # AT sign extended 48
        p.LD(SP_AT); p.ST(V['AT'])
        # unpack
        self.emit_unpack()
        # setup persistent counters/derived
        self.setup_persist()
        # phases
        self.emit_m_ema(); self.emit_v_ema(); self.emit_adam()
        p.LD(V['BIAS']); p.CMPI(0); p.branch('BNZ','entry_skip_store')
        self.emit_store_project(); self.emit_inject()
        p.label('entry_skip_store')
        self.emit_bfp()
        p.LD(V['BIAS']); p.CMPI(0); p.branch('BNZ','entry_skip_vs')
        self.emit_vstore()
        p.label('entry_skip_vs')
        self.emit_pack()
        self.emit_status()
        if self.loop_back: p.JMP('IDLE')
        else: p.HALT()


    # ------------------------------------------------------------------
    def emit_softmax(self):
        p=self.p; g=self.g
        g.begin_phase()
        cfg=g.salloc('sm_cfg'); shift=g.salloc('sm_shift'); frac=g.salloc('sm_frac')
        target=g.salloc('sm_target'); bshift=g.salloc('sm_bshift')
        vraw=g.salloc('sm_vraw'); su=g.salloc('sm_su'); tmp=g.salloc('sm_tmp')
        sat=g.salloc('sm_sat'); satcnt=g.salloc('sm_satcnt'); lim=g.salloc('sm_lim')
        mag=g.salloc('sm_mag'); maxz=g.salloc('sm_max'); z=g.salloc('sm_z')
        d=g.salloc('sm_d'); prod=g.salloc('sm_prod'); k=g.salloc('sm_k'); e=g.salloc('sm_e')
        ssum=g.salloc('sm_ssum'); etgt=g.salloc('sm_etgt'); tiny=g.salloc('sm_tiny')
        dead=g.salloc('sm_dead'); sf=g.salloc('sm_sf'); ef=g.salloc('sm_ef')
        ls=g.salloc('sm_ls'); le=g.salloc('sm_le'); diff=g.salloc('sm_diff')
        lossp=g.salloc('sm_lossp'); loss=g.salloc('sm_loss'); num=g.salloc('sm_num')
        pval=g.salloc('sm_pval'); dz=g.salloc('sm_dz'); onehot=g.salloc('sm_onehot')
        mask=g.salloc('sm_mask')
        p.label('SM_ENTER')
        # ack command
        p.LD(SP_CTRL); p.LDI(0); p.ST(SP_CTRL)
        # config
        p.LD(SM_CFG); p.ST(cfg)
        p.ANDI(0xFF); p.SHLI(56); p.SARI(56); p.ST(shift)
        p.LD(cfg); p.SHRI(8); p.ANDI(0xFF); p.ST(frac)
        p.LD(cfg); p.SHRI(16); p.ANDI(0xFF); p.ST(target)
        p.LD(cfg); p.SHRI(24); p.ANDI(0x1F); p.ST(bshift)
        p.LDI(0); p.ST(satcnt)
        p.LD(SM_MASK); p.ST(mask)
        # ---- shift logits in place (A_S), count saturations
        loop=g.new_label('sm_sh'); negl=g.new_label('sm_shneg'); suok=g.new_label('sm_suok')
        suhave=g.new_label('sm_suhave'); shz=g.new_label('sm_shz'); shnz=g.new_label('sm_shnz')
        shnegv=g.new_label('sm_shnegv'); shfitp=g.new_label('sm_shfitp'); shfitn=g.new_label('sm_shfitn')
        shstore=g.new_label('sm_shstore'); noclamp=g.new_label('sm_noclamp')
        shskip=g.new_label('sm_shskip')
        p.SETX(0); p.label(loop)
        p.GETX(); p.MOVBA(); p.LD(mask); p.SHRB(); p.ANDI(1); p.branch('BZ', shskip)
        p.LDX(A_S); p.SHLI(16); p.SARI(16); p.ST(vraw)
        p.LD(shift); p.CMPI(0); p.branch('BLT', negl)
        # positive shift: su=min(shift,47)
        p.LD(shift); p.LDBI(47); p.CMP(('B',)); p.branch('BLE', suok)
        p.LDI(47); p.ST(su); p.JMP(suhave)
        p.label(suok); p.LD(shift); p.ST(su)
        p.label(suhave)
        p.LD(vraw); p.CMPI(0); p.branch('BNZ', shnz)
        p.LDI(0); p.ST(tmp); p.LDI(0); p.ST(sat); p.JMP(shstore)
        p.label(shnz)
        p.LD(vraw); p.branch('BN', shnegv)
        # positive value
        p.LDC((1<<47)-1); p.LDB(su); p.SHRB(); p.ST(lim)
        p.LD(vraw); p.LDB(lim); p.CMP(('B',)); p.branch('BLE', shfitp)
        p.LDC((1<<47)-1); p.ST(tmp); p.LDI(1); p.ST(sat); p.JMP(shstore)
        p.label(shfitp)
        p.LDB(su); p.LD(vraw); p.CALL('SHIFT_RN64'); p.ST(tmp); p.LDI(0); p.ST(sat); p.JMP(shstore)
        p.label(shnegv)
        p.LD(vraw); p.NEG(); p.ST(mag)
        p.LDC(1<<47); p.LDB(su); p.SHRB(); p.ST(lim)
        p.LD(mag); p.LDB(lim); p.CMP(('B',)); p.branch('BLE', shfitn)
        p.LDC(-(1<<47)); p.ST(tmp); p.LDI(1); p.ST(sat); p.JMP(shstore)
        p.label(shfitn)
        p.LDB(su); p.LD(vraw); p.CALL('SHIFT_RN64'); p.ST(tmp); p.LDI(0); p.ST(sat); p.JMP(shstore)
        p.label(negl)
        p.LDB(shift); p.LD(vraw); p.CALL('SHIFT_RN64'); p.ST(tmp); p.LDI(0); p.ST(sat)
        p.label(shstore)
        p.LD(sat); p.CMPI(0); p.branch('BZ', noclamp)
        p.LD(satcnt); p.ADDI(1); p.ST(satcnt)
        p.label(noclamp)
        p.LD(tmp); p.STX(A_S)
        p.label(shskip)
        p.INCX(); p.CMPXI(16); p.branch('BLT', loop)
        # ---- max
        p.LDC(1<<63); p.ST(maxz)
        mx=g.new_label('sm_max'); mxskip=g.new_label('sm_mxskip')
        p.SETX(0); p.label(mx)
        p.GETX(); p.MOVBA(); p.LD(mask); p.SHRB(); p.ANDI(1); p.branch('BZ', mxskip)
        p.LDX(A_S); p.ST(z)
        p.LDB(maxz); p.CMP(('B',)); p.branch('BLE', mxskip)
        p.LD(z); p.ST(maxz)
        p.label(mxskip)
        p.INCX(); p.CMPXI(16); p.branch('BLT', mx)
        # ---- k and exp
        p.LDI(0); p.ST(ssum); p.ST(etgt); p.ST(tiny)
        ex=g.new_label('sm_exp'); nott=g.new_label('sm_nott'); tin0=g.new_label('sm_tin0')
        kok=g.new_label('sm_kok')
        exskip=g.new_label('sm_exskip'); excont=g.new_label('sm_excont')
        p.SETX(0); p.label(ex)
        p.GETX(); p.MOVBA(); p.LD(mask); p.SHRB(); p.ANDI(1); p.branch('BZ', exskip)
        p.LDX(A_S); p.ST(z)
        p.LD(maxz); p.LDB(z); p.SUB(('B',)); p.ST(d)
        p.LDCB(94548); p.LD(d); p.CALL('MUL64'); p.ST(prod)
        p.LDB(frac); p.LD(prod); p.SHRB(); p.ST(k)
        p.LDCB(4194304); p.CMP(('B',)); p.branch('BLE', kok)
        p.LDC(4194304); p.ST(k)
        p.label(kok)
        p.LD(k); p.CALL('EXP2_NEG'); p.ST(e)
        p.STX(A_A)
        p.LD(ssum); p.LDB(e); p.ADD(('B',)); p.ST(ssum)
        p.GETX(); p.LDB(target); p.CMP(('B',)); p.branch('BNZ', nott)
        p.LD(e); p.ST(etgt)
        p.CMPI(0); p.branch('BNZ', tin0)
        p.LDI(1); p.ST(tiny); p.JMP(nott)
        p.label(tin0); p.LDI(0); p.ST(tiny)
        p.label(nott)
        p.JMP(excont)
        p.label(exskip)
        p.LDI(0); p.ST(e); p.STX(A_A)
        p.label(excont)
        p.INCX(); p.CMPXI(16); p.branch('BLT', ex)
        # dead
        p.LD(ssum); p.CMPI(0); p.branch('BNZ','sm_nd')
        p.LDI(1); p.ST(dead); p.JMP('sm_dh')
        p.label('sm_nd'); p.LDI(0); p.ST(dead)
        p.label('sm_dh')
        # loss
        p.LD(dead); p.CMPI(0); p.branch('BZ','sm_sf0')
        p.LDI(1); p.ST(sf); p.JMP('sm_sfh')
        p.label('sm_sf0'); p.LD(ssum); p.ST(sf)
        p.label('sm_sfh')
        p.LD(sf); p.CALL('LOG2_Q24'); p.ST(ls)
        p.LD(etgt); p.CMPI(0); p.branch('BNZ','sm_ef0')
        p.LDI(1); p.ST(ef); p.JMP('sm_efh')
        p.label('sm_ef0'); p.LD(etgt); p.ST(ef)
        p.label('sm_efh')
        p.LD(ef); p.CALL('LOG2_Q24'); p.ST(le)
        p.LD(ls); p.LDB(le); p.SUB(('B',)); p.ST(diff)
        p.LDCB(11629080); p.LD(diff); p.CALL('MUL64'); p.SHRI(24); p.ST(lossp)
        p.LD(dead); p.CMPI(0); p.branch('BZ','sm_lz')
        p.LDI(0); p.ST(loss); p.JMP('sm_lh')
        p.label('sm_lz'); p.LD(lossp); p.ST(loss)
        p.label('sm_lh')
        # ---- division and outputs
        p.LDC(1<<30); p.ST(onehot)
        dv=g.new_label('sm_div'); nott2=g.new_label('sm_nott2')
        dvskip=g.new_label('sm_dvskip'); dvcont=g.new_label('sm_dvcont')
        p.SETX(0); p.label(dv)
        p.GETX(); p.MOVBA(); p.LD(mask); p.SHRB(); p.ANDI(1); p.branch('BZ', dvskip)
        p.LDX(A_A); p.SHLI(30); p.ST(num)
        p.LDB(sf); p.LD(num); p.CALL('DIV_U64')
        p.SHLI(33); p.SHRI(33); p.ST(pval)
        p.LD(pval); p.ST(dz)
        p.GETX(); p.LDB(target); p.CMP(('B',)); p.branch('BNZ', nott2)
        p.LD(dz); p.LDB(onehot); p.SUB(('B',)); p.ST(dz)
        p.label(nott2)
        p.LDB(bshift); p.LD(dz); p.SARB(); p.ST(dz)
        p.LD(dz); p.SHLI(32); p.LDB(pval); p.OR(('B',)); p.STX(A_V)
        p.JMP(dvcont)
        p.label(dvskip)
        p.LDI(0); p.STX(A_V)
        p.label(dvcont)
        p.INCX(); p.CMPXI(16); p.branch('BLT', dv)
        # result words first, one complete status word last
        p.LD(satcnt); p.ST(SM_SAT)
        p.LD(loss); p.ST(SM_LOSS)
        p.LDI(2); p.ST(tmp)
        p.LD(dead); p.SHLI(2); p.LDB(tmp); p.OR(('B',)); p.ST(tmp)
        p.LD(tiny); p.SHLI(3); p.LDB(tmp); p.OR(('B',)); p.ST(tmp)
        p.LD(tmp); p.ST(SM_STAT)
        if self.loop_back: p.JMP('IDLE')
        else: p.HALT()

    def _emit_ec_from_top(self, top, ec):
        """ec = (top == NEG_E) ? 0 : top - 60"""
        p=self.p
        p.LD(top); p.LDCB(NEG_E); p.CMP(('B',)); p.branch('BNZ','ec_have')
        p.LDI(0); p.ST(ec); p.JMP('ec_done')
        p.label('ec_have')
        p.LD(top); p.SUBI(60); p.ST(ec)
        p.label('ec_done')

    def _emit_clipv_to(self, dst):
        """A currently holds d; store clipv(d) to dst. Uses scratch temp B? preserve A/dst; clobbers A."""
        p=self.p; g=self.g
        hi = g.new_label('clip_hi'); lo = g.new_label('clip_lo'); done = g.new_label('clip_done')
        # if A > 62 -> 62
        p.LDBI(62); p.CMP(('B',)); p.branch('BLE', hi)
        p.LDI(62); p.ST(dst); p.JMP(done)
        p.label(hi)
        # if A < -63 -> -63; compare A with -63
        p.LDCB(-63); p.CMP(('B',)); p.branch('BGE', lo)
        p.LDC(-63); p.ST(dst); p.JMP(done)
        p.label(lo)
        p.ST(dst)
        p.label(done)

# ---------------------------------------------------------------------------
def load_fixture(path='rtl/tb/vec_optim_loop.txt'):
    lines = open(path).read().splitlines()
    n = int(lines[0]); pos = 1; rows=[]
    def s64hex(x):
        v=int(x,16); return v-(1<<64) if v>>63 else v
    for r in range(n):
        isb,P,eg,ct,at,me = map(int,lines[pos].split()); pos+=1
        ws=int(lines[pos]); pos+=1
        arr=[]
        for _ in range(5): arr.append([s64hex(x) for x in lines[pos].split()]); pos+=1
        me_o=int(lines[pos]); ws_o=int(lines[pos+1]); pos+=2
        outs=[]
        for _ in range(6): outs.append([s64hex(x) for x in lines[pos].split()]); pos+=1
        rows.append(dict(isb=isb,P=P,eg=eg,ct=ct,at=at,me=me,ws=ws,
                         mm=arr[0],vm=arr[1],ve=arr[2],g=arr[3],wc=arr[4],
                         mm_o=outs[0],vm_o=outs[1],ve_o=outs[2],wc_o=outs[3],dw=outs[4],err=outs[5],
                         me_o=me_o,ws_o=ws_o))
    return rows

if __name__ == '__main__':
    import fixp_softmax as fs, fixp_train as ft, fixp, numpy as np
    g=Gen(); p=g.p; p.HALT()
    emit_shift_rn64(g); emit_rhe_shift64(g); emit_mul64_scalar(g)
    emit_log2_q24(g); emit_exp2_neg(g); emit_vpow(g); emit_div_u64(g); emit_mag4(g)
    emit_unpack_field(g); emit_pack_field(g)
    opt=Opt(g)
    opt.emit_entry()
    opt.emit_softmax()
    p.resolve()
    print('instrs', len(p.rom), 'next_scal', hex(g.next_scal))
    rows=load_fixture()
    def pack_rec(row,out=False):
        isb=row['isb']; nw=38 if isb else 32; mw=40 if isb else 16
        if isb:
            off_me,off_vm,off_ve,off_wc,off_ws,off_g=640,704,1344,1536,1600,1664
        else:
            off_me,off_vm,off_ve,off_wc,off_ws,off_g=256,320,960,1152,1216,1280
        mm=row['mm_o'] if out else row['mm']; vm=row['vm_o'] if out else row['vm']
        ve=row['ve_o'] if out else row['ve']; wc=row['wc_o'] if out else row['wc']
        gv=row['g']; me=row['me_o'] if out else row['me']; ws=row['ws_o'] if out else row['ws']
        r=0
        for i in range(16):
            r |= (mm[i]&((1<<mw)-1))<<(i*mw)
            r |= (vm[i]&MASK40)<<(off_vm+i*40)
            r |= (ve[i]&0x7FF)<<(off_ve+i*11)
            r |= (wc[i]&0xF)<<(off_wc+i*4)
            r |= (gv[i]&MASK48)<<(off_g+i*48)
        r |= (me&0x7FF)<<off_me
        r |= (ws&0xFF)<<off_ws
        return [(r>>(64*k))&MASK64 for k in range(nw)]
    for r,row in enumerate(rows):
        sim=Sim(p,exp_rom=list(fs.EXP2),log_rom=list(fs.LOG2))
        V=opt.V
        recin=pack_rec(row,False); recwant=pack_rec(row,True)
        for k,v in enumerate(recin): sim.mem[REC+k]=v
        enc={'in':[0]*16,'amax':0,'p':0,'status':0,'codes':0}
        def on_encwr(X,A):
            if X<16: enc['in'][X]=A&MASK64
            elif X==16: enc['amax']=A&MASK48
            elif X==17: enc['p']=A&0x7F
        def do_enc():
            vals=[]
            for i in range(16):
                mag=enc['in'][i]&MASK48; neg=(enc['in'][i]>>63)&1
                vals.append(-mag if neg else mag)
            codes,sc,cnt=fixp.encode(np.array(vals,dtype=np.int64).reshape(1,16),ft.FMT,enc['p'],rule='nearest')
            clip=1 if cnt['clip']>0 else 0; scale=int(sc.reshape(-1)[0])&0xFF; pk=0
            for i in range(16): pk|=(int(codes.reshape(-1)[i])&0xF)<<(4*i)
            enc['codes']=pk; enc['status']=1|(clip<<1)|(scale<<8)
        def wh(a,v):
            if a==SP_ENC_STAT:
                if v&1: do_enc()
                return True
            return False
        ctrl=1 | ((row['isb']&1)<<1) | (0<<2)
        cfg=(row['P']&0xFF)|(((row['eg']+68)&0xFF)<<8)
        ctlow=row['ct']&MASK48
        at=row['at']&MASK48
        atse=at-(1<<48) if at>>47 else at
        def rh(a):
            if a==SP_CTRL: return ctrl
            if a==SP_CFG: return cfg
            if a==SP_CT: return ctlow
            if a==SP_AT: return u64(atse)
            if a==SP_ENC_STAT: return enc['status']
            if a==SP_ENC_CODES: return enc['codes']
            return None
        sim.on_encwr=on_encwr; sim.write_hook=wh; sim.read_hook=rh
        sim.pc=p.lab_pc['OPT_ENTER']; sim.stack=[]; sim.halted=False; sim.run(max_instr=8_000_000)
        recgot=sim.mem[REC:REC+(38 if row['isb'] else 32)]
        # compare output record: ignore g? pack_rec includes g from input; our REC untouched g should match
        bad=False
        for k in range(len(recwant)):
            if recgot[k]!=recwant[k]:
                print('row',r,'bias',row['isb'],'record word',k,'FAIL got',hex(recgot[k]),'want',hex(recwant[k])); bad=True; break
        if bad: break
        # check status done bits
        st=sim.mem[OPT_STAT]
        if not (st&4) or ((st>>3)&1)!=row['isb']:
            print('row',r,'status fail',hex(st)); break
        print('row',r,'bias',row['isb'],'record ok instrs',sim.instrs)
    else: print('ALL RECORD ROWS OK')
    # softmax fixture test
    import fixp_softmax as fs
    lines=open('rtl/tb/softmax16_vectors.txt').read().splitlines()
    n=int(lines[0]); pos=1
    for r in range(n):
        sh,fr,tg,bs=map(int,lines[pos].split()); pos+=1
        raw=list(map(int,lines[pos].split())); pos+=1
        wp=list(map(int,lines[pos].split())); pos+=1
        wdz=list(map(int,lines[pos].split())); pos+=1
        wd,wt,wl=map(int,lines[pos].split()); pos+=1
        sim=Sim(p,exp_rom=list(fs.EXP2),log_rom=list(fs.LOG2))
        cfg=((bs&0xFF)<<24)|((tg&0xFF)<<16)|((fr&0xFF)<<8)|(sh&0xFF)
        sim.mem[SM_CFG]=u64(cfg)
        for i in range(16): sim.mem[A_S+i]=raw[i]&MASK48
        sim.pc=p.lab_pc['SM_ENTER']; sim.stack=[]; sim.halted=False
        def rh(a):
            if a==SP_CTRL: return 1|(2<<2)
            if a==SM_MASK: return 0xFFFF
            return None
        sim.read_hook=rh
        sim.run(max_instr=5_000_000)
        st=sim.mem[SM_STAT]
        if ((st>>2)&1)!=wd or ((st>>3)&1)!=wt or (st&2)==0:
            print('sm row',r,'flags fail',hex(st),wd,wt); break
        if sim.mem[SM_LOSS]!= (wl&0xFFFFFFFF):
            print('sm row',r,'loss fail',hex(sim.mem[SM_LOSS]),hex(wl&0xFFFFFFFF)); break
        bad=False
        for i in range(16):
            word=sim.mem[A_V+i]; pg=word&0xFFFFFFFF; dz=(word>>32)&0xFFFFFFFF
            if pg!=(wp[i]&0xFFFFFFFF):
                print('sm row',r,'p',i,hex(pg),hex(wp[i]&0xFFFFFFFF)); bad=True; break
            if dz!=(wdz[i]&0xFFFFFFFF):
                print('sm row',r,'dz',i,hex(dz),hex(wdz[i]&0xFFFFFFFF)); bad=True; break
        if bad: break
        print('sm row',r,'ok instrs',sim.instrs,'sat',sim.mem[SM_SAT])
    else: print('ALL SOFTMAX ROWS OK')
