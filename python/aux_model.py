#!/usr/bin/env python3
"""Aux microengine model + assembler (18-bit instruction, 4096 words).

The aux CPU is a 64-bit accumulator machine with two 64-bit registers (A, B),
two 8-bit index/counter registers (X, Y), a 256-word 64-bit data memory, and
two table ROMs (exp2, log2).  An instruction is 18 bits.
"""
from dataclasses import dataclass

MASK64 = (1 << 64) - 1
MASK8 = 0xFF

def u64(x): return x & MASK64
def s64(x):
    x &= MASK64
    return x - (1 << 64) if (x >> 63) else x
def sx12(x):
    x &= 0xFFF
    return x - 0x1000 if (x & 0x800) else x

OP = {
    'NOP':0, 'HALT':1, 'LDI':2, 'LDBI':3, 'LDC':4, 'LDCB':5,
    'LD':6, 'LDB':7, 'ST':8, 'STB':9, 'MOVBA':10, 'XCHG':11,
    'ADD':12, 'SUB':13, 'AND':14, 'OR':15, 'XOR':16, 'CMP':17, 'TST':18,
    'SHLB':19, 'SHRB':20, 'SARB':21,
    'SHLI':22, 'SHRI':23, 'SARI':24,
    'BITLEN':25, 'EXP':26, 'LOG':27,
    'SETX':28, 'SETY':29, 'INCX':30, 'INCY':31, 'CMPXI':32, 'CMPYI':33,
    'GETX':34, 'GETY':35,
    'JMP':36, 'CALL':37, 'RET':38,
    'BZ':39, 'BNZ':40, 'BN':41, 'BNN':42,
    'BLT':43, 'BGE':44, 'BGT':45, 'BLE':46,
    'BLO':47, 'BHS':48,
    'NEG':49, 'ABS':50, 'MOVXA':51, 'MOVYA':52, 'ENCWR':53,
}
REV = {v:k for k,v in OP.items()}

# operand modes
M_ABS, M_X, M_Y, M_XY, M_B, M_IMM = 0, 1, 2, 3, 4, 5

BRANCH_OPS = {OP[n] for n in ('JMP','CALL','BZ','BNZ','BN','BNN','BLT','BGE','BGT','BLE','BLO','BHS')}
ALU_OPS = {OP[n] for n in ('ADD','SUB','AND','OR','XOR','CMP','TST')}
MEMOPS = {OP[n] for n in ('LD','LDB','ST','STB')}
IMM12_OPS = {OP['LDI'], OP['LDBI']}
CONST_OPS = {OP['LDC'], OP['LDCB']}
IMM6_OPS = {OP['SHLI'], OP['SHRI'], OP['SARI']}
IMM8_OPS = {OP['SETX'], OP['SETY'], OP['CMPXI'], OP['CMPYI']}

@dataclass
class Item:
    kind: str
    name: str = ''
    iid: int = -1

class Program:
    def __init__(self):
        self.items = []
        self.consts = []
        self.const_map = {}
        self.rom = []
        self.lab_pc = {}
        self.cur = None
        self.optimized = False
    def label(self, name):
        if name in self.lab_pc: raise RuntimeError("dup label "+name)
        self.lab_pc[name] = sum(1 for it in self.items if it.kind=='i')
        self.items.append(Item('label', name=name))
    def const(self, val):
        val &= MASK64
        if val not in self.const_map:
            self.const_map[val] = len(self.consts)
            self.consts.append(val)
        idx = self.const_map[val]
        if idx >= 64: raise RuntimeError("constant table overflow")
        return idx
    def emit(self, op, payload=0, target=None):
        if isinstance(op, str): op = OP[op]
        it = Item('i'); it.op = op; it.payload = payload & 0xFFF; it.target = target
        it.iid = len(self.items)
        self.items.append(it)
        return it
    def _mem(self, op, mode, addr):
        return self.emit(op, ((mode & 7) << 8) | (addr & 0xFF))
    # builder methods
    def NOP(self): return self.emit('NOP')
    def HALT(self): return self.emit('HALT')
    def LDI(self, v): return self.emit('LDI', v & 0xFFF)
    def LDBI(self, v): return self.emit('LDBI', v & 0xFFF)
    def LDC(self, val): return self.emit('LDC', self.const(val) & 0x3F)
    def LDCB(self, val): return self.emit('LDCB', self.const(val) & 0x3F)
    def _src_payload(self, src):
        if isinstance(src, tuple):
            k = src[0]
            if k == 'B': return (M_B << 8)
            if k == 'imm': return (M_IMM << 8) | (src[1] & 0xFF)
            if k == 'X': return (M_X << 8) | (src[1] & 0xFF)
            if k == 'Y': return (M_Y << 8) | (src[1] & 0xFF)
            if k == 'XY': return (M_XY << 8) | (src[1] & 0xFF)
        if isinstance(src, int):
            return (M_ABS << 8) | (src & 0xFF)
        raise ValueError(src)
    def LD(self, src): return self._mem('LD', *self._src_payload(src) and (self._src_payload(src)>>8, self._src_payload(src)&0xFF))
    def LDB(self, src): return self._mem('LDB', self._src_payload(src)>>8, self._src_payload(src)&0xFF)
    def ST(self, addr, mode=M_ABS): return self._mem('ST', mode, addr)
    def STB(self, addr, mode=M_ABS): return self._mem('STB', mode, addr)
    def LDX(self, base): return self._mem('LD', M_X, base)
    def LDBX(self, base): return self._mem('LDB', M_X, base)
    def STX(self, base): return self._mem('ST', M_X, base)
    def STBX(self, base): return self._mem('STB', M_X, base)
    def LDAB(self): return self._mem('LD', M_B, 0)
    def LDBS(self): return self._mem('LDB', M_B, 0)
    def alu(self, name, src): return self._mem(name, self._src_payload(src)>>8, self._src_payload(src)&0xFF)
    def ADD(self, src): return self.alu('ADD', src)
    def SUB(self, src): return self.alu('SUB', src)
    def AND(self, src): return self.alu('AND', src)
    def OR(self, src): return self.alu('OR', src)
    def XOR(self, src): return self.alu('XOR', src)
    def CMP(self, src): return self.alu('CMP', src)
    def TST(self, src): return self.alu('TST', src)
    def ADDI(self, v):
        if v < 0: return self.SUB(('imm', -v))
        if v > 255: raise ValueError("ADDI >255; use const")
        return self.ADD(('imm', v))
    def SUBI(self, v):
        if v < 0: return self.ADD(('imm', -v))
        if v > 255: raise ValueError("SUBI >255; use const")
        return self.SUB(('imm', v))
    def ANDI(self, v):
        if not (0 <= v <= 255): raise ValueError("ANDI >255; use const")
        return self.AND(('imm', v))
    def ORI(self, v):
        if not (0 <= v <= 255): raise ValueError("ORI >255; use const")
        return self.OR(('imm', v))
    def XORI(self, v):
        if not (0 <= v <= 255): raise ValueError("XORI >255; use const")
        return self.XOR(('imm', v))
    def CMPI(self, v):
        if v < 0: raise ValueError("CMPI negative; use const/B")
        if v > 255: raise ValueError("CMPI >255; use const/B")
        return self.CMP(('imm', v))
    def TSTI(self, v):
        if not (0 <= v <= 255): raise ValueError("TSTI >255; use const/B")
        return self.TST(('imm', v))
    def SHLB(self): return self.emit('SHLB')
    def SHRB(self): return self.emit('SHRB')
    def SARB(self): return self.emit('SARB')
    def SHLI(self, v): return self.emit('SHLI', v & 0x3F)
    def SHRI(self, v): return self.emit('SHRI', v & 0x3F)
    def SARI(self, v): return self.emit('SARI', v & 0x3F)
    def BITLEN(self): return self.emit('BITLEN')
    def EXP(self): return self.emit('EXP')
    def LOG(self): return self.emit('LOG')
    def SETX(self, v): return self.emit('SETX', v & 0xFF)
    def SETY(self, v): return self.emit('SETY', v & 0xFF)
    def INCX(self): return self.emit('INCX')
    def INCY(self): return self.emit('INCY')
    def CMPXI(self, v): return self.emit('CMPXI', v & 0xFF)
    def CMPYI(self, v): return self.emit('CMPYI', v & 0xFF)
    def GETX(self): return self.emit('GETX')
    def GETY(self): return self.emit('GETY')
    def MOVBA(self): return self.emit('MOVBA')
    def XCHG(self): return self.emit('XCHG')
    def NEG(self): return self.emit('NEG')
    def ABS(self): return self.emit('ABS')
    def MOVXA(self): return self.emit('MOVXA')
    def MOVYA(self): return self.emit('MOVYA')
    def ENCWR(self): return self.emit('ENCWR')
    def branch(self, name, label): return self.emit(name, target=label)
    def JMP(self, label): return self.emit('JMP', target=label)
    def CALL(self, label): return self.emit('CALL', target=label)
    def RET(self): return self.emit('RET')
    def optimize(self):
        if self.optimized: return
        self.optimized = True
        items = self.items
        out = []
        i = 0
        ALU_WITH_SRC = {OP['ADD'],OP['SUB'],OP['AND'],OP['OR'],OP['XOR'],OP['CMP'],OP['TST']}
        while i < len(items):
            it = items[i]
            # pattern: LD A,src ; LDB B,src2 ; ALU_OP B   -> LD A,src ; ALU_OP src2
            if (i+2 < len(items) and it.kind=='i' and items[i+1].kind=='i' and items[i+2].kind=='i'
                and it.op == OP['LD'] and items[i+1].op == OP['LDB']
                and items[i+2].op in ALU_WITH_SRC and ((items[i+2].payload >> 8) & 7) == M_B
                and ((items[i+1].payload >> 8) & 7) != M_B):
                a = items[i+1]
                c = items[i+2]
                new = Item('i'); new.op = c.op; new.payload = a.payload; new.target = None
                out.append(it); out.append(new)
                i += 3
                continue
            # pattern: LDI 0 ; LDB src ; SUB B ; MOVBA  -> LD src ; NEG ; MOVBA
            if (i+3 < len(items) and it.kind=='i' and items[i+1].kind=='i' and items[i+2].kind=='i' and items[i+3].kind=='i'
                and it.op == OP['LDI'] and (it.payload & 0xFFF) == 0
                and items[i+1].op == OP['LDB'] and ((items[i+1].payload >> 8) & 7) != M_B
                and items[i+2].op == OP['SUB'] and ((items[i+2].payload >> 8) & 7) == M_B
                and items[i+3].op == OP['MOVBA']):
                b = items[i+1]
                ld = Item('i'); ld.op = OP['LD']; ld.payload = b.payload; ld.target=None
                ng = Item('i'); ng.op = OP['NEG']; ng.payload = 0; ng.target=None
                out.extend([ld, ng, items[i+3]])
                i += 4
                continue
            out.append(it); i += 1
        # second pass: drop CMPI 0 after a result-producing A op (flags already mean result vs 0)
        RES_OPS = {OP[n] for n in ('LD','LDI','LDC','ADD','SUB','AND','OR','XOR','SHLB','SHRB','SARB',
                                   'SHLI','SHRI','SARI','BITLEN','EXP','LOG','GETX','GETY','NEG','ABS')}
        out2 = []
        for it2 in out:
            if (it2.kind=='i' and it2.op == OP['CMP'] and ((it2.payload>>8)&7)==M_IMM
                and (it2.payload & 0xFF) == 0 and out2 and out2[-1].kind=='i'
                and out2[-1].op in RES_OPS):
                continue
            out2.append(it2)
        self.items = out2
    def resolve(self):
        self.optimize()
        pc = 0; lab_pc = {}
        for it in self.items:
            if it.kind == 'label': lab_pc[it.name] = pc
            else: it.pc = pc; pc += 1
        if pc > 4096: raise RuntimeError(f"program too long: {pc} > 4096")
        out = []
        for it in self.items:
            if it.kind == 'label': continue
            op = it.op
            word = (op << 12)
            if op in BRANCH_OPS:
                if it.target is None: raise RuntimeError("branch without target")
                tgt = lab_pc[it.target]
                if tgt > 4095: raise RuntimeError("target >4095")
                word |= tgt
            else:
                word |= it.payload & 0xFFF
            out.append(word & 0x3FFFF)
        self.rom = out; self.lab_pc = lab_pc
        return out

class Sim:
    def __init__(self, prog, exp_rom=None, log_rom=None, consts=None):
        self.p = prog; self.prog = prog
        self.prog.resolve()
        self.mem = [0]*256
        self.A=0; self.B=0; self.X=0; self.Y=0
        self.pc=0; self.stack=[]; self.halted=False
        self.fz=False; self.fn=False; self.flts=False; self.fltu=False
        self.cycles=0; self.instrs=0
        self.exp_rom = exp_rom; self.log_rom = log_rom
        self.consts = consts if consts is not None else prog.consts
        self.trace = None
        self.read_hook = None
        self.write_hook = None
        self.on_encwr = None
    def mread(self, a):
        a &= 0xFF
        if self.read_hook is not None:
            r = self.read_hook(a)
            if r is not None: return int(r) & MASK64
        return self.mem[a] & MASK64
    def mwrite(self, a, v):
        a &= 0xFF; v &= MASK64
        if self.write_hook is not None and self.write_hook(a, v): return
        self.mem[a] = v
    def set_res_flags(self, r):
        r &= MASK64
        self.fz = (r == 0); self.fn = bool((r>>63)&1)
        self.flts = s64(r) < 0; self.fltu = False
    def set_cmp_flags(self, a, b):
        r = (a - b) & MASK64
        self.fz = (r == 0); self.fn = bool((r>>63)&1)
        self.flts = s64(a) < s64(b); self.fltu = (a & MASK64) < (b & MASK64)
    def eff(self, mode, addr):
        if mode == M_ABS: return addr
        if mode == M_X: return (addr + self.X) & 0xFF
        if mode == M_Y: return (addr + self.Y) & 0xFF
        if mode == M_XY: return (addr + self.X + self.Y) & 0xFF
        raise ValueError("mode has no address")
    def src(self, mode, addr):
        if mode == M_B: return self.B & MASK64
        if mode == M_IMM: return addr & 0xFF
        return self.mread(self.eff(mode, addr))
    def step(self):
        if self.halted: return False
        word = self.p.rom[self.pc]
        op = (word >> 12) & 0x3F
        payload = word & 0xFFF
        name = REV[op]
        mode = (payload >> 8) & 7
        addr = payload & 0xFF
        target = payload & 0xFFF if op in BRANCH_OPS else 0
        npc = self.pc + 1
        self.instrs += 1; self.cycles += 1
        if self.trace is not None: self.trace.append((self.pc,name,self.A,self.B,self.X,self.Y))
        if name == 'NOP': pass
        elif name == 'HALT': self.halted = True; return False
        elif name == 'LDI':
            self.A = sx12(payload) & MASK64; self.set_res_flags(self.A)
        elif name == 'LDBI':
            self.B = sx12(payload) & MASK64
        elif name == 'LDC':
            idx = payload & 0x3F; self.A = int(self.consts[idx]) & MASK64; self.set_res_flags(self.A)
        elif name == 'LDCB':
            idx = payload & 0x3F; self.B = int(self.consts[idx]) & MASK64
        elif name == 'LD':
            v = self.src(mode, addr); self.A = v; self.set_res_flags(v)
        elif name == 'LDB':
            self.B = self.src(mode, addr)
        elif name == 'ST':
            self.mwrite(self.eff(mode, addr), self.A)
        elif name == 'STB':
            self.mwrite(self.eff(mode, addr), self.B)
        elif name == 'MOVBA': self.B = self.A
        elif name == 'XCHG': self.A, self.B = self.B, self.A
        elif name in ('ADD','SUB','AND','OR','XOR'):
            b = self.src(mode, addr); a = self.A
            if name == 'ADD': r = (a + b) & MASK64
            elif name == 'SUB': r = (a - b) & MASK64
            elif name == 'AND': r = a & b
            elif name == 'OR': r = a | b
            else: r = a ^ b
            self.A = r; self.set_res_flags(r)
        elif name == 'CMP': self.set_cmp_flags(self.A, self.src(mode, addr))
        elif name == 'TST': self.set_res_flags(self.A & self.src(mode, addr))
        elif name == 'SHLB':
            sh = self.B & 0x3F; r = (self.A << sh) & MASK64; self.A=r; self.set_res_flags(r)
        elif name == 'SHRB':
            sh = self.B & 0x3F; r = (self.A >> sh) & MASK64; self.A=r; self.set_res_flags(r)
        elif name == 'SARB':
            sh = self.B & 0x3F; r = (s64(self.A) >> sh) & MASK64; self.A=r; self.set_res_flags(r)
        elif name == 'SHLI':
            sh = payload & 0x3F; r = (self.A << sh) & MASK64; self.A=r; self.set_res_flags(r)
        elif name == 'SHRI':
            sh = payload & 0x3F; r = (self.A >> sh) & MASK64; self.A=r; self.set_res_flags(r)
        elif name == 'SARI':
            sh = payload & 0x3F; r = (s64(self.A) >> sh) & MASK64; self.A=r; self.set_res_flags(r)
        elif name == 'BITLEN':
            mag = self.A & MASK64
            if mag >> 63: mag = (-mag) & MASK64
            r = mag.bit_length() & MASK64; self.A=r; self.set_res_flags(r)
        elif name == 'EXP':
            idx = self.A & 0x1FF
            r = int(self.exp_rom[idx]) if self.exp_rom else 0
            self.A = r & MASK64; self.set_res_flags(r)
        elif name == 'LOG':
            idx = self.A & 0x1FF
            r = int(self.log_rom[idx]) if self.log_rom else 0
            self.A = r & MASK64; self.set_res_flags(r)
        elif name == 'SETX': self.X = payload & 0xFF
        elif name == 'SETY': self.Y = payload & 0xFF
        elif name == 'INCX': self.X = (self.X + 1) & 0xFF
        elif name == 'INCY': self.Y = (self.Y + 1) & 0xFF
        elif name == 'CMPXI': self.set_cmp_flags(self.X, payload & 0xFF)
        elif name == 'CMPYI': self.set_cmp_flags(self.Y, payload & 0xFF)
        elif name == 'GETX': self.A = self.X & MASK64; self.set_res_flags(self.A)
        elif name == 'GETY': self.A = self.Y & MASK64; self.set_res_flags(self.A)
        elif name == 'JMP': npc = target
        elif name == 'CALL':
            if len(self.stack) >= 8: raise RuntimeError("stack overflow")
            self.stack.append(npc); npc = target
        elif name == 'RET':
            if not self.stack: raise RuntimeError("stack underflow")
            npc = self.stack.pop()
        elif name in ('BZ','BNZ','BN','BNN','BLT','BGE','BGT','BLE','BLO','BHS'):
            if name == 'BZ': c = self.fz
            elif name == 'BNZ': c = not self.fz
            elif name == 'BN': c = self.fn
            elif name == 'BNN': c = not self.fn
            elif name == 'BLT': c = self.flts
            elif name == 'BGE': c = not self.flts
            elif name == 'BGT': c = (not self.flts) and (not self.fz)
            elif name == 'BLE': c = self.flts or self.fz
            elif name == 'BLO': c = self.fltu
            elif name == 'BHS': c = not self.fltu
            if c: npc = target
        elif name == 'NEG':
            self.A = (-self.A) & MASK64; self.set_res_flags(self.A)
        elif name == 'ABS':
            self.A = (abs(s64(self.A))) & MASK64; self.set_res_flags(self.A)
        elif name == 'MOVXA': self.X = self.A & 0xFF
        elif name == 'MOVYA': self.Y = self.A & 0xFF
        elif name == 'ENCWR':
            if self.on_encwr is not None: self.on_encwr(self.X, self.A)
        else: raise RuntimeError("bad op "+name)
        self.pc = npc
        return not self.halted
    def run(self, max_instr=10_000_000):
        n = 0
        while not self.halted and n < max_instr:
            if not self.step(): break
            n += 1
        if n >= max_instr: raise RuntimeError("sim max_instr")

if __name__ == '__main__':
    p = Program(); p.HALT(); p.SETX(0)
    p.label('lp')
    p.LDI(5); p.MOVBA(); p.LDX(0x10); p.ADD(('B',)); p.STX(0x10)
    p.INCX(); p.CMPXI(3); p.branch('BLT','lp')
    p.HALT()
    s = Sim(p); s.pc = 1; s.run()
    print("rom", s.p.rom[:6], "mem", s.mem[0x10:0x13], "instrs", s.instrs)
