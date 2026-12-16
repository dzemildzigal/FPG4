# fwd4.py
#
# The driver for `fwd_top`, written the way PYNQ expects a custom IP to be driven.
#
# WHY A CLASS AND NOT `register_map`. PYNQ builds `register_map` only from an IP that carries a register list in the
# handoff file, and that list is produced by the IP packager. `fwd_top` is a module reference, so the handoff carries
# its memory range and nothing else. The supported route is a driver class bound to the IP's type, which is what
# `bindto` does: every overlay that contains this IP type gets this class automatically.
#
# THE BASE ADDRESS COMES FROM THE HANDOFF FILE. `DefaultIP` receives it when the overlay parses `fwd.hwh`, and
# `self.mmio` is mapped there. No address is written in this file, so the driver cannot go stale.
from pynq import DefaultIP


class Fwd4(DefaultIP):
    """The register file of the FPG4 forward engine."""

    bindto = ["xilinx.com:module_ref:engine_top_bd:1.0"]

    # The register map, exactly as `axil_regs.sv` decodes it.
    ID        = 0x00
    CTRL      = 0x04
    STATUS    = 0x08
    D_KB      = 0x0C
    D_N       = 0x10
    D_M       = 0x14
    D_AC_BASE = 0x18
    D_WC_BASE = 0x1C
    D_P_EXP   = 0x20
    ST_ADDR   = 0x24
    ST_DATA   = 0x28
    FIRES     = 0x2C
    OUT_SEL   = 0x30
    OUT       = (0x34, 0x38, 0x3C, 0x40)
    # 0x44 and above are the read back words: phase, store words, strobes, stream bytes, completed writes, last address,
    # store word debug, the lane's first sum, and the counters. A bias word is four accumulators, loaded low half then
    # high half, two registers per lane, then the strobe.
    PHASE     = 0x44
    STORE_WORDS = 0x48
    STROBES   = 0x4C
    STREAM_BYTES = 0x50
    WRITES    = 0x54
    DBG_ADDR  = 0x5C
    DBG_LO    = 0x60
    BIAS_ADDR = 0x80
    BIAS_LO   = 0x84
    BIAS_HI   = 0x88
    BIAS_GO   = 0xA4

    CTRL_START = 0x1
    CTRL_CLEAR = 0x2

    # STATUS, one bit each. DONE is sticky until the next start or the next clear, ACC_WE_SEEN follows the accumulator
    # write enable and is one clock wide, so a reader usually sees it as zero.
    STATUS_BUSY = 0x1
    STATUS_DONE = 0x2
    STATUS_ACC_WE = 0x4

    # The accumulator write enable, as a count of its own: the sequencer's own fire count and the lane valid count,
    # packed one byte each, then the highest address written and how many writes happened.
    ACC_STATS = 0x74
    BUSY_CYCLES = 0xA8

    # THE RING DESCRIPTOR. One image is one window of blocks. `WIN_N` zero turns the ring off, which is how a store
    # load loads: the bridge then free runs from address zero.
    WIN_BASE = 0xAC
    WIN_BLK = 0xB0
    WIN_N = 0xB4
    WIN_STATE = 0xB8

    @property
    def identifier(self):
        return self.read(self.ID)

    @property
    def status(self):
        return self.read(self.STATUS)

    @property
    def busy(self):
        return bool(self.status & 0x1)

    @property
    def done(self):
        return bool(self.status & 0x2)

    @property
    def acc_we_seen(self):
        """True if the accumulator write enable was high on this exact read. It is one clock wide, so this is a
        sampling test and not a reliable count: use the counter at ACC_STATS for that."""
        return bool(self.status & 0x4)

    def acc_stats(self):
        """(highest address written, number of accumulator writes, number of lane valids) from one word."""
        v = self.read(self.ACC_STATS)
        return v >> 24, (v >> 16) & 0xFF, (v >> 8) & 0xFF

    def busy_cycles(self):
        return self.read(self.BUSY_CYCLES)

    def win_state(self):
        """(windows waiting, the window being filled, the blocks done in it) from one word."""
        v = self.read(self.WIN_STATE)
        return v & 0xF, (v >> 4) & 0x7, (v >> 16) & 0xFFFF

    def ring(self, base, blk, n):
        """The ring descriptor. Write this BEFORE the clear, so the bridge resets into ring mode at its own base."""
        self.write(self.WIN_BASE, base)
        self.write(self.WIN_BLK, blk)
        self.write(self.WIN_N, n)

    def clear(self):
        self.write(self.CTRL, self.CTRL_CLEAR)
        self.write(self.CTRL, 0x0)

    def start(self):
        self.write(self.CTRL, self.CTRL_START)
        self.write(self.CTRL, 0x0)

    def load_byte(self, word_addr, byte):
        """One byte into the store stream, in the order `dma_bridge` counts them."""
        self.write(self.ST_ADDR, word_addr)
        self.write(self.ST_DATA, byte & 0xFF)

    def output(self, index):
        return self.read(self.OUT[index])
