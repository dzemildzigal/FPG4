# job123.py
#
# Jobs one, two and three in one run.
#
# Job one asks whether the store holds what was sent. Every block is read back from the tile memory through 0x5C, 0x60,
# 0x64 and 0x68 and compared against the bytes of the vector file, packed the way `tile_mem` packs its word.
#
# Job two asks whether the lanes reduce correctly. The raw accumulator of one lane per output word is read back through
# 0x6C and 0x70, before the bias and before `out_path`, and compared against the value the output register reports.
#
# Job three is the fork: a wrong store word points at the packing in `dma_bridge`, a right store word with a small or
# wrong accumulator points at the lane or the sequencer.
import time
import numpy as np
import fwd4
from pynq import Overlay, allocate

AW = 10
BLOCK = 16


def read_case(path):
    rows = [list(map(int, l.split())) for l in open(path) if l.strip()]
    head, elems = rows[0], rows[1:]
    return dict(m=head[0], k=head[1], n=head[2], kb=head[3], ac_base=head[4], wc_base=head[5], p=head[6]), elems


def read_store(path):
    blocks = []
    for line in open(path):
        v = list(map(int, line.split()))
        if len(v) < 18:
            continue
        blocks.append((v[1], v[2:18]))       # scale, then the sixteen payload codes
    return blocks


def expected_word(scale, payloads):
    w = scale & 0xFF
    for i, p in enumerate(payloads):
        w |= (p & 0xF) << (8 + 4 * i)
    return w


case, elems = read_case("vec/vec_fwd.txt")
blocks = read_store("vec/vec_fwd_store.txt")
print("CASE m %d k %d n %d blocks %d elements %d" % (case["m"], case["k"], case["n"], len(blocks), len(elems)))

ol = Overlay("fwd.bit", download=True)
ip = ol.fwdtop
ip.write(ip.CTRL, ip.CTRL_CLEAR)
ip.write(ip.CTRL, 0)

store = bytearray()
for scale, payloads in blocks:
    store += bytes(payloads)
    store.append(scale)
buf = allocate(shape=(len(store),), dtype=np.uint8)
buf[:] = np.frombuffer(bytes(store), dtype=np.uint8)
buf.flush()
ol.dma.sendchannel.transfer(buf)
ol.dma.sendchannel.wait()

print("\n=== JOB ONE, the store word read back ===")
bad = 0
for blk, (scale, payloads) in enumerate(blocks):
    ip.write(0x5C, blk)
    lo, mid, hi = ip.read(0x60), ip.read(0x64), ip.read(0x68)
    got = (lo & 0xFFFFFFFF) | ((mid & 0xFFFFFFFF) << 32) | ((hi & 0xFF) << 64)
    want = expected_word(scale, payloads)
    if got != want:
        bad += 1
        if bad <= 4:
            print("BLOCK %2d MISMATCH got %018x want %018x" % (blk, got, want))
print("STORE_WORDS_BAD %d of %d" % (bad, len(blocks)))
w78 = ip.read(0x78)
ff = ip.read(0x7C)
print("FIRST_FIRE sc_a %d sc_w %d ia %d iw %d  (model says 65 48 6 12)"
      % ((ff >> 24) & 0xFF, (ff >> 16) & 0xFF, (ff >> 4) & 0xF, ff & 0xF))

print("\n=== JOB TWO, the raw accumulator against the way out ===")
ip.write(ip.D_KB, case["kb"]); ip.write(ip.D_N, case["n"]); ip.write(ip.D_M, case["m"])
ip.write(ip.D_AC_BASE, case["ac_base"]); ip.write(ip.D_WC_BASE, case["wc_base"])
ip.write(ip.D_P_EXP, case["p"])
ip.write(ip.CTRL, ip.CTRL_START); ip.write(ip.CTRL, 0)
t0 = time.time()
while not ip.done:
    if time.time() - t0 > 10:
        print("TIMEOUT waiting for done")
        break
print("STATUS 0x%08x  FIRES32 %d" % (ip.status, ip.read(0x74)))
print("FIRES32 %d  FIRST_FIRE_AFTER_RUN 0x%08x" % (ip.read(0x74), ip.read(0x7C)))

for word in range(6):
    ip.write(ip.OUT_SEL, word)
    time.sleep(0.002)
    outs = [ip.read(ip.OUT[k]) for k in range(4)]
    lo, hi = ip.read(0x6C), ip.read(0x70)
    raw = (lo & 0xFFFFFFFF) | ((hi & 0xFFFF) << 32)
    if raw & (1 << 47):
        raw -= 1 << 48
    lane = word & 3
    idx = 4 * word + lane
    want = elems[idx][2] if idx < len(elems) else 0
    print("WORD %d raw %12d out %s  | element %d raw against out-path %d want %d"
          % (word, raw, outs, idx, outs[lane], want))
