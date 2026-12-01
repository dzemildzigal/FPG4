# bench_images.py
#
# MEASURED IMAGES PER SECOND, not arithmetic.
#
# One image through the first layer of the narrow model at its real shape, 784 inputs and 16 outputs, 833 blocks of the
# engine's 1024. Three numbers come out and they answer three different questions.
#
#   A  is the answer right?           sixteen outputs of the first image against the Python model
#   B  what does an image cost end to end, with its activations moving by DMA?
#   C  what does the engine itself cost?  the engine's own busy-cycle counter, before and after each run
import time
import numpy as np
import fwd4                      # registers the bindto driver class, without it the overlay hands back a DefaultIP
from pynq import Overlay, allocate

STORE = "bench_store.txt"
ACT = "bench_act.bin"
WANT = "bench_want.txt"
KB, N, P_EXP = 49, 16, 40
IMAGES = 128
ACT_BYTES = KB * 17

blocks = []
for line in open(STORE):
    v = [int(x) for x in line.split()]
    if len(v) >= 18:
        blocks.append((v[1], v[2:18]))
store = bytearray()
for scale, payloads in blocks:
    store += bytes(payloads)
    store.append(scale)
acts = open(ACT, "rb").read()
wants = [[int(x) for x in l.split()] for l in open(WANT) if l.strip()]

print("STORE_BLOCKS %d  STORE_BYTES %d  IMAGES %d  ACT_BYTES %d" % (len(blocks), len(store), len(acts) // ACT_BYTES, ACT_BYTES))

ol = Overlay("fwd.bit", download=True)
ip = ol.fwdtop
ip.clear()

# the whole store, weights and the first image's activations, in one transfer
buf = allocate(shape=(len(store),), dtype=np.uint8)
buf[:] = np.frombuffer(bytes(store), dtype=np.uint8)
buf.flush()
ol.dma.sendchannel.transfer(buf)
ol.dma.sendchannel.wait()
print("LOADED words %d  bytes %d" % (ip.read(0x48), ip.read(0x50)))

ip.write(ip.D_KB, KB); ip.write(ip.D_N, N); ip.write(ip.D_M, 1)
ip.write(ip.D_AC_BASE, 0); ip.write(ip.D_WC_BASE, KB); ip.write(ip.D_P_EXP, P_EXP)


def run_one():
    ip.start()
    t0 = time.time()
    while not ip.done:
        if time.time() - t0 > 2.0:
            raise RuntimeError("no done")
    return ip.read(0x74)


def read_out():
    out = []
    for w in range((N + 3) // 4):
        ip.write(ip.OUT_SEL, w)
        for k in range(4):
            v = ip.read(ip.OUT[k])
            out.append(v - (1 << 32) if v & 0x80000000 else v)
    return out[:N]


# ---------------------------------------------------------------- A: is it right
run_one()
got = read_out()
ok = sum(1 for a, b in zip(got, wants[0]) if a == b)
print("\nA CORRECTNESS %d of %d  got %s" % (ok, N, got))
print("                     want %s" % (wants[0],))

# ---------------------------------------------------------------- A2: the point reaches the lanes
# The descriptor point is a register now. Running the same image at a point one lower must land on the model's answer
# at that point, which is a different set of sixteen numbers. If the point sat in a generic, the two runs would be
# identical and this would fail.
want39 = [int(x) for x in open("bench_want39.txt").read().split()]
ip.write(ip.D_P_EXP, P_EXP - 1)
run_one()
got39 = read_out()
ok39 = sum(1 for a, b in zip(got39, want39) if a == b)
print("\nA2 POINT %d of %d at point %d  got %s" % (ok39, N, P_EXP - 1, got39))
print("                     want %s" % (want39,))
ip.write(ip.D_P_EXP, P_EXP)
run_one()
again = read_out()
print("   back at point %d the answer returns to %s" % (P_EXP, "the first set" if again == wants[0] else again))

# ---------------------------------------------------------------- B IS WITHDRAWN
# This ran 128 DMA transfers of 833 bytes each and called the result "activations by DMA". IT DID NOT TEST THE
# ACTIVATIONS. The packer wrote each image at ever increasing tile addresses, past the end of the store, and the engine
# always read blocks 0 to 48, so all 128 runs computed the SAME image. The number was DMA traffic plus 128 identical
# runs. The measurement that does test the stream is `dma_stream_fast.py`, one transfer for all 128 images, every image
# checked against its own model answer. Kept here only so the record shows what was wrong.
# ---------------------------------------------------------------- C: the engine alone
cyc_before = ip.read(0xA8)
t0 = time.time()
for i in range(IMAGES):
    run_one()
elapsed_c = time.time() - t0
cycles_c = ip.read(0xA8) - cyc_before

print("\nB 128 images with their activations by DMA")
print("   wall %.3f s  ->  %.1f images/s   %.1f us per image" % (elapsed_b, IMAGES / elapsed_b, elapsed_b / IMAGES * 1e6))
print("   engine %.0f clocks per image, at 100 MHz that is %.1f us and %.1f images/s" % (cycles_b / IMAGES, cycles_b / IMAGES / 100.0, IMAGES * 1e8 / cycles_b))
print("\nC 128 runs, activations unchanged, so the DMA and the descriptor are out of the timing")
print("   wall %.3f s  ->  %.1f images/s   %.1f us per image" % (elapsed_c, IMAGES / elapsed_c, elapsed_c / IMAGES * 1e6))
print("   engine %.0f clocks per image, at 100 MHz that is %.1f us and %.1f images/s" % (cycles_c / IMAGES, cycles_c / IMAGES / 100.0, IMAGES * 1e8 / cycles_c))
