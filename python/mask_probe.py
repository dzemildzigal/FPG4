"""How many values have z > 0 and encode to a zero payload? That count decides the rectifier's mask (docs/rtl-plan.md 5.130)."""
import os, sys
import numpy as np
sys.path.insert(0, "/home/dzemo/Desktop/PROJECTS/FPG4/python")
import fixp_train as F, mnist, model3_board as M3

M3.IMAGES = 128
wc, ws, bb, pp = M3.load_store()
X, y = mnist.get_x_y_test(mnist.DATA)
X = np.asarray(X)[:128]
store = [dict(wc=wc[i], ws=ws[i], b=bb[i], pb=pp[i]) for i in range(len(wc))]
caches = F.forward_fp4(F.input_int(X), F.input_point(), store, rot=True)
tot = 0; bad = 0
for i in (1, 2):                              # only these layers have a dA, so only these need a mask
    # THE MASK IS THE PREVIOUS LAYER'S PRE-ACTIVATION, and the encoded activation is THIS layer's input, so their shapes
    # line up: z of layer i-1 is 128 by (the rows of layer i's input).
    c = caches[i]
    z = np.asarray(caches[i - 1]["z"], dtype=np.int64)
    # the encoded activation the fabric stores, decoded, is what the sign bit belongs to
    P = F.decode_point(c["asc"])
    dec = F.decode(c["ac"], np.repeat(c["asc"], F.BLOCK, axis=1), P)
    pos = z > 0
    zero_enc = dec == 0
    tot += int(pos.sum())
    bad += int((pos & zero_enc).sum())
    print("layer %d: %d positive pre-activations, %d of them encode to zero" % (i, int(pos.sum()), int((pos & zero_enc).sum())))
print("TOTAL positive %d, positive-but-zero-encoded %d" % (tot, bad))
