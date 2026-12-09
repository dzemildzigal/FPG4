import numpy as np, fixp, fixp_train as F, block_gemm, model3_board as M3
M3.IMAGES = 512
FMT = F.FMT; M, bias, off = fixp.fields(FMT)
W = np.load("../out/weights_mnist_seed42_w64.npy.npz", allow_pickle=True)
Wf = [W["W1"].astype(np.float64), W["W2"].astype(np.float64), W["W3"].astype(np.float64)]
bf = [W["b1"].astype(np.float64), W["b2"].astype(np.float64), W["b3"].astype(np.float64)]
X, _ = M3.mnist.get_x_y_test(M3.mnist.DATA); X = np.asarray(X)[:512]
wc, ws, bb, pp = M3.load_store()
fl = X.astype(np.float64)
a_int = F.input_int(X); p_prev = F.input_point(FMT)
for i in range(3):
    p = pp[i]
    ai = a_int if p == p_prev else F.requant(a_int, p_prev, p)
    ac, asc, _ = F.encode_blocks(ai, p, "nearest", FMT)
    acc, o, n = block_gemm.block_gemm(ac, asc, wc[i], ws[i], p, FMT)
    z = acc + bb[i][None, :]
    fl = fl @ Wf[i] + bf[i]
    if i < 2:
        fl = np.maximum(fl, 0)
    real = z.astype(np.float64) * np.pow(2.0, p - off)
    k = min(real.shape[1], fl.shape[1])
    real, flk = real[:, :k], fl[:, :k]
    m = np.abs(flk) > 0.5
    r = np.log2(np.abs(real[m])) - np.log2(np.abs(flk[m]))
    print("layer %d at point %2d: log2(integer/float) median %+7.3f, std %5.3f, saturated %d, elements %d"
          % (i, p, np.median(r), r.std(), int(o.sum()), r.size))
    a_int = np.maximum(z, 0); p_prev = p
