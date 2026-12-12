"""Vectors for `tb_train_state`: one block's whole optimizer pass, recorded from the SHIPPED training step.

The loop is eight blocks in a row. Nothing here re-derives any of them: every function is WRAPPED, the tensors are
sliced per block of sixteen along K, and each row carries the sixteen elements of one block plus its block exponents and
every answer. A row is one call of `optim_loop`.

TWO SECTIONS. The weight tensors run the full chain — moments, Adam, step, the store re-gridded, the error injected, the
two stored forms. The bias columns run the same chain WITH NO STORE AND NO INJECTION, because `train_step` moves a bias
with Adam on a register at accumulator width and never touches FP4. The bench drives `BIAS=0` for the first and
`BIAS=1` for the second.

The call order inside one layer of `train_step` is m_ema, v_ema, adam_delta, step_at, store_project, inject, bfp_round,
v_store_r6 for the weight, then the same minus the store for the bias. So the six calls of the moment blocks alternate
weight, bias, weight, bias, weight, bias.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fixp
import fixp_softmax as S
import fixp_train as F
import model3_board as M3
import mnist

BATCH = int(sys.argv[1]) if len(sys.argv) > 1 else 128
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "rtl", "tb", "vec_train_state_%d.txt" % BATCH)
NSTEP = 2
REC = [False]
rec = {}

FUNCS = ("m_ema", "v_ema", "adam_delta", "step_at", "store_project", "inject", "bfp_round", "v_store_r6")


def hx(a):
    return " ".join("0x%016x" % (int(v) & ((1 << 64) - 1)) for v in np.asarray(a).reshape(-1))


def wrap(name):
    real = getattr(F, name)

    def hooked(*a, **kw):
        out = real(*a, **kw)
        if REC[0]:
            rec.setdefault(name, []).append((a, kw, out))
        return out

    return real, hooked


def main():
    reals, hooks = {}, {}
    for nm in FUNCS:
        reals[nm], hooks[nm] = wrap(nm)
    M3.IMAGES = BATCH   # THE BATCH SIZE. The optimizer's record count does not depend on it; the gradient does.
    wc, ws, bb, pp = M3.load_store()
    X, y = mnist.get_x_y_test(mnist.DATA)
    X = np.asarray(X)[:BATCH]
    y = np.asarray(y)[:BATCH].astype(np.int64)
    p_in = F.input_point()
    store = [dict(wc=wc[i], ws=ws[i], b=bb[i], pb=pp[i]) for i in range(len(wc))]
    cfg = F.rung_settings("L7d")
    cfg["draw"] = 0
    opt = [F.new_state(*np.asarray(lay["wc"]).shape) for lay in store]
    opt += [F.new_state(F.bias_column(lay["b"]).shape[0], 1) for lay in store]
    clock = F.AdamClock()
    rngs = {"back": np.random.default_rng([7, 1]), "store": np.random.default_rng([7, 9])}
    for nm in FUNCS:
        setattr(F, nm, hooks[nm])
    try:
        for s in range(NSTEP):
            REC[0] = True
            rec.clear()
            F.train_step(store, opt, X, y, p_in, clock, rngs, cfg)
    finally:
        for nm in FUNCS:
            setattr(F, nm, reals[nm])

    lines = []
    total = 0
    for layer in range(3):
        for kind, off in (("weight", 0), ("bias", 1)):
            idx = 2 * layer + off
            m_a, _, m_out = rec["m_ema"][idx]
            v_a, _, v_out = rec["v_ema"][idx]
            a_a, _, a_out = rec["adam_delta"][idx]
            s_a, _, s_out = rec["step_at"][idx]
            b_a, _, b_out = rec["bfp_round"][idx]
            mm_i, me_i, g_i, eg = m_a[0], m_a[1], m_a[2], m_a[3]
            vm_i, ve_i = v_a[0], v_a[1]
            P, ct = int(a_a[5]), int(a_a[4])
            R, C = np.asarray(mm_i).shape
            nb = R // F.BLOCK
            if kind == "weight":
                p_a, _, p_out = rec["store_project"][layer]
                i_a, _, i_out = rec["inject"][layer]
                r_a, _, r_out = rec["v_store_r6"][layer]
                wc_i, ws_i = np.asarray(p_a[0]), np.asarray(p_a[1])
                nwc, nws, err_o = np.asarray(p_out[0]), np.asarray(p_out[1]), np.asarray(p_out[2])
                vmst, vest = np.asarray(r_out[0]), np.asarray(r_out[1])
                at = int(i_a[6])
            else:
                wc_i = np.zeros(np.asarray(mm_i).shape, dtype=np.int64)
                ws_i = np.zeros((nb, C), dtype=np.int64)
                nwc, nws = wc_i.copy(), ws_i.copy()
                err_o = np.zeros(np.asarray(mm_i).shape, dtype=np.int64)
                vmst, vest = np.asarray(v_out[0]), np.asarray(v_out[1])
                at = 0
            mmf, mef = np.asarray(b_out[0]), np.asarray(b_out[1])
            lines.append("%d %d %d %d %d %d" % (1 if kind == "bias" else 0, nb * C, P, int(eg) + 68, ct, at))
            for k in range(nb * C):
                b, col = divmod(k, C)
                sl = slice(b * 16, (b + 1) * 16)
                lines.append("%d %d" % (int(ws_i[b, col]), int(nws[b, col])))
                for arr in (mm_i, vm_i, ve_i, g_i, wc_i):
                    lines.append(hx(np.asarray(arr)[sl, col]))
                lines.append("%d %d" % (int(np.asarray(me_i)[b, col]), int(mef[b, col])))
                for arr in (mmf, vmst, vest, nwc):
                    lines.append(hx(np.asarray(arr)[sl, col]))
                lines.append(hx(np.asarray(s_out)[sl, col]))
                lines.append(hx(err_o[sl, col]))
            total += nb * C
            print("layer %d %-6s %3d x %3d ->%5d records, P %d" % (layer, kind, R, C, nb * C, P))
    open(OUT, "w").write("\n".join(lines) + "\n")
    print("TRAIN_STATE_VECTORS batch %d: %d records, %d lines, wrote %s" % (BATCH, total, len(lines), OUT))
    return 0


if __name__ == "__main__":
    sys.exit(main())
