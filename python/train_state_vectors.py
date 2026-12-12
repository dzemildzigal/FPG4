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
import block_gemm as BG
import pathlib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fixp
import fixp_softmax as S
import fixp_train as F
import model3_board as M3
import mnist

BATCH = int(sys.argv[1]) if len(sys.argv) > 1 else 128
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "rtl", "tb", "vec_ts_%d.txt" % BATCH)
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
    # EVERY REDUCTION THE STEP MAKES, RECORDED. The gradient the optimizer reads out of a record and the gradient the
    # reduction produces are the same numbers only if one run produced both, so this file writes both: the state, and
    # layer one's dW in the walk's own format. Two fixtures from two draws would agree in shape and disagree in digits.
    calls = []
    _real_gemm = BG.block_gemm

    def _rec_gemm(a_codes, sa, w_codes, sw, p_exp, fmt="UE6M2", trace=False):
        out = _real_gemm(a_codes, sa, w_codes, sw, p_exp, fmt, trace)
        calls.append(dict(a=np.array(a_codes), sa=np.array(sa), w=np.array(w_codes),
                          sw=np.array(sw), p=int(p_exp), acc=np.array(out[0])))
        return out

    BG.block_gemm = _rec_gemm
    F.block_gemm.block_gemm = _rec_gemm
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
        BG.block_gemm = _real_gemm
        F.block_gemm.block_gemm = _real_gemm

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

    # ---- layer one's dW, in the walk's format, from THIS run
    g_want = np.asarray(rec["m_ema"][2][0][2], dtype=np.int64)      # layer 1 weight is index 2 (2*layer + 0)
    Mw, Nw = g_want.shape
    # A GROUP IS A CONTIGUOUS RUN, NOT A SHARED SHAPE. Two tensors of the same shape at the same point are two groups, and
    # a dictionary keyed by shape merges them: 64 columns became 128 and nothing matched. The run is what the reference
    # made, in the order it made it.
    pick, stitched = None, None
    for i0 in range(len(calls)):
        acc, run = calls[i0]["acc"], [calls[i0]]
        j = i0
        while acc.shape[1] < Nw and j + 1 < len(calls):
            if calls[j + 1]["acc"].shape[0] != Mw or calls[j + 1]["acc"].shape[1] != calls[i0]["acc"].shape[1]:
                break                      # a run is one tensor's column groups and nothing else
            j += 1
            run.append(calls[j])
            acc = np.concatenate([c["acc"] for c in run], axis=1)
        if acc.shape[1] != Nw or run[0]["a"].shape[0] != Mw:
            continue
        if np.array_equal(acc[:, :Nw], g_want):
            pick, stitched = run, acc
            break
    if pick is None:
        found = False
        for i0 in range(len(calls)):
            if calls[i0]["acc"].shape == (Mw, Nw):
                acc = calls[i0]["acc"]
                for sh in range(0, 8):
                    if np.array_equal(np.asarray(acc, dtype=np.int64) >> sh, g_want):
                        print("GRAD_JOIN the record holds the reduction shifted down by %d" % sh)
                        found = True
                if not found:
                    print("GRAD_JOIN mismatch: %s against %s" % (acc[0, :4].tolist(), g_want[0, :4].tolist()))
                    found = True
        raise SystemExit("no contiguous run of reductions reproduces the gradient the optimizer saw")
    Kw, nbw, pw = pick[0]["a"].shape[1], pick[0]["sa"].shape[1], pick[0]["p"]
    aw = np.concatenate([c["a"] for c in pick], axis=1)
    saw = np.concatenate([c["sa"] for c in pick], axis=1)
    ww, sww = pick[0]["w"], pick[0]["sw"]
    gl = ["%d %d %d %d %d" % (Mw, Kw, Nw, nbw, pw)]
    for m in range(Mw): gl.append(" ".join(str(int(v)) for v in aw[m]))
    for m in range(Mw): gl.append(" ".join(str(int(v)) for v in saw[m]))
    for k in range(Kw): gl.append(" ".join(str(int(v)) for v in ww[k]))
    for b in range(nbw): gl.append(" ".join(str(int(v)) for v in sww[b]))
    for m in range(Mw): gl.append(" ".join(str(int(v)) for v in stitched[m]))
    nblkw = Mw // 16
    rw = np.zeros((nblkw * Nw, 16), dtype=np.int64)
    for b in range(nblkw):
        for n in range(Nw):
            rw[b * Nw + n] = stitched[b * 16:(b + 1) * 16, n]
    for r in range(rw.shape[0]): gl.append(" ".join(str(int(v)) for v in rw[r]))
    pathlib.Path(OUT.replace("vec_ts_%d.txt" % BATCH, "vec_gw1_%d.txt" % BATCH)).write_text("\n".join(gl) + "\n")
    print('GRAD_JOIN layer one dW, %d records, equals the gradient the optimizer saw' % rw.shape[0])
    print("TRAIN_STATE_VECTORS batch %d: %d records, %d lines, wrote %s" % (BATCH, total, len(lines), OUT))
    return 0


if __name__ == "__main__":
    sys.exit(main())
