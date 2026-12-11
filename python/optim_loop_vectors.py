"""Vectors for `tb_optim_loop`: one block's whole optimizer pass, recorded from the SHIPPED training step.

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

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "rtl", "tb", "vec_optim_loop.txt")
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
    M3.IMAGES = 128
    wc, ws, bb, pp = M3.load_store()
    X, y = mnist.get_x_y_test(mnist.DATA)
    X = np.asarray(X)[:128]
    y = np.asarray(y)[:128].astype(np.int64)
    p_in = F.input_point()
    store = [dict(wc=wc[i], ws=ws[i], b=bb[i], pb=pp[i]) for i in range(len(wc))]
    cfg = F.rung_settings("L7d")
    cfg["draw"] = 0
    print("configuration: m_bits %d, r6 %d, eco %d, draw %d" % (cfg["m_bits"], cfg["r6"], cfg["eco"], cfg["draw"]))
    opt = [F.new_state(*np.asarray(lay["wc"]).shape) for lay in store]
    opt += [F.new_state(F.bias_column(lay["b"]).shape[0], 1) for lay in store]
    clock = F.AdamClock()
    rngs = {"back": np.random.default_rng([7, 1]), "store": np.random.default_rng([7, 9])}
    for nm in FUNCS:
        setattr(F, nm, hooks[nm])
    try:
        for s in range(NSTEP):
            REC[0] = (s == NSTEP - 1)
            rec.clear()
            F.train_step(store, opt, X[:128], y[:128], p_in, clock, rngs, cfg)
    finally:
        for nm in FUNCS:
            setattr(F, nm, reals[nm])

    for nm in FUNCS:
        if nm not in rec:
            raise SystemExit("%s was never called: fixp_train changed shape" % nm)

    # even call indices are the weight tensors, odd ones the bias columns
    rows = []
    for kind, off in (("weight", 0), ("bias", 1)):
        for k in (0, 2, 4):
            idx = k + off
            j = k // 2
            m_a, _, m_out = rec["m_ema"][idx]
            v_a, _, v_out = rec["v_ema"][idx]
            a_a, _, a_out = rec["adam_delta"][idx]
            s_a, _, s_out = rec["step_at"][idx]
            b_a, _, b_out = rec["bfp_round"][idx]
            mm_i, me_i, g_i, eg = m_a[0], m_a[1], m_a[2], m_a[3]
            vm_i, ve_i = v_a[0], v_a[1]
            P, ct = int(a_a[5]), int(a_a[4])
            R, C = np.asarray(mm_i).shape
            nb = R // 16
            if kind == "weight":
                p_a, _, p_out = rec["store_project"][j]
                i_a, _, i_out = rec["inject"][j]
                r_a, _, r_out = rec["v_store_r6"][j]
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
            for b in (0, nb - 1):
                for col in (0, C - 1):
                    rows.append(dict(
                        kind=kind, P=P, eg=int(eg), ct=ct, at=at,
                        me=int(np.asarray(me_i)[b, col]),
                        mm=np.asarray(mm_i)[b*16:(b+1)*16, col],
                        vm=np.asarray(vm_i)[b*16:(b+1)*16, col],
                        ve=np.asarray(ve_i)[b*16:(b+1)*16, col],
                        g=np.asarray(g_i)[b*16:(b+1)*16, col],
                        wc=wc_i[b*16:(b+1)*16, col], ws=int(ws_i[b, col]),
                        mm_o=mmf[b*16:(b+1)*16, col], me_o=int(mef[b, col]),
                        vm_o=vmst[b*16:(b+1)*16, col], ve_o=vest[b*16:(b+1)*16, col],
                        wc_o=nwc[b*16:(b+1)*16, col], ws_o=int(nws[b, col]),
                        dw=np.asarray(s_out)[b*16:(b+1)*16, col],
                        err=err_o[b*16:(b+1)*16, col]))

    lines = ["%d" % len(rows)]
    for k, c in enumerate(rows):
        w = 1 if c["kind"] == "bias" else 0
        print("row %2d %s P %d eg %d ct %d at %d me %d -> %d, ws %d -> %d, dw %d bits"
              % (k, c["kind"], c["P"], c["eg"], c["ct"], c["at"], c["me"], c["me_o"], c["ws"], c["ws_o"],
                 int(F.bit_length(c["dw"]).max())))
        lines.append("%d %d %d %d %d %d" % (w, c["P"], c["eg"], c["ct"], c["at"], c["me"]))
        lines.append("%d" % c["ws"])
        lines.append(hx(c["mm"]))
        lines.append(hx(c["vm"]))
        lines.append(hx(c["ve"]))
        lines.append(hx(c["g"]))
        lines.append(hx(c["wc"]))
        lines.append("%d" % c["me_o"])
        lines.append("%d" % c["ws_o"])
        lines.append(hx(c["mm_o"]))
        lines.append(hx(c["vm_o"]))
        lines.append(hx(c["ve_o"]))
        lines.append(hx(c["wc_o"]))
        lines.append(hx(c["dw"]))
        lines.append(hx(c["err"]))
    open(OUT, "w").write("\n".join(lines) + "\n")
    print("OPTIM_LOOP_VECTORS %d rows, wrote %s" % (len(rows), OUT))
    return 0


if __name__ == "__main__":
    sys.exit(main())
