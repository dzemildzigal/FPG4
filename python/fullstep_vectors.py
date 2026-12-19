"""Generate the 16-image, 16-class full-step board fixture.

The fixture uses the training-window gradient path with the last layer's Z window supplied by the 16-class
softmax block. The Python reference computes:
  * softmax_ce_int on the 16 logit rows,
  * dW = A^T dZ through the same encode_tiles/block_gemm calls tr_run's 24 golden words were produced from,
  * the optimizer state update for every weight record and the two bias records.
It writes rtl/tb/fullstep_vectors.txt: logits, softmax golden, initial records and final expected records.
"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fixp_train as F
import fixp_softmax as S
import block_gemm as BG

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "rtl", "tb", "fullstep_vectors.txt")
N = 16
NL = 2
P_OPT = 32
PG_OPT = 47
EG_OPT = PG_OPT - 68
CT_OPT = 259737298
AT_OPT = -493233268

def s48(x):
    x &= (1 << 48) - 1
    return x - (1 << 48) if x >> 47 else x

def s64(x):
    x &= (1 << 64) - 1
    return x - (1 << 64) if x >> 63 else x

def pattern(n, pat=5):
    v = (((n * 37 + 11) % 23) - 11) * (1 << 34) + pat
    v &= (1 << 40) - 1
    return v - (1 << 40) if v >> 39 else v

def pattern_fill(pf):
    M = np.zeros((N, N), dtype=np.int64)
    for i in range(N):
        for p in range(N):
            M[i, p] = pattern(pf * 256 + i * 16 + p)
    return M

def pack_record(is_bias, mm, vm, ve, wc, g, me, ws):
    nw = 38 if is_bias else 32
    mw = 40 if is_bias else 16
    off_me, off_vm, off_ve, off_wc, off_ws, off_g = (
        (640, 704, 1344, 1536, 1600, 1664) if is_bias else (256, 320, 960, 1152, 1216, 1280))
    r = 0
    for i in range(N):
        r |= (int(mm[i]) & ((1 << mw) - 1)) << (i * mw)
        r |= (int(vm[i]) & ((1 << 40) - 1)) << (off_vm + i * 40)
        r |= (int(ve[i]) & ((1 << 11) - 1)) << (off_ve + i * 11)
        r |= (int(wc[i]) & 0xF) << (off_wc + i * 4)
        r |= (int(g[i]) & ((1 << 48) - 1)) << (off_g + i * 48)
    r |= (int(me) & 0x7FF) << off_me
    r |= (int(ws) & 0xFF) << off_ws
    return [(r >> (64 * k)) & ((1 << 64) - 1) for k in range(nw)]

def unpack_grad(words, is_bias):
    off_g = 1664 if is_bias else 1280
    nw = 38 if is_bias else 32
    r = 0
    for k, v in enumerate(words):
        r |= (v & ((1 << 64) - 1)) << (64 * k)
    g = []
    for i in range(N):
        v = (r >> (off_g + i * 48)) & ((1 << 48) - 1)
        g.append(s48(v))
    return g

def initial_record(layer, k, is_bias):
    if not is_bias:
        mm = [((i * 37 + k * 13 + layer * 29) % 2001) - 1000 for i in range(N)]
        me = -10 - ((k + layer) % 8)
        vm = [(1 << 39) + ((i * 7919 + k * 104729 + layer * 15485863) % (1 << 39)) for i in range(N)]
        ve = [-10 - ((i * 3 + k + layer) % 20) for i in range(N)]
        wc = [(i * 5 + k * 3 + layer * 7) & 0xF for i in range(N)]
        ws = 111 + ((k + layer * 3) % 8)
        g = [0] * N
    else:
        mm = [((i * 12345 + layer * 54321) % 2000001) - 1000000 for i in range(N)]
        me = -15 - layer
        vm = [(1 << 39) + ((i * 99991 + layer * 77777) % (1 << 39)) for i in range(N)]
        ve = [-12 - ((i + layer) % 15) for i in range(N)]
        wc = [0] * N
        ws = 111
        g = [(((i * 17 + layer * 9) % 23) - 11) * (1 << 20) for i in range(N)]
    return dict(mm=mm, me=me, vm=vm, ve=ve, wc=wc, ws=ws, g=g)

def opt_weight(rec):
    mm = np.array(rec["mm"], dtype=np.int64).reshape(N, 1)
    vm = np.array(rec["vm"], dtype=np.int64).reshape(N, 1)
    ve = np.array(rec["ve"], dtype=np.int64).reshape(N, 1)
    g = np.array(rec["g"], dtype=np.int64).reshape(N, 1)
    wc = np.array(rec["wc"], dtype=np.int64).reshape(N, 1)
    S, ec = F.m_ema(mm, np.array([[rec["me"]]]), g, EG_OPT)
    vm2, ve2 = F.v_ema(vm, ve, g, EG_OPT)
    Sd, ed, hot = F.adam_delta(S, ec, vm2, ve2, CT_OPT, P_OPT)
    dw = F.step_at((Sd, ed), P_OPT)
    nwc, nws, err = F.store_project(wc, np.array([[rec["ws"]]]), dw, P_OPT, None)
    S2, ec2, nclip = F.inject(S, ec, vm2, ve2, err, P_OPT, AT_OPT, nws)
    mmo, meo = F.bfp_round(S2, ec2, 16)
    vmo, veo = F.v_store_r6(vm2, ve2)
    out = dict(rec)
    out.update(mm=[int(v) for v in mmo[:, 0]], me=int(meo[0, 0]), vm=[int(v) for v in vmo[:, 0]],
               ve=[int(v) for v in veo[:, 0]], wc=[int(v) for v in nwc[:, 0]], ws=int(nws[0, 0]))
    return out, dict(hot=int(hot), nclip=int(nclip))

def opt_bias(rec):
    mm = np.array(rec["mm"], dtype=np.int64).reshape(N, 1)
    vm = np.array(rec["vm"], dtype=np.int64).reshape(N, 1)
    ve = np.array(rec["ve"], dtype=np.int64).reshape(N, 1)
    g = np.array(rec["g"], dtype=np.int64).reshape(N, 1)
    Sb, ecb = F.m_ema(mm, np.array([[rec["me"]]]), g, EG_OPT)
    vmb, veb = F.v_ema(vm, ve, g, EG_OPT)
    Sdb, edb, hot = F.adam_delta(Sb, ecb, vmb, veb, CT_OPT, P_OPT)
    db = F.step_at((Sdb, edb), P_OPT)
    mmo, meo = F.bfp_round(Sb, ecb, 40)
    out = dict(rec)
    out.update(mm=[int(v) for v in mmo[:, 0]], me=int(meo[0, 0]), vm=[int(v) for v in vmb[:, 0]],
               ve=[int(v) for v in veb[:, 0]])
    return out, dict(hot=int(hot), db=[int(v) for v in db[:, 0]])

def main():
    rng = np.random.default_rng(11)
    logits = []
    for i in range(N):
        logits.append([int(v) for v in rng.integers(-120000, 120000, N)])
    targets = [(i * 5 + 3) % N for i in range(N)]
    p_rows, dz_rows, losses, deads, tinies = [], [], [], [], []
    for z, t in zip(logits, targets):
        zq = np.asarray(F.shift_rn(np.asarray(z, dtype=np.int64), 0), dtype=np.int64)
        p, dz, loss, st = S.softmax_ce_int(zq[None, :], np.asarray([t]), frac=16)
        p_rows.append([int(v) for v in p[0]])
        dz_rows.append([int(v) for v in dz[0]])
        losses.append(int(loss)); deads.append(int(st["dead"])); tinies.append(int(st["tiny_true"]))
    dz_mat = np.array(dz_rows, dtype=np.int64)

    # fills: layer1 A(pattern0), Z(dz), W(pattern1), Z2(dz); layer0 A(pattern2), Z(pattern3), W(pattern4), Z2(pattern5)
    fills = {
        1: (pattern_fill(0), dz_mat, pattern_fill(1), dz_mat),
        0: (pattern_fill(2), pattern_fill(3), pattern_fill(4), pattern_fill(5)),
    }
    # gradient records from the validated encode_tiles/block_gemm form
    weights_in, weights_out, biases_in, biases_out = {}, {}, {}, {}
    all_stats = {}
    for layer in range(NL):
        A, Z, W, Z2 = fills[layer]
        A = np.pad(A, ((0, 0), (0, 0)))
        ac, atc = F.encode_tiles(A, 40, None, "up")
        zc, ztc = F.encode_tiles(Z, 38, None, "up")
        sa = np.repeat(atc.T, 16, axis=0)
        sw = np.repeat(ztc, 16, axis=1)
        dw, ovf, _ = BG.block_gemm(np.ascontiguousarray(ac.T), sa, zc, sw, 30)
        for k in range(N):
            rec = initial_record(layer, k, False)
            rec["g"] = [int(v) for v in dw[k, :]]
            out, st = opt_weight(rec)
            weights_in[(layer, k)] = rec
            weights_out[(layer, k)] = out
            all_stats[(layer, k)] = st
        brec = initial_record(layer, 0, True)
        bout, bst = opt_bias(brec)
        biases_in[layer] = brec
        biases_out[layer] = bout
        all_stats[(layer, "b")] = bst

    with open(OUT, "w") as f:
        f.write("%d %d %d %d %d %d %d\n" % (N, NL, P_OPT, PG_OPT, CT_OPT, AT_OPT, len(logits)))
        for i in range(N):
            f.write("%d\n" % targets[i])
            f.write(" ".join(str(int(v)) for v in logits[i]) + "\n")
            f.write(" ".join(str(int(v)) for v in p_rows[i]) + "\n")
            f.write(" ".join(str(int(v)) for v in dz_rows[i]) + "\n")
            f.write("%d %d %d\n" % (deads[i], tinies[i], losses[i]))
        # weight records
        for layer in range(NL):
            for k in range(N):
                wi = weights_in[(layer, k)]
                wo = weights_out[(layer, k)]
                w_in = pack_record(False, wi["mm"], wi["vm"], wi["ve"], wi["wc"], wi["g"], wi["me"], wi["ws"])
                w_out = pack_record(False, wo["mm"], wo["vm"], wo["ve"], wo["wc"], wo["g"], wo["me"], wo["ws"])
                f.write(" ".join("%016x" % v for v in w_in) + "\n")
                f.write(" ".join("%016x" % v for v in w_out) + "\n")
        # bias records
        for layer in range(NL):
            bi = biases_in[layer]; bo = biases_out[layer]
            b_in = pack_record(True, bi["mm"], bi["vm"], bi["ve"], bi["wc"], bi["g"], bi["me"], bi["ws"])
            b_out = pack_record(True, bo["mm"], bo["vm"], bo["ve"], bo["wc"], bo["g"], bo["me"], bo["ws"])
            f.write(" ".join("%016x" % v for v in b_in) + "\n")
            f.write(" ".join("%016x" % v for v in b_out) + "\n")
    n_hot = sum(v.get("hot", 0) for v in all_stats.values())
    n_inj = sum(v.get("nclip", 0) for v in all_stats.values())
    maxg = max(max(abs(int(v)) for v in weights_in[(l, k)]["g"]) for l in range(NL) for k in range(N))
    print("FULLSTEP_VECTORS wrote %s: max |dW| %d, hot %d, inj_clip %d" % (OUT, maxg, n_hot, n_inj))

if __name__ == "__main__":
    main()
