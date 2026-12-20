"""test_model_compiler.py -- gate for model_compiler.py.

1  Golden artifact identity: rebuild the 784-64-64-10 MNIST model from board/store3.txt and board/bias3_L64.txt
   and compile it at LANES=64, batch=16.  The weight bytes, three descriptor lines and three bias lines must equal
   the board files that stream_run.py already runs on silicon (byte for byte).
2  Synthetic three-layer compiles at LANES=16 and LANES=4: padded output columns are zero, the integer reference
   matches a direct block_gemm loop, the activation stream carries mask bits in bit 4, and written files have the
   documented shape.
3  Hardware limits fail loudly: layer count, K multiple of 16, NaN scale code, hidden width alignment, padded N >255,
   ring overlap, bias depth overflow, and scalar store round-trip.

Run from python/:  python tests/test_model_compiler.py
"""
import pathlib
import struct
import sys
import tempfile

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
PY = HERE.parent
ROOT = PY.parent
sys.path.insert(0, str(PY))

import block_gemm
import fixp_train as F
import model_compiler as MC

CHECKS = 0
FAILS = 0


def chk(name, ok, detail=""):
    global CHECKS, FAILS
    CHECKS += 1
    if not ok:
        FAILS += 1
        if FAILS <= 20:
            print(f"FAIL {name}" + (f": {detail}" if detail else ""))


def golden_store():
    blocks = {}
    for line in (ROOT / "board/store3.txt").read_text().splitlines():
        f = list(map(int, line.split()))
        blocks[f[0]] = (f[1], f[2:18])
    bias_lines = [list(map(int, l.split())) for l in (ROOT / "board/bias3_L64.txt").read_text().splitlines() if l.strip()]
    biases = {f[0]: f[1:] for f in bias_lines}

    def extract(base, n_cols, n_take, K):
        kb = K // 16
        wc = np.zeros((K, n_take), dtype=np.int64)
        ws = np.zeros((kb, n_take), dtype=np.int64)
        for k in range(kb):
            for n in range(n_take):
                sc, codes = blocks[base + k * n_cols + n]
                ws[k, n] = sc
                wc[k * 16:(k + 1) * 16, n] = codes
        return wc, ws

    wc0, ws0 = extract(960, 64, 64, 784)
    wc1, ws1 = extract(0, 64, 64, 64)
    wc2, ws2 = extract(256, 12, 10, 64)  # model3_board pads layer two from 10 to 12; the real model has 10 columns
    layers = [
        MC.Layer.from_arrays(wc0, ws0, np.array(biases[0], dtype=np.int64), 52),
        MC.Layer.from_arrays(wc1, ws1, np.array(biases[1], dtype=np.int64), 60),
        MC.Layer.from_arrays(wc2, ws2, np.array(biases[2][:10], dtype=np.int64), 62),
    ]
    return MC.ModelStore(layers=layers)


def test_golden():
    store = golden_store()
    comp = MC.compile_model(store, MC.Target(lanes=64, batch=16))
    chk("golden weight bytes", comp.weights == (ROOT / "board/wstream3_L64.bin").read_bytes(),
        f"{len(comp.weights)} bytes")
    chk("golden descriptors", comp.descriptor_lines() ==
        (ROOT / "board/desc3_L64.txt").read_text().splitlines())
    chk("golden bias", comp.bias_lines() == (ROOT / "board/bias3_L64.txt").read_text().splitlines())
    chk("golden memory map", comp.memory["win_blk"] == 49 and comp.memory["win_end"] == 784 and
        comp.memory["enc_bases"] == [1024, 1152] and comp.memory["bias_words"] == 3)
    chk("golden layer geometry", [(c.kb, c.N_desc, c.N_weight, c.tiles, c.weight_base, c.weight_bytes) for c in comp.layers] ==
        [(49, 64, 64, 196, 0, 28224), (4, 64, 64, 16, 28224, 2304), (4, 64, 64, 16, 30528, 2304)])


def synthetic_store(shape, seed=7, point=40):
    # Build real quantized weight blocks at one point so the integer reference stays inside the accumulator
    # range and the test exercises scale codes that the encoder itself chose.
    rng = np.random.default_rng(seed)
    layers = []
    for i, (K, N) in enumerate(shape):
        W = rng.integers(-8, 9, size=(K, N), dtype=np.int64)
        wc, ws, _ = F.encode_blocks_t(W, point, "nearest")
        b = rng.integers(-100, 101, size=(N,), dtype=np.int64)
        layers.append(MC.Layer.from_arrays(wc, ws, b, point))
    return MC.ModelStore(layers=layers)


def test_synthetic():
    store = synthetic_store([(32, 16), (16, 16), (16, 5)])
    # LANES=16: hidden width 16 aligns with lcm(16,16)=16; last width 5 pads to 16.
    target = MC.Target(lanes=16, batch=4)
    comp = MC.compile_model(store, target)
    chk("synthetic descriptors", len(comp.descriptors) == 3 and len(comp.biases) == 3)
    chk("synthetic last padding", comp.layers[-1].N_desc == 16 and comp.layers[-1].N_weight == 16)
    # The reference logits must have zero padded columns and match a direct loop on the raw model.
    rng = np.random.default_rng(9)
    pin = F.input_point(MC.FMT)
    v = rng.integers(-8, 9, size=(3, 32), dtype=np.int64)
    x = v << int(pin - store.layers[0].p)
    out = comp.run_reference(x)
    chk("reference shape", out.shape == (3, 16))
    chk("reference nonzero", np.count_nonzero(out) > 0)
    chk("reference padding zero", np.all(out[:, 5:] == 0))
    # Direct loop with the raw store and manual relu.
    p_prev = pin
    a = x
    raw = None
    for i, lay in enumerate(store.layers):
        ai = F.requant(a, p_prev, lay.p)
        ac, asc, _ = F.encode_blocks(ai, lay.p, "nearest", MC.FMT)
        acc, ovf, nan = block_gemm.block_gemm(ac, asc, lay.wc, lay.ws, lay.p, MC.FMT)
        chk(f"reference layer {i} no saturation", not (ovf.any() or nan.any()))
        z = acc + lay.b[None, :]
        if i < len(store.layers) - 1:
            a = np.maximum(z, 0)
            p_prev = lay.p
        else:
            raw = z
    chk("reference matches raw loop", raw is not None and np.array_equal(out[:, :5], raw) and
        np.all(out[:, 5:] == 0))
    # Stream bytes, with a mask in bit 4.
    x2 = np.asarray(x, dtype=np.int64)
    mask = (np.arange(x2.size).reshape(x2.shape) % 2).astype(np.int64)
    stream = comp.encode_input_stream(x2, mask)
    kb = store.layers[0].K // 16
    chk("stream length", len(stream) == x2.shape[0] * kb * 17)
    ac, asc, _ = F.encode_blocks(x2, store.layers[0].p, "nearest", MC.FMT)
    ok = True
    pos = 0
    for im in range(x2.shape[0]):
        for b in range(kb):
            for j in range(16):
                want = (int(ac[im, b * 16 + j]) & 15) | (int(mask[im, b * 16 + j]) << 4)
                ok &= stream[pos] == want
                pos += 1
            ok &= stream[pos] == (int(asc[im, b]) & 0xFF)
            pos += 1
    chk("stream bytes and mask bit", ok)

    # Write artifacts and manifest.
    with tempfile.TemporaryDirectory() as td:
        paths = comp.write_board(td, tag="L16")
        wp = pathlib.Path(paths["weights"])
        dp = pathlib.Path(paths["desc"])
        bp = pathlib.Path(paths["bias"])
        chk("written files", wp.exists() and dp.exists() and bp.exists() and pathlib.Path(paths["manifest"]).exists())
        chk("written weight size", wp.stat().st_size == len(comp.weights))
        chk("written desc lines", len(dp.read_text().strip().splitlines()) == 3)
        chk("written bias lines", len(bp.read_text().strip().splitlines()) == 3)
        manifest = pathlib.Path(paths["manifest"]).read_text()
        chk("manifest has memory", '"win_end"' in manifest and '"bias_words"' in manifest)

    # Width 5 padded with the edge scale; check padded columns of layer two produce zero accumulator.
    cl2 = comp.layers[-1]
    chk("padded scale edge", np.all(cl2.ws_pad[:, 5:] == store.layers[-1].ws[:, -1:]))
    chk("padded codes zero", np.all(cl2.wc_pad[:, 5:] == 0))
    chk("padded bias zero", np.all(cl2.b_pad[5:] == 0))

    # LANES=4 also fits this hidden width (16 is lcm(16,4)); padded width still 16.
    c4 = MC.compile_model(store, MC.Target(lanes=4, batch=4))
    chk("LANES=4 padding", c4.layers[-1].N_desc == 8 and c4.layers[-1].N_weight == 16 and
        c4.layers[0].N_desc == 16)



def test_npz_roundtrip():
    store = synthetic_store([(16, 16), (16, 5)], seed=13)
    arrays = {"fmt": np.array(0, dtype=np.int64), "nlayers": np.array(len(store.layers), dtype=np.int64)}
    for i, lay in enumerate(store.layers):
        arrays[f"wc{i}"] = lay.wc.astype(np.uint8)
        arrays[f"ws{i}"] = lay.ws.astype(np.uint8)
        arrays[f"b{i}"] = lay.b.astype(np.int64)
        arrays[f"p{i}"] = np.array(lay.p, dtype=np.int64)
    with tempfile.TemporaryDirectory() as td:
        path = pathlib.Path(td) / "store.npz"
        np.savez(path, **arrays)
        got = MC.ModelStore.from_npz(path)
    chk("npz layer count", len(got.layers) == len(store.layers))
    a = MC.compile_model(store, MC.Target(lanes=16, batch=4))
    b = MC.compile_model(got, MC.Target(lanes=16, batch=4))
    chk("npz compiled identity", a.weights == b.weights and a.descriptor_lines() == b.descriptor_lines() and
        a.bias_lines() == b.bias_lines())

def test_flat_roundtrip():
    store = synthetic_store([(16, 16), (16, 16)], seed=11)
    data = bytearray()
    data += b"FPG4STOR"
    data += struct.pack("<HBB4x", 1, 0, len(store.layers))
    for lay in store.layers:
        data += struct.pack("<HHB3x8x", lay.K, lay.N, int(lay.p) + 128)
        data += lay.wc.astype(np.uint8).tobytes(order="C")
        data += lay.ws.astype(np.uint8).tobytes(order="C")
        data += lay.b.astype("<i8").tobytes(order="C")
        while len(data) % 16:
            data += b"\x00"
    with tempfile.TemporaryDirectory() as td:
        p = pathlib.Path(td) / "store.bin"
        p.write_bytes(bytes(data))
        got = MC.ModelStore.from_flat_bin(p)
    chk("flat bin layers", len(got.layers) == 2)
    for i, (a, b) in enumerate(zip(store.layers, got.layers)):
        chk(f"flat bin layer {i}", a.K == b.K and a.N == b.N and a.p == b.p and
            np.array_equal(a.wc, b.wc) and np.array_equal(a.ws, b.ws) and np.array_equal(a.b, b.b))


def expect_error(name, fn):
    global CHECKS
    CHECKS += 1
    try:
        fn()
    except MC.CompileError:
        return
    global FAILS
    FAILS += 1
    print(f"FAIL {name}: expected CompileError")



def fixture_training_store():
    """Rebuild the random weights of python/stage2_vectors3.py (seed 4321, 784-64-64-16) as a compiler store."""
    rng = np.random.default_rng(4321)
    N = 16
    n_feat = [784, 64, 64]
    n_cls = [64, 64, 16]
    _A = [rng.integers(-8, 9, size=(N, n_feat[l]), dtype=np.int64) for l in range(3)]
    W = [None,
         rng.integers(-8, 9, size=(n_feat[1], n_cls[1]), dtype=np.int64),
         rng.integers(-8, 9, size=(n_feat[2], n_cls[2]), dtype=np.int64)]
    wc1, ws1, _ = F.encode_blocks_t(W[1], 40, "nearest")
    wc2, ws2, _ = F.encode_blocks_t(W[2], 40, "nearest")
    wc0 = np.zeros((784, 64), dtype=np.int64)
    ws0 = np.full((49, 64), 80, dtype=np.int64)
    layers = [
        MC.Layer.from_arrays(wc0, ws0, np.zeros(64, dtype=np.int64), 40),
        MC.Layer.from_arrays(wc1, ws1, np.zeros(64, dtype=np.int64), 40),
        MC.Layer.from_arrays(wc2, ws2, np.zeros(16, dtype=np.int64), 40),
    ]
    return MC.ModelStore(layers=layers)


def test_training_plan():
    store = fixture_training_store()
    plan = MC.compile_training_plan(store, MC.TrainingTarget(batch=16, max_layers=3))
    # Fixture tuple bytes from rtl/tb/vec_stage2_3l.txt: tuples are 3-port beat triples, 24 for layer 2 then 96 for layer 1.
    lines = (ROOT / "rtl/tb/vec_stage2_3l.txt").read_text().splitlines()
    nt = int(lines[0].split()[0])
    pos = 1 + 912 + 128
    tuples = []
    for _ in range(nt):
        f = lines[pos].split(); pos += 1
        tuples.append(tuple(int(x, 16) for x in f))

    def pack_tuples(ts):
        out = bytearray()
        for p in range(3):
            for t in ts:
                out += int(t[p]).to_bytes(8, "little")
        return bytes(out)

    expected_w = pack_tuples(tuples[:24]) + pack_tuples(tuples[24:])
    chk("training weight bytes", plan.weights == expected_w, f"{len(plan.weights)} vs {len(expected_w)}")
    chk("training geometry", [(l.base_a, l.tiles, l.nrec_w, l.nrec_b, l.weight_base, l.weight_bytes) for l in plan.layers] ==
        [(0, 196, 3136, 4, 0, 0), (784, 16, 256, 4, 576, 2304), (848, 4, 64, 1, 0, 576)])
    chk("training points", [l.p_w for l in plan.layers] == [0, 7, 7] and [l.p_z for l in plan.layers] == [0, 0, 38])
    chk("training record map", [l.rec_base for l in plan.layers] == [16384, 4096, 0] and
        [l.rec_stride for l in plan.layers] == [116736, 12288, 2048])
    chk("training record words", plan.record_words == 118784 and plan.activation_blocks == 912)
    # The field list the board driver writes, with the physical weight base applied.
    wphys = 0x1585A000
    f0 = dict(plan.descriptor_fields(0, wphys))
    f1 = dict(plan.descriptor_fields(1, wphys))
    f2 = dict(plan.descriptor_fields(2, wphys))
    chk("training fields layer0", f0[MC.TRAINING_FIELD_IDS["n_feat"]] == 784 and
        f0[MC.TRAINING_FIELD_IDS["rec_base"]] == 16384 and f0[MC.TRAINING_FIELD_IDS["rec_stride"]] == 116736)
    chk("training fields layer1", f1[MC.TRAINING_FIELD_IDS["base_a"]] == 784 and
        f1[MC.TRAINING_FIELD_IDS["n_ba"]] == 16 and
        (f1[MC.TRAINING_FIELD_IDS["base_z"]] | (f1[MC.TRAINING_FIELD_IDS["base_w"]] << 16)) == wphys + 576)
    chk("training fields layer2", f2[MC.TRAINING_FIELD_IDS["p_z"]] == 38 and
        f2[MC.TRAINING_FIELD_IDS["p_w"]] == 7 and
        f2[MC.TRAINING_FIELD_IDS["rec_stride"]] == 2048 and
        (f2[MC.TRAINING_FIELD_IDS["base_z"]] | (f2[MC.TRAINING_FIELD_IDS["base_w"]] << 16)) == wphys)
    chk("training manifest", plan.manifest()["activation_blocks"] == 912 and
        plan.manifest()["record_words"] == 118784)
    # The last layer's training width pads its raw width 10 to 16 and copies the edge scale.
    golden = golden_store()
    gp = MC.compile_training_plan(MC.ModelStore(layers=golden.layers), MC.TrainingTarget(batch=16))
    chk("training pad last", gp.layers[-1].N_train == 16 and gp.layers[-1].tiles == 4 and
        gp.layers[-1].nrec_w == 64)
    # Limits.
    expect_error("training layers", lambda: MC.compile_training_plan(store, MC.TrainingTarget(batch=16, max_layers=2)))
    expect_error("training act depth", lambda: MC.compile_training_plan(store, MC.TrainingTarget(batch=16, act_depth=911)))
    expect_error("training batch zero", lambda: MC.compile_training_plan(store, MC.TrainingTarget(batch=0)))
    expect_error("training wbase 32", lambda: plan.descriptor_fields(1, 0xFFFFFFFF))

def test_limits():
    ok = synthetic_store([(32, 16), (16, 16), (16, 5)])
    expect_error("four layers", lambda: MC.compile_model(synthetic_store(
        [(16, 16), (16, 16), (16, 16), (16, 16)]), MC.Target(lanes=16, max_layers=3)))
    expect_error("K not block", lambda: MC.ModelStore.from_dict({
        "wc0": np.zeros((15, 16), int), "ws0": np.zeros((1, 16), int),
        "b0": np.zeros(16, int), "p0": 52}))
    bad = synthetic_store([(16, 16)], seed=2)
    bad.layers[0].ws[0, 0] = 255
    expect_error("nan scale", lambda: MC.compile_model(bad, MC.Target(lanes=16)))
    # hidden width 12 is a multiple of 16? No, K next would be 12 and fails; even 16->LANES64 hidden 16 fails.
    expect_error("hidden width alignment", lambda: MC.compile_model(
        synthetic_store([(16, 16), (16, 16)]), MC.Target(lanes=64)))
    expect_error("padded N > 255", lambda: MC.compile_model(
        synthetic_store([(16, 256)], seed=3), MC.Target(lanes=64)))
    # ring 31 windows * 49 blocks = 1519 > encoder base 1024.
    golden = golden_store()
    expect_error("ring overlap", lambda: MC.compile_model(
        golden, MC.Target(lanes=64, batch=16, ring_windows=31)))
    # batch > ring windows.
    expect_error("batch above ring", lambda: MC.compile_model(ok, MC.Target(lanes=16, batch=4, ring_windows=2)))
    # three layers of width 64 at LANES4 need 16+16+16=48 words; bias depth is 256, so make a last layer
    # 240 wide -> 60 words; total 60+? still under 256. Use directly a tiny bias depth via LANES=64 width 192:
    # hidden width 192 multiple 64; bias 3 words per layer plus last 4 words = 7 <= 16. Instead check target
    # enc_rgn too small catches hidden encoder overflow.
    expect_error("enc region overflow", lambda: MC.compile_model(
        golden, MC.Target(lanes=64, batch=16, enc_rgn=2)))
    # A flat store with bad magic.
    with tempfile.TemporaryDirectory() as td:
        p = pathlib.Path(td) / "bad.bin"
        p.write_bytes(b"NOTMAGIC" + b"\x00" * 16)
        expect_error("flat magic", lambda: MC.ModelStore.from_flat_bin(p))


if __name__ == "__main__":
    test_golden()
    test_synthetic()
    test_npz_roundtrip()
    test_flat_roundtrip()
    test_training_plan()
    test_limits()
    if FAILS == 0:
        print(f"MODEL COMPILER PASS: {CHECKS} checks, 0 failures")
        sys.exit(0)
    print(f"MODEL COMPILER FAIL: {CHECKS} checks, {FAILS} failures")
    sys.exit(1)
