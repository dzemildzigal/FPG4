"""test_conv_compiler.py -- gate for conv_compiler.py (im2col lowering to the dense lane engine)."""
import pathlib
import sys
import tempfile

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
PY = HERE.parent
sys.path.insert(0, str(PY))

import block_gemm
import conv_compiler as CC
import fixp_train as F
import model_compiler as MC

FAILS = 0
CHECKS = 0


def chk(name, ok, detail=""):
    global CHECKS, FAILS
    CHECKS += 1
    if not ok:
        FAILS += 1
        if FAILS <= 20:
            print(f"FAIL {name}" + (f": {detail}" if detail else ""))


def make_fixture(seed=123):
    rng = np.random.default_rng(seed)
    img = rng.integers(-64, 65, size=(1, 8, 8), dtype=np.int64)
    W = rng.integers(-8, 9, size=(4, 1, 3, 3), dtype=np.int64)
    b = rng.integers(-100, 101, size=(4,), dtype=np.int64)
    return img, W, b, CC.Conv2dConfig(cin=1, cout=4, kh=3, kw=3, stride=1, padding=1, point=52)


def test_im2col():
    img, _W, _b, cfg = make_fixture()
    rows, spatial = CC.im2col_patch_rows(img, cfg)
    chk("spatial", spatial == (8, 8) and rows.shape == (64, 9))
    # The top-left patch has zeros on its top row and left column.
    p = rows[0].reshape(3, 3)
    chk("corner patch", np.all(p[0, :] == 0) and np.all(p[:, 0] == 0) and np.array_equal(p[1:, 1:], img[0, :2, :2]))
    # Every input pixel appears in the rows at the correct position.
    ok = True
    for oh in range(8):
        for ow in range(8):
            want = np.zeros((3, 3), dtype=np.int64)
            for kh in range(3):
                for kw in range(3):
                    ih, iw = oh + kh - 1, ow + kw - 1
                    if 0 <= ih < 8 and 0 <= iw < 8:
                        want[kh, kw] = img[0, ih, iw]
            ok &= np.array_equal(rows[oh * 8 + ow].reshape(3, 3), want)
    chk("all patches", ok)


def test_compile_and_reference():
    img, W, b, cfg = make_fixture()
    plan = CC.compile_conv2d(img, W, b, cfg, MC.Target(lanes=64, batch=16))
    chk("geometry", plan.compiled.layers[0].kb == 1 and plan.compiled.layers[0].N_desc == 64 and
        plan.compiled.layers[0].N_weight == 64 and len(plan.compiled.weights) == 576)
    chk("activation stream length", len(plan.activation_stream) == 64 * 17)
    chk("logits shape", plan.logits.shape == (64, 64))
    chk("logit padding zero", np.all(plan.logits[:, 4:] == 0))
    # Every position matches block_gemm on the encoded im2col row and the compiled weight arrays.
    layer = plan.compiled.store.layers[0]
    cl = plan.compiled.layers[0]
    rows_pad = np.zeros((64, 16), dtype=np.int64)
    rows_pad[:, :9] = plan.rows
    ac, asc, _ = F.encode_blocks(rows_pad, cfg.point, "nearest", MC.FMT)
    acc, ovf, nan = block_gemm.block_gemm(ac, asc, cl.wc_pad, cl.ws_pad, cfg.point, MC.FMT)
    chk("reference no saturation", not (ovf.any() or nan.any()))
    want = acc + cl.b_pad[None, :]
    chk("logits match block_gemm", np.array_equal(plan.logits, want))
    chk("logits nonzero", np.count_nonzero(plan.logits) > 0)
    # Changing one pixel changes the im2col rows at exactly the positions whose 3x3 patch covers it.
    img2 = img.copy()
    img2[0, 0, 0] += 7
    rows2, _ = CC.im2col_patch_rows(img2, cfg)
    pos = {int(r) for r in np.unique(np.argwhere(rows2 != plan.rows)[:, 0])}
    chk("pixel influence top-left", pos == {0, 1, 8, 9})
    # Board files and manifest.
    with tempfile.TemporaryDirectory() as td:
        files = plan.write_board(td, tag="L64")
        chk("board files", all(pathlib.Path(p).exists() for p in files.values()))
        chk("want lines", len(pathlib.Path(files["want"]).read_text().strip().splitlines()) == 64)
        chk("desc lines", len(pathlib.Path(files["desc"]).read_text().strip().splitlines()) == 1)


def expect_error(name, fn):
    global CHECKS, FAILS
    CHECKS += 1
    try:
        fn()
    except MC.CompileError:
        return
    FAILS += 1
    print(f"FAIL {name}: expected CompileError")


def test_limits():
    img, W, b, cfg = make_fixture()
    expect_error("relu unsupported", lambda: CC.compile_conv2d(
        img, W, b, CC.Conv2dConfig(1, 4, 3, 3, relu=True)))
    expect_error("wrong channels", lambda: CC.im2col_patch_rows(img, CC.Conv2dConfig(2, 4, 3, 3, padding=1)))
    expect_error("bad kernel", lambda: CC.compile_conv2d(
        img, W, b, CC.Conv2dConfig(1, 4, 9, 9, padding=1)))


if __name__ == "__main__":
    test_im2col()
    test_compile_and_reference()
    test_limits()
    if FAILS == 0:
        print(f"CONV COMPILER PASS: {CHECKS} checks, 0 failures")
        sys.exit(0)
    print(f"CONV COMPILER FAIL: {CHECKS} checks, {FAILS} failures")
    sys.exit(1)
