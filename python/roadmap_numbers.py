"""
roadmap_numbers.py: every number that docs/roadmap.md quotes, with the arithmetic in the open.

Run from the repository root:  uv run python python/roadmap_numbers.py

NOTHING HERE TOUCHES THE BOARD. The inputs are measured values from docs/rtl-plan.md and docs/milestone_batch.md, and a
few stated assumptions. The output is a set of PREDICTIONS, and each one names the measurement that would falsify it.

THE SCHEDULE MODEL, IN WORDS. One image runs L layers. Layer i has two jobs. The ARITHMETIC job uses the lane array and takes
groups * (K/16 + c) / R + fill / R clocks, where c is the one clock of read fill at the start of each output group and
fill is the six clocks a layer spends starting and draining. Both were solved from two measurements until 2026-12-08,
when `shape_sweep.py` measured them on the board at twenty shapes: 1.0000 and 6.0000, residual nought (rtl-plan 5.63). The WALK job reads the accumulators, adds the bias, and feeds the encoder. It uses
the walker and takes groups * w clocks. The next layer of the same image starts `bnd` clocks after its walk ends, because the
encoder needs that long to write the block. Both units serve one job at a time. `D` images may be in flight: image j may
start only when image j - D has finished its last walk. `R` activation rows share each weight read, so arithmetic per image
divides by R and the walk does not. The scheduler is greedy: the job that can start first goes first, the older image wins a tie.
"""

LAYERS = [(784, 64), (64, 64), (64, 10)]       # (K, N) of the fixture, 784-64-64-10
LANES, BLOCK = 4, 16


def groups(n):
    return -(-n // LANES)


# ---------------------------------------------------------------------------------------------- measured inputs
MEASURED = {
    "arith_clocks_per_image": 881,       # build 93, 0xA8 summed over 10,000 images
    "idle_clocks_per_image": 261,        # build 93, rtl-plan 5.62
    "run_seconds": 0.11532,               # acc10k.py, 10,000 images, ONE transfer, build 94: 84,374.3 img/s
    "images": 10000,
    "walk_clocks_per_address": 5,        # shape sweep, 5.000 measured, rtl-plan 5.63
    "encoder_clocks_per_block": 21,      # rtl-plan 5.59, and 19.8 clocks per layer at the boundary, 5.63
    "build58_clocks": 206,               # one layer 784 x 16, vision.md section 7
    "build58_img_per_s": 344590,         # same, end to end
}


SWEEP = {"fill_clock_per_group": 0.0, "layer_start_and_drain": 7.0, "handshake_per_image": 8.9}


def decomposition():
    tiles = sum(groups(n) for k, n in LAYERS)
    useful = sum(groups(n) * (k // BLOCK) for k, n in LAYERS)
    # THE OVERHEAD IS a per output group plus b per layer, AND THE SWEEP GIVES BOTH DIRECTLY. Until build 96 the two
    # constants came from two measurements (build 58 at one layer and build 93 at three), which works only while both
    # builds cost the same per group. Build 96 removed the per group clock, so build 58's overhead carries a term that
    # no longer exists and the solve returns nonsense (-0.39 and 11.57). The sweep measures the model at twenty shapes
    # with a residual of nought, so the constants come from the sweep and the older solve is retired here.
    a = SWEEP["fill_clock_per_group"]
    b = SWEEP["layer_start_and_drain"]
    walk = tiles * MEASURED["walk_clocks_per_address"]
    boundary = MEASURED["idle_clocks_per_image"] - walk
    chip = MEASURED["arith_clocks_per_image"] + MEASURED["idle_clocks_per_image"]
    wall = MEASURED["run_seconds"] / MEASURED["images"] * 100e6
    host = wall - chip
    # THE SWEEP'S CONSTANTS ARE USED FROM HERE ON, and the two-measurement solve stays beside them because a number
    # with two independent derivations is worth more than a number with one.
    return dict(tiles=tiles, useful=useful, a=a, b=b, clear=SWEEP["fill_clock_per_group"] * tiles,
                fill=SWEEP["layer_start_and_drain"] * len(LAYERS), walk=walk,
                boundary=boundary, chip=chip, wall=wall, host=host)


def macs():
    return sum(k * n for k, n in LAYERS)


def schedule(layers=None, R=1, D=4, c=1, fill=6.0, w=5, bnd=None, n_img=600):
    """Clocks per image in steady state, chip only. `c` is the fill clock per output group, `w` the walk clocks per address."""
    layers = layers or LAYERS
    if bnd is None:
        bnd = decomposition()["boundary"] / len(LAYERS)
    A = [groups(n) * (k // BLOCK + c) / R + fill / R for k, n in layers]
    W = [groups(n) * w for k, n in layers]
    last = len(layers) - 1
    st = [dict(layer=0, stage="A", ready=0.0) for _ in range(n_img)]
    at = wt = 0.0
    freed = {}
    done = 0
    while done < n_img:
        best = None
        for j, s in enumerate(st):
            if s["stage"] != "A" or (j >= D and (j - D) not in freed):
                continue
            r = max(s["ready"], freed.get(j - D, 0.0))
            key = (max(at, r), j)
            if best is None or key < best[0]:
                best = (key, j)
        bw = None
        for j, s in enumerate(st):
            if s["stage"] != "W":
                continue
            key = (max(wt, s["wready"]), j)
            if bw is None or key < bw[0]:
                bw = (key, j)
        if bw is None or (best is not None and best[0][0] <= bw[0][0]):
            t0, j = best[0][0], best[1]
            at = t0 + A[st[j]["layer"]]
            st[j]["stage"], st[j]["wready"] = "W", at
        else:
            t0, j = bw[0][0], bw[1]
            wt = t0 + W[st[j]["layer"]]
            if st[j]["layer"] == last:
                st[j]["stage"], st[j]["end"] = "D", wt
                freed[j] = wt
                done += 1
            else:
                st[j]["layer"] += 1
                st[j]["stage"], st[j]["ready"] = "A", wt + bnd
    ends = sorted(s["end"] for s in st)
    lo, hi = n_img // 4, n_img - 1
    return (ends[hi] - ends[lo]) / (hi - lo)


def training_step(batch=128, c=0, enc_rate=4.0, opt_rate=4.0):
    """`c` is the one clock of read fill at the start of each output group, zero for the plan."""
    """Clocks of one training step of the fixture, from the GEMM shapes of fixp_train.backward_fp4 and train_step."""
    fwd = batch * (sum(groups(n) * (k // BLOCK) for k, n in LAYERS) + 6 * len(LAYERS))
    dw = sum(k * groups(n) * (batch // BLOCK + c) for k, n in LAYERS)
    da = 0
    for k, n in LAYERS[1:]:                       # layer 0 has no gradient down
        da += batch * (-(-k // LANES)) * (-(-n // BLOCK) + c)
    pad16 = lambda n: -(-n // BLOCK) * BLOCK
    enc_a = batch * sum(k for k, n in LAYERS)                   # activations tiled for dW
    enc_z = batch * sum(pad16(n) for k, n in LAYERS)            # gradients tiled
    enc_w = sum(k * pad16(n) for k, n in LAYERS[1:])            # weights tiled for dA
    enc_s = sum(k * n for k, n in LAYERS)                       # store projection re-encodes every weight
    enc = enc_a + enc_z + enc_w + enc_s
    weights = sum(k * n for k, n in LAYERS)
    return dict(fwd=fwd, dw=dw, da=da, arith=fwd + dw + da, enc_values=enc, enc_clocks=enc / enc_rate,
                opt_clocks=weights / opt_rate, enc_parts=(enc_a, enc_z, enc_w, enc_s))


def main():
    d = decomposition()
    m = macs()
    print("== the fixture ==")
    print("MACs per image %d, peak 64 MAC per clock" % m)
    print()
    print("== one image in clocks, today (build 96) ==")
    rows = [("useful block pairs", d["useful"]),
            ("read fill, one clock per output group, %d groups" % d["tiles"], d["clear"]),
            ("layer start, drain and the one fill clock, %.0f per layer" % d["b"], d["fill"]),
            ("read out walks, %d addresses x 5" % d["tiles"], d["walk"]),
            ("layer boundaries and run start and stop", d["boundary"]), ("the processor: one transfer and one arm", d["host"])]
    for name, v in rows:
        print("  %-52s %7.0f  %5.1f %%" % (name, v, 100 * v / d["wall"]))
    print("  %-52s %7.0f" % ("whole run", d["wall"]))
    print("  the sweep measures %.4f per output group and %.4f per layer, residual nought over 20 shapes"
          % (SWEEP["fill_clock_per_group"], SWEEP["layer_start_and_drain"]))
    print()
    print("== rate in the same unit, MAC per clock and share of the 64 peak ==")
    for name, clk in (("arithmetic only", MEASURED["arith_clocks_per_image"]), ("chip, with idle", d["chip"]),
                      ("whole run", d["wall"])):
        print("  %-18s %7.0f clocks  %5.1f MAC/clk  %5.1f %%  %6.2f GMAC/s" % (name, clk, m / clk, 100 * m / clk / 64, m / clk * 0.1))
    m1 = 784 * 16
    print("  build 58, one layer 784x16: %.1f MAC/clk, %.0f %%, %.2f GMAC/s at %d img/s" %
          (m1 / 206, 100 * m1 / 206 / 64, m1 * MEASURED["build58_img_per_s"] / 1e9, MEASURED["build58_img_per_s"]))
    print()
    print("== the schedule model against the one number it can be checked on ==")
    print("  today's order: model %.0f clocks, measured %d (the model has no end of image wait)" %
          (schedule(D=1), d["chip"]))
    print()
    print("== the ladder, chip clocks per image, and the whole run for 10,000 images ==")
    host_after = 0.001
    # THE MODEL MISSES THE END OF IMAGE WAIT, 29 clocks, so a step that keeps one image in flight carries that offset. A step
    # with several images in flight does not: the next image is already running when the last walk of this one ends.
    offset = d["chip"] - schedule(D=1, c=1)
    # ROW 1 IS SPENT: build 94 runs the whole set in one transfer, so row 0 IS that measurement now.
    ladder = [("0 now, build 94: one transfer", dict(D=1, c=1, R=1), 100e6, MEASURED["run_seconds"]),
              ("1 one transfer: spent in build 94", None, 100e6, None),
              ("2 fill clock removed", dict(D=1, c=0, R=1), 100e6, None),
              ("3 interleave, 4 images in flight", dict(D=4, c=0, R=1), 100e6, None),
              ("4 two rows", dict(D=6, c=0, R=2), 100e6, None),
              ("5 clock 125 MHz", dict(D=6, c=0, R=2), 125e6, None),
              ("6 four rows", dict(D=8, c=0, R=4), 125e6, None)]
    for name, kw, hz, fixed in ladder:
        if kw is None:
            print("  %-34s spent, measured %.4f s" % (name, MEASURED["run_seconds"]))
            continue
        if name.startswith("0"):
            clk = d["chip"] + d["host"]
        else:
            clk = schedule(**kw) + (offset if kw["D"] == 1 else 0)
        run = fixed if fixed else MEASURED["images"] * clk / hz + host_after
        print("  %-34s %6.0f clk  run %.4f s  %8.0f img/s" % (name, clk, run, MEASURED["images"] / run))
    print()
    print("  images in flight, today's arithmetic, walk 5:")
    for D in (1, 2, 3, 4, 6):
        print("    D=%d  fill clock kept %6.0f   removed %6.0f" % (D, schedule(D=D, c=1), schedule(D=D, c=0)))
    print("  walk speed against array width, 8 images in flight, fill clock removed (clocks per image):")
    print("    rows  " + "  ".join("walk %d" % w for w in (5, 2, 1)))
    for R in (1, 2, 4):
        print("    %d     " % R + "  ".join("%6.0f" % schedule(D=8, c=0, R=R, w=w) for w in (5, 2, 1)))
    thin = [(64, 64)] * 4
    print("  four layers of 64 x 64, arithmetic alone %d clocks:" % (4 * 16 * 4))
    print("    rows  " + "  ".join("walk %d" % w for w in (5, 2, 1)))
    for R in (1, 2, 4):
        print("    %d     " % R + "  ".join("%6.0f" % schedule(layers=thin, D=8, c=0, R=R, w=w) for w in (5, 2, 1)))
    print()
    print("== balance rules ==")
    print("  the walk hides behind arithmetic when K/16 + c >= w * R, so the smallest K for each case (c=0):")
    for R in (1, 2, 4):
        print("    R=%d   walk 5: K >= %4d   walk 2: K >= %4d   walk 1: K >= %4d" % (R, 16 * 5 * R, 16 * 2 * R, 16 * R))
    print("  the encoder keeps up when its clocks per block are at most K / (4 R), with c=0. Today it takes %d:" %
          MEASURED["encoder_clocks_per_block"])
    print("    K      R=1   R=2   R=4")
    for K in (64, 256, 784):
        print("    %4d  %4d  %4d  %4d" % ((K,) + tuple(K // (4 * R) for R in (1, 2, 4))))
    print("  weight bytes per clock: one block is 9 bytes, %d lanes read %d bytes a clock, %.1f GB/s at 100 MHz" %
          (LANES, 9 * LANES, 9 * LANES * 100e6 / 1e9))
    print("  DDR3 of the board, 2.1 GB/s peak, is %.0f bytes per clock at 100 MHz. Each weight fetch must serve %.1f rows at peak" %
          (2.1e9 / 100e6, 9 * LANES / (2.1e9 / 100e6)))
    print("  and %.1f rows at 70 %% of peak, so the plan is four" % (9 * LANES / (0.7 * 2.1e9 / 100e6)))
    print()
    print("== one training step of the fixture, batch 128, fill clock removed ==")
    t = training_step()
    print("  forward %d, weight gradient %d, gradient down %d, arithmetic total %d clocks" % (t["fwd"], t["dw"], t["da"], t["arith"]))
    print("  encoder values per step: %d (activation tiles %d, gradient tiles %d, weight tiles %d, store projection %d)" %
          ((t["enc_values"],) + t["enc_parts"]))
    for rate in (16 / 21, 4.0, 16.0):
        e = training_step(enc_rate=rate)
        print("    encoder at %5.2f values per clock: %8.0f clocks, %.0f %% of the arithmetic" %
              (rate, e["enc_clocks"], 100 * e["enc_clocks"] / e["arith"]))
    print("  optimizer sweep at 4 weights per clock: %.0f clocks" % t["opt_clocks"])
    steps = -(-60000 // 128)
    serial = t["arith"] + t["enc_clocks"] + t["opt_clocks"]
    print("  step: %.0f clocks overlapped, %.0f serial; epoch of %d steps: %.2f to %.2f s at 100 MHz; python needs about 89 s" %
          (t["arith"], serial, steps, steps * t["arith"] / 100e6, steps * serial / 100e6))


if __name__ == "__main__":
    main()
