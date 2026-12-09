"""Rung L3: the operands of the weight-gradient GEMM are rounded to FP4, everything else stays float.

Scope, fixed by docs/experiment_L3.md:

    forward pass   float. Nothing is quantized, so no weight sits on an FP4 grid
    weight grads   the two operands are rounded once, blocked along the BATCH axis
    gradient-down  float, because it needs the weights on a grid, and that is rung L5
    biases         float. The bias gradient is a sum of dZ, not an operand of a GEMM
    optimizer      float32, Adam

Two cells:

    L3-D    the delta operands only: dZ3, dZ2, dZ1
    L3-DA   the deltas and the activation operands: X, A1, A2

The block lies along the batch, because the weight-gradient GEMM sums over the batch:
dW = A.T @ dZ with A of shape (batch, features). So a block of 16 samples shares one scale, and every
feature column has its own scales. That is the transposed form of the forward blocking, and it is the
reason the block is a property of the GEMM, not of the tensor (ADR-024).

Run from python/:

    uv run python l3.py mnist            # both cells, 10 seeds, 4 configurations, 80 runs
    uv run python l3.py mnist 1          # the first seed only, a smoke run
    uv run python l3.py mnist1d

A finished run is written to out/<rung>/<dataset>/ and never repeated, so the sweep can be stopped and
restarted. The reported accuracy is the accuracy of the trained model. In L3 and L4 the trained model is the
float model, because nothing is stored in FP4.

The third argument picks the rounding rule, and it names the rung:

    uv run python l3.py mnist 10 rtn      rung L3, round to nearest. The default
    uv run python l3.py mnist 10 sr       rung L4, stochastic rounding. Everything else is identical

The two rungs share this file on purpose: L4 is L3 with one change, and one file makes that checkable.
"""
import inspect
import json
import os
import sys
import time

import numpy as np

import bitsrng as _bits
import intupd as _iu
import quant as q
from model import adam, evaluate, forward, init_params, onehot, relu_derivative
from train import DATASETS, DTYPE, load_dataset, load_weights

SEEDS = [42, 4242, 424242, 123, 456, 789, 1010, 2020, 3030, 4040]
BATCH = 128
BLOCK = 16                 # samples per block along the batch
WEIGHTS = ("W1", "W2", "W3")
# cell -> (round the activation operands of dW, round the operands of dA). The rung prefix comes from the
# rounding rule: L3 is round to nearest, L4 is stochastic rounding, and the two rungs differ in nothing else.
CELL_KINDS = {"D": (False, False), "DA": (True, False), "DAW": (True, True)}

CONFIGS = {
    "a6-e6m2": (q.e6m2, "L1b"),
    "f6-e6m2": (q.e6m2, "L1c"),
    "a6-e5m3": (q.e5m3, "L1b"),
    "f6-e5m3": (q.e5m3, "L1c"),
}
CONFIG_NAMES = list(CONFIGS)

HERE = os.path.dirname(os.path.abspath(__file__))
DOCS = os.path.join(HERE, "..", "docs")

DATASET = sys.argv[1] if len(sys.argv) > 1 else "mnist"
N_SEEDS = int(sys.argv[2]) if len(sys.argv) > 2 else len(SEEDS)
ROUNDING = sys.argv[3] if len(sys.argv) > 3 else "rtn"
assert DATASET in DATASETS, f"unknown dataset {DATASET}, choose from {list(DATASETS)}"
assert ROUNDING in ("rtn", "sr"), f"unknown rounding {ROUNDING}, choose rtn or sr"
# The rung names the output directory and the cell names. Rung L5 runs this same file, because L5 is
# L4 with the forward pass moved onto the FP4 grid, so it sets FPG4_RUNG=L5 and keeps every other
# switch identical. Without the override the name follows the payload rule, as it did for L3 and L4.
RUNG = os.environ.get("FPG4_RUNG", "L3" if ROUNDING == "rtn" else "L4")
CELLS = {f"{RUNG}-{k}": v for k, v in CELL_KINDS.items()}
# The width of the two hidden layers. 16 is the ruler that every rung below L5 uses. 64 is the wide
# fixture of ADR-031. A wide run writes to its own directory and draws its own figure, so it can never
# mix with the 16-wide evidence, and the narrow default keeps every stored run exactly as it was.
WIDTH = int(sys.argv[4]) if len(sys.argv) > 4 else 16
# The block shape. 0 is the 1D block of 16 values along one axis, which is the shape every stored run uses.
# 16 is one 8-bit scale per 16 by 16 tile. A tile covers BOTH axes at once, so one rounded copy of a tensor
# serves the weight-gradient GEMM (which sums over the batch) and the gradient-down GEMM (which sums over the
# features). A 1D block cannot do that, so cell DAW needs a second copy of dZ and pays a second rounding.
# TILE = 16 removes that second rounding by construction. See backward_l3.
#
# The shape lives in the environment and not in the argument list because it is a format switch, not a run
# length. FPG4_TILE=16 python l3.py mnist1d 10 sr 64
TILE = int(os.environ.get("FPG4_TILE", "0"))
assert TILE in (0, 16), f"unknown tile {TILE}, choose 0 for the 1D block or 16 for a 16 by 16 tile"
# The forward pass. Rungs L3 and L4 keep it in float32: the weight store is not read and no activation is
# rounded, so only the backward operands sit on the FP4 grid. Rung L5 is the first rung where the forward
# pass itself is FP4, and the shape of its block is its own question.
#
#   float   the forward pass of L3 and L4. Bit-identical to every stored run, and the default
#   1d      one 8-bit scale per 16 values along the axis the forward GEMM sums over. L5a
#   tile16  one 8-bit scale per 16 by 16 tile. L5b
#
# The scale rule is per use, ADR-032: the forward pass rounds the scale to the nearest table entry and the
# backward operands round it up. So this switch fixes the forward rule itself and does not read the
# environment. A run of L5 therefore needs FPG4_SCALE_ROUNDING=up for the backward pass.
FWD = os.environ.get("FPG4_FWD", "float")
assert FWD in ("float", "1d", "tile16"), f"unknown forward {FWD}, choose float, 1d or tile16"
# The payload rule of the forward pass. The backward pass cannot work without stochastic rounding: with
# round to nearest and the scale rule fixed, the same cell collapsed to 22.23 at width 16 and 42.76 at
# width 64. The forward pass is the other way round. A forward pass on a trained model, 3 seeds and no
# training, gives 83.19 with round to nearest and 77.95 with stochastic rounding on MNIST-1D, so the
# random draw costs 5.2 points there and 0.5 on MNIST. Arm L5c measures whether a trained model keeps
# that ordering. On silicon the two rules share one adder and differ in one addend, so the switch is a
# mux and the random source can be gated off at inference.
# The probe of 2026-11-28: does the store's BLOCK SCALE rule decide whether the injection ever has to clip?
# ADR-032 says the scale rule is a setting per use. The store uses "nearest" today, and a scale rounded down
# puts the block maximum above the payload rail, so the weight is clipped and the lost amount is unbounded.
# With "up" no weight can sit above the rail. Default off, so every earlier rung is unchanged.
STORE_SCALE_UP = os.environ.get("FPG4_STORE_SCALE_UP", "0") == "1"

# THE A/B SWITCHES. L10b asks one question: the ruler loses 2.09 points in the integer path. Which half of
# the path loses them, the STEP (the move of the weight) or the INJECTION (the momentum correction)? Both
# switches are on by default, so every earlier rung is unchanged. Turning one off puts the float rule back
# for that half and nothing else.
IU_STEP = os.environ.get("FPG4_IU_STEP", "1") == "1"
IU_INJ = os.environ.get("FPG4_IU_INJ", "1") == "1"
STORE_SCALE_RULE = "up" if STORE_SCALE_UP else "nearest"

FWD_PAYLOAD = os.environ.get("FPG4_FWD_PAYLOAD", "sr")
assert FWD_PAYLOAD in ("sr", "rtn"), f"unknown forward payload {FWD_PAYLOAD}, choose sr or rtn"
# The master weight. Rungs L3, L4 and L5 keep a float32 copy of every weight and Adam moves that copy; the
# FP4 store is rebuilt from it every step. That copy is the master, and the whole point of the engine is that
# it does not exist: the fabric owns the weights and they live only as FP4 codes.
#
#   float   the float32 master of L3, L4 and L5. The default, and bit-identical to every stored run
#   none    L6a. No master. Adam's m and v stay float32, but the weight it moves IS the decoded store, so an
#           update smaller than one grid step is lost
#   f32     L6b. A float32 rounding residual per weight. The update is added to the residual, the residual is
#           added to the stored weight, and whatever the store cannot hold stays in the residual for next step
#   fp4     L6c. The same residual, stored itself on the FP4 grid with one 8-bit scale per block of 16
#   srfp4   L6e. The residual of L6c and the drawn code of L6d at the same time. The store draws its code, so
#           the update keeps its mean, and the residual keeps the leftover on the FP4 grid, so the leftover
#           survives the next step. Both projections draw, because a residual rounded to nearest rounds the
#           small leftovers to zero and carries nothing. Two draws, one encoder, one extra 4-bit word per weight
#   sr      L6d. No residual. The store encoder draws the payload code instead of taking the nearest one, so
#           an update the grid cannot hold is kept in expectation and nothing is stored. This is the arm that
#           costs nothing: the scale is chosen by the same path (quantize_blocks_sr calls quantize_blocks for
#           the scale and draws only the payload index), the adder and the comparator tree are the same, and
#           the only extra part is the addend mux that ADR-034 already put in front of the truncation
#
# The store is one 1D block per 16 weights along axis 0, one scale per block, and the scale is rounded to the
# nearest table entry. That is the forward configuration (ADR-032, ADR-034), so the store the optimizer writes
# is exactly the store the forward GEMMs read. The backward pass still re-encodes the weights into 16 by 16
# tiles with the rounded-up scale, as it does in L5, so the arms stay comparable with L5.
MASTER = os.environ.get("FPG4_MASTER", "float")
assert MASTER in ("float", "none", "f32", "fp4", "sr", "srfp4", "rtnsr", "srf32", "eco", "ecosr"), (
    f"unknown master {MASTER}, choose float, none, f32, fp4, sr, srfp4, rtnsr, srf32, eco or ecosr")
# L7. Error compensation carries the part of a step that the grid could not hold, and it carries it inside the
# momentum, so it needs no extra tensor. ADR-036, and arXiv 2601.22101v1 Algorithm 3 line 7.
ECO = MASTER in ("eco", "ecosr")
# The injection must use the same four constants that model.adam uses. Reading them from its signature means a
# change there cannot silently desynchronise the rule.
_ADAM = inspect.signature(adam).parameters
ADAM_LR, ADAM_B1, ADAM_B2, ADAM_EPS = (_ADAM[k].default for k in ("lr", "beta1", "beta2", "eps"))
# L7b. The optimizer state is stored, so it has a width. 0 means float32 and is the L7a control.
M_BITS = int(os.environ.get("FPG4_M_BITS", "0"))
V_BITS = int(os.environ.get("FPG4_V_BITS", "0"))
assert M_BITS in (0, 4, 8, 16) and V_BITS in (0, 4, 8, 16), f"bits must be 0, 4, 8 or 16, got {M_BITS}, {V_BITS}"
# L7c, ADR-037: the second moment on a logarithmic grid. V_LOG is "code_bits:step_in_octaves", for example
# "7:0.5" means 7 bits of offset at half an octave per code below a shared block exponent. Empty means the
# linear grid of L7b, which is kept so the two formats can be compared on the same code.
V_LOG = os.environ.get("FPG4_V_LOG", "") or None
if V_LOG:
    _cd, _st = V_LOG.split(":")
    V_LOG = (int(_cd), float(_st))
    assert 0 == V_BITS, "FPG4_V_LOG replaces FPG4_V_BITS, set V_BITS to 0"
    assert 2 <= V_LOG[0] <= 8, f"code bits out of range: {V_LOG[0]}"
# L7d, decision 2 of 24 November: store 1/sqrt(v) on the logarithmic grid instead of v. The span halves, so the
# same coverage needs one bit less, and the decode becomes a pure barrel shift with no multiply by 1/sqrt(2) on
# odd exponents. "5:1.0" means 5 offset bits at one octave per code, so 5.5 bits per weight against 7.5 for log7.
# This is INERT unless the caller sets FPG4_V_LOG_R, so every earlier rung reads the same code path it did.
V_LOG_R = os.environ.get("FPG4_V_LOG_R", "") or None
if V_LOG_R:
    _cd, _st = V_LOG_R.split(":")
    V_LOG_R = (int(_cd), float(_st))
    assert V_BITS == 0 and V_LOG is None, "FPG4_V_LOG_R replaces the other two v formats, set them to 0"
    assert 2 <= V_LOG_R[0] <= 8, f"code bits out of range: {V_LOG_R[0]}"
# L8, docs/experiment_L8.md: the rotation. A rotation of the contraction axis is exact when BOTH operands of a
# GEMM are rotated by the same orthogonal matrix, because (X A)(A^T W) = X W. What changes is only what the
# quantizer sees: one large value can no longer sit alone in a block of 16 and raise its scale.
#   "0"  no rotation, and every earlier rung runs exactly as it did
#   "w"  the weight-gradient operands, rotated along the BATCH axis, which is the axis that GEMM contracts over.
#        This is the placement with published evidence: arXiv 2509.25149v2 rotates the weight-gradient operands
#        only, says fprop and dgrad rotations "enlarge transform inconsistency", and finds d = 16 the best point
#   "wf" the weight-gradient operands plus the forward activation, rotated along the CONTRACTION axis K
# FPG4_HAD_SIGN=0 selects a plain Hadamard, so the random sign vector can be measured on its own
HAD = os.environ.get("FPG4_HAD", "0")
# "f" is the forward placement on its own, added 2026-11-26. Arm `had2` measured the two placements
# together and no arm separated them, so `f` is the arm that says whether the butterfly pays by itself.
assert HAD in ("0", "w", "wf", "f"), f"FPG4_HAD must be 0, w, wf or f, got {HAD}"
HAD_W = HAD in ("w", "wf")      # stage 1: the weight-gradient operands, along the batch axis
HAD_F = HAD in ("wf", "f")      # stage 2: the forward activation, along the contraction axis K
HAD_SIGN = os.environ.get("FPG4_HAD_SIGN", "1") != "0"
# L10a: the source of every uniform draw that a quantizer consumes. "pcg" is numpy and is inert, so
# every rung before L10 reads the same numbers. The others are shift registers, see python/bitsrng.py.
RNG_MODE = os.environ.get("FPG4_RNG", "pcg")
assert RNG_MODE in _bits.MODES, f"unknown FPG4_RNG {RNG_MODE}, choose one of {_bits.MODES}"
# L10b: the optimizer update in integer arithmetic. Off by default, so every rung before L10b reads the
# same float path it did. FRAC and E_MAX are datapath PARAMETERS, see docs/experiment_L10b.md section 10.
INTUPD = os.environ.get("FPG4_INTUPD", "0") != "0"
FRAC = int(os.environ.get("FPG4_FRAC", "14"))
E_MAX = float(os.environ.get("FPG4_EMAX", "24"))
# One fixed matrix per run, so both machines and every arm see the same one. A random sign vector is what makes
# a single large value impossible to line up with one output, and in hardware it is a sign flip on the first
# butterfly stage, so it costs nothing.
_A = np.ones((1, 1))                                 # the Sylvester construction, four doublings of a 1 by 1
for _i in range(4):
    _A = np.block([[_A, _A], [_A, -_A]])
_A = _A / 4.0                                        # 4 = sqrt(16), so _A is orthogonal
if HAD_SIGN:
    _A = _A * np.random.default_rng(20261124).choice([-1.0, 1.0], 16)   # one sign per column
assert np.allclose(_A @ _A.T, np.eye(16)), "the rotation matrix is not orthogonal"


def hadamard_axis0(T):
    """Rotate blocks of 16 ROWS of T. This is the index space that a weight-gradient GEMM contracts over.

    Only whole blocks are rotated. A tail shorter than 16 rows is left alone, and that is exact, because the
    sum over the batch splits into blocks: transforming a subset of the blocks cannot change the total.
    """
    n = (T.shape[0] // 16) * 16
    out = T.copy()
    if n:
        head = T[:n].reshape(n // 16, 16, T.shape[1])
        out[:n] = np.einsum("ij,bjm->bim", _A, head).reshape(n, T.shape[1])
    return out


def hadamard_axis1(T):
    """Rotate blocks of 16 COLUMNS of T. This is the index space that a forward GEMM contracts over, K.

    Each block of 16 is multiplied on the right by the matrix: out = T * _A.
    """
    m = (T.shape[1] // 16) * 16
    out = T.copy()
    if m:
        head = T[:, :m].reshape(T.shape[0], m // 16, 16)
        out[:, :m] = np.einsum("bmi,ij->bmj", head, _A).reshape(T.shape[0], m)
    return out


def hadamard_axis1_T(T):
    """The way BACK through the same rotation, for a gradient that arrives in the rotated basis.

    If the forward does out = T * _A, then the gradient with respect to T is g * _A^T. This is not `_A` itself:
    the matrix is orthogonal but it is not symmetric, because the random sign vector sits on the left of a
    symmetric Hadamard. Using `_A` here instead of `_A^T` is exactly the fault that L8 arm `had2` shipped with.
    """
    m = (T.shape[1] // 16) * 16
    out = T.copy()
    if m:
        head = T[:, :m].reshape(T.shape[0], m // 16, 16)
        out[:, :m] = np.einsum("bmi,ji->bmj", head, _A).reshape(T.shape[0], m)
    return out


STATE_Q = M_BITS > 0 or V_BITS > 0 or V_LOG is not None or V_LOG_R is not None
# L9, docs/experiment_L9.md: the optimizer rule. "adam" is the L7c path and must stay bit identical, so a rule
# is built only when the caller asks for a different one. FPG4_LR overrides the learning rate, and the value per
# rule is measured, never assumed: see LR in python/runs_l9.py.
OPT = os.environ.get("FPG4_OPT", "adam")
LR_OVERRIDE = float(os.environ.get("FPG4_LR", "0") or 0) or None
assert OPT in ("adam", "sgd", "sgdm", "lion", "muon", "adafactor"), f"unknown optimizer {OPT}"
# The probe of docs/experiment_L7b.md section 6 records how big the injected term is against the block maximum
# of m. It is off unless the caller asks for it, so a normal run pays nothing.
ECO_TEL = [] if os.environ.get("FPG4_ECO_TEL") else None
assert MASTER == "float" or FWD != "float", "a run without a float master needs a forward pass that reads the store"
# A run of a different length is a probe, not a rung, so it gets its own directory and its own figure.
# MNIST has 4,690 steps in ten epochs and MNIST-1D has 31,250, and the collapse may simply need more
# steps than MNIST has. This argument measures that.
EPOCHS = int(sys.argv[6]) if len(sys.argv) > 6 else 10
TAG = (("" if WIDTH == 16 else f"_w{WIDTH}") + ("" if EPOCHS == 10 else f"_e{EPOCHS}")
       + ("" if not STORE_SCALE_UP else "_sup")
       + ("" if os.environ.get("FPG4_INJ_BOUND", "2.0") == "2.0" else "_b" + os.environ["FPG4_INJ_BOUND"])
       + ("" if IU_STEP else "_s0") + ("" if IU_INJ else "_i0")
       + ("" if TILE == 0 else f"_t{TILE}") + ("" if FWD == "float" else f"_f{FWD}")
       + ("" if FWD_PAYLOAD == "sr" else f"_p{FWD_PAYLOAD}")
       + ("" if MASTER == "float" else f"_m{MASTER}")
       + ("" if OPT == "adam" else f"_opt{OPT}")
       + ("" if HAD == "0" else f"_had{HAD}{'' if HAD_SIGN else 'n'}")
       + ("" if RNG_MODE == "pcg" else f"_rng{RNG_MODE}")
       + ("" if not INTUPD else f"_intu{FRAC}")
       + ((f"_mb{M_BITS}_vlog{V_LOG[0]}s{str(V_LOG[1]).replace('.', '')}" if V_LOG
           else f"_mb{M_BITS}_vlogr{V_LOG_R[0]}s{str(V_LOG_R[1]).replace('.', '')}" if V_LOG_R
           else f"_mb{M_BITS}_vb{V_BITS}") if STATE_Q else ""))
OUT = os.path.join(HERE, "..", "out", f"{RUNG.lower()}{TAG}", DATASET)

# The fifth argument runs only the named cells, for example "DAW" or "D,DAW". Without it, all three
# run. A cell that is named here is the only one drawn, so the figure states which cells it holds.
CELL_FILTER = sys.argv[5] if len(sys.argv) > 5 else ""
if CELL_FILTER:
    wanted = {f"{RUNG}-{k.strip().upper()}" for k in CELL_FILTER.split(",")}
    unknown = wanted - set(CELLS)
    assert not unknown, f"unknown cell {unknown}, choose from {list(CELLS)}"
    CELLS = {k: v for k, v in CELLS.items() if k in wanted}


def result_path(cell, config, seed):
    return os.path.join(OUT, f"{cell}_{config}_seed{seed}.json")


def quantize_batch(T, table, rule, rng=None):
    """Round a tensor of shape (batch, features) to FP4, with one 8-bit scale per 16 samples.

    The weight-gradient GEMM sums over the batch, so the block runs along the batch. T is cut into
    (batch / 16, 16, features) and then transposed to (batch / 16, features, 16), which is the
    (rows, blocks, 16) layout that quant.quantize_blocks expects: one "row" is one block of samples,
    one "block" is one feature column.

    Returns (Tq, idx, blocks). idx is (batch / 16, features, 16) and holds the payload code of every
    value. blocks is the same shape and holds the input, so the vanished share can be counted.
    """
    n, K = T.shape
    if n % BLOCK != 0:
        raise ValueError(f"batch must be a multiple of {BLOCK}, got {n}")
    blocks = np.ascontiguousarray(T.reshape(n // BLOCK, BLOCK, K).transpose(0, 2, 1))
    quant = q.quantize_blocks if rng is None else (lambda B, t, r: q.quantize_blocks_sr(B, t, r, rng))
    Tq, _, idx, _, _ = quant(blocks, table, rule)
    return Tq.transpose(0, 2, 1).reshape(n, K), idx, blocks


def quantize_tile(T, table, rule, rng=None, tile=16, scale_rounding=None):
    """Round T to FP4 with one 8-bit scale per 16 by 16 tile. Both axes are padded with zeros.

    Why the square tile is the cheaper shape: the two GEMMs of the backward pass reduce over different
    axes. dW = A.T @ dZ reduces over the batch, so a block along the batch suits it. dA = dZ @ W.T reduces
    over the features, so a block along the features suits that one. A 1D block holds one axis, so cell
    DAW must round dZ twice and keep two copies. A 16 by 16 tile holds both axes at once, so ONE rounded
    copy serves both GEMMs and there is no second rounding.

    Padding. A tensor whose side is not a multiple of 16 is padded with zeros to the next multiple. A zero
    never raises the tile maximum, so the scale of the tile still belongs to the real values. A padded
    value decodes to zero, so a padded product adds nothing to either GEMM. The class layer is the case:
    at width 64 W3 is 64 by 10 and dZ3 is batch by 10. Both pad to 16 columns, the top 10 columns carry
    the signal, and the 6 padded columns are zero.

    Returns (Tq, idx, blocks) in the shape of T. blocks is (tiles, 256) and idx holds the payload code of
    every value, so the telemetry can count how many values send no update.
    """
    assert tile > 0, f"tile must be positive, got {tile}"
    n, K = T.shape
    npad = -(-n // tile) * tile
    kpad = -(-K // tile) * tile
    padded = np.zeros((npad, kpad), dtype=T.dtype)
    padded[:n, :K] = T
    # One tile is one block of 256 values, laid out as the (rows, blocks, values) shape that
    # quant.quantize_blocks expects. A tile of 16 by 16 flattened this way keeps each tile contiguous.
    blocks = np.ascontiguousarray(padded.reshape(npad // tile, tile, kpad // tile, tile)
                                  .transpose(0, 2, 1, 3).reshape(-1, tile * tile))
    if rng is None:
        quant = lambda B, t, r: q.quantize_blocks(B, t, r, scale_rounding=scale_rounding)
    else:
        quant = lambda B, t, r: q.quantize_blocks_sr(B, t, r, rng, scale_rounding=scale_rounding)
    # quant.quantize_blocks wants (rows, blocks, values), so the whole tile is one block with the middle
    # axis of length one. Nothing in the block code assumes 16 values, it reduces over the last axis.
    Th, _, idx, _, _ = quant(blocks[:, None, :], table, rule)
    out = Th.reshape(npad // tile, kpad // tile, tile, tile).transpose(0, 2, 1, 3).reshape(npad, kpad)
    return out[:n, :K], idx[:, 0, :], blocks


def quantize_axis(T, axis, table, rule, rng=None, scale_rounding=None):
    """Round T to FP4 with one 8-bit scale per 16 values along `axis`, padding the axis to 16.

    The block must lie along the axis the GEMM sums over, so the axis is the argument. When that axis is
    shorter than 16, the block is filled with zeros. The zero fill does not change the block maximum, so
    the scale belongs to the real values only, and the padded products add nothing to the block sum.
    Layer 3 is the case: the gradient-down GEMM sums over 10 outputs, so its blocks hold 10 values and 6
    zeros. That is the shape the fabric runs, so the padding is here and not a special case.

    rng is None for round to nearest and a numpy Generator for stochastic rounding. That is the only
    difference between rung L3 and rung L4.

    Returns (Tq, idx, blocks) with Tq in the layout of T.
    """
    n = T.shape[axis]
    move = np.moveaxis(T, axis, -1)                       # (..., n)
    lead = move.shape[:-1]
    padded = -(-n // BLOCK) * BLOCK
    if padded != n:
        z = np.zeros(lead + (padded,), dtype=move.dtype)
        z[..., :n] = move
        move = z
    nb = padded // BLOCK
    blocks = np.ascontiguousarray(move.reshape(-1, nb, BLOCK))   # (rows, blocks, 16)
    if rng is None:
        quant = lambda B, t, r: q.quantize_blocks(B, t, r, scale_rounding=scale_rounding)
    else:
        quant = lambda B, t, r: q.quantize_blocks_sr(B, t, r, rng, scale_rounding=scale_rounding)
    Tq, _, idx, _, _ = quant(blocks, table, rule)
    out = Tq.reshape(lead + (padded,))[..., :n]
    return np.moveaxis(out, -1, axis), idx, blocks


def quantize_axis_n(T, axis, table, rule, name, rng=None, scale_rounding=None):
    """quantize_axis, with the name of the operand carried through to a probe.

    A probe must know which operand it is looking at. The shape cannot say: at width 16 a weight is
    small and a delta is (128, small), so the row count tells them apart, but at width 64 a delta is
    (128, 10) and W3 is (64, 10). One has 128 rows and one has 64, and a two-copy delta of the batch
    axis has 64 as well. So the name is passed, and nothing is inferred from a shape.
    """
    return quantize_axis(T, axis, table, rule, rng, scale_rounding)


def vanished(blocks, idx):
    """Share of non-zero values whose payload code is 0. Those values send no update in that step."""
    nz = blocks != 0
    return float(np.mean(idx[nz] == 0)) if nz.any() else 0.0


def _cos(u, v):
    nu, nv = np.linalg.norm(u), np.linalg.norm(v)
    return float(np.sum(u * v) / (nu * nv)) if nu > 0 and nv > 0 else float("nan")


def backward_l3(p, y, cache, table, rule, round_acts, round_weights, telemetry=False, rng=None):
    """The backward pass of L3. Returns grads, and a record when telemetry is True.

    What is rounded, and what is not:

        dZ3          rounded -> dW3 = A2.T @ dZ3
        dA2 = dZ3 @ W3.T        float. This is the gradient-down GEMM, rung L5
        dZ2          rounded -> dW2 = A1.T @ dZ2
        dA1 = dZ2 @ W2.T        float
        dZ1          rounded -> dW1 = X.T @ dZ1
        dA2 = dZ3 @ W3.T and dA1 = dZ2 @ W2.T
                     in cell L3-DAW both operands are rounded along N, the axis those GEMMs sum over.
                     dZ is then rounded TWICE in one step: once along the batch for dW, once along N for
                     dA. One scale per 16 values cannot serve two axes, so a 1D format needs two copies
                     of dZ. That is the second rounding, and L3-DAW pays it
        A2, A1, X    rounded in cells L3-DA and L3-DAW
        W2, W3       rounded in cell L3-DAW only, along N, and used only in the gradient-down GEMM. The
                     forward pass keeps the float weight, so L3-DAW has a float forward and a fully FP4
                     backward
        bias grads   float. They are sums of dZ, not GEMM operands

    The float gradient is computed in the same call when telemetry is True, so the cosine against it
    measures the rounding of one step and nothing else.
    """
    Y = onehot(y)
    X, Z1, A1, Z2, A2, P = cache["X"], cache["Z1"], cache["A1"], cache["Z2"], cache["A2"], cache["P"]
    B = y.shape[0]
    rec = {"vanished": {}, "cos": {}, "sqnr": {}} if telemetry else None

    # One rounded copy of a tensor, in whichever block shape this run uses. With TILE = 0 the block holds
    # one axis and the axis is the argument. With TILE = 16 the tile holds both axes, so the copy is stored
    # in `pre` and reused by the weight-gradient GEMM below instead of being rounded a second time.
    def rnd(T, axis, name):
        if TILE:
            return quantize_tile(T, table, rule, rng)
        return quantize_axis_n(T, axis, table, rule, name, rng)

    pre = {}
    dZ3 = (P - Y) / B
    # The gradient-down path. In L3-DAW it uses dZ and W rounded along N, the axis of that GEMM.
    if round_weights:
        q3n, i3, b3 = rnd(dZ3, 1, "dZ3")
        dA2 = q3n @ rnd(p["W3"], 1, "W3")[0].T
        if TILE:
            pre["dZ3"] = (q3n, i3, b3)        # the tile already serves both axes: one rounding, not two
        if telemetry:
            k = "dZ3" if TILE else "dZ3 along N"
            rec["vanished"][k] = vanished(b3, i3)
            rec["sqnr"][k] = q.sqnr(dZ3, q3n)
    else:
        dA2 = dZ3 @ p["W3"].T                  # float, before any rounding
    # L8 stage 2, the correction. `dA2` is the gradient with respect to the ROTATED activation, because the
    # rotated tensor is what entered the next layer. `Z2` is not rotated. Multiplying one against the
    # derivative of the other mixes two bases, so the rotation is undone first. Without this line the arm
    # trains against a wrong gradient: measured 102% and 113% error on W2 and W1 against finite differences.
    dZ2 = (hadamard_axis1_T(dA2) if HAD_F else dA2) * relu_derivative(Z2)
    if round_weights:
        q2n, i2, b2 = rnd(dZ2, 1, "dZ2")
        dA1 = q2n @ rnd(p["W2"], 1, "W2")[0].T
        if TILE:
            pre["dZ2"] = (q2n, i2, b2)
        if telemetry:
            k = "dZ2" if TILE else "dZ2 along N"
            rec["vanished"][k] = vanished(b2, i2)
            rec["sqnr"][k] = q.sqnr(dZ2, q2n)
    else:
        dA1 = dZ2 @ p["W2"].T
    dZ1 = (hadamard_axis1_T(dA1) if HAD_F else dA1) * relu_derivative(Z1)
    float_d = {"dZ3": dZ3, "dZ2": dZ2, "dZ1": dZ1}
    float_a = {"A2": A2, "A1": A1, "X": X}

    qd, qa = {}, {}
    for name, T in float_d.items():
        # L8 stage 1. The weight-gradient GEMM contracts over the batch, so the delta is rotated along the
        # batch axis here. The tile reuse in `pre` is a copy rounded for the gradient-down GEMM, which contracts
        # over N, so with the rotation on it can no longer serve both GEMMs: the rotated delta is a second
        # rounding of the same tensor. That cost is real and it is charged to the encoder, not hidden.
        if HAD_W:
            T = hadamard_axis0(T)
        if name in pre and not HAD_W:
            qd[name], idx, blocks = pre[name]
        elif TILE:
            qd[name], idx, blocks = quantize_tile(T, table, rule, rng)
        else:
            qd[name], idx, blocks = quantize_batch(T, table, rule, rng)
        if telemetry:
            rec["vanished"][name] = vanished(blocks, idx)
            rec["sqnr"][name] = q.sqnr(T, qd[name])
    if round_acts:
        for name, T in float_a.items():
            if HAD_W:
                T = hadamard_axis0(T)
            if TILE:
                qa[name], idx, blocks = quantize_tile(T, table, rule, rng)
            else:
                qa[name], idx, blocks = quantize_batch(T, table, rule, rng)
            if telemetry:
                rec["vanished"][name] = vanished(blocks, idx)
                rec["sqnr"][name] = q.sqnr(T, qa[name])

    lhs_a2 = qa["A2"] if round_acts else A2
    lhs_a1 = qa["A1"] if round_acts else A1
    lhs_x = qa["X"] if round_acts else X
    grads = {
        "W3": lhs_a2.T @ qd["dZ3"],
        "b3": np.sum(dZ3, axis=0),
        "W2": lhs_a1.T @ qd["dZ2"],
        "b2": np.sum(dZ2, axis=0),
        "W1": lhs_x.T @ qd["dZ1"],
        "b1": np.sum(dZ1, axis=0),
    }
    if telemetry:
        # The float gradient of the same step, from the same cache. Only the cosine is needed.
        fg = {"W3": A2.T @ dZ3, "W2": A1.T @ dZ2, "W1": X.T @ dZ1}
        for k in WEIGHTS:
            rec["cos"][k] = _cos(grads[k], fg[k])
        if round_weights:
            # The two gradient-down tensors against the float ones: the error of the only part of the
            # backward pass that L3-DA never rounded.
            rec["cos"]["dA2"] = _cos(dA2, dZ3 @ p["W3"].T)
            rec["cos"]["dA1"] = _cos(dA1, dZ2 @ p["W2"].T)
    return grads, rec


def quant_state_log_r(T, codes_bits, step):
    """Store the RECIPROCAL SQUARE ROOT of the second moment on the same logarithmic grid (L7d, decision 2).

    Why. The Adam step multiplies by `1/sqrt(v)`. Storing `v` means the datapath computes `2 ** (-e/2)`, and a
    half exponent cannot be a plain shift, so it needs one multiply by 1/sqrt(2) whenever `e` is odd. Storing
    `r = 1/sqrt(v)` makes `e` itself the shift amount, so the multiplier leaves the datapath entirely.

    The span halves, because log2(r) = -log2(v)/2. Measured on real `v` inside blocks of 16, W1 spans 41.23
    octaves and its reciprocal root spans 20.6, so 5 offset bits at ONE octave cover it with 9 octaves to spare.
    That is 5 bits per weight instead of 7 at half an octave.

    Fidelity is the thing being tested, not the coverage. A step of `s` octaves on `r` puts the step size on a
    grid of relative width `2 ** (s/2)`, so one octave is 41%, half an octave is 19%, a quarter is 9.1%. The last
    of those is the 9.1% of `log7`, which measured 87.08 on the ruler, so `r7` is the control that proves this
    rewrite is faithful.

    Implementation note. This reuses `quant_state_log` on `r` rather than copying it, because that function is
    already tested to 14 checks. An entry whose `v` is exactly zero is held out and put back as zero, because
    `1/sqrt(0)` is infinite and would poison the block maximum.
    """
    z = T == 0
    safe = np.where(z, 1.0, T)
    r = 1.0 / np.sqrt(safe)
    rq = quant_state_log(r, codes_bits, step)
    out = np.where(z, 0.0, 1.0 / (rq * rq))
    return out.astype(T.dtype, copy=False)


def quant_state_log(T, codes_bits, step):
    """Store a NON-NEGATIVE optimizer tensor on a logarithmic grid: one shared exponent per block of 16.

    Why this exists (ADR-037). The second moment v of Adam is a squared gradient, so inside one block of 16
    it spans up to 41 octaves, measured. A linear grid anchored at the block maximum needs 41 bits to resolve
    that, and at 16 bits 57.6% of W1 rounds to zero. When v is zero, Adam divides by eps alone and the step
    becomes 1e8 times too large, which is the cliff that killed L7b.

    The format. Per block of 16 the base exponent `E = ceil(log2(amax))` is stored as an 8-bit exponent, which
    is a power of two and needs no mantissa. Per value a `code_bits` offset counts DOWN from E in steps of
    `step` octaves, so the value decodes to `2**(E - (c-1)*step)`. Code 0 is reserved for v exactly zero, and
    no other code can decode to zero, so the hazard is structurally impossible.

    Rounding. The nearest code, so the relative error on v is at most `2**(step/2) - 1`, which is 18.9% at a
    half octave and 9.1% at a quarter. On the step size, which goes as 1/sqrt(v), the error is half of that,
    so 9.1% and 4.4%. That is the price of the format and it is a deviation from Adam: the effective learning
    rate per weight moves on a multiplicative grid instead of a continuum.

    Datapath. `1/sqrt(v)` becomes `2**(-(E-(c-1)step)/2)`, which is a shift of the exponent field plus at most
    one multiply by 1/sqrt(2) when the shifted exponent is odd. The square root leaves the datapath.
    """
    if not codes_bits:
        return T
    rows, cols = T.shape
    assert rows % 16 == 0, f"a block of 16 along axis 0 needs rows divisible by 16, got {rows}"
    assert np.all(T >= 0), "the second moment is never negative"
    B = T.reshape(rows // 16, 16, cols).astype(np.float64)
    amax = B.max(axis=1, keepdims=True)
    pos = B > 0                                                 # the exact zeros keep code 0
    top = 2 ** codes_bits - 1                                   # code 0 belongs to v = 0
    E = np.zeros_like(amax)
    nz = amax > 0
    E[nz] = np.ceil(np.log2(amax[nz]))                          # the grid top sits at or above the maximum
    with np.errstate(divide="ignore", invalid="ignore"):
        c = np.rint((E - np.log2(np.where(pos, B, 1.0))) / step) + 1
    c = np.where(pos, np.clip(c, 1, top), 0)                    # clipping only ever rounds v UP, never down
    out = np.where(c > 0, np.exp2(E - (c - 1) * step), 0.0)
    return out.reshape(rows, cols).astype(T.dtype, copy=False)


def quant_state(T, bits):
    """Store an optimizer tensor at `bits` per value: blocks of 16 along axis 0, one scale per block.

    `levels = 2**(bits-1)` positive levels, and the step is `amax/(levels-1)`, so the largest magnitude in a
    block maps exactly onto the top code and nothing can clip. Resolution is `amax/(levels-1)`: 1/7 of the
    block maximum at 4 bits, 1/127 at 8, 1/32767 at 16. Rounding is half to even. A block whose maximum is
    zero stays zero. `bits = 0` returns the tensor untouched, which is float32.

    The block is 16 rows of one column, the same blocking the weight store uses, so the encoder is the same
    shape of thing. The payload grid is uniform rather than E2M1 because optimizer values are near Gaussian.
    """
    if not bits:
        return T
    rows, cols = T.shape
    assert rows % 16 == 0, f"a block of 16 along axis 0 needs rows divisible by 16, got {rows}"
    levels = 2 ** (bits - 1)
    B = T.reshape(rows // 16, 16, cols)
    amax = np.abs(B).max(axis=1, keepdims=True)                      # (rows/16, 1, cols)
    step = np.where(amax > 0, amax / (levels - 1), 1.0)               # 1.0 is a dummy, masked out below
    q = np.clip(np.rint(B / step), -(levels - 1), levels - 1)
    out = np.where(amax > 0, q * step, 0.0)
    return out.reshape(rows, cols).astype(T.dtype, copy=False)


def train_l3(seed, epochs, batch_size, X, y, X_test, y_test, config, cell, verbose=False):
    table, rule = CONFIGS[config]
    round_acts, round_weights = CELLS[cell]
    # srng is the stochastic rounding generator. It is separate from the shuffle generator so that the
    # shuffle order of a seed does not change when the rounding rule changes. That keeps L3 and L4 paired:
    # the same seed sees the same batches in the same order, and only the rounding differs.
    srng = _bits.make_rng([seed, 1], RNG_MODE) if ROUNDING == "sr" else None
    rng = np.random.default_rng(seed)
    p = init_params(seed, dtype=DTYPE, width=WIDTH)
    m = {k: np.zeros_like(v) for k, v in p.items()}
    v = {k: np.zeros_like(v) for k, v in p.items()}
    # L9: one object owns the state when a rule other than Adam is asked for. With OPT == "adam" and no learning
    # rate override this stays None, and the L7c line below it runs unchanged.
    opt = None
    # L10b: the four counters of the integer update. A clamp or a lost step that nobody counts is a lie, so
    # they are summed over the whole run and written into the JSON.
    IU_CNT = {}
    if OPT != "adam":
        import optim as _optim
        opt = _optim.build(OPT, lr=LR_OVERRIDE if LR_OVERRIDE is not None else 1e-3)
    t = 1

    history = {"train_loss": [], "train_acc": [], "test_loss": [], "test_acc": [], "test_acc_q": [],
               "vanished": [], "cos": [], "sqnr": []}
    if INTUPD:
        history["intupd_counters"] = IU_CNT

    # Rung L5 only: the forward pass on the FP4 grid. The weight store holds FP4 codes, so every forward
    # GEMM reads a decoded FP4 weight, and every activation enters its GEMM as FP4 as well. Both operands
    # of all three forward GEMMs are therefore on the grid.
    #
    # The forward block runs along the axis the forward GEMM sums over: the features, which is axis 0 of a
    # weight stored as (in, out) and axis 1 of an activation stored as (batch, features). The tile holds
    # both axes, so it needs no axis argument.
    #
    # The scale rule is the forward rule, the nearest table entry (ADR-032), and it is passed here
    # explicitly. Without it this function would read the environment and would give the forward pass the
    # rounded-up rule that belongs to the backward operands.
    # srng is used only when the forward payload rule is stochastic. With FWD_PAYLOAD = "rtn" the draw
    # is None, which is the round-to-nearest path of the quantizer: no random source, no dither.
    fwd_rng = srng if FWD_PAYLOAD == "sr" else None

    def fwd_weights(P):
        # Without a float master, P is already the decoded store, so re-encoding it would be a second
        # rounding of the same numbers. It reads the store directly instead.
        if MASTER != "float" and FWD == "1d":
            return P
        out = dict(P)
        for k in WEIGHTS:
            if FWD == "tile16":
                out[k] = quantize_tile(P[k], table, rule, fwd_rng, scale_rounding="nearest")[0]
            else:
                out[k] = quantize_axis(P[k], 0, table, rule, fwd_rng, scale_rounding="nearest")[0]
        return out

    def to_store(P, R):
        """Project the weight onto the FP4 store, and keep what the store could not hold.

        One 1D block per 16 weights along axis 0, one 8-bit scale per block, nearest table entry. The weight
        the optimizer moved is P; with a residual the true value is P + R, because R holds what earlier steps
        could not store. The store keeps the nearest representation of that sum, and R becomes the difference
        between the true value and what the store holds.

        Arm fp4 adds one step: the residual is itself projected onto the FP4 grid, with its own block scale.
        A residual is a small number, so its block scale is small too, and the projection keeps only the
        entries that are large enough to reach the first payload code. Most of it becomes zero.

        Two switches, and every arm is one setting of each:
          the store     nearest code (rng None)   or  drawn code (rng given)
          the residual  exact float (r == R)      or  projected onto FP4, nearest or drawn

          none   nearest store, no residual          (loses the update)
          f32    nearest store, exact residual        (a float master under a new name)
          fp4    nearest store, nearest FP4 residual
          sr     drawn store,   no residual
          srfp4  drawn store,   drawn FP4 residual
          rtnsr  nearest store, drawn FP4 residual    no store dither, keeps the leftover
          srf32  drawn store,   exact residual        mechanism probe, needs a float unit
          eco    nearest store, error into momentum   L7: no residual tensor, no extra memory
          ecosr  drawn store,   error into momentum   L7 with the draw kept
        """
        out = {}
        for k in WEIGHTS:
            target = P[k] if R is None else P[k] + R[k]
            stored = quantize_axis_n(target, 0, table, rule, k, rng=store_draw_rng,
                                     scale_rounding=STORE_SCALE_RULE)[0]
            out[k] = stored
            if R is None and ECO:
                # The store lost this much. It is not stored anywhere: the caller adds it to the momentum.
                eco_err[k] = target - stored
            if R is not None:
                r = target - stored
                R[k] = r if MASTER in ("f32", "srf32") else quantize_axis_n(
                    r, 0, table, rule, k, rng=res_draw_rng, scale_rounding="nearest")[0]
        P.update(out)
        return P, R

    def fwd_quant(A):
        # model.forward calls this three times per batch: X, then A1, then A2.
        # L8 stage 2. The rotation goes in BEFORE the quantizer, so the block scale is taken on the rotated
        # values. The return value becomes the next layer's input, so the whole network runs in the rotated
        # basis and there is no inverse rotation anywhere. That is what the hardware does, and it is why one
        # rotation per layer is enough.
        if HAD_F:
            A = hadamard_axis1(A)
        if FWD == "tile16":
            return quantize_tile(A, table, rule, fwd_rng, scale_rounding="nearest")[0], {}
        return quantize_axis(A, 1, table, rule, fwd_rng, scale_rounding="nearest")[0], {}
    # Rung L6 only: the weight store is the only copy. `p` holds the decoded store, so every GEMM reads
    # exactly what the fabric holds, and Adam's step is applied to it through to_store. `res` is the rounding
    # residual, the part of an update the grid could not hold. None means there is no residual, arm none.
    #
    # The projection runs once before the first step, so training starts from the store and not from the float
    # initialisation. That is a real difference from L5 and it belongs to L6: if the weights live only in the
    # store, the first weight the model ever has is the stored one.
    # Arm sr draws its code instead of taking the nearest one. One generator per seed, with a stream tag of
    # 9 so it can never collide with the shuffle stream (tag 0) or the backward rounding stream (tag 1).
    # One generator serves every drawn role, and each role asks for it only when that role is drawn. The call
    # order fixes the stream: for each weight in W1, W2, W3, the store is drawn first, then the residual.
    # Arm rtnsr keeps the store deterministic, so its first draw goes to the W1 residual.
    store_rng = _bits.make_rng([seed, 9], RNG_MODE) if MASTER in ("sr", "srfp4", "srf32", "rtnsr", "ecosr") else None
    store_draw_rng = store_rng if MASTER in ("sr", "srfp4", "srf32", "ecosr") else None   # None = nearest code
    res_draw_rng = store_rng if MASTER in ("srfp4", "rtnsr") else None                    # None = nearest code
    eco_err = {}                       # filled by to_store when ECO is on, consumed by the injection below
    res = None
    if MASTER != "float":
        res = None if MASTER in ("none", "sr", "eco", "ecosr") else {k: np.zeros_like(p[k]) for k in WEIGHTS}
        p, res = to_store(p, res)

    # PROGRESS. A run is tens of minutes and silence is indistinguishable from a hang, so FPG4_PROGRESS=1
    # prints one line per ten steps with the step, the epoch, elapsed time and an estimate of the remainder.
    prog = os.environ.get("FPG4_PROGRESS") == "1"
    total_steps = (X.shape[0] + batch_size - 1) // batch_size
    t0 = time.time()

    for epoch in range(epochs):
        ep = {"vanished": {}, "cos": {}, "sqnr": {}}
        indices = np.arange(X.shape[0])
        rng.shuffle(indices)
        for start in range(0, X.shape[0], batch_size):
            if prog:
                step = start // batch_size + 1
                if step == 1 or step % 10 == 0 or step == total_steps:
                    done = epoch * total_steps + step
                    allsteps = epochs * total_steps
                    el = time.time() - t0
                    eta = el / done * (allsteps - done)
                    print(f"    step {step:3d}/{total_steps} epoch {epoch + 1:2d}/{epochs} "
                          f"elapsed {el:6.1f}s eta {eta:6.1f}s", flush=True)
            batch = indices[start:start + batch_size]
            X_batch, y_batch = X[batch], y[batch]
            # The forward pass. With FWD = "float" this is the float forward of L3 and L4: nothing is
            # quantized and the trailing comment of the original line still holds.
            p_f, hook = (p, None) if FWD == "float" else (fwd_weights(p), fwd_quant)
            P, cache = forward(p_f, X_batch, quant=hook)
            # Telemetry only on the first batch of the epoch, so the epochs are comparable and the
            # cost of the second float gradient stays at one batch per epoch.
            tel = start == 0
            grads, rec = backward_l3(p, y_batch, cache, table, rule, round_acts, round_weights,
                                     telemetry=tel, rng=srng)
            if tel:
                for name in rec["vanished"]:
                    ep["vanished"].setdefault(name, []).append(rec["vanished"][name])
                    ep["sqnr"].setdefault(name, []).append(rec["sqnr"][name])
                for k in rec["cos"]:
                    ep["cos"].setdefault(k, []).append(rec["cos"][k])
            if opt is None and INTUPD:
                # The same three lines `model.adam` runs, then the step in integer arithmetic. The order
                # matters: Adam computes the step from the UPDATED m and v, and so does this.
                # All six parameters, including the three bias vectors, because `model.adam` updates all six.
                for k in p:
                    m[k] = ADAM_B1 * m[k] + (1.0 - ADAM_B1) * grads[k]
                    v[k] = ADAM_B2 * v[k] + (1.0 - ADAM_B2) * grads[k] ** 2
                _c = {}
                if IU_STEP:
                    _sw = _iu.weight_scale(p, table, STORE_SCALE_RULE)
                    _p, _c = _iu.int_step(p, m, v, t, _sw, frac=FRAC, e_max=E_MAX,
                                          lr=ADAM_LR, b1=ADAM_B1, b2=ADAM_B2)
                    p.update(_p)
                # The three bias vectors, 42 values, are not blocked tensors: they are stored at the
                # accumulator width and point. They keep the float step and they are a separate RTL piece.
                for k in list(p.keys()):
                    if p[k].ndim == 1 or not IU_STEP:
                        _mh = m[k] / (1.0 - ADAM_B1 ** t)
                        _vh = v[k] / (1.0 - ADAM_B2 ** t)
                        p[k] = p[k] - ADAM_LR * _mh / (np.sqrt(_vh) + ADAM_EPS)
                for _kk, _vv in _c.items():
                    IU_CNT[_kk] = IU_CNT.get(_kk, 0) + _vv
            elif opt is None:
                p, m, v = adam(p, grads, m, v, t)
            else:
                opt.step(p, grads, t)
            if MASTER != "float":
                # Adam moved the decoded store. Put it back on the grid before the next step, and keep the
                # part that did not fit. This is the whole of L6: the weight has no copy outside the store.
                p, res = to_store(p, res)
            if ECO:
                # L7, arXiv 2601.22101v1 Algorithm 3 line 7:
                #   m += ((1 - beta1**t) / lr) * (1 - 1/beta1) * (sqrt(v / (1 - beta2**t)) + eps) * e
                # `t` is the step counter that model.adam just used, so the bias correction matches.
                # (1 - 1/beta1) is negative because beta1 is below one, and that sign belongs to the rule.
                # The scale is one over Adam's elementwise step size, so the error arrives in the momentum at
                # the size that the next update can apply. No new tensor: m and v already exist.
                if opt is not None:
                    # Every rule that keeps a buffer receives the injection, at the scale that rule needs.
                    opt.inject(eco_err, t)
                    alpha = None
                else:
                    alpha = (1.0 - ADAM_B1 ** t) / ADAM_LR * (1.0 - 1.0 / ADAM_B1)
                _iu_m = None
                if INTUPD and opt is None and IU_INJ:
                    # The injection is a multiply by a per-step constant and a left shift by the same exponent
                    # the step shifts down by, so one decoder serves both directions.
                    _iu_m, _c = _iu.int_inject(m, v, eco_err, t,
                                               _iu.weight_scale(p, table, STORE_SCALE_RULE), frac=FRAC,
                                               e_max=E_MAX, lr=ADAM_LR, b1=ADAM_B1, b2=ADAM_B2)
                    for _kk, _vv in _c.items():
                        IU_CNT[_kk] = IU_CNT.get(_kk, 0) + _vv
                for k in WEIGHTS:
                    m_now = m[k] if opt is None else opt.buffer(k)
                    if m_now is None:
                        continue                      # the rule keeps no buffer, so nothing was injected
                    if opt is None:
                        if _iu_m is not None and k in _iu_m:
                            m[k] = _iu_m[k]
                        else:
                            dm = alpha * (np.sqrt(v[k] / (1.0 - ADAM_B2 ** t)) + ADAM_EPS) * eco_err[k]
                            m[k] = m[k] + dm
                    else:
                        dm = eco_err[k] / (1.0 - opt.b1)   # the unit-scale rule, see optim.Base.inject
                    if ECO_TEL is not None:
                        # The ratio the format cares about is against the block maximum, not the tensor
                        # maximum, because the scale is per block of 16 rows.
                        # An entry with no error has nothing to inject: its gradient is zero, so m and v are
                        # zero and the step is zero. That is 14% of W1, because the border pixels of MNIST are
                        # always zero. Such an entry cannot be "destroyed by the quantizer", so it is left out
                        # as NaN, together with every entry in a block whose m is identically zero.
                        A = np.abs(m_now).reshape(-1, 16, m_now.shape[1]).max(axis=1, keepdims=True)
                        live = (A > 0) & (eco_err[k].reshape(A.shape[0], 16, -1) != 0)
                        with np.errstate(divide="ignore", invalid="ignore"):
                            r = np.where(live, np.abs(dm).reshape(A.shape[0], 16, -1) / A, np.nan)
                        ECO_TEL.append((k, float(np.nanmedian(r)), float(np.nanpercentile(r, 5)),
                                        int(np.isnan(r).sum()), r.size))
            if STATE_Q:
                # L7b: the state is stored, so every write goes through its quantizer. This runs after the
                # injection, so the injected term is subject to the same width as everything else in m.
                if opt is not None:
                    opt.quantize(M_BITS, V_LOG, V_BITS)
                else:
                    for k in WEIGHTS:
                        if M_BITS:
                            m[k] = quant_state(m[k], M_BITS)
                        if V_LOG_R:
                            v[k] = quant_state_log_r(v[k], V_LOG_R[0], V_LOG_R[1])
                        elif V_LOG:
                            v[k] = quant_state_log(v[k], V_LOG[0], V_LOG[1])
                        elif V_BITS:
                            v[k] = quant_state(v[k], V_BITS)
            t += 1
        train_loss, train_acc = evaluate(p, X, y)
        test_loss, test_acc = evaluate(p, X_test, y_test)
        # The accuracies are stored as percentages, the same unit as l2_sweep and block_sweep.
        history["train_loss"].append(float(train_loss))
        history["train_acc"].append(100.0 * float(train_acc))
        history["test_loss"].append(float(test_loss))
        history["test_acc"].append(100.0 * float(test_acc))
        # The deployed number. test_acc evaluates the float master with float activations, so it can be
        # compared with L0, L3 and L4. test_acc_q runs the model the way the fabric will run it at
        # inference: FP4 weights in the store, FP4 activations, one scale per block.
        if FWD == "float":
            history["test_acc_q"].append(float("nan"))
        else:
            _, acc_q = evaluate(fwd_weights(p), X_test, y_test, quant=fwd_quant)
            history["test_acc_q"].append(100.0 * float(acc_q))
        history["vanished"].append({k: float(np.mean(v_)) for k, v_ in ep["vanished"].items() if v_})
        history["cos"].append({k: float(np.mean(v_)) for k, v_ in ep["cos"].items() if v_})
        history["sqnr"].append({k: float(np.mean(v_)) for k, v_ in ep["sqnr"].items() if v_})
        if verbose:
            c = history["cos"][-1]
            print(f"{epoch:2d} loss {train_loss:.4f} test {test_loss:.4f} {100 * test_acc:6.2f} "
                  f"cos {c.get('W1', float('nan')):.4f} {c.get('W2', float('nan')):.4f} "
                  f"{c.get('W3', float('nan')):.4f} dA {c.get('dA2', float('nan')):.4f} "
                  f"{c.get('dA1', float('nan')):.4f}", flush=True)
    if INTUPD:
        history["intupd_counters"] = dict(IU_CNT)
    return p, history


def run_cell(cell, config, seed, data, X_test, y_test):
    path = result_path(cell, config, seed)
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    print(f"  {cell} {config} seed {seed}: training", flush=True)
    p, history = train_l3(seed, EPOCHS, BATCH, data[0], data[1], X_test, y_test, config, cell,
                          verbose=os.environ.get("FPG4_PROGRESS") == "1")
    obj = {"cell": cell, "config": config, "seed": seed, "width": WIDTH, "tile": TILE, "fwd": FWD,
           "fwd_payload": FWD_PAYLOAD, "scale_rounding": q.SCALE_ROUNDING, "master": MASTER,
           "m_bits": M_BITS, "v_bits": V_BITS,
           "v_log": (f"{V_LOG[0]}bits:{V_LOG[1]}oct" if V_LOG else None),
           "v_log_r": (f"{V_LOG_R[0]}bits:{V_LOG_R[1]}oct" if V_LOG_R else None), "opt": OPT,
           "rng": RNG_MODE, "intupd": INTUPD, "frac": FRAC if INTUPD else None,
           "e_max": E_MAX if INTUPD else None,
           "had": HAD, "had_sign": HAD_SIGN,
           "lr": LR_OVERRIDE, "eco_live": (opt.has_momentum if opt is not None else True), **history}
    os.makedirs(OUT, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1)
    return obj


def paired(a, b):
    """The pre-registered rule: 8 of 10 seeds agree, and |mean| > 2 se. Same rule in L3 and L4."""
    d = np.asarray(a) - np.asarray(b)
    n = len(d)
    mean = float(d.mean())
    se = float(d.std(ddof=1) / np.sqrt(n)) if n > 1 else float("nan")
    agree = int(np.sum(np.sign(d) == np.sign(mean))) if mean != 0 else 0
    cond1 = (agree >= 8) if n >= 8 else None
    cond2 = bool(abs(mean) > 2 * se) if n > 1 else False
    winner = ("a" if mean > 0 else "b") if (cond1 and cond2) else None
    return {"mean": mean, "se": se, "agree": agree, "n": n, "winner": winner}


def draw(seeds):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    epochs = np.arange(1, EPOCHS + 1)
    # the colour follows the cell ORDER, not a hardcoded rung name. A hardcoded name broke
    # the figure of L4 after all 120 of its runs had finished. The runs were safe.
    colour = dict(zip(CELLS, ("#1f77b4", "#d62728", "#2ca02c")))
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.2))
    for ax, key, ylabel in ((axes[0], "loss", "cross entropy loss"),
                            (axes[1], "acc", "accuracy, percent")):
        for cell in CELLS:
            for split, style in (("train", "--"), ("test", "-")):
                curves = []
                for config in CONFIG_NAMES:
                    for seed in seeds:
                        r = read(cell, config, seed)
                        if r is not None:
                            curves.append(r[f"{split}_{key}"])
                if not curves:
                    continue
                arr = np.array(curves, dtype=np.float64)
                mean = arr.mean(axis=0)
                se = arr.std(axis=0, ddof=1) / np.sqrt(len(arr)) if len(arr) > 1 else np.zeros(EPOCHS)
                ax.plot(epochs, mean, style, color=colour[cell], linewidth=1.7 if split == "test" else 1.1,
                        marker="o" if split == "test" else None, markersize=3,
                        label=f"{cell} {split}")
                ax.fill_between(epochs, mean - se, mean + se, color=colour[cell], alpha=0.10, linewidth=0)
        ax.set_xlabel("epoch")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.25)
        ax.set_xticks(epochs)
    axes[0].legend(fontsize=7.0, ncol=1, loc="upper right")
    fig.suptitle(f"{DATASET}: rung {RUNG}, {WIDTH} wide layers, FP4 operands of the backward GEMMs. Dashed is train, solid is "
                 f"test. Each line is the mean over {len(CONFIG_NAMES)} configs and {len(seeds)} seeds, "
                 f"band is plus or minus one standard error", fontsize=8.6)
    fig.text(0.012, 0.045, f"docs/experiment_{RUNG}_{DATASET}{TAG}_curves.png  |  runs: out/{RUNG.lower()}{TAG}/{DATASET}, "
                          f"{len(seeds)} seeds x {len(CONFIG_NAMES)} configs x {len(CELLS)} cells  |  "
                          f"forward and optimizer float32, 10 epochs, batch {BATCH}", fontsize=7.0, color="#555555")
    fig.text(0.012, 0.020, f"{RUNG}, {'round to nearest' if ROUNDING == 'rtn' else 'stochastic rounding'}. "
                           "D = deltas only. DA = deltas and activations. DAW = also the "
                           "gradient-down operands  |  "
                           "dashed = train, solid = test, band = plus or minus one standard error",
             fontsize=7.0, color="#555555")
    fig.tight_layout(rect=(0, 0.080, 1, 0.95))
    path = os.path.join(DOCS, f"experiment_{RUNG}_{DATASET}{TAG}_curves.png")
    fig.savefig(path, dpi=130)
    plt.close(fig)
    print(f"  wrote {path}", flush=True)
    return path


def read(cell, config, seed):
    path = result_path(cell, config, seed)
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def main():
    data = load_dataset(DATASET)
    X_test, y_test = data[2], data[3]
    seeds = SEEDS[:N_SEEDS]
    runs = len(CELLS) * len(CONFIG_NAMES) * len(seeds)
    print(f"rung {RUNG} ({'round to nearest' if ROUNDING == 'rtn' else 'stochastic rounding'}), "
          f"dataset {DATASET}: {len(seeds)} seeds, {len(CONFIG_NAMES)} configurations, cells "
          f"{list(CELLS)}, {runs} runs, {EPOCHS} epochs, batch {BATCH}", flush=True)

    # The reference: the saved L0 float weights, evaluated here and not retrained.
    l0 = {}
    for seed in seeds:
        p0 = load_weights(seed, DATASET, WIDTH)
        l0[seed] = 100.0 * float(evaluate(p0, X_test, y_test)[1])
    print(f"  L0 reference: {np.mean(list(l0.values())):.2f} "
          f"+-{np.std(list(l0.values()), ddof=1):.2f} over {len(seeds)} seeds", flush=True)

    for cell in CELLS:
        for config in CONFIG_NAMES:
            for seed in seeds:
                run_cell(cell, config, seed, data, X_test, y_test)

    print(f"\nfinal test accuracy, percent, mean of {len(CONFIG_NAMES)} configs")
    print(f"{'cell':>7} " + " ".join(f"{c:>16}" for c in CONFIG_NAMES) + f" {'mean':>7}")
    for cell in CELLS:
        cells = []
        for config in CONFIG_NAMES:
            accs = [read(cell, config, s)["test_acc"][-1] for s in seeds]
            cells.append(f"{np.mean(accs):9.2f} +-{np.std(accs, ddof=1):4.2f}")
        flat = [read(cell, c, s)["test_acc"][-1] for c in CONFIG_NAMES for s in seeds]
        print(f"{cell:>7} " + " ".join(f"{c:>16}" for c in cells) + f" {np.mean(flat):7.2f}")
    print(f"{'L0':>7} {np.mean(list(l0.values())):9.2f} +-{np.std(list(l0.values()), ddof=1):4.2f}")

    print(f"\npaired against L0, same seed, per cell and configuration")
    print(f"{'cell':>7} {'config':>9} {'mean diff':>10} {'se':>7} {'agree':>6} {'decision':>12}")
    for cell in CELLS:
        for config in CONFIG_NAMES:
            accs = [read(cell, config, s)["test_acc"][-1] for s in seeds]
            r = paired(accs, [l0[s] for s in seeds])
            dec = "no decision" if r["winner"] is None else f"{'L0' if r['winner'] == 'b' else cell} better"
            print(f"{cell:>7} {config:>9} {r['mean']:10.2f} {r['se']:7.2f} {r['agree']:>3}/{r['n']:<2} {dec:>12}")

    print(f"\ncell {RUNG}-DA against {RUNG}-D, same seed")
    for config in CONFIG_NAMES:
        a = [read(f"{RUNG}-DA", config, s)["test_acc"][-1] for s in seeds]
        b = [read(f"{RUNG}-D", config, s)["test_acc"][-1] for s in seeds]
        r = paired(a, b)
        dec = "no decision" if r["winner"] is None else f"{RUNG}-DA better" if r["winner"] == "a" else f"{RUNG}-D better"
        print(f"{config:>9} {r['mean']:10.2f} {r['se']:7.2f} {r['agree']:>3}/{r['n']:<2} {dec:>12}")

    print(f"\nrounded operands, mean over the last epoch and over every seed and configuration")
    for cell in CELLS:
        first = read(cell, CONFIG_NAMES[0], seeds[0])
        print(f"  {cell}")
        print(f"  {'tensor':>16} {'SQNR dB':>9} {'vanished':>10}")
        for name in first["sqnr"][-1]:
            sq = [read(cell, c, s)["sqnr"][-1].get(name) for c in CONFIG_NAMES for s in seeds]
            vn = [read(cell, c, s)["vanished"][-1].get(name) for c in CONFIG_NAMES for s in seeds]
            sq = [x for x in sq if x is not None]
            vn = [x for x in vn if x is not None]
            print(f"  {name:>16} {np.mean(sq):9.2f} {100 * np.mean(vn):9.2f}%")
        print(f"  gradient cosine against the float gradient of the same step, first batch")
        for name in sorted(first["cos"][-1]):
            cs = [read(cell, c, s)["cos"][-1].get(name) for c in CONFIG_NAMES for s in seeds]
            cs = [x for x in cs if x is not None]
            print(f"  {name:>16} {np.mean(cs):9.4f}")

    draw(seeds)


if __name__ == "__main__":
    main()
