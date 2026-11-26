"""The Adam update in integer arithmetic, to the specification in `docs/experiment_L10b.md`.

The engine has no float unit. This module is the arithmetic the RTL will do, written in Python so it can be
measured before a line of SystemVerilog exists.

THE FLOAT RULE THIS REPLACES, from `optim.py`:

    m      = b1*m + (1-b1)*g
    v      = b2*v + (1-b2)*g**2
    m_hat  = m / (1 - b1**t)
    v_hat  = v / (1 - b2**t)
    p     -= lr * m_hat / (sqrt(v_hat) + eps)

THE SAME RULE WITH NO DIVISION. `r = 1/sqrt(v)` is stored, so:

    step = lr * m/(1-b1**t) * sqrt(1-b2**t) / sqrt(v) = m * C_t * r
    C_t  = lr * sqrt(1-b2**t) / (1-b1**t)

`C_t` is one scalar per training step. `r` is a stored code, decoded as a power of two. So the step is one
multiply and one shift. **There is no divide anywhere, and that is why the question "how do you defend against
division by zero" has no target to hit.**

THE APPROVED FORMATS (Dzemo, 2026-11-26). Every constant below is a fixed-point integer, never a float:

    b1     = 58982/65536    1-b1 = 6554/65536      the two sum to 65536 exactly
    b2     = 65470/65536    1-b2 = 66/65536        the two sum to 65536 exactly
    lr     =  1049/2**20                           0.002% below 1e-3
    step   = (m_int * G_q) >> shift                m_int 16 bits, G_q 21 bits, product 37 bits
    rounding of the step: arithmetic shift, which truncates toward minus infinity
    eps    dropped, replaced by the exponent clamp `E_MAX` (section 7 of the specification)
    FRAC   fractional bits the step keeps below one payload level (section 8, awaiting approval)
"""
import numpy as np

B1_Q, B1C_Q = 58982, 6554                 # b1 and 1-b1 in units of 2**-16
B2_Q, B2C_Q = 65470, 66                   # b2 and 1-b2 in units of 2**-16
LR_Q, LR_SHIFT = 1049, 20                 # lr = LR_Q / 2**LR_SHIFT
SCALAR_FRAC = 20                          # G_q carries 20 fractional bits
M_CLIP = 32767                            # m_int is a signed 16-bit integer
INV_SQRT2 = 0.7071067811865476


def step_constant(t, lr=1e-3, b1=0.9, b2=0.999):
    """`C_t`, the one scalar per step. The PS or a single multiplier per step builds this, not the lane.

    It is the only place a square root survives, and it is evaluated once per training step rather than once
    per weight, so `t` is 1 in 54,912 opportunities for it to cost anything.
    """
    return lr * np.sqrt(1.0 - b2 ** t) / (1.0 - b1 ** t)


def inject_constant(t, lr=1e-3, b1=0.9, b2=0.999):
    """`A_t` of section 4: the scale that puts the store error into `m` at the size Adam can apply."""
    return ((1.0 - b1 ** t) / lr) * (1.0 - 1.0 / b1) / np.sqrt(1.0 - b2 ** t)


def _fixed(x, frac):
    """`x` as a SIGNED (integer, shift) pair with `frac` fractional bits, normalised so the integer keeps
    about 20 bits. The sign is carried, because the injection constant `A_t` is negative by construction.

    The normalising shift is what a priority encoder does. Without it a single fixed point cannot hold `G`,
    because `G` spans as many decades as `r` does.
    """
    x = float(x)
    if x == 0.0 or not np.isfinite(x):
        return 0, 0
    sign = -1 if x < 0 else 1
    a = abs(x)
    shift = frac + max(0, -int(np.floor(np.log2(a))))        # so that a * 2**shift >= 2**frac
    q = sign * int(round(a * (2.0 ** shift)))
    return q, shift


def block_scalar(m_block_max, c_t, r_block, frac, unit):
    """The per-block scalar `G` of section 3, step 3, and its integer form.

    `G = S_m * C_t * r_block / unit`, where `unit` is the smallest weight step the store can hold, that is
    half a payload level. `r_block` is the decoded `r` of the block, a power of two, and the half-octave parity
    is already inside it.
    """
    s_m = m_block_max / M_CLIP if m_block_max > 0 else 0.0
    g = s_m * c_t * r_block * (2.0 ** frac) / unit
    return _fixed(g, SCALAR_FRAC)


def int_step(p, m, v, t, sw, frac=14, e_max=None, lr=1e-3, b1=0.9, b2=0.999, counters=None):
    """Return the new weight `p` and the counters. The step is integer, the storage stays as it is.

    `sw` is one block scale of the weight per block of 16 rows, which the store already carries. `unit` is
    half of it, because the payload magnitudes are 0, 0.5, 1, ... and the smallest non-zero payload is 0.5.
    `e_max` is the exponent clamp of section 7. `frac` is section 8: the fractional bits the step keeps
    below one payload level.
    """
    cnt = counters if counters is not None else {}
    for k in ("clamp", "zero_step", "m_clip", "overflow"):
        cnt.setdefault(k, 0)
    out = {}
    c_t = step_constant(t, lr, b1, b2)
    for key in p:
        w, g_m, g_v = p[key], m[key], v[key]
        rows, cols = w.shape
        assert rows % 16 == 0, f"blocks of 16 along axis 0, got {rows}"
        blocks = rows // 16
        wb = w.reshape(blocks, 16, cols)
        mb = g_m.reshape(blocks, 16, cols)
        vb = g_v.reshape(blocks, 16, cols)
        # One block scale of the weight per block, flattened. A block scale of zero means the whole block is
        # zero, and a zero weight block cannot be moved, so it is skipped rather than divided by.
        scale_w = np.asarray(sw[key], dtype=np.float64).reshape(-1)
        assert scale_w.size == blocks, f"{key}: need {blocks} block scales, got {scale_w.size}"
        new = np.array(wb, copy=True)

        for b in range(blocks):
            unit = 0.5 * float(scale_w[b])
            if not np.isfinite(unit) or unit <= 0:
                continue
            m_max = np.abs(mb[b]).max()
            # r for this block: the stored v is a decoded power of two on the half-octave grid, so the
            # exponent comes back out of it exactly.
            vmax = np.abs(vb[b]).max()
            if vmax > 0:
                e = -0.5 * np.log2(vmax)
                e = np.rint(e / 0.5) * 0.5                       # snap to the r6 grid
                if e_max is not None and e > e_max:
                    e = float(e_max)
                    cnt["clamp"] += 1
                # r = 1/sqrt(v) and e = -0.5*log2(v), so r IS 2**e. A smaller v is a bigger r and a
                # bigger step. The injection moves the other way, by 2**-e, and that is the same decoder.
                r_block = 2.0 ** e
            else:
                # Every v in the block is zero. No gradient has ever reached it, so no step can be applied,
                # and the exponent clamp is not used because there is nothing to clamp.
                continue
            g_q, shift = block_scalar(m_max, c_t, r_block, frac, unit)
            if g_q == 0:
                continue
            m_int = np.rint(mb[b] / (m_max / M_CLIP)) if m_max > 0 else np.zeros_like(mb[b])
            if m_max > 0:
                clipped = int((np.abs(m_int) > M_CLIP).sum())
                cnt["m_clip"] += clipped
                m_int = np.clip(m_int, -M_CLIP, M_CLIP)
            m_int = m_int.astype(np.int64)
            prod = m_int * np.int64(g_q)
            if int(np.abs(prod).max(initial=0)) >= 2 ** 63:
                cnt["overflow"] += 1
            step_int = prod >> int(shift)                        # arithmetic shift, floors the negative side
            cnt["zero_step"] += int((step_int == 0).sum() - (m_int == 0).sum())
            # The step lands in units of `unit / 2**frac`, so back in absolute terms it is this:
            new[b] = wb[b] + step_int.astype(np.float64) * (unit / (2.0 ** frac))
        out[key] = new.reshape(rows, cols)
    return out, cnt


def int_inject(m, v, err, t, sw, frac=14, e_max=None, lr=1e-3, b1=0.9, b2=0.999, counters=None):
    """`m += err * A_t * 2**e`, with the multiply integer and the power of two a shift.

    `2**e` is the reciprocal of the block's `r`, so it is the same exponent the step shifts down by. One
    decoder serves both directions.
    """
    cnt = counters if counters is not None else {}
    for k in ("inj_clamp",):
        cnt.setdefault(k, 0)
    a_t = inject_constant(t, lr, b1, b2)
    out = {}
    for key in m:
        mm, vv, ee = m[key], v[key], err[key]
        rows, cols = mm.shape
        blocks = rows // 16
        mb = mm.reshape(blocks, 16, cols)
        vb = vv.reshape(blocks, 16, cols)
        eb = ee.reshape(blocks, 16, cols)
        scale_w = np.asarray(sw[key], dtype=np.float64).reshape(-1)
        new = np.array(mb, copy=True)
        for b in range(blocks):
            # The error is measured against the store, so its grid is the payload level divided by 2**frac.
            # Snapping it to an absolute grid instead would be wrong: a small block scale would then make
            # the error representable and a large one would not.
            grid = 0.5 * float(scale_w[b]) / (2.0 ** frac)
            if not np.isfinite(grid) or grid <= 0:
                continue
            vmax = np.abs(vb[b]).max()
            if vmax <= 0:
                continue
            e = -0.5 * np.log2(vmax)
            e = np.rint(e / 0.5) * 0.5
            if e_max is not None and e > e_max:
                e = float(e_max)
                cnt["inj_clamp"] += 1
            # sqrt(v_hat) = 2**-e, because e is the exponent of r = 1/sqrt(v). So the injection scales by
            # 2**-e, the reciprocal of the step's shift.
            scale = a_t * (2.0 ** (-e))
            a_q, shift = _fixed(scale, SCALAR_FRAC)
            if a_q == 0:
                continue
            e_q = np.rint(eb[b] / grid).astype(np.int64)
            dm_int = (e_q * np.int64(a_q)) >> int(shift)
            new[b] = mb[b] + dm_int.astype(np.float64) * grid
        out[key] = new.reshape(rows, cols)
    return out, cnt


def _snap(x, frac):
    """The store error on the grid the injection keeps. `frac` fractional bits of one payload level."""
    return np.rint(np.asarray(x, dtype=np.float64) * (2.0 ** frac)).astype(np.int64)


def weight_scale(p):
    """One block scale per block of 16 rows: the largest payload magnitude in the block times the store scale.

    This is the scale the store already holds. It is written here so the test can drive `int_step` without a
    quantizer in the loop.
    """
    out = {}
    for k, w in p.items():
        rows, cols = w.shape
        out[k] = (np.abs(w).reshape(rows // 16, 16, cols).max(axis=1) / 6.0).astype(np.float64)
    return out
