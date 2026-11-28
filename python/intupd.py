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
import os

import numpy as np

B1_Q, B1C_Q = 58982, 6554                 # b1 and 1-b1 in units of 2**-16
B2_Q, B2C_Q = 65470, 66                   # b2 and 1-b2 in units of 2**-16
LR_Q, LR_SHIFT = 1049, 20                 # lr = LR_Q / 2**LR_SHIFT
SCALAR_FRAC = 20                          # G_q carries 20 fractional bits
M_CLIP = 32767                            # m_int is a signed 16-bit integer


# THE BOUND ON THE STORE ERROR THAT THE INJECTION CARRIES, in payload levels. The derivation below fixes 2.0.
# It is a switch only so that one probe can widen it and ask one question: is the clipped part of the error
# the cause of the accuracy loss, or is the loss in the integer arithmetic itself? A widened bound still
# stops a runaway, because the measured runaway was 676,768 levels.
INJ_BOUND = float(os.environ.get("FPG4_INJ_BOUND", "2.0"))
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


def _fixed_v(x, frac):
    """`_fixed` over an array, one (integer, shift) pair per element. Zero and non-finite give (0, 0)."""
    x = np.asarray(x, dtype=np.float64)
    q = np.zeros(x.shape, dtype=np.int64)
    sh = np.zeros(x.shape, dtype=np.int64)
    ok = np.isfinite(x) & (x != 0.0)
    if ok.any():
        a = np.abs(x[ok])
        sgn = np.where(x[ok] < 0, -1, 1)
        shift = frac + np.maximum(0, -np.floor(np.log2(a)).astype(np.int64))
        sh[ok] = shift
        q[ok] = sgn * np.rint(a * np.exp2(shift.astype(np.float64))).astype(np.int64)
    return q, sh


def int_step(p, m, v, t, sw, frac=14, e_max=None, lr=1e-3, b1=0.9, b2=0.999, counters=None):
    """Return the new weight `p` and the counters. The step is integer, the storage stays as it is.

    `sw[key]` is the store's block scale, one per (block of 16 rows, column), because a 1D block runs along
    axis 0 and every column has its own. That is one scale per 16 values, so the count is one multiplier per 16
    values and it does not grow.

    `unit` is half of the block scale, because the payload magnitudes are 0, 0.5, 1, ... so the smallest
    non-zero payload is 0.5. `frac` is the fractional bits the step keeps below one payload level (ADR-040).
    `e_max` is the exponent clamp that replaces `eps`.
    """
    cnt = counters if counters is not None else {}
    for k in ("clamp", "zero_step", "m_clip", "overflow"):
        cnt.setdefault(k, 0)
    out = {}
    c_t = step_constant(t, lr, b1, b2)
    for key in p:
        w, g_m, g_v = p[key], m[key], v[key]
        if w.ndim != 2:
            # A bias vector is not a blocked tensor and it is stored at the accumulator width and point, not
            # as a payload with a block scale (datapath.md section 4.6). It keeps the float step and it is a
            # separate piece of the RTL. There are 42 of them on this fixture.
            continue
        rows, cols = w.shape
        assert rows % 16 == 0, f"blocks of 16 along axis 0, got {rows}"
        blocks = rows // 16
        wb = w.reshape(blocks, 16, cols)
        mb = g_m.reshape(blocks, 16, cols)
        vb = g_v.reshape(blocks, 16, cols)
        scale_w = np.asarray(sw[key], dtype=np.float64)
        assert scale_w.shape == (blocks, cols), f"{key}: block scales {scale_w.shape}, want {(blocks, cols)}"
        new = np.array(wb, copy=True)

        for b in range(blocks):
            unit = 0.5 * scale_w[b]                              # (cols,)
            m_max = np.abs(mb[b]).max(axis=0)                     # (cols,)
            v_max = np.abs(vb[b]).max(axis=0)                     # (cols,)
            live = (unit > 0) & np.isfinite(unit) & (v_max > 0) & (m_max > 0)
            if not live.any():
                continue
            # r = 1/sqrt(v) and e = -0.5*log2(v), so r IS 2**e. A smaller v gives a bigger r and a bigger
            # step. The injection moves the other way, by 2**-e, and that is the same decoder.
            e = -0.5 * np.log2(np.where(v_max > 0, v_max, 1.0))
            e = np.rint(e / 0.5) * 0.5                            # snap to the r6 grid
            if e_max is not None:
                hot = live & (e > e_max)
                cnt["clamp"] += int(hot.sum())
                e = np.where(hot, float(e_max), e)
            g = np.where(live, (m_max / M_CLIP) * c_t * np.exp2(e) * (2.0 ** frac) / np.where(live, unit, 1.0), 0.0)
            g_q, shift = _fixed_v(g, SCALAR_FRAC)
            m_ref = np.where(live, m_max / M_CLIP, 1.0)
            m_int = np.rint(mb[b] / m_ref)
            clipped = live & (np.abs(m_int) > M_CLIP)
            cnt["m_clip"] += int(clipped.sum())
            m_int = np.clip(m_int, -M_CLIP, M_CLIP).astype(np.int64)
            m_int = np.where(live[None, :], m_int, 0)
            prod = m_int * g_q[None, :]
            cnt["overflow"] += int((np.abs(prod) >= 2 ** 62).sum())
            step_int = np.right_shift(prod, shift[None, :].astype(np.int64))
            cnt["zero_step"] += int((step_int == 0).sum() - (m_int == 0).sum())
            # Adam SUBTRACTS the step: p -= lr*m_hat/(sqrt(v_hat)+eps). The product above is the magnitude
            # with the sign of m, so it is subtracted and not added. Getting this backwards freezes the net:
            # the first smoke run of this arm read 11.35, which is chance.
            new[b] = wb[b] - np.where(live[None, :], step_int, 0).astype(np.float64) * (unit / (2.0 ** frac))
        out[key] = new.reshape(rows, cols)
    return out, cnt


def int_inject(m, v, err, t, sw, frac=14, e_max=None, lr=1e-3, b1=0.9, b2=0.999, counters=None):
    """`m += err * A_t * 2**-e`, with the multiply integer and the power of two a shift.

    `2**-e` is the block's `r`, so it is the reciprocal of the exponent the step shifts down by. One decoder
    serves both directions.
    """
    cnt = counters if counters is not None else {}
    cnt.setdefault("inj_clamp", 0)
    cnt.setdefault("inj_err_clip", 0)
    a_t = inject_constant(t, lr, b1, b2)
    out = {}
    for key in m:
        if key not in sw or key not in err:
            # The store error exists only for the blocked tensors, so a bias receives no injection here. The
            # float rule also injects into the three matrices only.
            continue
        mm, vv, ee = m[key], v[key], err[key]
        if mm.ndim != 2:
            continue
        rows, cols = mm.shape
        blocks = rows // 16
        mb = mm.reshape(blocks, 16, cols)
        vb = vv.reshape(blocks, 16, cols)
        eb = ee.reshape(blocks, 16, cols)
        scale_w = np.asarray(sw[key], dtype=np.float64)
        new = np.array(mb, copy=True)
        for b in range(blocks):
            # The error is measured against the store, so its grid is the payload level over 2**frac. An
            # absolute grid would be wrong: a small block scale would then be representable and a large one not.
            unit = np.atleast_1d(0.5 * scale_w[b])           # one payload level, per column
            grid = unit / (2.0 ** frac)
            v_max = np.abs(vb[b]).max(axis=0)
            live = (grid > 0) & np.isfinite(grid) & (v_max > 0)
            if not live.any():
                continue
            e = -0.5 * np.log2(np.where(v_max > 0, v_max, 1.0))
            e = np.rint(e / 0.5) * 0.5
            if e_max is not None:
                hot = live & (e > e_max)
                cnt["inj_clamp"] += int(hot.sum())
                e = np.where(hot, float(e_max), e)
            scale = a_t * np.exp2(-e)
            a_q, shift = _fixed_v(np.where(live, scale, 0.0), SCALAR_FRAC)
            # THE INJECTION CARRIES ROUNDING, NEVER A SATURATION. Rounding to the payload grid leaves an
            # error of at most one payload level, `unit`. Anything bigger means the store CLIPPED the weight,
            # because the weight was outside the payload range. A clipped weight has no remainder to keep, so
            # feeding that number into the momentum is a runaway: measured on 2026-11-27, one dead block of
            # W1 took `err` = 21149 into `m` and the weight grew to 2.4576e5 in 469 steps.
            # THE BOUND IS TWO PAYLOAD LEVELS, WHICH IS ONE BLOCK SCALE. The store rounds to the nearest
            # payload code, so the loss is at most HALF THE GAP the weight sits in. The grid's gaps are
            # 0.5, 0.5, 0.5, 0.5, 1, 1 and 2 block scales, so the worst real loss is 1.0 block scale, which
            # is TWO payload levels. A bound of one level cut every loss above half of the top gap. Measured
            # on 2026-11-27: it fired on 24.0% of updates on MNIST and 41.9% on MNIST-1D, and it cost 0.19
            # and 3.16 points. The bound stays finite only to stop the runaway: the measured runaway error
            # was 21,149 against a unit of 0.03125, which is 676,768 levels.
            bound = INJ_BOUND * unit
            ec = np.clip(eb[b], -bound[None, :], bound[None, :])
            cnt["inj_err_clip"] += int((ec != eb[b]).sum())
            e_q = np.rint(ec / np.where(live, grid, 1.0)).astype(np.int64)
            dm_int = np.right_shift(e_q * a_q[None, :], shift[None, :].astype(np.int64))
            new[b] = mb[b] + np.where(live[None, :], dm_int, 0).astype(np.float64) * grid
        out[key] = new.reshape(rows, cols)
    return out, cnt


def _snap(x, frac):
    """The store error on the grid the injection keeps. `frac` fractional bits of one payload level."""
    return np.rint(np.asarray(x, dtype=np.float64) * (2.0 ** frac)).astype(np.int64)


def weight_scale(p, table=None, scale_rounding=None):
    """One block scale per block of 16 rows, in the units the store actually used.

    WHY THE TABLE IS AN ARGUMENT. This value is the unit of the injection. One payload level is half of
    it, and the bound on the store error is two levels. The store does not use `amax / 6` in float: it
    rounds that number to an 8 bit code and it rounds the weight against the DECODED value. UE6M2 carries
    two mantissa bits, so one code step is a factor of 1.189. The decoded scale can differ from `amax / 6`
    by up to 9.4% on a nearest rounding and by up to 18.9% on an up rounding.

    Measured 2026-11-28: with the bound compared against the unquantized `amax / 6`, the counter fired on
    0.333% of updates with the nearest store rule and on 2.342% with the up rule. The extra clipping was an
    artifact of this mismatch and not a saturation of the payload rail.

    With `table=None` the function returns the plain `amax / 6`, which is what the unit tests use.
    """
    import quant as _q
    out = {}
    for k, w in p.items():
        if w.ndim != 2:
            continue
        rows, cols = w.shape
        amax6 = (np.abs(w).reshape(rows // 16, 16, cols).max(axis=1) / 6.0).astype(np.float64)
        if table is None:
            out[k] = amax6
        else:
            # encode_scale wants one trailing axis, (blocks, cols, 1), and it returns the decoded value on
            # the same shape. The trailing axis is dropped again here.
            dec = _q.encode_scale(amax6[..., None], table, scale_rounding)[0]
            out[k] = np.asarray(dec, dtype=np.float64)[..., 0]
    return out


def int_step(p, m, v, t, sw, frac=14, e_max=None, lr=1e-3, b1=0.9, b2=0.999, counters=None):
    """Return the new weight `p` and the counters. The step is integer, the storage stays as it is.

    `sw[key]` is the store's block scale, one per (block of 16 rows, column), because a 1D block runs along
    axis 0 and every column has its own. That is one scale per 16 values, so the count is one multiplier per 16
    values and it does not grow.

    `unit` is half of the block scale, because the payload magnitudes are 0, 0.5, 1, ... so the smallest
    non-zero payload is 0.5. `frac` is the fractional bits the step keeps below one payload level (ADR-040).
    `e_max` is the exponent clamp that replaces `eps`.
    """
    cnt = counters if counters is not None else {}
    for k in ("clamp", "zero_step", "m_clip", "overflow"):
        cnt.setdefault(k, 0)
    out = {}
    c_t = step_constant(t, lr, b1, b2)
    for key in p:
        w, g_m, g_v = p[key], m[key], v[key]
        if w.ndim != 2:
            # A bias vector is not a blocked tensor and it is stored at the accumulator width and point, not
            # as a payload with a block scale (datapath.md section 4.6). It keeps the float step and it is a
            # separate piece of the RTL. There are 42 of them on this fixture.
            continue
        rows, cols = w.shape
        assert rows % 16 == 0, f"blocks of 16 along axis 0, got {rows}"
        blocks = rows // 16
        wb = w.reshape(blocks, 16, cols)
        mb = g_m.reshape(blocks, 16, cols)
        vb = g_v.reshape(blocks, 16, cols)
        scale_w = np.asarray(sw[key], dtype=np.float64)
        assert scale_w.shape == (blocks, cols), f"{key}: block scales {scale_w.shape}, want {(blocks, cols)}"
        new = np.array(wb, copy=True)

        for b in range(blocks):
            unit = 0.5 * scale_w[b]                              # (cols,)
            m_max = np.abs(mb[b]).max(axis=0)                     # (cols,)
            v_max = np.abs(vb[b]).max(axis=0)                     # (cols,)
            live = (unit > 0) & np.isfinite(unit) & (v_max > 0) & (m_max > 0)
            if not live.any():
                continue
            # r = 1/sqrt(v) and e = -0.5*log2(v), so r IS 2**e. A smaller v gives a bigger r and a bigger
            # step. The injection moves the other way, by 2**-e, and that is the same decoder.
            e = -0.5 * np.log2(np.where(v_max > 0, v_max, 1.0))
            e = np.rint(e / 0.5) * 0.5                            # snap to the r6 grid
            if e_max is not None:
                hot = live & (e > e_max)
                cnt["clamp"] += int(hot.sum())
                e = np.where(hot, float(e_max), e)
            g = np.where(live, (m_max / M_CLIP) * c_t * np.exp2(e) * (2.0 ** frac) / np.where(live, unit, 1.0), 0.0)
            g_q, shift = _fixed_v(g, SCALAR_FRAC)
            m_ref = np.where(live, m_max / M_CLIP, 1.0)
            m_int = np.rint(mb[b] / m_ref)
            clipped = live & (np.abs(m_int) > M_CLIP)
            cnt["m_clip"] += int(clipped.sum())
            m_int = np.clip(m_int, -M_CLIP, M_CLIP).astype(np.int64)
            m_int = np.where(live[None, :], m_int, 0)
            prod = m_int * g_q[None, :]
            cnt["overflow"] += int((np.abs(prod) >= 2 ** 62).sum())
            step_int = np.right_shift(prod, shift[None, :].astype(np.int64))
            cnt["zero_step"] += int((step_int == 0).sum() - (m_int == 0).sum())
            # Adam SUBTRACTS the step: p -= lr*m_hat/(sqrt(v_hat)+eps). The product above is the magnitude
            # with the sign of m, so it is subtracted and not added. Getting this backwards freezes the net:
            # the first smoke run of this arm read 11.35, which is chance.
            new[b] = wb[b] - np.where(live[None, :], step_int, 0).astype(np.float64) * (unit / (2.0 ** frac))
        out[key] = new.reshape(rows, cols)
    return out, cnt


def int_inject(m, v, err, t, sw, frac=14, e_max=None, lr=1e-3, b1=0.9, b2=0.999, counters=None):
    """`m += err * A_t * 2**-e`, with the multiply integer and the power of two a shift.

    `2**-e` is the block's `r`, so it is the reciprocal of the exponent the step shifts down by. One decoder
    serves both directions.
    """
    cnt = counters if counters is not None else {}
    cnt.setdefault("inj_clamp", 0)
    cnt.setdefault("inj_err_clip", 0)
    a_t = inject_constant(t, lr, b1, b2)
    out = {}
    for key in m:
        if key not in sw or key not in err:
            # The store error exists only for the blocked tensors, so a bias receives no injection here. The
            # float rule also injects into the three matrices only.
            continue
        mm, vv, ee = m[key], v[key], err[key]
        if mm.ndim != 2:
            continue
        rows, cols = mm.shape
        blocks = rows // 16
        mb = mm.reshape(blocks, 16, cols)
        vb = vv.reshape(blocks, 16, cols)
        eb = ee.reshape(blocks, 16, cols)
        scale_w = np.asarray(sw[key], dtype=np.float64)
        new = np.array(mb, copy=True)
        for b in range(blocks):
            # The error is measured against the store, so its grid is the payload level over 2**frac. An
            # absolute grid would be wrong: a small block scale would then be representable and a large one not.
            unit = np.atleast_1d(0.5 * scale_w[b])           # one payload level, per column
            grid = unit / (2.0 ** frac)
            v_max = np.abs(vb[b]).max(axis=0)
            live = (grid > 0) & np.isfinite(grid) & (v_max > 0)
            if not live.any():
                continue
            e = -0.5 * np.log2(np.where(v_max > 0, v_max, 1.0))
            e = np.rint(e / 0.5) * 0.5
            if e_max is not None:
                hot = live & (e > e_max)
                cnt["inj_clamp"] += int(hot.sum())
                e = np.where(hot, float(e_max), e)
            scale = a_t * np.exp2(-e)
            a_q, shift = _fixed_v(np.where(live, scale, 0.0), SCALAR_FRAC)
            # THE INJECTION CARRIES ROUNDING, NEVER A SATURATION. Rounding to the payload grid leaves an
            # error of at most one payload level, `unit`. Anything bigger means the store CLIPPED the weight,
            # because the weight was outside the payload range. A clipped weight has no remainder to keep, so
            # feeding that number into the momentum is a runaway: measured on 2026-11-27, one dead block of
            # W1 took `err` = 21149 into `m` and the weight grew to 2.4576e5 in 469 steps.
            # THE BOUND IS TWO PAYLOAD LEVELS, WHICH IS ONE BLOCK SCALE. The store rounds to the nearest
            # payload code, so the loss is at most HALF THE GAP the weight sits in. The grid's gaps are
            # 0.5, 0.5, 0.5, 0.5, 1, 1 and 2 block scales, so the worst real loss is 1.0 block scale, which
            # is TWO payload levels. A bound of one level cut every loss above half of the top gap. Measured
            # on 2026-11-27: it fired on 24.0% of updates on MNIST and 41.9% on MNIST-1D, and it cost 0.19
            # and 3.16 points. The bound stays finite only to stop the runaway: the measured runaway error
            # was 21,149 against a unit of 0.03125, which is 676,768 levels.
            bound = 2.0 * unit
            ec = np.clip(eb[b], -bound[None, :], bound[None, :])
            cnt["inj_err_clip"] += int((ec != eb[b]).sum())
            e_q = np.rint(ec / np.where(live, grid, 1.0)).astype(np.int64)
            dm_int = np.right_shift(e_q * a_q[None, :], shift[None, :].astype(np.int64))
            new[b] = mb[b] + np.where(live[None, :], dm_int, 0).astype(np.float64) * grid
        out[key] = new.reshape(rows, cols)
    return out, cnt


def _snap(x, frac):
    """The store error on the grid the injection keeps. `frac` fractional bits of one payload level."""
    return np.rint(np.asarray(x, dtype=np.float64) * (2.0 ** frac)).astype(np.int64)
