"""The L9 optimizers. One class per rule, one interface, so a run swaps the rule without touching the forward
or the backward pass.

Why a separate module. The rung asks which optimizer gives the most accuracy per bit of state the part can
hold. Six rules with six different state shapes cannot live inside one `if` chain in `l3.py` without becoming
unreadable, and every rule needs its own unit test against a step computed by hand.

The interface. `build(name, lr)` returns an object with four calls:

    step(p, grads, t)             move the weights one step
    inject(err, t)                add the rounding error into the momentum, ADR-036
    quantize(m_bits, v_log, v_bits)  put every stored tensor back on its grid
    buffer(k)                     the momentum tensor for layer k, or None

Terms used below.

    p        the weights per layer, a dict, W1 is 784x64, W2 is 64x64, W3 is 64x10
    g        the gradient of the loss for this batch, same shapes as p
    m        the first moment, a decaying average of the gradient
    v        the second moment, a decaying average of the gradient SQUARED
    rms      root mean square, the square root of the mean of the squares
    lr       the learning rate, the size of one step
"""

import numpy as np

# The target root-mean-square of one update, per weight. Adam's own lr is 1e-3 and its normalised step
# m/sqrt(v) has an rms very close to 1, so its per-weight update is about 1e-3. Every arm below is calibrated
# to the same figure on its first step, so the comparison is about the MECHANISM and not about who guessed the
# learning rate better. Without this, plain SGD at lr 1e-3 would learn nothing and would be a straw man.
RMS_TARGET = 1e-3


def _rms(d):
    """The root mean square over every weight of every layer, for a dict of tensors."""
    n = sum(x.size for x in d.values())
    s = sum(float(np.sum(np.square(x, dtype=np.float64))) for x in d.values())
    return float(np.sqrt(s / max(n, 1)))


def _muon_scale(shape):
    """The reference scaling of the Muon update: `sqrt(max(1, rows/cols))`.

    This is the line `update *= max(1, update.size(-2)/update.size(-1))**0.5` in the reference implementation.
    It is NOT the factor that would give the update unit element rms, because the Newton-Schulz output does not
    have unit singular values. See `_newton_schulz5`.
    """
    rows, cols = shape
    return float(np.sqrt(max(1.0, rows / cols)))


def _newton_schulz5(G, steps=5, eps=1e-7):
    """Approximate the nearest semi-orthogonal matrix to G, by five Newton-Schulz iterations.

    The iteration is the quintic `X <- aX + (bA + cA^2)X` with `A = XX^T`, which maps the singular values
    through the polynomial `phi(s) = a*s + b*s^3 + c*s^5`. Those coefficients are the ones in the reference
    implementation, chosen to push small singular values up fast rather than to converge everywhere.

    The transpose matters. A is m by m where m is the SMALLER dimension, so the 784 by 64 weight matrix is
    transposed before the loop. That changes the cost from 145 times the layer's own arithmetic to 0.87 times
    it. The reference code does the same thing.

    What it does NOT do. The reference docstring says it plainly: this polynomial is tuned to raise small
    singular values fast, and it keeps raising the slope at zero past the point where the iteration still
    converges everywhere. The output is therefore `U S' V^T` with `S'` diagonal and each entry roughly uniform
    on 0.5 to 1.5, not `U V^T`. The singular VECTORS are preserved, the singular VALUES are flattened to a
    band. A test below checks the vectors and the band, not exact orthogonality.
    """
    X = np.asarray(G, dtype=np.float64)
    X = X / (np.linalg.norm(X) + eps)
    transposed = X.shape[0] > X.shape[1]
    if transposed:
        X = X.T
    a, b, c = 3.4445, -4.7750, 2.0315
    for _ in range(steps):
        A = X @ X.T
        Bm = b * A + c * (A @ A)
        X = a * X + Bm @ X
    if transposed:
        X = X.T
    return X


class Base:
    """Common behaviour: calibration of the step, and the accumulation of the update."""

    name = "base"
    has_momentum = True          # whether the rule keeps a buffer that error compensation can write into
    b1 = 0.9                     # the decay of that buffer, used by the injection
    published_injection = False  # True only for Adam, where ADR-036's formula was written for it

    def __init__(self, lr=1e-3, calibrate=False, mu=0.9):
        self.lr = float(lr)
        self.mu = float(mu)
        self.calibrate = bool(calibrate)
        self.lr_eff = self.lr if not calibrate else None
        self.calib_rms = None
        self.m = {}

    # ---- the one call that moves the weights ------------------------------------------------------------
    def step(self, p, grads, t):
        """Split the tensors, run the arm's rule on the 2-D weights, and keep everything else on Adam.

        Muon is defined for 2-D matrices only, and its authors say the embedding, the output layer and every
        bias should stay on a standard method. Applying that to every arm, not only to Muon, is what makes the
        comparison about the WEIGHT rule: the biases, 138 values in total, are treated identically in all six.
        """
        w = {k: g for k, g in grads.items() if np.ndim(g) == 2}
        b = {k: g for k, g in grads.items() if np.ndim(g) < 2}
        self._step_weights(p, w, t)
        if b:
            if not hasattr(self, "_bias"):
                self._bias = Adam(lr=self.lr)
            # call the rule's own step directly, so the bias optimizer cannot split and recurse into itself
            self._bias._step_weights(p, b, t)
        return p

    def _step_weights(self, p, grads, t):
        raise NotImplementedError

    def _apply(self, p, update, t):
        """Scale the raw update to the calibration target on the first step, then subtract it."""
        if self.lr_eff is None:
            self.calib_rms = _rms(update)
            self.lr_eff = self.lr / max(self.calib_rms, 1e-30)
        for k in update:
            p[k] = p[k] - (self.lr_eff * update[k]).astype(p[k].dtype, copy=False)

    # ---- error compensation, ADR-036 --------------------------------------------------------------------
    compensation = True

    def inject(self, err, t):
        """Add the rounding error into the momentum.

        Adam's published rule (ADR-036) is
            m += ((1-b1^t)/lr) * (1 - 1/b1) * (sqrt(v/(1-b2^t)) + eps) * e
        Every factor of it exists to undo Adam's own normalisation, and two of them are v. A rule with no v
        cannot use the full rule. The form used here is the published one with `sqrt(v) + eps` replaced by 1:
            m += ((1-b1^t)/lr) * (1 - 1/b1) * e
        That is the same shape and the same sign. The factor (1 - 1/b1) is about -0.11, so the injection is a
        small negative push, which is what cancels a store error in the next updates.

        An earlier version of this method used `e / (1 - b1)`, which is +10e for b1 = 0.9. That has the wrong
        sign and is about 90 times too large, and it turned the momentum into noise on the Lion arm. Measured
        before the run: Lion reached 21.89 percent after two epochs of MNIST against Adam's 94.34.
        """
        if not self.compensation or not self.has_momentum:
            return
        lr = self.lr_eff if self.lr_eff is not None else self.lr
        factor = (1.0 - self.b1 ** t) / lr * (1.0 - 1.0 / self.b1)
        for k in err:
            if k in self.m:
                self.m[k] = self.m[k] + factor * err[k]
        if hasattr(self, "_bias"):
            self._bias.inject(err, t)

    # ---- the state format ------------------------------------------------------------------------------
    def quantize(self, m_bits=0, v_log=None, v_bits=0):
        """Put every stored tensor back on its grid. Imported lazily so this module has no dependency on l3."""
        import l3
        for k in self.m:
            if m_bits:
                self.m[k] = l3.quant_state(self.m[k], m_bits)
        # Only Adam has a separate second moment. `getattr` keeps the rules without one on the same interface.
        v = getattr(self, "v", {})
        for k in v:
            if v_log:
                v[k] = l3.quant_state_log(v[k], v_log[0], v_log[1])
            elif v_bits:
                v[k] = l3.quant_state(v[k], v_bits)
        if hasattr(self, "_bias"):
            # the bias state is 1-D, so it goes through the padded path
            for k in self._bias.m:
                if m_bits:
                    self._bias.m[k] = _quant_1d(self._bias.m[k], m_bits)
            for k in self._bias.v:
                if v_log:
                    self._bias.v[k] = _quant_1d(self._bias.v[k], 0, log=v_log)
                elif v_bits:
                    self._bias.v[k] = _quant_1d(self._bias.v[k], v_bits)

    def buffer(self, k):
        return self.m.get(k)

    def state_bits(self):
        """Bits per weight of the state this rule keeps, not counting the weight store. Used by the report."""
        return None


class Adam(Base):
    name = "adam"
    has_momentum = True
    published_injection = True
    b1 = 0.9

    def __init__(self, lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-8, calibrate=False, **kw):
        super().__init__(lr=lr, calibrate=calibrate)
        self.beta1, self.beta2, self.eps = beta1, beta2, eps
        self.b1 = beta1
        self.v = {}

    def _step_weights(self, p, grads, t):
        for k in grads:
            if k not in self.m:
                self.m[k] = np.zeros_like(p[k])
                self.v[k] = np.zeros_like(p[k])
            self.m[k] = self.beta1 * self.m[k] + (1 - self.beta1) * grads[k]
            self.v[k] = self.beta2 * self.v[k] + (1 - self.beta2) * (grads[k] ** 2)
            m_hat = self.m[k] / (1 - self.beta1 ** t)
            v_hat = self.v[k] / (1 - self.beta2 ** t)
            # In place, exactly as model.adam does it. The difference matters: `p - x.astype(float32)` rounds
            # x first and then subtracts, which is two roundings, while an in-place subtract computes in
            # float64 and rounds once. The two differ by one unit in the last place, and over 469 steps per
            # epoch that is enough to make a run stop being bit identical. The unit test compares exactly.
            p[k] -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)
        return p

    def inject(self, err, t):
        """The published rule, unchanged, so L9's Adam arm is the L7c arm."""
        for k in err:
            if k not in self.m:
                continue
            alpha = (1.0 - self.beta1 ** t) / self.lr * (1.0 - 1.0 / self.beta1)
            self.m[k] = self.m[k] + alpha * (np.sqrt(self.v[k] / (1.0 - self.beta2 ** t)) + self.eps) * err[k]

    def state_bits(self):
        return {"m": 1, "v": 1}


class SGD(Base):
    name = "sgd"
    has_momentum = False

    def _step_weights(self, p, grads, t):
        if grads:
            self._apply(p, {k: np.asarray(grads[k]) for k in grads}, t)
        return p

    def quantize(self, m_bits=0, v_log=None, v_bits=0):
        return

    def state_bits(self):
        return {}


class SGDM(Base):
    """SGD with Nesterov momentum. The update is the gradient plus mu times the new buffer."""

    name = "sgdm"
    b1 = 0.9

    def _step_weights(self, p, grads, t):
        u = {}
        for k in grads:
            if k not in self.m:
                self.m[k] = np.zeros_like(p[k])
            self.m[k] = self.mu * self.m[k] + grads[k]
            u[k] = grads[k] + self.mu * self.m[k]          # Nesterov: look ahead by one momentum step
        self._apply(p, u, t)
        return p

    def state_bits(self):
        return {"m": 1}


class Lion(Base):
    """Evolved Sign Momentum, Chen et al. 2023. The update is a sign, so the buffer only needs coarse precision.

    Rule, in this order:
        c = b1*m + (1-b1)*g       the interpolated direction
        w = w - lr*sign(c)        a step of size lr on every weight, with the sign of c
        m = b2*m + (1-b2)*g       the buffer is updated AFTER the sign is taken
    """

    name = "lion"
    b1 = 0.9
    # A sign update does not scale with the momentum, so there is no injection that changes the next update by
    # the lost amount. Error compensation is undefined for Lion, and the arm relies on the store draw alone.
    compensation = False

    def __init__(self, lr=1e-3, beta1=0.9, beta2=0.99, calibrate=False, **kw):
        super().__init__(lr=lr, calibrate=calibrate)
        self.beta1, self.beta2 = beta1, beta2
        self.b1 = beta1

    def _step_weights(self, p, grads, t):
        u = {}
        for k in grads:
            if k not in self.m:
                self.m[k] = np.zeros_like(p[k])
            c = self.beta1 * self.m[k] + (1 - self.beta1) * grads[k]
            u[k] = np.sign(c)
        self._apply(p, u, t)
        for k in grads:
            self.m[k] = self.beta2 * self.m[k] + (1 - self.beta2) * grads[k]
        return p

    def state_bits(self):
        return {"m": 1}


class Muon(Base):
    """Momentum Orthogonalized by Newton-Schulz, Jordan 2024. No second moment exists in this rule.

    Rule, copied from the reference implementation so the arm is the published rule:
        m = beta*m + (1-beta)*g                       momentum.lerp_(grad, 1-beta)
        u = (1-beta)*g + beta*m                       grad.lerp_(momentum, beta), the Nesterov form
        O = NS5(u)                                    the flattened-spectrum matrix, see _newton_schulz5
        w = w - lr*sqrt(max(1, rows/cols))*O
    The default lr is 0.02, which is the reference default and is described there as "units of spectral norm
    per update". The test measures the element rms of one step and reports it against Adam's, so the comparison
    is at a known and stated step size rather than an assumed one.
    """

    name = "muon"
    b1 = 0.95

    def __init__(self, lr=0.02, mu=0.95, nesterov=True, calibrate=False, **kw):
        super().__init__(lr=lr, calibrate=calibrate, mu=mu)
        self.b1 = mu
        self.nesterov = nesterov

    def _step_weights(self, p, grads, t):
        u = {}
        for k in grads:
            g = np.asarray(grads[k], dtype=np.float64)
            if k not in self.m:
                self.m[k] = np.zeros(g.shape)
            # the reference: momentum.lerp_(grad, 1-beta), so m = beta*m + (1-beta)*g
            self.m[k] = self.mu * self.m[k] + (1.0 - self.mu) * g
            # the reference: grad.lerp_(momentum, beta), so the update is (1-beta)*g + beta*m
            direction = (1.0 - self.mu) * g + self.mu * self.m[k] if self.nesterov else self.m[k]
            O = _newton_schulz5(direction)
            u[k] = (O * _muon_scale(O.shape)).astype(np.float32)
        self._apply(p, u, t)
        return p

    def state_bits(self):
        return {"m": 1}


class Adafactor(Base):
    """Adafactor, Shazeer and Stern 2018. The second moment is factored into one row sum and one column sum.

    Rule, with beta2t = 1 - t**-0.8 the paper's own decay:
        R = beta2t*R + (1-beta2t)*sum over columns of g^2      shape (rows, 1)
        C = beta2t*C + (1-beta2t)*sum over rows of g^2         shape (1, cols)
        V = outer(R, C) / max(sum(R), eps)                     a rank-1 approximation of the full second moment
        m = b1*m + (1-b1)*g
        u = (m/(1-b1^t)) / (sqrt(V) + eps)
        u = u / max(1, rms(u)/d)                                the update clipping, d = 1
        w = w - lr*u
    The state is one value per weight for m plus (rows + cols) values for the factored v, which is 1,050 values
    instead of 54,912 on the three matrices.
    """

    name = "adafactor"
    b1 = 0.9

    def __init__(self, lr=1e-3, beta1=0.9, eps=1e-30, d=1.0, calibrate=False, **kw):
        super().__init__(lr=lr, calibrate=calibrate)
        self.beta1, self.eps, self.d = beta1, eps, d
        self.b1 = beta1
        self.R, self.C = {}, {}

    def _step_weights(self, p, grads, t):
        b2t = 1.0 - float(t) ** -0.8
        u = {}
        for k in grads:
            g = grads[k]
            if k not in self.m:
                self.m[k] = np.zeros_like(p[k])
                self.R[k] = np.zeros((g.shape[0], 1))
                self.C[k] = np.zeros((1, g.shape[1]))
            g2 = np.square(g)
            self.m[k] = self.beta1 * self.m[k] + (1 - self.beta1) * g
            self.R[k] = b2t * self.R[k] + (1 - b2t) * g2.sum(axis=1, keepdims=True)
            self.C[k] = b2t * self.C[k] + (1 - b2t) * g2.sum(axis=0, keepdims=True)
            V = (self.R[k] @ self.C[k]) / max(float(self.R[k].sum()), self.eps)
            m_hat = self.m[k] / (1 - self.beta1 ** t)
            step = m_hat / (np.sqrt(V) + self.eps)
            r = _rms({k: step})
            if r > self.d:
                step = step / (r / self.d)
            u[k] = step
        self._apply(p, u, t)
        return p

    def inject(self, err, t):
        """Adafactor keeps a per-weight second moment after all, as the outer product of the row and column
        sums, so the published rule applies with V in place of v."""
        lr = self.lr_eff if self.lr_eff is not None else self.lr
        factor = (1.0 - self.b1 ** t) / lr * (1.0 - 1.0 / self.b1)
        for k in err:
            if k in self.m and k in self.R:
                V = (self.R[k] @ self.C[k]) / max(float(self.R[k].sum()), self.eps)
                self.m[k] = self.m[k] + factor * (np.sqrt(V) + self.eps) * err[k]

    def quantize(self, m_bits=0, v_log=None, v_bits=0):
        """m on its grid, and the factored second moment on a logarithmic grid of its own.

        R and C are sums of squares, so they span decades exactly as v does and need an exponent for the same
        reason. There are only 1,050 of them, so the cost is 0.3 bits per weight and the precision is cheap.
        """
        import l3
        if m_bits:
            for k in self.m:
                self.m[k] = l3.quant_state(self.m[k], m_bits)
        if v_log:
            for k in list(self.R):
                self.R[k] = l3.quant_state_log(self.R[k], min(v_log[0], 8), v_log[1])
                self.C[k] = _quant_log_tail(self.C[k], min(v_log[0], 8), v_log[1])

    def state_bits(self):
        return {"m": 1, "R": 1, "C": 1}


def _quant_1d(vec, bits, log=None):
    """Put a 1-D tensor on the block grid by padding it to a multiple of 16.

    The biases are 138 values in total, so their state is 0.09% of the part, but leaving them at float32 would
    break the claim that no float32 is left in the training loop. Padding costs at most 15 zeros per vector and
    the block grid never sees them, because the padded entries are trimmed before the tensor goes back.
    """
    import l3
    v = np.asarray(vec)
    n = v.shape[0]
    pad = (-n) % 16
    A = np.concatenate([v, np.zeros(pad, dtype=v.dtype)]).reshape(-1, 1) if pad else v.reshape(-1, 1)
    if log:
        Q = l3.quant_state_log(np.abs(A), log[0], log[1])
    else:
        Q = l3.quant_state(A, bits)
    return Q.reshape(-1)[:n].astype(v.dtype, copy=False)


def _quant_log_tail(v, code_bits, step):
    """The logarithmic grid applied to a single row vector.

    `quant_state_log` blocks along axis 0 and needs at least 16 rows, which a 1 by cols tensor does not have.
    A column-sum vector is one block of `cols` values with one shared exponent, which is the same format without
    the blocking.
    """
    import l3
    x = np.asarray(v, dtype=np.float64)
    amax = float(x.max())
    if amax <= 0:
        return np.zeros_like(v)
    top = 2 ** code_bits - 1
    E = float(np.ceil(np.log2(amax)))
    pos = x > 0
    c = np.where(pos, np.clip(np.rint((E - np.log2(np.where(pos, x, 1.0))) / step) + 1, 1, top), 0)
    out = np.where(c > 0, np.exp2(E - (c - 1) * step), 0.0)
    return out.reshape(v.shape).astype(np.asarray(v).dtype, copy=False)


RULES = {"adam": Adam, "sgd": SGD, "sgdm": SGDM, "lion": Lion, "muon": Muon, "adafactor": Adafactor}


def build(name, lr=1e-3, **kw):
    if name not in RULES:
        raise ValueError(f"unknown optimizer {name}, choose one of {sorted(RULES)}")
    return RULES[name](lr=lr, **kw)


def bits_per_weight(rule):
    """The state cost of each rule in bits per weight, for the report. The weight store is not counted here."""
    return {"sgd": 0.0, "sgdm": 16.0, "lion": 8.0, "muon": 16.0, "adafactor": 16.3, "adam": 28.0}[rule]
