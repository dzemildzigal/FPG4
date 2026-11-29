"""
tie_probe.py: which tie rule should the payload take, the LOWER code that `quant.py` uses or the EVEN code
that spec 4.4 step 7 names?

THE TWO RULES
  lower   np.argmin over |r - grid| keeps the first minimum, which is the lower code of the pair. That is what
          `quant.payload_index` does today, and every stored run used it.
  even    on an exact tie, keep the even code of the pair. Spec 4.4 step 7 says this, and `quant.encode_scale`
          already does it for the SCALE (lines 130 to 136 of quant.py). The payload never got the same fix.

WHY IT MATTERS. A tie is a value exactly halfway between two grid points. The lower rule sends every one of
them down, so a block with many ties drifts one way. The even rule sends half of them up and half down. Ties are
rare on real data, so the question is not philosophical: either the payload codes change or they do not.

WHAT THIS PROBE MEASURES, and it changes nothing on disk
  1  how many payloads of the deployed weights sit on an exact tie at all
  2  how many payload codes differ between the two rules
  3  the test accuracy of the deployed model under each rule, forward pass only, no training
  4  the area of each rule in the encoder, which is one LUT6 per element for the even rule and none for the
     lower rule, because the even choice is `i | 1` on the code index and the lower choice is the index itself

Run from python/:  uv run python tie_probe.py
"""
import glob
import os

import numpy as np

import quant

TABLES = {"e6m2": quant.e6m2, "e5m3": quant.e5m3}


def even_rule_index(Wb, scales):
    """payload_index with the even tie rule. Same shapes as quant.payload_index."""
    r = np.abs(Wb) / scales
    r = np.where(np.isfinite(r), r, 0.0)
    d = np.abs(r[..., None] - quant.PAYLOAD_CODES)       # (rows, blocks, 16, 8)
    idx = np.argmin(d, axis=-1)
    here = np.take_along_axis(d, idx[..., None], axis=-1)[..., 0]
    hi = np.clip(idx + 1, 0, 7)
    nxt = np.take_along_axis(d, hi[..., None], axis=-1)[..., 0]
    tie = (nxt == here) & (hi != idx)
    return np.where(tie & (idx % 2 == 1), idx + 1, idx), tie


def quantize_weights(W, table, rule):
    """The forward-pass quantization of one weight matrix, blocked along K, exactly as l3.py does it."""
    rows, cols = W.shape
    Wt = W.T                                            # (cols, rows), one row per output column
    Wb = Wt.reshape(cols, rows // 16, 16)
    _, sc, idx_lower, scales, _ = quant.quantize_blocks(Wb, table, "L1b", "nearest")
    idx_even, tie = even_rule_index(Wb, scales)
    idx = idx_lower if rule == "lower" else idx_even
    Wq = quant.decode_payload(Wb, idx, scales)
    return Wq.reshape(cols, rows).T, idx_lower, idx_even, tie, sc


def forward(x, W1, b1, W2, b2, W3, b3):
    a1 = np.maximum(x @ W1 + b1, 0.0)
    a2 = np.maximum(a1 @ W2 + b2, 0.0)
    return a2 @ W3 + b3


def main():
    files = sorted(glob.glob(os.path.join("..", "out", "weights_mnist_seed*.npy.npz")))
    files = [f for f in files if "_w64" not in f][:3]
    if not files:
        print("no stored weights found, nothing to probe")
        return
    x, y = _mnist_test()

    print("| weights | block ties | payloads that differ | accuracy lower | accuracy even |")
    print("|-|-:|-:|-:|-:|")
    for f in files:
        d = np.load(f, allow_pickle=True)
        W1, b1, W2, b2, W3, b3 = (d[k] for k in ("W1", "b1", "W2", "b2", "W3", "b3"))
        tie_total = diff_total = 0
        accs = {}
        for rule in ("lower", "even"):
            Wq = []
            for W in (W1, W2, W3):
                q, il, ie, tie, _ = quantize_weights(W, TABLES["e6m2"], rule)
                Wq.append(q)
                if rule == "lower":
                    tie_total += int(tie.sum())
                    diff_total += int((il != ie).sum())
            logits = forward(x, Wq[0], b1, Wq[1], b2, Wq[2], b3)
            accs[rule] = 100.0 * float((logits.argmax(axis=1) == y).mean())
        print(f"| {os.path.basename(f)} | {tie_total} | {diff_total} | "
              f"{accs['lower']:.2f} | {accs['even']:.2f} |")
        if f == files[0]:
            act_ties(x, W1, b1, W2, b2, W3, b3)


def act_ties(x, W1, b1, W2, b2, W3, b3):
    """Ties are far more likely in an ACTIVATION than in a weight, because ReLU makes many exact zeros and the
    forward sum is a short one. Quantize the two hidden activations of 2,000 test samples and count them."""
    print("")
    print("activations, 2,000 test samples, layer by layer:")
    print("| layer | elements | ties | payloads that differ |")
    print("|-|-:|-:|-:|")
    a1 = np.maximum(x[:2000] @ W1 + b1, 0.0)
    a2 = np.maximum(a1 @ W2 + b2, 0.0)
    for name, A in (("A1", a1), ("A2", a2)):
        rows, cols = A.shape
        Ab = A.reshape(rows, cols // 16, 16)
        _, sc, idx_lower, scales, _ = quant.quantize_blocks(Ab, TABLES["e6m2"], "L1b", "nearest")
        idx_even, tie = even_rule_index(Ab, scales)
        print(f"| {name} | {A.size} | {int(tie.sum())} | {int((idx_lower != idx_even).sum())} |")


def _mnist_test():
    import mnist
    return mnist.get_x_y_test(mnist.DATA)


if __name__ == "__main__":
    main()
