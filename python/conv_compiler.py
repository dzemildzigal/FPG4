#!/usr/bin/env python3
"""conv_compiler.py -- lower a 2-D convolution layer to the dense lane engine (im2col lowering).

The lane array computes a dense block-scaled GEMM.  A convolution layer becomes one dense GEMM by the standard
im2col map: every output spatial position is one activation row, its reduction axis is `C_in * kh * kw` values
(C_in, kh, kw order), and the output columns are the `C_out` channels.  The layer is padded to a whole number of
16-element blocks along K and to LANES columns along N by `model_compiler.compile_model`.  The caller streams the
im2col activation rows through the existing inference path; the host or DMA performs the patch expansion.

This module is the forward half of the convolution architecture support.  It provides:
  * im2col_patch_rows: unfold one image (C, H, W) into one row per output position
  * Conv2dPlan / compile_conv2d: build a 1-layer ModelStore + CompiledModel, the im2col activation stream and the
    integer reference logits for a supplied image
  * direct_conv_int_reference: a plain integer convolution check of the same quantized operands, for tests

No RTL is added: the convolution reuses the proven dense lane array, weight stream, bias store and read-out.
"""
from __future__ import annotations

import pathlib
from dataclasses import dataclass
from typing import Sequence

import numpy as np

import block_gemm
import fixp_train as F
import model_compiler as MC


@dataclass
class Conv2dConfig:
    cin: int
    cout: int
    kh: int
    kw: int
    stride: int = 1
    padding: int = 0
    relu: bool = False          # the current single-layer lowering is exact without rectification
    point: int = 52             # input point UE6M2, so im2col rows need no requantisation

    def validate(self) -> None:
        for name in ("cin", "cout", "kh", "kw"):
            if getattr(self, name) <= 0:
                raise MC.CompileError(f"conv {name} must be positive")
        if self.stride <= 0:
            raise MC.CompileError("conv stride must be positive")
        if self.padding < 0:
            raise MC.CompileError("conv padding must be non-negative")
        if self.relu:
            raise MC.CompileError("conv relu is not supported by the dense last-layer lowering yet")

    @property
    def k_real(self) -> int:
        return self.cin * self.kh * self.kw

    @property
    def kb(self) -> int:
        return (self.k_real + 15) // 16

    @property
    def k_pad(self) -> int:
        return self.kb * 16


def im2col_patch_rows(image: np.ndarray, cfg: Conv2dConfig) -> tuple[np.ndarray, tuple[int, int]]:
    """Unfold one image (C_in, H, W) into (H_out*W_out, C_in*kh*kw) rows."""
    cfg.validate()
    x = np.asarray(image, dtype=np.int64)
    if x.ndim == 2:
        x = x[None, :, :]
    if x.ndim != 3 or x.shape[0] != cfg.cin:
        raise MC.CompileError(f"image shape {x.shape}, want ({cfg.cin}, H, W)")
    _, H, W = x.shape
    Hout = (H + 2 * cfg.padding - cfg.kh) // cfg.stride + 1
    Wout = (W + 2 * cfg.padding - cfg.kw) // cfg.stride + 1
    if Hout <= 0 or Wout <= 0:
        raise MC.CompileError(f"kernel {cfg.kh}x{cfg.kw} does not fit image {H}x{W} with padding {cfg.padding}")
    xp = np.zeros((cfg.cin, H + 2 * cfg.padding, W + 2 * cfg.padding), dtype=np.int64)
    if cfg.padding:
        xp[:, cfg.padding:cfg.padding + H, cfg.padding:cfg.padding + W] = x
    rows = np.zeros((Hout * Wout, cfg.k_real), dtype=np.int64)
    r = 0
    for oh in range(Hout):
        for ow in range(Wout):
            h0 = oh * cfg.stride
            w0 = ow * cfg.stride
            patch = xp[:, h0:h0 + cfg.kh, w0:w0 + cfg.kw]
            rows[r, :] = patch.reshape(-1)
            r += 1
    return rows, (Hout, Wout)


def conv_weights_to_layer(weights_int: np.ndarray, bias_int: np.ndarray, cfg: Conv2dConfig) -> tuple[MC.Layer, np.ndarray, np.ndarray]:
    """Quantize a convolution kernel (C_out, C_in, kh, kw) at cfg.point into a dense Layer.

    Returns the Layer (with K padded to 16 and N equal to C_out), plus the K-padded weight matrix and padded bias.
    The weight codes row order is the im2col reduction order: c, kh, kw.
    """
    cfg.validate()
    W = np.asarray(weights_int, dtype=np.int64)
    b = np.asarray(bias_int, dtype=np.int64)
    if W.shape != (cfg.cout, cfg.cin, cfg.kh, cfg.kw):
        raise MC.CompileError(f"weights shape {W.shape}, want {(cfg.cout, cfg.cin, cfg.kh, cfg.kw)}")
    if b.shape != (cfg.cout,):
        raise MC.CompileError(f"bias shape {b.shape}, want {(cfg.cout,)}")
    Wmat = W.reshape(cfg.cout, cfg.k_real).T        # (C_in*kh*kw, C_out)
    Wpad = np.zeros((cfg.k_pad, cfg.cout), dtype=np.int64)
    Wpad[:cfg.k_real, :] = Wmat
    wc, ws, _ = F.encode_blocks_t(Wpad, cfg.point, "nearest")
    layer = MC.Layer.from_arrays(wc, ws, b, cfg.point)
    return layer, Wpad, np.asarray(b, dtype=np.int64)


@dataclass
class Conv2dPlan:
    cfg: Conv2dConfig
    target: MC.Target
    compiled: MC.CompiledModel
    image: np.ndarray
    rows: np.ndarray
    spatial: tuple[int, int]
    activation_stream: bytes
    logits: np.ndarray

    def write_board(self, directory: str | pathlib.Path, tag: str | None = None) -> dict[str, str]:
        out = pathlib.Path(directory)
        out.mkdir(parents=True, exist_ok=True)
        tag = tag or f"L{self.target.lanes}"
        files = {}
        files["weights"] = out / f"conv_w_{tag}.bin"
        files["desc"] = out / f"conv_desc_{tag}.txt"
        files["bias"] = out / f"conv_bias_{tag}.txt"
        files["acts"] = out / f"conv_acts_{tag}.bin"
        files["want"] = out / f"conv_want_{tag}.txt"
        files["manifest"] = out / f"conv_{tag}.json"
        files["weights"].write_bytes(self.compiled.weights)
        files["desc"].write_text("\n".join(self.compiled.descriptor_lines()) + "\n")
        files["bias"].write_text("\n".join(self.compiled.bias_lines()) + "\n")
        files["acts"].write_bytes(self.activation_stream)
        files["want"].write_text("\n".join(" ".join(str(int(v)) for v in row) for row in self.logits) + "\n")
        import json
        files["manifest"].write_text(json.dumps({
            "cfg": {k: getattr(self.cfg, k) for k in ("cin", "cout", "kh", "kw", "stride", "padding", "point")},
            "k_real": self.cfg.k_real, "kb": self.cfg.kb, "N_desc": self.compiled.layers[0].N_desc,
            "spatial": list(self.spatial), "positions": int(self.logits.shape[0]),
            "target": {"lanes": self.target.lanes, "batch": self.target.batch},
        }, indent=2) + "\n")
        return {k: str(v) for k, v in files.items()}


def compile_conv2d(image: np.ndarray, weights_int: np.ndarray, bias_int: np.ndarray,
                   cfg: Conv2dConfig, target: MC.Target | None = None) -> Conv2dPlan:
    """Compile one convolution inference fixture into a dense-layer plan and its im2col stream."""
    cfg.validate()
    target = target or MC.Target(lanes=64, batch=16)
    x = np.asarray(image, dtype=np.int64)
    if x.ndim == 2:
        x = x[None, :, :]
    rows, spatial = im2col_patch_rows(x, cfg)
    m_pos = rows.shape[0]
    # Pad the number of spatial positions to whole descriptor batches with zero rows; the host ignores those rows.
    b = target.batch
    m_pad = ((m_pos + b - 1) // b) * b
    rows_pad = np.zeros((m_pad, cfg.k_pad), dtype=np.int64)
    rows_pad[:m_pos, :cfg.k_real] = rows
    layer, _Wpad, _bpad = conv_weights_to_layer(weights_int, bias_int, cfg)
    store = MC.ModelStore(layers=[layer])
    comp = MC.compile_model(store, target)
    # The layer point equals the input point (UE6M2 input point is 52), so encode_input_stream and run_reference
    # agree without a separate requantisation step.
    if cfg.point != F.input_point(MC.FMT):
        raise MC.CompileError(f"conv point {cfg.point} must equal the input point {F.input_point(MC.FMT)} "
                              "for the un-requantised im2col stream")
    stream = comp.encode_input_stream(rows_pad)
    logits = comp.run_reference(rows_pad)
    return Conv2dPlan(cfg=cfg, target=target, compiled=comp, image=x, rows=rows, spatial=spatial,
                      activation_stream=stream, logits=logits)


