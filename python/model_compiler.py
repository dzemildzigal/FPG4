#!/usr/bin/env python3
"""model_compiler.py -- compile a quantized FPG4 MLP store into streaming-board artifacts.

The input is the integer weight store written by export_store.py: one layer per list entry, with payload
codes `wc` (K, N), scale codes `ws` (K/16, N), bias `b` (N,), and layer point `p`.  The compiler does not
read floats and does not change the trained numbers.  It pads the columns the way the lane array needs,
packs the weights into the three-port striped tile stream, writes the four-word layer descriptors, writes
the bias lines, and checks every hardware address and field limit before it returns anything.

Hardware layers contract (engine_top_s2, streaming inference path):
  * K is a multiple of 16.  The reduction axis is walked in 16-wide blocks; kb = K/16 must fit 8 bits.
  * Layer output width is padded to a multiple of the target LANES.  The last layer can have any width;
    a hidden layer must be a multiple of lcm(16, LANES) so its encoded output blocks feed the next K exactly.
  * The packed weight tile stream pads output columns to a multiple of 16 (at least 16).
  * Layer 0 reads its activation blocks from the input ring.  Every hidden layer reads the encoder region
    of the layer before it.  The encoder has four image regions of ENC_RGN=8 blocks each; a hidden layer
    therefore writes at most 8 blocks (128 values) per image.
  * Bias words are LANES values wide; all layers share the bias address space of BIAS_DEPTH words.
  * Descriptor fields are 8 bits for kb/N/m, 9 bits signed for the point, 11 bits for ac/enc/bias bases,
    10 bits for stride, and 32 bits for the relative weight byte base.

Weight stream format (matches python/model3_stream.py and board/stream_run.py):
  For each output tile (16 output rows) in output-block-major order, for each reduction block kb:
  sixteen rows of 16 payload nibbles (little-endian nibble order) and one scale byte per row form two
  8-row groups.  Each group emits nine 64-bit beats: eight payload words and one word holding eight scale
  bytes.  Port p takes beats 3p..3p+2 of each group.  Inside a layer the three port substreams sit
  back to back at weight_base + p * 48 * tiles.

Usage:
  python model_compiler.py store.npz --lanes 64 --batch 16 --out ../board --tag L64
  python model_compiler.py store.bin --lanes 4 --out ../board --tag L4
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import struct
import sys
from dataclasses import dataclass
from typing import Sequence

import numpy as np

import block_gemm
import fixp_train as F
import fixp_softmax as FS

FMT = "UE6M2"
SUPPORTED_LANES = (4, 8, 16, 32, 64)
ENC_RGN = 8                    # match fwd_shell's .ENC_RGN(8) in engine_top_s2
ENC_REGIONS = 4                # acc_region is two bits
RING_BASE = 0
ENC_BASE0 = 1024
ENC_BASE_STEP = 128
RECORD_WORDS = 32              # one training record is 12 words inside a 32-word slot


class CompileError(ValueError):
    """A model or target violates a hardware limit or a datatype rule."""


@dataclass(frozen=True)
class Layer:
    """One dense layer in the quantized store."""
    K: int
    N: int
    wc: np.ndarray               # (K, N) payload codes 0..15
    ws: np.ndarray               # (K/16, N) scale codes 0..254
    b: np.ndarray                # (N,) signed 48-bit bias at the layer point
    p: int                       # layer point P_EXP

    def validate(self, index: int = 0) -> None:
        where = f"layer {index}"
        if self.K <= 0 or self.K % 16:
            raise CompileError(f"{where}: K={self.K} is not a positive multiple of 16")
        if self.K // 16 > 255:
            raise CompileError(f"{where}: kb={self.K // 16} does not fit the descriptor's 8-bit kb field")
        if self.N <= 0:
            raise CompileError(f"{where}: N={self.N} must be positive")
        if self.N > 255:
            raise CompileError(f"{where}: N={self.N} does not fit the descriptor's 8-bit n field")
        wc = np.asarray(self.wc)
        ws = np.asarray(self.ws)
        b = np.asarray(self.b)
        if wc.shape != (self.K, self.N):
            raise CompileError(f"{where}: wc shape {wc.shape}, want {(self.K, self.N)}")
        if ws.shape != (self.K // 16, self.N):
            raise CompileError(f"{where}: ws shape {ws.shape}, want {(self.K // 16, self.N)}")
        if b.shape != (self.N,):
            raise CompileError(f"{where}: bias shape {b.shape}, want {(self.N,)}")
        if np.any((wc < 0) | (wc > 15)):
            raise CompileError(f"{where}: payload codes must be in 0..15")
        if np.any((ws < 0) | (ws > 254)):
            raise CompileError(f"{where}: scale codes must be in 0..254 (255 is NaN and is not a weight store)")
        if np.any((b < -(1 << 47)) | (b >= (1 << 47))):
            raise CompileError(f"{where}: bias values must fit signed 48 bits")
        if not (-256 <= self.p <= 255):
            raise CompileError(f"{where}: point {self.p} does not fit the 9-bit signed descriptor field")

    @staticmethod
    def from_arrays(wc, ws, b, p) -> "Layer":
        wc = np.asarray(wc, dtype=np.int64)
        ws = np.asarray(ws, dtype=np.int64)
        b = np.asarray(b, dtype=np.int64)
        if wc.ndim != 2:
            raise CompileError(f"wc must be two dimensional, got shape {wc.shape}")
        K, N = wc.shape
        lay = Layer(K=K, N=N, wc=wc.copy(), ws=ws.copy(), b=b.copy(), p=int(p))
        lay.validate()
        return lay


@dataclass
class ModelStore:
    """A list of dense layers plus the package name."""
    layers: list[Layer]
    fmt: str = FMT

    def validate(self) -> None:
        if self.fmt != FMT:
            raise CompileError(f"format {self.fmt!r} is not supported; the board build is {FMT}")
        if not self.layers:
            raise CompileError("the model has no layers")
        for i, lay in enumerate(self.layers):
            lay.validate(i)
        for i in range(len(self.layers) - 1):
            if self.layers[i].N != self.layers[i + 1].K:
                raise CompileError(
                    f"layer {i} outputs {self.layers[i].N} values but layer {i + 1} expects {self.layers[i + 1].K}")

    @classmethod
    def from_npz(cls, path: str | pathlib.Path) -> "ModelStore":
        z = np.load(path)
        nlayers = int(np.asarray(z["nlayers"]).item())
        fmt_code = int(np.asarray(z["fmt"]).item())
        if fmt_code == 0:
            fmt = "UE6M2"
        elif fmt_code == 1:
            fmt = "UE5M3"
        else:
            raise CompileError(f"unknown format code {fmt_code}")
        layers = []
        for i in range(nlayers):
            wc = np.asarray(z[f"wc{i}"], dtype=np.int64)
            ws = np.asarray(z[f"ws{i}"], dtype=np.int64)
            b = np.asarray(z[f"b{i}"], dtype=np.int64)
            p = int(np.asarray(z[f"p{i}"]).item())
            layers.append(Layer.from_arrays(wc, ws, b, p))
        return cls(layers=layers, fmt=fmt)

    @classmethod
    def from_flat_bin(cls, path: str | pathlib.Path) -> "ModelStore":
        """Read the flat image described by export_store.py (magic FPG4STOR)."""
        data = pathlib.Path(path).read_bytes()
        if len(data) < 16 or data[:8] != b"FPG4STOR":
            raise CompileError(f"{path}: not an FPG4STOR image")
        version, fmt_code, nlayers = struct.unpack_from("<HBB4x", data, 8)
        if version != 1:
            raise CompileError(f"{path}: unsupported store version {version}")
        fmt = "UE6M2" if fmt_code == 0 else ("UE5M3" if fmt_code == 1 else None)
        if fmt is None:
            raise CompileError(f"{path}: unknown format code {fmt_code}")
        pos = 16
        layers = []
        for i in range(nlayers):
            if pos + 16 > len(data):
                raise CompileError(f"{path}: truncated layer {i} header")
            K, N = struct.unpack_from("<HH", data, pos)
            p = struct.unpack_from("<B", data, pos + 4)[0] - 128
            pos += 16
            n_pay = K * N
            n_scale = (K // 16) * N
            n_bias = N * 8
            need = n_pay + n_scale + n_bias
            if pos + need > len(data):
                raise CompileError(f"{path}: truncated layer {i} body")
            wc = np.frombuffer(data, dtype=np.uint8, count=n_pay, offset=pos).astype(np.int64).reshape(K, N)
            pos += n_pay
            ws = np.frombuffer(data, dtype=np.uint8, count=n_scale, offset=pos).astype(np.int64).reshape(K // 16, N)
            pos += n_scale
            b = np.frombuffer(data, dtype="<i8", count=N, offset=pos).astype(np.int64).copy()
            pos += n_bias
            pad = (-pos) % 16
            pos += pad
            layers.append(Layer.from_arrays(wc, ws, b, p))
        return cls(layers=layers, fmt=fmt)

    @classmethod
    def from_dict(cls, d: dict, fmt: str = FMT) -> "ModelStore":
        """Build a store from a plain dict with wc/ws/b/p keys (one layer per index)."""
        layers = []
        i = 0
        while f"wc{i}" in d:
            layers.append(Layer.from_arrays(d[f"wc{i}"], d[f"ws{i}"], d[f"b{i}"], d[f"p{i}"]))
            i += 1
        if not layers:
            raise CompileError("dict has no wc0/wc1/... layers")
        return cls(layers=layers, fmt=fmt)


@dataclass(frozen=True)
class Target:
    """Hardware parameters of the streaming build."""
    lanes: int = 64
    batch: int = 16
    max_layers: int = 3
    aw: int = 12
    enc_rgn: int = ENC_RGN
    ring_base: int = RING_BASE
    ring_windows: int = 16
    enc_base0: int = ENC_BASE0
    enc_base_step: int = ENC_BASE_STEP

    def validate(self) -> None:
        if self.lanes not in SUPPORTED_LANES:
            raise CompileError(f"LANES={self.lanes} is not one of {SUPPORTED_LANES}")
        if not (1 <= self.batch <= 31):
            raise CompileError(f"batch={self.batch} must be 1..31 (ring window count is 5 bits)")
        if self.batch > self.ring_windows:
            raise CompileError(f"batch={self.batch} is larger than ring_windows={self.ring_windows}")
        if not (1 <= self.max_layers <= 8):
            raise CompileError(f"max_layers={self.max_layers} is outside 1..8")
        if not (8 <= self.aw <= 16):
            raise CompileError(f"aw={self.aw} is outside 8..16")
        if self.enc_rgn <= 0 or self.enc_rgn > 255:
            raise CompileError(f"enc_rgn={self.enc_rgn} is outside 1..255")
        if self.ring_windows <= 0 or self.ring_windows > 31:
            raise CompileError(f"ring_windows={self.ring_windows} is outside 1..31")
        if self.enc_base_step < ENC_REGIONS * self.enc_rgn:
            raise CompileError("enc_base_step is smaller than the four encoder regions")

    @property
    def bias_depth(self) -> int:
        # engine_top_s2: BIAS_DEPTH_L = (LANES <= 64) ? (1024 / LANES) : 16
        return 1024 // self.lanes if self.lanes <= 64 else 16

    @property
    def hidden_modulus(self) -> int:
        return math.lcm(16, self.lanes)


@dataclass
class CompiledLayer:
    index: int
    layer: Layer
    N_desc: int
    N_weight: int
    kb: int
    out_blocks: int
    tiles: int
    groups: int
    port_bytes: int
    weight_base: int
    weight_bytes: int
    ac_base: int
    enc_base: int
    bias_base: int
    stride: int
    desc_words: tuple[int, int, int, int]
    bias_words: list[tuple[int, list[int]]]
    wc_pad: np.ndarray
    ws_pad: np.ndarray
    b_pad: np.ndarray

    @property
    def weight_end(self) -> int:
        return self.weight_base + self.weight_bytes


@dataclass
class CompiledModel:
    store: ModelStore
    target: Target
    layers: list[CompiledLayer]
    weights: bytes
    descriptors: list[tuple[int, int, int, int]]
    biases: list[tuple[int, list[int]]]
    memory: dict

    # ---------------------------------------------------------------- text artifacts
    @staticmethod
    def _word_line(words: Sequence[int]) -> str:
        return " ".join("%08x" % (int(w) & 0xFFFFFFFF) for w in words)

    def descriptor_lines(self) -> list[str]:
        return [self._word_line(d) for d in self.descriptors]

    def bias_lines(self) -> list[str]:
        return ["%d %s" % (addr, " ".join(str(int(v)) for v in vals)) for addr, vals in self.biases]

    def manifest(self) -> dict:
        return {
            "format": self.store.fmt,
            "target": {
                "lanes": self.target.lanes,
                "batch": self.target.batch,
                "max_layers": self.target.max_layers,
                "aw": self.target.aw,
                "enc_rgn": self.target.enc_rgn,
                "ring_windows": self.target.ring_windows,
                "bias_depth": self.target.bias_depth,
            },
            "memory": self.memory,
            "weight_bytes": len(self.weights),
            "layers": [
                {
                    "index": c.index,
                    "K": c.layer.K,
                    "N": c.layer.N,
                    "N_desc": c.N_desc,
                    "N_weight": c.N_weight,
                    "kb": c.kb,
                    "out_blocks": c.out_blocks,
                    "tiles": c.tiles,
                    "groups": c.groups,
                    "port_bytes": c.port_bytes,
                    "weight_base": c.weight_base,
                    "weight_bytes": c.weight_bytes,
                    "point": c.layer.p,
                    "ac_base": c.ac_base,
                    "enc_base": c.enc_base,
                    "stride": c.stride,
                    "bias_base": c.bias_base,
                    "descriptor": list(c.desc_words),
                }
                for c in self.layers
            ],
        }

    def write_board(self, directory: str | pathlib.Path, stem: str | None = None,
                    tag: str | None = None, manifest: bool = True) -> dict[str, str]:
        """Write the three board files (and optional manifest) using stream_run.py's names.

        Default names: wstream3_L<LANES>.bin, desc3_L<LANES>.txt, bias3_L<LANES>.txt for three layers;
        for another layer count the stem is wstream<L>/desc<L>/bias<L>.
        """
        out = pathlib.Path(directory)
        out.mkdir(parents=True, exist_ok=True)
        n = len(self.layers)
        stem = stem or f"wstream{n}"
        tag = tag or f"L{self.target.lanes}"
        paths = {
            "weights": out / f"{stem}_{tag}.bin",
            "desc": out / f"desc{n}_{tag}.txt",
            "bias": out / f"bias{n}_{tag}.txt",
        }
        paths["weights"].write_bytes(self.weights)
        paths["desc"].write_text("\n".join(self.descriptor_lines()) + "\n")
        paths["bias"].write_text("\n".join(self.bias_lines()) + "\n")
        result = {k: str(v) for k, v in paths.items()}
        if manifest:
            mpath = out / f"model_{tag}.json"
            mpath.write_text(json.dumps(self.manifest(), indent=2) + "\n")
            result["manifest"] = str(mpath)
        return result

    # ---------------------------------------------------------------- integer reference and fixture helpers
    def run_reference(self, x_int: np.ndarray, keep_layers: bool = False):
        """Run the compiled model on integer input at the input point.

        x_int has shape (M, K0) at fixp_train.input_point(FMT).  Returns logits of shape (M, N_desc_last),
        where the columns beyond the raw last-layer width are the compiler's zero padding.  With
        keep_layers=True returns (logits, layers_info) and includes each encoded activation and accumulator.
        """
        a = np.asarray(x_int, dtype=np.int64)
        if a.ndim != 2 or a.shape[1] != self.store.layers[0].K:
            raise CompileError(f"input shape {a.shape}, want (M, {self.store.layers[0].K})")
        F.check_int("the input", a)
        p_prev = F.input_point(FMT)
        info = []
        logits = None
        for l, cl in enumerate(self.layers):
            p = cl.layer.p
            ai = a if p == p_prev else F.requant(a, p_prev, p)
            ac, asc, _ = F.encode_blocks(ai, p, "nearest", FMT)
            acc, ovf, nan = block_gemm.block_gemm(ac, asc, cl.wc_pad, cl.ws_pad, p, FMT)
            if ovf.any() or nan.any():
                raise CompileError(f"layer {l}: reference accumulator saturated {int(ovf.sum())} times and had "
                                   f"{int(nan.sum())} NaN scales")
            z = acc + cl.b_pad[None, :]
            if l < len(self.layers) - 1:
                a = np.maximum(z, 0)
                p_prev = p
                if keep_layers:
                    info.append({"p": p, "ac": ac, "asc": asc, "z": z, "a": a})
            else:
                logits = z
                if keep_layers:
                    info.append({"p": p, "ac": ac, "asc": asc, "z": z, "a": a})
        return (logits, info) if keep_layers else logits

    def encode_input_stream(self, x_int: np.ndarray, mask: np.ndarray | None = None) -> bytes:
        """Encode input integers into the ring's 17-byte block stream (image-major, 16 codes + scale).

        `mask`, if given, has the same shape as x_int with 0/1 entries; bit 4 of each payload byte carries it.
        Bit 4 is ignored by inference and captured as the training store mask.
        """
        a = np.asarray(x_int, dtype=np.int64)
        if a.ndim != 2 or a.shape[1] != self.store.layers[0].K:
            raise CompileError(f"input shape {a.shape}, want (M, {self.store.layers[0].K})")
        kb = self.store.layers[0].K // 16
        p0 = self.store.layers[0].p
        ac, asc, _ = F.encode_blocks(a, p0, "nearest", FMT)
        m = np.zeros_like(ac) if mask is None else np.asarray(mask, dtype=np.int64)
        if m.shape != a.shape or np.any((mask is not None) & ((m != 0) & (m != 1))):
            if mask is not None:
                raise CompileError(f"mask shape {m.shape}, want {a.shape} with 0/1 entries")
        out = bytearray()
        for im in range(a.shape[0]):
            for b in range(kb):
                codes = ac[im, b * 16:(b + 1) * 16]
                mb = m[im, b * 16:(b + 1) * 16]
                for i in range(16):
                    out.append((int(codes[i]) & 0xF) | ((int(mb[i]) & 1) << 4))
                out.append(int(asc[im, b]) & 0xFF)
        return bytes(out)


def _pack_layer_weights(cl: CompiledLayer) -> bytes:
    """Pack one padded layer into the striped nine-beat stream."""
    kb = cl.kb
    wc = cl.wc_pad
    ws = cl.ws_pad
    out = cl.out_blocks
    groups: list[list[int]] = []       # each group holds nine 64-bit beats
    for bo in range(out):
        for k in range(kb):
            # The 16 output rows of this tile, each one payload word and one scale byte.
            rows: list[tuple[int, int]] = []
            for r in range(16):
                n = bo * 16 + r
                word = 0
                for i in range(16):
                    word |= (int(wc[k * 16 + i, n]) & 0xF) << (4 * i)
                rows.append((word, int(ws[k, n]) & 0xFF))
            for grp in range(2):
                g = rows[grp * 8:(grp + 1) * 8]
                beats = [word for word, _ in g]
                scale_word = 0
                for j, (_, sc) in enumerate(g):
                    scale_word |= (sc & 0xFF) << (8 * j)
                beats.append(scale_word)
                groups.append(beats)
    port_bytes = bytearray()
    ports = [bytearray(), bytearray(), bytearray()]
    for beats in groups:
        for p in range(3):
            for beat in beats[3 * p:3 * p + 3]:
                ports[p] += int(beat).to_bytes(8, "little")
    assert len(ports[0]) == len(ports[1]) == len(ports[2]) == cl.port_bytes
    return bytes(ports[0] + ports[1] + ports[2])


def _desc_words(kb: int, n_desc: int, batch: int, ac: int, enc: int, bias: int, pe: int,
                stride: int, relu: bool, enc_en: bool, enc_up: bool, last: bool, wbase: int) -> tuple[int, int, int, int]:
    w0 = (1 << 31) | (1 << 28)                 # order N outermost, wsrc streamed
    w0 |= (int(last) << 27) | (int(enc_up) << 26) | (int(enc_en) << 25) | (int(relu) << 24)
    w0 |= ((batch & 0xFF) << 16) | ((n_desc & 0xFF) << 8) | (kb & 0xFF)
    w1 = ((pe & 0x1FF) << 22) | (ac & 0x7FF)
    w2 = ((stride & 0x3FF) << 22) | ((bias & 0x7FF) << 11) | (enc & 0x7FF)
    w3 = wbase & 0xFFFFFFFF
    return (w0, w1, w2, w3)


def compile_model(store: ModelStore, target: Target | None = None) -> CompiledModel:
    """Validate and compile a quantized store into board artifacts."""
    target = target or Target()
    target.validate()
    store.validate()
    L = len(store.layers)
    if L > target.max_layers:
        raise CompileError(f"model has {L} layers but the build holds max_layers={target.max_layers}")
    hidden_mod = target.hidden_modulus
    for i, lay in enumerate(store.layers[:-1]):
        if lay.N % hidden_mod:
            raise CompileError(
                f"hidden layer {i}: N={lay.N} must be a multiple of lcm(16, LANES)={hidden_mod} "
                f"so encoded blocks align with the next layer")
        if lay.N // 16 > target.enc_rgn:
            raise CompileError(
                f"hidden layer {i}: {lay.N // 16} encoded blocks per image exceed enc_rgn={target.enc_rgn}")

    # ---- memory map: input ring, then one encoder region bank for every non-last layer
    k0_blocks = store.layers[0].K // 16
    ring_end = target.ring_base + target.ring_windows * k0_blocks
    aw_limit = 1 << target.aw
    if ring_end > aw_limit:
        raise CompileError(f"input ring ends at block {ring_end}, past the {target.aw}-bit address space")
    enc_bases = []
    for i in range(L - 1):
        eb = target.enc_base0 + i * target.enc_base_step
        if eb + ENC_REGIONS * target.enc_rgn > aw_limit:
            raise CompileError(f"encoder bank {i} ends at {eb + ENC_REGIONS * target.enc_rgn}, past {aw_limit}")
        enc_bases.append(eb)
    if enc_bases:
        if ring_end > enc_bases[0]:
            raise CompileError(
                f"input ring ends at block {ring_end}, overlapping encoder base {enc_bases[0]}")
        for i in range(1, len(enc_bases)):
            if enc_bases[i] < enc_bases[i - 1] + ENC_REGIONS * target.enc_rgn:
                raise CompileError("encoder banks overlap each other")
    if L == 1 and ring_end > aw_limit:
        raise CompileError("ring does not fit")

    # ---- layer widths, descriptors and weight packing
    layers: list[CompiledLayer] = []
    blob = bytearray()
    bias_used = 0
    for i, lay in enumerate(store.layers):
        n_desc = ((lay.N + target.lanes - 1) // target.lanes) * target.lanes
        n_weight = max(16, ((n_desc + 15) // 16) * 16)
        if n_desc > 255:
            raise CompileError(f"layer {i}: padded N={n_desc} does not fit the descriptor's 8-bit n field")
        stride = n_desc // target.lanes
        if stride > 0x3FF:
            raise CompileError(f"layer {i}: stride={stride} does not fit the 10-bit descriptor field")
        kb = lay.K // 16
        out_blocks = n_weight // 16
        tiles = out_blocks * kb
        groups = 2 * tiles
        port_bytes = 48 * tiles
        weight_base = len(blob)
        weight_bytes = 3 * port_bytes
        if weight_base + weight_bytes > (1 << 32):
            raise CompileError("weight stream exceeds the 32-bit descriptor weight base")
        # Padded arrays are the ones the hardware sees.
        wc_pad = np.zeros((lay.K, n_weight), dtype=np.int64)
        wc_pad[:, :lay.N] = lay.wc
        ws_pad = np.zeros((kb, n_weight), dtype=np.int64)
        ws_pad[:, :lay.N] = lay.ws
        if n_weight > lay.N:
            # A zero payload code multiplies to zero with any legal scale; copy the last column so no NaN
            # or zero scale is invented.  This is the same edge pad model3_stream uses.
            ws_pad[:, lay.N:] = lay.ws[:, -1:]
        b_pad = np.zeros(n_desc, dtype=np.int64)
        b_pad[:lay.N] = lay.b

        # Bias words: each word carries LANES consecutive output columns.
        if bias_used + stride > target.bias_depth:
            raise CompileError(
                f"layer {i}: bias needs {stride} words at {bias_used}, total exceeds bias_depth="
                f"{target.bias_depth}")
        bias_base = bias_used
        bias_words = []
        for w in range(stride):
            vals = []
            for k in range(target.lanes):
                col = w * target.lanes + k
                vals.append(int(b_pad[col]) if col < n_desc else 0)
            bias_words.append((bias_base + w, vals))
        if bias_base >= (1 << 11) or bias_base + stride > (1 << 11):
            raise CompileError(f"layer {i}: bias address {bias_base} does not fit 11 bits")
        bias_used += stride

        ac_base = target.ring_base if i == 0 else enc_bases[i - 1]
        enc_base = enc_bases[i] if i < L - 1 else 0
        if ac_base >= (1 << 11) or enc_base >= (1 << 11):
            raise CompileError(f"layer {i}: activation/encoder base does not fit 11 bits")
        last = (i == L - 1)
        desc = _desc_words(
            kb=kb, n_desc=n_desc, batch=target.batch, ac=ac_base, enc=enc_base, bias=bias_base,
            pe=lay.p, stride=stride, relu=not last, enc_en=not last, enc_up=False, last=last,
            wbase=weight_base)

        cl = CompiledLayer(
            index=i, layer=lay, N_desc=n_desc, N_weight=n_weight, kb=kb, out_blocks=out_blocks,
            tiles=tiles, groups=groups, port_bytes=port_bytes, weight_base=weight_base,
            weight_bytes=weight_bytes, ac_base=ac_base, enc_base=enc_base, bias_base=bias_base,
            stride=stride, desc_words=desc, bias_words=bias_words, wc_pad=wc_pad, ws_pad=ws_pad,
            b_pad=b_pad)
        blob += _pack_layer_weights(cl)
        layers.append(cl)

    descriptors = [cl.desc_words for cl in layers]
    biases = [bw for cl in layers for bw in cl.bias_words]
    memory = {
        "ring_base": target.ring_base,
        "ring_windows": target.ring_windows,
        "win_blk": k0_blocks,
        "win_end": ring_end,
        "enc_bases": enc_bases,
        "enc_rgn": target.enc_rgn,
        "enc_regions": ENC_REGIONS,
        "bias_depth": target.bias_depth,
        "bias_words": bias_used,
        "weight_bytes": len(blob),
    }
    return CompiledModel(store=store, target=target, layers=layers, weights=bytes(blob),
                         descriptors=descriptors, biases=biases, memory=memory)



# ============================================================================================================================
# STAGE-2 TRAINING PLAN
# ============================================================================================================================
# The stage-2 core consumes the activations and the top dZ from the host and walks the backward pass from the top layer
# down.  A compiled training plan gives the host the descriptor fields, the three-port weight stream for every layer that
# the backward pass reloads (layers 1..L-1), and the DDR record layout.  Layer 0 has no weight reload: the backward pass
# stops after its dW/db records and never needs its weights to propagate dA to the input.
#
# Training widths are padded to a multiple of 16 (the stage-2 tile is 16x16), not to LANES.  The descriptor field IDs are
# the tr_regs fields used by board/stage2_run.py.

TRAINING_FIELD_IDS = {
    "p_a": 2, "p_z": 3, "p_w": 4, "p_gdw": 5, "p_gda": 6,
    "n_img": 7, "n_feat": 8, "n_cls": 9,
    "n_ba": 10, "n_ga": 11, "n_gw": 12,
    "base_a": 13, "base_z": 14, "base_w": 15,
    "rec_base": 16, "rec_stride": 17,
    "n_rec_w": 18, "n_rec_a": 19,
}
TRAINING_RECORD_SLOT_WORDS = 32
TRAINING_DW_GOFF = 20
TRAINING_BIAS_GOFF = 26
TRAINING_REC_ALIGN = 4096       # start every layer's record region on a 4K-word boundary (matches the board fixture)


@dataclass(frozen=True)
class TrainingTarget:
    batch: int = 16
    max_layers: int = 3
    act_depth: int = 2048          # stage-2 activation store depth in blocks
    rec_align: int = TRAINING_REC_ALIGN

    def validate(self) -> None:
        if not (1 <= self.batch <= 255):
            raise CompileError(f"training batch={self.batch} must be 1..255")
        if not (1 <= self.max_layers <= 8):
            raise CompileError(f"training max_layers={self.max_layers} is outside 1..8")
        if self.act_depth <= 0:
            raise CompileError(f"act_depth={self.act_depth} must be positive")
        if self.rec_align <= 0:
            raise CompileError(f"rec_align={self.rec_align} must be positive")


@dataclass
class TrainingLayer:
    index: int
    K: int
    N: int
    N_train: int
    kb: int
    out_blocks: int
    tiles: int
    nrec_w: int
    nrec_b: int
    ng: int
    base_a: int
    weight_base: int
    weight_bytes: int
    wc_train: np.ndarray
    ws_train: np.ndarray
    p_w: int
    p_z: int
    rec_base: int
    rec_stride: int
    fields: dict[str, int]


@dataclass
class TrainingPlan:
    store: ModelStore
    target: TrainingTarget
    layers: list[TrainingLayer]
    weights: bytes
    record_words: int
    activation_blocks: int
    activation_base: int

    def descriptor_fields(self, layer: int, physical_weight_base: int = 0) -> list[tuple[int, int]]:
        """Return (register field address offset, value) pairs for one layer.

        physical_weight_base is the DDR byte address of the weight blob; the compiler adds the layer's relative
        weight_base and splits the result into base_z/base_w.
        """
        cl = self.layers[layer]
        f = dict(cl.fields)
        if layer > 0:
            waddr = int(physical_weight_base) + cl.weight_base
        else:
            waddr = int(physical_weight_base)   # unused by layer 0, kept deterministic
        if not (0 <= waddr < (1 << 32)):
            raise CompileError(f"layer {layer}: physical weight address {waddr} does not fit 32 bits")
        f["base_z"] = waddr & 0xFFFF
        f["base_w"] = (waddr >> 16) & 0xFFFF
        return [(TRAINING_FIELD_IDS[name], f[name]) for name in TRAINING_FIELD_IDS]

    def manifest(self) -> dict:
        return {
            "target": {
                "batch": self.target.batch,
                "max_layers": self.target.max_layers,
                "act_depth": self.target.act_depth,
                "rec_align": self.target.rec_align,
            },
            "weight_bytes": len(self.weights),
            "record_words": self.record_words,
            "activation_blocks": self.activation_blocks,
            "activation_base": self.activation_base,
            "layers": [
                {
                    "index": l.index, "K": l.K, "N": l.N, "N_train": l.N_train,
                    "kb": l.kb, "out_blocks": l.out_blocks, "tiles": l.tiles,
                    "nrec_w": l.nrec_w, "nrec_b": l.nrec_b, "ng": l.ng,
                    "base_a": l.base_a, "weight_base": l.weight_base, "weight_bytes": l.weight_bytes,
                    "p_w": l.p_w, "p_z": l.p_z, "rec_base": l.rec_base, "rec_stride": l.rec_stride,
                    "fields": l.fields,
                }
                for l in self.layers
            ],
        }


def _pack_training_weights(lay: Layer, N_train: int) -> tuple[bytes, np.ndarray, np.ndarray]:
    cl = CompiledLayer(
        index=0, layer=lay, N_desc=N_train, N_weight=N_train, kb=lay.K // 16,
        out_blocks=N_train // 16, tiles=(lay.K // 16) * (N_train // 16), groups=0, port_bytes=0,
        weight_base=0, weight_bytes=0, ac_base=0, enc_base=0, bias_base=0, stride=0,
        desc_words=(0, 0, 0, 0), bias_words=[], wc_pad=np.zeros((lay.K, N_train), dtype=np.int64),
        ws_pad=np.zeros((lay.K // 16, N_train), dtype=np.int64), b_pad=np.zeros(N_train, dtype=np.int64))
    cl.wc_pad[:, :lay.N] = lay.wc
    cl.ws_pad[:, :lay.N] = lay.ws
    if N_train > lay.N:
        cl.ws_pad[:, lay.N:] = lay.ws[:, -1:]
    cl.port_bytes = 48 * cl.tiles
    cl.weight_bytes = 3 * cl.port_bytes
    return _pack_layer_weights(cl), cl.wc_pad, cl.ws_pad


def compile_training_plan(store: ModelStore, target: TrainingTarget | None = None) -> TrainingPlan:
    """Validate and compile a store into stage-2 training descriptors, weight stream and record map."""
    target = target or TrainingTarget()
    target.validate()
    store.validate()
    L = len(store.layers)
    if L > target.max_layers:
        raise CompileError(f"model has {L} layers but the training build holds max_layers={target.max_layers}")
    if L < 1:
        raise CompileError("model has no layers")
    for i in range(L - 1):
        if store.layers[i].N != store.layers[i + 1].K:
            raise CompileError("layer chain mismatch")

    # Activation layout: all images of one layer occupy ng blocks each, image-major, layer by layer.
    base_a = []
    act_used = 0
    for i, lay in enumerate(store.layers):
        ng = lay.K // 16
        blocks = target.batch * ng
        base_a.append(act_used)
        act_used += blocks
    if act_used > target.act_depth:
        raise CompileError(f"training activations need {act_used} blocks, exceeding act_depth={target.act_depth}")

    # Training width padding per layer (16-wide stage-2 tiles).
    n_train = [((lay.N + 15) // 16) * 16 for lay in store.layers]
    n_train[-1] = max(16, n_train[-1])

    # Weight stream: layers L-1 down to 1, matching the board fixture order.
    blob = bytearray()
    weight_base = [0] * L
    weight_bytes = [0] * L
    trained_pads = [None] * L
    for l in range(L - 1, 0, -1):
        lay = store.layers[l]
        wb, wcp, wsp = _pack_training_weights(lay, n_train[l])
        weight_base[l] = len(blob)
        weight_bytes[l] = len(wb)
        blob += wb
        trained_pads[l] = (wcp, wsp)

    # Record layout: layers L-1 down to 0, dW region then bias region, next layer on a 4K-word boundary.
    rec_base = [0] * L
    rec_stride = [0] * L
    cur = 0
    for l in range(L - 1, -1, -1):
        lay = store.layers[l]
        kb = lay.K // 16
        outb = n_train[l] // 16
        tiles = kb * outb
        nrec_w = tiles * 16
        nrec_b = outb
        rec_base[l] = cur
        cur += nrec_w * TRAINING_RECORD_SLOT_WORDS
        rec_stride[l] = cur
        cur += nrec_b * TRAINING_RECORD_SLOT_WORDS
        if cur > (1 << 31):
            raise CompileError("record layout exceeds 32-bit word offsets")
        cur = ((cur + target.rec_align - 1) // target.rec_align) * target.rec_align
    record_words = cur

    layers: list[TrainingLayer] = []
    for l, lay in enumerate(store.layers):
        kb = lay.K // 16
        outb = n_train[l] // 16
        tiles = kb * outb
        nrec_w = tiles * 16
        nrec_b = outb
        ng = kb
        # p_w is the decoded weight point (ADR/contract); p_z is the softmax dZ point and is only read on the top
        # layer.  The other point fields are fixed zero in the current stage-2 core.
        p_w = 0 if l == 0 else int(F.decode_point(lay.ws, FMT))
        p_z = (int(F.fields_of(FMT)[2]) - int(FS.Q)) if l == L - 1 else 0
        fields = {
            "p_a": 0, "p_z": p_z, "p_w": p_w, "p_gdw": 0, "p_gda": 0,
            "n_img": target.batch, "n_feat": lay.K, "n_cls": n_train[l],
            "n_ba": tiles if l > 0 else 0, "n_ga": ng, "n_gw": ng,
            "base_a": base_a[l], "base_z": 0, "base_w": 0,
            "rec_base": rec_base[l], "rec_stride": rec_stride[l],
            "n_rec_w": nrec_w, "n_rec_a": 0,
        }
        # Field width checks from tr_regs / stage2_core.
        if not (-256 <= p_w <= 255) or not (-256 <= p_z <= 255):
            raise CompileError(f"layer {l}: training point field does not fit signed 9 bits")
        if not (0 <= base_a[l] <= 0xFFFF):
            raise CompileError(f"layer {l}: base_a={base_a[l]} does not fit 16 bits")
        if not (0 <= tiles <= 0xFFFF) or not (0 <= nrec_w <= 0xFFFF):
            raise CompileError(f"layer {l}: tile/record count does not fit 16 bits")
        if not (0 <= lay.K <= 0xFFFF) or not (0 <= n_train[l] <= 0xFFFF):
            raise CompileError(f"layer {l}: feature/class count does not fit 16 bits")
        wcp, wsp = trained_pads[l] if l > 0 else (None, None)
        layers.append(TrainingLayer(
            index=l, K=lay.K, N=lay.N, N_train=n_train[l], kb=kb, out_blocks=outb, tiles=tiles,
            nrec_w=nrec_w, nrec_b=nrec_b, ng=ng, base_a=base_a[l], weight_base=weight_base[l],
            weight_bytes=weight_bytes[l], wc_train=wcp if wcp is not None else np.zeros((0, 0), dtype=np.int64),
            ws_train=wsp if wsp is not None else np.zeros((0, 0), dtype=np.int64),
            p_w=p_w, p_z=p_z, rec_base=rec_base[l], rec_stride=rec_stride[l], fields=fields))

    return TrainingPlan(store=store, target=target, layers=layers, weights=bytes(blob),
                        record_words=record_words, activation_blocks=act_used, activation_base=0)

def compile_store(path: str | pathlib.Path, target: Target | None = None) -> CompiledModel:
    path = pathlib.Path(path)
    if path.suffix.lower() == ".npz":
        store = ModelStore.from_npz(path)
    elif path.suffix.lower() == ".bin":
        store = ModelStore.from_flat_bin(path)
    else:
        raise CompileError(f"unsupported store extension {path.suffix!r}; use .npz or .bin")
    return compile_model(store, target)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Compile a quantized FPG4 MLP store to board artifacts")
    ap.add_argument("store", help="store .npz or FPG4STOR .bin from export_store.py")
    ap.add_argument("--lanes", type=int, default=64)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--max-layers", type=int, default=3)
    ap.add_argument("--out", default="../board")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--stem", default=None)
    args = ap.parse_args(argv)
    target = Target(lanes=args.lanes, batch=args.batch, max_layers=args.max_layers)
    compiled = compile_store(args.store, target)
    files = compiled.write_board(args.out, stem=args.stem, tag=args.tag)
    print("MODEL COMPILER: %d layers, LANES=%d, batch=%d, weight bytes=%d"
          % (len(compiled.layers), target.lanes, target.batch, len(compiled.weights)))
    for cl in compiled.layers:
        print("  layer %d: %dx%d -> N_desc %d, N_weight %d, kb %d, tiles %d, weight_base %d, "
              "bias_base %d, stride %d, desc %s"
              % (cl.index, cl.layer.K, cl.layer.N, cl.N_desc, cl.N_weight, cl.kb, cl.tiles,
                 cl.weight_base, cl.bias_base, cl.stride, compiled._word_line(cl.desc_words)))
    print("  memory: %s" % json.dumps(compiled.memory, sort_keys=True))
    for k, v in files.items():
        print("  wrote %s %s" % (k, v))
    return 0


if __name__ == "__main__":
    sys.exit(main())
