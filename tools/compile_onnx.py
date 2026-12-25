#!/usr/bin/env python3
"""General Pure-Blood ONNX -> .veinsm (VNMG0001) Offline Graph AOT Compiler.

Zero ONNX Runtime / zero onnx pip package required (pure Python stdlib + optional numpy).
Parses arbitrary standard vision ONNX graphs (classifiers, detectors, SGIEs) and lowers
them into a static NHWC execution plan with:
  - Exact algebraic Conv + BatchNormalization folding
  - Automatic activation fusion (ReLU, Clip(0,6)/ReLU6, Sigmoid+Mul/SiLU, HardSwish, Sigmoid)
  - Automatic Conv + Residual Add fusion (post-act MobileNetV2/YOLOv8 & pre-act ResNet)
  - Optional Gray8 stem collapse (--gray8) or full 3-channel RGB (--rgb)
  - Automatic Balanced Winograd F(4x4, 3x3) (36 planes) + 4x24 FP32 packing
  - Optional W11A12 2x16_d2 vpmaddwd INT16 packing (--dtype vpmadd) on heavy convs
  - Fast [9, C] NHWC depthwise 3x3 packing for MobileNetV2/V3/EfficientNet
  - Automatic YOLOv8-style multi-scale Detect head recognition (DFL + NMS)
  - Static tensor-liveness slot allocation (zero steady-state heap allocations at runtime)
"""
from __future__ import annotations

import argparse
import math
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

try:
    import numpy as np  # type: ignore
except ImportError:
    np = None

MAGIC = b"VNMG0001"

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# Head kinds
HEAD_CLASSIFIER = 0
HEAD_YOLO_DETECT = 1
HEAD_RAW = 2

# Preprocess modes
PRE_RESIZE_01 = 0
PRE_RESIZE_IMAGENET = 1
PRE_LETTERBOX_01 = 2

# Activation codes
ACT_NONE = 0
ACT_RELU = 1
ACT_RELU6 = 2
ACT_SILU = 3
ACT_HARDSWISH = 4
ACT_SIGMOID = 5
ACT_GELU = 6

# Op flags
FLAG_POST_ACT_RES_ADD = 1
FLAG_PRE_ACT_RES_ADD = 2
FLAG_USE_VPMADD = 4

# Batched MatMul flags
BMM_FLAG_TRANS_B = 1
BMM_FLAG_HAS_SCALE = 2
BMM_FLAG_B_BROADCAST = 4
BMM_FLAG_HAS_BIAS = 8

# Elementwise sub-op codes (stored in GraphOp.extra)
ELEM_ADD = 0
ELEM_SUB = 1
ELEM_MUL = 2
ELEM_DIV = 3
ELEM_CLAMP = 4

# Elementwise broadcast modes (low 3 bits of GraphOp.flags; bit 3 = swap a/b)
ELEM_BCAST_FULL = 0
ELEM_BCAST_SCALAR = 1
ELEM_BCAST_CHANNEL = 2
ELEM_BCAST_CHANNEL_SLOT = 3
ELEM_BCAST_ROW_SLOT = 4
ELEM_FLAG_SWAP = 8

# Opcodes (must match aot_graph.blood)
OP_CONV1X1_4X24 = 1
OP_CONV1X1_VPMADD = 2
OP_CONV3X3_WINO4_4X24 = 3
OP_CONV3X3_WINO4_VPMADD = 4
OP_CONV_DW3X3 = 5
OP_CONV_IM2COL_4X24 = 6
OP_ADD = 7
OP_CONCAT = 8
OP_SPLIT = 9
OP_RESIZE2X = 10
OP_MAXPOOL = 11
OP_AVGPOOL = 12
OP_GLOBAL_AVGPOOL = 13
OP_GEMM = 14
OP_ACT = 15
OP_YOLO_DETECT_SCALE = 16
OP_CONV_DW_GENERAL = 17
OP_CONV3X3_S2_DIRECT_4X24 = 18
OP_FUSED_UP2X_CONCAT_1X1_4X24 = 19
OP_FUSED_UP2X_CONCAT_1X1_VPMADD = 20
OP_FUSED_CONCAT2_1X1_4X24 = 21
OP_FUSED_CONCAT2_1X1_VPMADD = 22
OP_YOLO_SPARSE_DETECT_SCALE = 23
OP_CONV3X3_S2_DIRECT_VPMADD = 24
OP_TRANSPOSE = 25
OP_BATCHED_MATMUL = 26
OP_SOFTMAX = 27
OP_LAYERNORM = 28
OP_ELEMWISE = 29
OP_PAD = 30

G_MAT_F4 = (
    ( 0.25,       0.0,       0.0      ),
    (-1.0 / 6.0, -1.0 / 6.0, -1.0 / 6.0),
    (-1.0 / 6.0,  1.0 / 6.0, -1.0 / 6.0),
    ( 1.0 / 6.0,  1.0 / 3.0,  2.0 / 3.0),
    ( 1.0 / 6.0, -1.0 / 3.0,  2.0 / 3.0),
    ( 0.0,        0.0,        1.0      ),
)


# ============================================================================
# Lightweight Pure-Python ONNX Protobuf Parser
# ============================================================================

def read_varint(buf: bytes, i: int) -> tuple[int, int]:
    val, shift = 0, 0
    while True:
        b = buf[i]
        i += 1
        val |= (b & 0x7F) << shift
        if not (b & 0x80):
            return val, i
        shift += 7


def to_signed64(v: int) -> int:
    return v - (1 << 64) if v >= (1 << 63) else v


def iter_fields(buf: bytes):
    i, n = 0, len(buf)
    while i < n:
        tag, i = read_varint(buf, i)
        fn, wt = tag >> 3, tag & 7
        if wt == 0:
            v, i = read_varint(buf, i)
        elif wt == 1:
            v = buf[i:i + 8]
            i += 8
        elif wt == 2:
            ln, i = read_varint(buf, i)
            v = buf[i:i + ln]
            i += ln
        elif wt == 5:
            v = buf[i:i + 4]
            i += 4
        else:
            raise ValueError(f"unsupported protobuf wire type {wt}")
        yield fn, wt, v


@dataclass
class OnnxTensor:
    name: str
    dims: list[int]
    dtype: int  # 1=FLOAT, 6=INT32, 7=INT64, 11=DOUBLE
    values: list[Any]


@dataclass
class OnnxNode:
    op_type: str
    name: str
    inputs: list[str]
    outputs: list[str]
    attrs: dict[str, Any]


@dataclass
class OnnxGraph:
    inputs: list[tuple[str, list[Any]]]
    outputs: list[tuple[str, list[Any]]]
    initializers: dict[str, OnnxTensor]
    nodes: list[OnnxNode]


def parse_tensor_proto(buf: bytes) -> OnnxTensor:
    name = ""
    dims: list[int] = []
    dt = 0
    raw = b""
    floats: list[float] = []
    ints32: list[int] = []
    ints64: list[int] = []
    doubles: list[float] = []
    for fn, wt, v in iter_fields(buf):
        if fn == 1:
            if wt == 0:
                dims.append(to_signed64(v))
            elif wt == 2:
                j = 0
                while j < len(v):
                    d, j = read_varint(v, j)
                    dims.append(to_signed64(d))
        elif fn == 2:
            dt = v
        elif fn == 4:
            if wt == 5:
                floats.append(struct.unpack("<f", v)[0])
            elif wt == 2:
                floats.extend(struct.unpack(f"<{len(v) // 4}f", v))
        elif fn == 5:
            if wt == 0:
                ints32.append(to_signed64(v))
            elif wt == 2:
                j = 0
                while j < len(v):
                    x, j = read_varint(v, j)
                    ints32.append(to_signed64(x))
        elif fn == 7:
            if wt == 0:
                ints64.append(to_signed64(v))
            elif wt == 2:
                j = 0
                while j < len(v):
                    x, j = read_varint(v, j)
                    ints64.append(to_signed64(x))
        elif fn == 8:
            name = v.decode("utf-8")
        elif fn == 9:
            raw = v
        elif fn == 10:
            if wt == 1:
                doubles.append(struct.unpack("<d", v)[0])
            elif wt == 2:
                doubles.extend(struct.unpack(f"<{len(v) // 8}d", v))

    values: list[Any] = []
    if dt == 1:  # FLOAT
        if raw:
            values = list(struct.unpack(f"<{len(raw) // 4}f", raw))
        else:
            values = floats
    elif dt == 7:  # INT64
        if raw:
            values = list(struct.unpack(f"<{len(raw) // 8}q", raw))
        else:
            values = ints64
    elif dt == 6:  # INT32
        if raw:
            values = list(struct.unpack(f"<{len(raw) // 4}i", raw))
        else:
            values = ints32
    elif dt == 11:  # DOUBLE
        if raw:
            values = list(struct.unpack(f"<{len(raw) // 8}d", raw))
        else:
            values = doubles
    elif dt == 2:  # UINT8
        if raw:
            values = list(raw)
        else:
            values = [x & 0xFF for x in ints32]
    elif dt == 3:  # INT8
        if raw:
            values = list(struct.unpack(f"<{len(raw)}b", raw))
        else:
            values = [x - 256 if x >= 128 else x for x in ints32]
    elif dt == 10:  # FLOAT16
        if raw:
            values = list(struct.unpack(f"<{len(raw) // 2}e", raw))
    return OnnxTensor(name=name, dims=dims, dtype=dt, values=values)


def parse_attribute_proto(buf: bytes) -> tuple[str, Any]:
    name = ""
    attr_type = 0
    f_val: float | None = None
    i_val: int | None = None
    s_val: str | None = None
    t_val: OnnxTensor | None = None
    floats: list[float] = []
    ints: list[int] = []
    for fn, wt, v in iter_fields(buf):
        if fn == 1:
            name = v.decode("utf-8")
        elif fn == 2:
            f_val = struct.unpack("<f", v)[0]
        elif fn == 3:
            i_val = to_signed64(v)
        elif fn == 4:
            s_val = v.decode("utf-8", errors="replace")
        elif fn == 5:
            t_val = parse_tensor_proto(v)
        elif fn == 7:
            if wt == 5:
                floats.append(struct.unpack("<f", v)[0])
            elif wt == 2:
                floats.extend(struct.unpack(f"<{len(v) // 4}f", v))
        elif fn == 8:
            if wt == 0:
                ints.append(to_signed64(v))
            elif wt == 2:
                j = 0
                while j < len(v):
                    x, j = read_varint(v, j)
                    ints.append(to_signed64(x))
        elif fn == 20:
            attr_type = v

    if attr_type == 1:
        return name, f_val if f_val is not None else 0.0
    if attr_type == 2:
        return name, i_val if i_val is not None else 0
    if attr_type == 3:
        return name, s_val if s_val is not None else ""
    if attr_type == 4:
        return name, t_val
    if attr_type == 6:
        return name, floats
    if attr_type == 7:
        return name, ints
    # Fallback when type tag is omitted
    if t_val is not None:
        return name, t_val
    if ints:
        return name, ints
    if floats:
        return name, floats
    if i_val is not None:
        return name, i_val
    if f_val is not None:
        return name, f_val
    if s_val is not None:
        return name, s_val
    return name, None


def parse_value_info(buf: bytes) -> tuple[str, list[Any]]:
    name = ""
    dims: list[Any] = []
    for fn, wt, v in iter_fields(buf):
        if fn == 1:
            name = v.decode("utf-8")
        elif fn == 2:
            for f2, _, v2 in iter_fields(v):
                if f2 == 1:  # tensor_type
                    for f3, _, v3 in iter_fields(v2):
                        if f3 == 2:  # shape
                            for f4, _, v4 in iter_fields(v3):
                                if f4 == 1:  # dim
                                    d: Any = None
                                    for f5, _, v5 in iter_fields(v4):
                                        if f5 == 1:
                                            d = to_signed64(v5)
                                        elif f5 == 2:
                                            d = v5.decode("utf-8")
                                    dims.append(d)
    return name, dims


def parse_onnx(path: Path) -> OnnxGraph:
    data = path.read_bytes()
    graph_buf = next(v for fn, wt, v in iter_fields(data) if fn == 7 and wt == 2)
    nodes: list[OnnxNode] = []
    initializers: dict[str, OnnxTensor] = {}
    raw_inputs: list[tuple[str, list[Any]]] = []
    outputs: list[tuple[str, list[Any]]] = []

    for fn, wt, v in iter_fields(graph_buf):
        if fn == 1 and wt == 2:
            op_type, name = "", ""
            ins: list[str] = []
            outs: list[str] = []
            attrs: dict[str, Any] = {}
            for f2, w2, v2 in iter_fields(v):
                if f2 == 1:
                    ins.append(v2.decode("utf-8"))
                elif f2 == 2:
                    outs.append(v2.decode("utf-8"))
                elif f2 == 3:
                    name = v2.decode("utf-8")
                elif f2 == 4:
                    op_type = v2.decode("utf-8")
                elif f2 == 5:
                    an, av = parse_attribute_proto(v2)
                    attrs[an] = av
            nodes.append(OnnxNode(op_type=op_type, name=name, inputs=ins, outputs=outs, attrs=attrs))
        elif fn == 5 and wt == 2:
            t = parse_tensor_proto(v)
            initializers[t.name] = t
        elif fn == 11 and wt == 2:
            raw_inputs.append(parse_value_info(v))
        elif fn == 12 and wt == 2:
            outputs.append(parse_value_info(v))

    inputs = [(nm, dims) for nm, dims in raw_inputs if nm not in initializers]
    return OnnxGraph(inputs=inputs, outputs=outputs, initializers=initializers, nodes=nodes)


# ============================================================================
# Weight Packing Helpers (numpy-accelerated when available, pure Python fallback)
# ============================================================================

def pack_conv_nhwc_24(w: list[float], oc: int, ic: int, kh: int, kw: int) -> list[float]:
    """Pack OIHW [oc, ic, kh, kw] -> [oc_pad/24, kh*kw*ic, 24] + tail [kh*kw*ic, rem] (NHWC K-order)."""
    oc_pad = ((oc + 7) // 8) * 8
    k_dim = kh * kw * ic
    blocks24 = oc_pad // 24
    rem = oc_pad - blocks24 * 24

    if np is not None:
        arr = np.asarray(w, dtype=np.float32).reshape(oc, ic, kh, kw)
        # Transpose to [kh, kw, ic, oc] -> [k_dim, oc]
        mat = np.transpose(arr, (2, 3, 1, 0)).reshape(k_dim, oc)
        if oc_pad > oc:
            pad = np.zeros((k_dim, oc_pad - oc), dtype=np.float32)
            mat = np.concatenate([mat, pad], axis=1)
        parts = []
        if blocks24 > 0:
            main = mat[:, :blocks24 * 24].reshape(k_dim, blocks24, 24)
            parts.append(np.transpose(main, (1, 0, 2)).reshape(-1))
        if rem > 0:
            parts.append(mat[:, blocks24 * 24:].reshape(-1))
        return np.concatenate(parts).tolist() if parts else []

    out = [0.0] * (oc_pad * k_dim)
    for nb in range(blocks24):
        block_base = nb * k_dim * 24
        for ky in range(kh):
            for kx in range(kw):
                for c in range(ic):
                    ki = (ky * kw + kx) * ic + c
                    dst = block_base + ki * 24
                    for lane in range(24):
                        o = nb * 24 + lane
                        if o < oc:
                            out[dst + lane] = w[((o * ic + c) * kh + ky) * kw + kx]
    if rem > 0:
        tail_base = blocks24 * k_dim * 24
        oc_t = blocks24 * 24
        for ky in range(kh):
            for kx in range(kw):
                for c in range(ic):
                    ki = (ky * kw + kx) * ic + c
                    dst = tail_base + ki * rem
                    for lane in range(rem):
                        o = oc_t + lane
                        if o < oc:
                            out[dst + lane] = w[((o * ic + c) * kh + ky) * kw + kx]
    return out


def pack_conv3x3_winograd4_24(w: list[float], oc: int, ic: int) -> list[float]:
    """Transform [oc, ic, 3, 3] via balanced F(4x4, 3x3) U = G*g*G^T, packed [36, oc/24, ic, 24] (+tail)."""
    assert oc % 8 == 0
    blocks24 = oc // 24
    rem = oc - blocks24 * 24
    oc_t = blocks24 * 24

    if np is not None:
        g = np.asarray(w, dtype=np.float64).reshape(oc, ic, 3, 3)
        gm = np.asarray(G_MAT_F4, dtype=np.float64)  # [6, 3]
        # u[o, c, i, j] = sum_{a,b} gm[i, a] * g[o, c, a, b] * gm[j, b]
        u = np.einsum("ia,ocab,jb->ijco", gm, g, gm).astype(np.float32)  # [6, 6, ic, oc]
        u = u.reshape(36, ic, oc)
        parts = []
        for p in range(36):
            mat = u[p]  # [ic, oc]
            if blocks24 > 0:
                main = mat[:, :oc_t].reshape(ic, blocks24, 24)
                parts.append(np.transpose(main, (1, 0, 2)).reshape(-1))
            if rem > 0:
                parts.append(mat[:, oc_t:].reshape(-1))
        return np.concatenate(parts).tolist()

    point_stride = oc * ic
    out = [0.0] * (36 * point_stride)
    for o in range(oc):
        if o < oc_t:
            nb = o // 24
            lane = o % 24
            base_in_plane = nb * ic * 24
            stride_c = 24
        else:
            lane = o - oc_t
            base_in_plane = blocks24 * ic * 24
            stride_c = rem
        for c in range(ic):
            base = (o * ic + c) * 9
            g_m = [[w[base + r * 3 + col] for col in range(3)] for r in range(3)]
            tmp = [
                [sum(G_MAT_F4[i][k] * g_m[k][j] for k in range(3)) for j in range(3)]
                for i in range(6)
            ]
            for i in range(6):
                for j in range(6):
                    u_ij = sum(tmp[i][k] * G_MAT_F4[j][k] for k in range(3))
                    p = i * 6 + j
                    out[p * point_stride + base_in_plane + c * stride_c + lane] = u_ij
    return out


def pack_vpmadd_1x1_i16(w: list[float], oc: int, ic: int, qmax: int = 1023) -> tuple[list[int], list[float]]:
    """Quantize 1x1 [oc, ic] to W11 i16 and pack [oc/16, ic/2, 32] for AVX2 vpmaddwd."""
    assert oc % 16 == 0 and ic % 16 == 0
    kp = ic // 2
    if np is not None:
        arr = np.asarray(w, dtype=np.float64).reshape(oc, ic)
        amax = np.max(np.abs(arr), axis=1)
        scale = np.where(amax > 1e-12, amax / float(qmax), 1.0)
        q = np.clip(np.rint(arr / scale[:, None]), -qmax, qmax).astype(np.int16)
        # Reshape [oc/16, 2, 8, kp, 2] -> transpose [oc/16, kp, 2, 8, 2] -> flat
        q_blk = q.reshape(oc // 16, 2, 8, kp, 2)
        packed = np.transpose(q_blk, (0, 3, 1, 2, 4)).reshape(-1)
        neg_scales = (-scale).astype(np.float32)
        return packed.tolist(), neg_scales.tolist()

    out = [0] * (oc * ic)
    neg_scales = [0.0] * oc
    for o in range(oc):
        row_off = o * ic
        amax = max(abs(w[row_off + c]) for c in range(ic))
        scale = amax / float(qmax) if amax > 1e-12 else 1.0
        inv_s = 1.0 / scale
        neg_scales[o] = -scale
        nb = o // 16
        lane = o % 16
        half = lane // 8
        sub = lane % 8
        blk_base = nb * kp * 32 + half * 16 + sub * 2
        for ki in range(kp):
            q0 = max(-qmax, min(qmax, int(round(w[row_off + ki * 2] * inv_s))))
            q1 = max(-qmax, min(qmax, int(round(w[row_off + ki * 2 + 1] * inv_s))))
            dst = blk_base + ki * 32
            out[dst] = q0
            out[dst + 1] = q1
    return out, neg_scales


def pack_vpmadd_wino4_i16(w: list[float], oc: int, ic: int, qmax: int = 1023) -> tuple[list[int], list[float]]:
    """Transform [oc, ic, 3, 3] via balanced F(4x4, 3x3), quantize W11 i16, pack [36, oc/16, ic/2, 32]."""
    assert oc % 16 == 0 and ic % 16 == 0
    kp = ic // 2
    if np is not None:
        g = np.asarray(w, dtype=np.float64).reshape(oc, ic, 3, 3)
        gm = np.asarray(G_MAT_F4, dtype=np.float64)
        u = np.einsum("ia,ocab,jb->ijoc", gm, g, gm).reshape(36, oc, ic)
        amax = np.max(np.abs(u), axis=2)  # [36, oc]
        scale = np.where(amax > 1e-12, amax / float(qmax), 1.0)
        q = np.clip(np.rint(u / scale[:, :, None]), -qmax, qmax).astype(np.int16)
        q_blk = q.reshape(36, oc // 16, 2, 8, kp, 2)
        packed = np.transpose(q_blk, (0, 1, 4, 2, 3, 5)).reshape(-1)
        neg_scales = (-scale).astype(np.float32).reshape(-1)
        return packed.tolist(), neg_scales.tolist()

    plane_stride = oc * ic
    u_planes = [[0.0] * plane_stride for _ in range(36)]
    for o in range(oc):
        for c in range(ic):
            base = (o * ic + c) * 9
            g_m = [[w[base + r * 3 + col] for col in range(3)] for r in range(3)]
            tmp = [
                [sum(G_MAT_F4[i][k] * g_m[k][j] for k in range(3)) for j in range(3)]
                for i in range(6)
            ]
            for i in range(6):
                for j in range(6):
                    u_planes[i * 6 + j][o * ic + c] = sum(tmp[i][k] * G_MAT_F4[j][k] for k in range(3))
    out = [0] * (36 * plane_stride)
    neg_scales = [0.0] * (36 * oc)
    for p in range(36):
        up = u_planes[p]
        p_out = p * plane_stride
        for o in range(oc):
            row_off = o * ic
            amax = max(abs(up[row_off + c]) for c in range(ic))
            scale = amax / float(qmax) if amax > 1e-12 else 1.0
            inv_s = 1.0 / scale
            neg_scales[p * oc + o] = -scale
            nb = o // 16
            lane = o % 16
            half = lane // 8
            sub = lane % 8
            blk_base = p_out + nb * kp * 32 + half * 16 + sub * 2
            for ki in range(kp):
                q0 = max(-qmax, min(qmax, int(round(up[row_off + ki * 2] * inv_s))))
                q1 = max(-qmax, min(qmax, int(round(up[row_off + ki * 2 + 1] * inv_s))))
                dst = blk_base + ki * 32
                out[dst] = q0
                out[dst + 1] = q1
    return out, neg_scales


def pack_vpmadd_s2_i16(w: list[float], oc: int, ic: int, qmax: int = 511) -> tuple[list[int], list[float]]:
    """Quantize 3x3 s=2 [oc, ic, 3, 3] to W10 i16 ([-511, 511]) in NHWC K-order
    and pack [oc/16, 9*(ic/2), 32] for direct zero-im2col 256-bit vpmaddwd.
    Overflow-proof even at K=1152: 1152 * 2047 * 511 = 1.205e9 < 2^31.
    """
    assert oc % 16 == 0 and ic % 16 == 0
    k_dim = 9 * ic
    if np is not None:
        arr = np.asarray(w, dtype=np.float64).reshape(oc, ic, 3, 3)
        w_nhwc = np.transpose(arr, (0, 2, 3, 1)).reshape(oc, k_dim)
        amax = np.max(np.abs(w_nhwc), axis=1)
        scale = np.where(amax > 1e-12, amax / float(qmax), 1.0)
        q = np.clip(np.rint(w_nhwc / scale[:, None]), -qmax, qmax).astype(np.int16)
        kp = k_dim // 2
        q_blk = q.reshape(oc // 16, 2, 8, kp, 2)
        packed = np.transpose(q_blk, (0, 3, 1, 2, 4)).reshape(-1)
        neg_scales = (-scale).astype(np.float32)
        return packed.tolist(), neg_scales.tolist()

    w_nhwc = [0.0] * (oc * k_dim)
    for o in range(oc):
        dst_o = o * k_dim
        for ky in range(3):
            for kx in range(3):
                tap_off = dst_o + (ky * 3 + kx) * ic
                for c in range(ic):
                    w_nhwc[tap_off + c] = w[((o * ic + c) * 3 + ky) * 3 + kx]
    return pack_vpmadd_1x1_i16(w_nhwc, oc, k_dim, qmax=qmax)


def reorder_1x1_weights_ab(w: list[float], oc: int, c_first: int, c_second: int) -> list[float]:
    """Swap input channel order of 1x1 [oc, c_first + c_second] -> [oc, c_second + c_first]."""
    ic = c_first + c_second
    if np is not None:
        arr = np.asarray(w, dtype=np.float32).reshape(oc, ic)
        swapped = np.concatenate([arr[:, c_first:], arr[:, :c_first]], axis=1)
        return swapped.reshape(-1).tolist()
    out = [0.0] * (oc * ic)
    for o in range(oc):
        src = o * ic
        out[src:src + c_second] = w[src + c_first:src + ic]
        out[src + c_second:src + ic] = w[src:src + c_first]
    return out


def pack_dw_kc(w: list[float], c: int, kh: int, kw: int) -> list[float]:
    """Pack depthwise [C, 1, kh, kw] -> [kh*kw, C] for contiguous AVX2 vector streaming."""
    kk = kh * kw
    if np is not None:
        arr = np.asarray(w, dtype=np.float32).reshape(c, kk)
        return arr.T.reshape(-1).tolist()
    out = [0.0] * (kk * c)
    for ch in range(c):
        base = ch * kk
        for k in range(kk):
            out[k * c + ch] = w[base + k]
    return out


# ============================================================================
# High-Level IR & Graph Lowering / Fusion
# ============================================================================

@dataclass
class IROp:
    kind: str
    inputs: list[str]
    outputs: list[str]
    attrs: dict[str, Any] = field(default_factory=dict)
    weight: list[float] | None = None
    bias: list[float] | None = None
    act: int = ACT_NONE
    res_input: str | None = None
    res_pre_act: bool = False


def get_consumers(nodes: list[OnnxNode]) -> dict[str, list[int]]:
    cons: dict[str, list[int]] = {}
    for idx, n in enumerate(nodes):
        for inp in n.inputs:
            if inp:
                cons.setdefault(inp, []).append(idx)
    return cons


def fold_conv_bn(
    w: list[float],
    b: list[float],
    oc: int,
    gamma: list[float],
    beta: list[float],
    mean: list[float],
    var: list[float],
    eps: float,
) -> tuple[list[float], list[float]]:
    per_o = len(w) // oc
    w_new = list(w)
    b_new = [0.0] * oc
    for o in range(oc):
        inv_std = gamma[o] / math.sqrt(var[o] + eps)
        base = o * per_o
        for i in range(per_o):
            w_new[base + i] = w[base + i] * inv_std
        b_new[o] = (b[o] - mean[o]) * inv_std + beta[o]
    return w_new, b_new


def dequantize_tensor(
    x_t: OnnxTensor,
    scale_t: OnnxTensor,
    zp_t: OnnxTensor | None,
    axis: int | None = None,
    out_name: str = "",
) -> OnnxTensor:
    """Offline dequantization: y = (x - zp) * scale (scalar or per-channel)."""
    dims = list(x_t.dims)
    sc_vals = [float(v) for v in scale_t.values]
    zp_vals = [float(v) for v in zp_t.values] if (zp_t is not None and zp_t.values) else [0.0]

    if np is not None:
        arr = np.asarray(x_t.values, dtype=np.float32)
        if dims:
            arr = arr.reshape(dims)
        if len(sc_vals) == 1:
            sc = np.float32(sc_vals[0])
            zp = np.float32(zp_vals[0])
            out = (arr - zp) * sc
        else:
            ndim = len(dims)
            ax = axis if axis is not None else (0 if (ndim > 0 and dims[0] == len(sc_vals)) else 1)
            if ax < 0:
                ax += ndim
            if ax >= ndim or dims[ax] != len(sc_vals):
                ax = next((i for i, d in enumerate(dims) if d == len(sc_vals)), 0)
            bshape = [1] * ndim
            bshape[ax] = len(sc_vals)
            sc = np.asarray(sc_vals, dtype=np.float32).reshape(bshape)
            if len(zp_vals) == len(sc_vals):
                zp = np.asarray(zp_vals, dtype=np.float32).reshape(bshape)
            else:
                zp = np.float32(zp_vals[0])
            out = (arr - zp) * sc
        return OnnxTensor(name=out_name, dims=dims, dtype=1, values=out.reshape(-1).tolist())

    # Pure-Python fallback
    if len(sc_vals) == 1:
        sc0 = sc_vals[0]
        zp0 = zp_vals[0]
        vals = [(float(v) - zp0) * sc0 for v in x_t.values]
        return OnnxTensor(name=out_name, dims=dims, dtype=1, values=vals)
    ndim = len(dims)
    ax = axis if axis is not None else (0 if (ndim > 0 and dims[0] == len(sc_vals)) else 1)
    if ax < 0:
        ax += ndim
    if ax >= ndim or dims[ax] != len(sc_vals):
        ax = next((i for i, d in enumerate(dims) if d == len(sc_vals)), 0)
    inner = 1
    for d in dims[ax + 1:]:
        inner *= d
    ax_len = dims[ax]
    vals = [0.0] * len(x_t.values)
    for idx, v in enumerate(x_t.values):
        ch = (idx // inner) % ax_len
        zp = zp_vals[ch] if len(zp_vals) == ax_len else zp_vals[0]
        vals[idx] = (float(v) - zp) * sc_vals[ch]
    return OnnxTensor(name=out_name, dims=dims, dtype=1, values=vals)


def qdq_activation_clamp(scale_t: OnnxTensor, zp_t: OnnxTensor | None) -> tuple[float, float] | None:
    """If QuantizeLinear/QLinear output uses UINT8 with zero_point=0, it encodes fused ReLU/Clip(0, 255*scale)."""
    if zp_t is None or zp_t.dtype != 2 or not zp_t.values or not scale_t.values:
        return None
    if len(scale_t.values) == 1 and int(zp_t.values[0]) == 0:
        hi = 255.0 * float(scale_t.values[0])
        if hi > 0.0:
            return (0.0, hi)
    return None


def lower_qdq_and_quant_nodes(
    raw_nodes: list[OnnxNode],
    inits: dict[str, OnnxTensor],
) -> tuple[list[OnnxNode], dict[str, int], dict[str, str]]:
    """Lower QDQ (QuantizeLinear/DequantizeLinear), Dynamic INT8 (DynamicQuantizeLinear+ConvInteger),
    and QOperator (QLinearConv/QLinearMatMul/QLinearAdd/QLinearGlobalAveragePool) nodes into clean
    standard FP32 ONNX nodes with offline-dequantized weights & biases.
    """
    qstats = {"dq_weights": 0, "qdq_acts": 0, "conv_integer": 0, "qlinear_ops": 0}
    nodes = list(raw_nodes)

    # 1. Offline-fold constant DequantizeLinear(const_q, scale, zp) -> inits[out]
    rem_nodes: list[OnnxNode] = []
    for n in nodes:
        if n.op_type == "DequantizeLinear" and n.inputs[0] in inits:
            x_t = inits[n.inputs[0]]
            sc_t = inits[n.inputs[1]]
            zp_t = inits[n.inputs[2]] if (len(n.inputs) >= 3 and n.inputs[2] and n.inputs[2] in inits) else None
            ax = n.attrs.get("axis")
            inits[n.outputs[0]] = dequantize_tensor(x_t, sc_t, zp_t, axis=ax, out_name=n.outputs[0])
            qstats["dq_weights"] += 1
            continue
        rem_nodes.append(n)
    nodes = rem_nodes

    # 2. Lower DynamicQuantizeLinear + ConvInteger + Cast + Mul + Mul + [Add] -> standard Conv
    cons = get_consumers(nodes)
    dql_map: dict[str, tuple[int, str, str, str]] = {}  # xq -> (dql_idx, x_orig, xsc, xzp)
    for idx, n in enumerate(nodes):
        if n.op_type == "DynamicQuantizeLinear" and len(n.outputs) >= 3:
            dql_map[n.outputs[0]] = (idx, n.inputs[0], n.outputs[1], n.outputs[2])

    skip_idx: set[int] = set()
    replaced_nodes: dict[int, list[OnnxNode]] = {}
    for idx, n in enumerate(nodes):
        if n.op_type != "ConvInteger":
            continue
        xq = n.inputs[0]
        if xq not in dql_map:
            continue
        dql_idx, x_orig, xsc, _xzp = dql_map[xq]
        w_q_name = n.inputs[1]
        w_q = inits[w_q_name]
        w_zp = inits[n.inputs[3]] if (len(n.inputs) >= 4 and n.inputs[3] and n.inputs[3] in inits) else None
        ci_out = n.outputs[0]

        # Expect Cast(ci_out, to=FLOAT)
        ci_cons = cons.get(ci_out, [])
        if len(ci_cons) != 1 or nodes[ci_cons[0]].op_type != "Cast":
            raise ValueError(f"ConvInteger {n.name} not followed by Cast")
        cast_idx = ci_cons[0]
        f32_out = nodes[cast_idx].outputs[0]

        # Match scale multiply pattern:
        #   Pattern A: sc = Mul(xsc, w_scale); mul = Mul(f32_out, sc)
        #   Pattern B: t = Mul(f32_out, xsc); mul = Mul(t, w_scale)
        f32_cons = cons.get(f32_out, [])
        if len(f32_cons) != 1 or nodes[f32_cons[0]].op_type != "Mul":
            raise ValueError(f"ConvInteger Cast {nodes[cast_idx].name} not followed by Mul")
        mul1_idx = f32_cons[0]
        mul1 = nodes[mul1_idx]
        other1 = mul1.inputs[1] if mul1.inputs[0] == f32_out else mul1.inputs[0]

        w_scale_t: OnnxTensor | None = None
        mul_out = ""
        consumed_muls: list[int] = [mul1_idx]
        if other1 == xsc:
            # Pattern B: mul1 = f32 * xsc, followed by mul2 = mul1 * w_scale
            m2_cons = cons.get(mul1.outputs[0], [])
            assert len(m2_cons) == 1 and nodes[m2_cons[0]].op_type == "Mul"
            mul2_idx = m2_cons[0]
            mul2 = nodes[mul2_idx]
            ws_name = mul2.inputs[1] if mul2.inputs[0] == mul1.outputs[0] else mul2.inputs[0]
            w_scale_t = inits[ws_name]
            mul_out = mul2.outputs[0]
            consumed_muls.append(mul2_idx)
        else:
            # Pattern A: other1 is sc = Mul(xsc, w_scale)
            sc_prod = next((i for i, nd in enumerate(nodes) if other1 in nd.outputs), None)
            assert sc_prod is not None and nodes[sc_prod].op_type == "Mul"
            sc_node = nodes[sc_prod]
            ws_name = sc_node.inputs[1] if sc_node.inputs[0] == xsc else sc_node.inputs[0]
            w_scale_t = inits[ws_name]
            mul_out = mul1.outputs[0]
            consumed_muls.append(sc_prod)

        # Optional bias Add(mul_out, bias_init)
        final_out = mul_out
        bias_name = ""
        m_cons = cons.get(mul_out, [])
        if len(m_cons) == 1 and nodes[m_cons[0]].op_type == "Add":
            add_idx = m_cons[0]
            add_n = nodes[add_idx]
            b_cand = add_n.inputs[1] if add_n.inputs[0] == mul_out else add_n.inputs[0]
            if b_cand in inits:
                b_raw = inits[b_cand]
                oc = w_q.dims[0]
                if len(b_raw.values) == oc:
                    bias_name = f"__convint_b_{idx}"
                    inits[bias_name] = OnnxTensor(name=bias_name, dims=[oc], dtype=1, values=list(b_raw.values))
                    final_out = add_n.outputs[0]
                    skip_idx.add(add_idx)

        # Offline dequantize weight (per-OC or per-tensor)
        w_f32_name = f"__convint_w_{idx}"
        sc_flat = OnnxTensor(name="", dims=[len(w_scale_t.values)], dtype=1, values=list(w_scale_t.values))
        inits[w_f32_name] = dequantize_tensor(w_q, sc_flat, w_zp, axis=0, out_name=w_f32_name)

        conv_ins = [x_orig, w_f32_name] + ([bias_name] if bias_name else [])
        replaced_nodes[idx] = [OnnxNode(
            op_type="Conv",
            name=n.name or f"ConvInt_{idx}",
            inputs=conv_ins,
            outputs=[final_out],
            attrs=dict(n.attrs),
        )]
        skip_idx.add(dql_idx)
        skip_idx.add(cast_idx)
        for mi in consumed_muls:
            skip_idx.add(mi)
        qstats["conv_integer"] += 1

    if replaced_nodes:
        next_nodes: list[OnnxNode] = []
        for idx, n in enumerate(nodes):
            if idx in replaced_nodes:
                next_nodes.extend(replaced_nodes[idx])
            elif idx not in skip_idx:
                next_nodes.append(n)
        nodes = next_nodes

    # 3. Lower QOperator nodes (QLinearConv, QLinearMatMul, QLinearAdd, QLinearGlobalAveragePool)
    #    and activation QuantizeLinear / DequantizeLinear (QDQ)
    q_alias: dict[str, str] = {}

    def q_res(t: str) -> str:
        while t in q_alias:
            t = q_alias[t]
        return t

    # Track last clamp (lo, hi) on each tensor to avoid redundant identical clamps across Reshape
    clamped_range: dict[str, tuple[float, float]] = {}
    out_nodes: list[OnnxNode] = []

    for idx, n in enumerate(nodes):
        if n.op_type == "QuantizeLinear":
            src = q_res(n.inputs[0])
            sc_t = inits[n.inputs[1]]
            zp_t = inits[n.inputs[2]] if (len(n.inputs) >= 3 and n.inputs[2] and n.inputs[2] in inits) else None
            rng = qdq_activation_clamp(sc_t, zp_t)
            if rng is not None and clamped_range.get(src) != rng:
                lo, hi = rng
                out_nodes.append(OnnxNode(
                    op_type="Clip",
                    name=f"__qdq_clip_{idx}",
                    inputs=[src],
                    outputs=[n.outputs[0]],
                    attrs={"min": lo, "max": hi},
                ))
                clamped_range[n.outputs[0]] = rng
            else:
                q_alias[n.outputs[0]] = src
                if src in clamped_range:
                    clamped_range[n.outputs[0]] = clamped_range[src]
            qstats["qdq_acts"] += 1
            continue

        if n.op_type == "DequantizeLinear":
            src = q_res(n.inputs[0])
            q_alias[n.outputs[0]] = src
            if src in clamped_range:
                clamped_range[n.outputs[0]] = clamped_range[src]
            qstats["qdq_acts"] += 1
            continue

        if n.op_type == "QLinearConv":
            # Inputs: [x, x_scale, x_zp, w, w_scale, w_zp, y_scale, y_zp, (optional B)]
            x_in = q_res(n.inputs[0])
            x_sc = float(inits[n.inputs[1]].values[0])
            w_t = inits[n.inputs[3]]
            w_sc_t = inits[n.inputs[4]]
            w_zp_t = inits[n.inputs[5]]
            y_sc_t = inits[n.inputs[6]]
            y_zp_t = inits[n.inputs[7]]

            w_f32_name = f"__qlconv_w_{idx}"
            inits[w_f32_name] = dequantize_tensor(w_t, w_sc_t, w_zp_t, axis=0, out_name=w_f32_name)
            oc = w_t.dims[0]
            conv_ins = [x_in, w_f32_name]
            if len(n.inputs) >= 9 and n.inputs[8] and n.inputs[8] in inits:
                b_q = inits[n.inputs[8]]
                w_scs = [float(v) for v in w_sc_t.values]
                b_vals = [
                    float(b_q.values[o]) * x_sc * (w_scs[o] if len(w_scs) == oc else w_scs[0])
                    for o in range(oc)
                ]
                b_f32_name = f"__qlconv_b_{idx}"
                inits[b_f32_name] = OnnxTensor(name=b_f32_name, dims=[oc], dtype=1, values=b_vals)
                conv_ins.append(b_f32_name)

            rng = qdq_activation_clamp(y_sc_t, y_zp_t)
            if rng is not None:
                conv_out = f"__qlconv_raw_{idx}"
                out_nodes.append(OnnxNode(
                    op_type="Conv", name=n.name, inputs=conv_ins, outputs=[conv_out], attrs=dict(n.attrs),
                ))
                out_nodes.append(OnnxNode(
                    op_type="Clip", name=f"__qlconv_clip_{idx}",
                    inputs=[conv_out], outputs=[n.outputs[0]], attrs={"min": rng[0], "max": rng[1]},
                ))
                clamped_range[n.outputs[0]] = rng
            else:
                out_nodes.append(OnnxNode(
                    op_type="Conv", name=n.name, inputs=conv_ins, outputs=[n.outputs[0]], attrs=dict(n.attrs),
                ))
            qstats["qlinear_ops"] += 1
            continue

        if n.op_type == "QLinearMatMul":
            # Inputs: [a, a_scale, a_zp, b, b_scale, b_zp, y_scale, y_zp]
            a_in = q_res(n.inputs[0])
            b_in = q_res(n.inputs[3])
            if b_in in inits:
                b_f32_name = f"__qlmm_w_{idx}"
                inits[b_f32_name] = dequantize_tensor(inits[b_in], inits[n.inputs[4]], inits[n.inputs[5]], out_name=b_f32_name)
                b_in = b_f32_name
            out_nodes.append(OnnxNode(
                op_type="MatMul", name=n.name, inputs=[a_in, b_in], outputs=[n.outputs[0]], attrs={},
            ))
            qstats["qlinear_ops"] += 1
            continue

        if n.op_type == "QLinearAdd":
            # Inputs: [a, a_scale, a_zp, b, b_scale, b_zp, c_scale, c_zp]
            a_in = q_res(n.inputs[0])
            b_in = q_res(n.inputs[3])
            if a_in in inits:
                af_name = f"__qladd_a_{idx}"
                inits[af_name] = dequantize_tensor(inits[a_in], inits[n.inputs[1]], inits[n.inputs[2]], out_name=af_name)
                a_in = af_name
            if b_in in inits:
                bf_name = f"__qladd_b_{idx}"
                inits[bf_name] = dequantize_tensor(inits[b_in], inits[n.inputs[4]], inits[n.inputs[5]], out_name=bf_name)
                b_in = bf_name
            c_sc_t = inits[n.inputs[6]]
            c_zp_t = inits[n.inputs[7]]
            rng = qdq_activation_clamp(c_sc_t, c_zp_t)
            if rng is not None:
                raw_out = f"__qladd_raw_{idx}"
                out_nodes.append(OnnxNode(op_type="Add", name=n.name, inputs=[a_in, b_in], outputs=[raw_out], attrs={}))
                out_nodes.append(OnnxNode(
                    op_type="Clip", name=f"__qladd_clip_{idx}",
                    inputs=[raw_out], outputs=[n.outputs[0]], attrs={"min": rng[0], "max": rng[1]},
                ))
                clamped_range[n.outputs[0]] = rng
            else:
                out_nodes.append(OnnxNode(op_type="Add", name=n.name, inputs=[a_in, b_in], outputs=[n.outputs[0]], attrs={}))
            qstats["qlinear_ops"] += 1
            continue

        if n.op_type == "QLinearGlobalAveragePool":
            x_in = q_res(n.inputs[0])
            y_sc_t = inits[n.inputs[3]] if (len(n.inputs) >= 4 and n.inputs[3] in inits) else None
            y_zp_t = inits[n.inputs[4]] if (len(n.inputs) >= 5 and n.inputs[4] in inits) else None
            rng = qdq_activation_clamp(y_sc_t, y_zp_t) if y_sc_t is not None else None
            if rng is not None:
                raw_out = f"__qlgap_raw_{idx}"
                out_nodes.append(OnnxNode(
                    op_type="GlobalAveragePool", name=n.name, inputs=[x_in], outputs=[raw_out], attrs={},
                ))
                out_nodes.append(OnnxNode(
                    op_type="Clip", name=f"__qlgap_clip_{idx}",
                    inputs=[raw_out], outputs=[n.outputs[0]], attrs={"min": rng[0], "max": rng[1]},
                ))
                clamped_range[n.outputs[0]] = rng
            else:
                out_nodes.append(OnnxNode(
                    op_type="GlobalAveragePool", name=n.name, inputs=[x_in], outputs=[n.outputs[0]], attrs={},
                ))
            qstats["qlinear_ops"] += 1
            continue

        # Rewrite inputs through q_alias for all other nodes
        new_ins = [q_res(x) if x else x for x in n.inputs]
        if n.op_type == "Reshape" and new_ins and new_ins[0] in clamped_range:
            clamped_range[n.outputs[0]] = clamped_range[new_ins[0]]
        out_nodes.append(OnnxNode(
            op_type=n.op_type, name=n.name, inputs=new_ins, outputs=list(n.outputs), attrs=dict(n.attrs),
        ))

    # Also resolve any graph output aliased through trailing DequantizeLinear
    return out_nodes, qstats, q_alias


def detect_yolo_head(
    nodes: list[OnnxNode],
    inits: dict[str, OnnxTensor],
    graph_out: str,
) -> tuple[set[int], list[tuple[str, str]], int, int] | None:
    """Detect YOLOv8-style multi-scale Detect tail:
       Concat(box_decoded, Sigmoid(cls_all)) -> predictions,
       where box_all & cls_all come from Split(Concat_scales(Reshape(Concat(cv2_s, cv3_s)))).
       Returns (tail_node_indices, [(box_t, cls_t), ...], num_classes, reg_max) or None.
    """
    prod: dict[str, int] = {}
    for i, n in enumerate(nodes):
        for o in n.outputs:
            prod[o] = i

    if graph_out not in prod:
        return None
    last_idx = prod[graph_out]
    last = nodes[last_idx]
    if last.op_type != "Concat" or len(last.inputs) != 2:
        return None

    # Identify Sigmoid branch (class scores)
    sig_idx = None
    for inp in last.inputs:
        if inp in prod and nodes[prod[inp]].op_type == "Sigmoid":
            sig_idx = prod[inp]
    if sig_idx is None:
        return None
    sig_node = nodes[sig_idx]
    if sig_node.inputs[0] not in prod:
        return None
    split_idx = prod[sig_node.inputs[0]]
    split_node = nodes[split_idx]
    if split_node.op_type != "Split" or len(split_node.outputs) != 2:
        return None

    # Verify split sizes are [4*reg_max, num_classes]
    splits = None
    if "split" in split_node.attrs and isinstance(split_node.attrs["split"], list):
        splits = [int(x) for x in split_node.attrs["split"]]
    elif len(split_node.inputs) > 1 and split_node.inputs[1] in inits:
        splits = [int(x) for x in inits[split_node.inputs[1]].values]
    if not splits or len(splits) != 2 or splits[0] % 4 != 0:
        return None
    reg_max = splits[0] // 4
    num_classes = splits[1]

    cat_all_idx = prod.get(split_node.inputs[0])
    if cat_all_idx is None or nodes[cat_all_idx].op_type != "Concat":
        return None
    cat_all = nodes[cat_all_idx]

    scale_pairs: list[tuple[str, str]] = []
    scale_tail_nodes: set[int] = {cat_all_idx, split_idx}
    for s_inp in cat_all.inputs:
        r_idx = prod.get(s_inp)
        if r_idx is None or nodes[r_idx].op_type != "Reshape":
            return None
        c_idx = prod.get(nodes[r_idx].inputs[0])
        if c_idx is None or nodes[c_idx].op_type != "Concat" or len(nodes[c_idx].inputs) != 2:
            return None
        scale_tail_nodes.add(r_idx)
        scale_tail_nodes.add(c_idx)
        scale_pairs.append((nodes[c_idx].inputs[0], nodes[c_idx].inputs[1]))

    # Collect all nodes reachable forward from scale_tail_nodes (the DFL + decode tail)
    tail: set[int] = set(scale_tail_nodes)
    changed = True
    while changed:
        changed = False
        produced_by_tail = {o for idx in tail for o in nodes[idx].outputs}
        for i, n in enumerate(nodes):
            if i in tail:
                continue
            if any(inp in produced_by_tail for inp in n.inputs):
                tail.add(i)
                changed = True
    if last_idx not in tail:
        return None
    return tail, scale_pairs, num_classes, reg_max


def _resolve_reshape_dims(in_dims4: tuple[int, int, int, int], target: list[int]) -> tuple[int, int, int, int]:
    total = in_dims4[0] * in_dims4[1] * in_dims4[2] * in_dims4[3]
    out: list[int] = []
    neg_idx = -1
    known = 1
    for i, d in enumerate(target):
        if d == -1:
            neg_idx = i
            out.append(1)
        elif d == 0:
            # Copy corresponding dim from in_dims4 (aligned from right if len < 4)
            shift = 4 - len(target)
            v = in_dims4[shift + i] if 0 <= shift + i < 4 else 1
            out.append(v)
            known *= v
        else:
            out.append(int(d))
            known *= int(d)
    if neg_idx >= 0:
        out[neg_idx] = total // known
    while len(out) < 4:
        out.insert(0, 1)
    assert len(out) == 4, f"Reshape to >4D not supported: {out}"
    return (out[0], out[1], out[2], out[3])


def _normalize_perm4(perm: list[int]) -> tuple[int, int, int, int]:
    k = len(perm)
    assert 2 <= k <= 4, f"Transpose rank must be 2..4, got perm={perm}"
    shift = 4 - k
    p4 = list(range(shift)) + [p + shift for p in perm]
    return (p4[0], p4[1], p4[2], p4[3])


def compile_onnx_to_veinsm(
    src: Path,
    dst: Path,
    color: str,
    norm: str,
    dtype: str,
    input_size: tuple[int, int] | None,
    disable_winograd: bool = False,
) -> dict[str, Any]:
    g = parse_onnx(src)
    assert len(g.inputs) >= 1, "ONNX graph has no inputs"
    assert len(g.outputs) >= 1, "ONNX graph has no outputs"

    in_name, in_dims = g.inputs[0]
    out_name, _ = g.outputs[0]

    # Materialize Constant nodes into initializers
    inits: dict[str, OnnxTensor] = dict(g.initializers)
    raw_nodes: list[OnnxNode] = []
    for n in g.nodes:
        if n.op_type == "Constant" and "value" in n.attrs and isinstance(n.attrs["value"], OnnxTensor):
            t = n.attrs["value"]
            inits[n.outputs[0]] = OnnxTensor(name=n.outputs[0], dims=t.dims, dtype=t.dtype, values=t.values)
        else:
            raw_nodes.append(n)

    # Lower QDQ (QuantizeLinear/DequantizeLinear), Dynamic INT8 (ConvInteger), and QLinear* ops!
    raw_nodes, qstats, q_alias = lower_qdq_and_quant_nodes(raw_nodes, inits)
    while out_name in q_alias:
        out_name = q_alias[out_name]

    # Resolve input shape (supports 4D NCHW [1, C, H, W], 3D [1, N, C], and 2D [N, C])
    is_seq_input = False
    if len(in_dims) == 4:
        orig_in_c = int(in_dims[1]) if isinstance(in_dims[1], int) else 3
        if input_size is not None:
            in_h, in_w = input_size
        else:
            assert isinstance(in_dims[2], int) and isinstance(in_dims[3], int), (
                f"dynamic input spatial dims {in_dims}; pass --input-size H,W"
            )
            in_h, in_w = int(in_dims[2]), int(in_dims[3])
    elif len(in_dims) == 3:
        is_seq_input = True
        in_h = int(in_dims[0]) if isinstance(in_dims[0], int) else 1
        in_w = int(in_dims[1]) if isinstance(in_dims[1], int) else 1
        orig_in_c = int(in_dims[2]) if isinstance(in_dims[2], int) else 1
    elif len(in_dims) == 2:
        is_seq_input = True
        in_h = 1
        in_w = int(in_dims[0]) if isinstance(in_dims[0], int) else 1
        orig_in_c = int(in_dims[1]) if isinstance(in_dims[1], int) else 1
    else:
        raise ValueError(f"expected 2D/3D/4D input, got {in_dims}")

    # Detect YOLOv8-style Detect head before lowering
    yolo_info = detect_yolo_head(raw_nodes, inits, out_name)
    tail_skip: set[int] = set()
    head_kind = HEAD_RAW if is_seq_input else HEAD_CLASSIFIER
    yolo_scale_pairs: list[tuple[str, str]] = []
    yolo_num_classes = 80
    yolo_reg_max = 16
    if yolo_info is not None:
        tail_skip, yolo_scale_pairs, yolo_num_classes, yolo_reg_max = yolo_info
        head_kind = HEAD_YOLO_DETECT

    # Resolve normalization & preprocess mode
    if norm == "auto":
        norm = "01" if (head_kind == HEAD_YOLO_DETECT or is_seq_input) else "imagenet"
    if norm == "imagenet":
        norm_mean = IMAGENET_MEAN
        norm_std = IMAGENET_STD
    else:
        norm_mean = (0.0, 0.0, 0.0)
        norm_std = (1.0, 1.0, 1.0)

    # Build active node list (skip YOLO DFL tail + dead shape-helper ops)
    active_nodes = [n for idx, n in enumerate(raw_nodes) if idx not in tail_skip]

    # Identify shape-only subgraphs (Shape -> Gather -> Unsqueeze -> Concat feeding Reshape's shape input)
    shape_tensors: set[str] = set()
    for n in active_nodes:
        if n.op_type == "Shape":
            shape_tensors.add(n.outputs[0])
    changed = True
    while changed:
        changed = False
        for n in active_nodes:
            if n.op_type in ("Gather", "Unsqueeze", "Squeeze", "Slice", "Concat", "Cast", "Add", "Mul", "Div"):
                if n.inputs and any(x in shape_tensors for x in n.inputs):
                    for o in n.outputs:
                        if o not in shape_tensors:
                            shape_tensors.add(o)
                            changed = True

    active_nodes = [
        n for n in active_nodes
        if not (n.outputs and all(o in shape_tensors for o in n.outputs))
    ]

    # Build alias map for Dropout / Identity / Flatten / Squeeze / dynamic Reshape
    alias: dict[str, str] = {}

    def resolve(t: str) -> str:
        while t in alias:
            t = alias[t]
        return t

    # Pass 1: Lower ONNX nodes -> IROps with Conv+BN folding, Sigmoid+Mul -> SiLU, Erf-GELU, and MatMul+Bias
    consumers = get_consumers(active_nodes)
    consumed_nodes: set[int] = set()
    ir_ops: list[IROp] = []
    stats = {
        "bn_folded": 0,
        "act_fused": 0,
        "res_fused": 0,
        "up2x_concat_1x1_fused": 0,
        "concat2_1x1_fused": 0,
        "sparse_detect_scales": 0,
        "gray8_stem": False,
        "dq_weights": qstats["dq_weights"],
        "qdq_acts": qstats["qdq_acts"],
        "conv_integer": qstats["conv_integer"],
        "qlinear_ops": qstats["qlinear_ops"],
    }

    for idx, n in enumerate(active_nodes):
        if idx in consumed_nodes:
            continue
        ins = [resolve(x) for x in n.inputs]

        if n.op_type in ("Dropout", "Identity", "Flatten", "Squeeze"):
            alias[n.outputs[0]] = ins[0]
            continue

        if n.op_type == "Reshape":
            if len(n.inputs) >= 2 and n.inputs[1] in inits and inits[n.inputs[1]].values:
                tgt = [int(v) for v in inits[n.inputs[1]].values]
                ir_ops.append(IROp(kind="Reshape", inputs=[ins[0]], outputs=[n.outputs[0]], attrs={"target": tgt}))
            else:
                alias[n.outputs[0]] = ins[0]
            continue

        if n.op_type == "Conv":
            x_in = ins[0]
            w_t = inits[n.inputs[1]]
            oc, ic_per_g, kh, kw = w_t.dims
            groups = int(n.attrs.get("group", 1))
            ic = ic_per_g * groups
            strides = list(n.attrs.get("strides", [1, 1]))
            pads = list(n.attrs.get("pads", [0, 0, 0, 0]))
            dilations = list(n.attrs.get("dilations", [1, 1]))
            assert dilations == [1, 1], f"dilated Conv not supported: {dilations}"
            w_vals = list(w_t.values)
            if len(n.inputs) >= 3 and n.inputs[2] and n.inputs[2] in inits:
                b_vals = list(inits[n.inputs[2]].values)
            else:
                b_vals = [0.0] * oc
            cur_out = n.outputs[0]

            # Check Conv + BatchNormalization folding
            c_list = consumers.get(cur_out, [])
            if len(c_list) == 1 and active_nodes[c_list[0]].op_type == "BatchNormalization":
                bn_idx = c_list[0]
                bn = active_nodes[bn_idx]
                gamma = inits[bn.inputs[1]].values
                beta = inits[bn.inputs[2]].values
                mean = inits[bn.inputs[3]].values
                var = inits[bn.inputs[4]].values
                eps = float(bn.attrs.get("epsilon", 1e-5))
                w_vals, b_vals = fold_conv_bn(w_vals, b_vals, oc, gamma, beta, mean, var, eps)
                cur_out = bn.outputs[0]
                consumed_nodes.add(bn_idx)
                stats["bn_folded"] += 1

            ir_ops.append(IROp(
                kind="Conv",
                inputs=[x_in],
                outputs=[cur_out],
                attrs={
                    "oc": oc, "ic": ic, "groups": groups,
                    "kh": kh, "kw": kw,
                    "sh": strides[0], "sw": strides[1],
                    "pt": pads[0], "pl": pads[1], "pb": pads[2], "pr": pads[3],
                },
                weight=w_vals,
                bias=b_vals,
            ))
            continue

        if n.op_type == "Relu":
            ir_ops.append(IROp(kind="Act", inputs=[ins[0]], outputs=[n.outputs[0]], act=ACT_RELU))
            continue

        if n.op_type == "Gelu":
            ir_ops.append(IROp(kind="Act", inputs=[ins[0]], outputs=[n.outputs[0]], act=ACT_GELU))
            continue

        if n.op_type == "Clip":
            cmin = float(n.attrs.get("min", -1e30))
            cmax = float(n.attrs.get("max", 1e30))
            if len(n.inputs) >= 2 and n.inputs[1] and n.inputs[1] in inits:
                cmin = float(inits[n.inputs[1]].values[0])
            if len(n.inputs) >= 3 and n.inputs[2] and n.inputs[2] in inits:
                cmax = float(inits[n.inputs[2]].values[0])
            if abs(cmin - 0.0) < 1e-4 and abs(cmax - 6.0) < 0.02:
                ir_ops.append(IROp(kind="Act", inputs=[ins[0]], outputs=[n.outputs[0]], act=ACT_RELU6))
            elif abs(cmin - 0.0) < 1e-4 and cmax > 1e10:
                ir_ops.append(IROp(kind="Act", inputs=[ins[0]], outputs=[n.outputs[0]], act=ACT_RELU))
            else:
                ir_ops.append(IROp(
                    kind="Elemwise",
                    inputs=[ins[0]],
                    outputs=[n.outputs[0]],
                    attrs={"sub_op": ELEM_CLAMP, "bcast": ELEM_BCAST_SCALAR, "swap": False},
                    weight=[cmin, cmax],
                ))
            continue

        if n.op_type == "Sigmoid":
            # Check Sigmoid(x) + Mul(x, sig) -> SiLU!
            sig_out = n.outputs[0]
            sig_cons = consumers.get(sig_out, [])
            if len(sig_cons) == 1 and active_nodes[sig_cons[0]].op_type == "Mul":
                mul_idx = sig_cons[0]
                mul_n = active_nodes[mul_idx]
                mul_ins = [resolve(x) for x in mul_n.inputs]
                if set(mul_ins) == {ins[0], sig_out}:
                    consumed_nodes.add(mul_idx)
                    ir_ops.append(IROp(kind="Act", inputs=[ins[0]], outputs=[mul_n.outputs[0]], act=ACT_SILU))
                    continue
            ir_ops.append(IROp(kind="Act", inputs=[ins[0]], outputs=[sig_out], act=ACT_SIGMOID))
            continue

        if n.op_type == "HardSwish":
            ir_ops.append(IROp(kind="Act", inputs=[ins[0]], outputs=[n.outputs[0]], act=ACT_HARDSWISH))
            continue

        if n.op_type == "LayerNormalization":
            eps = float(n.attrs.get("epsilon", 1e-5))
            g_vals = list(inits[n.inputs[1]].values) if (len(n.inputs) >= 2 and n.inputs[1] in inits) else None
            b_vals = list(inits[n.inputs[2]].values) if (len(n.inputs) >= 3 and n.inputs[2] and n.inputs[2] in inits) else None
            ir_ops.append(IROp(
                kind="LayerNorm",
                inputs=[ins[0]],
                outputs=[n.outputs[0]],
                attrs={"eps": eps},
                weight=g_vals,
                bias=b_vals,
            ))
            continue

        if n.op_type == "Softmax":
            ir_ops.append(IROp(
                kind="Softmax",
                inputs=[ins[0]],
                outputs=[n.outputs[0]],
                attrs={"axis": int(n.attrs.get("axis", -1))},
            ))
            continue

        if n.op_type == "Transpose":
            perm = [int(p) for p in n.attrs.get("perm", [])]
            ir_ops.append(IROp(
                kind="Transpose",
                inputs=[ins[0]],
                outputs=[n.outputs[0]],
                attrs={"perm": perm},
            ))
            continue

        if n.op_type == "Pad":
            mode = n.attrs.get("mode", "constant")
            assert mode == "constant", f"only constant Pad supported, got {mode}"
            if "pads" in n.attrs and isinstance(n.attrs["pads"], list):
                pads_all = [int(x) for x in n.attrs["pads"]]
            else:
                pads_all = [int(x) for x in inits[n.inputs[1]].values]
            pad_val = float(n.attrs.get("value", 0.0))
            if len(n.inputs) >= 3 and n.inputs[2] and n.inputs[2] in inits:
                pad_val = float(inits[n.inputs[2]].values[0])
            assert len(pads_all) == 8 and pads_all[0] == 0 and pads_all[1] == 0 and pads_all[4] == 0 and pads_all[5] == 0, (
                f"only spatial H/W Pad supported, got {pads_all}"
            )
            ir_ops.append(IROp(
                kind="Pad",
                inputs=[ins[0]],
                outputs=[n.outputs[0]],
                attrs={"pt": pads_all[2], "pl": pads_all[3], "pb": pads_all[6], "pr": pads_all[7], "val": pad_val},
            ))
            continue

        if n.op_type == "Div":
            # Detect decomposed PyTorch GELU: Div(x, sqrt(2)) -> Erf -> Add(1) -> Mul(x) -> Mul(0.5)
            a_in, b_in = n.inputs[0], n.inputs[1]
            if b_in in inits and len(inits[b_in].values) == 1 and abs(float(inits[b_in].values[0]) - math.sqrt(2.0)) < 1e-3:
                c1 = consumers.get(n.outputs[0], [])
                if len(c1) == 1 and active_nodes[c1[0]].op_type == "Erf":
                    erf_idx = c1[0]
                    c2 = consumers.get(active_nodes[erf_idx].outputs[0], [])
                    if len(c2) == 1 and active_nodes[c2[0]].op_type == "Add":
                        add_idx = c2[0]
                        c3 = consumers.get(active_nodes[add_idx].outputs[0], [])
                        if len(c3) == 1 and active_nodes[c3[0]].op_type == "Mul":
                            m1_idx = c3[0]
                            c4 = consumers.get(active_nodes[m1_idx].outputs[0], [])
                            if len(c4) == 1 and active_nodes[c4[0]].op_type == "Mul":
                                m2_idx = c4[0]
                                m2_n = active_nodes[m2_idx]
                                # Either Mul(x, 0.5) -> Mul(add1) or Mul(x, add1) -> Mul(0.5)
                                consumed_nodes.update({erf_idx, add_idx, m1_idx, m2_idx})
                                ir_ops.append(IROp(kind="Act", inputs=[ins[0]], outputs=[m2_n.outputs[0]], act=ACT_GELU))
                                continue

        if n.op_type in ("Add", "Sub", "Mul", "Div"):
            sub_map = {"Add": ELEM_ADD, "Sub": ELEM_SUB, "Mul": ELEM_MUL, "Div": ELEM_DIV}
            sub_op = sub_map[n.op_type]
            raw_a, raw_b = n.inputs[0], n.inputs[1]
            a_is_init = raw_a in inits
            b_is_init = raw_b in inits
            if not a_is_init and not b_is_init:
                if n.op_type == "Add":
                    ir_ops.append(IROp(kind="Add", inputs=[ins[0], ins[1]], outputs=[n.outputs[0]]))
                else:
                    ir_ops.append(IROp(
                        kind="Elemwise",
                        inputs=[ins[0], ins[1]],
                        outputs=[n.outputs[0]],
                        attrs={"sub_op": sub_op, "bcast": ELEM_BCAST_FULL, "swap": False},
                    ))
                continue
            # One input is a constant initializer (scalar or per-channel!)
            if b_is_init and not a_is_init:
                act_in = ins[0]
                c_t = inits[raw_b]
                swap = False
            elif a_is_init and not b_is_init:
                act_in = ins[1]
                c_t = inits[raw_a]
                swap = sub_op in (ELEM_SUB, ELEM_DIV)
            else:
                raise ValueError(f"constant-only {n.op_type} ({n.name}) not supported")
            c_vals = [float(v) for v in c_t.values]
            if len(c_vals) == 1:
                ir_ops.append(IROp(
                    kind="Elemwise",
                    inputs=[act_in],
                    outputs=[n.outputs[0]],
                    attrs={"sub_op": sub_op, "bcast": ELEM_BCAST_SCALAR, "swap": swap},
                    weight=c_vals,
                ))
            else:
                ir_ops.append(IROp(
                    kind="Elemwise",
                    inputs=[act_in],
                    outputs=[n.outputs[0]],
                    attrs={"sub_op": sub_op, "bcast": ELEM_BCAST_CHANNEL, "swap": swap},
                    weight=c_vals,
                ))
            continue

        if n.op_type == "Concat":
            axis = int(n.attrs.get("axis", 1))
            assert axis in (1, -1, 2, 3), f"only channel/last-axis Concat supported, got axis={axis}"
            ir_ops.append(IROp(kind="Concat", inputs=ins, outputs=[n.outputs[0]]))
            continue

        if n.op_type == "Split":
            axis = int(n.attrs.get("axis", 1))
            assert axis in (1, -1, 2, 3), f"only channel/last-axis Split supported, got axis={axis}"
            splits = None
            if "split" in n.attrs and isinstance(n.attrs["split"], list):
                splits = [int(x) for x in n.attrs["split"]]
            elif len(n.inputs) > 1 and n.inputs[1] in inits:
                splits = [int(x) for x in inits[n.inputs[1]].values]
            ir_ops.append(IROp(kind="Split", inputs=[ins[0]], outputs=list(n.outputs), attrs={"splits": splits}))
            continue

        if n.op_type in ("Resize", "Upsample"):
            mode = n.attrs.get("mode", "nearest")
            assert mode == "nearest", f"only nearest Resize supported, got {mode}"
            ir_ops.append(IROp(kind="Resize2x", inputs=[ins[0]], outputs=[n.outputs[0]]))
            continue

        if n.op_type == "MaxPool":
            ks = list(n.attrs.get("kernel_shape", [2, 2]))
            st = list(n.attrs.get("strides", [1, 1]))
            pd = list(n.attrs.get("pads", [0, 0, 0, 0]))
            ir_ops.append(IROp(
                kind="MaxPool", inputs=[ins[0]], outputs=[n.outputs[0]],
                attrs={"kh": ks[0], "kw": ks[1], "sh": st[0], "sw": st[1], "pt": pd[0], "pl": pd[1]},
            ))
            continue

        if n.op_type == "AveragePool":
            ks = list(n.attrs.get("kernel_shape", [2, 2]))
            st = list(n.attrs.get("strides", [1, 1]))
            pd = list(n.attrs.get("pads", [0, 0, 0, 0]))
            ir_ops.append(IROp(
                kind="AvgPool", inputs=[ins[0]], outputs=[n.outputs[0]],
                attrs={"kh": ks[0], "kw": ks[1], "sh": st[0], "sw": st[1], "pt": pd[0], "pl": pd[1]},
            ))
            continue

        if n.op_type == "GlobalAveragePool":
            ir_ops.append(IROp(kind="GlobalAvgPool", inputs=[ins[0]], outputs=[n.outputs[0]]))
            continue

        if n.op_type in ("Gemm", "MatMul"):
            if n.op_type == "MatMul" and n.inputs[1] not in inits:
                # Dynamic Batched MatMul (e.g. Q @ K^T or Attn @ V in Attention!)
                cur_out = n.outputs[0]
                scale: float | None = None
                # Fuse trailing scalar Mul/Div into BatchedMatMul scale!
                c_list = consumers.get(cur_out, [])
                if len(c_list) == 1 and active_nodes[c_list[0]].op_type in ("Mul", "Div"):
                    sn_idx = c_list[0]
                    sn = active_nodes[sn_idx]
                    if sn.op_type == "Mul":
                        other = sn.inputs[1] if sn.inputs[0] == cur_out else sn.inputs[0]
                        if other in inits and len(inits[other].values) == 1:
                            scale = float(inits[other].values[0])
                            cur_out = sn.outputs[0]
                            consumed_nodes.add(sn_idx)
                    elif sn.op_type == "Div" and sn.inputs[0] == cur_out and sn.inputs[1] in inits and len(inits[sn.inputs[1]].values) == 1:
                        scale = 1.0 / float(inits[sn.inputs[1]].values[0])
                        cur_out = sn.outputs[0]
                        consumed_nodes.add(sn_idx)
                ir_ops.append(IROp(
                    kind="BatchedMatMul",
                    inputs=[ins[0], ins[1]],
                    outputs=[cur_out],
                    attrs={"trans_b": False, "scale": scale},
                ))
                continue

            w_t = inits[n.inputs[1]]
            trans_b = int(n.attrs.get("transB", 0)) if n.op_type == "Gemm" else 0
            alpha = float(n.attrs.get("alpha", 1.0))
            beta = float(n.attrs.get("beta", 1.0))
            if trans_b:
                oc, ic = w_t.dims[0], w_t.dims[1]
                w_vals = [v * alpha for v in w_t.values]
            else:
                ic, oc = w_t.dims[0], w_t.dims[1]
                if np is not None:
                    w_vals = (np.asarray(w_t.values, dtype=np.float32).reshape(ic, oc).T * alpha).reshape(-1).tolist()
                else:
                    w_vals = [0.0] * (oc * ic)
                    for r in range(ic):
                        for c in range(oc):
                            w_vals[c * ic + r] = w_t.values[r * oc + c] * alpha
            if len(n.inputs) >= 3 and n.inputs[2] and n.inputs[2] in inits:
                b_vals = [v * beta for v in inits[n.inputs[2]].values]
            else:
                b_vals = [0.0] * oc
            cur_out = n.outputs[0]

            # Fold trailing MatMul + Add(bias_init) -> Gemm with bias!
            c_list = consumers.get(cur_out, [])
            if len(c_list) == 1 and active_nodes[c_list[0]].op_type == "Add":
                add_idx = c_list[0]
                add_n = active_nodes[add_idx]
                other = add_n.inputs[1] if add_n.inputs[0] == cur_out else add_n.inputs[0]
                if other in inits and len(inits[other].values) == oc:
                    b_add = [float(v) for v in inits[other].values]
                    b_vals = [b_vals[i] + b_add[i] for i in range(oc)]
                    cur_out = add_n.outputs[0]
                    consumed_nodes.add(add_idx)

            ir_ops.append(IROp(
                kind="Gemm", inputs=[ins[0]], outputs=[cur_out],
                attrs={"oc": oc, "ic": ic}, weight=w_vals, bias=b_vals,
            ))
            continue

        raise ValueError(f"unsupported ONNX op: {n.op_type} ({n.name})")

    # Pass 2: Fuse Pad->Conv/Pool, Transpose->BatchedMatMul, Conv/Gemm+Act, and Conv/Gemm+ResidualAdd
    def count_ir_uses(ops: list[IROp]) -> dict[str, int]:
        uses: dict[str, int] = {}
        for op in ops:
            for inp in op.inputs:
                uses[inp] = uses.get(inp, 0) + 1
            if op.res_input:
                uses[op.res_input] = uses.get(op.res_input, 0) + 1
        if head_kind == HEAD_YOLO_DETECT:
            for b_t, c_t in yolo_scale_pairs:
                uses[resolve(b_t)] = uses.get(resolve(b_t), 0) + 1
                uses[resolve(c_t)] = uses.get(resolve(c_t), 0) + 1
        else:
            uses[resolve(out_name)] = uses.get(resolve(out_name), 0) + 1
        return uses

    # 2.0a Fuse Pad(val=0) -> Conv/MaxPool/AvgPool when single-consumer
    uses = count_ir_uses(ir_ops)
    skip_ir: set[int] = set()
    for i, op in enumerate(ir_ops):
        if i in skip_ir or op.kind != "Pad" or abs(op.attrs["val"]) > 1e-12:
            continue
        out_t = op.outputs[0]
        if uses.get(out_t, 0) == 1:
            for j in range(i + 1, len(ir_ops)):
                if j not in skip_ir and ir_ops[j].inputs and ir_ops[j].inputs[0] == out_t:
                    nxt = ir_ops[j]
                    if nxt.kind == "Conv":
                        nxt.attrs["pt"] += op.attrs["pt"]
                        nxt.attrs["pl"] += op.attrs["pl"]
                        nxt.attrs["pb"] += op.attrs["pb"]
                        nxt.attrs["pr"] += op.attrs["pr"]
                        nxt.inputs[0] = op.inputs[0]
                        skip_ir.add(i)
                    elif nxt.kind in ("MaxPool", "AvgPool") and op.attrs["pt"] == op.attrs["pb"] and op.attrs["pl"] == op.attrs["pr"]:
                        nxt.attrs["pt"] += op.attrs["pt"]
                        nxt.attrs["pl"] += op.attrs["pl"]
                        nxt.inputs[0] = op.inputs[0]
                        skip_ir.add(i)
                    break
    if skip_ir:
        ir_ops = [op for i, op in enumerate(ir_ops) if i not in skip_ir]

    # 2.0b Fuse Transpose(..., last-two-axes-swapped) -> BatchedMatMul input B into BMM_FLAG_TRANS_B!
    uses = count_ir_uses(ir_ops)
    skip_ir = set()
    for i, op in enumerate(ir_ops):
        if i in skip_ir or op.kind != "Transpose":
            continue
        p = op.attrs["perm"]
        is_swap_last2 = (p == [0, 1, 3, 2]) or (p == [0, 2, 1]) or (p == [1, 0])
        if not is_swap_last2:
            continue
        out_t = op.outputs[0]
        if uses.get(out_t, 0) == 1:
            for j in range(i + 1, len(ir_ops)):
                if j not in skip_ir and ir_ops[j].kind == "BatchedMatMul" and ir_ops[j].inputs[1] == out_t and not ir_ops[j].attrs["trans_b"]:
                    ir_ops[j].inputs[1] = op.inputs[0]
                    ir_ops[j].attrs["trans_b"] = True
                    skip_ir.add(i)
                    break
    if skip_ir:
        ir_ops = [op for i, op in enumerate(ir_ops) if i not in skip_ir]

    # 2a. Fuse Conv / Gemm / Add / Elemwise / LayerNorm -> Act
    uses = count_ir_uses(ir_ops)
    fused_ops: list[IROp] = []
    skip_ir = set()
    for i, op in enumerate(ir_ops):
        if i in skip_ir:
            continue
        if op.kind in ("Conv", "Gemm", "Add", "Elemwise", "LayerNorm") and op.act == ACT_NONE:
            out_t = op.outputs[0]
            if uses.get(out_t, 0) == 1:
                # Find single consumer
                for j in range(i + 1, len(ir_ops)):
                    if j not in skip_ir and ir_ops[j].kind == "Act" and ir_ops[j].inputs[0] == out_t:
                        op.act = ir_ops[j].act
                        op.outputs[0] = ir_ops[j].outputs[0]
                        skip_ir.add(j)
                        stats["act_fused"] += 1
                        break
        fused_ops.append(op)
    ir_ops = fused_ops

    # 2b. Fuse Conv / Gemm + ResidualAdd (when output has single consumer = Add, and other input is already defined!)
    uses = count_ir_uses(ir_ops)
    fused_ops = []
    skip_ir = set()
    defined_order: dict[str, int] = {in_name: -1}
    for i, op in enumerate(ir_ops):
        for o in op.outputs:
            defined_order[o] = i

    for i, op in enumerate(ir_ops):
        if i in skip_ir:
            continue
        if ((op.kind == "Conv" and op.attrs["groups"] == 1) or op.kind == "Gemm") and op.res_input is None:
            out_t = op.outputs[0]
            if uses.get(out_t, 0) == 1:
                for j in range(i + 1, len(ir_ops)):
                    if j not in skip_ir and ir_ops[j].kind == "Add" and out_t in ir_ops[j].inputs:
                        a0, a1 = ir_ops[j].inputs
                        other = a1 if a0 == out_t else a0
                        # Legal only if `other` is ALREADY defined BEFORE op `i`!
                        if other != out_t and defined_order.get(other, 10**9) < i:
                            add_act = ir_ops[j].act
                            if add_act == ACT_NONE:
                                # Post-act residual add: act(conv/gemm + bias) + res
                                op.res_input = other
                                op.res_pre_act = False
                                op.outputs[0] = ir_ops[j].outputs[0]
                                skip_ir.add(j)
                                stats["res_fused"] += 1
                            elif op.act == ACT_NONE:
                                # Pre-act residual add (ResNet): act(conv/gemm + bias + res)
                                op.res_input = other
                                op.res_pre_act = True
                                op.act = add_act
                                op.outputs[0] = ir_ops[j].outputs[0]
                                skip_ir.add(j)
                                stats["res_fused"] += 1
                        break
        fused_ops.append(op)
    ir_ops = fused_ops

    # Expand multi-output Split into individual Split-slice ops (each writes one compact output tensor)
    expanded_ops: list[IROp] = []
    for op in ir_ops:
        if op.kind == "Split":
            expanded_ops.append(op)  # We'll split after shape inference knows C
        else:
            expanded_ops.append(op)
    ir_ops = expanded_ops

    # Optional Gray8 stem collapse on Conv0
    first_conv = next((op for op in ir_ops if op.kind == "Conv" and op.inputs[0] == in_name), None)
    eff_in_c = orig_in_c
    use_gray8 = False
    if color == "gray8":
        use_gray8 = True
    elif color == "auto" and first_conv is not None:
        # Algebraically exact whenever border pad is zero OR mean is zero
        pad_zero = (
            first_conv.attrs["pt"] == 0 and first_conv.attrs["pl"] == 0
            and first_conv.attrs["pb"] == 0 and first_conv.attrs["pr"] == 0
        )
        mean_zero = all(abs(m) < 1e-9 for m in norm_mean)
        use_gray8 = pad_zero or mean_zero
    if use_gray8 and orig_in_c == 3 and first_conv is not None and first_conv.attrs["groups"] == 1:
        oc0 = first_conv.attrs["oc"]
        kh0 = first_conv.attrs["kh"]
        kw0 = first_conv.attrs["kw"]
        w0 = first_conv.weight
        b0 = first_conv.bias
        assert w0 is not None and b0 is not None
        new_w0 = [0.0] * (oc0 * kh0 * kw0)
        new_b0 = list(b0)
        for o in range(oc0):
            bias_shift = 0.0
            for ky in range(kh0):
                for kx in range(kw0):
                    w_sum = 0.0
                    for c in range(3):
                        val = w0[((o * 3 + c) * kh0 + ky) * kw0 + kx]
                        w_sum += val / norm_std[c]
                        bias_shift += val * (norm_mean[c] / norm_std[c])
                    new_w0[(o * kh0 + ky) * kw0 + kx] = w_sum
            new_b0[o] -= bias_shift
        first_conv.weight = new_w0
        first_conv.bias = new_b0
        first_conv.attrs["ic"] = 1
        eff_in_c = 1
        stats["gray8_stem"] = True

    if head_kind == HEAD_YOLO_DETECT:
        preprocess_mode = PRE_LETTERBOX_01
    elif eff_in_c == 1 or norm != "imagenet":
        preprocess_mode = PRE_RESIZE_01
    else:
        preprocess_mode = PRE_RESIZE_IMAGENET

    # Pass 3: Shape inference (both 3D NHWC shapes & 4D dims4) + Reshape aliasing + Split expansion
    shapes: dict[str, tuple[int, int, int]] = {in_name: (in_h, in_w, eff_in_c)}
    dims4: dict[str, tuple[int, int, int, int]] = {in_name: (1, in_h, in_w, eff_in_c)}
    ir_alias: dict[str, str] = {}

    def r3(t: str) -> str:
        while t in ir_alias:
            t = ir_alias[t]
        return t

    def set_shape(t: str, h: int, w: int, c: int, d4: tuple[int, int, int, int] | None = None) -> None:
        shapes[t] = (h, w, c)
        dims4[t] = d4 if d4 is not None else (1, h, w, c)

    final_ir: list[IROp] = []

    for op in ir_ops:
        if op.kind == "Reshape":
            src_t = op.inputs[0]
            out_t = op.outputs[0]
            new_d4 = _resolve_reshape_dims(dims4[src_t], op.attrs["target"])
            # Alias storage slot via ir_alias while preserving post-reshape logical shape under out_t
            ir_alias[out_t] = r3(src_t)
            shapes[out_t] = (new_d4[0] * new_d4[1], new_d4[2], new_d4[3])
            dims4[out_t] = new_d4
            continue
        elif op.kind == "Conv":
            ih, iw, ic = shapes[op.inputs[0]]
            assert ic == op.attrs["ic"], f"Conv IC mismatch: tensor={ic}, weight={op.attrs['ic']}"
            kh, kw = op.attrs["kh"], op.attrs["kw"]
            sh, sw = op.attrs["sh"], op.attrs["sw"]
            pt, pl, pb, pr = op.attrs["pt"], op.attrs["pl"], op.attrs["pb"], op.attrs["pr"]
            oh = (ih + pt + pb - kh) // sh + 1
            ow = (iw + pl + pr - kw) // sw + 1
            oc = op.attrs["oc"]
            set_shape(op.outputs[0], oh, ow, oc)
            if op.res_input is not None:
                assert shapes[op.res_input] == (oh, ow, oc), (
                    f"Residual shape mismatch: {shapes[op.res_input]} vs {(oh, ow, oc)}"
                )
            final_ir.append(op)
        elif op.kind == "Act":
            set_shape(op.outputs[0], *shapes[op.inputs[0]], dims4[op.inputs[0]])
            final_ir.append(op)
        elif op.kind == "Add":
            s0 = shapes[op.inputs[0]]
            s1 = shapes[op.inputs[1]]
            if s0 == s1:
                set_shape(op.outputs[0], *s0, dims4[op.inputs[0]])
                final_ir.append(op)
            else:
                # Broadcast Add (e.g. channel [1, 1, C] or row [H, W, 1] broadcast)
                h0, w0, c0 = s0
                h1, w1, c1 = s1
                if h1 == 1 and w1 == 1 and c1 == c0:
                    bcast = ELEM_BCAST_CHANNEL_SLOT
                    a_t, b_t = op.inputs[0], op.inputs[1]
                    out_s, out_d4 = s0, dims4[a_t]
                elif h0 == 1 and w0 == 1 and c0 == c1:
                    bcast = ELEM_BCAST_CHANNEL_SLOT
                    a_t, b_t = op.inputs[1], op.inputs[0]
                    out_s, out_d4 = s1, dims4[a_t]
                elif h1 * w1 == h0 * w0 and c1 == 1:
                    bcast = ELEM_BCAST_ROW_SLOT
                    a_t, b_t = op.inputs[0], op.inputs[1]
                    out_s, out_d4 = s0, dims4[a_t]
                elif h0 * w0 == h1 * w1 and c0 == 1:
                    bcast = ELEM_BCAST_ROW_SLOT
                    a_t, b_t = op.inputs[1], op.inputs[0]
                    out_s, out_d4 = s1, dims4[a_t]
                else:
                    raise ValueError(f"Add shape mismatch: {s0} vs {s1}")
                set_shape(op.outputs[0], *out_s, out_d4)
                final_ir.append(IROp(
                    kind="Elemwise",
                    inputs=[a_t, b_t],
                    outputs=list(op.outputs),
                    attrs={"sub_op": ELEM_ADD, "bcast": bcast, "swap": False},
                    act=op.act,
                ))
        elif op.kind == "Elemwise":
            s0 = shapes[op.inputs[0]]
            d4_0 = dims4[op.inputs[0]]
            if len(op.inputs) == 2:
                s1 = shapes[op.inputs[1]]
                if s0 == s1:
                    op.attrs["bcast"] = ELEM_BCAST_FULL
                    set_shape(op.outputs[0], *s0, d4_0)
                elif s1[0] == 1 and s1[1] == 1 and s1[2] == s0[2]:
                    op.attrs["bcast"] = ELEM_BCAST_CHANNEL_SLOT
                    set_shape(op.outputs[0], *s0, d4_0)
                elif s0[0] == 1 and s0[1] == 1 and s0[2] == s1[2]:
                    op.inputs = [op.inputs[1], op.inputs[0]]
                    op.attrs["bcast"] = ELEM_BCAST_CHANNEL_SLOT
                    op.attrs["swap"] = not op.attrs.get("swap", False)
                    set_shape(op.outputs[0], *s1, dims4[op.inputs[0]])
                elif s1[0] * s1[1] == s0[0] * s0[1] and s1[2] == 1:
                    op.attrs["bcast"] = ELEM_BCAST_ROW_SLOT
                    set_shape(op.outputs[0], *s0, d4_0)
                elif s0[0] * s0[1] == s1[0] * s1[1] and s0[2] == 1:
                    op.inputs = [op.inputs[1], op.inputs[0]]
                    op.attrs["bcast"] = ELEM_BCAST_ROW_SLOT
                    op.attrs["swap"] = not op.attrs.get("swap", False)
                    set_shape(op.outputs[0], *s1, dims4[op.inputs[0]])
                else:
                    raise ValueError(f"Elemwise broadcast shape mismatch: {s0} vs {s1}")
            else:
                set_shape(op.outputs[0], *s0, d4_0)
            final_ir.append(op)
        elif op.kind == "Transpose":
            in_d4 = dims4[op.inputs[0]]
            p4 = _normalize_perm4(op.attrs["perm"])
            out_d4 = (in_d4[p4[0]], in_d4[p4[1]], in_d4[p4[2]], in_d4[p4[3]])
            op.attrs["in_d4"] = in_d4
            op.attrs["out_d4"] = out_d4
            op.attrs["p4"] = p4
            set_shape(op.outputs[0], out_d4[0] * out_d4[1], out_d4[2], out_d4[3], out_d4)
            final_ir.append(op)
        elif op.kind == "BatchedMatMul":
            ad = dims4[op.inputs[0]]
            bd = dims4[op.inputs[1]]
            g_a = ad[0] * ad[1]
            m_a, k_a = ad[2], ad[3]
            g_b = bd[0] * bd[1]
            if op.attrs["trans_b"]:
                n_b, k_b = bd[2], bd[3]
            else:
                k_b, n_b = bd[2], bd[3]
            assert k_a == k_b, f"BatchedMatMul K mismatch: A={ad}, B={bd}, trans_b={op.attrs['trans_b']}"
            assert g_a == g_b or g_b == 1, f"BatchedMatMul batch mismatch: g_a={g_a}, g_b={g_b}"
            op.attrs["g_cnt"] = g_a
            op.attrs["m"] = m_a
            op.attrs["k"] = k_a
            op.attrs["n"] = n_b
            op.attrs["b_bcast"] = (g_b == 1 and g_a > 1)
            out_d4 = (ad[0], ad[1], m_a, n_b)
            set_shape(op.outputs[0], g_a, m_a, n_b, out_d4)
            final_ir.append(op)
        elif op.kind == "Softmax":
            s0 = shapes[op.inputs[0]]
            set_shape(op.outputs[0], *s0, dims4[op.inputs[0]])
            final_ir.append(op)
        elif op.kind == "LayerNorm":
            s0 = shapes[op.inputs[0]]
            set_shape(op.outputs[0], *s0, dims4[op.inputs[0]])
            final_ir.append(op)
        elif op.kind == "Pad":
            ih, iw, ic = shapes[op.inputs[0]]
            oh = ih + op.attrs["pt"] + op.attrs["pb"]
            ow = iw + op.attrs["pl"] + op.attrs["pr"]
            set_shape(op.outputs[0], oh, ow, ic)
            final_ir.append(op)
        elif op.kind == "Concat":
            h0, w0, _ = shapes[op.inputs[0]]
            cs = []
            for inp in op.inputs:
                hi, wi, ci = shapes[inp]
                assert hi == h0 and wi == w0, f"Concat spatial mismatch: {(hi, wi)} vs {(h0, w0)}"
                cs.append(ci)
            # If > 4 inputs, chain into 4-way concats
            if len(op.inputs) <= 4:
                op.attrs["cs"] = cs
                set_shape(op.outputs[0], h0, w0, sum(cs))
                final_ir.append(op)
            else:
                cur_in = op.inputs[:4]
                cur_cs = cs[:4]
                tmp_name = f"__cat_chain_{len(final_ir)}"
                set_shape(tmp_name, h0, w0, sum(cur_cs))
                final_ir.append(IROp(kind="Concat", inputs=cur_in, outputs=[tmp_name], attrs={"cs": cur_cs}))
                rem_in = op.inputs[4:]
                rem_cs = cs[4:]
                while len(rem_in) > 3:
                    nxt_name = f"__cat_chain_{len(final_ir)}"
                    chunk_in = [tmp_name] + rem_in[:3]
                    chunk_cs = [shapes[tmp_name][2]] + rem_cs[:3]
                    set_shape(nxt_name, h0, w0, sum(chunk_cs))
                    final_ir.append(IROp(kind="Concat", inputs=chunk_in, outputs=[nxt_name], attrs={"cs": chunk_cs}))
                    tmp_name = nxt_name
                    rem_in = rem_in[3:]
                    rem_cs = rem_cs[3:]
                last_in = [tmp_name] + rem_in
                last_cs = [shapes[tmp_name][2]] + rem_cs
                set_shape(op.outputs[0], h0, w0, sum(last_cs))
                final_ir.append(IROp(kind="Concat", inputs=last_in, outputs=[op.outputs[0]], attrs={"cs": last_cs}))
        elif op.kind == "Split":
            ih, iw, ic = shapes[op.inputs[0]]
            n_out = len(op.outputs)
            splits = op.attrs["splits"]
            if splits is None:
                assert ic % n_out == 0
                splits = [ic // n_out] * n_out
            assert sum(splits) == ic
            col = 0
            for out_t, sc in zip(op.outputs, splits):
                set_shape(out_t, ih, iw, sc)
                final_ir.append(IROp(
                    kind="SplitSlice",
                    inputs=[op.inputs[0]],
                    outputs=[out_t],
                    attrs={"src_col": col, "out_c": sc},
                ))
                col += sc
        elif op.kind == "Resize2x":
            ih, iw, ic = shapes[op.inputs[0]]
            set_shape(op.outputs[0], ih * 2, iw * 2, ic)
            final_ir.append(op)
        elif op.kind == "MaxPool":
            ih, iw, ic = shapes[op.inputs[0]]
            kh, kw = op.attrs["kh"], op.attrs["kw"]
            sh, sw = op.attrs["sh"], op.attrs["sw"]
            pt, pl = op.attrs["pt"], op.attrs["pl"]
            oh = (ih + 2 * pt - kh) // sh + 1
            ow = (iw + 2 * pl - kw) // sw + 1
            set_shape(op.outputs[0], oh, ow, ic)
            final_ir.append(op)
        elif op.kind == "AvgPool":
            ih, iw, ic = shapes[op.inputs[0]]
            kh, kw = op.attrs["kh"], op.attrs["kw"]
            sh, sw = op.attrs["sh"], op.attrs["sw"]
            pt, pl = op.attrs["pt"], op.attrs["pl"]
            oh = (ih + 2 * pt - kh) // sh + 1
            ow = (iw + 2 * pl - kw) // sw + 1
            set_shape(op.outputs[0], oh, ow, ic)
            if oh == 1 and ow == 1 and pt == 0 and pl == 0 and kh == ih and kw == iw:
                final_ir.append(IROp(kind="GlobalAvgPool", inputs=[op.inputs[0]], outputs=[op.outputs[0]]))
            else:
                final_ir.append(op)
        elif op.kind == "GlobalAvgPool":
            _, _, ic = shapes[op.inputs[0]]
            set_shape(op.outputs[0], 1, 1, ic)
            final_ir.append(op)
        elif op.kind == "Gemm":
            ih, iw, ic = shapes[op.inputs[0]]
            oc = op.attrs["oc"]
            if ic == op.attrs["ic"]:
                # Multi-row Linear / Transformer FFN projection: [ih, iw, ic] -> [ih, iw, oc]
                in_d4 = dims4[op.inputs[0]]
                set_shape(op.outputs[0], ih, iw, oc, (in_d4[0], in_d4[1], in_d4[2], oc))
                op.attrs["m_h"] = ih
                op.attrs["m_w"] = iw
            else:
                assert ih * iw * ic == op.attrs["ic"], (
                    f"Gemm input mismatch: {(ih, iw, ic)} vs {op.attrs['ic']}"
                )
                set_shape(op.outputs[0], 1, 1, oc)
                op.attrs["m_h"] = 1
                op.attrs["m_w"] = 1
            final_ir.append(op)
        else:
            raise ValueError(f"unexpected IR op: {op.kind}")

    # Append YOLO Detect Scale ops if detector
    if head_kind == HEAD_YOLO_DETECT:
        for b_t, c_t in yolo_scale_pairs:
            rb = resolve(b_t)
            rc = resolve(c_t)
            bh, bw, bc = shapes[rb]
            ch, cw, cc = shapes[rc]
            assert (bh, bw) == (ch, cw)
            assert bc == 4 * yolo_reg_max and cc == yolo_num_classes
            stride = in_h // bh
            final_ir.append(IROp(
                kind="YoloDetectScale",
                inputs=[rb, rc],
                outputs=[],
                attrs={"stride": stride, "num_classes": yolo_num_classes, "reg_max": yolo_reg_max},
            ))

    # Pass 3b: General Turbo Graph Fusions (architecture-agnostic, single-consumer safe)
    final_out_t = resolve(out_name) if head_kind != HEAD_YOLO_DETECT else ""

    def count_final_uses(ops: list[IROp]) -> dict[str, int]:
        u: dict[str, int] = {}
        for op in ops:
            for inp in op.inputs:
                u[inp] = u.get(inp, 0) + 1
            if op.res_input is not None:
                u[op.res_input] = u.get(op.res_input, 0) + 1
        if final_out_t:
            u[final_out_t] = u.get(final_out_t, 0) + 1
        return u

    # Pass 3b-1: Factored Resize2x(A) + Concat(A_up, B) + Conv1x1 -> FusedUp2xConcat1x1(A, B)
    # Handles both Concat(A_up, B) and Concat(B, A_up) via compile-time weight channel swap.
    f_uses = count_final_uses(final_ir)
    f_prod: dict[str, int] = {o: idx for idx, op in enumerate(final_ir) for o in op.outputs}
    skip_f: set[int] = set()
    replaced_f: dict[int, IROp] = {}
    for idx, op in enumerate(final_ir):
        if idx in skip_f or op.kind != "Conv":
            continue
        if (
            op.attrs["groups"] == 1
            and op.attrs["kh"] == 1 and op.attrs["kw"] == 1
            and op.attrs["sh"] == 1 and op.attrs["sw"] == 1
            and op.attrs["pt"] == 0 and op.attrs["pl"] == 0
            and op.attrs["pb"] == 0 and op.attrs["pr"] == 0
            and op.res_input is None
            and op.attrs["oc"] % 8 == 0
        ):
            cat_t = op.inputs[0]
            if f_uses.get(cat_t, 0) == 1 and cat_t in f_prod:
                cat_idx = f_prod[cat_t]
                cat_op = final_ir[cat_idx]
                if cat_idx not in skip_f and cat_op.kind == "Concat" and len(cat_op.inputs) == 2:
                    c_in0, c_in1 = cat_op.inputs
                    matched = None
                    if (
                        f_uses.get(c_in0, 0) == 1 and c_in0 in f_prod
                        and f_prod[c_in0] not in skip_f
                        and final_ir[f_prod[c_in0]].kind == "Resize2x"
                    ):
                        r_idx = f_prod[c_in0]
                        a_t = final_ir[r_idx].inputs[0]
                        b_t = c_in1
                        if a_t != b_t:
                            matched = (r_idx, a_t, b_t, False)
                    elif (
                        f_uses.get(c_in1, 0) == 1 and c_in1 in f_prod
                        and f_prod[c_in1] not in skip_f
                        and final_ir[f_prod[c_in1]].kind == "Resize2x"
                    ):
                        r_idx = f_prod[c_in1]
                        a_t = final_ir[r_idx].inputs[0]
                        b_t = c_in0
                        if a_t != b_t:
                            matched = (r_idx, a_t, b_t, True)
                    if matched is not None:
                        r_idx, a_t, b_t, swapped = matched
                        ha, wa, c_a = shapes[a_t]
                        hb, wb, c_b = shapes[b_t]
                        if hb == ha * 2 and wb == wa * 2:
                            oc = op.attrs["oc"]
                            w_vals = op.weight
                            assert w_vals is not None
                            if swapped:
                                w_vals = reorder_1x1_weights_ab(w_vals, oc, c_b, c_a)
                            skip_f.add(r_idx)
                            skip_f.add(cat_idx)
                            replaced_f[idx] = IROp(
                                kind="FusedUp2xConcat1x1",
                                inputs=[a_t, b_t],
                                outputs=list(op.outputs),
                                attrs={"oc": oc, "c_a": c_a, "c_b": c_b},
                                weight=w_vals,
                                bias=op.bias,
                                act=op.act,
                            )
                            stats["up2x_concat_1x1_fused"] += 1
    final_ir = [replaced_f.get(idx, op) for idx, op in enumerate(final_ir) if idx not in skip_f]

    # Pass 3b-2: 2-input Concat(A, B) + Conv1x1 -> FusedConcat2_1x1(A, B)
    f_uses = count_final_uses(final_ir)
    f_prod = {o: idx for idx, op in enumerate(final_ir) for o in op.outputs}
    skip_f = set()
    replaced_f = {}
    for idx, op in enumerate(final_ir):
        if idx in skip_f or op.kind != "Conv":
            continue
        if (
            op.attrs["groups"] == 1
            and op.attrs["kh"] == 1 and op.attrs["kw"] == 1
            and op.attrs["sh"] == 1 and op.attrs["sw"] == 1
            and op.attrs["pt"] == 0 and op.attrs["pl"] == 0
            and op.attrs["pb"] == 0 and op.attrs["pr"] == 0
            and op.res_input is None
            and op.attrs["oc"] % 8 == 0
        ):
            cat_t = op.inputs[0]
            if f_uses.get(cat_t, 0) == 1 and cat_t in f_prod:
                cat_idx = f_prod[cat_t]
                cat_op = final_ir[cat_idx]
                if cat_idx not in skip_f and cat_op.kind == "Concat" and len(cat_op.inputs) == 2:
                    a_t, b_t = cat_op.inputs
                    if a_t != b_t:
                        _, _, c_a = shapes[a_t]
                        _, _, c_b = shapes[b_t]
                        oc = op.attrs["oc"]
                        skip_f.add(cat_idx)
                        replaced_f[idx] = IROp(
                            kind="FusedConcat2_1x1",
                            inputs=[a_t, b_t],
                            outputs=list(op.outputs),
                            attrs={"oc": oc, "c_a": c_a, "c_b": c_b},
                            weight=op.weight,
                            bias=op.bias,
                            act=op.act,
                        )
                        stats["concat2_1x1_fused"] += 1
    final_ir = [replaced_f.get(idx, op) for idx, op in enumerate(final_ir) if idx not in skip_f]

    # Pass 3b-3: Automatic Sparse Demand-Driven Detect Box Head (cv2.0 3x3 -> cv2.1 3x3 -> cv2.2 1x1)
    # Runs Class branch first, scans surviving anchors with AVX2 u8x32, and evaluates cv2.{0,1,2}
    # ONLY on deduplicated 3x3 receptive fields of surviving anchors (100% bit-exact!).
    if head_kind == HEAD_YOLO_DETECT:
        f_uses = count_final_uses(final_ir)
        f_prod = {o: idx for idx, op in enumerate(final_ir) for o in op.outputs}
        skip_f = set()
        insert_after: dict[int, list[IROp]] = {}
        for idx, op in enumerate(final_ir):
            if op.kind != "YoloDetectScale":
                continue
            box_t, cls_t = op.inputs[0], op.inputs[1]
            if f_uses.get(box_t, 0) != 1 or box_t not in f_prod:
                continue
            b2_idx = f_prod[box_t]
            b2 = final_ir[b2_idx]
            if not (
                b2_idx not in skip_f and b2.kind == "Conv"
                and b2.attrs["groups"] == 1
                and b2.attrs["kh"] == 1 and b2.attrs["kw"] == 1
                and b2.attrs["sh"] == 1 and b2.attrs["sw"] == 1
                and b2.attrs["pt"] == 0 and b2.attrs["pl"] == 0
                and b2.res_input is None and b2.act == ACT_NONE
                and b2.attrs["oc"] % 8 == 0
            ):
                continue
            b1_out = b2.inputs[0]
            if f_uses.get(b1_out, 0) != 1 or b1_out not in f_prod:
                continue
            b1_idx = f_prod[b1_out]
            b1 = final_ir[b1_idx]
            if not (
                b1_idx not in skip_f and b1.kind == "Conv"
                and b1.attrs["groups"] == 1
                and b1.attrs["kh"] == 3 and b1.attrs["kw"] == 3
                and b1.attrs["sh"] == 1 and b1.attrs["sw"] == 1
                and b1.attrs["pt"] == 1 and b1.attrs["pl"] == 1
                and b1.attrs["pb"] == 1 and b1.attrs["pr"] == 1
                and b1.res_input is None and b1.attrs["oc"] % 8 == 0
            ):
                continue
            b0_out = b1.inputs[0]
            if f_uses.get(b0_out, 0) != 1 or b0_out not in f_prod:
                continue
            b0_idx = f_prod[b0_out]
            b0 = final_ir[b0_idx]
            if not (
                b0_idx not in skip_f and b0.kind == "Conv"
                and b0.attrs["groups"] == 1
                and b0.attrs["kh"] == 3 and b0.attrs["kw"] == 3
                and b0.attrs["sh"] == 1 and b0.attrs["sw"] == 1
                and b0.attrs["pt"] == 1 and b0.attrs["pl"] == 1
                and b0.attrs["pb"] == 1 and b0.attrs["pr"] == 1
                and b0.res_input is None and b0.attrs["oc"] % 8 == 0
            ):
                continue
            feat_t = b0.inputs[0]
            fh, fw, fic = shapes[feat_t]
            ch, cw, _ = shapes[cls_t]
            if fic % 8 != 0 or (fh, fw) != (ch, cw) or feat_t == cls_t:
                continue
            if cls_t not in f_prod:
                continue
            cls_prod_idx = f_prod[cls_t]
            feat_prod_idx = f_prod.get(feat_t, -1)
            if feat_prod_idx >= cls_prod_idx:
                continue
            # Lower box branch to demand-driven SparseYoloDetectScale right after cls_t is produced!
            skip_f.add(b0_idx)
            skip_f.add(b1_idx)
            skip_f.add(b2_idx)
            skip_f.add(idx)
            sparse_op = IROp(
                kind="SparseYoloDetectScale",
                inputs=[feat_t, cls_t],
                outputs=[],
                attrs={
                    "stride": op.attrs["stride"],
                    "num_classes": op.attrs["num_classes"],
                    "reg_max": op.attrs["reg_max"],
                    "mid0_c": b0.attrs["oc"],
                    "mid1_c": b1.attrs["oc"],
                    "box_c": b2.attrs["oc"],
                    "act0": b0.act,
                    "act1": b1.act,
                    "act2": b2.act,
                    "b0_w": b0.weight,
                    "b0_b": b0.bias,
                    "b1_w": b1.weight,
                    "b1_b": b1.bias,
                    "b2_w": b2.weight,
                    "b2_b": b2.bias,
                },
            )
            insert_after.setdefault(cls_prod_idx, []).append(sparse_op)
            stats["sparse_detect_scales"] += 1

        if insert_after:
            new_ir: list[IROp] = []
            for idx, op in enumerate(final_ir):
                if idx not in skip_f:
                    new_ir.append(op)
                if idx in insert_after:
                    new_ir.extend(insert_after[idx])
            final_ir = new_ir

    # Pass 4: Static Tensor-Liveness Slot Allocator (zero steady-state heap allocs!)
    # Storage-alias lookup `r3(t)` shares slots across zero-copy Reshapes without losing logical shapes.
    last_use: dict[str, int] = {in_name: 0}
    for i, op in enumerate(final_ir):
        for inp in op.inputs:
            ri = r3(inp)
            last_use[ri] = max(last_use.get(ri, 0), i)
        if op.res_input is not None:
            rr = r3(op.res_input)
            last_use[rr] = max(last_use.get(rr, 0), i)
    if final_out_t:
        last_use[r3(final_out_t)] = len(final_ir)

    tensor_slot: dict[str, int] = {in_name: 0}
    slot_elems: list[int] = [in_h * in_w * eff_in_c + 16]
    free_slots: set[int] = set()
    active_tensors: dict[int, str] = {0: in_name}

    def get_slot(t: str) -> int:
        return tensor_slot[r3(t)]

    for i, op in enumerate(final_ir):
        op_in_slots = {get_slot(inp) for inp in op.inputs}
        if op.res_input is not None:
            op_in_slots.add(get_slot(op.res_input))

        # Allocate output slot (distinct from inputs so no aliasing bugs; except Act/Softmax in-place if last_use)
        for out_t in op.outputs:
            oh, ow, oc = shapes[out_t]
            oc_pad = ((oc + 7) // 8) * 8
            need = oh * ow * max(oc, oc_pad) + 16
            can_inplace = (
                (op.kind in ("Act", "Softmax") or (op.kind == "Elemwise" and len(op.inputs) == 1))
                and last_use.get(r3(op.inputs[0]), -1) == i
            )
            if can_inplace:
                s = get_slot(op.inputs[0])
                slot_elems[s] = max(slot_elems[s], need)
                tensor_slot[out_t] = s
                active_tensors[s] = out_t
                continue
            # Pick best-fit free slot (smallest slot >= need, else largest free slot) not in op_in_slots
            cands = [s for s in free_slots if s not in op_in_slots]
            if cands:
                ge = [s for s in cands if slot_elems[s] >= need]
                s = min(ge, key=lambda x: slot_elems[x]) if ge else max(cands, key=lambda x: slot_elems[x])
                free_slots.remove(s)
                slot_elems[s] = max(slot_elems[s], need)
            else:
                s = len(slot_elems)
                slot_elems.append(need)
            tensor_slot[out_t] = s
            active_tensors[s] = out_t

        # Release input slots whose last use is `i`
        in_set = {r3(inp) for inp in op.inputs}
        if op.res_input is not None:
            in_set.add(r3(op.res_input))
        for inp in in_set:
            if last_use.get(inp, -1) == i:
                s = tensor_slot[inp]
                if active_tensors.get(s) == inp:
                    del active_tensors[s]
                    free_slots.add(s)

    # Populate aliased tensor names into tensor_slot so Pass 5 can index tensor_slot[t] directly
    for aliased_t in list(ir_alias.keys()):
        root_t = r3(aliased_t)
        if root_t in tensor_slot:
            tensor_slot[aliased_t] = tensor_slot[root_t]

    # Pass 5: Emit packed weights & 22-u32 (88-byte) instruction stream
    all_f32: list[float] = []
    all_i16: list[int] = []
    all_scales: list[float] = []
    encoded_ops: list[tuple[int, ...]] = []
    op_counts: dict[str, int] = {}
    max_im2col = 0
    max_wino = 0

    for op in final_ir:
        if op.kind == "Conv":
            ih, iw, ic = shapes[op.inputs[0]]
            oh, ow, oc = shapes[op.outputs[0]]
            oc_pad = ((oc + 7) // 8) * 8
            groups = op.attrs["groups"]
            kh, kw = op.attrs["kh"], op.attrs["kw"]
            sh, sw = op.attrs["sh"], op.attrs["sw"]
            pt, pl = op.attrs["pt"], op.attrs["pl"]
            in_s = tensor_slot[op.inputs[0]]
            out_s = tensor_slot[op.outputs[0]]
            res_s = tensor_slot[op.res_input] if op.res_input is not None else 0
            flags = 0
            if op.res_input is not None:
                flags |= FLAG_PRE_ACT_RES_ADD if op.res_pre_act else FLAG_POST_ACT_RES_ADD

            w_vals = op.weight
            b_vals = op.bias
            assert w_vals is not None and b_vals is not None
            b_padded = list(b_vals) + [0.0] * (oc_pad - oc)
            sp = ((sh & 0xFF) << 24) | ((sw & 0xFF) << 16) | ((pt & 0xFF) << 8) | (pl & 0xFF)

            if groups == ic and groups == oc:
                # Depthwise Conv
                w_off = len(all_f32)
                all_f32.extend(pack_dw_kc(w_vals, oc, kh, kw))
                b_off = len(all_f32)
                all_f32.extend(b_vals)
                opcode = OP_CONV_DW3X3 if (kh == 3 and kw == 3) else OP_CONV_DW_GENERAL
                key = "DW3x3" if opcode == OP_CONV_DW3X3 else f"DW{kh}x{kw}"
                op_counts[key] = op_counts.get(key, 0) + 1
                encoded_ops.append((
                    opcode, op.act, flags, in_s, res_s, 0, 0, out_s,
                    ih, iw, ic, oh, ow, oc, oc, kh, kw, sp, w_off, b_off, 0, 0,
                ))
            elif kh == 1 and kw == 1 and sh == 1 and sw == 1 and pt == 0 and pl == 0:
                # Pointwise 1x1 Conv
                use_vp = (
                    dtype == "vpmadd"
                    and ic >= 64 and oc >= 64
                    and ic % 16 == 0 and oc % 16 == 0
                    and ic <= 512
                )
                if use_vp:
                    flags |= FLAG_USE_VPMADD
                    w_off = len(all_i16)
                    s_off = len(all_scales)
                    q16, ns = pack_vpmadd_1x1_i16(w_vals, oc, ic, qmax=1023)
                    all_i16.extend(q16)
                    all_scales.extend(ns)
                    b_off = len(all_f32)
                    all_f32.extend(b_vals)
                    op_counts["Conv1x1_vpmadd"] = op_counts.get("Conv1x1_vpmadd", 0) + 1
                    encoded_ops.append((
                        OP_CONV1X1_VPMADD, op.act, flags, in_s, res_s, 0, 0, out_s,
                        ih, iw, ic, oh, ow, oc, oc, 1, 1, sp, w_off, b_off, s_off, 0,
                    ))
                else:
                    w_off = len(all_f32)
                    all_f32.extend(pack_conv_nhwc_24(w_vals, oc, ic, 1, 1))
                    b_off = len(all_f32)
                    all_f32.extend(b_padded)
                    op_counts["Conv1x1_4x24"] = op_counts.get("Conv1x1_4x24", 0) + 1
                    encoded_ops.append((
                        OP_CONV1X1_4X24, op.act, flags, in_s, res_s, 0, 0, out_s,
                        ih, iw, ic, oh, ow, oc, oc_pad, 1, 1, sp, w_off, b_off, 0, 0,
                    ))
            elif (
                not disable_winograd
                and kh == 3 and kw == 3 and sh == 1 and sw == 1
                and pt == 1 and pl == 1 and op.attrs["pb"] == 1 and op.attrs["pr"] == 1
                and ic >= 16 and oc >= 16 and ic % 16 == 0 and oc % 16 == 0
            ):
                # Balanced Cook-Toom Winograd F(4x4, 3x3)
                use_vp = dtype == "vpmadd" and ic >= 64 and oc >= 64 and ic <= 512
                # Compute L2-resident plane buffer requirement
                batch_l2 = 12 if (ic + oc <= 96) else (8 if (ic + oc <= 256) else 4)
                max_wino = max(max_wino, 36 * (batch_l2 * max(ic, oc) + 16))
                if use_vp:
                    flags |= FLAG_USE_VPMADD
                    w_off = len(all_i16)
                    s_off = len(all_scales)
                    q16, ns = pack_vpmadd_wino4_i16(w_vals, oc, ic, qmax=1023)
                    all_i16.extend(q16)
                    all_scales.extend(ns)
                    b_off = len(all_f32)
                    all_f32.extend(b_vals)
                    op_counts["Wino4_vpmadd"] = op_counts.get("Wino4_vpmadd", 0) + 1
                    encoded_ops.append((
                        OP_CONV3X3_WINO4_VPMADD, op.act, flags, in_s, res_s, 0, 0, out_s,
                        ih, iw, ic, oh, ow, oc, oc, 3, 3, sp, w_off, b_off, s_off, 0,
                    ))
                else:
                    w_off = len(all_f32)
                    all_f32.extend(pack_conv3x3_winograd4_24(w_vals, oc, ic))
                    b_off = len(all_f32)
                    all_f32.extend(b_vals)
                    op_counts["Wino4_4x24"] = op_counts.get("Wino4_4x24", 0) + 1
                    encoded_ops.append((
                        OP_CONV3X3_WINO4_4X24, op.act, flags, in_s, res_s, 0, 0, out_s,
                        ih, iw, ic, oh, ow, oc, oc, 3, 3, sp, w_off, b_off, 0, 0,
                    ))
            elif (
                kh == 3 and kw == 3 and sh == 2 and sw == 2
                and pt == 1 and pl == 1 and op.attrs["pb"] == 1 and op.attrs["pr"] == 1
                and ic >= 16 and ic % 8 == 0 and oc % 8 == 0
                and ih >= 4 and iw >= 4 and ih % 2 == 0 and iw % 2 == 0
                and op.res_input is None
            ):
                # Direct zero-im2col 3x3 s=2 p=1 Conv (W10A12 vpmaddwd or FP32 4x24)
                use_vp = (
                    dtype == "vpmadd"
                    and ic >= 64 and oc >= 64
                    and ic % 16 == 0 and oc % 16 == 0
                    and ic <= 128
                )
                if use_vp:
                    flags |= FLAG_USE_VPMADD
                    w_off = len(all_i16)
                    s_off = len(all_scales)
                    q16, ns = pack_vpmadd_s2_i16(w_vals, oc, ic, qmax=511)
                    all_i16.extend(q16)
                    all_scales.extend(ns)
                    b_off = len(all_f32)
                    all_f32.extend(b_vals)
                    op_counts["Direct3x3S2_vpmadd"] = op_counts.get("Direct3x3S2_vpmadd", 0) + 1
                    encoded_ops.append((
                        OP_CONV3X3_S2_DIRECT_VPMADD, op.act, flags, in_s, 0, 0, 0, out_s,
                        ih, iw, ic, oh, ow, oc, oc, 3, 3, sp, w_off, b_off, s_off, 0,
                    ))
                else:
                    w_off = len(all_f32)
                    all_f32.extend(pack_conv_nhwc_24(w_vals, oc, ic, 3, 3))
                    b_off = len(all_f32)
                    all_f32.extend(b_padded)
                    op_counts["Direct3x3S2_4x24"] = op_counts.get("Direct3x3S2_4x24", 0) + 1
                    encoded_ops.append((
                        OP_CONV3X3_S2_DIRECT_4X24, op.act, flags, in_s, 0, 0, 0, out_s,
                        ih, iw, ic, oh, ow, oc, oc_pad, 3, 3, sp, w_off, b_off, 0, 0,
                    ))
            else:
                # General KxK row-tiled im2col + 4x24 GEMM
                w_off = len(all_f32)
                all_f32.extend(pack_conv_nhwc_24(w_vals, oc, ic, kh, kw))
                b_off = len(all_f32)
                all_f32.extend(b_padded)
                # Row-strip im2col uses up to min(ow, 72) * kh * kw * ic floats per strip
                max_im2col = max(max_im2col, min(ow, 72) * kh * kw * ic + 16)
                op_counts[f"Im2col_{kh}x{kw}_s{sh}"] = op_counts.get(f"Im2col_{kh}x{kw}_s{sh}", 0) + 1
                encoded_ops.append((
                    OP_CONV_IM2COL_4X24, op.act, flags, in_s, res_s, 0, 0, out_s,
                    ih, iw, ic, oh, ow, oc, oc_pad, kh, kw, sp, w_off, b_off, 0, 0,
                ))
        elif op.kind == "FusedUp2xConcat1x1":
            ha, wa, c_a = shapes[op.inputs[0]]
            hb, wb, c_b = shapes[op.inputs[1]]
            oc = op.attrs["oc"]
            ic_tot = c_a + c_b
            w_vals = op.weight
            b_vals = op.bias
            assert w_vals is not None and b_vals is not None
            # Reuse per-thread im2col scratch as L1-resident coarse u_row[wa * oc]
            max_im2col = max(max_im2col, wa * oc + 16)
            use_vp = (
                dtype == "vpmadd"
                and c_a >= 64 and c_b >= 64 and oc >= 64
                and c_a % 16 == 0 and c_b % 16 == 0 and oc % 16 == 0
                and c_a <= 512 and c_b <= 512
            )
            if use_vp:
                w_off = len(all_i16)
                s_off = len(all_scales)
                q16, ns = pack_vpmadd_1x1_i16(w_vals, oc, ic_tot, qmax=1023)
                all_i16.extend(q16)
                all_scales.extend(ns)
                b_off = len(all_f32)
                all_f32.extend(b_vals)
                op_counts["FusedUp2xConcat1x1_vp"] = op_counts.get("FusedUp2xConcat1x1_vp", 0) + 1
                encoded_ops.append((
                    OP_FUSED_UP2X_CONCAT_1X1_VPMADD, op.act, FLAG_USE_VPMADD,
                    tensor_slot[op.inputs[0]], tensor_slot[op.inputs[1]], 0, 0, tensor_slot[op.outputs[0]],
                    ha, wa, c_a, hb, wb, oc, oc, 1, 1, 0, w_off, b_off, s_off, c_b,
                ))
            else:
                w_off = len(all_f32)
                all_f32.extend(pack_conv_nhwc_24(w_vals, oc, ic_tot, 1, 1))
                b_off = len(all_f32)
                all_f32.extend(b_vals)
                op_counts["FusedUp2xConcat1x1_4x24"] = op_counts.get("FusedUp2xConcat1x1_4x24", 0) + 1
                encoded_ops.append((
                    OP_FUSED_UP2X_CONCAT_1X1_4X24, op.act, 0,
                    tensor_slot[op.inputs[0]], tensor_slot[op.inputs[1]], 0, 0, tensor_slot[op.outputs[0]],
                    ha, wa, c_a, hb, wb, oc, oc, 1, 1, 0, w_off, b_off, 0, c_b,
                ))
        elif op.kind == "FusedConcat2_1x1":
            ih, iw, c_a = shapes[op.inputs[0]]
            _, _, c_b = shapes[op.inputs[1]]
            oc = op.attrs["oc"]
            ic_tot = c_a + c_b
            w_vals = op.weight
            b_vals = op.bias
            assert w_vals is not None and b_vals is not None
            use_vp = (
                dtype == "vpmadd"
                and c_a >= 64 and c_b >= 64 and oc >= 64
                and c_a % 16 == 0 and c_b % 16 == 0 and oc % 16 == 0
                and ic_tot <= 512
            )
            if use_vp:
                w_off = len(all_i16)
                s_off = len(all_scales)
                q16, ns = pack_vpmadd_1x1_i16(w_vals, oc, ic_tot, qmax=1023)
                all_i16.extend(q16)
                all_scales.extend(ns)
                b_off = len(all_f32)
                all_f32.extend(b_vals)
                op_counts["FusedConcat2_1x1_vp"] = op_counts.get("FusedConcat2_1x1_vp", 0) + 1
                encoded_ops.append((
                    OP_FUSED_CONCAT2_1X1_VPMADD, op.act, FLAG_USE_VPMADD,
                    tensor_slot[op.inputs[0]], tensor_slot[op.inputs[1]], 0, 0, tensor_slot[op.outputs[0]],
                    ih, iw, c_a, ih, iw, oc, oc, 1, 1, 0, w_off, b_off, s_off, c_b,
                ))
            else:
                w_off = len(all_f32)
                all_f32.extend(pack_conv_nhwc_24(w_vals, oc, ic_tot, 1, 1))
                b_off = len(all_f32)
                all_f32.extend(b_vals)
                op_counts["FusedConcat2_1x1_4x24"] = op_counts.get("FusedConcat2_1x1_4x24", 0) + 1
                encoded_ops.append((
                    OP_FUSED_CONCAT2_1X1_4X24, op.act, 0,
                    tensor_slot[op.inputs[0]], tensor_slot[op.inputs[1]], 0, 0, tensor_slot[op.outputs[0]],
                    ih, iw, c_a, ih, iw, oc, oc, 1, 1, 0, w_off, b_off, 0, c_b,
                ))
        elif op.kind == "SparseYoloDetectScale":
            fh, fw, fic = shapes[op.inputs[0]]
            mid0_c = op.attrs["mid0_c"]
            mid1_c = op.attrs["mid1_c"]
            box_c = op.attrs["box_c"]
            w_off = len(all_f32)
            all_f32.extend(pack_conv_nhwc_24(op.attrs["b0_w"], mid0_c, fic, 3, 3))
            all_f32.extend(op.attrs["b0_b"])
            all_f32.extend(pack_conv_nhwc_24(op.attrs["b1_w"], mid1_c, mid0_c, 3, 3))
            all_f32.extend(op.attrs["b1_b"])
            all_f32.extend(pack_conv_nhwc_24(op.attrs["b2_w"], box_c, mid1_c, 1, 1))
            all_f32.extend(op.attrs["b2_b"])
            act_packed = op.attrs["act0"] | (op.attrs["act1"] << 8) | (op.attrs["act2"] << 16)
            op_counts["SparseYoloDetect"] = op_counts.get("SparseYoloDetect", 0) + 1
            encoded_ops.append((
                OP_YOLO_SPARSE_DETECT_SCALE, act_packed, 0,
                tensor_slot[op.inputs[0]], tensor_slot[op.inputs[1]], 0, 0, 0,
                fh, fw, fic, mid0_c, mid1_c, box_c, op.attrs["num_classes"],
                op.attrs["stride"], op.attrs["num_classes"], 0, w_off, 0, 0, op.attrs["reg_max"],
            ))
        elif op.kind == "Add":
            ih, iw, ic = shapes[op.inputs[0]]
            op_counts["Add"] = op_counts.get("Add", 0) + 1
            encoded_ops.append((
                OP_ADD, op.act, 0, tensor_slot[op.inputs[0]], tensor_slot[op.inputs[1]], 0, 0,
                tensor_slot[op.outputs[0]], ih, iw, ic, ih, iw, ic, ic, 0, 0, 0, 0, 0, 0, 0,
            ))
        elif op.kind == "Concat":
            oh, ow, oc = shapes[op.outputs[0]]
            cs = op.attrs["cs"]
            n_in = len(op.inputs)
            s_ins = [tensor_slot[x] for x in op.inputs] + [0] * (4 - n_in)
            c_ins = list(cs) + [0] * (4 - n_in)
            op_counts["Concat"] = op_counts.get("Concat", 0) + 1
            encoded_ops.append((
                OP_CONCAT, 0, 0, s_ins[0], s_ins[1], s_ins[2], s_ins[3],
                tensor_slot[op.outputs[0]], oh, ow, c_ins[0], oh, ow, oc, c_ins[1],
                c_ins[2], c_ins[3], 0, 0, 0, 0, n_in,
            ))
        elif op.kind == "SplitSlice":
            ih, iw, ic = shapes[op.inputs[0]]
            out_c = op.attrs["out_c"]
            src_col = op.attrs["src_col"]
            op_counts["Split"] = op_counts.get("Split", 0) + 1
            encoded_ops.append((
                OP_SPLIT, 0, 0, tensor_slot[op.inputs[0]], 0, 0, 0, tensor_slot[op.outputs[0]],
                ih, iw, ic, ih, iw, out_c, src_col, 0, 0, 0, 0, 0, 0, 0,
            ))
        elif op.kind == "Resize2x":
            ih, iw, ic = shapes[op.inputs[0]]
            oh, ow, oc = shapes[op.outputs[0]]
            op_counts["Resize2x"] = op_counts.get("Resize2x", 0) + 1
            encoded_ops.append((
                OP_RESIZE2X, 0, 0, tensor_slot[op.inputs[0]], 0, 0, 0, tensor_slot[op.outputs[0]],
                ih, iw, ic, oh, ow, oc, oc, 0, 0, 0, 0, 0, 0, 0,
            ))
        elif op.kind in ("MaxPool", "AvgPool"):
            ih, iw, ic = shapes[op.inputs[0]]
            oh, ow, oc = shapes[op.outputs[0]]
            kh, kw = op.attrs["kh"], op.attrs["kw"]
            sh, sw = op.attrs["sh"], op.attrs["sw"]
            pt, pl = op.attrs["pt"], op.attrs["pl"]
            if op.kind == "MaxPool" and kh == 5 and kw == 5 and sh == 1 and sw == 1 and pt == 2 and pl == 2:
                max_im2col = max(max_im2col, 5 * iw * ic + 16)
            sp = ((sh & 0xFF) << 24) | ((sw & 0xFF) << 16) | ((pt & 0xFF) << 8) | (pl & 0xFF)
            opcode = OP_MAXPOOL if op.kind == "MaxPool" else OP_AVGPOOL
            op_counts[op.kind] = op_counts.get(op.kind, 0) + 1
            encoded_ops.append((
                opcode, 0, 0, tensor_slot[op.inputs[0]], 0, 0, 0, tensor_slot[op.outputs[0]],
                ih, iw, ic, oh, ow, oc, oc, kh, kw, sp, 0, 0, 0, 0,
            ))
        elif op.kind == "GlobalAvgPool":
            ih, iw, ic = shapes[op.inputs[0]]
            op_counts["GlobalAvgPool"] = op_counts.get("GlobalAvgPool", 0) + 1
            encoded_ops.append((
                OP_GLOBAL_AVGPOOL, 0, 0, tensor_slot[op.inputs[0]], 0, 0, 0, tensor_slot[op.outputs[0]],
                ih, iw, ic, 1, 1, ic, ic, 0, 0, 0, 0, 0, 0, 0,
            ))
        elif op.kind == "Gemm":
            oc = op.attrs["oc"]
            ic = op.attrs["ic"]
            m_h = op.attrs.get("m_h", 1)
            m_w = op.attrs.get("m_w", 1)
            oc_pad = ((oc + 7) // 8) * 8
            res_s = tensor_slot[op.res_input] if op.res_input is not None else 0
            flags = 0
            if op.res_input is not None:
                flags |= FLAG_PRE_ACT_RES_ADD if op.res_pre_act else FLAG_POST_ACT_RES_ADD
            w_vals = op.weight
            b_vals = op.bias
            assert w_vals is not None and b_vals is not None
            w_off = len(all_f32)
            all_f32.extend(pack_conv_nhwc_24(w_vals, oc, ic, 1, 1))
            b_off = len(all_f32)
            all_f32.extend(list(b_vals) + [0.0] * (oc_pad - oc))
            op_counts["Gemm"] = op_counts.get("Gemm", 0) + 1
            encoded_ops.append((
                OP_GEMM, op.act, flags, tensor_slot[op.inputs[0]], res_s, 0, 0, tensor_slot[op.outputs[0]],
                m_h, m_w, ic, m_h, m_w, oc, oc_pad, 1, 1, 0, w_off, b_off, 0, 0,
            ))
        elif op.kind == "Transpose":
            d0, d1, d2, d3 = op.attrs["in_d4"]
            o0, o1, o2, o3 = op.attrs["out_d4"]
            p0, p1, p2, p3 = op.attrs["p4"]
            perm_packed = (p0 & 0xFF) | ((p1 & 0xFF) << 8) | ((p2 & 0xFF) << 16) | ((p3 & 0xFF) << 24)
            op_counts["Transpose"] = op_counts.get("Transpose", 0) + 1
            encoded_ops.append((
                OP_TRANSPOSE, 0, 0, tensor_slot[op.inputs[0]], 0, 0, 0, tensor_slot[op.outputs[0]],
                d0, d1, d2, o0, o1, o2, 0, d3, o3, 0, 0, 0, 0, perm_packed,
            ))
        elif op.kind == "BatchedMatMul":
            g_cnt = op.attrs["g_cnt"]
            m_a = op.attrs["m"]
            k_a = op.attrs["k"]
            n_b = op.attrs["n"]
            flags = 0
            if op.attrs["trans_b"]:
                flags |= BMM_FLAG_TRANS_B
            if op.attrs.get("b_bcast", False):
                flags |= BMM_FLAG_B_BROADCAST
            s_off = 0
            if op.attrs.get("scale") is not None:
                flags |= BMM_FLAG_HAS_SCALE
                s_off = len(all_f32)
                all_f32.append(float(op.attrs["scale"]))
            op_counts["BatchedMatMul"] = op_counts.get("BatchedMatMul", 0) + 1
            encoded_ops.append((
                OP_BATCHED_MATMUL, op.act, flags,
                tensor_slot[op.inputs[0]], tensor_slot[op.inputs[1]], 0, 0, tensor_slot[op.outputs[0]],
                g_cnt, m_a, k_a, g_cnt, m_a, n_b, n_b, 0, 0, 0, 0, 0, s_off, 0,
            ))
        elif op.kind == "Softmax":
            ih, iw, ic = shapes[op.inputs[0]]
            op_counts["Softmax"] = op_counts.get("Softmax", 0) + 1
            encoded_ops.append((
                OP_SOFTMAX, 0, 0, tensor_slot[op.inputs[0]], 0, 0, 0, tensor_slot[op.outputs[0]],
                ih, iw, ic, ih, iw, ic, ic, 0, 0, 0, 0, 0, 0, 0,
            ))
        elif op.kind == "LayerNorm":
            ih, iw, ic = shapes[op.inputs[0]]
            flags = 0
            w_off = 0
            if op.weight is not None:
                w_off = len(all_f32)
                all_f32.extend(op.weight)
            else:
                flags |= 1
            b_off = 0
            if op.bias is not None:
                b_off = len(all_f32)
                all_f32.extend(op.bias)
            else:
                flags |= 2
            s_off = len(all_f32)
            all_f32.append(float(op.attrs.get("eps", 1e-5)))
            op_counts["LayerNorm"] = op_counts.get("LayerNorm", 0) + 1
            encoded_ops.append((
                OP_LAYERNORM, op.act, flags, tensor_slot[op.inputs[0]], 0, 0, 0, tensor_slot[op.outputs[0]],
                ih, iw, ic, ih, iw, ic, ic, 0, 0, 0, w_off, b_off, s_off, 0,
            ))
        elif op.kind == "Elemwise":
            ih, iw, ic = shapes[op.outputs[0]]
            sub_op = op.attrs["sub_op"]
            bcast = op.attrs["bcast"]
            flags = bcast | (ELEM_FLAG_SWAP if op.attrs.get("swap", False) else 0)
            in2_s = tensor_slot[op.inputs[1]] if len(op.inputs) >= 2 else 0
            w_off = 0
            if op.weight is not None:
                w_off = len(all_f32)
                all_f32.extend(op.weight)
            op_counts["Elemwise"] = op_counts.get("Elemwise", 0) + 1
            encoded_ops.append((
                OP_ELEMWISE, op.act, flags, tensor_slot[op.inputs[0]], in2_s, 0, 0, tensor_slot[op.outputs[0]],
                ih, iw, ic, ih, iw, ic, ic, 0, 0, 0, w_off, 0, 0, sub_op,
            ))
        elif op.kind == "Pad":
            ih, iw, ic = shapes[op.inputs[0]]
            oh, ow, oc = shapes[op.outputs[0]]
            pt, pl, pb, pr = op.attrs["pt"], op.attrs["pl"], op.attrs["pb"], op.attrs["pr"]
            sp = ((pt & 0xFF) << 24) | ((pl & 0xFF) << 16) | ((pb & 0xFF) << 8) | (pr & 0xFF)
            val = float(op.attrs.get("val", 0.0))
            flags = 0
            s_off = 0
            if abs(val) > 1e-12:
                flags = 1
                s_off = len(all_f32)
                all_f32.append(val)
            op_counts["Pad"] = op_counts.get("Pad", 0) + 1
            encoded_ops.append((
                OP_PAD, 0, flags, tensor_slot[op.inputs[0]], 0, 0, 0, tensor_slot[op.outputs[0]],
                ih, iw, ic, oh, ow, oc, oc, 0, 0, sp, 0, 0, s_off, 0,
            ))
        elif op.kind == "Act":
            ih, iw, ic = shapes[op.inputs[0]]
            op_counts["Act"] = op_counts.get("Act", 0) + 1
            encoded_ops.append((
                OP_ACT, op.act, 0, tensor_slot[op.inputs[0]], 0, 0, 0, tensor_slot[op.outputs[0]],
                ih, iw, ic, ih, iw, ic, ic, 0, 0, 0, 0, 0, 0, 0,
            ))
        elif op.kind == "YoloDetectScale":
            bh, bw, bc = shapes[op.inputs[0]]
            op_counts["YoloDetectScale"] = op_counts.get("YoloDetectScale", 0) + 1
            encoded_ops.append((
                OP_YOLO_DETECT_SCALE, 0, 0,
                tensor_slot[op.inputs[0]], tensor_slot[op.inputs[1]], 0, 0, 0,
                bh, bw, bc, bh, bw, op.attrs["num_classes"], 0,
                op.attrs["stride"], op.attrs["num_classes"], 0, 0, 0, 0, op.attrs["reg_max"],
            ))
        else:
            raise ValueError(f"cannot encode IR op: {op.kind}")

    out_slot = tensor_slot[final_out_t] if final_out_t else 0
    if final_out_t:
        oh, ow, oc = shapes[final_out_t]
        out_len = oh * ow * oc
    else:
        out_len = 0

    # Serialize VNMG0001 binary
    header = bytearray(MAGIC)
    header += struct.pack(
        "<14I",
        in_h,
        in_w,
        eff_in_c,
        head_kind,
        preprocess_mode,
        len(slot_elems),
        len(encoded_ops),
        out_slot,
        out_len,
        len(all_f32),
        len(all_i16),
        len(all_scales),
        max_im2col,
        max_wino,
    )
    header += struct.pack("<6f", norm_mean[0], norm_mean[1], norm_mean[2], norm_std[0], norm_std[1], norm_std[2])
    assert len(header) == 88

    slot_bytes = struct.pack(f"<{len(slot_elems)}I", *slot_elems)
    op_bytes = bytearray()
    for e in encoded_ops:
        assert len(e) == 22
        op_bytes += struct.pack("<22I", *e)

    if np is not None:
        f32_bytes = np.asarray(all_f32, dtype="<f4").tobytes() if all_f32 else b""
        i16_bytes = np.asarray(all_i16, dtype="<i2").tobytes() if all_i16 else b""
        sc_bytes = np.asarray(all_scales, dtype="<f4").tobytes() if all_scales else b""
    else:
        f32_bytes = struct.pack(f"<{len(all_f32)}f", *all_f32) if all_f32 else b""
        i16_bytes = struct.pack(f"<{len(all_i16)}h", *all_i16) if all_i16 else b""
        sc_bytes = struct.pack(f"<{len(all_scales)}f", *all_scales) if all_scales else b""

    payload = bytes(header) + slot_bytes + bytes(op_bytes) + f32_bytes + i16_bytes + sc_bytes
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(payload)

    ram_kb = sum(slot_elems) * 4 / 1024.0
    head_str = {0: "Classifier", 1: "YoloDetect", 2: "Raw"}[head_kind]
    print(
        f"compiled {src.name} -> {dst} ({len(payload):,} bytes)\n"
        f"  input={in_h}x{in_w}x{eff_in_c} head={head_str} out_len={out_len} pre={preprocess_mode} dtype={dtype}\n"
        f"  ops={len(encoded_ops)} {op_counts}\n"
        f"  fusions: bn_folded={stats['bn_folded']} act_fused={stats['act_fused']} "
        f"res_fused={stats['res_fused']} up2x_cat_1x1={stats['up2x_concat_1x1_fused']} "
        f"cat2_1x1={stats['concat2_1x1_fused']} sparse_det={stats['sparse_detect_scales']} "
        f"gray8_stem={stats['gray8_stem']}\n"
        f"  quant: dq_weights={stats['dq_weights']} qdq_acts={stats['qdq_acts']} "
        f"conv_integer={stats['conv_integer']} qlinear_ops={stats['qlinear_ops']}\n"
        f"  liveness slots={len(slot_elems)} worker_ram={ram_kb:.1f} KB "
        f"(f32={len(all_f32):,} i16={len(all_i16):,} scales={len(all_scales):,})"
    )
    return {
        "bytes": len(payload),
        "ops": len(encoded_ops),
        "slots": len(slot_elems),
        "ram_kb": ram_kb,
        "op_counts": op_counts,
        "stats": stats,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="General Pure-Blood ONNX -> .veinsm (VNMG0001) AOT Compiler")
    ap.add_argument("src", help="Input .onnx model path")
    ap.add_argument("dst", help="Output .veinsm model path")
    g_col = ap.add_mutually_exclusive_group()
    g_col.add_argument("--gray8", action="store_true", help="Collapse 3-ch stem to 1-ch Gray8")
    g_col.add_argument("--rgb", action="store_true", help="Keep full 3-ch RGB input")
    ap.add_argument("--norm", choices=["auto", "imagenet", "01", "none"], default="auto")
    ap.add_argument("--dtype", choices=["fp32", "vpmadd"], default="fp32")
    ap.add_argument("--input-size", default="", help="Override input H,W (e.g. 640 or 640,640)")
    ap.add_argument("--no-winograd", action="store_true", help="Disable Winograd F(4x4,3x3)")
    args = ap.parse_args()

    color = "gray8" if args.gray8 else ("rgb" if args.rgb else "auto")
    input_size = None
    if args.input_size:
        parts = [int(x) for x in args.input_size.split(",")]
        input_size = (parts[0], parts[0]) if len(parts) == 1 else (parts[0], parts[1])

    compile_onnx_to_veinsm(
        Path(args.src),
        Path(args.dst),
        color=color,
        norm=args.norm,
        dtype=args.dtype,
        input_size=input_size,
        disable_winograd=args.no_winograd,
    )


if __name__ == "__main__":
    main()
