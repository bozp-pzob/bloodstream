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

# Op flags
FLAG_POST_ACT_RES_ADD = 1
FLAG_PRE_ACT_RES_ADD = 2
FLAG_USE_VPMADD = 4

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

    # Resolve input H, W, C
    assert len(in_dims) == 4, f"expected 4D NCHW input, got {in_dims}"
    orig_in_c = int(in_dims[1]) if isinstance(in_dims[1], int) else 3
    if input_size is not None:
        in_h, in_w = input_size
    else:
        assert isinstance(in_dims[2], int) and isinstance(in_dims[3], int), (
            f"dynamic input spatial dims {in_dims}; pass --input-size H,W"
        )
        in_h, in_w = int(in_dims[2]), int(in_dims[3])

    # Detect YOLOv8-style Detect head before lowering
    yolo_info = detect_yolo_head(raw_nodes, inits, out_name)
    tail_skip: set[int] = set()
    head_kind = HEAD_CLASSIFIER
    yolo_scale_pairs: list[tuple[str, str]] = []
    yolo_num_classes = 80
    yolo_reg_max = 16
    if yolo_info is not None:
        tail_skip, yolo_scale_pairs, yolo_num_classes, yolo_reg_max = yolo_info
        head_kind = HEAD_YOLO_DETECT

    # Resolve normalization & preprocess mode
    if norm == "auto":
        norm = "01" if head_kind == HEAD_YOLO_DETECT else "imagenet"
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

    # Build alias map for Dropout / Identity / Reshape / Flatten / Squeeze
    alias: dict[str, str] = {}

    def resolve(t: str) -> str:
        while t in alias:
            t = alias[t]
        return t

    # Pass 1: Lower ONNX nodes -> IROps with Conv+BN folding and Sigmoid+Mul -> SiLU
    consumers = get_consumers(active_nodes)
    consumed_nodes: set[int] = set()
    ir_ops: list[IROp] = []
    stats = {"bn_folded": 0, "act_fused": 0, "res_fused": 0, "gray8_stem": False}

    for idx, n in enumerate(active_nodes):
        if idx in consumed_nodes:
            continue
        ins = [resolve(x) for x in n.inputs]

        if n.op_type in ("Dropout", "Identity", "Flatten", "Squeeze"):
            alias[n.outputs[0]] = ins[0]
            continue

        if n.op_type == "Reshape":
            # Valid no-op when reshaping [1, C, 1, 1] -> [1, C] or [1, C] -> [1, C]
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

        if n.op_type == "Clip":
            cmin = float(n.attrs.get("min", -1e30))
            cmax = float(n.attrs.get("max", 1e30))
            if len(n.inputs) >= 2 and n.inputs[1] and n.inputs[1] in inits:
                cmin = float(inits[n.inputs[1]].values[0])
            if len(n.inputs) >= 3 and n.inputs[2] and n.inputs[2] in inits:
                cmax = float(inits[n.inputs[2]].values[0])
            if abs(cmin - 0.0) < 1e-5 and abs(cmax - 6.0) < 1e-5:
                ir_ops.append(IROp(kind="Act", inputs=[ins[0]], outputs=[n.outputs[0]], act=ACT_RELU6))
            elif abs(cmin - 0.0) < 1e-5 and cmax > 1e10:
                ir_ops.append(IROp(kind="Act", inputs=[ins[0]], outputs=[n.outputs[0]], act=ACT_RELU))
            else:
                raise ValueError(f"unsupported Clip bounds [{cmin}, {cmax}]")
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

        if n.op_type == "Add":
            ir_ops.append(IROp(kind="Add", inputs=[ins[0], ins[1]], outputs=[n.outputs[0]]))
            continue

        if n.op_type == "Concat":
            axis = int(n.attrs.get("axis", 1))
            assert axis == 1, f"only channel-axis Concat (axis=1) supported, got axis={axis}"
            ir_ops.append(IROp(kind="Concat", inputs=ins, outputs=[n.outputs[0]]))
            continue

        if n.op_type == "Split":
            axis = int(n.attrs.get("axis", 1))
            assert axis == 1, f"only channel-axis Split (axis=1) supported, got axis={axis}"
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
            w_t = inits[n.inputs[1]]
            trans_b = int(n.attrs.get("transB", 0)) if n.op_type == "Gemm" else 0
            alpha = float(n.attrs.get("alpha", 1.0))
            beta = float(n.attrs.get("beta", 1.0))
            if trans_b:
                oc, ic = w_t.dims[0], w_t.dims[1]
                w_vals = [v * alpha for v in w_t.values]
            else:
                ic, oc = w_t.dims[0], w_t.dims[1]
                w_vals = [0.0] * (oc * ic)
                for r in range(ic):
                    for c in range(oc):
                        w_vals[c * ic + r] = w_t.values[r * oc + c] * alpha
            if len(n.inputs) >= 3 and n.inputs[2] and n.inputs[2] in inits:
                b_vals = [v * beta for v in inits[n.inputs[2]].values]
            else:
                b_vals = [0.0] * oc
            ir_ops.append(IROp(
                kind="Gemm", inputs=[ins[0]], outputs=[n.outputs[0]],
                attrs={"oc": oc, "ic": ic}, weight=w_vals, bias=b_vals,
            ))
            continue

        raise ValueError(f"unsupported ONNX op: {n.op_type} ({n.name})")

    # Pass 2: Fuse Conv + Activation and Conv + ResidualAdd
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

    # 2a. Fuse Conv -> Act (and Gemm -> Act)
    uses = count_ir_uses(ir_ops)
    fused_ops: list[IROp] = []
    skip_ir: set[int] = set()
    prod_ir: dict[str, int] = {o: i for i, op in enumerate(ir_ops) for o in op.outputs}
    for i, op in enumerate(ir_ops):
        if i in skip_ir:
            continue
        if op.kind in ("Conv", "Gemm", "Add") and op.act == ACT_NONE:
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

    # 2b. Fuse Conv + ResidualAdd (when Conv output has single consumer = Add, and other input is already defined!)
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
        if op.kind == "Conv" and op.attrs["groups"] == 1 and op.res_input is None:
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
                                # Post-act residual add: act(conv + bias) + res
                                op.res_input = other
                                op.res_pre_act = False
                                op.outputs[0] = ir_ops[j].outputs[0]
                                skip_ir.add(j)
                                stats["res_fused"] += 1
                            elif op.act == ACT_NONE:
                                # Pre-act residual add (ResNet): act(conv + bias + res)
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

    # Pass 3: Shape inference + Split expansion + AvgPool->GAP promotion
    shapes: dict[str, tuple[int, int, int]] = {in_name: (in_h, in_w, eff_in_c)}
    final_ir: list[IROp] = []

    for op in ir_ops:
        if op.kind == "Conv":
            ih, iw, ic = shapes[op.inputs[0]]
            assert ic == op.attrs["ic"], f"Conv IC mismatch: tensor={ic}, weight={op.attrs['ic']}"
            kh, kw = op.attrs["kh"], op.attrs["kw"]
            sh, sw = op.attrs["sh"], op.attrs["sw"]
            pt, pl, pb, pr = op.attrs["pt"], op.attrs["pl"], op.attrs["pb"], op.attrs["pr"]
            oh = (ih + pt + pb - kh) // sh + 1
            ow = (iw + pl + pr - kw) // sw + 1
            oc = op.attrs["oc"]
            shapes[op.outputs[0]] = (oh, ow, oc)
            if op.res_input is not None:
                assert shapes[op.res_input] == (oh, ow, oc), (
                    f"Residual shape mismatch: {shapes[op.res_input]} vs {(oh, ow, oc)}"
                )
            final_ir.append(op)
        elif op.kind == "Act":
            shapes[op.outputs[0]] = shapes[op.inputs[0]]
            final_ir.append(op)
        elif op.kind == "Add":
            s0 = shapes[op.inputs[0]]
            s1 = shapes[op.inputs[1]]
            assert s0 == s1, f"Add shape mismatch: {s0} vs {s1}"
            shapes[op.outputs[0]] = s0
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
                shapes[op.outputs[0]] = (h0, w0, sum(cs))
                final_ir.append(op)
            else:
                cur_in = op.inputs[:4]
                cur_cs = cs[:4]
                tmp_name = f"__cat_chain_{len(final_ir)}"
                shapes[tmp_name] = (h0, w0, sum(cur_cs))
                final_ir.append(IROp(kind="Concat", inputs=cur_in, outputs=[tmp_name], attrs={"cs": cur_cs}))
                rem_in = op.inputs[4:]
                rem_cs = cs[4:]
                while len(rem_in) > 3:
                    nxt_name = f"__cat_chain_{len(final_ir)}"
                    chunk_in = [tmp_name] + rem_in[:3]
                    chunk_cs = [shapes[tmp_name][2]] + rem_cs[:3]
                    shapes[nxt_name] = (h0, w0, sum(chunk_cs))
                    final_ir.append(IROp(kind="Concat", inputs=chunk_in, outputs=[nxt_name], attrs={"cs": chunk_cs}))
                    tmp_name = nxt_name
                    rem_in = rem_in[3:]
                    rem_cs = rem_cs[3:]
                last_in = [tmp_name] + rem_in
                last_cs = [shapes[tmp_name][2]] + rem_cs
                shapes[op.outputs[0]] = (h0, w0, sum(last_cs))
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
                shapes[out_t] = (ih, iw, sc)
                final_ir.append(IROp(
                    kind="SplitSlice",
                    inputs=[op.inputs[0]],
                    outputs=[out_t],
                    attrs={"src_col": col, "out_c": sc},
                ))
                col += sc
        elif op.kind == "Resize2x":
            ih, iw, ic = shapes[op.inputs[0]]
            shapes[op.outputs[0]] = (ih * 2, iw * 2, ic)
            final_ir.append(op)
        elif op.kind == "MaxPool":
            ih, iw, ic = shapes[op.inputs[0]]
            kh, kw = op.attrs["kh"], op.attrs["kw"]
            sh, sw = op.attrs["sh"], op.attrs["sw"]
            pt, pl = op.attrs["pt"], op.attrs["pl"]
            oh = (ih + 2 * pt - kh) // sh + 1
            ow = (iw + 2 * pl - kw) // sw + 1
            shapes[op.outputs[0]] = (oh, ow, ic)
            final_ir.append(op)
        elif op.kind == "AvgPool":
            ih, iw, ic = shapes[op.inputs[0]]
            kh, kw = op.attrs["kh"], op.attrs["kw"]
            sh, sw = op.attrs["sh"], op.attrs["sw"]
            pt, pl = op.attrs["pt"], op.attrs["pl"]
            oh = (ih + 2 * pt - kh) // sh + 1
            ow = (iw + 2 * pl - kw) // sw + 1
            shapes[op.outputs[0]] = (oh, ow, ic)
            if oh == 1 and ow == 1 and pt == 0 and pl == 0 and kh == ih and kw == iw:
                final_ir.append(IROp(kind="GlobalAvgPool", inputs=[op.inputs[0]], outputs=[op.outputs[0]]))
            else:
                final_ir.append(op)
        elif op.kind == "GlobalAvgPool":
            _, _, ic = shapes[op.inputs[0]]
            shapes[op.outputs[0]] = (1, 1, ic)
            final_ir.append(op)
        elif op.kind == "Gemm":
            ih, iw, ic = shapes[op.inputs[0]]
            assert ih * iw * ic == op.attrs["ic"], (
                f"Gemm input mismatch: {(ih, iw, ic)} vs {op.attrs['ic']}"
            )
            shapes[op.outputs[0]] = (1, 1, op.attrs["oc"])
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

    # Pass 4: Static Tensor-Liveness Slot Allocator (zero steady-state heap allocs!)
    final_out_t = resolve(out_name) if head_kind != HEAD_YOLO_DETECT else ""
    last_use: dict[str, int] = {in_name: 0}
    for i, op in enumerate(final_ir):
        for inp in op.inputs:
            last_use[inp] = max(last_use.get(inp, 0), i)
        if op.res_input is not None:
            last_use[op.res_input] = max(last_use.get(op.res_input, 0), i)
    if final_out_t:
        last_use[final_out_t] = len(final_ir)

    tensor_slot: dict[str, int] = {in_name: 0}
    slot_elems: list[int] = [in_h * in_w * eff_in_c + 16]
    free_slots: set[int] = set()
    active_tensors: dict[int, str] = {0: in_name}

    for i, op in enumerate(final_ir):
        op_in_slots = {tensor_slot[inp] for inp in op.inputs}
        if op.res_input is not None:
            op_in_slots.add(tensor_slot[op.res_input])

        # Allocate output slot (distinct from inputs so no aliasing bugs; except Act in-place if last_use)
        for out_t in op.outputs:
            oh, ow, oc = shapes[out_t]
            oc_pad = ((oc + 7) // 8) * 8
            need = oh * ow * max(oc, oc_pad) + 16
            if op.kind == "Act" and last_use.get(op.inputs[0], -1) == i:
                s = tensor_slot[op.inputs[0]]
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
        in_set = set(op.inputs)
        if op.res_input is not None:
            in_set.add(op.res_input)
        for inp in in_set:
            if last_use.get(inp, -1) == i:
                s = tensor_slot[inp]
                if active_tensors.get(s) == inp:
                    del active_tensors[s]
                    free_slots.add(s)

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
            oc_pad = ((oc + 7) // 8) * 8
            w_vals = op.weight
            b_vals = op.bias
            assert w_vals is not None and b_vals is not None
            w_off = len(all_f32)
            all_f32.extend(pack_conv_nhwc_24(w_vals, oc, ic, 1, 1))
            b_off = len(all_f32)
            all_f32.extend(list(b_vals) + [0.0] * (oc_pad - oc))
            op_counts["Gemm"] = op_counts.get("Gemm", 0) + 1
            encoded_ops.append((
                OP_GEMM, op.act, 0, tensor_slot[op.inputs[0]], 0, 0, 0, tensor_slot[op.outputs[0]],
                1, 1, ic, 1, 1, oc, oc_pad, 1, 1, 0, w_off, b_off, 0, 0,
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
        f"res_fused={stats['res_fused']} gray8_stem={stats['gray8_stem']}\n"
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
