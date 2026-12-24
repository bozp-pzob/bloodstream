#!/usr/bin/env python3
"""Offline AOT weight compiler for stock YOLOv8n ONNX -> Veins pure-Blood binary (.veinsy).

Compiles all 63 Conv layers of a stock yolov8n.onnx checkpoint (unmodified weights,
zero retraining) into a single resolution-independent file that runs in pure Blood
at ANY stride-32 input size (320, 640, 1056, 1088...):
  - VNY80001 (--dtype fp32): FP32 packed weights + biases (~18.2 MB).
  - VNY80002 (--dtype w8):   Symmetric per-channel (and per-Winograd-point) INT8
    weights + FP32 scales + FP32 biases (~4.6 MB, 4x smaller, L3-resident).
  - VNY80003 (--dtype f16):  IEEE-754 FP16 weights + FP32 biases (~9.1 MB,
    hardware F16C `vcvtph2ps`, lossless).
  - VNY80004 (--dtype turbo): High-speed FP32 format combining:
      * 4x24 register-blocked packing `[OC/24, K, 24]` (+ 16/8 tail) on all
        24 1x1 Convs and all 26 backbone/neck/detect-class 3x3 s=1 Convs.
      * Balanced Cook-Toom Winograd F(4x4, 3x3) (36 planes, 4.0x MAC cut) on
        all 26 backbone/neck/detect-class 3x3 s=1 Convs.
      * Raw spatial `[OC/16, 9*IC, 16]` on all 6 Detect-box `cv2.{0,1}` Convs
        (layers 45, 46, 51, 52, 57, 58) for 100% bit-exact sparse evaluation
        and on all 6 stride-2 3x3 Convs for zero-im2col direct conv.

Offline transforms applied to every format:
  - Layer 0 (model.0, 3->16 3x3 s=2): exact algebraic Gray8 collapse (sum over RGB
    channels -> [16/16, 9, 16] since R=G=B=gray in [0, 1], 3x fewer stem MACs).
  - Stride-1 3x3 p=1 Convs: offline Winograd F(2x2, 3x3) (VNY80001/2/3) or
    balanced F(4x4, 3x3) (VNY80004).
  - All 6 stride-2 3x3 p=1 Convs: packed as [OC/16, 9*IC, 16] (NHWC K-order).
  - All 24 1x1 Convs: packed as [OC/16, IC, 16] (VNY80001/2/3) or
    [OC/24, IC, 24] (+ tail) (VNY80004).
"""
import argparse
import struct
from pathlib import Path

MAGIC_FP32 = b"VNY80001"
MAGIC_W8 = b"VNY80002"
MAGIC_F16 = b"VNY80003"
MAGIC_TURBO = b"VNY80004"

# Detect head box branch 3x3 layers evaluated sparsely on surviving anchors.
SPARSE_BOX_LAYERS = {45, 46, 51, 52, 57, 58}

G_MAT_F4 = (
    ( 0.25,       0.0,       0.0      ),
    (-1.0 / 6.0, -1.0 / 6.0, -1.0 / 6.0),
    (-1.0 / 6.0,  1.0 / 6.0, -1.0 / 6.0),
    ( 1.0 / 6.0,  1.0 / 3.0,  2.0 / 3.0),
    ( 1.0 / 6.0, -1.0 / 3.0,  2.0 / 3.0),
    ( 0.0,        0.0,        1.0      ),
)

# Exact 63 Conv layers of stock YOLOv8n in logical execution order:
# (name_prefix, oc, ic, k, stride)
LAYERS = [
    # Backbone
    ("model.0.conv", 16, 3, 3, 2),             # 0: stem (collapsed Gray8 1->16)
    ("model.1.conv", 32, 16, 3, 2),            # 1: P2 downsample
    ("model.2.cv1.conv", 32, 32, 1, 1),        # 2: C2f-0 cv1
    ("model.2.m.0.cv1.conv", 16, 16, 3, 1),    # 3: C2f-0 b0 cv1
    ("model.2.m.0.cv2.conv", 16, 16, 3, 1),    # 4: C2f-0 b0 cv2
    ("model.2.cv2.conv", 32, 48, 1, 1),        # 5: C2f-0 cv2
    ("model.3.conv", 64, 32, 3, 2),            # 6: P3 downsample
    ("model.4.cv1.conv", 64, 64, 1, 1),        # 7: C2f-1 cv1
    ("model.4.m.0.cv1.conv", 32, 32, 3, 1),    # 8
    ("model.4.m.0.cv2.conv", 32, 32, 3, 1),    # 9
    ("model.4.m.1.cv1.conv", 32, 32, 3, 1),    # 10
    ("model.4.m.1.cv2.conv", 32, 32, 3, 1),    # 11
    ("model.4.cv2.conv", 64, 128, 1, 1),       # 12: P3 skip out
    ("model.5.conv", 128, 64, 3, 2),           # 13: P4 downsample
    ("model.6.cv1.conv", 128, 128, 1, 1),      # 14: C2f-2 cv1
    ("model.6.m.0.cv1.conv", 64, 64, 3, 1),    # 15
    ("model.6.m.0.cv2.conv", 64, 64, 3, 1),    # 16
    ("model.6.m.1.cv1.conv", 64, 64, 3, 1),    # 17
    ("model.6.m.1.cv2.conv", 64, 64, 3, 1),    # 18
    ("model.6.cv2.conv", 128, 256, 1, 1),      # 19: P4 skip out
    ("model.7.conv", 256, 128, 3, 2),          # 20: P5 downsample
    ("model.8.cv1.conv", 256, 256, 1, 1),      # 21: C2f-3 cv1
    ("model.8.m.0.cv1.conv", 128, 128, 3, 1),  # 22
    ("model.8.m.0.cv2.conv", 128, 128, 3, 1),  # 23
    ("model.8.cv2.conv", 256, 384, 1, 1),      # 24
    ("model.9.cv1.conv", 128, 256, 1, 1),      # 25: SPPF cv1
    ("model.9.cv2.conv", 256, 512, 1, 1),      # 26: SPPF cv2 (P5 skip)
    # Neck top-down
    ("model.12.cv1.conv", 128, 384, 1, 1),     # 27: C2f-4 (no shortcut)
    ("model.12.m.0.cv1.conv", 64, 64, 3, 1),   # 28
    ("model.12.m.0.cv2.conv", 64, 64, 3, 1),   # 29
    ("model.12.cv2.conv", 128, 192, 1, 1),     # 30: N4 out
    ("model.15.cv1.conv", 64, 192, 1, 1),      # 31: C2f-5 (no shortcut)
    ("model.15.m.0.cv1.conv", 32, 32, 3, 1),   # 32
    ("model.15.m.0.cv2.conv", 32, 32, 3, 1),   # 33
    ("model.15.cv2.conv", 64, 96, 1, 1),       # 34: Head P3 input
    # Neck bottom-up
    ("model.16.conv", 64, 64, 3, 2),           # 35: P3->P4 down
    ("model.18.cv1.conv", 128, 192, 1, 1),     # 36: C2f-6 (no shortcut)
    ("model.18.m.0.cv1.conv", 64, 64, 3, 1),   # 37
    ("model.18.m.0.cv2.conv", 64, 64, 3, 1),   # 38
    ("model.18.cv2.conv", 128, 192, 1, 1),     # 39: Head P4 input
    ("model.19.conv", 128, 128, 3, 2),         # 40: P4->P5 down
    ("model.21.cv1.conv", 256, 384, 1, 1),     # 41: C2f-7 (no shortcut)
    ("model.21.m.0.cv1.conv", 128, 128, 3, 1), # 42
    ("model.21.m.0.cv2.conv", 128, 128, 3, 1), # 43
    ("model.21.cv2.conv", 256, 384, 1, 1),     # 44: Head P5 input
    # Detect head scale 0 (P3, stride 8)
    ("model.22.cv2.0.0.conv", 64, 64, 3, 1),   # 45
    ("model.22.cv2.0.1.conv", 64, 64, 3, 1),   # 46
    ("model.22.cv2.0.2", 64, 64, 1, 1),        # 47 (linear)
    ("model.22.cv3.0.0.conv", 80, 64, 3, 1),   # 48
    ("model.22.cv3.0.1.conv", 80, 80, 3, 1),   # 49
    ("model.22.cv3.0.2", 80, 80, 1, 1),        # 50 (linear)
    # Detect head scale 1 (P4, stride 16)
    ("model.22.cv2.1.0.conv", 64, 128, 3, 1),  # 51
    ("model.22.cv2.1.1.conv", 64, 64, 3, 1),   # 52
    ("model.22.cv2.1.2", 64, 64, 1, 1),        # 53 (linear)
    ("model.22.cv3.1.0.conv", 80, 128, 3, 1),  # 54
    ("model.22.cv3.1.1.conv", 80, 80, 3, 1),   # 55
    ("model.22.cv3.1.2", 80, 80, 1, 1),        # 56 (linear)
    # Detect head scale 2 (P5, stride 32)
    ("model.22.cv2.2.0.conv", 64, 256, 3, 1),  # 57
    ("model.22.cv2.2.1.conv", 64, 64, 3, 1),   # 58
    ("model.22.cv2.2.2", 64, 64, 1, 1),        # 59 (linear)
    ("model.22.cv3.2.0.conv", 80, 256, 3, 1),  # 60
    ("model.22.cv3.2.1.conv", 80, 80, 3, 1),   # 61
    ("model.22.cv3.2.2", 80, 80, 1, 1),        # 62 (linear)
]

G_MAT = (
    (1.0,  0.0,  0.0),
    (0.5,  0.5,  0.5),
    (0.5, -0.5,  0.5),
    (0.0,  0.0,  1.0),
)


def read_varint(buf: bytes, i: int) -> tuple[int, int]:
    val, shift = 0, 0
    while True:
        b = buf[i]
        i += 1
        val |= (b & 0x7F) << shift
        if not (b & 0x80):
            return val, i
        shift += 7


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
            raise ValueError(f"unsupported wire type {wt}")
        yield fn, wt, v


def load_initializers(path: Path) -> dict[str, tuple[list[int], list[float]]]:
    data = path.read_bytes()
    graph = next(v for fn, wt, v in iter_fields(data) if fn == 7 and wt == 2)
    tensors: dict[str, tuple[list[int], list[float]]] = {}
    for fn, wt, v in iter_fields(graph):
        if fn != 5 or wt != 2:
            continue
        name, dims, dt, raw, floats = "", [], 0, b"", []
        for f2, w2, v2 in iter_fields(v):
            if f2 == 1:
                if w2 == 0:
                    dims.append(v2)
                elif w2 == 2:
                    j = 0
                    while j < len(v2):
                        d, j = read_varint(v2, j)
                        dims.append(d)
            elif f2 == 2:
                dt = v2
            elif f2 == 4:
                if w2 == 5:
                    floats.append(struct.unpack("<f", v2)[0])
                elif w2 == 2:
                    floats.extend(struct.unpack(f"<{len(v2) // 4}f", v2))
            elif f2 == 8:
                name = v2.decode()
            elif f2 == 9:
                raw = v2
        if dt == 1:
            if raw:
                floats = list(struct.unpack(f"<{len(raw) // 4}f", raw))
            tensors[name] = (dims, floats)
    return tensors


def pack_conv0_gray8(w: list[float]) -> list[float]:
    """Collapse [16, 3, 3, 3] RGB stem -> [16/16, 9, 16] Gray8 (R=G=B in [0,1])."""
    out = [0.0] * (16 * 9)
    for o in range(16):
        for ky in range(3):
            for kx in range(3):
                k = ky * 3 + kx
                s = sum(w[((o * 3 + c) * 3 + ky) * 3 + kx] for c in range(3))
                out[k * 16 + o] = s
    return out


def pack_conv_nhwc(w: list[float], oc: int, ic: int, k: int) -> list[float]:
    """Pack OIHW [oc, ic, k, k] -> [oc/16, k*k*ic, 16] in NHWC K-order."""
    assert oc % 16 == 0
    k_dim = k * k * ic
    out = [0.0] * (oc * k_dim)
    for nb in range(oc // 16):
        block_base = nb * k_dim * 16
        for ky in range(k):
            for kx in range(k):
                for c in range(ic):
                    ki = (ky * k + kx) * ic + c
                    dst = block_base + ki * 16
                    for lane in range(16):
                        o = nb * 16 + lane
                        out[dst + lane] = w[((o * ic + c) * k + ky) * k + kx]
    return out


def pack_conv3x3_winograd(w: list[float], oc: int, ic: int) -> list[float]:
    """Transform [oc, ic, 3, 3] via U = G * g * G^T and pack as [16, oc/16, ic, 16]."""
    assert oc % 16 == 0
    blocks = oc // 16
    point_stride = blocks * ic * 16
    out = [0.0] * (16 * point_stride)
    for o in range(oc):
        nb = o // 16
        lane = o % 16
        for c in range(ic):
            base = (o * ic + c) * 9
            g = [[w[base + r * 3 + col] for col in range(3)] for r in range(3)]
            tmp = [
                [sum(G_MAT[i][k] * g[k][j] for k in range(3)) for j in range(3)]
                for i in range(4)
            ]
            for i in range(4):
                for j in range(4):
                    u_ij = sum(tmp[i][k] * G_MAT[j][k] for k in range(3))
                    p = i * 4 + j
                    out[p * point_stride + (nb * ic + c) * 16 + lane] = u_ij
    return out


def pack_conv_nhwc_24(w: list[float], oc: int, ic: int, k: int) -> list[float]:
    """Pack OIHW [oc, ic, k, k] -> [oc/24, k*k*ic, 24] + tail [k*k*ic, oc%24] in NHWC K-order."""
    assert oc % 8 == 0
    k_dim = k * k * ic
    blocks24 = oc // 24
    rem = oc - blocks24 * 24
    out = [0.0] * (oc * k_dim)
    for nb in range(blocks24):
        block_base = nb * k_dim * 24
        for ky in range(k):
            for kx in range(k):
                for c in range(ic):
                    ki = (ky * k + kx) * ic + c
                    dst = block_base + ki * 24
                    for lane in range(24):
                        o = nb * 24 + lane
                        out[dst + lane] = w[((o * ic + c) * k + ky) * k + kx]
    if rem > 0:
        tail_base = blocks24 * k_dim * 24
        oc_t = blocks24 * 24
        for ky in range(k):
            for kx in range(k):
                for c in range(ic):
                    ki = (ky * k + kx) * ic + c
                    dst = tail_base + ki * rem
                    for lane in range(rem):
                        o = oc_t + lane
                        out[dst + lane] = w[((o * ic + c) * k + ky) * k + kx]
    return out


def pack_conv3x3_winograd4_24(w: list[float], oc: int, ic: int) -> list[float]:
    """Transform [oc, ic, 3, 3] via balanced F(4x4, 3x3) U = G*g*G^T, packed [36, oc/24, ic, 24] (+tail)."""
    assert oc % 8 == 0
    blocks24 = oc // 24
    rem = oc - blocks24 * 24
    oc_t = blocks24 * 24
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
            g = [[w[base + r * 3 + col] for col in range(3)] for r in range(3)]
            tmp = [
                [sum(G_MAT_F4[i][k] * g[k][j] for k in range(3)) for j in range(3)]
                for i in range(6)
            ]
            for i in range(6):
                for j in range(6):
                    u_ij = sum(tmp[i][k] * G_MAT_F4[j][k] for k in range(3))
                    p = i * 6 + j
                    out[p * point_stride + base_in_plane + c * stride_c + lane] = u_ij
    return out


def quantize_packed_w8(packed: list[float], oc: int, k_dim: int, points: int) -> tuple[list[int], list[float]]:
    """Quantize packed [points, oc/16, k_dim, 16] floats to symmetric per-(p, oc) i8 + f32 scales."""
    assert oc % 16 == 0
    blocks = oc // 16
    point_stride = blocks * k_dim * 16
    assert len(packed) == points * point_stride
    q_out = [0] * len(packed)
    scales = [0.0] * (points * oc)
    for p in range(points):
        p_base = p * point_stride
        for nb in range(blocks):
            blk_base = p_base + nb * k_dim * 16
            for lane in range(16):
                o = nb * 16 + lane
                amax = 0.0
                for ki in range(k_dim):
                    v = abs(packed[blk_base + ki * 16 + lane])
                    if v > amax:
                        amax = v
                scale = amax / 127.0 if amax > 1e-12 else 1.0
                inv_scale = 1.0 / scale
                scales[p * oc + o] = scale
                for ki in range(k_dim):
                    v = packed[blk_base + ki * 16 + lane] * inv_scale
                    qi = int(round(v))
                    if qi > 127:
                        qi = 127
                    elif qi < -127:
                        qi = -127
                    q_out[blk_base + ki * 16 + lane] = qi
    return q_out, scales


def main() -> None:
    ap = argparse.ArgumentParser(description="Compile stock YOLOv8n ONNX into pure-Blood .veinsy")
    ap.add_argument("src", nargs="?", default=".deps/models/yolov8n.onnx")
    ap.add_argument("dst", nargs="?", default=".deps/models/yolov8n.veinsy")
    ap.add_argument("--dtype", choices=["fp32", "w8", "f16", "turbo"], default="fp32")
    args = ap.parse_args()

    src = Path(args.src)
    dst = Path(args.dst)
    tensors = load_initializers(src)

    if args.dtype == "turbo":
        all_floats: list[float] = []
        w_offsets: list[int] = []
        b_offsets: list[int] = []
        for idx, (pfx, oc, ic, k, stride) in enumerate(LAYERS):
            w_dims, w_vals = tensors[f"{pfx}.weight"]
            b_dims, b_vals = tensors[f"{pfx}.bias"]
            assert w_dims == [oc, ic, k, k], f"{pfx}.weight: expected {[oc, ic, k, k]}, got {w_dims}"
            assert b_dims == [oc], f"{pfx}.bias: expected {[oc]}, got {b_dims}"
            w_offsets.append(len(all_floats))
            if idx == 0:
                all_floats.extend(pack_conv0_gray8(w_vals))
            elif idx in SPARSE_BOX_LAYERS:
                all_floats.extend(pack_conv_nhwc(w_vals, oc, ic, 3))
            elif k == 3 and stride == 1:
                all_floats.extend(pack_conv3x3_winograd4_24(w_vals, oc, ic))
            elif k == 3 and stride == 2:
                all_floats.extend(pack_conv_nhwc(w_vals, oc, ic, 3))
            else:
                all_floats.extend(pack_conv_nhwc_24(w_vals, oc, ic, 1))
            b_offsets.append(len(all_floats))
            all_floats.extend(b_vals)

        header = bytearray(MAGIC_TURBO)
        header += struct.pack("<II", len(LAYERS), len(all_floats))
        for wo, bo in zip(w_offsets, b_offsets):
            header += struct.pack("<II", wo, bo)
        payload = struct.pack(f"<{len(all_floats)}f", *all_floats)
        dst.write_bytes(bytes(header) + payload)
        print(f"packed {len(LAYERS)} YOLOv8n layers [turbo] (Gray8-stem + Winograd F(4x4,3x3) 4x24 + direct s=2 + sparse cv2), "
              f"{len(all_floats)} floats -> {dst} ({len(header) + len(payload):,} bytes)")
        return

    if args.dtype == "fp32":
        all_floats: list[float] = []
        w_offsets: list[int] = []
        b_offsets: list[int] = []
        for idx, (pfx, oc, ic, k, stride) in enumerate(LAYERS):
            w_dims, w_vals = tensors[f"{pfx}.weight"]
            b_dims, b_vals = tensors[f"{pfx}.bias"]
            assert w_dims == [oc, ic, k, k], f"{pfx}.weight: expected {[oc, ic, k, k]}, got {w_dims}"
            assert b_dims == [oc], f"{pfx}.bias: expected {[oc]}, got {b_dims}"
            w_offsets.append(len(all_floats))
            if idx == 0:
                all_floats.extend(pack_conv0_gray8(w_vals))
            elif k == 3 and stride == 1:
                all_floats.extend(pack_conv3x3_winograd(w_vals, oc, ic))
            else:
                all_floats.extend(pack_conv_nhwc(w_vals, oc, ic, k))
            b_offsets.append(len(all_floats))
            all_floats.extend(b_vals)

        header = bytearray(MAGIC_FP32)
        header += struct.pack("<II", len(LAYERS), len(all_floats))
        for wo, bo in zip(w_offsets, b_offsets):
            header += struct.pack("<II", wo, bo)
        payload = struct.pack(f"<{len(all_floats)}f", *all_floats)
        dst.write_bytes(bytes(header) + payload)
        print(f"packed {len(LAYERS)} YOLOv8n layers [fp32] (Gray8-stem + Winograd F(2x2,3x3)), "
              f"{len(all_floats)} floats -> {dst} ({len(header) + len(payload):,} bytes)")
        return

    if args.dtype == "f16":
        all_w: list[float] = []
        all_b: list[float] = []
        w_offsets = []
        b_offsets = []
        for idx, (pfx, oc, ic, k, stride) in enumerate(LAYERS):
            w_dims, w_vals = tensors[f"{pfx}.weight"]
            b_dims, b_vals = tensors[f"{pfx}.bias"]
            assert w_dims == [oc, ic, k, k]
            assert b_dims == [oc]
            w_offsets.append(len(all_w))
            if idx == 0:
                all_w.extend(pack_conv0_gray8(w_vals))
            elif k == 3 and stride == 1:
                all_w.extend(pack_conv3x3_winograd(w_vals, oc, ic))
            else:
                all_w.extend(pack_conv_nhwc(w_vals, oc, ic, k))
            b_offsets.append(len(all_b))
            all_b.extend(b_vals)

        header = bytearray(MAGIC_F16)
        header += struct.pack("<III", len(LAYERS), len(all_w), len(all_b))
        for wo, bo in zip(w_offsets, b_offsets):
            header += struct.pack("<II", wo, bo)
        w_bytes = struct.pack(f"<{len(all_w)}e", *all_w)
        b_bytes = struct.pack(f"<{len(all_b)}f", *all_b)
        dst.write_bytes(bytes(header) + w_bytes + b_bytes)
        print(f"packed {len(LAYERS)} YOLOv8n layers [f16] (Gray8-stem + Winograd F(2x2,3x3)), "
              f"{len(all_w)} f16 weights + {len(all_b)} f32 biases -> {dst} "
              f"({len(header) + len(w_bytes) + len(b_bytes):,} bytes)")
        return

    # args.dtype == "w8"
    all_q: list[int] = []
    all_s: list[float] = []
    all_b = []
    w_offsets = []
    s_offsets: list[int] = []
    b_offsets = []
    for idx, (pfx, oc, ic, k, stride) in enumerate(LAYERS):
        w_dims, w_vals = tensors[f"{pfx}.weight"]
        b_dims, b_vals = tensors[f"{pfx}.bias"]
        assert w_dims == [oc, ic, k, k]
        assert b_dims == [oc]
        if idx == 0:
            packed = pack_conv0_gray8(w_vals)
            q, s = quantize_packed_w8(packed, oc, 9, 1)
        elif k == 3 and stride == 1:
            packed = pack_conv3x3_winograd(w_vals, oc, ic)
            q, s = quantize_packed_w8(packed, oc, ic, 16)
        else:
            packed = pack_conv_nhwc(w_vals, oc, ic, k)
            q, s = quantize_packed_w8(packed, oc, k * k * ic, 1)
        w_offsets.append(len(all_q))
        s_offsets.append(len(all_s))
        b_offsets.append(len(all_b))
        all_q.extend(q)
        all_s.extend(s)
        all_b.extend(b_vals)

    header = bytearray(MAGIC_W8)
    header += struct.pack("<IIII", len(LAYERS), len(all_q), len(all_s), len(all_b))
    for wo, so, bo in zip(w_offsets, s_offsets, b_offsets):
        header += struct.pack("<III", wo, so, bo)
    q_bytes = struct.pack(f"<{len(all_q)}b", *all_q)
    s_bytes = struct.pack(f"<{len(all_s)}f", *all_s)
    b_bytes = struct.pack(f"<{len(all_b)}f", *all_b)
    dst.write_bytes(bytes(header) + q_bytes + s_bytes + b_bytes)
    print(f"packed {len(LAYERS)} YOLOv8n layers [w8] (Gray8-stem + Winograd F(2x2,3x3)), "
          f"{len(all_q)} i8 weights + {len(all_s)} f32 scales + {len(all_b)} f32 biases -> {dst} "
          f"({len(header) + len(q_bytes) + len(s_bytes) + len(b_bytes):,} bytes)")


if __name__ == "__main__":
    main()
