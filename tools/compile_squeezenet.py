#!/usr/bin/env python3
"""Offline AOT weight compiler for SqueezeNet 1.1 ONNX -> Bloodstream Winograd+AVX2 binary (.bsw).

Format VNSQ0002 applies two algebraically exact compile-time transformations:
  1. Conv0 Gray8 Stem Collapse: folds ImageNet RGB mean/std normalization into a
     single-channel 3x3 kernel [64/16, 9, 16] + adjusted bias (3x fewer stem MACs
     and 3x smaller input tensor, exact match for Gray8 video pipelines).
  2. Winograd F(2x2, 3x3) Filter Transform: pre-transforms all 8 Fire expand3x3
     filters G * g * G^T into [16, OC/16, IC, 16] (2.25x fewer MACs on 56.5% of
     the network with zero runtime filter-transform overhead).
  3. All 1x1 convolutions (including Conv25 padded 1000 -> 1008) are packed into
     [OC_pad/16, IC, 16] for contiguous 64-byte AVX2 6x16 f32x8.fma streaming.
"""
import argparse
import struct
from pathlib import Path

MAGIC = b"VNSQ0002"

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# Exact SqueezeNet 1.1 Conv layer sequence: (idx, OC, IC, KH, KW)
LAYERS = [
    (0, 64, 3, 3, 3),      # conv0: stem 3x3 s=2 (collapsed to 1-channel Gray8)
    (1, 16, 64, 1, 1),     # fire0 squeeze
    (2, 64, 16, 1, 1),     # fire0 expand1x1
    (3, 64, 16, 3, 3),     # fire0 expand3x3 (Winograd F(2x2, 3x3))
    (4, 16, 128, 1, 1),    # fire1 squeeze
    (5, 64, 16, 1, 1),     # fire1 expand1x1
    (6, 64, 16, 3, 3),     # fire1 expand3x3 (Winograd)
    (7, 32, 128, 1, 1),    # fire2 squeeze
    (8, 128, 32, 1, 1),    # fire2 expand1x1
    (9, 128, 32, 3, 3),    # fire2 expand3x3 (Winograd)
    (10, 32, 256, 1, 1),   # fire3 squeeze
    (11, 128, 32, 1, 1),   # fire3 expand1x1
    (12, 128, 32, 3, 3),   # fire3 expand3x3 (Winograd)
    (13, 48, 256, 1, 1),   # fire4 squeeze
    (14, 192, 48, 1, 1),   # fire4 expand1x1
    (15, 192, 48, 3, 3),   # fire4 expand3x3 (Winograd)
    (16, 48, 384, 1, 1),   # fire5 squeeze
    (17, 192, 48, 1, 1),   # fire5 expand1x1
    (18, 192, 48, 3, 3),   # fire5 expand3x3 (Winograd)
    (19, 64, 384, 1, 1),   # fire6 squeeze
    (20, 256, 64, 1, 1),   # fire6 expand1x1
    (21, 256, 64, 3, 3),   # fire6 expand3x3 (Winograd)
    (22, 64, 512, 1, 1),   # fire7 squeeze
    (23, 256, 64, 1, 1),   # fire7 expand1x1
    (24, 256, 64, 3, 3),   # fire7 expand3x3 (Winograd)
    (25, 1000, 512, 1, 1), # conv25 classifier (padded to 1008 = 63*16)
]

G_MAT = (
    (1.0,  0.0,  0.0),
    (0.5,  0.5,  0.5),
    (0.5, -0.5,  0.5),
    (0.0,  0.0,  1.0),
)


def read_varint(buf: bytes, i: int) -> tuple[int, int]:
    val = 0
    shift = 0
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
            raise ValueError(f"unsupported protobuf wire type {wt}")
        yield fn, wt, v


def load_onnx_initializers(path: Path) -> dict[str, tuple[list[int], list[float]]]:
    data = path.read_bytes()
    graph = next(v for fn, wt, v in iter_fields(data) if fn == 7 and wt == 2)
    tensors: dict[str, tuple[list[int], list[float]]] = {}
    for fn, wt, v in iter_fields(graph):
        if fn != 5 or wt != 2:
            continue
        name = ""
        dims: list[int] = []
        raw = b""
        floats: list[float] = []
        dt = 0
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
        if dt == 1:  # FLOAT
            if raw:
                floats = list(struct.unpack(f"<{len(raw) // 4}f", raw))
            tensors[name] = (dims, floats)
    return tensors


def pack_conv0_gray8(w: list[float], b: list[float]) -> tuple[list[float], list[float]]:
    """Collapse 3-channel ImageNet-normalized Conv0 [64, 3, 3, 3] -> Gray8 [64/16, 9, 16] + bias."""
    oc = 64
    out_w = [0.0] * (oc * 9)
    out_b = list(b)
    for o in range(oc):
        bias_shift = 0.0
        for ky in range(3):
            for kx in range(3):
                k = ky * 3 + kx
                w_sum = 0.0
                for c in range(3):
                    val = w[((o * 3 + c) * 3 + ky) * 3 + kx]
                    w_sum += val / IMAGENET_STD[c]
                    bias_shift += val * (IMAGENET_MEAN[c] / IMAGENET_STD[c])
                nb = o // 16
                lane = o % 16
                out_w[(nb * 9 + k) * 16 + lane] = w_sum
        out_b[o] -= bias_shift
    return out_w, out_b


def pack_conv1x1(w: list[float], oc: int, ic: int) -> list[float]:
    """Pack [oc, ic, 1, 1] -> [oc_pad/16, ic, 16]."""
    oc_pad = ((oc + 15) // 16) * 16
    out = [0.0] * (oc_pad * ic)
    for nb in range(oc_pad // 16):
        block_base = nb * ic * 16
        for c in range(ic):
            dst = block_base + c * 16
            for lane in range(16):
                o = nb * 16 + lane
                if o < oc:
                    out[dst + lane] = w[o * ic + c]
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
            # tmp = G * g (4x3)
            tmp = [
                [sum(G_MAT[i][k] * g[k][j] for k in range(3)) for j in range(3)]
                for i in range(4)
            ]
            # u = tmp * G^T (4x4)
            for i in range(4):
                for j in range(4):
                    u_ij = sum(tmp[i][k] * G_MAT[j][k] for k in range(3))
                    p = i * 4 + j
                    dst = p * point_stride + (nb * ic + c) * 16 + lane
                    out[dst] = u_ij
    return out


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Compile SqueezeNet 1.1 ONNX into pure-Blood Winograd+AVX2 binary (.bsw)"
    )
    ap.add_argument("src", nargs="?", default=".deps/models/squeezenet1.1-7.onnx", help="Input SqueezeNet 1.1 .onnx path")
    ap.add_argument("dst", nargs="?", default=".deps/models/squeezenet1.1.bsw", help="Output .bsw path")
    args = ap.parse_args()
    src = Path(args.src)
    dst = Path(args.dst)
    tensors = load_onnx_initializers(src)

    all_floats: list[float] = []
    w_offsets: list[int] = []
    b_offsets: list[int] = []

    for idx, oc, ic, kh, kw in LAYERS:
        wn = f"squeezenet0_conv{idx}_weight"
        bn = f"squeezenet0_conv{idx}_bias"
        w_dims, w_vals = tensors[wn]
        b_dims, b_vals = tensors[bn]
        assert w_dims == [oc, ic, kh, kw], f"{wn}: expected {[oc, ic, kh, kw]}, got {w_dims}"
        assert b_dims == [oc], f"{bn}: expected {[oc]}, got {b_dims}"
        oc_pad = ((oc + 15) // 16) * 16

        w_offsets.append(len(all_floats))
        if idx == 0:
            pw, pb = pack_conv0_gray8(w_vals, b_vals)
            all_floats.extend(pw)
            b_offsets.append(len(all_floats))
            all_floats.extend(pb)
        elif kh == 3 and kw == 3:
            all_floats.extend(pack_conv3x3_winograd(w_vals, oc, ic))
            b_offsets.append(len(all_floats))
            all_floats.extend(b_vals)
        else:
            all_floats.extend(pack_conv1x1(w_vals, oc, ic))
            b_offsets.append(len(all_floats))
            all_floats.extend(b_vals)
            if oc_pad > oc:
                all_floats.extend([0.0] * (oc_pad - oc))

    header = bytearray(MAGIC)
    header += struct.pack("<II", len(LAYERS), len(all_floats))
    for wo, bo in zip(w_offsets, b_offsets):
        header += struct.pack("<II", wo, bo)
    payload = struct.pack(f"<{len(all_floats)}f", *all_floats)
    dst.write_bytes(bytes(header) + payload)
    print(f"packed {len(LAYERS)} layers (Gray8-stem + Winograd F(2x2,3x3)), "
          f"{len(all_floats)} floats -> {dst} ({len(header) + len(payload):,} bytes)")


if __name__ == "__main__":
    main()
