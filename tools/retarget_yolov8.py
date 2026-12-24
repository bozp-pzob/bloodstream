#!/usr/bin/env python3
"""Zero-dependency ONNX wire-format retargeter + dynamic INT8 quantizer for stock YOLOv8n.

Retargets a stock yolov8n.onnx checkpoint (unmodified weights, zero retraining)
to any stride-32 square resolution (e.g. 1088x1088, 1056x1056, 640x640, 320x320)
by updating the 5 resolution-dependent head constants and input/output shapes.

With --int8, also applies post-training dynamic INT8 quantization (per-channel
symmetric int8 weights + DynamicQuantizeLinear + ConvInteger, standard ONNX
opset 11+) for 4x smaller weights and native AVX2/AVX-512 VNNI CPU execution.
"""
import argparse
import math
import struct
from pathlib import Path


def enc_varint(v: int) -> bytes:
    if v < 0:
        v &= (1 << 64) - 1
    out = bytearray()
    while True:
        b = v & 0x7F
        v >>= 7
        if v:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def enc_field(fn: int, wt: int, val) -> bytes:
    tag = enc_varint((fn << 3) | wt)
    if wt == 0:
        return tag + enc_varint(val)
    if wt == 2:
        return tag + enc_varint(len(val)) + val
    return tag + val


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


def parse_fields(buf: bytes) -> list[tuple[int, int, object]]:
    out = []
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
        out.append((fn, wt, v))
    return out


def encode_fields(fields: list[tuple[int, int, object]]) -> bytes:
    return b"".join(enc_field(fn, wt, v) for fn, wt, v in fields)


def make_tensor(name: str, dims: list[int], data_type: int, raw: bytes) -> bytes:
    fields: list[tuple[int, int, object]] = []
    for d in dims:
        fields.append((1, 0, d))
    fields.append((2, 0, data_type))
    fields.append((8, 2, name.encode()))
    fields.append((9, 2, raw))
    return encode_fields(fields)


def make_node(op: str, inputs: list[str], outputs: list[str], attrs: list[bytes] = (), name: str = "") -> bytes:
    fields: list[tuple[int, int, object]] = []
    for x in inputs:
        fields.append((1, 2, x.encode()))
    for y in outputs:
        fields.append((2, 2, y.encode()))
    if name:
        fields.append((3, 2, name.encode()))
    fields.append((4, 2, op.encode()))
    for a in attrs:
        fields.append((5, 2, a))
    return encode_fields(fields)


def make_attr_int(name: str, val: int) -> bytes:
    # AttributeProto: name=1, i=3, type=20 (INT=2)
    return encode_fields([(1, 2, name.encode()), (3, 0, val), (20, 0, 2)])


def patch_value_info_dims(vi_bytes: bytes, new_dims: list[int]) -> bytes:
    out_vi = []
    for fn, wt, v in parse_fields(vi_bytes):
        if fn == 2 and wt == 2:  # TypeProto
            out_tp = []
            for f2, w2, v2 in parse_fields(v):
                if f2 == 1 and w2 == 2:  # Tensor
                    out_t = []
                    for f3, w3, v3 in parse_fields(v2):
                        if f3 == 2 and w3 == 2:  # TensorShapeProto
                            dim_fields = [(1, 2, encode_fields([(1, 0, d)])) for d in new_dims]
                            out_t.append((2, 2, encode_fields(dim_fields)))
                        else:
                            out_t.append((f3, w3, v3))
                    out_tp.append((1, 2, encode_fields(out_t)))
                else:
                    out_tp.append((f2, w2, v2))
            out_vi.append((2, 2, encode_fields(out_tp)))
        else:
            out_vi.append((fn, wt, v))
    return encode_fields(out_vi)


def parse_tensor_info(t_bytes: bytes) -> tuple[str, list[int], int, bytes]:
    name = ""
    dims: list[int] = []
    dt = 0
    raw = b""
    floats: list[float] = []
    for fn, wt, v in parse_fields(t_bytes):
        if fn == 1:
            if wt == 0:
                dims.append(v)
            elif wt == 2:
                j = 0
                while j < len(v):
                    d, j = read_varint(v, j)
                    dims.append(d)
        elif fn == 2:
            dt = v
        elif fn == 4:
            if wt == 5:
                floats.append(struct.unpack("<f", v)[0])
            elif wt == 2:
                floats.extend(struct.unpack(f"<{len(v) // 4}f", v))
        elif fn == 8:
            name = v.decode()
        elif fn == 9:
            raw = v
    if dt == 1 and not raw and floats:
        raw = struct.pack(f"<{len(floats)}f", *floats)
    return name, dims, dt, raw


def build_anchors(size: int) -> tuple[int, bytes, bytes]:
    xs: list[float] = []
    ys: list[float] = []
    strides: list[float] = []
    for s in (8, 16, 32):
        g = size // s
        for y in range(g):
            for x in range(g):
                xs.append(x + 0.5)
                ys.append(y + 0.5)
                strides.append(float(s))
    n = len(xs)
    anchor_raw = struct.pack(f"<{2 * n}f", *(xs + ys))
    stride_raw = struct.pack(f"<{n}f", *strides)
    return n, anchor_raw, stride_raw


def quantize_weight_per_channel(w_raw: bytes, dims: list[int]) -> tuple[bytes, bytes]:
    """Symmetric per-output-channel uint8 (zp=128) quantization of OIHW FP32 weights."""
    oc = dims[0]
    inner = 1
    for d in dims[1:]:
        inner *= d
    vals = struct.unpack(f"<{oc * inner}f", w_raw)
    q = bytearray(oc * inner)
    scales = [0.0] * oc
    for o in range(oc):
        base = o * inner
        chunk = vals[base:base + inner]
        mx = max(abs(x) for x in chunk)
        sc = mx / 127.0 if mx > 1e-12 else 1.0
        inv = 1.0 / sc
        scales[o] = sc
        for i, x in enumerate(chunk):
            iv = int(round(x * inv))
            if iv > 127:
                iv = 127
            elif iv < -127:
                iv = -127
            q[base + i] = iv + 128
    return bytes(q), struct.pack(f"<{oc}f", *scales)


def retarget(src: Path, dst: Path, size: int, int8: bool) -> None:
    assert size % 32 == 0 and size >= 64, "size must be a multiple of 32"
    n_anchors, anchor_raw, stride_raw = build_anchors(size)

    model_fields = parse_fields(src.read_bytes())
    new_model_fields = []
    for m_fn, m_wt, m_v in model_fields:
        if m_fn != 7 or m_wt != 2:
            new_model_fields.append((m_fn, m_wt, m_v))
            continue

        graph_fields = parse_fields(m_v)
        # First pass: collect initializers by name
        inits_by_name: dict[str, tuple[list[int], int, bytes]] = {}
        for g_fn, g_wt, g_v in graph_fields:
            if g_fn == 5 and g_wt == 2:
                name, dims, dt, raw = parse_tensor_info(g_v)
                inits_by_name[name] = (dims, dt, raw)

        # Track quantized Conv weights so we can replace Conv nodes cleanly
        quant_convs: set[str] = set()
        extra_inits: list[bytes] = []
        new_graph_fields: list[tuple[int, int, object]] = []

        # Collect nodes and transform them
        quant_count = 0
        for g_fn, g_wt, g_v in graph_fields:
            if g_fn == 13 and g_wt == 2:  # drop stale 640x640 intermediate value_info
                continue
            if g_fn == 11 and g_wt == 2:  # input ValueInfo
                new_graph_fields.append((11, 2, patch_value_info_dims(g_v, [1, 3, size, size])))
            elif g_fn == 12 and g_wt == 2:  # output ValueInfo
                new_graph_fields.append((12, 2, patch_value_info_dims(g_v, [1, 84, n_anchors])))
            elif g_fn == 5 and g_wt == 2:  # initializer
                name, dims, dt, raw = parse_tensor_info(g_v)
                if name == "/model.22/dfl/Constant_output_0":
                    g_v = make_tensor(name, [4], 7, struct.pack("<4q", 1, 4, 16, n_anchors))
                elif name == "/model.22/dfl/Constant_1_output_0":
                    g_v = make_tensor(name, [3], 7, struct.pack("<3q", 1, 4, n_anchors))
                elif name in ("/model.22/Constant_9_output_0", "/model.22/Constant_10_output_0"):
                    g_v = make_tensor(name, [1, 2, n_anchors], 1, anchor_raw)
                elif name == "/model.22/Constant_12_output_0":
                    g_v = make_tensor(name, [1, n_anchors], 1, stride_raw)
                new_graph_fields.append((5, 2, g_v))
            elif g_fn == 1 and g_wt == 2 and int8:
                # Parse NodeProto
                nfields = parse_fields(g_v)
                ins = [v.decode() for fn, wt, v in nfields if fn == 1]
                outs = [v.decode() for fn, wt, v in nfields if fn == 2]
                op = next((v.decode() for fn, wt, v in nfields if fn == 4), "")
                attrs = [v for fn, wt, v in nfields if fn == 5]
                if op == "Conv" and len(ins) >= 2 and ins[1] in inits_by_name:
                    w_name = ins[1]
                    w_dims, w_dt, w_raw = inits_by_name[w_name]
                    # Quantize all standard Convs except the 3-channel RGB stem & tiny DFL 1x1x16
                    if w_dt == 1 and len(w_dims) == 4 and w_dims[1] >= 16 and w_dims[0] >= 16 and "dfl" not in w_name:
                        q_name = f"{w_name}_i8"
                        s_name = f"{w_name}_scale"
                        zp_name = f"{w_name}_wzp"
                        if w_name not in quant_convs:
                            quant_convs.add(w_name)
                            q_bytes, sc_bytes = quantize_weight_per_channel(w_raw, w_dims)
                            extra_inits.append(make_tensor(q_name, w_dims, 2, q_bytes))      # UINT8 = 2
                            extra_inits.append(make_tensor(s_name, [1, w_dims[0], 1, 1], 1, sc_bytes))
                            extra_inits.append(make_tensor(zp_name, [], 2, b"\x80"))          # scalar UINT8 128
                        x_in = ins[0]
                        y_out = outs[0]
                        pfx = f"_q{quant_count}"
                        quant_count += 1
                        xq, xsc, xzp = f"{pfx}_xq", f"{pfx}_xsc", f"{pfx}_xzp"
                        ci_out, f32_out, sc_mul = f"{pfx}_ci", f"{pfx}_f32", f"{pfx}_sc"
                        mul_out = f"{pfx}_mul" if len(ins) == 3 else y_out
                        # 1. DynamicQuantizeLinear(X) -> (X_u8, x_scale, x_zp)
                        new_graph_fields.append((1, 2, make_node("DynamicQuantizeLinear", [x_in], [xq, xsc, xzp])))
                        # 2. ConvInteger(X_u8, W_i8, x_zp, 0) -> Y_i32
                        new_graph_fields.append((1, 2, make_node("ConvInteger", [xq, q_name, xzp, zp_name], [ci_out], attrs)))
                        # 3. Cast(Y_i32 -> FLOAT)
                        new_graph_fields.append((1, 2, make_node("Cast", [ci_out], [f32_out], [make_attr_int("to", 1)])))
                        # 4. Mul(x_scale, w_scale) -> comb_scale
                        new_graph_fields.append((1, 2, make_node("Mul", [xsc, s_name], [sc_mul])))
                        # 5. Mul(Y_f32, comb_scale) -> scaled
                        new_graph_fields.append((1, 2, make_node("Mul", [f32_out, sc_mul], [mul_out])))
                        # 6. Optional Add(scaled, bias_reshaped)
                        if len(ins) == 3:
                            b_name = ins[2]
                            b_dims, b_dt, b_raw = inits_by_name[b_name]
                            br_name = f"{b_name}_4d"
                            if br_name not in quant_convs:
                                quant_convs.add(br_name)
                                extra_inits.append(make_tensor(br_name, [1, b_dims[0], 1, 1], 1, b_raw))
                            new_graph_fields.append((1, 2, make_node("Add", [mul_out, br_name], [y_out])))
                        continue
                new_graph_fields.append((g_fn, g_wt, g_v))
            else:
                new_graph_fields.append((g_fn, g_wt, g_v))

        # Drop replaced FP32 weight/bias initializers to shrink model file 3-4x
        if int8 and quant_convs:
            filtered = []
            for g_fn, g_wt, g_v in new_graph_fields:
                if g_fn == 5 and g_wt == 2:
                    name, _, _, _ = parse_tensor_info(g_v)
                    if name in quant_convs:
                        continue
                filtered.append((g_fn, g_wt, g_v))
            for ei in extra_inits:
                filtered.append((5, 2, ei))
            new_graph_fields = filtered

        new_model_fields.append((7, 2, encode_fields(new_graph_fields)))

    out_bytes = encode_fields(new_model_fields)
    dst.write_bytes(out_bytes)
    mode = f"INT8 ({quant_count} Convs quantized)" if int8 else "FP32"
    print(f"wrote {dst} ({len(out_bytes):,} bytes) | {size}x{size} ({n_anchors} anchors) | {mode}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("src", type=Path)
    p.add_argument("dst", type=Path)
    p.add_argument("--size", type=int, default=1088)
    p.add_argument("--int8", action="store_true")
    args = p.parse_args()
    retarget(args.src, args.dst, args.size, args.int8)


if __name__ == "__main__":
    main()
