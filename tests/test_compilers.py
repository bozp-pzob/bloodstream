#!/usr/bin/env python3
"""Pure Python + NumPy test suite for Bloodstream offline AOT compilers.

Zero PyTorch / zero ONNX / zero ONNX Runtime required: builds synthetic ONNX
protobuf binaries directly in memory, invokes the AOT compilers, and validates
the emitted VNMG0001 (.bsm) and VNY80007 (.bsy) binary headers & payloads.
"""
from __future__ import annotations

import os
import struct
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Iterable

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
TOOLS_DIR = REPO_ROOT / "tools"


# ---------------------------------------------------------------------------
# Minimal pure-Python ONNX protobuf encoder (zero external onnx dependency)
# ---------------------------------------------------------------------------

def _varint(v: int) -> bytes:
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


def _field_varint(fn: int, v: int) -> bytes:
    return _varint((fn << 3) | 0) + _varint(v)


def _field_bytes(fn: int, data: bytes) -> bytes:
    return _varint((fn << 3) | 2) + _varint(len(data)) + data


def _field_str(fn: int, s: str) -> bytes:
    return _field_bytes(fn, s.encode("utf-8"))


def _field_f32(fn: int, v: float) -> bytes:
    return _varint((fn << 3) | 5) + struct.pack("<f", v)


def _make_value_info(name: str, dims: Iterable[int], elem_type: int = 1) -> bytes:
    dim_protos = b"".join(_field_bytes(1, _field_varint(1, d)) for d in dims)
    tensor_type = _field_varint(1, elem_type) + _field_bytes(2, dim_protos)
    type_proto = _field_bytes(1, tensor_type)
    return _field_str(1, name) + _field_bytes(2, type_proto)


def _make_tensor(name: str, arr: np.ndarray) -> bytes:
    dtype_map = {
        np.dtype(np.float32): 1,
        np.dtype(np.uint8): 2,
        np.dtype(np.int8): 3,
        np.dtype(np.int32): 6,
        np.dtype(np.int64): 7,
    }
    dt = dtype_map[arr.dtype]
    buf = bytearray()
    for d in arr.shape:
        buf += _field_varint(1, int(d))
    buf += _field_varint(2, dt)
    buf += _field_str(8, name)
    raw = np.ascontiguousarray(arr).tobytes()
    buf += _field_bytes(9, raw)
    return bytes(buf)


def _attr_int(name: str, val: int) -> bytes:
    # type=2 (INT), i=field 3
    return _field_str(1, name) + _field_varint(3, val) + _field_varint(20, 2)


def _attr_float(name: str, val: float) -> bytes:
    # type=1 (FLOAT), f=field 2
    return _field_str(1, name) + _field_f32(2, val) + _field_varint(20, 1)


def _attr_ints(name: str, vals: Iterable[int]) -> bytes:
    # type=7 (INTS), ints=field 8
    buf = bytearray(_field_str(1, name))
    for v in vals:
        buf += _field_varint(8, v)
    buf += _field_varint(20, 7)
    return bytes(buf)


def _make_node(
    op_type: str,
    inputs: list[str],
    outputs: list[str],
    name: str,
    attrs: list[bytes] | None = None,
) -> bytes:
    buf = bytearray()
    for x in inputs:
        buf += _field_str(1, x)
    for y in outputs:
        buf += _field_str(2, y)
    buf += _field_str(3, name)
    buf += _field_str(4, op_type)
    if attrs:
        for a in attrs:
            buf += _field_bytes(5, a)
    return bytes(buf)


def _make_model(
    nodes: list[bytes],
    initializers: list[bytes],
    inputs: list[bytes],
    outputs: list[bytes],
    name: str = "synthetic",
) -> bytes:
    graph = bytearray()
    for n in nodes:
        graph += _field_bytes(1, n)
    graph += _field_str(2, name)
    for init in initializers:
        graph += _field_bytes(5, init)
    for inp in inputs:
        graph += _field_bytes(11, inp)
    for out in outputs:
        graph += _field_bytes(12, out)
    # ModelProto: ir_version=8 (fn=1), opset_import (fn=8: version=17 fn=2), graph (fn=7)
    opset = _field_varint(2, 17)
    return _field_varint(1, 8) + _field_bytes(7, bytes(graph)) + _field_bytes(8, opset)


# ---------------------------------------------------------------------------
# VNMG0001 (.bsm) binary header & payload verifier
# ---------------------------------------------------------------------------

def verify_vnmg0001(path: Path) -> dict[str, object]:
    data = path.read_bytes()
    assert len(data) >= 88, f"truncated .bsm: {len(data)} bytes"
    assert data[:8] == b"VNMG0001", f"unexpected magic: {data[:8]!r}"
    hdr = struct.unpack("<14I6f", data[8:88])
    (
        in_h, in_w, in_c, head_kind, pre_mode,
        num_slots, num_ops, out_slot, out_len,
        num_f32, num_i16, num_scales, max_im2col, max_wino,
        m_r, m_g, m_b, s_r, s_g, s_b,
    ) = hdr
    expected = 88 + num_slots * 4 + num_ops * 88 + num_f32 * 4 + num_i16 * 2 + num_scales * 4
    assert len(data) == expected, f"payload mismatch: got {len(data)}, expected {expected}"
    assert num_slots >= 1 and out_slot < num_slots
    assert head_kind in (0, 1, 2) and pre_mode in (0, 1, 2)
    assert all(np.isfinite(x) for x in (m_r, m_g, m_b))
    assert all(np.isfinite(x) and x != 0.0 for x in (s_r, s_g, s_b))

    slots = struct.unpack(f"<{num_slots}I", data[88 : 88 + num_slots * 4])
    assert out_len <= slots[out_slot], f"out_len {out_len} > slot {slots[out_slot]}"

    op_off = 88 + num_slots * 4
    opcodes = []
    acts = []
    for i in range(num_ops):
        op = struct.unpack("<22I", data[op_off + i * 88 : op_off + (i + 1) * 88])
        opcode, act, _flags, in_s, _in2, _in3, _in4, out_s = op[:8]
        assert 1 <= opcode <= 30, f"bad opcode {opcode}"
        if opcode == 23:
            assert (act & 255) <= 6 and ((act >> 8) & 255) <= 6 and ((act >> 16) & 255) <= 6
        else:
            assert act <= 6, f"bad act {act}"
        assert in_s < num_slots and out_s < num_slots
        opcodes.append(opcode)
        acts.append(act)

    return {
        "in_shape": (in_h, in_w, in_c),
        "head_kind": head_kind,
        "num_slots": num_slots,
        "num_ops": num_ops,
        "out_len": out_len,
        "opcodes": opcodes,
        "acts": acts,
    }


def _run_compiler(script: str, args: list[str]) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return subprocess.run(
        [sys.executable, "-B", str(TOOLS_DIR / script), *args],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )


# ---------------------------------------------------------------------------
# Test cases
# ---------------------------------------------------------------------------

def test_compiler_cli_help() -> None:
    for script in ("compile_onnx.py", "compile_yolov8.py", "compile_squeezenet.py"):
        res = _run_compiler(script, ["--help"])
        assert "usage:" in res.stdout.lower(), f"{script} --help missing usage line"
    print("PASS: --help on compile_onnx.py, compile_yolov8.py, compile_squeezenet.py")


def test_compile_conv_bn_relu_gap(tmp: Path) -> None:
    rng = np.random.default_rng(42)
    w = rng.standard_normal((16, 3, 3, 3), dtype=np.float32) * 0.1
    b = rng.standard_normal((16,), dtype=np.float32) * 0.05
    gamma = np.ones((16,), dtype=np.float32)
    beta = np.zeros((16,), dtype=np.float32)
    mean = np.zeros((16,), dtype=np.float32)
    var = np.ones((16,), dtype=np.float32)
    fc_w = rng.standard_normal((8, 16), dtype=np.float32) * 0.1
    fc_b = np.zeros((8,), dtype=np.float32)

    model_bytes = _make_model(
        nodes=[
            _make_node(
                "Conv", ["x", "w", "b"], ["c0"], "conv0",
                attrs=[_attr_ints("kernel_shape", [3, 3]), _attr_ints("pads", [1, 1, 1, 1]), _attr_ints("strides", [2, 2])],
            ),
            _make_node("BatchNormalization", ["c0", "gamma", "beta", "mean", "var"], ["bn0"], "bn0", attrs=[_attr_float("epsilon", 1e-5)]),
            _make_node("Relu", ["bn0"], ["r0"], "relu0"),
            _make_node("GlobalAveragePool", ["r0"], ["gap0"], "gap0"),
            _make_node("Flatten", ["gap0"], ["flat0"], "flat0", attrs=[_attr_int("axis", 1)]),
            _make_node("Gemm", ["flat0", "fc_w", "fc_b"], ["logits"], "fc0", attrs=[_attr_int("transB", 1)]),
        ],
        initializers=[
            _make_tensor("w", w), _make_tensor("b", b),
            _make_tensor("gamma", gamma), _make_tensor("beta", beta),
            _make_tensor("mean", mean), _make_tensor("var", var),
            _make_tensor("fc_w", fc_w), _make_tensor("fc_b", fc_b),
        ],
        inputs=[_make_value_info("x", [1, 3, 16, 16])],
        outputs=[_make_value_info("logits", [1, 8])],
        name="conv_bn_relu_gap",
    )
    src = tmp / "conv_bn_relu_gap.onnx"
    dst = tmp / "conv_bn_relu_gap.bsm"
    src.write_bytes(model_bytes)

    res = _run_compiler("compile_onnx.py", [str(src), str(dst), "--rgb", "--norm", "01"])
    assert "bn_folded=1" in res.stdout, f"expected BN folding in stdout:\n{res.stdout}"
    assert "act_fused=1" in res.stdout, f"expected ReLU fusion in stdout:\n{res.stdout}"
    info = verify_vnmg0001(dst)
    assert info["in_shape"] == (16, 16, 3)
    assert info["head_kind"] == 0  # Classifier
    assert info["out_len"] == 8
    assert 13 in info["opcodes"]  # OP_GLOBAL_AVGPOOL
    assert 14 in info["opcodes"]  # OP_GEMM
    print("PASS: synthetic Conv+BN+ReLU+GAP classifier -> VNMG0001")


def test_compile_qdq_conv(tmp: Path) -> None:
    rng = np.random.default_rng(7)
    wq = rng.integers(-64, 64, size=(16, 3, 3, 3), dtype=np.int8)
    w_scale = np.array(0.01, dtype=np.float32)
    w_zp = np.array(0, dtype=np.int8)
    x_scale = np.array(1.0 / 255.0, dtype=np.float32)
    x_zp = np.array(0, dtype=np.uint8)
    y_scale = np.array(0.02, dtype=np.float32)
    y_zp = np.array(0, dtype=np.uint8)
    bias = np.zeros((16,), dtype=np.float32)

    model_bytes = _make_model(
        nodes=[
            _make_node("QuantizeLinear", ["x", "x_scale", "x_zp"], ["xq"], "q_x"),
            _make_node("DequantizeLinear", ["xq", "x_scale", "x_zp"], ["xdq"], "dq_x"),
            _make_node("DequantizeLinear", ["wq", "w_scale", "w_zp"], ["wdq"], "dq_w"),
            _make_node(
                "Conv", ["xdq", "wdq", "bias"], ["c0"], "qdq_conv0",
                attrs=[_attr_ints("kernel_shape", [3, 3]), _attr_ints("pads", [1, 1, 1, 1]), _attr_ints("strides", [1, 1])],
            ),
            _make_node("QuantizeLinear", ["c0", "y_scale", "y_zp"], ["yq"], "q_y"),
            _make_node("DequantizeLinear", ["yq", "y_scale", "y_zp"], ["ydq"], "dq_y"),
            _make_node("GlobalAveragePool", ["ydq"], ["gap0"], "gap0"),
        ],
        initializers=[
            _make_tensor("wq", wq), _make_tensor("w_scale", w_scale), _make_tensor("w_zp", w_zp),
            _make_tensor("x_scale", x_scale), _make_tensor("x_zp", x_zp),
            _make_tensor("y_scale", y_scale), _make_tensor("y_zp", y_zp),
            _make_tensor("bias", bias),
        ],
        inputs=[_make_value_info("x", [1, 3, 16, 16])],
        outputs=[_make_value_info("gap0", [1, 16, 1, 1])],
        name="qdq_conv",
    )
    src = tmp / "qdq_conv.onnx"
    dst = tmp / "qdq_conv.bsm"
    src.write_bytes(model_bytes)

    res = _run_compiler("compile_onnx.py", [str(src), str(dst), "--rgb", "--norm", "01"])
    assert "dq_weights=1" in res.stdout, f"expected dq_weights=1 in stdout:\n{res.stdout}"
    assert "qdq_acts=" in res.stdout and "qdq_acts=0" not in res.stdout, f"expected qdq_acts>0 in stdout:\n{res.stdout}"
    info = verify_vnmg0001(dst)
    assert info["in_shape"] == (16, 16, 3)
    assert info["num_ops"] >= 2
    print("PASS: synthetic QDQ QuantizeLinear+DequantizeLinear Conv -> VNMG0001")


def test_compile_vit_attention_block(tmp: Path) -> None:
    # Patch-embedded token map via stride-4 Conv ([1, 3, 16, 16] -> [1, 16, 4, 4] -> tokens [1, 16, 16]),
    # then LayerNorm -> Q/K/V MatMul -> Reshape/Transpose [1, 2, 16, 8] -> Q@K^T BatchedMatMul
    # -> Softmax -> Attn@V BatchedMatMul -> Transpose/Reshape -> Out Proj -> GELU -> GAP!
    rng = np.random.default_rng(123)
    dim = 16
    heads = 2
    head_d = 8
    seq = 16

    patch_w = rng.standard_normal((dim, 3, 4, 4), dtype=np.float32) * 0.1
    patch_b = np.zeros((dim,), dtype=np.float32)
    ln_g = np.ones((dim,), dtype=np.float32)
    ln_b = np.zeros((dim,), dtype=np.float32)
    wq = rng.standard_normal((dim, dim), dtype=np.float32) * 0.1
    wk = rng.standard_normal((dim, dim), dtype=np.float32) * 0.1
    wv = rng.standard_normal((dim, dim), dtype=np.float32) * 0.1
    wo = rng.standard_normal((dim, dim), dtype=np.float32) * 0.1
    bo = np.zeros((dim,), dtype=np.float32)
    scale = np.array(1.0 / np.sqrt(head_d), dtype=np.float32)

    sh_seq = np.array([1, seq, dim], dtype=np.int64)
    sh_heads = np.array([1, seq, heads, head_d], dtype=np.int64)
    sh_out = np.array([1, 4, 4, dim], dtype=np.int64)

    model_bytes = _make_model(
        nodes=[
            _make_node(
                "Conv", ["x", "patch_w", "patch_b"], ["p0"], "patch_embed",
                attrs=[_attr_ints("kernel_shape", [4, 4]), _attr_ints("strides", [4, 4])],
            ),
            # NCHW [1, 16, 4, 4] -> NHWC [1, 4, 4, 16] -> Reshape [1, 16, 16]
            _make_node("Transpose", ["p0"], ["p_nhwc"], "to_nhwc", attrs=[_attr_ints("perm", [0, 2, 3, 1])]),
            _make_node("Reshape", ["p_nhwc", "sh_seq"], ["tok"], "to_seq"),
            _make_node("LayerNormalization", ["tok", "ln_g", "ln_b"], ["ln0"], "ln0", attrs=[_attr_int("axis", -1), _attr_float("epsilon", 1e-5)]),
            _make_node("MatMul", ["ln0", "wq"], ["q0"], "q_proj"),
            _make_node("MatMul", ["ln0", "wk"], ["k0"], "k_proj"),
            _make_node("MatMul", ["ln0", "wv"], ["v0"], "v_proj"),
            _make_node("Reshape", ["q0", "sh_heads"], ["q4d"], "q_res"),
            _make_node("Reshape", ["k0", "sh_heads"], ["k4d"], "k_res"),
            _make_node("Reshape", ["v0", "sh_heads"], ["v4d"], "v_res"),
            _make_node("Transpose", ["q4d"], ["qt"], "q_tr", attrs=[_attr_ints("perm", [0, 2, 1, 3])]),
            _make_node("Transpose", ["k4d"], ["kt"], "k_tr", attrs=[_attr_ints("perm", [0, 2, 1, 3])]),
            _make_node("Transpose", ["v4d"], ["vt"], "v_tr", attrs=[_attr_ints("perm", [0, 2, 1, 3])]),
            _make_node("Transpose", ["kt"], ["kt_t"], "k_swap", attrs=[_attr_ints("perm", [0, 1, 3, 2])]),
            _make_node("MatMul", ["qt", "kt_t"], ["scores_raw"], "qk_matmul"),
            _make_node("Mul", ["scores_raw", "scale"], ["scores"], "qk_scale"),
            _make_node("Softmax", ["scores"], ["attn"], "attn_softmax", attrs=[_attr_int("axis", -1)]),
            _make_node("MatMul", ["attn", "vt"], ["ctx"], "av_matmul"),
            _make_node("Transpose", ["ctx"], ["ctx_t"], "ctx_tr", attrs=[_attr_ints("perm", [0, 2, 1, 3])]),
            _make_node("Reshape", ["ctx_t", "sh_seq"], ["ctx_flat"], "ctx_res"),
            _make_node("MatMul", ["ctx_flat", "wo"], ["proj0"], "o_proj"),
            _make_node("Add", ["proj0", "bo"], ["proj_b"], "o_bias"),
            _make_node("Gelu", ["proj_b"], ["gelu_out"], "gelu0"),
            _make_node("Reshape", ["gelu_out", "sh_out"], ["out_nhwc"], "to_4d"),
            _make_node("Transpose", ["out_nhwc"], ["out_nchw"], "to_nchw", attrs=[_attr_ints("perm", [0, 3, 1, 2])]),
            _make_node("GlobalAveragePool", ["out_nchw"], ["y"], "gap_out"),
        ],
        initializers=[
            _make_tensor("patch_w", patch_w), _make_tensor("patch_b", patch_b),
            _make_tensor("ln_g", ln_g), _make_tensor("ln_b", ln_b),
            _make_tensor("wq", wq), _make_tensor("wk", wk), _make_tensor("wv", wv),
            _make_tensor("wo", wo), _make_tensor("bo", bo), _make_tensor("scale", scale),
            _make_tensor("sh_seq", sh_seq), _make_tensor("sh_heads", sh_heads), _make_tensor("sh_out", sh_out),
        ],
        inputs=[_make_value_info("x", [1, 3, 16, 16])],
        outputs=[_make_value_info("y", [1, dim, 1, 1])],
        name="vit_attention_block",
    )
    src = tmp / "vit_attn.onnx"
    dst = tmp / "vit_attn.bsm"
    src.write_bytes(model_bytes)

    _run_compiler("compile_onnx.py", [str(src), str(dst), "--rgb", "--norm", "01"])
    info = verify_vnmg0001(dst)
    opcodes = set(info["opcodes"])
    assert 28 in opcodes, f"expected OP_LAYERNORM (28) in {opcodes}"
    assert 26 in opcodes, f"expected OP_BATCHED_MATMUL (26) in {opcodes}"
    assert 27 in opcodes, f"expected OP_SOFTMAX (27) in {opcodes}"
    assert 6 in set(info["acts"]), f"expected GRAPH_ACT_GELU (6) in {info['acts']}"
    print("PASS: synthetic ViT attention block (LayerNorm+MatMul+Softmax+GELU) -> VNMG0001")


def test_smoke_yolov8_vpmadd_rgb(tmp: Path) -> None:
    onnx_path = REPO_ROOT / ".deps" / "models" / "yolov8n.onnx"
    if not onnx_path.exists():
        print("SKIP: .deps/models/yolov8n.onnx not found")
        return
    dst = tmp / "yolov8n_vpmadd_rgb.bsy"
    _run_compiler("compile_yolov8.py", [str(onnx_path), str(dst), "--dtype", "vpmadd-rgb"])
    data = dst.read_bytes()
    assert len(data) >= 1032
    assert data[:8] == b"VNY80007", f"expected VNY80007, got {data[:8]!r}"
    layers, num_f32, num_i16, num_s = struct.unpack("<IIII", data[8:24])
    assert layers == 63
    expected = 1032 + num_f32 * 4 + num_i16 * 2 + num_s * 4
    assert len(data) == expected, f"size mismatch: {len(data)} != {expected}"
    print(f"PASS: yolov8n.onnx --dtype vpmadd-rgb -> VNY80007 ({len(data):,} bytes)")


def main() -> None:
    test_compiler_cli_help()
    with tempfile.TemporaryDirectory(prefix="bloodstream_compiler_tests_") as td:
        tmp = Path(td)
        test_compile_conv_bn_relu_gap(tmp)
        test_compile_qdq_conv(tmp)
        test_compile_vit_attention_block(tmp)
        test_smoke_yolov8_vpmadd_rgb(tmp)
    print("ALL COMPILER TESTS PASSED")


if __name__ == "__main__":
    main()
