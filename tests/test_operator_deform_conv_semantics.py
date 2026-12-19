from onnx.reference import ReferenceEvaluator
from onnx.reference.ops.op_deform_conv import _deform_conv_implementation

from conftest import _disable_c_backend
from operator_test_context import *
from nn.Operators import DeformConv


def _bf16_bits(values):
    data = np.asarray(values, dtype=np.float32)
    bits = data.view(np.uint32)
    lsb = (bits >> 16) & 1
    guard = (bits >> 15) & 1
    sticky = (bits & 0x7FFF) != 0
    rounded = bits + ((guard & (sticky | lsb)).astype(np.uint32) << 16)
    rounded = np.where(np.isnan(data), bits, rounded)
    return (rounded >> 16).astype(np.uint16)


def _bf16_to_float32(values):
    bits = np.asarray(values, dtype=np.uint16).astype(np.uint32) << 16
    return bits.view(np.float32)


def _tensor(data, dtype):
    return Tensor(*data.shape, dtype=dtype, data=data)


def _onnx_deform_conv_reference(inputs, attrs, output_shape):
    names = ["x", "w", "offset"]
    protos = [TensorProto.FLOAT, TensorProto.FLOAT, TensorProto.FLOAT]
    if len(inputs) >= 4 and inputs[3] is not None:
        names.append("b")
        protos.append(TensorProto.FLOAT)
    if len(inputs) >= 5 and inputs[4] is not None:
        names.append("mask")
        protos.append(TensorProto.FLOAT)
    graph = helper.make_graph(
        [helper.make_node("DeformConv", names, ["y"], **attrs)],
        "deform_conv_reference",
        [helper.make_tensor_value_info(name, proto, list(value.shape)) for name, proto, value in zip(names, protos, inputs) if value is not None],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, list(output_shape))],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 22)])
    return ReferenceEvaluator(model).run(None, {name: value for name, value in zip(names, inputs) if value is not None})[0]


def test_c_backend_deform_conv_group_offset_mask_matches_onnx_reference():
    if not os.path.exists(nn.TENSOR_OPS_LIB_PATH):
        pytest.skip("C backend library is not built")

    attrs = {"strides": [1, 1], "pads": [0, 0, 0, 0], "dilations": [1, 1], "group": 2, "offset_group": 2}
    x = np.linspace(-1.0, 1.0, 1 * 4 * 4 * 4, dtype=np.float32).reshape(1, 4, 4, 4)
    w = np.linspace(-0.5, 0.7, 4 * 2 * 2 * 2, dtype=np.float32).reshape(4, 2, 2, 2)
    offset = np.linspace(-0.2, 0.2, 1 * 16 * 3 * 3, dtype=np.float32).reshape(1, 16, 3, 3)
    b = np.linspace(-0.1, 0.2, 4, dtype=np.float32)
    mask = np.linspace(0.6, 1.0, 1 * 8 * 3 * 3, dtype=np.float32).reshape(1, 8, 3, 3)
    expected = _onnx_deform_conv_reference([x, w, offset, b, mask], attrs, (1, 4, 3, 3))
    actual = DeformConv(["x", "w", "offset", "b", "mask"], ["y"], dtype="float32", **attrs).forward(
        _tensor(x, "float32"),
        _tensor(w, "float32"),
        _tensor(offset, "float32"),
        _tensor(b, "float32"),
        _tensor(mask, "float32"),
    )["tensor"]
    np.testing.assert_allclose(actual.data, expected, rtol=2e-5, atol=2e-5)


def test_c_backend_deform_conv_bfloat16_decodes_and_writes_bit_storage():
    if not os.path.exists(nn.TENSOR_OPS_LIB_PATH):
        pytest.skip("C backend library is not built")

    attrs = {"strides": [1, 1], "pads": [0, 0, 0, 0], "dilations": [1, 1], "group": 1, "offset_group": 1}
    x_values = np.linspace(-1.0, 1.0, 1 * 2 * 4 * 4, dtype=np.float32).reshape(1, 2, 4, 4)
    w_values = np.linspace(-0.5, 0.5, 2 * 2 * 3 * 3, dtype=np.float32).reshape(2, 2, 3, 3)
    offset_values = np.linspace(-0.15, 0.15, 1 * 18 * 2 * 2, dtype=np.float32).reshape(1, 18, 2, 2)
    bias_values = np.array([-0.1, 0.2], dtype=np.float32)
    mask_values = np.linspace(0.7, 1.0, 1 * 9 * 2 * 2, dtype=np.float32).reshape(1, 9, 2, 2)
    x_bits = _bf16_bits(x_values)
    w_bits = _bf16_bits(w_values)
    offset_bits = _bf16_bits(offset_values)
    bias_bits = _bf16_bits(bias_values)
    mask_bits = _bf16_bits(mask_values)
    expected = _deform_conv_implementation(
        _bf16_to_float32(x_bits),
        _bf16_to_float32(w_bits),
        _bf16_to_float32(offset_bits),
        _bf16_to_float32(bias_bits),
        _bf16_to_float32(mask_bits),
        attrs["dilations"],
        attrs["group"],
        [3, 3],
        attrs["offset_group"],
        attrs["pads"],
        attrs["strides"],
    )
    actual = DeformConv(["x", "w", "offset", "b", "mask"], ["y"], dtype="bfloat16", **attrs).forward(
        _tensor(x_bits, "bfloat16"),
        _tensor(w_bits, "bfloat16"),
        _tensor(offset_bits, "bfloat16"),
        _tensor(bias_bits, "bfloat16"),
        _tensor(mask_bits, "bfloat16"),
    )["tensor"]
    assert actual.data.dtype == np.uint16
    np.testing.assert_allclose(_bf16_to_float32(actual.data), _bf16_to_float32(_bf16_bits(expected)), rtol=1e-2, atol=2e-2)


def test_python_deform_conv_fallback_matches_onnx_reference(monkeypatch):
    _disable_c_backend(monkeypatch)

    attrs = {"strides": [1, 1], "pads": [0, 0, 0, 0], "dilations": [1, 1], "group": 1, "offset_group": 1}
    x = np.linspace(-1.0, 1.0, 1 * 2 * 4 * 4, dtype=np.float32).reshape(1, 2, 4, 4)
    w = np.linspace(-0.5, 0.5, 2 * 2 * 3 * 3, dtype=np.float32).reshape(2, 2, 3, 3)
    offset = np.linspace(-0.1, 0.1, 1 * 18 * 2 * 2, dtype=np.float32).reshape(1, 18, 2, 2)
    expected = _onnx_deform_conv_reference([x, w, offset], attrs, (1, 2, 2, 2))
    actual = DeformConv(["x", "w", "offset"], ["y"], dtype="float32", **attrs).forward(
        _tensor(x, "float32"),
        _tensor(w, "float32"),
        _tensor(offset, "float32"),
    )["tensor"]
    np.testing.assert_allclose(actual.data, expected, rtol=2e-5, atol=2e-5)


def test_onnx_import_deform_conv_preserves_attributes(tmp_path):
    graph = helper.make_graph(
        [helper.make_node("DeformConv", ["x", "w", "offset"], ["y"], strides=[2, 1], pads=[1, 0, 1, 0], dilations=[1, 2], group=2, offset_group=2)],
        "deform_conv_import",
        [
            helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4, 6, 6]),
            helper.make_tensor_value_info("w", TensorProto.FLOAT, [4, 2, 2, 2]),
            helper.make_tensor_value_info("offset", TensorProto.FLOAT, [1, 16, 4, 4]),
        ],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4, 4, 4])],
    )
    model_path = tmp_path / "deform_conv.onnx"
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 22)]), model_path)

    imported = [op for op in ONNXImport(str(model_path), strict=True) if isinstance(op, DeformConv)]
    assert len(imported) == 1
    assert imported[0].strides == [2, 1]
    assert imported[0].pads == [1, 0, 1, 0]
    assert imported[0].dilations == [1, 2]
    assert imported[0].group == 2
    assert imported[0].offset_group == 2
    assert imported[0].version == "22"
