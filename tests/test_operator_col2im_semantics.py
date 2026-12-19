from onnx.reference import ReferenceEvaluator
from onnx.reference.ops.op_col2im import col2im_naive_implementation

from conftest import _disable_c_backend
from operator_test_context import *
from nn.Operators import Col2Im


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


def _onnx_col2im_reference(x, image_shape, block_shape, attrs):
    channels = x.shape[1] // int(np.prod(block_shape, dtype=np.int64))
    output_shape = [x.shape[0], channels, *image_shape.tolist()]
    graph = helper.make_graph(
        [helper.make_node("Col2Im", ["x", "image_shape", "block_shape"], ["y"], **attrs)],
        "col2im_reference",
        [
            helper.make_tensor_value_info("x", TensorProto.FLOAT, list(x.shape)),
            helper.make_tensor_value_info("image_shape", TensorProto.INT64, list(image_shape.shape)),
            helper.make_tensor_value_info("block_shape", TensorProto.INT64, list(block_shape.shape)),
        ],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, output_shape)],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])
    return ReferenceEvaluator(model).run(None, {"x": x, "image_shape": image_shape, "block_shape": block_shape})[0]


def _col2im_formula(x, image_shape, block_shape, attrs):
    pads = attrs.get("pads", [0] * (2 * len(image_shape)))
    strides = attrs.get("strides", [1] * len(image_shape))
    dilations = attrs.get("dilations", [1] * len(image_shape))
    block_size = int(np.prod(block_shape, dtype=np.int64))
    channels = x.shape[1] // block_size
    reshaped = x.reshape(x.shape[0], channels, block_size, x.shape[2])
    out = np.empty((x.shape[0], channels, *image_shape), dtype=x.dtype)
    for n in range(x.shape[0]):
        for c in range(channels):
            out[n, c] = col2im_naive_implementation(
                reshaped[n, c],
                tuple(image_shape),
                tuple(block_shape),
                dilations,
                pads,
                strides,
            )
    return out


def test_c_backend_col2im_with_attrs_matches_onnx_reference():
    if not os.path.exists(nn.TENSOR_OPS_LIB_PATH):
        pytest.skip("C backend library is not built")

    image_shape = np.array([4, 4], dtype=np.int64)
    block_shape = np.array([2, 2], dtype=np.int64)
    attrs = {"pads": [1, 0, 0, 1], "strides": [2, 1], "dilations": [1, 2]}
    x = np.linspace(-2.0, 2.0, 1 * 8 * 6, dtype=np.float32).reshape(1, 8, 6)
    expected = _onnx_col2im_reference(x, image_shape, block_shape, attrs)
    actual = Col2Im(["x", "image_shape", "block_shape"], ["y"], dtype="float32", **attrs).forward(
        _tensor(x, "float32"),
        _tensor(image_shape, "int64"),
        _tensor(block_shape, "int64"),
    )["tensor"]
    np.testing.assert_allclose(actual.data, expected, rtol=1e-6, atol=1e-6)


def test_c_backend_col2im_bfloat16_decodes_and_writes_bit_storage():
    if not os.path.exists(nn.TENSOR_OPS_LIB_PATH):
        pytest.skip("C backend library is not built")

    image_shape = np.array([3, 3], dtype=np.int64)
    block_shape = np.array([2, 2], dtype=np.int64)
    attrs = {"pads": [0, 0, 0, 0], "strides": [1, 1], "dilations": [1, 1]}
    x_values = np.linspace(-1.25, 1.25, 1 * 4 * 4, dtype=np.float32).reshape(1, 4, 4)
    x_bits = _bf16_bits(x_values)
    expected = _bf16_bits(_col2im_formula(_bf16_to_float32(x_bits), image_shape.tolist(), block_shape.tolist(), attrs))
    actual = Col2Im(["x", "image_shape", "block_shape"], ["y"], dtype="bfloat16", **attrs).forward(
        _tensor(x_bits, "bfloat16"),
        _tensor(image_shape, "int64"),
        _tensor(block_shape, "int64"),
    )["tensor"]
    np.testing.assert_array_equal(actual.data, expected)


def test_python_col2im_fallback_matches_formula(monkeypatch):
    _disable_c_backend(monkeypatch)

    image_shape = np.array([3, 3], dtype=np.int64)
    block_shape = np.array([2, 2], dtype=np.int64)
    attrs = {"pads": [0, 0, 0, 0], "strides": [1, 1], "dilations": [1, 1]}
    x = np.linspace(-2.0, 2.0, 1 * 4 * 4, dtype=np.float32).reshape(1, 4, 4)
    expected = _col2im_formula(x, image_shape.tolist(), block_shape.tolist(), attrs)
    actual = Col2Im(["x", "image_shape", "block_shape"], ["y"], dtype="float32", **attrs).forward(
        _tensor(x, "float32"),
        _tensor(image_shape, "int64"),
        _tensor(block_shape, "int64"),
    )["tensor"]
    np.testing.assert_allclose(actual.data, expected, rtol=1e-6, atol=1e-6)


def test_onnx_import_col2im_preserves_attributes(tmp_path):
    graph = helper.make_graph(
        [helper.make_node("Col2Im", ["x", "image_shape", "block_shape"], ["y"], pads=[1, 0, 0, 1], strides=[2, 1], dilations=[1, 2])],
        "col2im_import",
        [
            helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 8, 6]),
            helper.make_tensor_value_info("image_shape", TensorProto.INT64, [2]),
            helper.make_tensor_value_info("block_shape", TensorProto.INT64, [2]),
        ],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2, 4, 4])],
    )
    model_path = tmp_path / "col2im.onnx"
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)]), model_path)

    imported = [op for op in ONNXImport(str(model_path), strict=True) if isinstance(op, Col2Im)]
    assert len(imported) == 1
    assert imported[0].pads == [1, 0, 0, 1]
    assert imported[0].strides == [2, 1]
    assert imported[0].dilations == [1, 2]
    assert imported[0].version == "18"
