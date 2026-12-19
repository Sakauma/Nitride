from onnx.reference import ReferenceEvaluator

from conftest import _disable_c_backend
from operator_test_context import *
from nn.Operators import ReduceMax, ReduceMean, ReduceMin, ReduceProd, ReduceSum


def _tensor(data, dtype):
    data = np.asarray(data)
    return Tensor(*data.shape, dtype=dtype, data=data)


def _onnx_reference(op_name, inputs, input_protos, attrs, output_shape, output_proto):
    input_names = [f"i{i}" for i in range(len(inputs))]
    graph = helper.make_graph(
        [helper.make_node(op_name, input_names, ["y"], **attrs)],
        f"{op_name}_reference",
        [
            helper.make_tensor_value_info(name, proto, list(np.asarray(value).shape))
            for name, proto, value in zip(input_names, input_protos, inputs)
        ],
        [helper.make_tensor_value_info("y", output_proto, list(output_shape))],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    return ReferenceEvaluator(model).run(None, dict(zip(input_names, inputs)))[0]


def _assert_tensor_matches(actual, expected, rtol=2e-3, atol=2e-3):
    if np.issubdtype(np.asarray(expected).dtype, np.floating):
        np.testing.assert_allclose(actual.data, expected, rtol=rtol, atol=atol)
    else:
        np.testing.assert_array_equal(actual.data, expected)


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


REDUCE_ATTR_CASES = [
    (ReduceMean, "ReduceMean", [-1], 0, (2, 3)),
    (ReduceMax, "ReduceMax", [0, -1], 1, (1, 3, 1)),
    (ReduceMin, "ReduceMin", [0, -1], 0, (3,)),
    (ReduceProd, "ReduceProd", [1], 1, (2, 1, 4)),
]


@pytest.mark.parametrize("op_cls,op_name,axes,keepdims,output_shape", REDUCE_ATTR_CASES)
def test_c_backend_reduce_attr_axes_float16_match_onnx_reference(
    op_cls,
    op_name,
    axes,
    keepdims,
    output_shape,
):
    if not os.path.exists(nn.TENSOR_OPS_LIB_PATH):
        pytest.skip("C backend library is not built")

    x = (np.arange(24, dtype=np.float32).reshape(2, 3, 4) / 8.0 - 1.0).astype(np.float16)
    expected = _onnx_reference(
        op_name,
        [x],
        [TensorProto.FLOAT16],
        {"axes": axes, "keepdims": keepdims},
        output_shape,
        TensorProto.FLOAT16,
    )
    actual = op_cls(["x"], ["y"], axes=axes, keepdims=keepdims, dtype="float16").forward(
        _tensor(x, "float16"),
    )["tensor"]
    _assert_tensor_matches(actual, expected)


def test_c_backend_reduce_sum_runtime_axes_float16_match_onnx_reference():
    if not os.path.exists(nn.TENSOR_OPS_LIB_PATH):
        pytest.skip("C backend library is not built")

    x = (np.arange(24, dtype=np.float32).reshape(2, 3, 4) / 8.0 - 1.0).astype(np.float16)
    axes = np.array([1, -1], dtype=np.int64)
    expected = _onnx_reference(
        "ReduceSum",
        [x, axes],
        [TensorProto.FLOAT16, TensorProto.INT64],
        {"keepdims": 0},
        (2,),
        TensorProto.FLOAT16,
    )
    actual = ReduceSum(["x", "axes"], ["y"], keepdims=0, dtype="float16").forward(
        _tensor(x, "float16"),
        _tensor(axes, "int64"),
    )["tensor"]
    _assert_tensor_matches(actual, expected)


def test_c_backend_reduce_sum_empty_axes_noop_matches_onnx_reference():
    if not os.path.exists(nn.TENSOR_OPS_LIB_PATH):
        pytest.skip("C backend library is not built")

    x = np.arange(6, dtype=np.float32).reshape(2, 3).astype(np.float16)
    axes = np.array([], dtype=np.int64)
    expected = _onnx_reference(
        "ReduceSum",
        [x, axes],
        [TensorProto.FLOAT16, TensorProto.INT64],
        {"noop_with_empty_axes": 1},
        x.shape,
        TensorProto.FLOAT16,
    )
    actual = ReduceSum(
        ["x", "axes"],
        ["y"],
        noop_with_empty_axes=1,
        dtype="float16",
    ).forward(_tensor(x, "float16"), _tensor(axes, "int64"))["tensor"]
    _assert_tensor_matches(actual, expected)


def test_reduce_sum_omitted_axes_respects_noop_and_full_reduction(monkeypatch):
    if not os.path.exists(nn.TENSOR_OPS_LIB_PATH):
        pytest.skip("C backend library is not built")

    x = np.array([[1, 2, 3], [4, 5, 6]], dtype=np.int32)
    graph = helper.make_graph(
        [helper.make_node("ReduceSum", ["x"], ["y"], keepdims=0, noop_with_empty_axes=1)],
        "reduce_sum_omitted_axes",
        [helper.make_tensor_value_info("x", TensorProto.INT32, [2, 3])],
        [helper.make_tensor_value_info("y", TensorProto.INT32, [2, 3])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    onnx.checker.check_model(model)
    expected_identity = ReferenceEvaluator(model).run(None, {"x": x})[0]

    identity_op = ReduceSum(
        ["x"],
        ["y"],
        keepdims=0,
        noop_with_empty_axes=1,
        dtype="int32",
    )
    c_forward = identity_op.lib.reduce_sum_forward
    calls = []

    def counted_c_forward(*args):
        calls.append(True)
        return c_forward(*args)

    monkeypatch.setattr(identity_op.lib, "reduce_sum_forward", counted_c_forward)
    identity = identity_op.forward(_tensor(x, "int32"))["tensor"]
    assert calls == []
    assert identity.dtype == "int32"
    assert identity.data.dtype == np.int32
    assert identity.data.shape == (2, 3)
    np.testing.assert_array_equal(identity.data, expected_identity)
    assert identity_op.forward_(Tensor_(2, 3, dtype="int32"))["tensor"].size == (2, 3)

    reduce_all_op = ReduceSum(["x"], ["y"], keepdims=0, dtype="int32")
    reduced = reduce_all_op.forward(_tensor(x, "int32"))["tensor"]
    assert calls == [True]
    assert reduced.dtype == "int32"
    assert reduced.data.dtype == np.int32
    assert reduced.data.shape == ()
    np.testing.assert_array_equal(reduced.data, np.array(21, dtype=np.int32))
    assert reduce_all_op.forward_(Tensor_(2, 3, dtype="int32"))["tensor"].size == ()


def test_imported_reduce_sum_omitted_axes_matches_direct_and_fallback(tmp_path, monkeypatch):
    if not os.path.exists(nn.TENSOR_OPS_LIB_PATH):
        pytest.skip("C backend library is not built")

    x = np.arange(1, 7, dtype=np.float32).reshape(2, 3)
    graph = helper.make_graph(
        [helper.make_node("ReduceSum", ["x"], ["y"], keepdims=0, noop_with_empty_axes=1)],
        "reduce_sum_omitted_axes_import",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 3])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, 3])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    onnx.checker.check_model(model)
    model_path = tmp_path / "reduce_sum_omitted_axes.onnx"
    onnx.save(model, model_path)

    imported = [op for op in ONNXImport(str(model_path), strict=True) if isinstance(op, ReduceSum)]
    assert len(imported) == 1
    imported_op = imported[0]
    assert imported_op.axes is None
    imported_identity = imported_op.forward(_tensor(x, "float32"))["tensor"]
    assert imported_identity.data.dtype == np.float32
    assert imported_identity.data.shape == (2, 3)
    np.testing.assert_array_equal(imported_identity.data, x)
    assert imported_op.forward_(Tensor_(2, 3, dtype="float32"))["tensor"].size == (2, 3)

    _disable_c_backend(monkeypatch)
    fallback_identity = ReduceSum(
        ["x"], ["y"], keepdims=0, noop_with_empty_axes=1, dtype="float32"
    ).forward(_tensor(x, "float32"))["tensor"]
    np.testing.assert_array_equal(fallback_identity.data, x)
    assert fallback_identity.data.shape == (2, 3)

    empty_axes = _tensor(np.array([], dtype=np.int64), "int64")
    fallback_empty_identity = ReduceSum(
        ["x", "axes"], ["y"], keepdims=0, noop_with_empty_axes=1, dtype="float32"
    ).forward(_tensor(x, "float32"), empty_axes)["tensor"]
    np.testing.assert_array_equal(fallback_empty_identity.data, x)

    fallback_empty_reduced = ReduceSum(
        ["x", "axes"], ["y"], keepdims=0, dtype="float32"
    ).forward(_tensor(x, "float32"), empty_axes)["tensor"]
    np.testing.assert_array_equal(fallback_empty_reduced.data, np.array(21.0, dtype=np.float32))
    assert fallback_empty_reduced.data.shape == ()

    fallback_negative_axis = ReduceSum(
        ["x"], ["y"], axes=[-1], keepdims=1, dtype="float32"
    ).forward(_tensor(x, "float32"))["tensor"]
    np.testing.assert_array_equal(
        fallback_negative_axis.data,
        np.sum(x, axis=-1, keepdims=True, dtype=np.float32),
    )
    assert fallback_negative_axis.data.shape == (2, 1)


def test_c_backend_reduce_sum_empty_axes_default_reduces_all_axes():
    if not os.path.exists(nn.TENSOR_OPS_LIB_PATH):
        pytest.skip("C backend library is not built")

    x = np.arange(6, dtype=np.float32).reshape(2, 3).astype(np.float16)
    axes = np.array([], dtype=np.int64)
    expected = _onnx_reference(
        "ReduceSum",
        [x, axes],
        [TensorProto.FLOAT16, TensorProto.INT64],
        {},
        (1, 1),
        TensorProto.FLOAT16,
    )
    actual = ReduceSum(["x", "axes"], ["y"], dtype="float16").forward(
        _tensor(x, "float16"),
        _tensor(axes, "int64"),
    )["tensor"]
    _assert_tensor_matches(actual, expected)


def test_reduce_sum_empty_axes_shape_inference_matches_runtime_semantics():
    x = Tensor_(2, 3, dtype="float16")
    axes = Tensor(0, dtype="int64", data=np.array([], dtype=np.int64))

    no_op = ReduceSum(["x", "axes"], ["y"], noop_with_empty_axes=1, dtype="float16").forward_(
        x,
        axes,
    )["tensor"]
    assert no_op.size == (2, 3)

    reduced = ReduceSum(["x", "axes"], ["y"], dtype="float16").forward_(x, axes)["tensor"]
    assert reduced.size == (1, 1)


def test_reduce_sum_constructor_empty_axes_matches_runtime_semantics():
    x = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    data = _tensor(x, "float32")

    reduce_all_op = ReduceSum(["x"], ["y"], axes=[], keepdims=0, dtype="float32")
    reduced = reduce_all_op.forward(data)["tensor"]
    assert reduced.data.shape == ()
    np.testing.assert_array_equal(reduced.data, np.array(10.0, dtype=np.float32))
    assert reduce_all_op.forward_(Tensor_(2, 2, dtype="float32"))["tensor"].size == ()

    identity_op = ReduceSum(
        ["x"],
        ["y"],
        axes=[],
        keepdims=0,
        noop_with_empty_axes=1,
        dtype="float32",
    )
    identity = identity_op.forward(data)["tensor"]
    assert identity.data.shape == x.shape
    np.testing.assert_array_equal(identity.data, x)
    assert identity_op.forward_(Tensor_(2, 2, dtype="float32"))["tensor"].size == x.shape


def test_reduce_sum_constructor_negative_axis_preserves_keepdims():
    x = np.arange(1, 7, dtype=np.float32).reshape(2, 3)
    op = ReduceSum(["x"], ["y"], axes=[-1], keepdims=1, dtype="float32")

    actual = op.forward(_tensor(x, "float32"))["tensor"]
    np.testing.assert_array_equal(actual.data, np.sum(x, axis=-1, keepdims=True))
    assert actual.data.shape == (2, 1)
    assert op.forward_(Tensor_(2, 3, dtype="float32"))["tensor"].size == (2, 1)


def test_python_reduce_sum_constructor_empty_axes_reduces_all(monkeypatch):
    _disable_c_backend(monkeypatch)
    x = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)

    actual = ReduceSum(["x"], ["y"], axes=[], keepdims=0, dtype="float32").forward(
        _tensor(x, "float32")
    )["tensor"]

    assert actual.data.shape == ()
    np.testing.assert_array_equal(actual.data, np.array(10.0, dtype=np.float32))


def test_c_backend_reduce_bfloat16_decode_and_write_bit_storage():
    if not os.path.exists(nn.TENSOR_OPS_LIB_PATH):
        pytest.skip("C backend library is not built")

    values = (np.arange(24, dtype=np.float32).reshape(2, 3, 4) / 7.0) - 1.0
    tensor = _tensor(_bf16_bits(values), "bfloat16")
    axes = _tensor(np.array([1], dtype=np.int64), "int64")

    sum_out = ReduceSum(["x", "axes"], ["y"], dtype="bfloat16").forward(tensor, axes)["tensor"]
    np.testing.assert_allclose(
        _bf16_to_float32(sum_out.data),
        np.sum(values, axis=1, keepdims=True),
        rtol=2e-2,
        atol=2e-2,
    )

    mean_out = ReduceMean(["x"], ["y"], axes=[1], dtype="bfloat16").forward(tensor)["tensor"]
    np.testing.assert_allclose(
        _bf16_to_float32(mean_out.data),
        np.mean(values, axis=1, keepdims=True),
        rtol=2e-2,
        atol=2e-2,
    )

    max_out = ReduceMax(["x"], ["y"], axes=[1], dtype="bfloat16").forward(tensor)["tensor"]
    np.testing.assert_allclose(
        _bf16_to_float32(max_out.data),
        np.max(values, axis=1, keepdims=True),
        rtol=2e-2,
        atol=2e-2,
    )

    min_out = ReduceMin(["x"], ["y"], axes=[1], dtype="bfloat16").forward(tensor)["tensor"]
    np.testing.assert_allclose(
        _bf16_to_float32(min_out.data),
        np.min(values, axis=1, keepdims=True),
        rtol=2e-2,
        atol=2e-2,
    )

    prod_values = (np.arange(1, 25, dtype=np.float32).reshape(2, 3, 4) / 10.0)
    prod_tensor = _tensor(_bf16_bits(prod_values), "bfloat16")
    prod_out = ReduceProd(["x"], ["y"], axes=[1], dtype="bfloat16").forward(prod_tensor)["tensor"]
    np.testing.assert_allclose(
        _bf16_to_float32(prod_out.data),
        np.prod(prod_values, axis=1, keepdims=True),
        rtol=3e-2,
        atol=3e-2,
    )
