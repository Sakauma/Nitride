from onnx.reference import ReferenceEvaluator

from conftest import _disable_c_backend
from operator_test_context import *
from nn.Operators import BatchNormalization, InstanceNormalization, LayerNormalization, LogSoftmax, LpNormalization, LRN, MeanVarianceNormalization, RMSNormalization, Softmax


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


def _onnx_reference(op_name, inputs, protos, attrs, output_shapes, opset=17, output_protos=None):
    names = [f"i{i}" for i in range(len(inputs))]
    outputs = [f"o{i}" for i in range(len(output_shapes))]
    output_protos = output_protos or [protos[0]] * len(output_shapes)
    graph = helper.make_graph(
        [helper.make_node(op_name, names, outputs, **attrs)],
        f"{op_name}_reference",
        [helper.make_tensor_value_info(name, proto, list(value.shape)) for name, proto, value in zip(names, protos, inputs)],
        [helper.make_tensor_value_info(name, proto, list(shape)) for name, proto, shape in zip(outputs, output_protos, output_shapes)],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", opset)])
    return ReferenceEvaluator(model).run(None, dict(zip(names, inputs)))


def _batch_norm_formula(x, scale, bias, mean, var, epsilon):
    shape = (-1,) + (1,) * (x.ndim - 2)
    return scale.reshape(shape) * (x - mean.reshape(shape)) / np.sqrt(var.reshape(shape) + epsilon) + bias.reshape(shape)


def _batch_norm_training_formula(x, scale, bias, mean, var, epsilon, momentum):
    axes = tuple(axis for axis in range(x.ndim) if axis != 1)
    saved_mean = np.mean(x, axis=axes)
    saved_var = np.var(x, axis=axes)
    y = _batch_norm_formula(x, scale, bias, saved_mean, saved_var, epsilon)
    running_mean = mean * momentum + saved_mean * (1.0 - momentum)
    running_var = var * momentum + saved_var * (1.0 - momentum)
    return y, running_mean, running_var


def _mvn_formula(x, axes):
    mean = np.mean(x, axis=tuple(axes), keepdims=True)
    variance = np.mean((x - mean) ** 2, axis=tuple(axes), keepdims=True)
    return (x - mean) / np.sqrt(variance)


def _rms_norm_formula(x, scale, axis, epsilon):
    axes = tuple(range(axis if axis >= 0 else axis + x.ndim, x.ndim))
    mean_square = np.mean(x * x, axis=axes, keepdims=True)
    return x / np.sqrt(mean_square + epsilon) * scale


def _layer_norm_float_stash_formula(x, scale, bias, axis, epsilon):
    normalized_axis = axis if axis >= 0 else axis + x.ndim
    rows = int(np.prod(x.shape[:normalized_axis], dtype=np.int64)) if normalized_axis > 0 else 1
    columns = int(np.prod(x.shape[normalized_axis:], dtype=np.int64))
    work = x.astype(np.float32).reshape(rows, columns)
    total = np.zeros((rows, 1), dtype=np.float32)
    for column in range(columns):
        total = np.asarray(total + work[:, column:column + 1], dtype=np.float32)
    mean = np.asarray(total / np.float32(columns), dtype=np.float32)
    differences = np.asarray(work - mean, dtype=np.float32)
    square_sum = np.zeros_like(mean)
    for column in range(columns):
        square = np.asarray(differences[:, column:column + 1] * differences[:, column:column + 1], dtype=np.float32)
        square_sum = np.asarray(square_sum + square, dtype=np.float32)
    variance = np.asarray(square_sum / np.float32(columns), dtype=np.float32)
    inv_std = np.asarray(
        np.float32(1.0) / np.asarray(np.sqrt(np.asarray(variance + np.float32(epsilon), dtype=np.float32)), dtype=np.float32),
        dtype=np.float32,
    )
    normalized = np.asarray(differences * inv_std, dtype=np.float32).reshape(x.shape).astype(x.dtype)
    y = (normalized * scale).astype(x.dtype)
    return (y + bias).astype(x.dtype)


def _lrn_formula(x, size, alpha, beta, bias):
    data = np.asarray(x, dtype=np.float64)
    out = np.empty_like(data, dtype=np.float64)
    channels = data.shape[1]
    lower = (size - 1) // 2
    upper = size - 1 - lower
    for c in range(channels):
        begin = max(0, c - lower)
        end = min(channels, c + upper + 1)
        square_sum = np.sum(data[:, begin:end, ...] ** 2, axis=1)
        out[:, c, ...] = data[:, c, ...] / np.power(bias + alpha / size * square_sum, beta)
    return out


@pytest.mark.parametrize("dtype,proto,rtol,atol", [("float64", TensorProto.DOUBLE, 1e-10, 1e-10), ("float16", TensorProto.FLOAT16, 1e-2, 1e-2)])
def test_c_backend_batch_normalization_inference_matches_onnx_reference(dtype, proto, rtol, atol):
    if not os.path.exists(nn.TENSOR_OPS_LIB_PATH):
        pytest.skip("C backend library is not built")

    np_dtype = np.float16 if dtype == "float16" else np.float64
    x = ((np.arange(2 * 3 * 2 * 2, dtype=np.float64).reshape(2, 3, 2, 2) / 10.0) - 1.0).astype(np_dtype)
    scale = np.array([1.0, 0.5, 1.5], dtype=np_dtype)
    bias = np.array([0.1, -0.2, 0.3], dtype=np_dtype)
    mean = np.array([0.0, 0.2, -0.1], dtype=np_dtype)
    var = np.array([1.0, 0.5, 2.0], dtype=np_dtype)
    expected = _onnx_reference(
        "BatchNormalization",
        [x, scale, bias, mean, var],
        [proto] * 5,
        {"epsilon": 1e-4, "training_mode": 0},
        [x.shape],
    )[0]
    actual = BatchNormalization(["x", "scale", "b", "mean", "var"], ["y"], epsilon=1e-4, dtype=dtype).forward(
        _tensor(x, dtype), _tensor(scale, dtype), _tensor(bias, dtype), _tensor(mean, dtype), _tensor(var, dtype)
    )["tensor"]
    np.testing.assert_allclose(actual.data, expected, rtol=rtol, atol=atol)


@pytest.mark.parametrize("dtype,rtol,atol", [("float32", 1e-6, 1e-6), ("float16", 2e-2, 2e-2), ("bfloat16", 2e-2, 2e-2)])
def test_c_backend_batch_normalization_training_mode_outputs(dtype, rtol, atol):
    if not os.path.exists(nn.TENSOR_OPS_LIB_PATH):
        pytest.skip("C backend library is not built")

    x_f32 = np.linspace(-1.2, 1.3, 2 * 3 * 2 * 2, dtype=np.float32).reshape(2, 3, 2, 2)
    scale_f32 = np.array([0.75, 1.125, 1.5], dtype=np.float32)
    bias_f32 = np.array([-0.2, 0.05, 0.3], dtype=np.float32)
    mean_f32 = np.array([-0.1, 0.05, 0.2], dtype=np.float32)
    var_f32 = np.array([0.5, 1.25, 2.0], dtype=np.float32)

    if dtype == "bfloat16":
        x_data = _bf16_bits(x_f32)
        scale_data = _bf16_bits(scale_f32)
        bias_data = _bf16_bits(bias_f32)
        mean_data = _bf16_bits(mean_f32)
        var_data = _bf16_bits(var_f32)
        x_ref = _bf16_to_float32(x_data)
        scale_ref = _bf16_to_float32(scale_data)
        bias_ref = _bf16_to_float32(bias_data)
        mean_ref = _bf16_to_float32(mean_data)
        var_ref = _bf16_to_float32(var_data)
    else:
        np_dtype = np.float16 if dtype == "float16" else np.float32
        x_data = x_f32.astype(np_dtype)
        scale_data = scale_f32.astype(np_dtype)
        bias_data = bias_f32.astype(np_dtype)
        mean_data = mean_f32.astype(np_dtype)
        var_data = var_f32.astype(np_dtype)
        x_ref = x_data.astype(np.float32)
        scale_ref = scale_data.astype(np.float32)
        bias_ref = bias_data.astype(np.float32)
        mean_ref = mean_data.astype(np.float32)
        var_ref = var_data.astype(np.float32)

    op = BatchNormalization(
        ["x", "scale", "b", "mean", "var"],
        ["y", "running_mean", "running_var"],
        epsilon=1e-4,
        momentum=0.75,
        training_mode=1,
        dtype=dtype,
    )
    assert getattr(op, "_has_batch_norm_training_c_backend", False)

    actual_y, actual_mean, actual_var = op.forward(
        _tensor(x_data, dtype),
        _tensor(scale_data, dtype),
        _tensor(bias_data, dtype),
        _tensor(mean_data, dtype),
        _tensor(var_data, dtype),
    )["tensor"]
    expected_y, expected_mean, expected_var = _batch_norm_training_formula(
        x_ref, scale_ref, bias_ref, mean_ref, var_ref, 1e-4, 0.75
    )

    if dtype == "bfloat16":
        actual_y_data = _bf16_to_float32(actual_y.data)
        actual_mean_data = _bf16_to_float32(actual_mean.data)
        actual_var_data = _bf16_to_float32(actual_var.data)
    else:
        actual_y_data = actual_y.data.astype(np.float32)
        actual_mean_data = actual_mean.data.astype(np.float32)
        actual_var_data = actual_var.data.astype(np.float32)

    np.testing.assert_allclose(actual_y_data, expected_y, rtol=rtol, atol=atol)
    np.testing.assert_allclose(actual_mean_data, expected_mean, rtol=rtol, atol=atol)
    np.testing.assert_allclose(actual_var_data, expected_var, rtol=rtol, atol=atol)


def test_c_backend_normalization_ops_match_onnx_reference_mixed_precision():
    if not os.path.exists(nn.TENSOR_OPS_LIB_PATH):
        pytest.skip("C backend library is not built")

    x = ((np.arange(2 * 3 * 2 * 2, dtype=np.float32).reshape(2, 3, 2, 2) / 10.0) - 1.0).astype(np.float16)
    scale = np.array([1.0, 0.5, 1.5], dtype=np.float16)
    bias = np.array([0.1, -0.2, 0.3], dtype=np.float16)
    expected_instance = _onnx_reference(
        "InstanceNormalization", [x, scale, bias], [TensorProto.FLOAT16] * 3, {"epsilon": 1e-4}, [x.shape]
    )[0]
    actual_instance = InstanceNormalization(["x", "scale", "b"], ["y"], epsilon=1e-4, dtype="float16").forward(
        _tensor(x, "float16"), _tensor(scale, "float16"), _tensor(bias, "float16")
    )["tensor"]
    np.testing.assert_allclose(actual_instance.data, expected_instance, rtol=1e-2, atol=1e-2)

    lp_expected = _onnx_reference(
        "LpNormalization", [x], [TensorProto.FLOAT16], {"axis": 1, "p": 2}, [x.shape]
    )[0]
    lp_actual = LpNormalization(["x"], ["y"], axis=1, p=2, dtype="float16").forward(_tensor(x, "float16"))["tensor"]
    np.testing.assert_allclose(lp_actual.data, lp_expected, rtol=2e-3, atol=2e-3)

    layer_x = ((np.arange(2 * 3 * 4, dtype=np.float64).reshape(2, 3, 4) / 7.0) - 1.0).astype(np.float64)
    layer_scale = np.array([1.0, 0.5, 1.5, -0.5], dtype=np.float64)
    layer_bias = np.array([0.1, -0.2, 0.3, 0.0], dtype=np.float64)
    layer_expected = _layer_norm_float_stash_formula(layer_x, layer_scale, layer_bias, axis=-1, epsilon=1e-4)
    layer_actual = LayerNormalization(["x", "scale", "b"], ["y"], axis=-1, epsilon=1e-4, stash_type=1, dtype="float64").forward(
        _tensor(layer_x, "float64"), _tensor(layer_scale, "float64"), _tensor(layer_bias, "float64")
    )["tensor"]
    np.testing.assert_array_equal(layer_actual.data, layer_expected)


@pytest.mark.parametrize("dtype,rtol,atol", [("float32", 1e-6, 1e-6), ("float16", 2e-2, 2e-2), ("bfloat16", 2e-2, 2e-2)])
def test_c_backend_layer_normalization_aux_outputs(dtype, rtol, atol):
    if not os.path.exists(nn.TENSOR_OPS_LIB_PATH):
        pytest.skip("C backend library is not built")

    x_f32 = np.linspace(-1.8, 1.4, 2 * 3 * 4, dtype=np.float32).reshape(2, 3, 4)
    scale_f32 = np.linspace(0.5, 1.7, 12, dtype=np.float32).reshape(3, 4)
    bias_f32 = np.linspace(-0.3, 0.3, 12, dtype=np.float32).reshape(3, 4)
    if dtype == "bfloat16":
        x_data = _bf16_bits(x_f32)
        scale_data = _bf16_bits(scale_f32)
        bias_data = _bf16_bits(bias_f32)
        x_ref = _bf16_to_float32(x_data)
        scale_ref = _bf16_to_float32(scale_data)
        bias_ref = _bf16_to_float32(bias_data)
    else:
        np_dtype = np.float16 if dtype == "float16" else np.float32
        x_data = x_f32.astype(np_dtype)
        scale_data = scale_f32.astype(np_dtype)
        bias_data = bias_f32.astype(np_dtype)
        x_ref = x_data.astype(np.float32)
        scale_ref = scale_data.astype(np.float32)
        bias_ref = bias_data.astype(np.float32)

    op = LayerNormalization(
        ["x", "scale", "bias"],
        ["y", "mean", "inv_std"],
        axis=1,
        epsilon=1e-4,
        stash_type=1,
        dtype=dtype,
    )
    assert getattr(op, "_has_layer_norm_stats_c_backend", False)

    actual_y, actual_mean, actual_inv_std = op.forward(
        _tensor(x_data, dtype),
        _tensor(scale_data, dtype),
        _tensor(bias_data, dtype),
    )["tensor"]

    work = x_ref.reshape(2, 12)
    expected_mean = np.mean(work, axis=1, keepdims=True)
    expected_inv_std = np.reciprocal(np.sqrt(np.mean((work - expected_mean) ** 2, axis=1, keepdims=True) + 1e-4))
    expected_y = ((work - expected_mean) * expected_inv_std).reshape(2, 3, 4) * scale_ref + bias_ref

    actual_y_data = _bf16_to_float32(actual_y.data) if dtype == "bfloat16" else actual_y.data.astype(np.float32)
    np.testing.assert_allclose(actual_y_data, expected_y, rtol=rtol, atol=atol)
    np.testing.assert_allclose(actual_mean.data, expected_mean.reshape(2, 1, 1), rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(actual_inv_std.data, expected_inv_std.reshape(2, 1, 1), rtol=1e-6, atol=1e-6)


def test_c_backend_lrn_and_mvn_match_independent_onnx_formulas():
    if not os.path.exists(nn.TENSOR_OPS_LIB_PATH):
        pytest.skip("C backend library is not built")

    x = ((np.arange(2 * 3 * 2 * 2, dtype=np.float64).reshape(2, 3, 2, 2) / 10.0) - 1.0).astype(np.float64)
    lrn_actual = LRN(["x"], ["y"], size=3, alpha=0.3, beta=0.5, bias=1.0, dtype="float64").forward(_tensor(x, "float64"))["tensor"]
    np.testing.assert_allclose(lrn_actual.data, _lrn_formula(x, 3, 0.3, 0.5, 1.0), rtol=1e-8, atol=1e-8)

    x16 = x.astype(np.float16)
    mvn_expected = _mvn_formula(x16.astype(np.float64), axes=[0, 2, 3]).astype(np.float16)
    mvn_actual = MeanVarianceNormalization(["x"], ["y"], axes=[0, 2, 3], dtype="float16").forward(_tensor(x16, "float16"))["tensor"]
    np.testing.assert_allclose(mvn_actual.data, mvn_expected, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize(
    "axis,scale_shape",
    [(-1, (4,)), (1, (3, 4))],
)
def test_c_backend_rms_normalization_matches_onnx_reference(axis, scale_shape):
    if not os.path.exists(nn.TENSOR_OPS_LIB_PATH):
        pytest.skip("C backend library is not built")

    x = (np.linspace(-1.5, 1.5, 24, dtype=np.float32).reshape(2, 3, 4))
    scale = np.linspace(0.5, 1.5, int(np.prod(scale_shape)), dtype=np.float32).reshape(scale_shape)
    expected = _onnx_reference(
        "RMSNormalization",
        [x, scale],
        [TensorProto.FLOAT, TensorProto.FLOAT],
        {"axis": axis, "epsilon": 1e-4, "stash_type": 1},
        [x.shape],
        opset=23,
    )[0]
    actual = RMSNormalization(["x", "scale"], ["y"], axis=axis, epsilon=1e-4, stash_type=1, dtype="float32").forward(
        _tensor(x, "float32"),
        _tensor(scale, "float32"),
    )["tensor"]
    np.testing.assert_allclose(actual.data, expected, rtol=1e-6, atol=1e-6)


def test_onnx_import_rms_normalization_preserves_attributes(tmp_path):
    graph = helper.make_graph(
        [helper.make_node("RMSNormalization", ["x", "scale"], ["y"], axis=1, epsilon=1e-4, stash_type=1)],
        "rms_norm_import",
        [
            helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 3, 4]),
            helper.make_tensor_value_info("scale", TensorProto.FLOAT, [3, 4]),
        ],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, 3, 4])],
    )
    model_path = tmp_path / "rms_norm.onnx"
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 23)]), model_path)

    imported = [op for op in ONNXImport(str(model_path), strict=True) if isinstance(op, RMSNormalization)]
    assert len(imported) == 1
    assert imported[0].axis == 1
    assert imported[0].epsilon == pytest.approx(1e-4)
    assert imported[0].stash_type == 1
    assert imported[0].version == "23"


def test_c_backend_bfloat16_normalization_ops_decode_and_write_bit_storage():
    if not os.path.exists(nn.TENSOR_OPS_LIB_PATH):
        pytest.skip("C backend library is not built")

    x_values = ((np.arange(2 * 3 * 2 * 2, dtype=np.float32).reshape(2, 3, 2, 2) / 10.0) - 1.0).astype(np.float32)
    scale = np.array([1.0, 0.5, 1.5], dtype=np.float32)
    bias = np.array([0.1, -0.2, 0.3], dtype=np.float32)
    mean = np.array([0.0, 0.2, -0.1], dtype=np.float32)
    var = np.array([1.0, 0.5, 2.0], dtype=np.float32)
    bf16_x = _tensor(_bf16_bits(x_values), "bfloat16")
    bf16_scale = _tensor(_bf16_bits(scale), "bfloat16")
    bf16_bias = _tensor(_bf16_bits(bias), "bfloat16")
    bf16_mean = _tensor(_bf16_bits(mean), "bfloat16")
    bf16_var = _tensor(_bf16_bits(var), "bfloat16")

    batch = BatchNormalization(["x", "scale", "b", "mean", "var"], ["y"], epsilon=1e-4, dtype="bfloat16").forward(
        bf16_x, bf16_scale, bf16_bias, bf16_mean, bf16_var
    )["tensor"]
    np.testing.assert_allclose(_bf16_to_float32(batch.data), _batch_norm_formula(x_values, scale, bias, mean, var, 1e-4), rtol=2e-2, atol=2e-2)

    mvn = MeanVarianceNormalization(["x"], ["y"], axes=[0, 2, 3], dtype="bfloat16").forward(bf16_x)["tensor"]
    np.testing.assert_allclose(_bf16_to_float32(mvn.data), _mvn_formula(x_values, [0, 2, 3]), rtol=2e-2, atol=2e-2)

    lrn = LRN(["x"], ["y"], size=3, alpha=0.3, beta=0.5, bias=1.0, dtype="bfloat16").forward(bf16_x)["tensor"]
    np.testing.assert_allclose(_bf16_to_float32(lrn.data), _lrn_formula(x_values, 3, 0.3, 0.5, 1.0), rtol=2e-2, atol=2e-2)

    rms_scale_values = np.linspace(0.5, 1.5, 2, dtype=np.float32)
    rms = RMSNormalization(["x", "scale"], ["y"], axis=-1, epsilon=1e-4, stash_type=1, dtype="bfloat16").forward(
        bf16_x,
        _tensor(_bf16_bits(rms_scale_values), "bfloat16"),
    )["tensor"]
    decoded_x = _bf16_to_float32(_bf16_bits(x_values))
    decoded_scale = _bf16_to_float32(_bf16_bits(rms_scale_values))
    np.testing.assert_allclose(
        _bf16_to_float32(rms.data),
        _rms_norm_formula(decoded_x, decoded_scale, axis=-1, epsilon=1e-4),
        rtol=2e-2,
        atol=2e-2,
    )


def test_python_normalization_fallback_bfloat16_decodes_bit_storage(monkeypatch):
    _disable_c_backend(monkeypatch)

    x_values = ((np.arange(2 * 3 * 2 * 2, dtype=np.float32).reshape(2, 3, 2, 2) / 10.0) - 1.0).astype(np.float32)
    scale = np.array([1.0, 0.5, 1.5], dtype=np.float32)
    bias = np.array([0.1, -0.2, 0.3], dtype=np.float32)
    mean = np.array([0.0, 0.2, -0.1], dtype=np.float32)
    var = np.array([1.0, 0.5, 2.0], dtype=np.float32)
    bf16_x = _tensor(_bf16_bits(x_values), "bfloat16")
    bf16_scale = _tensor(_bf16_bits(scale), "bfloat16")
    bf16_bias = _tensor(_bf16_bits(bias), "bfloat16")

    batch = BatchNormalization(["x", "scale", "b", "mean", "var"], ["y"], epsilon=1e-4, dtype="bfloat16").forward(
        bf16_x,
        bf16_scale,
        bf16_bias,
        _tensor(_bf16_bits(mean), "bfloat16"),
        _tensor(_bf16_bits(var), "bfloat16"),
    )["tensor"]
    np.testing.assert_allclose(_bf16_to_float32(batch.data), _batch_norm_formula(x_values, scale, bias, mean, var, 1e-4), rtol=2e-2, atol=2e-2)

    mvn = MeanVarianceNormalization(["x"], ["y"], axes=[0, 2, 3], dtype="bfloat16").forward(bf16_x)["tensor"]
    np.testing.assert_allclose(_bf16_to_float32(mvn.data), _mvn_formula(x_values, [0, 2, 3]), rtol=2e-2, atol=2e-2)

    lrn = LRN(["x"], ["y"], size=3, alpha=0.3, beta=0.5, bias=1.0, dtype="bfloat16").forward(bf16_x)["tensor"]
    np.testing.assert_allclose(_bf16_to_float32(lrn.data), _lrn_formula(x_values, 3, 0.3, 0.5, 1.0), rtol=2e-2, atol=2e-2)

    lp = LpNormalization(["x"], ["y"], axis=1, p=2, dtype="bfloat16").forward(bf16_x)["tensor"]
    lp_norm = np.linalg.norm(x_values, ord=2, axis=1, keepdims=True)
    lp_expected = np.where(lp_norm == 0, 0, x_values / lp_norm)
    np.testing.assert_allclose(_bf16_to_float32(lp.data), lp_expected, rtol=2e-2, atol=2e-2)

    rms_scale_values = np.linspace(0.5, 1.5, 2, dtype=np.float32)
    rms = RMSNormalization(["x", "scale"], ["y"], axis=-1, epsilon=1e-4, stash_type=1, dtype="bfloat16").forward(
        bf16_x,
        _tensor(_bf16_bits(rms_scale_values), "bfloat16"),
    )["tensor"]
    decoded_x = _bf16_to_float32(_bf16_bits(x_values))
    decoded_scale = _bf16_to_float32(_bf16_bits(rms_scale_values))
    np.testing.assert_allclose(
        _bf16_to_float32(rms.data),
        _rms_norm_formula(decoded_x, decoded_scale, axis=-1, epsilon=1e-4),
        rtol=2e-2,
        atol=2e-2,
    )

    mean_out = Mean(["a", "b"], ["y"], dtype="bfloat16").forward(
        bf16_x,
        _tensor(_bf16_bits(x_values + 1.0), "bfloat16"),
    )["tensor"]
    np.testing.assert_allclose(_bf16_to_float32(mean_out.data), x_values + 0.5, rtol=2e-2, atol=2e-2)


def test_python_layer_normalization_bfloat16_fallback_decodes_bit_storage(monkeypatch):
    _disable_c_backend(monkeypatch)

    x_values = ((np.arange(2 * 3 * 4, dtype=np.float32).reshape(2, 3, 4) / 7.0) - 1.0).astype(np.float32)
    scale = np.array([1.0, 0.5, 1.5, -0.5], dtype=np.float32)
    bias = np.array([0.1, -0.2, 0.3, 0.0], dtype=np.float32)
    actual_y, actual_mean, actual_inv_std = LayerNormalization(
        ["x", "scale", "bias"],
        ["y", "mean", "inv_std"],
        axis=-1,
        epsilon=1e-4,
        stash_type=1,
        dtype="bfloat16",
    ).forward(
        _tensor(_bf16_bits(x_values), "bfloat16"),
        _tensor(_bf16_bits(scale), "bfloat16"),
        _tensor(_bf16_bits(bias), "bfloat16"),
    )["tensor"]

    decoded_x = _bf16_to_float32(_bf16_bits(x_values))
    decoded_scale = _bf16_to_float32(_bf16_bits(scale))
    decoded_bias = _bf16_to_float32(_bf16_bits(bias))
    mean = np.mean(decoded_x, axis=-1, keepdims=True)
    inv_std = np.reciprocal(np.sqrt(np.mean((decoded_x - mean) ** 2, axis=-1, keepdims=True) + 1e-4))
    expected_y = (decoded_x - mean) * inv_std * decoded_scale.reshape((1, 1, 4)) + decoded_bias.reshape((1, 1, 4))
    np.testing.assert_allclose(_bf16_to_float32(actual_y.data), expected_y, rtol=2e-2, atol=2e-2)
    np.testing.assert_allclose(actual_mean.data, mean.reshape(2, 3, 1), rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(actual_inv_std.data, inv_std.reshape(2, 3, 1), rtol=1e-6, atol=1e-6)



def _softmax_version_formula(values, axis, version):
    arr = np.asarray(values, dtype=np.float64)
    ax = axis if axis >= 0 else axis + arr.ndim
    if int(version) < 13:
        outer = int(np.prod(arr.shape[:ax], dtype=np.int64)) if ax > 0 else 1
        flat = arr.reshape(outer, -1)
        shifted = flat - flat.max(axis=1, keepdims=True)
        ex = np.exp(shifted)
        return (ex / ex.sum(axis=1, keepdims=True)).reshape(arr.shape).astype(np.float32)
    shifted = arr - arr.max(axis=ax, keepdims=True)
    ex = np.exp(shifted)
    return (ex / ex.sum(axis=ax, keepdims=True)).astype(np.float32)


@pytest.mark.parametrize("version", ["11", "12", "13"])
@pytest.mark.parametrize("axis", [1, -1])
def test_direct_softmax_version_boundary_per_node_cvm_and_static_otplan(tmp_path, monkeypatch, version, axis):
    if not os.path.exists(nn.TENSOR_OPS_LIB_PATH):
        pytest.skip("C backend library is not built")

    from nn.c_graph_executor import CGraphArenaPlan
    from nn.otplan import OTPlanSession

    values = np.array(
        [[[1.0, 2.0, 3.0], [4.0, 0.0, -1.0]], [[-2.0, 1.0, 0.0], [3.0, 2.0, 1.0]]],
        dtype=np.float32,
    )
    expected = _softmax_version_formula(values, axis, version)
    x_t = _tensor(values, "float32")

    # 1. Per-node direct Softmax
    op = Softmax(["x"], ["y"], axis=axis, dtype="float32", version=version)
    per_node = op.forward(x_t)["tensor"].data
    np.testing.assert_allclose(per_node, expected, rtol=1e-6, atol=1e-7)

    # 2. Forced C VM with CGraphArenaPlan.execute spy
    orig_exec = CGraphArenaPlan.execute
    calls = []

    def _spy_exec(self, *args, **kwargs):
        res = orig_exec(self, *args, **kwargs)
        calls.append(res)
        return res

    monkeypatch.setattr(CGraphArenaPlan, "execute", _spy_exec)
    g_vm = Graph([Softmax(["x"], ["y"], axis=axis, dtype="float32", version=version)], ["x"], ["y"], use_c_vm=True)
    vm_out = g_vm.forward(x_t)
    assert len(calls) == 1 and calls[0] is vm_out
    np.testing.assert_allclose(vm_out.data, expected, rtol=1e-6, atol=1e-7)

    # Negative check: use_c_vm=False bypasses CGraphArenaPlan.execute
    calls.clear()
    g_non_vm = Graph([Softmax(["x"], ["y"], axis=axis, dtype="float32", version=version)], ["x"], ["y"], use_c_vm=False)
    non_vm_out = g_non_vm.forward(x_t)
    assert len(calls) == 0
    np.testing.assert_allclose(non_vm_out.data, expected, rtol=1e-6, atol=1e-7)
    monkeypatch.undo()

    # 3. Static .otplan reload
    plan_path = tmp_path / f"direct_softmax_v{version}_ax{axis}.otplan"
    g_vm.export_otplan(str(plan_path), x_t)
    with OTPlanSession(str(plan_path), device="cpu") as sess:
        ot_out = sess.run(values)
    np.testing.assert_allclose(ot_out.data, expected, rtol=1e-6, atol=1e-7)


def test_direct_softmax_zeros_and_logsoftmax_v12_non_regression(tmp_path, monkeypatch):
    if not os.path.exists(nn.TENSOR_OPS_LIB_PATH):
        pytest.skip("C backend library is not built")

    from nn.c_graph_executor import CGraphArenaPlan
    from nn.otplan import OTPlanSession

    zeros = np.zeros((1, 2, 2), dtype=np.float32)
    z_t = _tensor(zeros, "float32")

    # Direct Softmax on [1, 2, 2] zeros: v11/v12 axis=1 -> 0.25, v13 axis=-1 -> 0.5, v13 axis=1 -> 0.5
    for ver, ax, exp_val in [("11", 1, 0.25), ("12", 1, 0.25), ("13", -1, 0.5), ("13", 1, 0.5)]:
        exp = np.full((1, 2, 2), exp_val, dtype=np.float32)
        op = Softmax(["x"], ["y"], axis=ax, dtype="float32", version=ver)
        np.testing.assert_allclose(op.forward(z_t)["tensor"].data, exp, rtol=1e-6, atol=1e-7)
        g_vm = Graph([Softmax(["x"], ["y"], axis=ax, dtype="float32", version=ver)], ["x"], ["y"], use_c_vm=True)
        np.testing.assert_allclose(g_vm.forward(z_t).data, exp, rtol=1e-6, atol=1e-7)

    # LogSoftmax protection counterexample (S1_REVIEW#L66, S1_REVISION#L193):
    # LogSoftmax(axis=1, version="12") on zeros [1, 2, 2] MUST yield -ln(2) on BOTH per-node and C VM (NOT -ln(4)!).
    expected_log_sm = np.full((1, 2, 2), -np.log(2.0), dtype=np.float32)
    lsm_op = LogSoftmax(["x"], ["y"], axis=1, dtype="float32", version="12")
    lsm_node = lsm_op.forward(z_t)["tensor"].data
    np.testing.assert_allclose(lsm_node, expected_log_sm, rtol=1e-6, atol=1e-6)

    orig_exec = CGraphArenaPlan.execute
    calls = []

    def _spy_exec(self, *args, **kwargs):
        res = orig_exec(self, *args, **kwargs)
        calls.append(res)
        return res

    monkeypatch.setattr(CGraphArenaPlan, "execute", _spy_exec)
    g_lsm = Graph([LogSoftmax(["x"], ["y"], axis=1, dtype="float32", version="12")], ["x"], ["y"], use_c_vm=True)
    lsm_vm = g_lsm.forward(z_t)
    assert len(calls) == 1 and calls[0] is lsm_vm
    np.testing.assert_allclose(lsm_vm.data, expected_log_sm, rtol=1e-6, atol=1e-6)
    monkeypatch.undo()

    plan_path = tmp_path / "logsoftmax_v12.otplan"
    g_lsm.export_otplan(str(plan_path), z_t)
    with OTPlanSession(str(plan_path), device="cpu") as sess:
        lsm_ot = sess.run(zeros).data
    np.testing.assert_allclose(lsm_ot, expected_log_sm, rtol=1e-6, atol=1e-6)
