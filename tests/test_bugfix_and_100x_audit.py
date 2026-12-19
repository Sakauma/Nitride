import ctypes
import sys
import ml_dtypes
import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper
from onnx.reference import ReferenceEvaluator

import nn
from nn import DTYPE_MAP, Graph, Tensor, Tensor_
from nn import GraphVisualization
from nn.ModelInitParas import ONNXParasGen
from nn.ONNXImport import ONNXImport
from nn.Operators import (
    ABS,
    ADD,
    ArgMax,
    ArgMin,
    Attention,
    Cast,
    CastLike,
    CausalConvWithState,
    Celu,
    Clip,
    Concat,
    COS,
    Det,
    Elu,
    Flatten,
    Gemm,
    GlobalMaxPool,
    GroupNormalization,
    HardSigmoid,
    HardSwish,
    Identity,
    LeakyRelu,
    LinearAttention,
    LogSoftmax,
    MatMul,
    MatMulInteger,
    MaxPool,
    MeanVarianceNormalization,
    Mish,
    Mod,
    Pow,
    PRelu,
    QLinearConv,
    QLinearMatMul,
    QuantizeLinear,
    RandomNormal,
    RandomUniform,
    Range,
    ReduceMax,
    ReduceMin,
    ReduceSum,
    RELU,
    Resize,
    RotaryEmbedding,
    ScatterND,
    Selu,
    Shrink,
    SIGMOID,
    Softmax,
    Softplus,
    Softsign,
    SpaceToDepth,
    Split,
    SwiGLU,
    ThresholdedRelu,
    TopK,
)


def _run_onnx_model_both(model, feeds):
    ref_outs = ReferenceEvaluator(model).run(None, feeds)
    ops = ONNXImport(model, strict=True)
    init_names = {init.name for init in model.graph.initializer}
    input_names = [info.name for info in model.graph.input if info.name not in init_names or info.name in feeds]
    output_names = [info.name for info in model.graph.output]
    graph = Graph(ops, input_names, output_names)
    ordered_inputs = []
    for info in model.graph.input:
        if info.name in input_names:
            dt = nn.onnx_dtype_mapping[info.type.tensor_type.elem_type]
            arr = nn.normalize_onnx_array_to_storage(feeds[info.name], dt)
            ordered_inputs.append(Tensor(*arr.shape, dtype=dt, data=arr))
    actual = graph.forward(*ordered_inputs)
    if not isinstance(actual, (list, tuple)):
        actual = [actual]
    actual_onnx = [nn.storage_to_onnx_array(t.data, t.dtype) for t in actual]
    return actual_onnx, ref_outs


def test_c_core_safety_invalid_dtype_and_size_overflow():
    op = RELU(["x"], ["y"], dtype="float32")
    if op.lib is None:
        pytest.skip("C backend not available")
    shape_1 = (ctypes.c_int * 1)(4)
    bad_dtype_ptr = op.lib.create_tensor(shape_1, 1, ctypes.c_int(999))
    assert not bool(bad_dtype_ptr)
    neg_dtype_ptr = op.lib.create_tensor(shape_1, 1, ctypes.c_int(-1))
    assert not bool(neg_dtype_ptr)

    huge_shape = (ctypes.c_int * 3)(1 << 30, 1 << 30, 1 << 30)
    overflow_ptr = op.lib.create_tensor(huge_shape, 3, ctypes.c_int(DTYPE_MAP["float32"]))
    assert not bool(overflow_ptr)


def test_concat_over_128_inputs_and_negative_c_axis():
    tensors = [
        Tensor(2, 1, dtype="float32", data=np.array([[float(i)], [float(i + 0.5)]], dtype=np.float32))
        for i in range(140)
    ]
    out = Concat([f"x{i}" for i in range(140)], ["y"], axis=-1, dtype="float32").forward(*tensors)["tensor"]
    expected = np.concatenate([t.data for t in tensors], axis=-1)
    assert out.size == (2, 140)
    np.testing.assert_array_equal(out.data, expected)


def test_bfloat16_snan_preserves_nan_and_ml_dtypes_initializer_import():
    snan_f32 = np.array([0x7F800001, 0xFF800001], dtype=np.uint32).view(np.float32)
    t_f32 = Tensor(2, dtype="float32", data=snan_f32)
    casted = Cast(["x"], ["y"], dtype="bfloat16").forward(t_f32)["tensor"]
    decoded = nn.storage_to_onnx_array(casted.data, "bfloat16").astype(np.float32)
    assert np.all(np.isnan(decoded)), f"sNaN corrupted to non-NaN: {decoded}"

    bf_vals = np.array([1.5, -2.25, 0.0, 3.75], dtype=ml_dtypes.bfloat16)
    init_proto = numpy_helper.from_array(bf_vals, name="w")
    const_proto = numpy_helper.from_array(np.array([2.0], dtype=ml_dtypes.bfloat16), name="c_val")
    nodes = [
        helper.make_node("ConstantOfShape", ["shape_in"], ["cos_out"], value=const_proto),
        helper.make_node("Add", ["x", "w"], ["s1"]),
        helper.make_node("Mul", ["s1", "cos_out"], ["y"]),
    ]
    graph_proto = helper.make_graph(
        nodes,
        "bf16_init_test",
        [
            helper.make_tensor_value_info("x", TensorProto.BFLOAT16, [4]),
            helper.make_tensor_value_info("shape_in", TensorProto.INT64, [1]),
        ],
        [helper.make_tensor_value_info("y", TensorProto.BFLOAT16, [4])],
        initializer=[init_proto],
    )
    model = helper.make_model(graph_proto, opset_imports=[helper.make_opsetid("", 21)])
    feeds = {
        "x": np.array([-1.0, 0.5, 4.0, -2.0], dtype=ml_dtypes.bfloat16),
        "shape_in": np.array([4], dtype=np.int64),
    }
    actual, expected = _run_onnx_model_both(model, feeds)
    np.testing.assert_array_equal(actual[0].view(np.uint16), expected[0].view(np.uint16))


def test_uint64_high_bit_relu_and_abs_no_sign_corruption():
    vals = np.array([0, 1, (1 << 63) - 1, 1 << 63, (1 << 64) - 1], dtype=np.uint64)
    t = Tensor(5, dtype="uint64", data=vals)
    r = RELU(["x"], ["y"], dtype="uint64").forward(t)["tensor"]
    a = ABS(["x"], ["y"], dtype="uint64").forward(t)["tensor"]
    np.testing.assert_array_equal(r.data, vals)
    np.testing.assert_array_equal(a.data, vals)


def test_nan_propagation_and_extreme_float_stability():
    x = Tensor(5, dtype="float32", data=np.array([-1000.0, -1.0, np.nan, 1.0, 1000.0], dtype=np.float32))
    for op in (
        RELU(["x"], ["y"], dtype="float32"),
        SIGMOID(["x"], ["y"], dtype="float32"),
        Softplus(["x"], ["y"], dtype="float32"),
        Mish(["x"], ["y"], dtype="float32"),
        Elu(["x"], ["y"], alpha=1.0, dtype="float32"),
        LeakyRelu(["x"], ["y"], alpha=0.1, dtype="float32"),
        ThresholdedRelu(["x"], ["y"], alpha=0.5, dtype="float32"),
        Celu(["x"], ["y"], alpha=1.0, dtype="float32"),
        Selu(["x"], ["y"], dtype="float32"),
        HardSigmoid(["x"], ["y"], dtype="float32"),
        HardSwish(["x"], ["y"], dtype="float32"),
        Shrink(["x"], ["y"], dtype="float32"),
    ):
        res = op.forward(x)["tensor"].data
        assert np.isnan(res[2]), f"{op.__class__.__name__} failed to propagate NaN: {res}"
        assert np.isfinite(res[0]), f"{op.__class__.__name__} overflowed at -1000: {res}"

    x_inf = Tensor(3, dtype="float32", data=np.array([-np.inf, np.inf, np.nan], dtype=np.float32))
    ss = Softsign(["x"], ["y"], dtype="float32").forward(x_inf)["tensor"].data
    assert ss[0] == -1.0 and ss[1] == 1.0 and np.isnan(ss[2])

    x_ext = Tensor(1, 3, dtype="float32", data=np.array([[-1e20, -2e20, -3e20]], dtype=np.float32))
    rmax = ReduceMax(["x"], ["y"], axes=[1], keepdims=0, dtype="float32").forward(x_ext)["tensor"].data
    rmin = ReduceMin(["x"], ["y"], axes=[1], keepdims=0, dtype="float32").forward(x_ext)["tensor"].data
    amax = ArgMax(["x"], ["y"], axis=1, keepdims=0, dtype="int64").forward(x_ext)["tensor"].data
    amin = ArgMin(["x"], ["y"], axis=1, keepdims=0, dtype="int64").forward(x_ext)["tensor"].data
    np.testing.assert_allclose(rmax, np.array([-1e20], dtype=np.float32))
    np.testing.assert_allclose(rmin, np.array([-3e20], dtype=np.float32))
    np.testing.assert_array_equal(amax, np.array([0], dtype=np.int64))
    np.testing.assert_array_equal(amin, np.array([2], dtype=np.int64))

    x_sm_nan = Tensor(1, 3, dtype="float32", data=np.array([[1.0, np.nan, 2.0]], dtype=np.float32))
    sm_nan = Softmax(["x"], ["y"], axis=-1, dtype="float32").forward(x_sm_nan)["tensor"].data
    lsm_nan = LogSoftmax(["x"], ["y"], axis=-1, dtype="float32").forward(x_sm_nan)["tensor"].data
    assert np.all(np.isnan(sm_nan))
    assert np.all(np.isnan(lsm_nan))

    det_empty = Det(["x"], ["y"], dtype="float32").forward(
        Tensor(2, 0, 0, dtype="float32", data=np.empty((2, 0, 0), dtype=np.float32))
    )["tensor"].data
    np.testing.assert_array_equal(det_empty, np.array([1.0, 1.0], dtype=np.float32))
    det_nan = Det(["x"], ["y"], dtype="float32").forward(
        Tensor(2, 2, dtype="float32", data=np.array([[1.0, np.nan], [2.0, 3.0]], dtype=np.float32))
    )["tensor"].data
    assert np.isnan(det_nan.item())


def test_clip_scalar_bounds_and_uint4_and_pow_signed_int():
    x = Tensor(6, dtype="float32", data=np.array([-5.0, -1.0, 0.5, 2.0, 9.0, np.nan], dtype=np.float32))
    lo = Tensor(dtype="float32", data=np.array(-1.0, dtype=np.float32))
    hi = Tensor(dtype="float32", data=np.array(2.0, dtype=np.float32))
    clipped = Clip(["x", "lo", "hi"], ["y"], dtype="float32").forward(x, lo, hi)["tensor"].data
    np.testing.assert_array_equal(clipped[:5], np.array([-1.0, -1.0, 0.5, 2.0, 2.0], dtype=np.float32))
    assert np.isnan(clipped[5])

    u4 = Tensor(4, dtype="uint4", data=np.array([0, 3, 12, 15], dtype=np.uint8))
    u4_lo = Tensor(dtype="uint4", data=np.array(2, dtype=np.uint8))
    u4_hi = Tensor(dtype="uint4", data=np.array(10, dtype=np.uint8))
    u4_res = Clip(["x", "lo", "hi"], ["y"], dtype="uint4").forward(u4, u4_lo, u4_hi)["tensor"].data
    np.testing.assert_array_equal(u4_res, np.array([2, 3, 10, 10], dtype=np.uint8))

    base = Tensor(4, dtype="int64", data=np.array([-2, -3, -2, 5], dtype=np.int64))
    exp_i = Tensor(4, dtype="int64", data=np.array([3, 2, 0, 3], dtype=np.int64))
    p_out = Pow(["a", "b"], ["y"], dtype="int64").forward(base, exp_i)["tensor"].data
    np.testing.assert_array_equal(p_out, np.array([-8, 9, 1, 125], dtype=np.int64))

    u32_a = Tensor(3, dtype="uint32", data=np.array([10, 25, 2**31 + 5], dtype=np.uint32))
    u32_b = Tensor(3, dtype="uint32", data=np.array([3, 7, 10], dtype=np.uint32))
    mod_out = Mod(["a", "b"], ["y"], dtype="uint32", fmod=0).forward(u32_a, u32_b)["tensor"].data
    np.testing.assert_array_equal(mod_out, u32_a.data % u32_b.data)

    angles = np.array([0.0, 1.234567, 1000.0, 12345.678], dtype=np.float32)
    cos_out = COS(["x"], ["y"], dtype="float32").forward(Tensor(4, dtype="float32", data=angles))["tensor"].data
    np.testing.assert_allclose(cos_out, np.cos(angles), rtol=1e-6, atol=1e-6)

    ru1 = RandomUniform([], ["y"], shape=[16], seed=1.25, dtype=1).forward()["tensor"].data
    ru2 = RandomUniform([], ["y"], shape=[16], seed=1.75, dtype=1).forward()["tensor"].data
    assert not np.array_equal(ru1, ru2)


def test_attention_softcap_before_mask_and_all_masked_zero_row():
    rng = np.random.default_rng(42)
    q = rng.standard_normal((1, 2, 4, 8)).astype(np.float32)
    k = rng.standard_normal((1, 2, 4, 8)).astype(np.float32)
    v = rng.standard_normal((1, 2, 4, 8)).astype(np.float32)

    node = helper.make_node("Attention", ["q", "k", "v"], ["y"], is_causal=1, softcap=3.0)
    g = helper.make_graph(
        [node],
        "att_softcap_causal",
        [
            helper.make_tensor_value_info("q", TensorProto.FLOAT, list(q.shape)),
            helper.make_tensor_value_info("k", TensorProto.FLOAT, list(k.shape)),
            helper.make_tensor_value_info("v", TensorProto.FLOAT, list(v.shape)),
        ],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, list(q.shape))],
    )
    model = helper.make_model(g, opset_imports=[helper.make_opsetid("", 24)])
    actual, expected = _run_onnx_model_both(model, {"q": q, "k": k, "v": v})
    np.testing.assert_allclose(actual[0], expected[0], rtol=1e-5, atol=1e-5)

    mask = np.zeros((1, 1, 4, 4), dtype=bool)
    mask[:, :, 1:, :] = True
    att_op = Attention(["q", "k", "v", "m"], ["y"], is_causal=0, softcap=2.0, dtype="float32")
    out = att_op.forward(
        Tensor(*q.shape, dtype="float32", data=q),
        Tensor(*k.shape, dtype="float32", data=k),
        Tensor(*v.shape, dtype="float32", data=v),
        Tensor(*mask.shape, dtype="bool", data=mask),
    )["tensor"].data
    assert np.all(np.isfinite(out))
    np.testing.assert_array_equal(out[:, :, 0, :], 0.0)


def test_mvn_constant_input_and_gemm_zero_beta_nan_c():
    const_x = np.full((2, 3, 4, 4), 7.5, dtype=np.float32)
    node = helper.make_node("MeanVarianceNormalization", ["x"], ["y"], axes=[0, 2, 3])
    g = helper.make_graph(
        [node],
        "mvn_zero_var",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, list(const_x.shape))],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, list(const_x.shape))],
    )
    model = helper.make_model(g, opset_imports=[helper.make_opsetid("", 18)])
    actual, expected = _run_onnx_model_both(model, {"x": const_x})
    assert np.all(np.isfinite(actual[0]))
    np.testing.assert_allclose(actual[0], expected[0], atol=1e-6)

    a = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    b = np.array([[2.0, 0.0], [1.0, 3.0]], dtype=np.float32)
    c_nan = np.array([np.nan, np.inf], dtype=np.float32)
    gemm_out = Gemm(["a", "b", "c"], ["y"], alpha=1.0, beta=0.0, dtype="float32").forward(
        Tensor(2, 2, dtype="float32", data=a),
        Tensor(2, 2, dtype="float32", data=b),
        Tensor(2, dtype="float32", data=c_nan),
    )["tensor"].data
    np.testing.assert_allclose(gemm_out, a @ b, atol=1e-6)


def test_qlinear_conv_ties_to_even_and_rotary_embedding_layouts():
    x = np.array([[[[1, 3, 5]]]], dtype=np.uint8)
    w = np.array([[[[1]]]], dtype=np.uint8)
    node = helper.make_node(
        "QLinearConv",
        ["x", "x_s", "x_zp", "w", "w_s", "w_zp", "y_s", "y_zp"],
        ["y"],
    )
    g = helper.make_graph(
        [node],
        "qlconv_ties",
        [
            helper.make_tensor_value_info("x", TensorProto.UINT8, [1, 1, 1, 3]),
            helper.make_tensor_value_info("x_s", TensorProto.FLOAT, []),
            helper.make_tensor_value_info("x_zp", TensorProto.UINT8, []),
            helper.make_tensor_value_info("w", TensorProto.UINT8, [1, 1, 1, 1]),
            helper.make_tensor_value_info("w_s", TensorProto.FLOAT, []),
            helper.make_tensor_value_info("w_zp", TensorProto.UINT8, []),
            helper.make_tensor_value_info("y_s", TensorProto.FLOAT, []),
            helper.make_tensor_value_info("y_zp", TensorProto.UINT8, []),
        ],
        [helper.make_tensor_value_info("y", TensorProto.UINT8, [1, 1, 1, 3])],
    )
    model = helper.make_model(g, opset_imports=[helper.make_opsetid("", 18)])
    feeds = {
        "x": x,
        "x_s": np.array(0.5, dtype=np.float32),
        "x_zp": np.array(0, dtype=np.uint8),
        "w": w,
        "w_s": np.array(1.0, dtype=np.float32),
        "w_zp": np.array(0, dtype=np.uint8),
        "y_s": np.array(1.0, dtype=np.float32),
        "y_zp": np.array(0, dtype=np.uint8),
    }
    actual, expected = _run_onnx_model_both(model, feeds)
    np.testing.assert_array_equal(actual[0], expected[0])

    rng = np.random.default_rng(7)
    rx = rng.standard_normal((2, 2, 3, 4)).astype(np.float32)
    rcos_2d = rng.standard_normal((8, 2)).astype(np.float32)
    rsin_2d = rng.standard_normal((8, 2)).astype(np.float32)
    rpos = np.array([[0, 2, 5], [1, 3, 7]], dtype=np.int64)
    rope_node = helper.make_node("RotaryEmbedding", ["x", "cos", "sin", "pos"], ["y"])
    rope_g = helper.make_graph(
        [rope_node],
        "rope_2d_cache_pos",
        [
            helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 2, 3, 4]),
            helper.make_tensor_value_info("cos", TensorProto.FLOAT, [8, 2]),
            helper.make_tensor_value_info("sin", TensorProto.FLOAT, [8, 2]),
            helper.make_tensor_value_info("pos", TensorProto.INT64, [2, 3]),
        ],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, 2, 3, 4])],
    )
    rope_model = helper.make_model(rope_g, opset_imports=[helper.make_opsetid("", 23)])
    actual_r, expected_r = _run_onnx_model_both(rope_model, {"x": rx, "cos": rcos_2d, "sin": rsin_2d, "pos": rpos})
    np.testing.assert_allclose(actual_r[0], expected_r[0], rtol=1e-5, atol=1e-5)

    rcos_3d = rcos_2d[rpos]
    rsin_3d = rsin_2d[rpos]
    rope_g3 = helper.make_graph(
        [helper.make_node("RotaryEmbedding", ["x", "cos", "sin"], ["y"])],
        "rope_3d_cache_nopos",
        [
            helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 2, 3, 4]),
            helper.make_tensor_value_info("cos", TensorProto.FLOAT, [2, 3, 2]),
            helper.make_tensor_value_info("sin", TensorProto.FLOAT, [2, 3, 2]),
        ],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, 2, 3, 4])],
    )
    rope_m3 = helper.make_model(rope_g3, opset_imports=[helper.make_opsetid("", 23)])
    actual_r3, expected_r3 = _run_onnx_model_both(rope_m3, {"x": rx, "cos": rcos_3d, "sin": rsin_3d})
    np.testing.assert_allclose(actual_r3[0], expected_r3[0], rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize(
    "coord_mode,nearest_mode",
    [
        ("pytorch_half_pixel", "round_prefer_ceil"),
        ("half_pixel_symmetric", "round_prefer_floor"),
        ("half_pixel", "round_prefer_ceil"),
    ],
)
def test_resize_new_coord_and_nearest_modes_match_reference(coord_mode, nearest_mode):
    x = np.arange(16, dtype=np.float32).reshape(1, 1, 4, 4)
    scales = np.array([1.0, 1.0, 1.75, 1.75], dtype=np.float32)
    node = helper.make_node(
        "Resize",
        ["x", "", "scales"],
        ["y"],
        mode="nearest",
        coordinate_transformation_mode=coord_mode,
        nearest_mode=nearest_mode,
    )
    g = helper.make_graph(
        [node],
        "resize_modes",
        [
            helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 1, 4, 4]),
            helper.make_tensor_value_info("scales", TensorProto.FLOAT, [4]),
        ],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 1, 7, 7])],
    )
    model = helper.make_model(g, opset_imports=[helper.make_opsetid("", 19)])
    actual, expected = _run_onnx_model_both(model, {"x": x, "scales": scales})
    np.testing.assert_allclose(actual[0], expected[0], atol=1e-6)


def test_opset28_swiglu_and_spacetodepth_crd_and_range_stash_and_cast_options():
    rng = np.random.default_rng(123)

    a = rng.standard_normal((3, 5, 8)).astype(np.float32)
    b = rng.standard_normal((3, 5, 8)).astype(np.float32)
    swiglu_node = helper.make_node("SwiGLU", ["a", "b"], ["y"], alpha=1.35)
    swiglu_g = helper.make_graph(
        [swiglu_node],
        "swiglu_g",
        [
            helper.make_tensor_value_info("a", TensorProto.FLOAT, list(a.shape)),
            helper.make_tensor_value_info("b", TensorProto.FLOAT, list(b.shape)),
        ],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, list(a.shape))],
    )
    swiglu_m = helper.make_model(swiglu_g, opset_imports=[helper.make_opsetid("", 28)])
    act_s, exp_s = _run_onnx_model_both(swiglu_m, {"a": a, "b": b})
    np.testing.assert_allclose(act_s[0], exp_s[0], rtol=1e-6, atol=1e-6)

    with pytest.raises(ValueError):
        SwiGLU(["a", "b"], ["y"]).forward(Tensor(2, 4, dtype="float32"), Tensor(1, 4, dtype="float32"))
    with pytest.raises(ValueError):
        SwiGLU(["a", "b"], ["y"]).forward(Tensor(2, 4, dtype="float32"), Tensor(2, 4, dtype="float16"))

    s2d_x = np.arange(1 * 3 * 4 * 4, dtype=np.float32).reshape(1, 3, 4, 4)
    s2d_node = helper.make_node("SpaceToDepth", ["x"], ["y"], blocksize=2, mode="CRD")
    s2d_g = helper.make_graph(
        [s2d_node],
        "s2d_crd",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 3, 4, 4])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 12, 2, 2])],
    )
    s2d_m = helper.make_model(s2d_g, opset_imports=[helper.make_opsetid("", 28)])
    act_crd, exp_crd = _run_onnx_model_both(s2d_m, {"x": s2d_x})
    np.testing.assert_array_equal(act_crd[0], exp_crd[0])

    r_node = helper.make_node("Range", ["s", "l", "d"], ["y"], stash_type=TensorProto.FLOAT)
    r_g = helper.make_graph(
        [r_node],
        "range_27",
        [
            helper.make_tensor_value_info("s", TensorProto.FLOAT16, []),
            helper.make_tensor_value_info("l", TensorProto.FLOAT16, []),
            helper.make_tensor_value_info("d", TensorProto.FLOAT16, []),
        ],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT16, [None])],
    )
    r_m = helper.make_model(r_g, opset_imports=[helper.make_opsetid("", 27)])
    r_feeds = {
        "s": np.array(0.0, dtype=np.float16),
        "l": np.array(1.0, dtype=np.float16),
        "d": np.array(0.1, dtype=np.float16),
    }
    act_r, exp_r = _run_onnx_model_both(r_m, r_feeds)
    np.testing.assert_array_equal(act_r[0].view(np.uint16), exp_r[0].view(np.uint16))

    for rm in ("up", "down", "nearest"):
        for sat in (0, 1):
            cx = np.array([0.5, 1.25, 1.5, 1.75, 2.0, 3.5, 1e38, np.nan], dtype=np.float32)
            c_node = helper.make_node("Cast", ["x"], ["y"], to=TensorProto.FLOAT8E8M0, saturate=sat, round_mode=rm)
            c_g = helper.make_graph(
                [c_node],
                f"cast_e8m0_{rm}_{sat}",
                [helper.make_tensor_value_info("x", TensorProto.FLOAT, [8])],
                [helper.make_tensor_value_info("y", TensorProto.FLOAT8E8M0, [8])],
            )
            c_m = helper.make_model(c_g, opset_imports=[helper.make_opsetid("", 28)])
            act_c, exp_c = _run_onnx_model_both(c_m, {"x": cx})
            np.testing.assert_array_equal(act_c[0].view(np.uint8), exp_c[0].view(np.uint8))


@pytest.mark.parametrize("activation", ["none", "silu", "swish"])
@pytest.mark.parametrize("with_past", [False, True])
def test_opset27_causal_conv_with_state_matches_reference(activation, with_past):
    rng = np.random.default_rng(99)
    x = rng.standard_normal((2, 4, 7)).astype(np.float32)
    w = rng.standard_normal((4, 1, 3)).astype(np.float32)
    b = rng.standard_normal((4,)).astype(np.float32)
    inputs = ["x", "w", "b"]
    g_inputs = [
        helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 4, 7]),
        helper.make_tensor_value_info("w", TensorProto.FLOAT, [4, 1, 3]),
        helper.make_tensor_value_info("b", TensorProto.FLOAT, [4]),
    ]
    feeds = {"x": x, "w": w, "b": b}
    if with_past:
        past = rng.standard_normal((2, 4, 2)).astype(np.float32)
        inputs.append("past")
        g_inputs.append(helper.make_tensor_value_info("past", TensorProto.FLOAT, [2, 4, 2]))
        feeds["past"] = past

    node = helper.make_node("CausalConvWithState", inputs, ["y", "present"], activation=activation)
    g = helper.make_graph(
        [node],
        "causal_conv_g",
        g_inputs,
        [
            helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, 4, 7]),
            helper.make_tensor_value_info("present", TensorProto.FLOAT, [2, 4, 2]),
        ],
    )
    model = helper.make_model(g, opset_imports=[helper.make_opsetid("", 27)])
    actual, expected = _run_onnx_model_both(model, feeds)
    np.testing.assert_allclose(actual[0], expected[0], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(actual[1], expected[1], rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("rule", ["linear", "gated", "delta", "gated_delta"])
@pytest.mark.parametrize("decay_per_dim", [False, True])
def test_opset27_linear_attention_matches_reference(rule, decay_per_dim):
    rng = np.random.default_rng(2026)
    B, T, q_h, kv_h, d_k, d_v = 2, 5, 4, 2, 3, 4
    q = rng.standard_normal((B, T, q_h * d_k)).astype(np.float32) * 0.5
    k = rng.standard_normal((B, T, kv_h * d_k)).astype(np.float32) * 0.5
    v = rng.standard_normal((B, T, kv_h * d_v)).astype(np.float32) * 0.5
    past = rng.standard_normal((B, kv_h, d_k, d_v)).astype(np.float32) * 0.2

    gating = rule in ("gated", "gated_delta")
    delta_c = rule in ("delta", "gated_delta")
    if not gating and decay_per_dim:
        return

    inputs = ["q", "k", "v", "past"]
    g_inputs = [
        helper.make_tensor_value_info("q", TensorProto.FLOAT, list(q.shape)),
        helper.make_tensor_value_info("k", TensorProto.FLOAT, list(k.shape)),
        helper.make_tensor_value_info("v", TensorProto.FLOAT, list(v.shape)),
        helper.make_tensor_value_info("past", TensorProto.FLOAT, list(past.shape)),
    ]
    feeds = {"q": q, "k": k, "v": v, "past": past}

    if gating:
        dec_dim = kv_h * d_k if decay_per_dim else kv_h
        decay = -np.abs(rng.standard_normal((B, T, dec_dim)).astype(np.float32)) * 0.3
        inputs.append("decay")
        g_inputs.append(helper.make_tensor_value_info("decay", TensorProto.FLOAT, list(decay.shape)))
        feeds["decay"] = decay
    else:
        inputs.append("")

    if delta_c:
        beta = np.clip(rng.uniform(0.1, 0.9, size=(B, T, kv_h)).astype(np.float32), 0.0, 1.0)
        inputs.append("beta")
        g_inputs.append(helper.make_tensor_value_info("beta", TensorProto.FLOAT, list(beta.shape)))
        feeds["beta"] = beta

    node = helper.make_node(
        "LinearAttention",
        inputs,
        ["out", "present"],
        q_num_heads=q_h,
        kv_num_heads=kv_h,
        update_rule=rule,
    )
    g = helper.make_graph(
        [node],
        f"lin_att_{rule}",
        g_inputs,
        [
            helper.make_tensor_value_info("out", TensorProto.FLOAT, [B, T, q_h * d_v]),
            helper.make_tensor_value_info("present", TensorProto.FLOAT, [B, kv_h, d_k, d_v]),
        ],
    )
    model = helper.make_model(g, opset_imports=[helper.make_opsetid("", 27)])
    actual, expected = _run_onnx_model_both(model, feeds)
    np.testing.assert_allclose(actual[0], expected[0], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(actual[1], expected[1], rtol=1e-5, atol=1e-5)


def test_graph_visualization_balanced_records_and_optional_empty_slots(tmp_path, monkeypatch):
    recorded_nodes = []
    recorded_edges = []

    class InspectDigraph:
        def __init__(self, comment=None):
            self.comment = comment

        def attr(self, *_args, **_kwargs):
            pass

        def node(self, node_id, label="", **_kwargs):
            recorded_nodes.append((node_id, label))

        def edge(self, src, dst, **_kwargs):
            recorded_edges.append((src, dst))

        def render(self, file_path, format="svg", cleanup=True):
            out = f"{file_path}.{format}"
            with open(out, "w", encoding="utf-8") as fp:
                fp.write("<svg/>")
            return out

    monkeypatch.setattr(GraphVisualization, "Digraph", InspectDigraph)

    op1 = Resize(["x:0", "", "scales:0", ""], ["mid:0"], dtype="float32")
    op1.name = "Resize:node<0>|{a}"
    op1.parameters = {"values": {"tensor": Tensor_(1, 3, 8, 8, dtype="float32")}}
    op2 = RELU(["mid:0"], ["out:0"], dtype="float32")
    op2.name = "Relu:node>1"
    g = Graph([op1, op2], input_name=["x:0"], output_name=["out:0"], model_name="viz_audit")

    out_svg = GraphVisualization.GraphGenerate(g, "viz_audit", output_dir=tmp_path, raise_on_error=True)
    assert out_svg is not None

    for node_id, label in recorded_nodes:
        assert ":" not in node_id, f"Unsanitized port colon in node_id: {node_id}"
        if label.startswith("{"):
            unesc_open = sum(1 for idx, ch in enumerate(label) if ch == "{" and (idx == 0 or label[idx - 1] != "\\"))
            unesc_close = sum(1 for idx, ch in enumerate(label) if ch == "}" and (idx == 0 or label[idx - 1] != "\\"))
            assert unesc_open == 1 and unesc_close == 1, f"Broken record braces in label: {label}"

    assert all(node_id != "Input_" and node_id != "Input_unnamed_node" for node_id, _ in recorded_nodes)


def test_model_init_paras_low_precision_and_all_dtypes():
    g = helper.make_graph(
        [helper.make_node("Identity", ["x_bf16"], ["y_bf16"])],
        "init_paras_audit",
        [
            helper.make_tensor_value_info("x_bf16", TensorProto.BFLOAT16, [2, 3]),
            helper.make_tensor_value_info("x_fp8", TensorProto.FLOAT8E4M3FN, [4]),
            helper.make_tensor_value_info("x_i4", TensorProto.INT4, [5]),
            helper.make_tensor_value_info("x_u4", TensorProto.UINT4, [5]),
            helper.make_tensor_value_info("x_f4", TensorProto.FLOAT4E2M1, [4]),
            helper.make_tensor_value_info("x_str", TensorProto.STRING, [2]),
        ],
        [helper.make_tensor_value_info("y_bf16", TensorProto.BFLOAT16, [2, 3])],
    )
    model = helper.make_model(g, opset_imports=[helper.make_opsetid("", 23)])
    names, tensors = ONNXParasGen(model)
    assert len(names) == 6 and len(tensors) == 6
    assert tensors[0].dtype == "bfloat16" and tensors[0].data.dtype == np.uint16
    assert tensors[1].dtype == "float8_e4m3" and tensors[1].data.dtype == np.uint8
    assert tensors[2].dtype == "int4" and tensors[2].data.dtype == np.int8
    assert tensors[3].dtype == "uint4" and tensors[3].data.dtype == np.uint8
    assert tensors[4].dtype == "float4_e2m1" and tensors[4].data.dtype == np.uint8
    assert tensors[5].dtype == "string"


def test_group_norm_invalid_groups_no_sigfpe_and_split_opset18_num_outputs():
    x = Tensor(1, 4, 2, 2, dtype="float32", data=np.ones((1, 4, 2, 2), dtype=np.float32))
    s = Tensor(4, dtype="float32", data=np.ones((4,), dtype=np.float32))
    b = Tensor(4, dtype="float32", data=np.zeros((4,), dtype=np.float32))
    gn = GroupNormalization(["x", "s", "b"], ["y"], num_groups=0, dtype="float32")
    _ = gn.forward(x, s, b)

    sx = np.arange(7, dtype=np.float32)
    s_node = helper.make_node("Split", ["x"], ["y0", "y1", "y2"], axis=0, num_outputs=3)
    s_g = helper.make_graph(
        [s_node],
        "split_18",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [7])],
        [
            helper.make_tensor_value_info("y0", TensorProto.FLOAT, [3]),
            helper.make_tensor_value_info("y1", TensorProto.FLOAT, [3]),
            helper.make_tensor_value_info("y2", TensorProto.FLOAT, [1]),
        ],
    )
    s_m = helper.make_model(s_g, opset_imports=[helper.make_opsetid("", 18)])
    act_sp, exp_sp = _run_onnx_model_both(s_m, {"x": sx})
    for a_part, e_part in zip(act_sp, exp_sp):
        np.testing.assert_array_equal(a_part, e_part)
