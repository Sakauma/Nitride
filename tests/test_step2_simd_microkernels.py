import numpy as np
import onnx
from onnx import TensorProto, helper
from onnx.reference import ReferenceEvaluator
import pytest

from nn import Tensor
from nn.Operators import (
    ADD,
    BatchNormalization,
    Conv,
    DIV,
    Gather,
    Gemm,
    GlobalAveragePool,
    LayerNormalization,
    LogSoftmax,
    MUL,
    MatMul,
    MaxPool,
    RELU,
    RMSNormalization,
    ReduceMean,
    ReduceSum,
    SUB,
    Softmax,
    Transpose,
)


@pytest.mark.parametrize(
    "m,k,n,dtype",
    [
        (1, 1, 1, "float32"),
        (3, 17, 7, "float32"),
        (4, 128, 32, "float32"),
        (5, 131, 33, "float32"),
        (33, 65, 67, "float32"),
        (19, 0, 11, "float32"),
        (5, 67, 19, "float64"),
        (35, 70, 34, "float64"),
    ],
)
def test_matmul_microkernel_edge_shapes_parity(m, k, n, dtype):
    rng = np.random.default_rng(100 + m * 31 + k * 7 + n)
    np_dt = np.float32 if dtype == "float32" else np.float64
    a = rng.standard_normal((m, k)).astype(np_dt)
    b = rng.standard_normal((k, n)).astype(np_dt)
    out = MatMul(["a", "b"], ["y"], dtype=dtype).forward(
        Tensor(m, k, dtype=dtype, data=a),
        Tensor(k, n, dtype=dtype, data=b),
    )["tensor"].data
    expected = np.matmul(a, b)
    tol = 1e-5 if dtype == "float32" else 1e-11
    np.testing.assert_allclose(out, expected, rtol=tol, atol=tol)


@pytest.mark.parametrize("trans_a,trans_b", [(0, 0), (0, 1), (1, 0), (1, 1)])
@pytest.mark.parametrize("bias_kind", ["none", "1d", "2d_row", "scalar"])
def test_gemm_microkernel_variants_parity(trans_a, trans_b, bias_kind):
    rng = np.random.default_rng(2026 + trans_a * 3 + trans_b)
    m, k, n = 19, 37, 35
    a_shape = (k, m) if trans_a else (m, k)
    b_shape = (n, k) if trans_b else (k, n)
    a = rng.standard_normal(a_shape).astype(np.float32)
    b = rng.standard_normal(b_shape).astype(np.float32)

    inputs = ["a", "b"]
    vi = [
        helper.make_tensor_value_info("a", TensorProto.FLOAT, list(a_shape)),
        helper.make_tensor_value_info("b", TensorProto.FLOAT, list(b_shape)),
    ]
    feeds = {"a": a, "b": b}
    c_tensor = None
    if bias_kind != "none":
        if bias_kind == "1d":
            c = rng.standard_normal((n,)).astype(np.float32)
        elif bias_kind == "2d_row":
            c = rng.standard_normal((1, n)).astype(np.float32)
        else:
            c = np.array([1.25], dtype=np.float32)
        inputs.append("c")
        vi.append(helper.make_tensor_value_info("c", TensorProto.FLOAT, list(c.shape)))
        feeds["c"] = c
        c_tensor = Tensor(*c.shape, dtype="float32", data=c)

    alpha, beta = 0.75, -1.25
    node = helper.make_node("Gemm", inputs, ["y"], alpha=alpha, beta=beta, transA=trans_a, transB=trans_b)
    model = helper.make_model(
        helper.make_graph([node], "g", vi, [helper.make_tensor_value_info("y", TensorProto.FLOAT, [m, n])]),
        opset_imports=[helper.make_opsetid("", 17)],
    )
    ref = ReferenceEvaluator(model).run(None, feeds)[0]

    op = Gemm(inputs, ["y"], alpha=alpha, beta=beta, transA=trans_a, transB=trans_b, dtype="float32")
    ta = Tensor(*a.shape, dtype="float32", data=a)
    tb = Tensor(*b.shape, dtype="float32", data=b)
    got = op.forward(ta, tb, c_tensor)["tensor"].data if c_tensor is not None else op.forward(ta, tb)["tensor"].data
    np.testing.assert_allclose(got, ref, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize(
    "in_c,out_c,group,strides,dilations,pads,with_bias",
    [
        (3, 1, 1, [1, 1], [1, 1], [1, 1, 1, 1], True),
        (3, 5, 1, [1, 1], [1, 1], [0, 2, 1, 3], True),
        (4, 8, 2, [1, 1], [2, 2], [2, 2, 2, 2], False),
        (6, 6, 6, [2, 3], [1, 1], [1, 0, 2, 1], True),
        (6, 14, 2, [2, 2], [2, 1], [1, 2, 1, 0], True),
    ],
)
def test_conv2d_oc4_microkernel_parity(in_c, out_c, group, strides, dilations, pads, with_bias):
    rng = np.random.default_rng(77 + in_c + out_c * 5 + group)
    x = rng.standard_normal((2, in_c, 13, 17)).astype(np.float32)
    w = rng.standard_normal((out_c, in_c // group, 3, 3)).astype(np.float32)
    b = rng.standard_normal((out_c,)).astype(np.float32) if with_bias else None

    in_names = ["x", "w"] + (["b"] if with_bias else [])
    vi = [
        helper.make_tensor_value_info("x", TensorProto.FLOAT, list(x.shape)),
        helper.make_tensor_value_info("w", TensorProto.FLOAT, list(w.shape)),
    ]
    feeds = {"x": x, "w": w}
    if with_bias:
        vi.append(helper.make_tensor_value_info("b", TensorProto.FLOAT, list(b.shape)))
        feeds["b"] = b

    node = helper.make_node("Conv", in_names, ["y"], pads=pads, strides=strides, dilations=dilations, group=group)
    model = helper.make_model(
        helper.make_graph([node], "g", vi, [helper.make_tensor_value_info("y", TensorProto.FLOAT, None)]),
        opset_imports=[helper.make_opsetid("", 17)],
    )
    ref = ReferenceEvaluator(model).run(None, feeds)[0]

    op = Conv(in_names, ["y"], pads=pads, strides=strides, dilations=dilations, group=group, dtype="float32")
    got = op.forward(
        Tensor(*x.shape, dtype="float32", data=x),
        Tensor(*w.shape, dtype="float32", data=w),
        None if b is None else Tensor(*b.shape, dtype="float32", data=b),
    )["tensor"].data
    np.testing.assert_allclose(got, ref, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("inner_dim", [1, 7, 15, 16, 17, 31, 32, 65, 257])
def test_softmax_and_log_softmax_16lane_simd_parity_and_nonfinite(inner_dim):
    rng = np.random.default_rng(500 + inner_dim)
    x = (rng.standard_normal((11, inner_dim)) * 12.0).astype(np.float32)
    x[0, 0] = -100.0
    if inner_dim > 2:
        x[1, 1] = -np.inf
        x[2, :] = 10000.0 + np.arange(inner_dim, dtype=np.float32) * 0.1

    sm_node = helper.make_node("Softmax", ["x"], ["y"], axis=-1)
    sm_model = helper.make_model(
        helper.make_graph(
            [sm_node],
            "g",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, list(x.shape))],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, list(x.shape))],
        ),
        opset_imports=[helper.make_opsetid("", 17)],
    )
    ref_sm = ReferenceEvaluator(sm_model).run(None, {"x": x})[0]
    got_sm_main = Softmax(["x"], ["y"], axis=-1, dtype="float32").forward(Tensor(*x.shape, dtype="float32", data=x))["tensor"].data
    np.testing.assert_allclose(got_sm_main, ref_sm, rtol=1e-5, atol=1e-6)

    x64 = x.astype(np.float64)
    m64 = np.max(x64, axis=-1, keepdims=True)
    ref_lsm = ((x64 - m64) - np.log(np.sum(np.exp(x64 - m64), axis=-1, keepdims=True))).astype(np.float32)
    got_lsm_main = LogSoftmax(["x"], ["y"], axis=-1, dtype="float32").forward(Tensor(*x.shape, dtype="float32", data=x))["tensor"].data
    np.testing.assert_allclose(got_lsm_main, ref_lsm, rtol=1e-5, atol=1e-5)

    special = np.array(
        [
            [-np.inf, -np.inf, -np.inf, -np.inf],
            [1.0, np.nan, 2.0, 3.0],
            [0.0, np.inf, 1.0, 2.0],
        ],
        dtype=np.float32,
    )
    got_sm = Softmax(["x"], ["y"], axis=-1, dtype="float32").forward(Tensor(3, 4, dtype="float32", data=special))["tensor"].data
    assert np.all(np.isnan(got_sm))
    got_lsm = LogSoftmax(["x"], ["y"], axis=-1, dtype="float32").forward(Tensor(3, 4, dtype="float32", data=special))["tensor"].data
    assert np.all(np.isnan(got_lsm))


@pytest.mark.parametrize("shape,axis", [((13, 37), 1), ((7, 29, 35), 1), ((5, 19, 3), 1)])
def test_reduce_sum_and_mean_simd_parity(shape, axis):
    rng = np.random.default_rng(900 + axis)
    x = rng.standard_normal(shape).astype(np.float32)
    tx = Tensor(*shape, dtype="float32", data=x)
    got_sum = ReduceSum(["x"], ["y"], axes=[axis], keepdims=0, dtype="float32").forward(tx)["tensor"].data
    got_mean = ReduceMean(["x"], ["y"], axes=[axis], keepdims=0, dtype="float32").forward(tx)["tensor"].data
    np.testing.assert_allclose(got_sum, np.sum(x, axis=axis), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(got_mean, np.mean(x, axis=axis), rtol=1e-5, atol=1e-5)


def test_norm_pool_gather_transpose_elementwise_fastpaths():
    rng = np.random.default_rng(4242)

    a_big = rng.standard_normal((257, 263)).astype(np.float32)
    b_big = rng.standard_normal((257, 263)).astype(np.float32) + 2.0
    ta, tb = Tensor(*a_big.shape, dtype="float32", data=a_big), Tensor(*b_big.shape, dtype="float32", data=b_big)
    np.testing.assert_allclose(ADD(["a", "b"], ["y"], dtype="float32").forward(ta, tb)["tensor"].data, a_big + b_big, rtol=1e-6)
    np.testing.assert_allclose(SUB(["a", "b"], ["y"], dtype="float32").forward(ta, tb)["tensor"].data, a_big - b_big, rtol=1e-6)
    np.testing.assert_allclose(MUL(["a", "b"], ["y"], dtype="float32").forward(ta, tb)["tensor"].data, a_big * b_big, rtol=1e-6)
    np.testing.assert_allclose(DIV(["a", "b"], ["y"], dtype="float32").forward(ta, tb)["tensor"].data, a_big / b_big, rtol=1e-6)
    np.testing.assert_allclose(RELU(["a"], ["y"], dtype="float32").forward(ta)["tensor"].data, np.maximum(a_big, 0.0), rtol=1e-6)

    for ch in (12, 300):
        x_bn = rng.standard_normal((2, ch, 5, 7)).astype(np.float32)
        s_bn = rng.uniform(0.5, 1.5, size=(ch,)).astype(np.float32)
        b_bn = rng.standard_normal((ch,)).astype(np.float32)
        m_bn = rng.standard_normal((ch,)).astype(np.float32)
        v_bn = rng.uniform(0.2, 2.0, size=(ch,)).astype(np.float32)
        got_bn = BatchNormalization(["x", "s", "b", "m", "v"], ["y"], epsilon=1e-5, dtype="float32").forward(
            Tensor(*x_bn.shape, dtype="float32", data=x_bn),
            Tensor(ch, dtype="float32", data=s_bn),
            Tensor(ch, dtype="float32", data=b_bn),
            Tensor(ch, dtype="float32", data=m_bn),
            Tensor(ch, dtype="float32", data=v_bn),
        )["tensor"].data
        ref_bn = (x_bn - m_bn[None, :, None, None]) / np.sqrt(v_bn[None, :, None, None] + 1e-5) * s_bn[None, :, None, None] + b_bn[None, :, None, None]
        np.testing.assert_allclose(got_bn, ref_bn, rtol=1e-5, atol=1e-5)

    x_ln = rng.standard_normal((5, 37)).astype(np.float32)
    s_ln = rng.uniform(0.5, 1.5, size=(37,)).astype(np.float32)
    b_ln = rng.standard_normal((37,)).astype(np.float32)
    got_ln = LayerNormalization(["x", "s", "b"], ["y"], axis=-1, epsilon=1e-5, dtype="float32").forward(
        Tensor(5, 37, dtype="float32", data=x_ln),
        Tensor(37, dtype="float32", data=s_ln),
        Tensor(37, dtype="float32", data=b_ln),
    )["tensor"].data
    mean_ln = x_ln.mean(axis=-1, keepdims=True)
    var_ln = ((x_ln - mean_ln) ** 2).mean(axis=-1, keepdims=True)
    np.testing.assert_allclose(got_ln, (x_ln - mean_ln) / np.sqrt(var_ln + 1e-5) * s_ln + b_ln, rtol=1e-5, atol=1e-5)

    got_rms = RMSNormalization(["x", "s"], ["y"], axis=-1, epsilon=1e-5, dtype="float32").forward(
        Tensor(5, 37, dtype="float32", data=x_ln),
        Tensor(37, dtype="float32", data=s_ln),
    )["tensor"].data
    ref_rms = x_ln / np.sqrt(np.mean(x_ln * x_ln, axis=-1, keepdims=True) + 1e-5) * s_ln
    np.testing.assert_allclose(got_rms, ref_rms, rtol=1e-5, atol=1e-5)

    x_pool = rng.standard_normal((2, 3, 9, 11)).astype(np.float32)
    got_gap = GlobalAveragePool(["x"], ["y"], dtype="float32").forward(Tensor(*x_pool.shape, dtype="float32", data=x_pool))["tensor"].data
    np.testing.assert_allclose(got_gap, x_pool.mean(axis=(2, 3), keepdims=True), rtol=1e-5, atol=1e-5)

    x_pool_nan = x_pool.copy()
    x_pool_nan[0, 0, 0, 0] = np.nan
    got_mp = MaxPool(["x"], ["y"], kernel_shape=[2, 2], pads=[0, 0, 0, 0], strides=[2, 2], dtype="float32").forward(
        Tensor(*x_pool_nan.shape, dtype="float32", data=x_pool_nan)
    )["tensor"].data
    assert np.isnan(got_mp[0, 0, 0, 0])

    table = rng.standard_normal((19, 11)).astype(np.float32)
    idx = np.array([[0, -1, 5], [3, -2, 18]], dtype=np.int32)
    got_g = Gather(["d", "i"], ["y"], axis=0, dtype="float32").forward(
        Tensor(19, 11, dtype="float32", data=table),
        Tensor(2, 3, dtype="int32", data=idx),
    )["tensor"].data
    np.testing.assert_array_equal(got_g, np.take(table, idx, axis=0))

    x_tr = rng.standard_normal((3, 35, 47)).astype(np.float32)
    got_tr = Transpose(["x"], ["y"], perm=[0, 2, 1], dtype="float32").forward(
        Tensor(3, 35, 47, dtype="float32", data=x_tr)
    )["tensor"].data
    np.testing.assert_array_equal(got_tr, np.transpose(x_tr, (0, 2, 1)))
