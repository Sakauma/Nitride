import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
from onnx.reference import ReferenceEvaluator
import pytest

from nn import Graph, Tensor
from nn.ONNXImport import ONNXImport
from nn.optimizer import optimize_ops_ir
from nn.Operators import (
    ABS,
    ADD,
    BatchNormalization,
    Cast,
    Constant,
    Conv,
    Dropout,
    Flatten,
    Identity,
    MUL,
    MatMul,
    Neg,
    RELU,
    RandomUniform,
    Reshape,
    Squeeze,
    Transpose,
    Unsqueeze,
)


def test_transitive_constant_folding_and_overridable_safety():
    rng = np.random.default_rng(301)
    raw_w = rng.standard_normal((6, 4)).astype(np.float64)
    c_w = Constant([], ["w64"], value=raw_w, dtype="float64")
    c_scale = Constant([], ["sc"], value=np.array(0.25, dtype=np.float64), dtype="float64")
    c_shift = Constant([], ["sh"], value=np.array(-0.1, dtype=np.float64), dtype="float64")

    tr = Transpose(["w64"], ["wt64"], perm=[1, 0], dtype="float64")
    mul = MUL(["wt64", "sc"], ["w_scaled"], dtype="float64")
    add = ADD(["w_scaled", "sh"], ["w_shifted"], dtype="float64")
    cast = Cast(["w_shifted"], ["w_f32"], dtype="float32")
    mm = MatMul(["x", "w_f32"], ["y"], dtype="float32")

    ops = [c_w, c_scale, c_shift, tr, mul, add, cast, mm]
    g_opt = Graph(ops, ["x"], ["y"], optimize_ir=True)
    g_raw = Graph(ops, ["x"], ["y"], optimize_ir=False)

    assert len(g_opt.ops) == 8
    assert len(g_opt._compiled_steps) == 1
    assert len(g_raw._compiled_steps) == 5

    x = Tensor(3, 4, dtype="float32", data=rng.standard_normal((3, 4)).astype(np.float32))
    np.testing.assert_allclose(g_opt.forward(x).data, g_raw.forward(x).data, rtol=1e-6, atol=1e-6)

    ov = Constant([], ["ov_in"], value=np.array([2.0, 3.0], dtype=np.float32), dtype="float32")
    ov.is_initializer = True
    ov.is_overridable_initializer = True
    c2 = Constant([], ["c2"], value=np.array([10.0, 20.0], dtype=np.float32), dtype="float32")
    add_ov = ADD(["ov_in", "c2"], ["y_ov"], dtype="float32")
    g_ov = Graph([ov, c2, add_ov], ["ov_in"], ["y_ov"])
    np.testing.assert_allclose(g_ov.forward().data, np.array([12.0, 23.0], dtype=np.float32))
    override_t = Tensor(2, dtype="float32", data=np.array([-1.0, 5.0], dtype=np.float32))
    np.testing.assert_allclose(g_ov.forward(override_t).data, np.array([9.0, 25.0], dtype=np.float32))

    ru = RandomUniform([], ["rand_out"], shape=[2, 2], low=0.0, high=1.0, dtype="float32")
    g_rand = Graph([ru], [], ["rand_out"])
    assert len(g_rand._compiled_steps) == 1


@pytest.mark.parametrize("with_conv_bias,group,dtype", [(True, 1, "float32"), (False, 2, "float32"), (True, 1, "float64")])
def test_conv_batchnorm_static_fusion_and_branch_guard(with_conv_bias, group, dtype):
    rng = np.random.default_rng(402 + group)
    np_dt = np.float32 if dtype == "float32" else np.float64
    in_c, out_c = 4, 6
    x_arr = rng.standard_normal((2, in_c, 8, 9)).astype(np_dt)
    w_arr = rng.standard_normal((out_c, in_c // group, 3, 3)).astype(np_dt)
    b_arr = rng.standard_normal((out_c,)).astype(np_dt)
    s_arr = rng.uniform(0.5, 1.8, size=(out_c,)).astype(np_dt)
    bn_b_arr = rng.standard_normal((out_c,)).astype(np_dt)
    m_arr = rng.standard_normal((out_c,)).astype(np_dt)
    v_arr = rng.uniform(0.1, 2.0, size=(out_c,)).astype(np_dt)

    ops = [
        Constant([], ["w"], value=w_arr, dtype=dtype),
        Constant([], ["s"], value=s_arr, dtype=dtype),
        Constant([], ["bb"], value=bn_b_arr, dtype=dtype),
        Constant([], ["bm"], value=m_arr, dtype=dtype),
        Constant([], ["bv"], value=v_arr, dtype=dtype),
    ]
    conv_inputs = ["x", "w"]
    if with_conv_bias:
        ops.append(Constant([], ["cb"], value=b_arr, dtype=dtype))
        conv_inputs.append("cb")

    ops.extend([
        Conv(conv_inputs, ["conv_y"], pads=[1, 1, 1, 1], strides=[1, 1], dilations=[1, 1], group=group, dtype=dtype),
        BatchNormalization(["conv_y", "s", "bb", "bm", "bv"], ["bn_y"], epsilon=1e-5, dtype=dtype),
        RELU(["bn_y"], ["out"], dtype=dtype),
    ])

    g_fused = Graph(ops, ["x"], ["out"], optimize_ir=True)
    g_unfused = Graph(ops, ["x"], ["out"], optimize_ir=False)
    assert len(g_fused._compiled_steps) == 1
    assert any(op.__class__.__name__ == "FusedConvRelu" for op in g_fused._optimized_exec_ops)
    assert len(g_unfused._compiled_steps) == 3

    tx = Tensor(*x_arr.shape, dtype=dtype, data=x_arr)
    tol = 1e-5 if dtype == "float32" else 1e-11
    np.testing.assert_allclose(g_fused.forward(tx).data, g_unfused.forward(tx).data, rtol=tol, atol=tol)

    g_multi = Graph(ops, ["x"], ["conv_y", "out"], optimize_ir=True)
    assert len(g_multi._compiled_steps) == 3


def test_identity_cast_dropout_elimination_and_internal_shape_views(monkeypatch):
    rng = np.random.default_rng(503)
    x_arr = rng.standard_normal((2, 3, 4, 4)).astype(np.float32)

    c_shape = Constant([], ["shp"], value=np.array([2, 12, 1, 4], dtype=np.int64), dtype="int64")
    c_ratio = Constant([], ["rat"], value=np.array(0.3, dtype=np.float32), dtype="float32")
    c_train = Constant([], ["trn"], value=np.array(False, dtype=np.bool_), dtype="bool")
    c_sq = Constant([], ["sq_ax"], value=np.array([2], dtype=np.int64), dtype="int64")
    c_unsq = Constant([], ["unsq_ax"], value=np.array([1], dtype=np.int64), dtype="int64")

    ops = [
        c_shape,
        c_ratio,
        c_train,
        c_sq,
        c_unsq,
        RELU(["x"], ["r0"], dtype="float32"),
        Identity(["r0"], ["r1"], dtype="float32"),
        Cast(["r1"], ["r2"], dtype="float32"),
        Dropout(["r2", "rat", "trn"], ["r3"]),
        Reshape(["r3", "shp"], ["r4"], dtype="float32"),
        Squeeze(["r4", "sq_ax"], ["r5"], dtype="float32"),
        Unsqueeze(["r5", "unsq_ax"], ["r6"], dtype="float32"),
        Flatten(["r6"], ["r7"], axis=1, dtype="float32"),
        RELU(["r7"], ["r8"], dtype="float32"),
        Identity(["r8"], ["y"], dtype="float32"),
    ]

    g_opt = Graph(ops, ["x"], ["y"], optimize_ir=True)
    g_raw = Graph(ops, ["x"], ["y"], optimize_ir=False)
    assert len(g_opt._compiled_steps) == 6
    assert len(g_raw._compiled_steps) == 10

    lib = RELU._get_lib()
    called_c = []
    orig_flat = lib.flatten_forward
    orig_resh = lib.reshape_forward
    monkeypatch.setattr(lib, "flatten_forward", lambda *a: (called_c.append("flatten"), orig_flat(*a))[1])
    monkeypatch.setattr(lib, "reshape_forward", lambda *a: (called_c.append("reshape"), orig_resh(*a))[1])

    tx = Tensor(*x_arr.shape, dtype="float32", data=x_arr)
    y_opt = g_opt.forward(tx)
    assert called_c == []

    monkeypatch.undo()
    y_raw = g_raw.forward(tx)
    np.testing.assert_allclose(y_opt.data, y_raw.data, rtol=1e-6, atol=1e-6)


def test_explicit_graph_optimize_and_onnx_import_optimize_flag():
    rng = np.random.default_rng(604)
    w_conv = rng.standard_normal((4, 3, 3, 3)).astype(np.float32)
    b_conv = rng.standard_normal((4,)).astype(np.float32)
    bn_s = rng.uniform(0.6, 1.4, size=(4,)).astype(np.float32)
    bn_b = rng.standard_normal((4,)).astype(np.float32)
    bn_m = rng.standard_normal((4,)).astype(np.float32)
    bn_v = rng.uniform(0.2, 1.5, size=(4,)).astype(np.float32)
    w_fc_t = rng.standard_normal((5, 64)).astype(np.float32)

    initializers = [
        numpy_helper.from_array(w_conv, name="w_conv"),
        numpy_helper.from_array(b_conv, name="b_conv"),
        numpy_helper.from_array(bn_s, name="bn_s"),
        numpy_helper.from_array(bn_b, name="bn_b"),
        numpy_helper.from_array(bn_m, name="bn_m"),
        numpy_helper.from_array(bn_v, name="bn_v"),
        numpy_helper.from_array(w_fc_t, name="w_fc_t"),
    ]
    nodes = [
        helper.make_node("Conv", ["x", "w_conv", "b_conv"], ["c1"], pads=[1, 1, 1, 1]),
        helper.make_node("BatchNormalization", ["c1", "bn_s", "bn_b", "bn_m", "bn_v"], ["bn1"], epsilon=1e-5),
        helper.make_node("Identity", ["bn1"], ["id1"]),
        helper.make_node("Relu", ["id1"], ["r1"]),
        helper.make_node("Flatten", ["r1"], ["flat"], axis=1),
        helper.make_node("Transpose", ["w_fc_t"], ["w_fc"], perm=[1, 0]),
        helper.make_node("MatMul", ["flat", "w_fc"], ["logits"]),
        helper.make_node("Identity", ["logits"], ["y"]),
    ]
    graph_proto = helper.make_graph(
        nodes,
        "opt_test",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 3, 4, 4])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, 5])],
        initializer=initializers,
    )
    model = helper.make_model(graph_proto, opset_imports=[helper.make_opsetid("", 17)])
    onnx.checker.check_model(model)

    raw_ops = ONNXImport(model, strict=True, optimize=False)
    opt_ops = ONNXImport(model, strict=True, optimize=True)
    assert len(raw_ops) == 15
    assert len(opt_ops) == 6
    opt_types = [op.__class__.__name__ for op in opt_ops]
    assert "FusedConvRelu" in opt_types
    assert "BatchNormalization" not in opt_types
    assert "Identity" not in opt_types
    assert "Transpose" not in opt_types

    g1 = Graph(raw_ops, ["x"], ["y"]).optimize()
    assert len(g1.ops) == 6

    g2 = Graph(opt_ops, ["x"], ["y"])
    x_in = rng.standard_normal((2, 3, 4, 4)).astype(np.float32)
    ref_out = ReferenceEvaluator(model).run(None, {"x": x_in})[0]
    tx = Tensor(2, 3, 4, 4, dtype="float32", data=x_in)
    np.testing.assert_allclose(g1.forward(tx).data, ref_out, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(g2.forward(tx).data, ref_out, rtol=1e-5, atol=1e-5)


def _assert_edges_defined(opt_ops, inputs, outputs):
    produced = set(inputs)
    for op in opt_ops:
        for edge in op.inputs:
            if edge:
                assert edge in produced, f"{op.__class__.__name__} reads undefined edge {edge!r}"
        produced.update(o for o in op.outputs if o)
    for name in outputs:
        assert name in produced, f"graph output {name!r} is not produced"


def _run_both(ops_factory, outputs, x):
    g_raw = Graph(ops_factory(), ["x"], outputs, optimize_ir=False)
    g_opt = Graph(ops_factory(), ["x"], outputs, optimize_ir=True)
    raw = g_raw.forward(x)
    opt = g_opt.forward(x)
    raw = raw if isinstance(raw, (list, tuple)) else [raw]
    opt = opt if isinstance(opt, (list, tuple)) else [opt]
    assert len(raw) == len(opt) == len(outputs)
    for r, o in zip(raw, opt):
        np.testing.assert_array_equal(np.asarray(o.data), np.asarray(r.data))
    return [np.asarray(o.data) for o in opt]


@pytest.mark.parametrize("tail_cls", [ABS, Neg])
@pytest.mark.parametrize("outputs", [["y", "z"], ["z", "y"]])
def test_identity_chain_fanout_keeps_edges_and_output_order(tail_cls, outputs):
    """BUG-05: Relu(x)->s; Identity(s)->a; Identity(a)->y; tail(a)->z must not dangle on 's'."""

    def ops():
        return [
            RELU(["x"], ["s"], dtype="float32"),
            Identity(["s"], ["a"], dtype="float32"),
            Identity(["a"], ["y"], dtype="float32"),
            tail_cls(["a"], ["z"], dtype="float32"),
        ]

    x_arr = np.array([-4.0, 2.0, -3.0, 7.0], dtype=np.float32)
    relu = np.maximum(x_arr, 0.0)
    expected = {"y": relu, "z": np.abs(relu) if tail_cls is ABS else -relu}

    opt_ops = optimize_ops_ir(ops(), ["x"], outputs)
    _assert_edges_defined(opt_ops, ["x"], outputs)
    # Fan-out on 's': the output Identity must be kept, and the producer must not be renamed away from 's'.
    assert [op.__class__.__name__ for op in opt_ops].count("Identity") == 1
    relu_op = next(op for op in opt_ops if op.__class__.__name__ == "RELU")
    assert relu_op.outputs == ["s"]

    got = _run_both(ops, outputs, Tensor(4, dtype="float32", data=x_arr))
    for name, arr in zip(outputs, got):
        np.testing.assert_array_equal(arr, expected[name])


def test_identity_two_level_chain_and_pre_consumer_fanout():
    x_arr = np.array([-1.5, 0.5, 3.0], dtype=np.float32)
    relu = np.maximum(x_arr, 0.0)

    def chain_ops():
        return [
            RELU(["x"], ["s"], dtype="float32"),
            Identity(["s"], ["a"], dtype="float32"),
            Identity(["a"], ["b"], dtype="float32"),
            Identity(["b"], ["y"], dtype="float32"),
            Neg(["b"], ["z"], dtype="float32"),
        ]

    opt_chain = optimize_ops_ir(chain_ops(), ["x"], ["y", "z"])
    _assert_edges_defined(opt_chain, ["x"], ["y", "z"])
    y, z = _run_both(chain_ops, ["y", "z"], Tensor(3, dtype="float32", data=x_arr))
    np.testing.assert_array_equal(y, relu)
    np.testing.assert_array_equal(z, -relu)

    def pre_ops():
        return [
            RELU(["x"], ["s"], dtype="float32"),
            Neg(["s"], ["z"], dtype="float32"),
            Identity(["s"], ["y"], dtype="float32"),
        ]

    opt_pre = optimize_ops_ir(pre_ops(), ["x"], ["y", "z"])
    _assert_edges_defined(opt_pre, ["x"], ["y", "z"])
    y, z = _run_both(pre_ops, ["y", "z"], Tensor(3, dtype="float32", data=x_arr))
    np.testing.assert_array_equal(y, relu)
    np.testing.assert_array_equal(z, -relu)


def test_identity_single_consumer_chain_is_still_eliminated():
    x_arr = np.array([-2.0, 1.0, 4.0], dtype=np.float32)

    def ops():
        return [
            RELU(["x"], ["s"], dtype="float32"),
            Identity(["s"], ["a"], dtype="float32"),
            Identity(["a"], ["y"], dtype="float32"),
        ]

    opt_ops = optimize_ops_ir(ops(), ["x"], ["y"])
    _assert_edges_defined(opt_ops, ["x"], ["y"])
    assert [op.__class__.__name__ for op in opt_ops] == ["RELU"]
    assert opt_ops[0].outputs == ["y"]
    (y,) = _run_both(ops, ["y"], Tensor(3, dtype="float32", data=x_arr))
    np.testing.assert_array_equal(y, np.maximum(x_arr, 0.0))
