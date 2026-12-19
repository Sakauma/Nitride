import contextlib
import io
import ml_dtypes
import numpy as np
import pytest
from onnx import TensorProto, helper
from onnx.reference import ReferenceEvaluator

import nn
from nn import Graph, Tensor
from nn.ONNXImport import ONNXImport
from nn.Operators import LayerNormalization


DTYPE_TO_ML = {
    TensorProto.FLOAT: np.float32,
    TensorProto.DOUBLE: np.float64,
    TensorProto.FLOAT16: np.float16,
    TensorProto.BFLOAT16: ml_dtypes.bfloat16,
    TensorProto.FLOAT8E4M3FN: ml_dtypes.float8_e4m3fn,
    TensorProto.FLOAT8E5M2: ml_dtypes.float8_e5m2,
    TensorProto.FLOAT4E2M1: ml_dtypes.float4_e2m1fn,
    TensorProto.FLOAT8E8M0: ml_dtypes.float8_e8m0fnu,
    TensorProto.INT8: np.int8,
    TensorProto.INT16: np.int16,
    TensorProto.INT32: np.int32,
    TensorProto.INT64: np.int64,
    TensorProto.UINT8: np.uint8,
    TensorProto.UINT16: np.uint16,
    TensorProto.UINT32: np.uint32,
    TensorProto.UINT64: np.uint64,
    TensorProto.INT4: ml_dtypes.int4,
    TensorProto.UINT4: ml_dtypes.uint4,
    TensorProto.INT2: ml_dtypes.int2,
    TensorProto.UINT2: ml_dtypes.uint2,
    TensorProto.BOOL: np.bool_,
    TensorProto.COMPLEX64: np.complex64,
    TensorProto.COMPLEX128: np.complex128,
}


def _sample(tp, shape, kind="general", seed=0):
    rng = np.random.default_rng(seed)
    dt = DTYPE_TO_ML[tp]
    if tp == TensorProto.BOOL:
        return rng.integers(0, 2, size=shape).astype(np.bool_)
    if tp in (TensorProto.COMPLEX64, TensorProto.COMPLEX128):
        return (rng.uniform(-2.0, 2.0, size=shape) + 1j * rng.uniform(-2.0, 2.0, size=shape)).astype(dt)
    if tp in (
        TensorProto.FLOAT,
        TensorProto.DOUBLE,
        TensorProto.FLOAT16,
        TensorProto.BFLOAT16,
        TensorProto.FLOAT8E4M3FN,
        TensorProto.FLOAT8E5M2,
        TensorProto.FLOAT4E2M1,
    ):
        lo, hi = (0.25, 2.5) if kind == "pos" else (-0.85, 0.85) if kind == "unit" else (-2.5, 2.5)
        raw = rng.uniform(lo, hi, size=shape)
        return raw.astype(np.float64 if tp == TensorProto.DOUBLE else np.float32).astype(dt)
    if tp in (TensorProto.UINT2, TensorProto.UINT4, TensorProto.UINT8, TensorProto.UINT16, TensorProto.UINT32, TensorProto.UINT64):
        hi = 3 if tp == TensorProto.UINT2 else 7 if tp == TensorProto.UINT4 else 6
        lo = 1 if kind == "pos" else 0
        return rng.integers(lo, hi + 1, size=shape).astype(np.uint64).astype(dt)
    lo, hi = (1, 1) if (tp == TensorProto.INT2 and kind == "pos") else (-2, 1) if tp == TensorProto.INT2 else (1, 5) if kind == "pos" else (-5, 5)
    return rng.integers(lo, hi + 1, size=shape).astype(np.int64).astype(dt)


def _eval_both(model, feeds):
    ref = ReferenceEvaluator(model).run(None, feeds)
    with contextlib.redirect_stdout(io.StringIO()):
        ops = ONNXImport(model, strict=True)
    init_names = {init.name for init in model.graph.initializer}
    in_names = [i.name for i in model.graph.input if i.name not in init_names or i.name in feeds]
    out_names = [o.name for o in model.graph.output]
    g = Graph(ops, in_names, out_names)
    t_ins = []
    for info in model.graph.input:
        if info.name in in_names:
            dt_str = nn.onnx_dtype_mapping[info.type.tensor_type.elem_type]
            st = nn.normalize_onnx_array_to_storage(feeds[info.name], dt_str)
            t_ins.append(Tensor(*st.shape, dtype=dt_str, data=st))
    with contextlib.redirect_stdout(io.StringIO()):
        act = g.forward(*t_ins)
    if not isinstance(act, (list, tuple)):
        act = [act]
    return [nn.storage_to_onnx_array(t.data, t.dtype) for t in act], ref


def _assert_match(a, b, tp):
    assert a.shape == b.shape
    if tp == TensorProto.STRING:
        np.testing.assert_array_equal(a.astype(str), b.astype(str))
    elif tp == TensorProto.BOOL:
        np.testing.assert_array_equal(a.astype(bool), b.astype(bool))
    elif tp in (TensorProto.COMPLEX64, TensorProto.COMPLEX128):
        tol = 1e-4 if tp == TensorProto.COMPLEX64 else 1e-9
        np.testing.assert_allclose(a, b, rtol=tol, atol=tol, equal_nan=True)
    elif tp in (TensorProto.FLOAT16, TensorProto.BFLOAT16):
        np.testing.assert_allclose(a.astype(np.float32), b.astype(np.float32), rtol=2e-2, atol=2e-2, equal_nan=True)
    elif tp in (TensorProto.FLOAT8E4M3FN, TensorProto.FLOAT8E5M2, TensorProto.FLOAT4E2M1, TensorProto.FLOAT8E8M0):
        np.testing.assert_allclose(a.astype(np.float32), b.astype(np.float32), rtol=2e-1, atol=2.5e-1, equal_nan=True)
    elif tp == TensorProto.FLOAT:
        np.testing.assert_allclose(a, b, rtol=1e-4, atol=1e-4, equal_nan=True)
    elif tp == TensorProto.DOUBLE:
        np.testing.assert_allclose(a, b, rtol=1e-9, atol=1e-9, equal_nan=True)
    else:
        np.testing.assert_array_equal(a.astype(np.float64), b.astype(np.float64))


@pytest.mark.parametrize("tx", [TensorProto.FLOAT, TensorProto.FLOAT16, TensorProto.INT32, TensorProto.INT64])
@pytest.mark.parametrize("ty", [TensorProto.FLOAT, TensorProto.FLOAT16, TensorProto.BFLOAT16, TensorProto.DOUBLE, TensorProto.INT32, TensorProto.UINT8])
def test_mixed_precision_pow_and_integer_truncation(tx, ty):
    x = _sample(tx, (2, 3), kind="pos", seed=11)
    y = _sample(ty, (1, 3), kind="pos", seed=12)
    m = helper.make_model(
        helper.make_graph(
            [helper.make_node("Pow", ["x", "y"], ["z"])],
            "g",
            [helper.make_tensor_value_info("x", tx, [2, 3]), helper.make_tensor_value_info("y", ty, [1, 3])],
            [helper.make_tensor_value_info("z", tx, [2, 3])],
        ),
        opset_imports=[helper.make_opsetid("", 28)],
    )
    act, ref = _eval_both(m, {"x": x, "y": y})
    _assert_match(act[0], ref[0], tx)


def test_shrink_integer_truncation_and_selu_double_precision_and_subbyte_cast():
    for tp in (TensorProto.INT8, TensorProto.INT32, TensorProto.INT64, TensorProto.UINT8, TensorProto.UINT32, TensorProto.UINT64):
        xs = _sample(tp, (2, 3), seed=15)
        m = helper.make_model(
            helper.make_graph(
                [helper.make_node("Shrink", ["x"], ["y"], bias=0.2, lambd=0.5)],
                "g",
                [helper.make_tensor_value_info("x", tp, [2, 3])],
                [helper.make_tensor_value_info("y", tp, [2, 3])],
            ),
            opset_imports=[helper.make_opsetid("", 28)],
        )
        act, ref = _eval_both(m, {"x": xs})
        _assert_match(act[0], ref[0], tp)

    xd = _sample(TensorProto.DOUBLE, (2, 3), seed=17)
    ms = helper.make_model(
        helper.make_graph(
            [helper.make_node("Selu", ["x"], ["y"])],
            "g",
            [helper.make_tensor_value_info("x", TensorProto.DOUBLE, [2, 3])],
            [helper.make_tensor_value_info("y", TensorProto.DOUBLE, [2, 3])],
        ),
        opset_imports=[helper.make_opsetid("", 28)],
    )
    act_s, ref_s = _eval_both(ms, {"x": xd})
    _assert_match(act_s[0], ref_s[0], TensorProto.DOUBLE)

    for st in (TensorProto.FLOAT, TensorProto.FLOAT16, TensorProto.BFLOAT16, TensorProto.INT32):
        xc = _sample(st, (2, 4), seed=19)
        for dt in (TensorProto.INT2, TensorProto.UINT2, TensorProto.INT4, TensorProto.UINT4):
            mc = helper.make_model(
                helper.make_graph(
                    [helper.make_node("Cast", ["x"], ["y"], to=dt)],
                    "g",
                    [helper.make_tensor_value_info("x", st, [2, 4])],
                    [helper.make_tensor_value_info("y", dt, [2, 4])],
                ),
                opset_imports=[helper.make_opsetid("", 28)],
            )
            act_c, ref_c = _eval_both(mc, {"x": xc})
            _assert_match(act_c[0], ref_c[0], dt)


@pytest.mark.parametrize("tp_x", [TensorProto.FLOAT, TensorProto.FLOAT16, TensorProto.BFLOAT16])
@pytest.mark.parametrize("tp_s", [TensorProto.FLOAT, TensorProto.FLOAT16, TensorProto.BFLOAT16])
def test_mixed_precision_normalizations_and_linear_attention(tp_x, tp_s):
    x4 = _sample(tp_x, (2, 3, 2, 2), kind="unit", seed=21)
    sb = _sample(tp_s, (3,), kind="pos", seed=22)
    bb = _sample(tp_s, (3,), kind="unit", seed=23)
    mn = _sample(TensorProto.FLOAT, (3,), kind="unit", seed=24)
    vr = _sample(TensorProto.FLOAT, (3,), kind="pos", seed=25)
    mbn = helper.make_model(
        helper.make_graph(
            [helper.make_node("BatchNormalization", ["x", "s", "b", "m", "v"], ["y"])],
            "g",
            [
                helper.make_tensor_value_info("x", tp_x, [2, 3, 2, 2]),
                helper.make_tensor_value_info("s", tp_s, [3]),
                helper.make_tensor_value_info("b", tp_s, [3]),
                helper.make_tensor_value_info("m", TensorProto.FLOAT, [3]),
                helper.make_tensor_value_info("v", TensorProto.FLOAT, [3]),
            ],
            [helper.make_tensor_value_info("y", tp_x, [2, 3, 2, 2])],
        ),
        opset_imports=[helper.make_opsetid("", 28)],
    )
    act_bn, ref_bn = _eval_both(mbn, {"x": x4, "s": sb, "b": bb, "m": mn, "v": vr})
    _assert_match(act_bn[0], ref_bn[0], tp_x)

    x3 = _sample(tp_x, (2, 3, 4), kind="unit", seed=26)
    sr = _sample(tp_s, (4,), kind="pos", seed=27)
    br = _sample(tp_s, (4,), kind="unit", seed=28)
    mrms = helper.make_model(
        helper.make_graph(
            [helper.make_node("RMSNormalization", ["x", "s"], ["y"], axis=-1)],
            "g",
            [helper.make_tensor_value_info("x", tp_x, [2, 3, 4]), helper.make_tensor_value_info("s", tp_s, [4])],
            [helper.make_tensor_value_info("y", tp_x, [2, 3, 4])],
        ),
        opset_imports=[helper.make_opsetid("", 28)],
    )
    act_rms, ref_rms = _eval_both(mrms, {"x": x3, "s": sr})
    _assert_match(act_rms[0], ref_rms[0], tp_x)

    dt_x = nn.onnx_dtype_mapping[tp_x]
    dt_s = nn.onnx_dtype_mapping[tp_s]
    ln = LayerNormalization(["x", "s", "b"], ["y"], axis=-1, stash_type=1, dtype=dt_x)
    tx = Tensor(2, 3, 4, dtype=dt_x, data=nn.normalize_onnx_array_to_storage(x3, dt_x))
    ts = Tensor(4, dtype=dt_s, data=nn.normalize_onnx_array_to_storage(sr, dt_s))
    tb = Tensor(4, dtype=dt_s, data=nn.normalize_onnx_array_to_storage(br, dt_s))
    c_out = nn.storage_to_onnx_array(ln.forward(tx, ts, tb)["tensor"].data, dt_x).astype(np.float32)
    ln.lib = None
    py_out = nn.storage_to_onnx_array(ln.forward(tx, ts, tb)["tensor"].data, dt_x).astype(np.float32)
    np.testing.assert_allclose(c_out, py_out, rtol=1e-2, atol=1e-2)

    q = _sample(tp_x, (1, 3, 4), kind="unit", seed=31)
    k = _sample(tp_x, (1, 3, 4), kind="unit", seed=32)
    v = _sample(tp_x, (1, 3, 4), kind="unit", seed=33)
    ps = _sample(tp_s, (1, 2, 2, 2), kind="unit", seed=34)
    dec = (-np.abs(_sample(tp_s, (1, 3, 2), kind="unit", seed=35).astype(np.float32))).astype(DTYPE_TO_ML[tp_s])
    mla = helper.make_model(
        helper.make_graph(
            [helper.make_node("LinearAttention", ["q", "k", "v", "ps", "dec"], ["y", "prs"], q_num_heads=2, kv_num_heads=2, update_rule="gated")],
            "g",
            [
                helper.make_tensor_value_info("q", tp_x, [1, 3, 4]),
                helper.make_tensor_value_info("k", tp_x, [1, 3, 4]),
                helper.make_tensor_value_info("v", tp_x, [1, 3, 4]),
                helper.make_tensor_value_info("ps", tp_s, [1, 2, 2, 2]),
                helper.make_tensor_value_info("dec", tp_s, [1, 3, 2]),
            ],
            [helper.make_tensor_value_info("y", tp_x, [1, 3, 4]), helper.make_tensor_value_info("prs", tp_s, [1, 2, 2, 2])],
        ),
        opset_imports=[helper.make_opsetid("", 27)],
    )
    act_la, ref_la = _eval_both(mla, {"q": q, "k": k, "v": v, "ps": ps, "dec": dec})
    _assert_match(act_la[0], ref_la[0], tp_x)
    _assert_match(act_la[1], ref_la[1], tp_s)


def test_attention25_sliding_window_and_groupnorm_18_vs_21_and_resize19_options():
    for tp in (TensorProto.FLOAT, TensorProto.DOUBLE, TensorProto.FLOAT16, TensorProto.BFLOAT16):
        q = _sample(tp, (1, 2, 5, 4), kind="unit", seed=41)
        k = _sample(tp, (1, 2, 5, 4), kind="unit", seed=42)
        v = _sample(tp, (1, 2, 5, 4), kind="unit", seed=43)
        ma = helper.make_model(
            helper.make_graph(
                [helper.make_node("Attention", ["q", "k", "v"], ["y"], left_window_size=1, right_window_size=0)],
                "g",
                [
                    helper.make_tensor_value_info("q", tp, [1, 2, 5, 4]),
                    helper.make_tensor_value_info("k", tp, [1, 2, 5, 4]),
                    helper.make_tensor_value_info("v", tp, [1, 2, 5, 4]),
                ],
                [helper.make_tensor_value_info("y", tp, [1, 2, 5, 4])],
            ),
            opset_imports=[helper.make_opsetid("", 25)],
        )
        act_a, ref_a = _eval_both(ma, {"q": q, "k": k, "v": v})
        _assert_match(act_a[0], ref_a[0], tp)

    for tp in (TensorProto.FLOAT, TensorProto.FLOAT16, TensorProto.BFLOAT16):
        gx = _sample(tp, (2, 4, 3, 3), kind="unit", seed=44)
        gs18 = _sample(tp, (2,), kind="pos", seed=45)
        gb18 = _sample(tp, (2,), kind="unit", seed=46)
        m18 = helper.make_model(
            helper.make_graph(
                [helper.make_node("GroupNormalization", ["x", "s", "b"], ["y"], num_groups=2)],
                "g",
                [
                    helper.make_tensor_value_info("x", tp, [2, 4, 3, 3]),
                    helper.make_tensor_value_info("s", tp, [2]),
                    helper.make_tensor_value_info("b", tp, [2]),
                ],
                [helper.make_tensor_value_info("y", tp, [2, 4, 3, 3])],
            ),
            opset_imports=[helper.make_opsetid("", 18)],
        )
        act18, ref18 = _eval_both(m18, {"x": gx, "s": gs18, "b": gb18})
        _assert_match(act18[0], ref18[0], tp)

        gs21 = _sample(tp, (4,), kind="pos", seed=47)
        gb21 = _sample(tp, (4,), kind="unit", seed=48)
        m21 = helper.make_model(
            helper.make_graph(
                [helper.make_node("GroupNormalization", ["x", "s", "b"], ["y"], num_groups=2, stash_type=1)],
                "g",
                [
                    helper.make_tensor_value_info("x", tp, [2, 4, 3, 3]),
                    helper.make_tensor_value_info("s", tp, [4]),
                    helper.make_tensor_value_info("b", tp, [4]),
                ],
                [helper.make_tensor_value_info("y", tp, [2, 4, 3, 3])],
            ),
            opset_imports=[helper.make_opsetid("", 21)],
        )
        act21, ref21 = _eval_both(m21, {"x": gx, "s": gs21, "b": gb21})
        _assert_match(act21[0], ref21[0], tp)

    rx = _sample(TensorProto.FLOAT, (1, 2, 6, 8), kind="unit", seed=49)
    mr = helper.make_model(
        helper.make_graph(
            [
                helper.make_node(
                    "Resize",
                    ["x", "", "", "sz"],
                    ["y"],
                    mode="linear",
                    antialias=1,
                    axes=[2, 3],
                    keep_aspect_ratio_policy="not_larger",
                )
            ],
            "g",
            [
                helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2, 6, 8]),
                helper.make_tensor_value_info("sz", TensorProto.INT64, [2]),
            ],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, None)],
        ),
        opset_imports=[helper.make_opsetid("", 19)],
    )
    act_r, ref_r = _eval_both(mr, {"x": rx, "sz": np.array([3, 3], dtype=np.int64)})
    _assert_match(act_r[0], ref_r[0], TensorProto.FLOAT)


def test_all_10_reduces_noop_with_empty_axes_and_maxpool_integer_indices():
    for rop in (
        "ReduceSum",
        "ReduceMean",
        "ReduceMax",
        "ReduceMin",
        "ReduceProd",
        "ReduceL1",
        "ReduceL2",
        "ReduceLogSum",
        "ReduceLogSumExp",
        "ReduceSumSquare",
    ):
        rx = _sample(TensorProto.FLOAT16, (2, 3, 2), kind="pos" if rop == "ReduceLogSum" else "general", seed=51)
        m = helper.make_model(
            helper.make_graph(
                [helper.make_node(rop, ["x"], ["y"], noop_with_empty_axes=1)],
                "g",
                [helper.make_tensor_value_info("x", TensorProto.FLOAT16, [2, 3, 2])],
                [helper.make_tensor_value_info("y", TensorProto.FLOAT16, [2, 3, 2])],
            ),
            opset_imports=[helper.make_opsetid("", 28)],
        )
        act, ref = _eval_both(m, {"x": rx})
        _assert_match(act[0], ref[0], TensorProto.FLOAT16)

    for tp in (TensorProto.INT8, TensorProto.UINT8):
        px = _sample(tp, (1, 2, 4, 4), seed=52)
        mp = helper.make_model(
            helper.make_graph(
                [helper.make_node("MaxPool", ["x"], ["y", "idx"], kernel_shape=[2, 2], strides=[2, 2], pads=[1, 1, 1, 1])],
                "g",
                [helper.make_tensor_value_info("x", tp, [1, 2, 4, 4])],
                [helper.make_tensor_value_info("y", tp, None), helper.make_tensor_value_info("idx", TensorProto.INT64, None)],
            ),
            opset_imports=[helper.make_opsetid("", 28)],
        )
        act_p, ref_p = _eval_both(mp, {"x": px})
        _assert_match(act_p[0], ref_p[0], tp)
        _assert_match(act_p[1], ref_p[1], TensorProto.INT64)


def test_complex64_complex128_and_string_tensor_operators():
    for tp in (TensorProto.COMPLEX64, TensorProto.COMPLEX128):
        ca = _sample(tp, (2, 3), seed=61)
        cb = _sample(tp, (1, 3), seed=62)
        cm = _sample(tp, (3, 2), seed=63)
        for bop in ("Add", "Sub", "Mul", "Div"):
            m = helper.make_model(
                helper.make_graph(
                    [helper.make_node(bop, ["a", "b"], ["y"])],
                    "g",
                    [helper.make_tensor_value_info("a", tp, [2, 3]), helper.make_tensor_value_info("b", tp, [1, 3])],
                    [helper.make_tensor_value_info("y", tp, [2, 3])],
                ),
                opset_imports=[helper.make_opsetid("", 28)],
            )
            act, ref = _eval_both(m, {"a": ca, "b": cb})
            _assert_match(act[0], ref[0], tp)

        mm = helper.make_model(
            helper.make_graph(
                [helper.make_node("MatMul", ["a", "b"], ["y"])],
                "g",
                [helper.make_tensor_value_info("a", tp, [2, 3]), helper.make_tensor_value_info("b", tp, [3, 2])],
                [helper.make_tensor_value_info("y", tp, [2, 2])],
            ),
            opset_imports=[helper.make_opsetid("", 28)],
        )
        act_m, ref_m = _eval_both(mm, {"a": ca, "b": cm})
        _assert_match(act_m[0], ref_m[0], tp)

        mrs = helper.make_model(
            helper.make_graph(
                [helper.make_node("ReduceSum", ["a", "ax"], ["y"], keepdims=0)],
                "g",
                [helper.make_tensor_value_info("a", tp, [2, 3]), helper.make_tensor_value_info("ax", TensorProto.INT64, [1])],
                [helper.make_tensor_value_info("y", tp, [2])],
            ),
            opset_imports=[helper.make_opsetid("", 28)],
        )
        act_rs, ref_rs = _eval_both(mrs, {"a": ca, "ax": np.array([1], dtype=np.int64)})
        _assert_match(act_rs[0], ref_rs[0], tp)

        ca_z = ca.copy()
        ca_z[0, 1] = 0j
        ca_z[1, 0] = 0.0 + 1.75j
        mnz = helper.make_model(
            helper.make_graph(
                [helper.make_node("NonZero", ["a"], ["y"])],
                "g",
                [helper.make_tensor_value_info("a", tp, [2, 3])],
                [helper.make_tensor_value_info("y", TensorProto.INT64, None)],
            ),
            opset_imports=[helper.make_opsetid("", 28)],
        )
        act_nz, ref_nz = _eval_both(mnz, {"a": ca_z})
        _assert_match(act_nz[0], ref_nz[0], TensorProto.INT64)

    sx = np.array([["alpha", "beta", "gamma", ""], ["delta", "", "zeta", "verylongstring"]], dtype=object)
    meq = helper.make_model(
        helper.make_graph(
            [helper.make_node("Equal", ["a", "b"], ["y"])],
            "g",
            [helper.make_tensor_value_info("a", TensorProto.STRING, [2, 4]), helper.make_tensor_value_info("b", TensorProto.STRING, [1, 4])],
            [helper.make_tensor_value_info("y", TensorProto.BOOL, [2, 4])],
        ),
        opset_imports=[helper.make_opsetid("", 28)],
    )
    act_eq, ref_eq = _eval_both(meq, {"a": sx, "b": np.array([["alpha", "nope", "gamma", ""]], dtype=object)})
    _assert_match(act_eq[0], ref_eq[0], TensorProto.BOOL)

    mccp = helper.make_model(
        helper.make_graph(
            [helper.make_node("CenterCropPad", ["x", "s"], ["y"])],
            "g",
            [helper.make_tensor_value_info("x", TensorProto.STRING, [2, 4]), helper.make_tensor_value_info("s", TensorProto.INT64, [2])],
            [helper.make_tensor_value_info("y", TensorProto.STRING, None)],
        ),
        opset_imports=[helper.make_opsetid("", 28)],
    )
    act_ccp, ref_ccp = _eval_both(mccp, {"x": sx.astype(np.str_), "s": np.array([4, 2], dtype=np.int64)})
    _assert_match(act_ccp[0], ref_ccp[0], TensorProto.STRING)

    mrev = helper.make_model(
        helper.make_graph(
            [helper.make_node("ReverseSequence", ["x", "sl"], ["y"], time_axis=1, batch_axis=0)],
            "g",
            [helper.make_tensor_value_info("x", TensorProto.STRING, [2, 4]), helper.make_tensor_value_info("sl", TensorProto.INT64, [2])],
            [helper.make_tensor_value_info("y", TensorProto.STRING, [2, 4])],
        ),
        opset_imports=[helper.make_opsetid("", 28)],
    )
    act_rev, ref_rev = _eval_both(mrev, {"x": sx, "sl": np.array([3, 4], dtype=np.int64)})
    _assert_match(act_rev[0], ref_rev[0], TensorProto.STRING)

    mnz_s = helper.make_model(
        helper.make_graph(
            [helper.make_node("NonZero", ["x"], ["y"])],
            "g",
            [helper.make_tensor_value_info("x", TensorProto.STRING, [2, 4])],
            [helper.make_tensor_value_info("y", TensorProto.INT64, None)],
        ),
        opset_imports=[helper.make_opsetid("", 28)],
    )
    act_nzs, ref_nzs = _eval_both(mnz_s, {"x": sx})
    _assert_match(act_nzs[0], ref_nzs[0], TensorProto.INT64)

    mse = helper.make_model(
        helper.make_graph(
            [helper.make_node("ScatterElements", ["x", "i", "u"], ["y"], axis=1)],
            "g",
            [
                helper.make_tensor_value_info("x", TensorProto.STRING, [2, 4]),
                helper.make_tensor_value_info("i", TensorProto.INT64, [2, 2]),
                helper.make_tensor_value_info("u", TensorProto.STRING, [2, 2]),
            ],
            [helper.make_tensor_value_info("y", TensorProto.STRING, [2, 4])],
        ),
        opset_imports=[helper.make_opsetid("", 28)],
    )
    act_se, ref_se = _eval_both(
        mse,
        {
            "x": np.full((2, 4), "", dtype=object),
            "i": np.array([[0, 3], [1, 2]], dtype=np.int64),
            "u": np.array([["superlongA", "superlongB"], ["superlongC", "superlongD"]], dtype=object),
        },
    )
    _assert_match(act_se[0], ref_se[0], TensorProto.STRING)
