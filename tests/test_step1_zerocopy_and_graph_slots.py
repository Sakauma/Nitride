import gc
import weakref
import numpy as np
import pytest

import nn
from nn import Graph, Tensor
from nn.Operators import (
    ADD,
    BatchNormalization,
    Cast,
    Constant,
    Conv,
    Gather,
    Gemm,
    LayerNormalization,
    MUL,
    MatMul,
    Optional,
    OptionalHasElement,
    RELU,
    ReduceSum,
    Softmax,
    Transpose,
    Where,
)


def test_borrow_and_alloc_ctensor_zerocopy_addresses():
    op = ADD(["a", "b"], ["y"], dtype="float32")
    arr = np.arange(24, dtype=np.float32).reshape(4, 6)
    borrowed = op._borrow_ctensor(arr, "float32")
    assert int(borrowed.contents.data) == int(arr.ctypes.data)
    assert borrowed.contents.ndim == 2
    assert borrowed.contents.size == 24
    assert [borrowed.contents.shape[i] for i in range(2)] == [4, 6]

    sliced = arr[:, ::2]
    assert not sliced.flags["C_CONTIGUOUS"]
    borrowed_slice = op._borrow_ctensor(sliced, "float32")
    assert borrowed_slice.contents.size == 12
    assert [borrowed_slice.contents.shape[i] for i in range(2)] == [4, 3]

    empty_arr = np.empty((0, 5), dtype=np.float32)
    borrowed_empty = op._borrow_ctensor(empty_arr, "float32")
    assert borrowed_empty.contents.size == 0
    assert int(borrowed_empty.contents.data) != 0

    out_arr, out_c = op._alloc_output_ctensor((3, 5), "float32")
    assert out_arr.shape == (3, 5)
    assert out_arr.dtype == np.float32
    assert int(out_c.contents.data) == int(out_arr.ctypes.data)

    zero_arr, zero_c = op._alloc_output_ctensor((2, 3), "int32", zero_init=True)
    assert np.array_equal(zero_arr, np.zeros((2, 3), dtype=np.int32))
    assert int(zero_c.contents.data) == int(zero_arr.ctypes.data)


def test_hot_operators_bypass_c_heap_create_tensor(monkeypatch):
    calls = []
    lib = nn.Ops._get_lib()
    orig_create = lib.create_tensor

    def fail_if_called(*args):
        calls.append(args)
        return orig_create(*args)

    monkeypatch.setattr(lib, "create_tensor", fail_if_called)

    x2d = Tensor(4, 8, dtype="float32", data=np.linspace(-1.0, 1.0, 32, dtype=np.float32).reshape(4, 8))
    y2d = Tensor(4, 8, dtype="float32", data=np.linspace(0.5, 1.5, 32, dtype=np.float32).reshape(4, 8))
    cond = Tensor(4, 8, dtype="bool", data=(np.arange(32).reshape(4, 8) % 2 == 0))

    assert RELU(["x"], ["y"], dtype="float32").forward(x2d)["tensor"].size == (4, 8)
    assert ADD(["a", "b"], ["y"], dtype="float32").forward(x2d, y2d)["tensor"].size == (4, 8)
    assert Where(["c", "x", "y"], ["z"], dtype="float32").forward(cond, x2d, y2d)["tensor"].size == (4, 8)

    w_mm = Tensor(8, 5, dtype="float32", data=np.ones((8, 5), dtype=np.float32) * 0.25)
    b_gm = Tensor(5, dtype="float32", data=np.arange(5, dtype=np.float32))
    assert MatMul(["a", "b"], ["y"], dtype="float32").forward(x2d, w_mm)["tensor"].size == (4, 5)
    assert Gemm(["a", "b", "c"], ["y"], dtype="float32").forward(x2d, w_mm, b_gm)["tensor"].size == (4, 5)

    assert Softmax(["x"], ["y"], axis=-1, dtype="float32").forward(x2d)["tensor"].size == (4, 8)
    assert ReduceSum(["x"], ["y"], axes=[1], keepdims=0, dtype="float32").forward(x2d)["tensor"].size == (4,)

    ln_s = Tensor(8, dtype="float32", data=np.ones(8, dtype=np.float32))
    ln_b = Tensor(8, dtype="float32", data=np.zeros(8, dtype=np.float32))
    assert LayerNormalization(["x", "s", "b"], ["y"], axis=-1, dtype="float32").forward(x2d, ln_s, ln_b)["tensor"].size == (4, 8)

    img = Tensor(1, 2, 6, 6, dtype="float32", data=np.ones((1, 2, 6, 6), dtype=np.float32))
    cw = Tensor(3, 2, 3, 3, dtype="float32", data=np.ones((3, 2, 3, 3), dtype=np.float32) * 0.1)
    cb = Tensor(3, dtype="float32", data=np.zeros(3, dtype=np.float32))
    conv_out = Conv(["x", "w", "b"], ["y"], pads=[1, 1, 1, 1], strides=[1, 1], dilations=[1, 1], group=1, dtype="float32").forward(img, cw, cb)["tensor"]
    assert conv_out.size == (1, 3, 6, 6)

    bn_s = Tensor(3, dtype="float32", data=np.ones(3, dtype=np.float32))
    bn_b = Tensor(3, dtype="float32", data=np.zeros(3, dtype=np.float32))
    bn_m = Tensor(3, dtype="float32", data=np.zeros(3, dtype=np.float32))
    bn_v = Tensor(3, dtype="float32", data=np.ones(3, dtype=np.float32))
    assert BatchNormalization(["x", "s", "b", "m", "v"], ["y"], dtype="float32").forward(conv_out, bn_s, bn_b, bn_m, bn_v)["tensor"].size == (1, 3, 6, 6)

    assert Transpose(["x"], ["y"], perm=[1, 0], dtype="float32").forward(x2d)["tensor"].size == (8, 4)
    idx = Tensor(2, dtype="int64", data=np.array([0, 2], dtype=np.int64))
    assert Gather(["x", "i"], ["y"], axis=0, dtype="float32").forward(x2d, idx)["tensor"].size == (2, 8)
    assert Cast(["x"], ["y"], dtype="float64").forward(x2d)["tensor"].dtype == "float64"

    assert calls == []


def test_graph_slot_executor_hoists_constants_and_preserves_ops_dict():
    w_val = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    b_val = np.array([0.5, -0.5], dtype=np.float32)
    c_w = Constant([], ["w"], value=w_val, dtype="float32")
    c_b = Constant([], ["b"], value=b_val, dtype="float32")
    mm = MatMul(["x", "w"], ["mm_out"], dtype="float32")
    add = ADD(["mm_out", "b"], ["y"], dtype="float32")

    g = Graph([c_w, c_b, mm, add], ["x"], ["y"])
    assert len(g.ops) == 4
    assert not g._has_context_ops
    assert len(g._compiled_steps) == 2

    def fail_const_forward():
        raise AssertionError("Hoisted internal Constant.forward should not run during Graph.forward")

    c_w.forward = fail_const_forward
    c_b.forward = fail_const_forward

    x = Tensor(2, 2, dtype="float32", data=np.array([[1.0, 0.0], [0.0, 2.0]], dtype=np.float32))
    for _ in range(5):
        out = g.forward(x)
        expected = x.data @ w_val + b_val
        np.testing.assert_allclose(out.data, expected, rtol=1e-6, atol=1e-6)


def test_graph_slot_executor_overridable_initializer_and_terminal_constant():
    default_scale = Constant([], ["scale"], value=np.array([2.0, 3.0], dtype=np.float32), dtype="float32")
    default_scale.is_initializer = True
    default_scale.is_overridable_initializer = True
    term_const = Constant([], ["const_out"], value=np.array([10.0, 20.0], dtype=np.float32), dtype="float32")
    mul = MUL(["x", "scale"], ["scaled"], dtype="float32")

    g = Graph([default_scale, term_const, mul], ["x", "scale"], ["scaled", "const_out"])
    x = Tensor(2, dtype="float32", data=np.array([4.0, 5.0], dtype=np.float32))

    scaled_1, c_out_1 = g.forward(x)
    np.testing.assert_allclose(scaled_1.data, np.array([8.0, 15.0], dtype=np.float32))
    np.testing.assert_allclose(c_out_1.data, np.array([10.0, 20.0], dtype=np.float32))
    c_out_1.data[0] = 999.0

    override = Tensor(2, dtype="float32", data=np.array([0.5, -1.0], dtype=np.float32))
    scaled_2, c_out_2 = g.forward(x, scale=override)
    np.testing.assert_allclose(scaled_2.data, np.array([2.0, -5.0], dtype=np.float32))
    np.testing.assert_allclose(c_out_2.data, np.array([10.0, 20.0], dtype=np.float32))


def test_graph_slot_executor_handles_empty_optional_none_and_kills_dead_intermediates():
    opt_empty = Optional([], ["opt_val"], dtype="float32")
    has_elem = OptionalHasElement(["opt_val"], ["has_flag"], dtype="bool")
    g_opt = Graph([opt_empty, has_elem], [], ["opt_val", "has_flag"])
    opt_val, has_flag = g_opt.forward()
    assert opt_val is None
    assert bool(has_flag.data.item()) is False

    seen_refs = []
    released_mid_forward = []

    class ProducerRelu(RELU):
        def forward(self, x):
            res = super().forward(x)
            seen_refs.append(weakref.ref(res["tensor"]))
            return res

    class ProbeRelu(RELU):
        def forward(self, x):
            gc.collect()
            released_mid_forward.append(seen_refs[0]() is None)
            return super().forward(x)

    r1 = ProducerRelu(["x"], ["h1"], dtype="float32")
    r2 = RELU(["h1"], ["h2"], dtype="float32")
    r3 = ProbeRelu(["h2"], ["y"], dtype="float32")
    g = Graph([r1, r2, r3], ["x"], ["y"])

    x = Tensor(4, dtype="float32", data=np.array([-1.0, 2.0, -3.0, 4.0], dtype=np.float32))
    y = g.forward(x)
    assert released_mid_forward == [True]
    np.testing.assert_allclose(y.data, np.array([0.0, 2.0, 0.0, 4.0], dtype=np.float32))

    g.output_name = ["h1"]
    h1_out = g.forward(x)
    np.testing.assert_allclose(h1_out.data, np.array([0.0, 2.0, 0.0, 4.0], dtype=np.float32))
