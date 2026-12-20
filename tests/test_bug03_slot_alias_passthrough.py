"""BUG-03 regression tests: slot aliasing, passthrough inputs, constants, and duplicate outputs.

Section 3A covers Graph / C VM (CGraphArenaPlan.execute).
"""

from __future__ import annotations

import numpy as np
import pytest

from nn import Graph, Tensor
from nn.Operators import ADD, Constant, RELU
from nn.c_graph_executor import CGraphArenaPlan


def _install_c_vm_execute_spy(monkeypatch):
    """Spy on CGraphArenaPlan.execute without calling arena_memory_stats (anti-fallback proof)."""
    calls = []
    orig_execute = CGraphArenaPlan.execute

    def _wrapped(self, input_tensors, lib):
        res = orig_execute(self, input_tensors, lib)
        calls.append({"plan": self, "result": res})
        return res

    monkeypatch.setattr(CGraphArenaPlan, "execute", _wrapped)
    return calls


def _as_list(res):
    return list(res) if isinstance(res, (list, tuple)) else [res]


# ---------------------------------------------------------------------------
# BUG-03A: Graph / C VM (CGraphArenaPlan.execute) — categories 1-4
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "outputs",
    [
        ["x", "y"],
        ["y", "x"],
        ["x", "x"],
        ["y", "y"],
    ],
)
def test_bug03a_c_vm_passthrough_and_duplicate_outputs_across_repeated_calls(monkeypatch, outputs):
    """Fresh Graph with y=Relu(x) across 3 distinct inputs; asserts C VM execution, value parity, and isolation."""
    calls = _install_c_vm_execute_spy(monkeypatch)
    g = Graph([RELU(["x"], ["y"], dtype="float32")], ["x"], outputs, use_c_vm=True)
    g_ref = Graph([RELU(["x"], ["y"], dtype="float32")], ["x"], outputs, use_c_vm=False)

    input_batches = [
        np.array([-4.0, 2.0, -3.0, 7.0], dtype=np.float32),
        np.array([1.5, -2.5, 3.5, -0.5], dtype=np.float32),
        np.array([-9.0, 0.0, 5.0, -1.0], dtype=np.float32),
    ]
    history = []

    for idx, raw in enumerate(input_batches):
        in_copy = raw.copy()
        tx = Tensor(4, dtype="float32", data=in_copy)
        tx_ref = Tensor(4, dtype="float32", data=raw.copy())

        before_calls = len(calls)
        got = g.forward(tx)
        assert len(calls) == before_calls + 1, "CGraphArenaPlan.execute was not invoked"
        assert calls[-1]["result"] is not None, "CGraphArenaPlan.execute returned None (silent fallback)"
        assert got is calls[-1]["result"], "Graph.forward did not return CGraphArenaPlan.execute result directly"

        ref = g_ref.forward(tx_ref)
        got_list = _as_list(got)
        ref_list = _as_list(ref)
        assert len(got_list) == len(ref_list) == len(outputs)

        expected_by_name = {"x": raw, "y": np.maximum(raw, 0.0)}
        for name, got_t, ref_t in zip(outputs, got_list, ref_list):
            np.testing.assert_array_equal(got_t.data, expected_by_name[name])
            np.testing.assert_array_equal(got_t.data, ref_t.data)

        # Original input buffer must remain completely untouched.
        np.testing.assert_array_equal(in_copy, raw)

        # Returned arrays must not alias the caller input or each other (duplicate outputs stay independent).
        for got_t in got_list:
            assert not np.shares_memory(got_t.data, in_copy)
        if len(got_list) == 2:
            assert not np.shares_memory(got_list[0].data, got_list[1].data)

        # Mutating caller input afterwards must not corrupt returned outputs, and prior calls stay intact.
        in_copy[:] = -999.0
        for name, got_t in zip(outputs, got_list):
            np.testing.assert_array_equal(got_t.data, expected_by_name[name])

        history.append((got_list, [expected_by_name[n].copy() for n in outputs]))
        for prev_got, prev_exp in history:
            for pg, pe in zip(prev_got, prev_exp):
                np.testing.assert_array_equal(pg.data, pe)


def test_bug03a_c_vm_zero_step_passthrough_graph(monkeypatch):
    """Zero-step Graph([], ['x'], ['x']) executes via C VM and preserves values across repeated calls."""
    calls = _install_c_vm_execute_spy(monkeypatch)
    g = Graph([], ["x"], ["x"], use_c_vm=True)

    inputs = [
        np.array([-4.0, 2.0, -3.0, 7.0], dtype=np.float32),
        np.array([0.25, -8.5, 4.0, 0.0], dtype=np.float32),
        np.array([11.0, -1.0, -2.0, 3.0], dtype=np.float32),
    ]
    prev_outputs = []
    for raw in inputs:
        buf = raw.copy()
        before = len(calls)
        got = g.forward(Tensor(4, dtype="float32", data=buf))
        assert len(calls) == before + 1
        assert calls[-1]["result"] is not None
        assert got is calls[-1]["result"]
        assert calls[-1]["plan"].num_steps == 0
        np.testing.assert_array_equal(got.data, raw)
        assert not np.shares_memory(got.data, buf)
        buf[:] = 1234.0
        np.testing.assert_array_equal(got.data, raw)
        prev_outputs.append((got, raw.copy()))
        for pg, pe in prev_outputs:
            np.testing.assert_array_equal(pg.data, pe)


@pytest.mark.parametrize("outputs", [["c", "y"], ["y", "c"], ["c", "c"]])
def test_bug03a_c_vm_constant_and_duplicate_constant_outputs_never_rebind_const_slot(monkeypatch, outputs):
    """Constant output slots keep _c_slots[c].data bound to plan.const_arrays[c] and return isolated copies."""
    calls = _install_c_vm_execute_spy(monkeypatch)
    const_val = np.array([10.0, 20.0, 30.0, 40.0], dtype=np.float32)

    def _make_graph(use_c_vm: bool):
        return Graph(
            [
                Constant([], ["c"], value=const_val.copy(), dtype="float32"),
                ADD(["x", "c"], ["y"], dtype="float32"),
            ],
            ["x"],
            outputs,
            use_c_vm=use_c_vm,
        )

    g = _make_graph(True)
    g_ref = _make_graph(False)

    inputs = [
        np.array([-4.0, 2.0, -3.0, 7.0], dtype=np.float32),
        np.array([1.0, -5.0, 2.0, -10.0], dtype=np.float32),
        np.array([0.5, 0.5, -0.5, -0.5], dtype=np.float32),
    ]

    for raw in inputs:
        before = len(calls)
        got = g.forward(Tensor(4, dtype="float32", data=raw.copy()))
        assert len(calls) == before + 1
        assert calls[-1]["result"] is not None
        assert got is calls[-1]["result"]

        plan = calls[-1]["plan"]
        c_slot = g._edge_to_slot["c"]
        assert c_slot in plan.const_arrays
        assert int(plan._c_slots[c_slot].data) == int(plan.const_arrays[c_slot].ctypes.data), (
            "Constant slot pointer was rebound away from plan.const_arrays[c_slot]"
        )

        ref = g_ref.forward(Tensor(4, dtype="float32", data=raw.copy()))
        got_list = _as_list(got)
        ref_list = _as_list(ref)
        for gt, rt in zip(got_list, ref_list):
            np.testing.assert_array_equal(gt.data, rt.data)
            assert not np.shares_memory(gt.data, plan.const_arrays[c_slot])

        if len(got_list) == 2:
            assert not np.shares_memory(got_list[0].data, got_list[1].data)

        # Mutating returned constant output must never corrupt subsequent calls.
        for name, gt in zip(outputs, got_list):
            if name == "c":
                gt.data[:] = -777.0


def test_bug03a_anti_fallback_negative_control_fails_when_c_vm_disabled(monkeypatch):
    """Negative control (S1_REVISION.md#L86): spy assertion MUST fail when use_c_vm=False."""
    calls = _install_c_vm_execute_spy(monkeypatch)
    g_node_by_node = Graph([RELU(["x"], ["y"], dtype="float32")], ["x"], ["x", "y"], use_c_vm=False)
    x = Tensor(4, dtype="float32", data=np.array([-4.0, 2.0, -3.0, 7.0], dtype=np.float32))
    out = g_node_by_node.forward(x)
    assert isinstance(out, tuple) and len(out) == 2
    with pytest.raises(AssertionError):
        assert len(calls) == 1 and calls[0]["result"] is not None and out is calls[0]["result"]


def test_bug03a_category1_computed_output_stays_zero_copy(monkeypatch):
    """Category 1 (normal computed output, first appearance) stays directly bound to _c_slots[y].data (zero-copy)."""
    calls = _install_c_vm_execute_spy(monkeypatch)
    g = Graph([RELU(["x"], ["y"], dtype="float32")], ["x"], ["y"], use_c_vm=True)
    x = np.array([-4.0, 2.0, -3.0, 7.0], dtype=np.float32)
    got = g.forward(Tensor(4, dtype="float32", data=x))
    assert len(calls) == 1 and got is calls[0]["result"]
    plan = calls[0]["plan"]
    y_slot = g._edge_to_slot["y"]
    assert int(plan._c_slots[y_slot].data) == int(got.data.ctypes.data)
    np.testing.assert_array_equal(got.data, np.array([0.0, 2.0, 0.0, 7.0], dtype=np.float32))


def test_bug03a_c_vm_noncontiguous_input_and_zero_element_passthrough(monkeypatch):
    """Non-contiguous input views and zero-element tensors pass through C VM cleanly without aliasing."""
    calls = _install_c_vm_execute_spy(monkeypatch)

    # 1. Non-contiguous reversed view
    g = Graph([RELU(["x"], ["y"], dtype="float32")], ["x"], ["x", "y"], use_c_vm=True)
    base = np.array([7.0, -3.0, 2.0, -4.0], dtype=np.float32)
    rev_view = base[::-1]
    assert not rev_view.flags["C_CONTIGUOUS"]
    got_x, got_y = g.forward(Tensor(4, dtype="float32", data=rev_view))
    assert len(calls) == 1 and calls[-1]["result"] is not None
    np.testing.assert_array_equal(got_x.data, np.array([-4.0, 2.0, -3.0, 7.0], dtype=np.float32))
    np.testing.assert_array_equal(got_y.data, np.array([0.0, 2.0, 0.0, 7.0], dtype=np.float32))
    np.testing.assert_array_equal(base, np.array([7.0, -3.0, 2.0, -4.0], dtype=np.float32))
    assert not np.shares_memory(got_x.data, base)

    # 2. Zero-element tensor passthrough + derived
    g_empty = Graph([RELU(["x"], ["y"], dtype="float32")], ["x"], ["x", "y", "x"], use_c_vm=True)
    empty = np.empty((0, 4), dtype=np.float32)
    ox0, oy, ox1 = g_empty.forward(Tensor(0, 4, dtype="float32", data=empty))
    assert len(calls) == 2 and calls[-1]["result"] is not None
    assert ox0.data.shape == (0, 4) and oy.data.shape == (0, 4) and ox1.data.shape == (0, 4)


def test_bug03a_c_vm_exec_fn_failure_returns_none_without_corrupting_const_slot(monkeypatch):
    """If graph_plan_execute returns 0, CGraphArenaPlan.execute returns None and preserves const slot pointer."""
    import nn.c_graph_executor as cge

    const_val = np.array([10.0, 20.0, 30.0, 40.0], dtype=np.float32)
    g = Graph(
        [
            Constant([], ["c"], value=const_val.copy(), dtype="float32"),
            ADD(["x", "c"], ["y"], dtype="float32"),
        ],
        ["x"],
        ["c", "y"],
        use_c_vm=True,
    )
    x = Tensor(4, dtype="float32", data=np.array([-4.0, 2.0, -3.0, 7.0], dtype=np.float32))
    # First compile and execute normally to populate plan cache.
    g.forward(x)
    plan = next(iter(g._c_arena_plan_cache.values()))
    c_slot = g._edge_to_slot["c"]
    expected_const_ptr = int(plan.const_arrays[c_slot].ctypes.data)

    monkeypatch.setattr(cge, "_configure_graph_exec_abi", lambda _lib: (lambda *args: 0))
    assert plan.execute((x,), g._target_backend_lib()) is None
    assert int(plan._c_slots[c_slot].data) == expected_const_ptr
