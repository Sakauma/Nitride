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


# ---------------------------------------------------------------------------
# BUG-03B: CPU .otplan (static otplan_execute & dynamic otplan_execute_dynamic)
# ---------------------------------------------------------------------------


def _attach_otplan_exec_spy(sess):
    """Wrap sess._lib otplan_execute / otplan_execute_dynamic to prove exact native path."""
    import ctypes

    orig_lib = sess._lib
    counts = {"static": 0, "dyn_query": 0, "dyn_exec": 0}

    class _Proxy:
        def __getattr__(self, name):
            return getattr(orig_lib, name)

        def otplan_execute(self, *args):
            counts["static"] += 1
            return orig_lib.otplan_execute(*args)

        def otplan_execute_dynamic(self, handle, in_b, in_nd, in_shp, out_b, out_nd, out_shp, out_nb):
            if not out_b:
                counts["dyn_query"] += 1
            else:
                counts["dyn_exec"] += 1
            return orig_lib.otplan_execute_dynamic(handle, in_b, in_nd, in_shp, out_b, out_nd, out_shp, out_nb)

    sess._lib = _Proxy()
    return counts


def _patch_otplan_step_opcode(raw_plan: bytes, step_index: int, new_opcode: int) -> bytes:
    """Patch opcode of step `step_index` in an OTPLAN02 binary buffer to trigger a genuine mid-exec failure."""
    import ctypes
    import struct
    from nn.c_graph_executor import CGraphExecStep
    from nn.otplan import _HEADER_STRUCT, _IO_DESC_STRUCT, _SLOT_DESC_STRUCT

    hdr = _HEADER_STRUCT.unpack_from(raw_plan, 0)
    num_slots, num_steps, num_in, num_out, num_arena = hdr[3], hdr[4], hdr[5], hdr[6], hdr[7]
    assert 0 <= step_index < num_steps
    steps_off = (
        _HEADER_STRUCT.size
        + (num_in + num_out) * _IO_DESC_STRUCT.size
        + num_arena * 8
        + num_slots * _SLOT_DESC_STRUCT.size
    )
    step_off = steps_off + step_index * ctypes.sizeof(CGraphExecStep)
    buf = bytearray(raw_plan)
    struct.pack_into("<i", buf, step_off, int(new_opcode))
    return bytes(buf)


def _run_otplan_passthrough_and_duplicate_suite(tmp_path, device: str, outputs: list[str]):
    from nn import OTPlanSession

    p = tmp_path / f"bug03_{device}_relu_{'_'.join(outputs)}.otplan"
    g = Graph([RELU(["x"], ["y"], dtype="float32")], ["x"], outputs, use_c_vm=True)
    g.export_otplan(p, Tensor(4, dtype="float32", data=np.zeros(4, dtype=np.float32)))
    plan_bytes = p.read_bytes()

    input_batches = [
        np.array([-4.0, 2.0, -3.0, 7.0], dtype=np.float32),
        np.array([1.5, -2.5, 3.5, -0.5], dtype=np.float32),
        np.array([-9.0, 0.0, 5.0, -1.0], dtype=np.float32),
    ]

    for source in (p, plan_bytes):
        with OTPlanSession(source, device=device) as sess:
            spy = _attach_otplan_exec_spy(sess)
            history = []

            # 1. Static path (3 distinct inputs, including read-only input + preallocated out_buffers on last call)
            for idx, raw in enumerate(input_batches):
                in_arr = raw.copy()
                in_arr.flags.writeable = False
                expected = [raw if nm == "x" else np.maximum(raw, 0.0) for nm in outputs]

                before_s = spy["static"]
                if idx == 2:
                    pre_outs = [np.full(4, -77.0 - j, dtype=np.float32) for j in range(len(outputs))]
                    got = sess.run(in_arr, out_buffers=pre_outs)
                    got_list = _as_list(got)
                    for gt, pb in zip(got_list, pre_outs):
                        assert gt.data is pb
                else:
                    got = sess.run(in_arr)
                    got_list = _as_list(got)
                assert spy["static"] == before_s + 1 and spy["dyn_exec"] == 0

                assert len(got_list) == len(outputs)
                for gt, exp in zip(got_list, expected):
                    np.testing.assert_array_equal(gt.data, exp)
                    assert not np.shares_memory(gt.data, in_arr)
                assert not np.shares_memory(got_list[0].data, got_list[1].data)
                np.testing.assert_array_equal(in_arr, raw)

                history.append((got_list, [e.copy() for e in expected]))
                for prev_got, prev_exp in history:
                    for pg, pe in zip(prev_got, prev_exp):
                        np.testing.assert_array_equal(pg.data, pe)

            # 2. Dynamic path (varying lengths <= high-water 4, including preallocated out_buffers)
            dyn_batches = [
                np.array([-4.0, 2.0], dtype=np.float32),
                np.array([1.5, -2.5, 3.5], dtype=np.float32),
                np.array([-9.0, 0.0, 5.0, -1.0], dtype=np.float32),
            ]
            for idx, raw in enumerate(dyn_batches):
                in_arr = raw.copy()
                in_arr.flags.writeable = False
                expected = [raw if nm == "x" else np.maximum(raw, 0.0) for nm in outputs]
                before_d = spy["dyn_exec"]
                if idx == 1:
                    pre_outs = [np.full(len(raw), -55.0 - j, dtype=np.float32) for j in range(len(outputs))]
                    got = sess.run_dynamic(in_arr, out_buffers=pre_outs)
                    got_list = _as_list(got)
                    for gt, pb in zip(got_list, pre_outs):
                        assert gt.data is pb
                else:
                    got = sess.run_dynamic(in_arr)
                    got_list = _as_list(got)
                assert spy["dyn_exec"] == before_d + 1

                for gt, exp in zip(got_list, expected):
                    np.testing.assert_array_equal(gt.data, exp)
                    assert not np.shares_memory(gt.data, in_arr)
                assert not np.shares_memory(got_list[0].data, got_list[1].data)
                np.testing.assert_array_equal(in_arr, raw)


def _run_otplan_zero_step_and_constants_suite(tmp_path, device: str):
    from nn import OTPlanSession

    # 1. Zero-step passthrough Graph([], ['x'], ['x'])
    p0 = tmp_path / f"bug03_{device}_zero_step.otplan"
    g0 = Graph([], ["x"], ["x"], use_c_vm=True)
    g0.export_otplan(p0, Tensor(4, dtype="float32", data=np.zeros(4, dtype=np.float32)))
    inputs = [
        np.array([-4.0, 2.0, -3.0, 7.0], dtype=np.float32),
        np.array([0.25, -8.5, 4.0, 0.0], dtype=np.float32),
        np.array([11.0, -1.0, -2.0, 3.0], dtype=np.float32),
    ]
    with OTPlanSession(p0, device=device) as sess:
        assert sess.num_steps == 0
        prev = []
        for raw in inputs:
            in_ro = raw.copy()
            in_ro.flags.writeable = False
            got_s = sess.run(in_ro)
            np.testing.assert_array_equal(got_s.data, raw)
            assert not np.shares_memory(got_s.data, in_ro)
            prev.append((got_s, raw.copy()))
            for pg, pe in prev:
                np.testing.assert_array_equal(pg.data, pe)
        got_d = sess.run_dynamic(inputs[0][:2].copy())
        np.testing.assert_array_equal(got_d.data, inputs[0][:2])

    # 2. Constant outputs ['c', 'y'], ['y', 'c'], ['c', 'c'] via mmap (PROT_READ) and load_buffer
    cval = np.array([10.0, 20.0, 30.0, 40.0], dtype=np.float32)
    for outputs in (["c", "y"], ["y", "c"], ["c", "c"]):
        pc = tmp_path / f"bug03_{device}_const_{'_'.join(outputs)}.otplan"
        gc = Graph(
            [Constant([], ["c"], value=cval.copy(), dtype="float32"), ADD(["x", "c"], ["y"], dtype="float32")],
            ["x"],
            outputs,
            use_c_vm=True,
        )
        gc.export_otplan(pc, Tensor(4, dtype="float32", data=np.zeros(4, dtype=np.float32)))
        for src in (pc, pc.read_bytes()):
            with OTPlanSession(src, device=device) as sess:
                for raw in inputs:
                    exp = [cval if nm == "c" else (raw + cval) for nm in outputs]
                    got_s = _as_list(sess.run(raw.copy()))
                    for gt, ex in zip(got_s, exp):
                        np.testing.assert_array_equal(gt.data, ex)
                    assert not np.shares_memory(got_s[0].data, got_s[1].data)
                    # Mutating returned constant buffer must never corrupt mmap/const_blob
                    for nm, gt in zip(outputs, got_s):
                        if nm == "c":
                            gt.data[:] = -777.0
                    # Dynamic run too
                    got_d = _as_list(sess.run_dynamic(raw.copy()))
                    for gt, ex in zip(got_d, exp):
                        np.testing.assert_array_equal(gt.data, ex)


def _run_otplan_state_outputs_suite(tmp_path, device: str):
    from nn import FlashAttention, OTPlanSession

    # 1. Persistent state past=2, present=past+1 with expose_state_outputs=True:
    #    both orders ['past', 'present'] and ['present', 'past'], plus duplicates ['past', 'past', 'present', 'present'],
    #    tested via explicit import_recurrent_state(2.0) AND warmup from 0 -> 2.
    for outputs in (["past", "present"], ["present", "past"], ["past", "past", "present", "present"]):
        ps = tmp_path / f"bug03_{device}_state_{'_'.join(outputs)}.otplan"
        gs = Graph(
            [ADD(["past", "x"], ["present"], dtype="float32")],
            ["x", "past"],
            outputs,
            use_c_vm=True,
        )
        gs.export_otplan(
            ps,
            Tensor(1, 4, dtype="float32", data=np.ones((1, 4), dtype=np.float32)),
            Tensor(1, 4, dtype="float32", data=np.zeros((1, 4), dtype=np.float32)),
            state_pairs={"past": {"next_output": "present", "kind": "state"}},
            expose_state_outputs=True,
        )
        one = np.ones((1, 4), dtype=np.float32)

        # (a) Explicit import_recurrent_state(2.0) -> round 1 (2, 3), round 2 (3, 4)
        with OTPlanSession(ps, device=device) as sess:
            sess.import_recurrent_state(np.full((1, 4), 2.0, dtype=np.float32).tobytes())
            r1_bufs = [np.full((1, 4), -41.0 - j, dtype=np.float32) for j in range(len(outputs))]
            r1 = _as_list(sess.run(one, out_buffers=r1_bufs))
            exp1 = [np.full((1, 4), 2.0 if nm == "past" else 3.0, dtype=np.float32) for nm in outputs]
            for gt, ex in zip(r1, exp1):
                np.testing.assert_array_equal(gt.data, ex)
            # All returned arrays are isolated
            for i in range(len(r1)):
                for j in range(i + 1, len(r1)):
                    assert not np.shares_memory(r1[i].data, r1[j].data)

            # Mutating round-1 outputs must not corrupt round-2 state
            for gt in r1:
                gt.data[:] = -999.0

            r2 = _as_list(sess.run(one))
            exp2 = [np.full((1, 4), 3.0 if nm == "past" else 4.0, dtype=np.float32) for nm in outputs]
            for gt, ex in zip(r2, exp2):
                np.testing.assert_array_equal(gt.data, ex)

            # Exported persistent state after round 2 must be 4.0
            st_after = np.frombuffer(sess.export_recurrent_state(), dtype=np.float32).reshape(1, 4)
            np.testing.assert_array_equal(st_after, np.full((1, 4), 4.0, dtype=np.float32))

        # (b) Explicit warmup from 0 -> 2 -> round 1 (2, 3), round 2 (3, 4)
        with OTPlanSession(ps, device=device) as sess:
            w0 = _as_list(sess.run(np.full((1, 4), 2.0, dtype=np.float32)))
            exp_w = [np.full((1, 4), 0.0 if nm == "past" else 2.0, dtype=np.float32) for nm in outputs]
            for gt, ex in zip(w0, exp_w):
                np.testing.assert_array_equal(gt.data, ex)
            r1 = _as_list(sess.run(one))
            for gt, ex in zip(r1, exp1):
                np.testing.assert_array_equal(gt.data, ex)
            r2 = _as_list(sess.run(one))
            for gt, ex in zip(r2, exp2):
                np.testing.assert_array_equal(gt.data, ex)

    # 2. PERSISTENT_KV_SEQ old-state external output (size grows 0 -> 2 -> 3; pre-commit old_nb prevents overflow!)
    pkv = tmp_path / f"bug03_{device}_kv_seq_expose.otplan"
    gkv = Graph(
        [
            FlashAttention(
                ["q", "k", "v", "", "past_k", "past_v"],
                ["y", "present_k", "present_v"],
                q_num_heads=1,
                kv_num_heads=1,
                scale=0.5,
                is_causal=1,
            )
        ],
        ["q", "k", "v", "past_k", "past_v"],
        ["past_k", "present_k", "y", "present_v"],
        use_c_vm=True,
    )
    gkv.export_otplan(
        pkv,
        Tensor(1, 1, 4, 4, dtype="float32", data=np.zeros((1, 1, 4, 4), dtype=np.float32)),
        Tensor(1, 1, 4, 4, dtype="float32", data=np.zeros((1, 1, 4, 4), dtype=np.float32)),
        Tensor(1, 1, 4, 4, dtype="float32", data=np.zeros((1, 1, 4, 4), dtype=np.float32)),
        Tensor(1, 1, 6, 4, dtype="float32", data=np.zeros((1, 1, 6, 4), dtype=np.float32)),
        Tensor(1, 1, 6, 4, dtype="float32", data=np.zeros((1, 1, 6, 4), dtype=np.float32)),
        state_pairs={
            "past_k": {"next_output": "present_k", "kind": "kv_seq", "max_seq_len": 6},
            "past_v": {"next_output": "present_v", "kind": "kv_seq", "max_seq_len": 6},
        },
        expose_state_outputs=True,
    )
    rng = np.random.default_rng(20260303)
    with OTPlanSession(pkv, device=device) as sess:
        q1 = rng.standard_normal((1, 1, 2, 4)).astype(np.float32)
        k1 = rng.standard_normal((1, 1, 2, 4)).astype(np.float32)
        v1 = rng.standard_normal((1, 1, 2, 4)).astype(np.float32)
        pk0, nk1, y1, nv1 = sess.run(q1, k1, v1)
        assert pk0.data.shape == (1, 1, 0, 4)
        assert nk1.data.shape == (1, 1, 2, 4)
        np.testing.assert_allclose(nk1.data, k1, atol=1e-5)

        q2 = rng.standard_normal((1, 1, 1, 4)).astype(np.float32)
        k2 = rng.standard_normal((1, 1, 1, 4)).astype(np.float32)
        v2 = rng.standard_normal((1, 1, 1, 4)).astype(np.float32)
        pk1, nk2, y2, nv2 = sess.run(q2, k2, v2)
        # Round 2 past_k MUST have pre-commit shape (1,1,2,4) == k1, and present_k MUST have (1,1,3,4) == concat(k1, k2)
        assert pk1.data.shape == (1, 1, 2, 4)
        assert nk2.data.shape == (1, 1, 3, 4)
        np.testing.assert_allclose(pk1.data, k1, atol=1e-5)
        np.testing.assert_allclose(nk2.data, np.concatenate([k1, k2], axis=2), atol=1e-5)

    # 3. AUTO_POS_IDS external output (prepared before snapshot)
    ppos = tmp_path / f"bug03_{device}_autopos_expose.otplan"
    gpos = Graph(
        [ADD(["x", "pos_ids"], ["y"], dtype="int64")],
        ["x", "pos_ids"],
        ["pos_ids", "y"],
        use_c_vm=True,
    )
    gpos.export_otplan(
        ppos,
        Tensor(1, 4, dtype="int64", data=np.zeros((1, 4), dtype=np.int64)),
        Tensor(1, 4, dtype="int64", data=np.zeros((1, 4), dtype=np.int64)),
        state_pairs={"pos_ids": {"kind": "auto_pos_ids"}},
        expose_state_outputs=True,
    )
    with OTPlanSession(ppos, device=device) as sess:
        x1 = np.array([[10, 20]], dtype=np.int64)
        pos1, y1 = sess.run(x1)
        np.testing.assert_array_equal(pos1.data, np.array([[0, 1]], dtype=np.int64))
        np.testing.assert_array_equal(y1.data, np.array([[10, 21]], dtype=np.int64))
        x2 = np.array([[100]], dtype=np.int64)
        pos2, y2 = sess.run(x2)
        np.testing.assert_array_equal(pos2.data, np.array([[2]], dtype=np.int64))
        np.testing.assert_array_equal(y2.data, np.array([[102]], dtype=np.int64))


def _run_otplan_failure_boundary_suite(tmp_path, device: str):
    """Verify S1_REVIEW_R2.md#L34 boundary: validation failure writes nothing & no state advance;
    mid-execution failure does not publish old-state snapshot/passthrough/const and does not commit.
    """
    from nn import OTPlanSession

    cval = np.array([[5.0, 6.0, 7.0, 8.0]], dtype=np.float32)
    g = Graph(
        [
            Constant([], ["c"], value=cval.copy(), dtype="float32"),
            ADD(["past", "x"], ["present"], dtype="float32"),
            RELU(["present"], ["z"], dtype="float32"),
        ],
        ["x", "past"],
        ["past", "present", "x", "c", "z"],
        use_c_vm=True,
    )
    p_ok = tmp_path / f"bug03_{device}_fail_ok.otplan"
    g.export_otplan(
        p_ok,
        Tensor(1, 4, dtype="float32", data=np.ones((1, 4), dtype=np.float32)),
        Tensor(1, 4, dtype="float32", data=np.zeros((1, 4), dtype=np.float32)),
        state_pairs={"past": {"next_output": "present", "kind": "state"}},
        expose_state_outputs=True,
    )
    one = np.ones((1, 4), dtype=np.float32)

    # 1. Validation failure (invalid last out_buffer): NOTHING written, state stays 2.0
    with OTPlanSession(p_ok, device=device) as sess:
        sess.import_recurrent_state(np.full((1, 4), 2.0, dtype=np.float32).tobytes())
        s_past = np.full((1, 4), -11.0, dtype=np.float32)
        s_pres = np.full((1, 4), -12.0, dtype=np.float32)
        s_x = np.full((1, 4), -13.0, dtype=np.float32)
        s_c = np.full((1, 4), -14.0, dtype=np.float32)
        bad_z = np.full((1, 4, 2), -15.0, dtype=np.float32)[:, :, 0]
        assert not bad_z.flags["C_CONTIGUOUS"]
        with pytest.raises(ValueError, match="C-contiguous"):
            sess.run(one, out_buffers=[s_past, s_pres, s_x, s_c, bad_z])
        np.testing.assert_array_equal(s_past, -11.0)
        np.testing.assert_array_equal(s_pres, -12.0)
        np.testing.assert_array_equal(s_x, -13.0)
        np.testing.assert_array_equal(s_c, -14.0)
        np.testing.assert_array_equal(bad_z, -15.0)
        st = np.frombuffer(sess.export_recurrent_state(), dtype=np.float32).reshape(1, 4)
        np.testing.assert_array_equal(st, 2.0)
        assert sess.state_seq_len == 0

    # 2. Real mid-execution failure: patch step 1 (RELU) opcode to invalid 0x7FFF so step 0 (ADD) runs then step 1 fails
    raw_bad = _patch_otplan_step_opcode(p_ok.read_bytes(), step_index=1, new_opcode=0x7FFF)
    p_bad = tmp_path / f"bug03_{device}_fail_mid.otplan"
    p_bad.write_bytes(raw_bad)
    with OTPlanSession(p_bad, device=device) as sess:
        sess.import_recurrent_state(np.full((1, 4), 2.0, dtype=np.float32).tobytes())
        s_past = np.full((1, 4), -21.0, dtype=np.float32)
        s_pres = np.full((1, 4), -22.0, dtype=np.float32)
        s_x = np.full((1, 4), -23.0, dtype=np.float32)
        s_c = np.full((1, 4), -24.0, dtype=np.float32)
        s_z = np.full((1, 4), -25.0, dtype=np.float32)
        with pytest.raises(RuntimeError):
            sess.run(one, out_buffers=[s_past, s_pres, s_x, s_c, s_z])
        # Old-state snapshot (past), passthrough (x), and constant (c) MUST NOT be published on mid-exec failure!
        np.testing.assert_array_equal(s_past, -21.0)
        np.testing.assert_array_equal(s_x, -23.0)
        np.testing.assert_array_equal(s_c, -24.0)
        # On CPU, step 0 (ADD past+x -> present) ran before step 1 failed, proving past was read from state (2.0), not -21.0
        if device == "cpu":
            np.testing.assert_array_equal(s_pres, 3.0)
        # Explicit commit MUST NOT have run: persistent state stays 2.0 and seq_len stays 0!
        st = np.frombuffer(sess.export_recurrent_state(), dtype=np.float32).reshape(1, 4)
        np.testing.assert_array_equal(st, 2.0)
        assert sess.state_seq_len == 0


@pytest.mark.parametrize("outputs", [["x", "y"], ["y", "x"], ["x", "x"], ["y", "y"]])
def test_bug03b_cpu_otplan_passthrough_and_duplicate_outputs_static_and_dynamic(tmp_path, outputs):
    _run_otplan_passthrough_and_duplicate_suite(tmp_path, "cpu", outputs)


def test_bug03b_cpu_otplan_zero_step_passthrough_and_constants(tmp_path):
    _run_otplan_zero_step_and_constants_suite(tmp_path, "cpu")


def test_bug03b_cpu_otplan_old_and_new_state_outputs_both_orders_and_two_rounds(tmp_path):
    _run_otplan_state_outputs_suite(tmp_path, "cpu")


def test_bug03b_cpu_otplan_failure_boundary_validation_vs_mid_exec(tmp_path):
    _run_otplan_failure_boundary_suite(tmp_path, "cpu")


def _run_otplan_direct_ctypes_static_suite(tmp_path, device: str):
    """Direct ctypes otplan_execute (static) proof on passthrough [x, y] and stateful [past, present]."""
    import ctypes
    from nn import OTPlanSession

    # 1. Static [x, y] via direct ctypes otplan_execute
    p1 = tmp_path / f"bug03_{device}_ctypes_xy.otplan"
    g1 = Graph([RELU(["x"], ["y"], dtype="float32")], ["x"], ["x", "y"], use_c_vm=True)
    g1.export_otplan(p1, Tensor(4, dtype="float32", data=np.zeros(4, dtype=np.float32)))
    with OTPlanSession(p1, device=device) as sess:
        x = np.array([-4.0, 2.0, -3.0, 7.0], dtype=np.float32)
        x.flags.writeable = False
        ox = np.full(4, -50.0, dtype=np.float32)
        oy = np.full(4, -60.0, dtype=np.float32)
        in_p = (ctypes.c_void_p * 1)(x.ctypes.data)
        out_p = (ctypes.c_void_p * 2)(ox.ctypes.data, oy.ctypes.data)
        assert sess._lib.otplan_execute(sess._handle, in_p, out_p) == 1
        np.testing.assert_array_equal(ox, x)
        np.testing.assert_array_equal(oy, np.array([0.0, 2.0, 0.0, 7.0], dtype=np.float32))

    # 2. Static [past, present] via direct ctypes otplan_execute (2 rounds: (2,3) -> (3,4))
    p2 = tmp_path / f"bug03_{device}_ctypes_state.otplan"
    g2 = Graph([ADD(["past", "x"], ["present"], dtype="float32")], ["x", "past"], ["past", "present"], use_c_vm=True)
    g2.export_otplan(
        p2,
        Tensor(1, 4, dtype="float32", data=np.ones((1, 4), dtype=np.float32)),
        Tensor(1, 4, dtype="float32", data=np.zeros((1, 4), dtype=np.float32)),
        state_pairs={"past": {"next_output": "present", "kind": "state"}},
        expose_state_outputs=True,
    )
    with OTPlanSession(p2, device=device) as sess:
        sess.import_recurrent_state(np.full((1, 4), 2.0, dtype=np.float32).tobytes())
        one = np.ones((1, 4), dtype=np.float32)
        op1 = np.full((1, 4), -1.0, dtype=np.float32)
        on1 = np.full((1, 4), -2.0, dtype=np.float32)
        in_p = (ctypes.c_void_p * 1)(one.ctypes.data)
        out_p1 = (ctypes.c_void_p * 2)(op1.ctypes.data, on1.ctypes.data)
        assert sess._lib.otplan_execute(sess._handle, in_p, out_p1) == 1
        np.testing.assert_array_equal(op1, 2.0)
        np.testing.assert_array_equal(on1, 3.0)

        op2 = np.full((1, 4), -3.0, dtype=np.float32)
        on2 = np.full((1, 4), -4.0, dtype=np.float32)
        out_p2 = (ctypes.c_void_p * 2)(op2.ctypes.data, on2.ctypes.data)
        assert sess._lib.otplan_execute(sess._handle, in_p, out_p2) == 1
        np.testing.assert_array_equal(op2, 3.0)
        np.testing.assert_array_equal(on2, 4.0)


def test_bug03b_cpu_otplan_direct_ctypes_static_passthrough_and_state(tmp_path):
    _run_otplan_direct_ctypes_static_suite(tmp_path, "cpu")


# ---------------------------------------------------------------------------
# BUG-03C: CUDA .otplan (host-sim & real CUDA; device state D2H + decode guard)
# ---------------------------------------------------------------------------


def _require_cuda_available():
    import nn

    if not nn.cuda_is_available():
        pytest.skip("CUDA backend library not loaded/available")


@pytest.mark.parametrize("outputs", [["x", "y"], ["y", "x"], ["x", "x"], ["y", "y"]])
def test_bug03c_cuda_otplan_passthrough_and_duplicate_outputs_static_and_dynamic(tmp_path, outputs):
    _require_cuda_available()
    _run_otplan_passthrough_and_duplicate_suite(tmp_path, "cuda", outputs)


def test_bug03c_cuda_otplan_zero_step_passthrough_and_constants_mmap_no_crash(tmp_path):
    """Covers zero-step [x] and mmap PROT_READ constant outputs ['c','y'], ['y','c'], ['c','c'] (pre-fix SIGSEGV)."""
    _require_cuda_available()
    _run_otplan_zero_step_and_constants_suite(tmp_path, "cuda")


def test_bug03c_cuda_otplan_old_and_new_state_outputs_and_inplace_device_state_d2h(tmp_path):
    """Covers [past, present] / [present, past], growing KV_SEQ, AUTO_POS_IDS, AND in-place device-only state D2H."""
    _require_cuda_available()
    from nn import OTPlanSession

    _run_otplan_state_outputs_suite(tmp_path, "cuda")

    # Dedicated device-only in-place state proof (S1_REVIEW_R2.md#L34):
    # With expose_state_outputs=False, `present` is hidden and in-place aliased to `sb.dev_ptr`,
    # so `graph_plan_execute` updates ONLY `sb.dev_ptr` while host `sb.data_ptr()` remains stale (0.0).
    # Exposing `past` as an external output MUST snapshot the valid device copy `sb.dev_ptr` via D2H!
    p_dev = tmp_path / "bug03c_cuda_inplace_dev_only_state.otplan"
    g_dev = Graph(
        [
            Constant([], ["zero"], value=np.zeros((1, 4), dtype=np.float32), dtype="float32"),
            ADD(["past", "x"], ["present"], dtype="float32"),
            ADD(["present", "zero"], ["y"], dtype="float32"),
        ],
        ["x", "past"],
        ["past", "y", "present"],
        use_c_vm=True,
    )
    g_dev.export_otplan(
        p_dev,
        Tensor(1, 4, dtype="float32", data=np.ones((1, 4), dtype=np.float32)),
        Tensor(1, 4, dtype="float32", data=np.zeros((1, 4), dtype=np.float32)),
        state_pairs={"past": {"next_output": "present", "kind": "state"}},
        expose_state_outputs=False,
    )
    with OTPlanSession(p_dev, device="cuda") as sess:
        assert sess.output_names == ["past", "y"]
        # Warmup x=2: writes 2.0 into sb.dev_ptr in-place (host sb.data_ptr() stays 0.0)
        past0, y0 = sess.run(np.full((1, 4), 2.0, dtype=np.float32))
        np.testing.assert_array_equal(past0.data, 0.0)
        np.testing.assert_array_equal(y0.data, 2.0)

        # Round 1 (x=1): MUST read 2.0 from sb.dev_ptr (NOT stale host 0.0!), and produce y=3.0
        one = np.ones((1, 4), dtype=np.float32)
        past1, y1 = sess.run(one)
        np.testing.assert_array_equal(past1.data, 2.0)
        np.testing.assert_array_equal(y1.data, 3.0)

        # Round 2 (x=1): MUST read 3.0 from sb.dev_ptr and produce y=4.0
        past2, y2 = sess.run(one)
        np.testing.assert_array_equal(past2.data, 3.0)
        np.testing.assert_array_equal(y2.data, 4.0)


def test_bug03c_cuda_otplan_decode_fast_path_guards_nondirect_output_slots(tmp_path):
    """Single-input/single-output kv_inplace_active plans whose output is input/const/past MUST bypass decode fast path."""
    _require_cuda_available()
    from nn import FlashAttention, OTPlanSession
    from nn.Operators import Gather

    # Build a 1-input int64 token plan with kv_inplace_active=1 (hidden present_k/v) whose ONLY external output
    # is either passthrough `input_ids`, constant `c_out`, or old state `past_k`!
    rng = np.random.default_rng(20260304)
    emb_w = rng.standard_normal((8, 4)).astype(np.float32)
    c_out_val = np.array([1.25, -2.5, 3.75, -4.0], dtype=np.float32)

    for ext_out_name in ("input_ids", "c_out", "past_k"):
        p = tmp_path / f"bug03c_cuda_decode_guard_{ext_out_name}.otplan"
        ops = [
            Constant([], ["emb_w"], value=emb_w.copy(), dtype="float32"),
            Constant([], ["c_out"], value=c_out_val.copy(), dtype="float32"),
            Gather(["emb_w", "input_ids"], ["h"], axis=0),
            FlashAttention(
                ["h", "h", "h", "", "past_k", "past_v"],
                ["y", "present_k", "present_v"],
                q_num_heads=1,
                kv_num_heads=1,
                scale=0.5,
                is_causal=1,
            ),
        ]
        g = Graph(
            ops,
            ["input_ids", "past_k", "past_v"],
            [ext_out_name, "present_k", "present_v"],
            use_c_vm=True,
        )
        g.export_otplan(
            p,
            Tensor(1, 4, dtype="int64", data=np.zeros((1, 4), dtype=np.int64)),
            Tensor(1, 1, 6, 4, dtype="float32", data=np.zeros((1, 1, 6, 4), dtype=np.float32)),
            Tensor(1, 1, 6, 4, dtype="float32", data=np.zeros((1, 1, 6, 4), dtype=np.float32)),
            state_pairs={
                "past_k": {"next_output": "present_k", "kind": "kv_seq", "max_seq_len": 6},
                "past_v": {"next_output": "present_v", "kind": "kv_seq", "max_seq_len": 6},
            },
            expose_state_outputs=False,
        )
        with OTPlanSession(p, device="cuda") as sess:
            assert sess.num_inputs == 1 and sess.num_outputs == 1
            assert sess.kv_inplace_active is True

            # Prefill 2 tokens
            tok_prefill = np.array([[1, 3]], dtype=np.int64)
            out0 = sess.run(tok_prefill)
            if ext_out_name == "input_ids":
                np.testing.assert_array_equal(out0.data, tok_prefill)
            elif ext_out_name == "c_out":
                np.testing.assert_array_equal(out0.data, c_out_val)
            else:
                assert out0.data.shape == (1, 1, 0, 4)

            # Decode 1 token (would hit L2137 decode fast path if unguarded!)
            tok_dec = np.array([[5]], dtype=np.int64)
            out1 = sess.run(tok_dec)
            assert sess.cuda_graph_captured is False
            if ext_out_name == "input_ids":
                np.testing.assert_array_equal(out1.data, tok_dec)
            elif ext_out_name == "c_out":
                np.testing.assert_array_equal(out1.data, c_out_val)
            else:
                # past_k BEFORE decode step has 2 tokens matching emb_w[[1, 3]]
                assert out1.data.shape == (1, 1, 2, 4)
                np.testing.assert_allclose(out1.data[0, 0], emb_w[[1, 3]], atol=1e-5)

            # Second decode step: past_k now has 3 tokens matching emb_w[[1, 3, 5]]!
            tok_dec2 = np.array([[2]], dtype=np.int64)
            out2 = sess.run(tok_dec2)
            assert sess.cuda_graph_captured is False
            if ext_out_name == "input_ids":
                np.testing.assert_array_equal(out2.data, tok_dec2)
            elif ext_out_name == "c_out":
                np.testing.assert_array_equal(out2.data, c_out_val)
            else:
                assert out2.data.shape == (1, 1, 3, 4)
                np.testing.assert_allclose(out2.data[0, 0], emb_w[[1, 3, 5]], atol=1e-5)


def test_bug03c_cuda_otplan_failure_boundary_validation_vs_mid_exec(tmp_path):
    _require_cuda_available()
    _run_otplan_failure_boundary_suite(tmp_path, "cuda")


def test_bug03c_cuda_otplan_direct_ctypes_static_passthrough_and_state(tmp_path):
    _require_cuda_available()
    _run_otplan_direct_ctypes_static_suite(tmp_path, "cuda")
