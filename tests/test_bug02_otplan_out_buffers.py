import ctypes
import os
from pathlib import Path
import shutil
import subprocess
import numpy as np
import pytest

import nn
from nn import (
    FlashAttention,
    Graph,
    MambaSelectiveScan,
    OTPlanSession,
    Tensor,
    cuda_is_available,
    cuda_reset_stats,
    cuda_runtime_stats,
)
from nn.Operators import (
    ADD,
    Attention,
    Cast,
    CausalConvWithState,
    Constant,
    Gather,
    MatMul,
    RELU,
    Transpose,
)


REPO_ROOT = Path(__file__).resolve().parents[1]


def _clean_compiler_env() -> dict:
    env = dict(os.environ)
    for k in ("LD_PRELOAD", "ASAN_OPTIONS", "UBSAN_OPTIONS", "TENSOR_OPS_LIB"):
        env.pop(k, None)
    if not env.get("CXX"):
        for candidate in ("g++", "g++-14", "g++-13", "g++-12", "g++-11", "g++-10", "clang++"):
            exe = shutil.which(candidate)
            if not exe:
                continue
            probe = subprocess.run(
                [exe, "-std=c++20", "-x", "c++", "-", "-fsyntax-only"],
                input="int main() { return 0; }\n",
                text=True,
                capture_output=True,
            )
            if probe.returncode == 0:
                env["CXX"] = candidate
                break
    return env


@pytest.fixture(scope="module", autouse=True)
def _bug02_cuda_backend(tmp_path_factory):
    prev_env = os.environ.get("TENSOR_OPS_CUDA_LIB")
    if os.environ.get("BUG02_USE_EXISTING_CUDA_LIB") == "1" and prev_env and Path(prev_env).exists():
        nn.load_cuda_backend(prev_env, force_reload=True)
        try:
            yield Path(prev_env)
        finally:
            nn.set_default_device("cpu")
            nn.unload_cuda_backend()
        return

    so_dir = tmp_path_factory.mktemp("bug02_cuda_sim")
    so_path = so_dir / "tensor_ops_cuda_bug02_sim.so"
    script = REPO_ROOT / "tools/commands/build_cuda_runtime.sh"
    subprocess.run(
        ["bash", "--norc", str(script), "--simulate-host", "--force", "--output", str(so_path)],
        cwd=str(REPO_ROOT),
        env=_clean_compiler_env(),
        check=True,
        capture_output=True,
        text=True,
    )
    os.environ["TENSOR_OPS_CUDA_LIB"] = str(so_path)
    nn.load_cuda_backend(str(so_path), force_reload=True)
    try:
        yield so_path
    finally:
        nn.set_default_device("cpu")
        nn.unload_cuda_backend()
        if prev_env is None:
            os.environ.pop("TENSOR_OPS_CUDA_LIB", None)
        else:
            os.environ["TENSOR_OPS_CUDA_LIB"] = prev_env


class _LibSpy:
    def __init__(self, real_lib, *, readonly_cap_override=None, hide_readonly_cap=False):
        self._real = real_lib
        self._readonly_cap_override = readonly_cap_override
        self._hide_readonly_cap = hide_readonly_cap
        self.static_calls = 0
        self.dyn_null_queries = 0
        self.dyn_exec_calls = 0

    def reset(self):
        self.static_calls = 0
        self.dyn_null_queries = 0
        self.dyn_exec_calls = 0

    def otplan_execute(self, *args):
        self.static_calls += 1
        return self._real.otplan_execute(*args)

    def otplan_execute_dynamic(self, handle, in_bufs, in_nd, in_shps, out_bufs, out_nd, out_shps, out_nb):
        if not bool(out_bufs):
            self.dyn_null_queries += 1
        else:
            self.dyn_exec_calls += 1
        return self._real.otplan_execute_dynamic(handle, in_bufs, in_nd, in_shps, out_bufs, out_nd, out_shps, out_nb)

    def __getattr__(self, name):
        if name == "otplan_dynamic_query_is_readonly":
            if self._hide_readonly_cap:
                raise AttributeError(name)
            if self._readonly_cap_override is not None:
                return lambda: int(self._readonly_cap_override)
        return getattr(self._real, name)


def _attach_spy(sess: OTPlanSession, **kwargs) -> _LibSpy:
    spy = _LibSpy(sess._lib, **kwargs)
    sess._lib = spy
    return spy


def _make_guarded_buffer(shape: tuple[int, ...], dtype, sentinel: float = -777.0, pad_elems: int = 8):
    np_dt = np.dtype(dtype)
    elem_cnt = 1
    for d in shape:
        elem_cnt *= int(d)
    backing = np.full((elem_cnt + 2 * pad_elems,), sentinel, dtype=np_dt)
    view = backing[pad_elems : pad_elems + elem_cnt].reshape(shape)
    return backing, view, pad_elems, elem_cnt


def _assert_guards_intact(backing: np.ndarray, pad_elems: int, elem_cnt: int, sentinel: float = -777.0):
    np.testing.assert_array_equal(backing[:pad_elems], np.full((pad_elems,), sentinel, dtype=backing.dtype))
    np.testing.assert_array_equal(
        backing[pad_elems + elem_cnt :],
        np.full((pad_elems,), sentinel, dtype=backing.dtype),
    )


def _cuda_d2h_bytes(sess: OTPlanSession) -> int:
    fn = sess._lib.cuda_backend_d2h_bytes
    fn.argtypes = []
    fn.restype = ctypes.c_size_t
    return int(fn())


def _devices():
    return ["cpu", "cuda"] if cuda_is_available() else ["cpu"]


def _export_relu_plan(path: Path, n: int = 4) -> Path:
    g = Graph([RELU(["x"], ["y"], dtype="float32")], ["x"], ["y"], optimize_ir=False)
    g.export_otplan(path, Tensor(n, dtype="float32", data=np.zeros(n, dtype=np.float32)))
    return path


def _export_add2_plan(path: Path, n: int = 4) -> Path:
    g = Graph([ADD(["a", "b"], ["y"], dtype="float32")], ["a", "b"], ["y"], optimize_ir=False)
    g.export_otplan(
        path,
        Tensor(n, dtype="float32", data=np.zeros(n, dtype=np.float32)),
        Tensor(n, dtype="float32", data=np.zeros(n, dtype=np.float32)),
    )
    return path


def _export_multi_out_plan(path: Path, n: int = 4) -> Path:
    g = Graph(
        [RELU(["x"], ["y0"], dtype="float32"), ADD(["x", "x"], ["y1"], dtype="float32")],
        ["x"],
        ["y0", "y1"],
        optimize_ir=False,
    )
    g.export_otplan(path, Tensor(n, dtype="float32", data=np.zeros(n, dtype=np.float32)))
    return path


def _export_kv_lm_plan(
    path: Path,
    *,
    vocab: int = 16,
    hidden: int = 8,
    heads: int = 2,
    max_seq: int = 8,
    transpose_out: bool = False,
    expose_state_outputs: bool = False,
    growing_qk_out: bool = False,
) -> Path:
    rng = np.random.default_rng(20260201)
    head_dim = hidden // heads
    emb_w = (rng.standard_normal((vocab, hidden)) * 0.15).astype(np.float32)
    wq = (rng.standard_normal((hidden, hidden)) * 0.15).astype(np.float32)
    wk = (rng.standard_normal((hidden, hidden)) * 0.15).astype(np.float32)
    wv = (rng.standard_normal((hidden, hidden)) * 0.15).astype(np.float32)
    lm_w = (rng.standard_normal((hidden, vocab)) * 0.15).astype(np.float32)

    ops = [
        Constant([], ["emb"], value=emb_w, dtype="float32", version="17"),
        Constant([], ["wq"], value=wq, dtype="float32", version="17"),
        Constant([], ["wk"], value=wk, dtype="float32", version="17"),
        Constant([], ["wv"], value=wv, dtype="float32", version="17"),
        Gather(["emb", "ids"], ["h"], axis=0, dtype="float32", version="13"),
        MatMul(["h", "wq"], ["q"], dtype="float32", version="13"),
        MatMul(["h", "wk"], ["k"], dtype="float32", version="13"),
        MatMul(["h", "wv"], ["v"], dtype="float32", version="13"),
    ]
    if growing_qk_out:
        ops.append(
            Attention(
                ["q", "k", "v", "", "past_k", "past_v"],
                ["ay_ext", "", "", "qk_out"],
                q_num_heads=heads,
                kv_num_heads=heads,
                is_causal=1,
                qk_matmul_output_mode=3,
                dtype="float32",
            )
        )
        ops.append(
            FlashAttention(
                ["q", "k", "v", "", "past_k", "past_v"],
                ["attn_y", "pres_k", "pres_v"],
                q_num_heads=heads,
                kv_num_heads=heads,
                is_causal=1,
                dtype="float32",
            )
        )
        out_names = ["qk_out", "pres_k", "pres_v"]
    else:
        ops.append(
            FlashAttention(
                ["q", "k", "v", "", "past_k", "past_v"],
                ["attn_y", "pres_k", "pres_v"],
                q_num_heads=heads,
                kv_num_heads=heads,
                is_causal=1,
                dtype="float32",
            )
        )
        if transpose_out:
            ops.append(Transpose(["attn_y"], ["logits"], perm=[0, 2, 1], dtype="float32", version="13"))
        else:
            ops.append(Constant([], ["lm_w"], value=lm_w, dtype="float32", version="17"))
            ops.append(MatMul(["attn_y", "lm_w"], ["logits"], dtype="float32", version="13"))
        out_names = ["logits", "pres_k", "pres_v"]

    g = Graph(ops, ["ids", "past_k", "past_v"], out_names, optimize_ir=False)
    g.export_otplan(
        path,
        Tensor(1, max_seq, dtype="int64", data=np.zeros((1, max_seq), dtype=np.int64)),
        Tensor(1, heads, max_seq, head_dim, dtype="float32", data=np.zeros((1, heads, max_seq, head_dim), dtype=np.float32)),
        Tensor(1, heads, max_seq, head_dim, dtype="float32", data=np.zeros((1, heads, max_seq, head_dim), dtype=np.float32)),
        prefer_cuda=True,
        state_pairs={
            "past_k": {"next_output": "pres_k", "kind": "kv_seq", "max_seq_len": max_seq},
            "past_v": {"next_output": "pres_v", "kind": "kv_seq", "max_seq_len": max_seq},
        },
        expose_state_outputs=expose_state_outputs,
    )
    return path


def _export_mamba_plan(path: Path, max_l: int = 8) -> Path:
    rng = np.random.default_rng(7702)
    B, D, K, N = 1, 8, 4, 4
    w_conv = (rng.standard_normal((D, 1, K)) * 0.2).astype(np.float32)
    b_conv = (rng.standard_normal((D,)) * 0.05).astype(np.float32)
    a_ssm = (-np.exp(rng.uniform(-1.0, 0.0, size=(D, N)))).astype(np.float32)
    d_skip = (rng.standard_normal((D,)) * 0.1).astype(np.float32)
    ops = [
        Constant([], ["wc"], value=w_conv, dtype="float32", version="17"),
        Constant([], ["bc"], value=b_conv, dtype="float32", version="17"),
        Constant([], ["assm"], value=a_ssm, dtype="float32", version="17"),
        Constant([], ["dsk"], value=d_skip, dtype="float32", version="17"),
        CausalConvWithState(["u", "wc", "bc", "past_c"], ["conv_y", "pres_c"], activation="silu", dtype="float32"),
        MambaSelectiveScan(
            ["conv_y", "dt", "assm", "b_t", "c_t", "dsk", "", "", "past_s"],
            ["y", "pres_s"],
            delta_softplus=1,
            channel_last=0,
            dtype="float32",
        ),
    ]
    g = Graph(ops, ["u", "dt", "b_t", "c_t", "past_c", "past_s"], ["y", "pres_c", "pres_s"], optimize_ir=False)
    g.export_otplan(
        path,
        Tensor(B, D, max_l, dtype="float32", data=np.zeros((B, D, max_l), dtype=np.float32)),
        Tensor(B, D, max_l, dtype="float32", data=np.zeros((B, D, max_l), dtype=np.float32)),
        Tensor(B, N, max_l, dtype="float32", data=np.zeros((B, N, max_l), dtype=np.float32)),
        Tensor(B, N, max_l, dtype="float32", data=np.zeros((B, N, max_l), dtype=np.float32)),
        Tensor(B, D, K - 1, dtype="float32", data=np.zeros((B, D, K - 1), dtype=np.float32)),
        Tensor(B, D, N, dtype="float32", data=np.zeros((B, D, N), dtype=np.float32)),
        state_pairs={
            "past_c": {"next_output": "pres_c", "kind": "state"},
            "past_s": {"next_output": "pres_s", "kind": "state"},
        },
    )
    return path


def _export_kv_capacity_plan(path: Path, *, max_k: int = 6, max_v: int = 6, expose: bool = True) -> Path:
    outputs = ["past_k", "present_k", "y", "present_v"] if expose else ["y", "present_k", "present_v"]
    g = Graph(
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
        outputs,
        use_c_vm=True,
    )

    def sample(n: int) -> Tensor:
        return Tensor(1, 1, n, 4, dtype="float32", data=np.zeros((1, 1, n, 4), dtype=np.float32))

    g.export_otplan(
        path,
        *[sample(n) for n in (4, 4, 4, max_k, max_v)],
        state_pairs={
            "past_k": {"next_output": "present_k", "kind": "kv_seq", "max_seq_len": max_k},
            "past_v": {"next_output": "present_v", "kind": "kv_seq", "max_seq_len": max_v},
        },
        expose_state_outputs=expose,
    )
    return path


def _export_auto_pos_only_plan(path: Path, max_seq: int = 8) -> Path:
    g = Graph([ADD(["x", "pos_ids"], ["y"], dtype="int64")], ["x", "pos_ids"], ["y"], optimize_ir=False)
    g.export_otplan(
        path,
        Tensor(1, max_seq, dtype="int64", data=np.zeros((1, max_seq), dtype=np.int64)),
        Tensor(1, max_seq, dtype="int64", data=np.zeros((1, max_seq), dtype=np.int64)),
        state_pairs={"pos_ids": {"kind": "auto_pos_ids"}},
    )
    return path


def _export_paged_kv_only_plan(path: Path) -> Path:
    g = Graph(
        [
            ADD(["x", "past_paged"], ["pres_paged"], dtype="float32"),
            RELU(["pres_paged"], ["y"], dtype="float32"),
        ],
        ["x", "past_paged"],
        ["y", "pres_paged"],
        optimize_ir=False,
    )
    g.export_otplan(
        path,
        Tensor(1, 4, dtype="float32", data=np.zeros((1, 4), dtype=np.float32)),
        Tensor(1, 4, dtype="float32", data=np.zeros((1, 4), dtype=np.float32)),
        state_pairs={"past_paged": {"next_output": "pres_paged", "kind": "paged_kv"}},
    )
    return path


def test_static_valid_zero_copy_and_readonly_input_aliasing(tmp_path):
    p_relu = _export_relu_plan(tmp_path / "relu.otplan", 4)
    p_add2 = _export_add2_plan(tmp_path / "add2.otplan", 4)
    x = np.array([-4.0, 2.0, -3.0, 7.0], dtype=np.float32)

    for dev in _devices():
        with OTPlanSession(p_relu, device=dev) as sess:
            spy = _attach_spy(sess)
            # No out_buffers preserved
            out_alloc = sess.run(x)
            np.testing.assert_allclose(out_alloc.data, [0.0, 2.0, 0.0, 7.0])
            assert spy.static_calls == 1 and spy.dyn_null_queries == 0 and spy.dyn_exec_calls == 0

            # Valid contiguous out_buffers preserves zero-copy on static path
            spy.reset()
            y_buf = np.full(4, -10.0, dtype=np.float32)
            out_zc = sess.run(x, out_buffers=y_buf)
            assert out_zc.data is y_buf
            np.testing.assert_allclose(y_buf, [0.0, 2.0, 0.0, 7.0])
            assert spy.static_calls == 1 and spy.dyn_null_queries == 0 and spy.dyn_exec_calls == 0

            # Single-element list/tuple also allowed for single-output plan
            spy.reset()
            y_buf2 = np.full(4, -11.0, dtype=np.float32)
            out_zc2 = sess.run(x, out_buffers=[y_buf2])
            assert out_zc2.data is y_buf2
            np.testing.assert_allclose(y_buf2, [0.0, 2.0, 0.0, 7.0])
            assert spy.static_calls == 1 and spy.dyn_null_queries == 0 and spy.dyn_exec_calls == 0

        # Positive case: read-only input-vs-input aliasing Add(x, x) -> y
        with OTPlanSession(p_add2, device=dev) as sess:
            spy = _attach_spy(sess)
            y_buf = np.full(4, -5.0, dtype=np.float32)
            out_add = sess.run(x, x, out_buffers=y_buf)
            assert out_add.data is y_buf
            np.testing.assert_allclose(y_buf, 2.0 * x)
            assert spy.static_calls == 1 and spy.dyn_null_queries == 0 and spy.dyn_exec_calls == 0

            # Also dynamic shape with input-vs-input aliasing Add(x2, x2) -> y2
            spy.reset()
            x2 = np.array([-1.5, 3.25], dtype=np.float32)
            y2 = np.full(2, -9.0, dtype=np.float32)
            out_add_dyn = sess.run(x2, x2, out_buffers=y2)
            assert out_add_dyn.data is y2
            np.testing.assert_allclose(y2, 2.0 * x2)
            assert spy.static_calls == 0 and spy.dyn_null_queries == 1 and spy.dyn_exec_calls == 1


def test_invalid_out_buffers_rejected_before_write_and_zero_queries(tmp_path):
    p_relu = _export_relu_plan(tmp_path / "relu.otplan", 4)
    p_multi = _export_multi_out_plan(tmp_path / "multi.otplan", 4)
    p_fp8 = tmp_path / "fp8.otplan"
    g_fp8 = Graph([Cast(["x"], ["y"], dtype="float8_e4m3", version="19")], ["x"], ["y"], optimize_ir=False)
    g_fp8.export_otplan(p_fp8, Tensor(4, dtype="float32", data=np.zeros(4, dtype=np.float32)))

    x = np.array([-4.0, 2.0, -3.0, 7.0], dtype=np.float32)

    for dev in _devices():
        with OTPlanSession(p_relu, device=dev) as sess:
            spy = _attach_spy(sess)

            # 1. Exact BUG-02 repro: strided non-contiguous view base[:, 0]
            base = np.full((4, 2), -10.0, dtype=np.float32)
            with pytest.raises(ValueError, match="C-contiguous"):
                sess.run(x, out_buffers=base[:, 0])
            np.testing.assert_array_equal(base, np.full((4, 2), -10.0, dtype=np.float32))
            assert (spy.static_calls, spy.dyn_null_queries, spy.dyn_exec_calls) == (0, 0, 0)

            # 2. Reversed non-contiguous view
            rev_base = np.full(4, -12.0, dtype=np.float32)
            with pytest.raises(ValueError, match="C-contiguous"):
                sess.run(x, out_buffers=rev_base[::-1])
            np.testing.assert_array_equal(rev_base, np.full(4, -12.0, dtype=np.float32))
            assert (spy.static_calls, spy.dyn_null_queries, spy.dyn_exec_calls) == (0, 0, 0)

            # 3. Read-only buffer
            ro = np.full(4, -13.0, dtype=np.float32)
            ro.flags.writeable = False
            with pytest.raises(ValueError, match="writeable"):
                sess.run(x, out_buffers=ro)
            np.testing.assert_array_equal(ro, np.full(4, -13.0, dtype=np.float32))
            assert (spy.static_calls, spy.dyn_null_queries, spy.dyn_exec_calls) == (0, 0, 0)

            # 4. Wrong storage dtype
            bad_dt = np.full(4, -14.0, dtype=np.float64)
            with pytest.raises(ValueError, match="storage dtype"):
                sess.run(x, out_buffers=bad_dt)
            np.testing.assert_array_equal(bad_dt, np.full(4, -14.0, dtype=np.float64))
            assert (spy.static_calls, spy.dyn_null_queries, spy.dyn_exec_calls) == (0, 0, 0)

            # 5. Wrong count / wrong type
            for bad_out in ([], [np.zeros(4, np.float32), np.zeros(4, np.float32)], 12345, [1.0, 2.0, 3.0, 4.0]):
                with pytest.raises(ValueError):
                    sess.run(x, out_buffers=bad_out)
            assert (spy.static_calls, spy.dyn_null_queries, spy.dyn_exec_calls) == (0, 0, 0)

            # 6. Wrong shape / insufficient capacity
            small = np.full(3, -15.0, dtype=np.float32)
            with pytest.raises(ValueError, match="shape"):
                sess.run(x, out_buffers=small)
            np.testing.assert_array_equal(small, np.full(3, -15.0, dtype=np.float32))
            assert (spy.static_calls, spy.dyn_null_queries, spy.dyn_exec_calls) == (0, 0, 0)

            # 7. Direct input overlap & partial slice overlap
            shared = np.array([-4.0, 2.0, -3.0, 7.0, -1.0, 5.0], dtype=np.float32)
            orig_shared = shared.copy()
            with pytest.raises(ValueError, match="aliases|overlaps"):
                sess.run(shared[:4], out_buffers=shared[:4])
            with pytest.raises(ValueError, match="aliases|overlaps"):
                sess.run(shared[:4], out_buffers=shared[2:6])
            np.testing.assert_array_equal(shared, orig_shared)
            assert (spy.static_calls, spy.dyn_null_queries, spy.dyn_exec_calls) == (0, 0, 0)

            # 8. Raw input copy alias: x = base[::-1], out_buffers = base
            alias_base = np.array([-4.0, 2.0, -3.0, 7.0], dtype=np.float32)
            alias_orig = alias_base.copy()
            with pytest.raises(ValueError, match="aliases raw input"):
                sess.run(alias_base[::-1], out_buffers=alias_base)
            np.testing.assert_array_equal(alias_base, alias_orig)
            assert (spy.static_calls, spy.dyn_null_queries, spy.dyn_exec_calls) == (0, 0, 0)

            # Also raw input dtype-conversion copy alias (float64 input, float32 view output)
            f64_base = np.array([-4.0, 2.0, -3.0, 7.0], dtype=np.float64)
            f64_orig = f64_base.copy()
            with pytest.raises(ValueError, match="aliases raw input"):
                sess.run(f64_base, out_buffers=f64_base.view(np.float32)[:4])
            np.testing.assert_array_equal(f64_base, f64_orig)
            assert (spy.static_calls, spy.dyn_null_queries, spy.dyn_exec_calls) == (0, 0, 0)

        # 9. Logical Tensor.dtype mismatch sharing uint8 storage (float8_e4m3 vs uint8)
        with OTPlanSession(p_fp8, device=dev) as sess:
            spy = _attach_spy(sess)
            wrong_t = Tensor(4, dtype="uint8", data=np.full(4, 0xAB, dtype=np.uint8))
            with pytest.raises(ValueError, match="logical Tensor dtype"):
                sess.run(np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32), out_buffers=wrong_t)
            np.testing.assert_array_equal(wrong_t.data, np.full(4, 0xAB, dtype=np.uint8))
            assert (spy.static_calls, spy.dyn_null_queries, spy.dyn_exec_calls) == (0, 0, 0)

            # Matching logical Tensor.dtype succeeds zero-copy
            right_t = Tensor(4, dtype="float8_e4m3", data=np.zeros(4, dtype=np.uint8))
            out_fp8 = sess.run(np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32), out_buffers=right_t)
            assert out_fp8.data is right_t.data
            assert out_fp8.dtype == "float8_e4m3"
            assert spy.static_calls == 1 and spy.dyn_null_queries == 0 and spy.dyn_exec_calls == 0

        # 10. Multi-output last item invalid -> earlier output sentinel MUST remain untouched
        with OTPlanSession(p_multi, device=dev) as sess:
            spy = _attach_spy(sess)
            y0 = np.full(4, -99.0, dtype=np.float32)

            # last item read-only
            y1_ro = np.full(4, -88.0, dtype=np.float32)
            y1_ro.flags.writeable = False
            with pytest.raises(ValueError, match="writeable"):
                sess.run(x, out_buffers=[y0, y1_ro])
            np.testing.assert_array_equal(y0, np.full(4, -99.0, dtype=np.float32))
            np.testing.assert_array_equal(y1_ro, np.full(4, -88.0, dtype=np.float32))

            # last item non-contiguous
            y1_nc_base = np.full((4, 2), -87.0, dtype=np.float32)
            with pytest.raises(ValueError, match="C-contiguous"):
                sess.run(x, out_buffers=[y0, y1_nc_base[:, 0]])
            np.testing.assert_array_equal(y0, np.full(4, -99.0, dtype=np.float32))
            np.testing.assert_array_equal(y1_nc_base, np.full((4, 2), -87.0, dtype=np.float32))

            # last item wrong shape
            y1_bad_shp = np.full(2, -86.0, dtype=np.float32)
            with pytest.raises(ValueError, match="shape"):
                sess.run(x, out_buffers=[y0, y1_bad_shp])
            np.testing.assert_array_equal(y0, np.full(4, -99.0, dtype=np.float32))
            np.testing.assert_array_equal(y1_bad_shp, np.full(2, -86.0, dtype=np.float32))

            # sibling output overlap (same buffer & partial slice overlap)
            with pytest.raises(ValueError, match="overlaps output buffer"):
                sess.run(x, out_buffers=[y0, y0])
            sib = np.full(6, -85.0, dtype=np.float32)
            with pytest.raises(ValueError, match="overlaps output buffer"):
                sess.run(x, out_buffers=[sib[:4], sib[2:6]])
            np.testing.assert_array_equal(y0, np.full(4, -99.0, dtype=np.float32))
            np.testing.assert_array_equal(sib, np.full(6, -85.0, dtype=np.float32))

            # last item overlaps input
            x_copy = x.copy()
            with pytest.raises(ValueError, match="aliases|overlaps"):
                sess.run(x_copy, out_buffers=[y0, x_copy])
            np.testing.assert_array_equal(y0, np.full(4, -99.0, dtype=np.float32))
            np.testing.assert_array_equal(x_copy, x)
            assert (spy.static_calls, spy.dyn_null_queries, spy.dyn_exec_calls) == (0, 0, 0)


def test_native_ctypes_pre_exec_validation_static_and_dynamic(tmp_path):
    p_multi = _export_multi_out_plan(tmp_path / "multi.otplan", 4)
    p_add2 = _export_add2_plan(tmp_path / "add2.otplan", 4)

    for dev in _devices():
        # Static & dynamic native ctypes validation (active and hibernated)
        for hib in (False, True):
            with OTPlanSession(p_multi, device=dev) as sess:
                if hib:
                    sess.hibernate()
                    assert sess.is_hibernated is True

                buf = np.array([-4.0, 2.0, -3.0, 7.0, -50.0, -51.0], dtype=np.float32)
                buf_orig = buf.copy()
                y0 = np.full(4, -99.0, dtype=np.float32)
                y1 = np.full(4, -88.0, dtype=np.float32)

                # Static ctypes: output overlaps input
                in_p = (ctypes.c_void_p * 1)(buf[:4].ctypes.data)
                out_p_ov = (ctypes.c_void_p * 2)(y0.ctypes.data, buf[2:6].ctypes.data)
                assert sess._lib.otplan_execute(sess._handle, in_p, out_p_ov) == 0
                assert sess.is_hibernated is hib
                np.testing.assert_array_equal(y0, np.full(4, -99.0, dtype=np.float32))
                np.testing.assert_array_equal(buf, buf_orig)

                # Static ctypes: sibling outputs overlap
                out_p_sib = (ctypes.c_void_p * 2)(y0.ctypes.data, y0.ctypes.data)
                assert sess._lib.otplan_execute(sess._handle, in_p, out_p_sib) == 0
                assert sess.is_hibernated is hib
                np.testing.assert_array_equal(y0, np.full(4, -99.0, dtype=np.float32))

                # Static ctypes: NULL last output
                out_p_null = (ctypes.c_void_p * 2)(y0.ctypes.data, 0)
                assert sess._lib.otplan_execute(sess._handle, in_p, out_p_null) == 0
                assert sess.is_hibernated is hib
                np.testing.assert_array_equal(y0, np.full(4, -99.0, dtype=np.float32))

                # Dynamic ctypes (DIRECT non-NULL output_buffers WITHOUT prior NULL query!):
                in_nd = (ctypes.c_int * 1)(1)
                in_shp0 = (ctypes.c_int * 8)(3)
                in_shps = (ctypes.POINTER(ctypes.c_int) * 1)(ctypes.cast(in_shp0, ctypes.POINTER(ctypes.c_int)))
                out_nd = (ctypes.c_int * 2)()
                out_shp_arrs = [(ctypes.c_int * 8)() for _ in range(2)]
                out_shps = (ctypes.POINTER(ctypes.c_int) * 2)(
                    *[ctypes.cast(a, ctypes.POINTER(ctypes.c_int)) for a in out_shp_arrs]
                )
                out_nb = (ctypes.c_size_t * 2)()

                # Direct dynamic overlap (in[:3] vs out[1:4])
                out_dyn_ov = (ctypes.c_void_p * 2)(y0.ctypes.data, buf[1:4].ctypes.data)
                assert (
                    sess._lib.otplan_execute_dynamic(
                        sess._handle, in_p, in_nd, in_shps, out_dyn_ov, out_nd, out_shps, out_nb
                    )
                    == 0
                )
                assert sess.is_hibernated is hib
                np.testing.assert_array_equal(y0, np.full(4, -99.0, dtype=np.float32))
                np.testing.assert_array_equal(buf, buf_orig)

                # Direct dynamic sibling overlap
                out_dyn_sib = (ctypes.c_void_p * 2)(y0.ctypes.data, y0.ctypes.data)
                assert (
                    sess._lib.otplan_execute_dynamic(
                        sess._handle, in_p, in_nd, in_shps, out_dyn_sib, out_nd, out_shps, out_nb
                    )
                    == 0
                )
                assert sess.is_hibernated is hib
                np.testing.assert_array_equal(y0, np.full(4, -99.0, dtype=np.float32))

                # Direct dynamic NULL last output
                out_dyn_null = (ctypes.c_void_p * 2)(y0.ctypes.data, 0)
                assert (
                    sess._lib.otplan_execute_dynamic(
                        sess._handle, in_p, in_nd, in_shps, out_dyn_null, out_nd, out_shps, out_nb
                    )
                    == 0
                )
                assert sess.is_hibernated is hib
                np.testing.assert_array_equal(y0, np.full(4, -99.0, dtype=np.float32))

                # Valid direct dynamic execution succeeds and writes exact 3 elements
                out_dyn_ok = (ctypes.c_void_p * 2)(y0.ctypes.data, y1.ctypes.data)
                assert (
                    sess._lib.otplan_execute_dynamic(
                        sess._handle, in_p, in_nd, in_shps, out_dyn_ok, out_nd, out_shps, out_nb
                    )
                    == 1
                )
                assert sess.is_hibernated is False
                np.testing.assert_allclose(y0[:3], [0.0, 2.0, 0.0])
                assert y0[3] == -99.0
                np.testing.assert_allclose(y1[:3], [-8.0, 4.0, -6.0])
                assert y1[3] == -88.0

        # Direct ctypes input-vs-input aliasing Add(x, x) -> y allowed
        with OTPlanSession(p_add2, device=dev) as sess:
            x = np.array([-4.0, 2.0, -3.0, 7.0], dtype=np.float32)
            y = np.full(4, -1.0, dtype=np.float32)
            in_p = (ctypes.c_void_p * 2)(x.ctypes.data, x.ctypes.data)
            out_p = (ctypes.c_void_p * 1)(y.ctypes.data)
            assert sess._lib.otplan_execute(sess._handle, in_p, out_p) == 1
            np.testing.assert_allclose(y, 2.0 * x)


def test_dynamic_and_all_state_types_readonly_probe_twin_equivalence(tmp_path):
    p_multi = _export_multi_out_plan(tmp_path / "multi_dyn.otplan", 4)
    p_kv = _export_kv_lm_plan(tmp_path / "kv_state.otplan", expose_state_outputs=True)
    p_mamba = _export_mamba_plan(tmp_path / "mamba_state.otplan")
    p_autopos = _export_auto_pos_only_plan(tmp_path / "autopos_only.otplan")
    p_paged = _export_paged_kv_only_plan(tmp_path / "paged_only.otplan")

    rng = np.random.default_rng(20260202)
    u_m = rng.standard_normal((1, 8, 3)).astype(np.float32)
    dt_m = (rng.standard_normal((1, 8, 3)) * 0.2).astype(np.float32)
    bt_m = (rng.standard_normal((1, 4, 3)) * 0.2).astype(np.float32)
    ct_m = (rng.standard_normal((1, 4, 3)) * 0.2).astype(np.float32)

    for dev in _devices():
        # A. Dynamic stateless multi-output twin (active + hibernated)
        for hib in (False, True):
            with OTPlanSession(p_multi, device=dev) as sa, OTPlanSession(p_multi, device=dev) as sb:
                if hib:
                    sa.hibernate()
                    sb.hibernate()
                spy = _attach_spy(sa)
                x_dyn = np.array([-4.0, 2.0], dtype=np.float32)

                # Structural error -> 0 queries, 0 execs, stays hibernated
                y0 = np.full(2, -91.0, dtype=np.float32)
                y1_nc = np.full((2, 2), -92.0, dtype=np.float32)
                with pytest.raises(ValueError, match="C-contiguous"):
                    sa.run(x_dyn, out_buffers=[y0, y1_nc[:, 0]])
                assert (spy.static_calls, spy.dyn_null_queries, spy.dyn_exec_calls) == (0, 0, 0)
                assert sa.is_hibernated is hib
                np.testing.assert_array_equal(y0, np.full(2, -91.0, dtype=np.float32))
                np.testing.assert_array_equal(y1_nc, np.full((2, 2), -92.0, dtype=np.float32))

                # Shape mismatch on last output -> 1 NULL query, 0 execs, stays hibernated
                spy.reset()
                y1_bad = np.full(3, -93.0, dtype=np.float32)
                with pytest.raises(ValueError, match="shape"):
                    sa.run(x_dyn, out_buffers=[y0, y1_bad])
                assert (spy.static_calls, spy.dyn_null_queries, spy.dyn_exec_calls) == (0, 1, 0)
                assert sa.is_hibernated is hib
                np.testing.assert_array_equal(y0, np.full(2, -91.0, dtype=np.float32))
                np.testing.assert_array_equal(y1_bad, np.full(3, -93.0, dtype=np.float32))

                # Valid dynamic preallocated run matches twin B
                spy.reset()
                y1_ok = np.full(2, -94.0, dtype=np.float32)
                oa = sa.run(x_dyn, out_buffers=[y0, y1_ok])
                ob = sb.run(x_dyn)
                assert (spy.static_calls, spy.dyn_null_queries, spy.dyn_exec_calls) == (0, 1, 1)
                assert oa[0].data is y0 and oa[1].data is y1_ok
                np.testing.assert_allclose(oa[0].data, ob[0].data)
                np.testing.assert_allclose(oa[1].data, ob[1].data)

        # B. Stateful KV (PERSISTENT_KV_SEQ) with expose_state_outputs=True: active + hibernated wake-init deduction!
        with OTPlanSession(p_kv, device=dev) as sa, OTPlanSession(p_kv, device=dev) as sb:
            assert sa._has_state_bindings is True
            assert sa.kv_bytes_per_token > 0
            # Advance both twins by 3 tokens
            pre_ids = np.array([[1, 2, 3]], dtype=np.int64)
            sa.run(pre_ids)
            sb.run(pre_ids)
            assert sa.state_seq_len == 3 and sb.state_seq_len == 3
            kv_snap_before = sa.export_kv_prefix(3)

            spy = _attach_spy(sa)
            step_ids = np.array([[4, 5]], dtype=np.int64)
            out_logits = np.full((1, 2, 16), -40.0, dtype=np.float32)
            out_pk = np.full((1, 2, 5, 4), -41.0, dtype=np.float32)
            out_pv_wrong = np.full((1, 2, 4, 4), -42.0, dtype=np.float32)  # last output wrong seq (4 != 5)
            with pytest.raises(ValueError, match="shape"):
                sa.run(step_ids, out_buffers=[out_logits, out_pk, out_pv_wrong])
            assert (spy.static_calls, spy.dyn_null_queries, spy.dyn_exec_calls) == (0, 1, 0)
            assert sa.state_seq_len == 3
            assert sa.export_kv_prefix(3) == kv_snap_before
            np.testing.assert_array_equal(out_logits, np.full((1, 2, 16), -40.0, dtype=np.float32))
            np.testing.assert_array_equal(out_pk, np.full((1, 2, 5, 4), -41.0, dtype=np.float32))
            np.testing.assert_array_equal(out_pv_wrong, np.full((1, 2, 4, 4), -42.0, dtype=np.float32))

            # Subsequent valid step on A and B must match identically
            spy.reset()
            out_pv_ok = np.full((1, 2, 5, 4), -43.0, dtype=np.float32)
            res_a = sa.run(step_ids, out_buffers=[out_logits, out_pk, out_pv_ok])
            res_b = sb.run(step_ids)
            assert (spy.static_calls, spy.dyn_null_queries, spy.dyn_exec_calls) == (0, 1, 1)
            assert sa.state_seq_len == 5 and sb.state_seq_len == 5
            for ta, tb in zip(res_a, res_b):
                np.testing.assert_allclose(ta.data, tb.data)
            assert sa.export_kv_prefix(5) == sb.export_kv_prefix(5)

            # Now hibernate A (which had seq=5!) and verify wake-init deduction (cur_state_seq=0, KV shape[2]=0)!
            sa.hibernate()
            assert sa.is_hibernated is True
            spy.reset()
            # Passing shape expecting stale pre-hibernate seq=5+2=7 MUST fail and NOT wake A!
            out_l_hib = np.full((1, 2, 16), -50.0, dtype=np.float32)
            out_pk_stale = np.full((1, 2, 7, 4), -51.0, dtype=np.float32)
            out_pv_stale = np.full((1, 2, 7, 4), -52.0, dtype=np.float32)
            with pytest.raises(ValueError, match="shape"):
                sa.run(step_ids, out_buffers=[out_l_hib, out_pk_stale, out_pv_stale])
            assert sa.is_hibernated is True
            assert (spy.static_calls, spy.dyn_null_queries, spy.dyn_exec_calls) == (0, 1, 0)
            np.testing.assert_array_equal(out_l_hib, np.full((1, 2, 16), -50.0, dtype=np.float32))

            # Passing wake-init shape (0 + 2 = 2) wakes A and matches fresh twin B!
            spy.reset()
            sb.reset_state()
            out_pk_wake = np.full((1, 2, 2, 4), -53.0, dtype=np.float32)
            out_pv_wake = np.full((1, 2, 2, 4), -54.0, dtype=np.float32)
            res_a_wake = sa.run(step_ids, out_buffers=[out_l_hib, out_pk_wake, out_pv_wake])
            res_b_fresh = sb.run(step_ids)
            assert sa.is_hibernated is False
            assert sa.state_seq_len == 2 and sb.state_seq_len == 2
            assert (spy.static_calls, spy.dyn_null_queries, spy.dyn_exec_calls) == (0, 1, 1)
            for ta, tb in zip(res_a_wake, res_b_fresh):
                np.testing.assert_allclose(ta.data, tb.data)

        # C. Stateful Mamba (PERSISTENT_STATE): active + hibernated twin equivalence
        for hib in (False, True):
            with OTPlanSession(p_mamba, device=dev) as sa, OTPlanSession(p_mamba, device=dev) as sb:
                assert sa.recurrent_state_bytes > 0
                if not hib:
                    sa.run(u_m[:, :, :2], dt_m[:, :, :2], bt_m[:, :, :2], ct_m[:, :, :2])
                    sb.run(u_m[:, :, :2], dt_m[:, :, :2], bt_m[:, :, :2], ct_m[:, :, :2])
                    rec_snap = sa.export_recurrent_state()
                else:
                    sa.hibernate()
                    sb.hibernate()
                    rec_snap = None
                spy = _attach_spy(sa)
                bad_y = np.full((1, 8, 2), -60.0, dtype=np.float32)  # expects len=1, not 2
                with pytest.raises(ValueError, match="shape"):
                    sa.run(u_m[:, :, 2:3], dt_m[:, :, 2:3], bt_m[:, :, 2:3], ct_m[:, :, 2:3], out_buffers=bad_y)
                assert (spy.static_calls, spy.dyn_null_queries, spy.dyn_exec_calls) == (0, 1, 0)
                assert sa.is_hibernated is hib
                np.testing.assert_array_equal(bad_y, np.full((1, 8, 2), -60.0, dtype=np.float32))
                if rec_snap is not None:
                    assert sa.export_recurrent_state() == rec_snap

                spy.reset()
                good_y = np.full((1, 8, 1), -61.0, dtype=np.float32)
                ya = sa.run(u_m[:, :, 2:3], dt_m[:, :, 2:3], bt_m[:, :, 2:3], ct_m[:, :, 2:3], out_buffers=good_y)
                yb = sb.run(u_m[:, :, 2:3], dt_m[:, :, 2:3], bt_m[:, :, 2:3], ct_m[:, :, 2:3])
                assert ya.data is good_y
                assert (spy.static_calls, spy.dyn_null_queries, spy.dyn_exec_calls) == (0, 1, 1)
                np.testing.assert_allclose(ya.data, yb.data)
                assert sa.export_recurrent_state() == sb.export_recurrent_state()

        # D. AUTO_POS_IDS-only plan (flags & 0x2 != 0, kv_bytes==0, recurrent_bytes==0) + clone propagation
        with OTPlanSession(p_autopos, device=dev) as sa, OTPlanSession(p_autopos, device=dev) as sb:
            assert sa.kv_bytes_per_token == 0
            assert sa.recurrent_state_bytes == 0
            assert (sa._plan_flags & 0x2) != 0
            assert sa._has_state_bindings is True
            with sa.clone_workspace() as sa_clone:
                assert (sa_clone._plan_flags & 0x2) != 0
                assert sa_clone._has_state_bindings is True

            # Even at FULL static shape (1, 8) with out_buffers, MUST route through run_dynamic!
            spy = _attach_spy(sa)
            x_full = np.full((1, 8), 10, dtype=np.int64)
            bad_out = np.full((1, 4), -7, dtype=np.int64)
            with pytest.raises(ValueError, match="shape"):
                sa.run(x_full, out_buffers=bad_out)
            assert (spy.static_calls, spy.dyn_null_queries, spy.dyn_exec_calls) == (0, 1, 0)
            assert sa.state_seq_len == 0
            np.testing.assert_array_equal(bad_out, np.full((1, 4), -7, dtype=np.int64))

            # Step 1 (len 2): pos_ids = [0, 1] -> [10, 11]
            spy.reset()
            x2 = np.array([[10, 10]], dtype=np.int64)
            y2 = np.full((1, 2), -8, dtype=np.int64)
            oa1 = sa.run(x2, out_buffers=y2)
            ob1 = sb.run(x2)
            assert oa1.data is y2
            assert (spy.static_calls, spy.dyn_null_queries, spy.dyn_exec_calls) == (0, 1, 1)
            np.testing.assert_array_equal(y2, [[10, 11]])
            np.testing.assert_array_equal(y2, ob1.data)
            assert sa.state_seq_len == 2

            # Failed step 2 must NOT mutate AUTO_POS_IDS buffer or cur_state_seq
            spy.reset()
            with pytest.raises(ValueError, match="shape"):
                sa.run(x2, out_buffers=np.full((1, 3), -9, dtype=np.int64))
            assert (spy.static_calls, spy.dyn_null_queries, spy.dyn_exec_calls) == (0, 1, 0)
            assert sa.state_seq_len == 2

            # Step 2 succeeds: pos_ids = [2, 3] -> [12, 13]
            spy.reset()
            oa2 = sa.run(x2, out_buffers=y2)
            ob2 = sb.run(x2)
            np.testing.assert_array_equal(oa2.data, [[12, 13]])
            np.testing.assert_array_equal(oa2.data, ob2.data)
            assert sa.state_seq_len == 4

        # E. PERSISTENT_PAGED_KV-only plan (flags & 0x2 != 0, kv_bytes==0, recurrent_bytes==0)
        with OTPlanSession(p_paged, device=dev) as sa, OTPlanSession(p_paged, device=dev) as sb:
            assert sa.kv_bytes_per_token == 0
            assert sa.recurrent_state_bytes == 0
            assert (sa._plan_flags & 0x2) != 0
            assert sa._has_state_bindings is True
            spy = _attach_spy(sa)

            x_p = np.array([[1.0, 2.0, 3.0, 4.0]], dtype=np.float32)
            # Even at static shape (1, 4) with out_buffers, routes through run_dynamic!
            with pytest.raises(ValueError, match="shape"):
                sa.run(x_p, out_buffers=np.full((1, 2), -5.0, dtype=np.float32))
            assert (spy.static_calls, spy.dyn_null_queries, spy.dyn_exec_calls) == (0, 1, 0)

            spy.reset()
            y_p = np.full((1, 4), -6.0, dtype=np.float32)
            oa1 = sa.run(x_p, out_buffers=y_p)
            ob1 = sb.run(x_p)
            assert oa1.data is y_p
            assert (spy.static_calls, spy.dyn_null_queries, spy.dyn_exec_calls) == (0, 1, 1)
            np.testing.assert_allclose(oa1.data, [[1.0, 2.0, 3.0, 4.0]])
            np.testing.assert_allclose(oa1.data, ob1.data)

            # Second step accumulates paged state -> [2, 4, 6, 8]
            oa2 = sa.run(x_p, out_buffers=y_p)
            ob2 = sb.run(x_p)
            np.testing.assert_allclose(oa2.data, [[2.0, 4.0, 6.0, 8.0]])
            np.testing.assert_allclose(oa2.data, ob2.data)


def test_old_backend_lacking_readonly_query_rejected_before_first_null_query(tmp_path):
    p_relu = _export_relu_plan(tmp_path / "relu_old.otplan", 4)
    p_kv = _export_kv_lm_plan(tmp_path / "kv_old.otplan")
    p_autopos = _export_auto_pos_only_plan(tmp_path / "autopos_old.otplan")
    p_paged = _export_paged_kv_only_plan(tmp_path / "paged_old.otplan")

    for dev in _devices():
        for cap_kwargs in ({"hide_readonly_cap": True}, {"readonly_cap_override": 0}):
            # 1. Stateless plan on old backend:
            with OTPlanSession(p_relu, device=dev) as sess:
                spy = _attach_spy(sess, **cap_kwargs)
                assert hasattr(sess._lib, "otplan_execute_dynamic")
                assert int(sess._lib.orinflow_abi_version()) == 13

                # Dynamic + out_buffers -> MUST reject BEFORE first NULL query!
                sess.hibernate()
                y_dyn = np.full(2, -33.0, dtype=np.float32)
                with pytest.raises(RuntimeError, match="read-only dynamic shape query"):
                    sess.run(np.array([-4.0, 2.0], dtype=np.float32), out_buffers=y_dyn)
                assert (spy.static_calls, spy.dyn_null_queries, spy.dyn_exec_calls) == (0, 0, 0)
                assert sess.is_hibernated is True
                np.testing.assert_array_equal(y_dyn, np.full(2, -33.0, dtype=np.float32))

                # Direct run_dynamic + out_buffers -> also rejected BEFORE first NULL query!
                with pytest.raises(RuntimeError, match="read-only dynamic shape query"):
                    sess.run_dynamic(np.array([-4.0, 2.0], dtype=np.float32), out_buffers=y_dyn)
                assert (spy.static_calls, spy.dyn_null_queries, spy.dyn_exec_calls) == (0, 0, 0)
                assert sess.is_hibernated is True

                # Unaffected: static stateless + valid out_buffers STILL works zero-copy!
                y_st = np.full(4, -34.0, dtype=np.float32)
                out_st = sess.run(np.array([-4.0, 2.0, -3.0, 7.0], dtype=np.float32), out_buffers=y_st)
                assert out_st.data is y_st
                np.testing.assert_allclose(y_st, [0.0, 2.0, 0.0, 7.0])
                assert (spy.static_calls, spy.dyn_null_queries, spy.dyn_exec_calls) == (1, 0, 0)

                # Unaffected: dynamic with out_buffers=None STILL works!
                spy.reset()
                out_no_buf = sess.run(np.array([-4.0, 2.0], dtype=np.float32))
                np.testing.assert_allclose(out_no_buf.data, [0.0, 2.0])
                assert (spy.static_calls, spy.dyn_null_queries, spy.dyn_exec_calls) == (0, 1, 1)

            # 2. Stateful KV / AUTO_POS_IDS / PAGED_KV + out_buffers on old backend -> 0 NULL queries!
            for plan_p, inp, out_b in (
                (p_kv, np.array([[1, 2]], dtype=np.int64), np.full((1, 2, 16), -1.0, dtype=np.float32)),
                (p_autopos, np.ones((1, 8), dtype=np.int64), np.full((1, 8), -1, dtype=np.int64)),
                (p_paged, np.ones((1, 4), dtype=np.float32), np.full((1, 4), -1.0, dtype=np.float32)),
            ):
                with OTPlanSession(plan_p, device=dev) as sess:
                    sess.hibernate()
                    spy = _attach_spy(sess, **cap_kwargs)
                    with pytest.raises(RuntimeError, match="read-only dynamic shape query"):
                        sess.run(inp, out_buffers=out_b)
                    assert (spy.static_calls, spy.dyn_null_queries, spy.dyn_exec_calls) == (0, 0, 0)
                    assert sess.is_hibernated is True
                    assert sess.state_seq_len == 0
                    # Without out_buffers, still works!
                    out_ok = sess.run(inp)
                    assert out_ok is not None
                    assert spy.dyn_null_queries == 1 and spy.dyn_exec_calls == 1


def test_cuda_decode_fast_path_prefill_decode_overlap_and_spec_mismatch(tmp_path):
    if not cuda_is_available():
        pytest.skip("CUDA backend unavailable")
    if os.environ.get("BUG02_REQUIRE_REAL_CUDA") == "1":
        assert cuda_is_available() and not nn.cuda_is_simulated()

    p_std = _export_kv_lm_plan(tmp_path / "kv_std.otplan", vocab=16, hidden=8, heads=2, max_seq=8)
    p_trans = _export_kv_lm_plan(tmp_path / "kv_trans.otplan", vocab=16, hidden=8, heads=2, max_seq=8, transpose_out=True)
    p_grow = _export_kv_lm_plan(tmp_path / "kv_grow.otplan", vocab=16, hidden=8, heads=1, max_seq=8, growing_qk_out=True)

    # 1. Standard 3D [1, 1, V] prefill -> decode (initial build + reuse) with sentinel + copy-size checks
    with OTPlanSession(p_std, device="cpu") as s_cpu, OTPlanSession(p_std, device="cuda") as s_cu:
        assert s_cu.kv_inplace_active is True
        captures_fn = getattr(s_cu._lib, "otplan_cuda_graph_captures", None)
        if captures_fn is not None:
            assert captures_fn.argtypes == [ctypes.c_void_p]
            assert captures_fn.restype is ctypes.c_int
        prefill = np.array([[1, 3, 5, 7]], dtype=np.int64)
        ref_pre = s_cpu.run(prefill).data
        bak_p, view_p, pad_p, cnt_p = _make_guarded_buffer((1, 4, 16), np.float32)
        got_pre = s_cu.run(prefill, out_buffers=view_p).data
        assert got_pre is view_p
        _assert_guards_intact(bak_p, pad_p, cnt_p)
        np.testing.assert_allclose(got_pre, ref_pre, rtol=1e-4, atol=1e-4)
        assert s_cu.state_seq_len == 4
        assert s_cu.cuda_graph_captured is False
        assert s_cu.cuda_graph_captures == 0
        assert s_cu.cuda_graph_launches == 0

        # Decode step 1 (initial build) & step 2 (reuse)
        for step_idx, tok_val in enumerate((9, 11), start=1):
            tok = np.array([[tok_val]], dtype=np.int64)
            ref_tok = s_cpu.run(tok).data
            bak_d, view_d, pad_d, cnt_d = _make_guarded_buffer((1, 1, 16), np.float32)
            cuda_reset_stats()
            got_tok = s_cu.run(tok, out_buffers=view_d).data
            d2h_b = _cuda_d2h_bytes(s_cu)
            assert got_tok is view_d
            _assert_guards_intact(bak_d, pad_d, cnt_d)
            assert s_cu.cuda_graph_captured is True
            assert s_cu.cuda_graph_captures == 1
            assert s_cu.cuda_graph_launches == step_idx
            assert d2h_b == view_d.nbytes
            assert s_cu.state_seq_len == 4 + step_idx
            np.testing.assert_allclose(got_tok, ref_tok, rtol=1e-4, atol=1e-4)

        # Direct ctypes overlap on decode fast path (L2137) rejected BEFORE launch
        launches_before_ov = s_cu.cuda_graph_launches
        shared_raw = np.zeros((32,), dtype=np.int64)
        shared_raw[0] = 2
        shared_orig = shared_raw.copy()
        in_p = (ctypes.c_void_p * 1)(shared_raw.ctypes.data)
        in_nd = (ctypes.c_int * 1)(2)
        in_shp0 = (ctypes.c_int * 8)(1, 1)
        in_shps = (ctypes.POINTER(ctypes.c_int) * 1)(ctypes.cast(in_shp0, ctypes.POINTER(ctypes.c_int)))
        out_p = (ctypes.c_void_p * 1)(shared_raw.ctypes.data)
        out_nd = (ctypes.c_int * 1)(0)
        out_shp0 = (ctypes.c_int * 8)()
        out_shps = (ctypes.POINTER(ctypes.c_int) * 1)(ctypes.cast(out_shp0, ctypes.POINTER(ctypes.c_int)))
        out_nb = (ctypes.c_size_t * 1)(0)
        ok_ov = s_cu._lib.otplan_execute_dynamic(s_cu._handle, in_p, in_nd, in_shps, out_p, out_nd, out_shps, out_nb)
        assert ok_ov == 0
        assert s_cu.cuda_graph_launches == launches_before_ov
        assert s_cu.state_seq_len == 6
        np.testing.assert_array_equal(shared_raw, shared_orig)

        # Hibernated decode with invalid/overlapping out_buffers fails BEFORE wake
        s_cu.hibernate()
        assert s_cu.is_hibernated is True
        ok_hib_ov = s_cu._lib.otplan_execute_dynamic(s_cu._handle, in_p, in_nd, in_shps, out_p, out_nd, out_shps, out_nb)
        assert ok_hib_ov == 0
        assert s_cu.is_hibernated is True
        assert s_cu.cuda_graph_launches == launches_before_ov

    # 2. Transposed 3D output (1, D, 1) where shape[1] != 1 (L2768 regression)
    with OTPlanSession(p_trans, device="cpu") as s_cpu, OTPlanSession(p_trans, device="cuda") as s_cu:
        pre = np.array([[1, 2, 3]], dtype=np.int64)
        ref_pre = s_cpu.run(pre).data
        got_pre = s_cu.run(pre).data
        assert got_pre.shape == (1, 8, 3)
        np.testing.assert_allclose(got_pre, ref_pre, rtol=1e-4, atol=1e-4)

        tok = np.array([[4]], dtype=np.int64)
        ref_dec = s_cpu.run(tok).data
        bak_t, view_t, pad_t, cnt_t = _make_guarded_buffer((1, 8, 1), np.float32)
        cuda_reset_stats()
        got_dec = s_cu.run(tok, out_buffers=view_t)
        d2h_t = _cuda_d2h_bytes(s_cu)
        assert got_dec.data is view_t
        assert tuple(got_dec.size) == (1, 8, 1) and got_dec.data.shape == (1, 8, 1)
        _assert_guards_intact(bak_t, pad_t, cnt_t)
        assert d2h_t == view_t.nbytes
        np.testing.assert_allclose(got_dec.data, ref_dec, rtol=1e-4, atol=1e-4)

    # 3. Growing-seq 4D output [1, 1, 1, total_seq]:
    #    tests BOTH initial-build spec mismatch (cur_state_seq=0: probed seq=1 vs graph probe_seq=1->seq=2)
    #    AND reuse spec mismatch (cur_state_seq=1 builds seq=2, cur_state_seq=2 probes seq=3 != cached seq=2)!
    with OTPlanSession(p_grow, device="cpu") as s_cpu, OTPlanSession(p_grow, device="cuda") as s_cu:
        assert s_cu.kv_inplace_active is True

        # Step A (cur_state_seq=0 -> total_seq=1): initial build mismatch MUST fall back to normal dynamic path!
        tok0 = np.array([[2]], dtype=np.int64)
        ref0 = s_cpu.run(tok0).data
        assert ref0.shape == (1, 1, 1, 1)
        bak0, view0, pad0, cnt0 = _make_guarded_buffer((1, 1, 1, 1), np.float32)
        cuda_reset_stats()
        got0 = s_cu.run(tok0, out_buffers=view0)
        d2h0 = _cuda_d2h_bytes(s_cu)
        assert got0.data is view0
        assert got0.data.shape == (1, 1, 1, 1)
        _assert_guards_intact(bak0, pad0, cnt0)
        assert s_cu.cuda_graph_launches == 0
        assert d2h0 == view0.nbytes
        np.testing.assert_allclose(got0.data, ref0, rtol=1e-4, atol=1e-4)

        # Step B (cur_state_seq=1 -> total_seq=2): matches probe_seq=1 -> builds graph with exact 4D shape (1,1,1,2)
        tok1 = np.array([[5]], dtype=np.int64)
        ref1 = s_cpu.run(tok1).data
        assert ref1.shape == (1, 1, 1, 2)
        bak1, view1, pad1, cnt1 = _make_guarded_buffer((1, 1, 1, 2), np.float32)
        cuda_reset_stats()
        got1 = s_cu.run(tok1, out_buffers=view1)
        d2h1 = _cuda_d2h_bytes(s_cu)
        assert got1.data is view1
        assert got1.data.shape == (1, 1, 1, 2)
        _assert_guards_intact(bak1, pad1, cnt1)
        assert s_cu.cuda_graph_captured is True
        assert s_cu.cuda_graph_captures == 1
        assert s_cu.cuda_graph_launches == 1
        assert d2h1 == view1.nbytes
        launches_after_b = s_cu.cuda_graph_launches
        np.testing.assert_allclose(got1.data, ref1, rtol=1e-4, atol=1e-4)

        # Step C (cur_state_seq=2 -> total_seq=3): REUSE mismatch (probed seq=3 != cached seq=2) -> MUST fall back!
        tok2 = np.array([[7]], dtype=np.int64)
        ref2 = s_cpu.run(tok2).data
        assert ref2.shape == (1, 1, 1, 3)
        bak2, view2, pad2, cnt2 = _make_guarded_buffer((1, 1, 1, 3), np.float32)
        cuda_reset_stats()
        got2 = s_cu.run(tok2, out_buffers=view2)
        d2h2 = _cuda_d2h_bytes(s_cu)
        assert got2.data is view2
        assert got2.data.shape == (1, 1, 1, 3)
        _assert_guards_intact(bak2, pad2, cnt2)
        assert s_cu.cuda_graph_launches == launches_after_b  # did NOT launch mismatched cached graph!
        assert s_cu.cuda_graph_captures == 1
        assert d2h2 == view2.nbytes
        np.testing.assert_allclose(got2.data, ref2, rtol=1e-4, atol=1e-4)


def test_kv_state_capacity_rejects_before_write_and_preserves_history(tmp_path):
    p = _export_kv_capacity_plan(tmp_path / "kv_capacity.otplan", max_k=6, max_v=6, expose=True)
    for dev in _devices():
        with OTPlanSession(p, device=dev) as sess:
            if dev == "cuda" and os.environ.get("BUG02_REQUIRE_REAL_CUDA") == "1":
                assert cuda_is_available() and not nn.cuda_is_simulated()
            x4 = np.full((1, 1, 4, 4), 1.0, dtype=np.float32)
            sess.run(x4, x4, x4)
            assert sess.state_seq_len == 4

            x4b = np.full((1, 1, 4, 4), 2.0, dtype=np.float32)
            guarded = [np.full((1, 1, n, 4), -111.0, dtype=np.float32) for n in (4, 8, 4, 8)]
            with pytest.raises(RuntimeError, match="shape propagation failed"):
                sess.run(x4b, x4b, x4b, out_buffers=guarded)
            assert sess.state_seq_len == 4
            assert all((buf == -111.0).all() for buf in guarded)

            with pytest.raises(RuntimeError, match="shape propagation failed"):
                sess.run(x4b, x4b, x4b)
            assert sess.state_seq_len == 4

            x1 = np.full((1, 1, 1, 4), 3.0, dtype=np.float32)
            past, present, y, present_v = sess.run(x1, x1, x1)
            assert sess.state_seq_len == 5
            np.testing.assert_array_equal(past.data[0, 0, :, 0], [1.0, 1.0, 1.0, 1.0])
            np.testing.assert_array_equal(present.data[0, 0, :, 0], [1.0, 1.0, 1.0, 1.0, 3.0])
            np.testing.assert_array_equal(present_v.data[0, 0, :, 0], [1.0, 1.0, 1.0, 1.0, 3.0])
            np.testing.assert_allclose(y.data[0, 0, :, 0], [2.999951], rtol=1e-4, atol=1e-5)

    p_full = _export_kv_capacity_plan(tmp_path / "kv_full.otplan", max_k=6, max_v=6, expose=False)
    for dev in _devices():
        with OTPlanSession(p_full, device=dev) as sess:
            x4 = np.full((1, 1, 4, 4), 1.0, dtype=np.float32)
            sess.run(x4, x4, x4)
            x2 = np.full((1, 1, 2, 4), 2.0, dtype=np.float32)
            sess.run(x2, x2, x2)
            assert sess.state_seq_len == 6
            x1 = np.full((1, 1, 1, 4), 3.0, dtype=np.float32)
            with pytest.raises(RuntimeError, match="shape propagation failed"):
                sess.run(x1, x1, x1)
            assert sess.state_seq_len == 6

    # Native static otplan_execute uses the same read-only KV capacity precheck before
    # waking, binding inputs, or writing any external output buffer.
    p_static = _export_kv_capacity_plan(tmp_path / "kv_static_capacity.otplan", max_k=6, max_v=6, expose=True)
    for dev in _devices():
        with OTPlanSession(p_static, device=dev) as sess:
            if dev == "cuda" and os.environ.get("BUG02_REQUIRE_REAL_CUDA") == "1":
                assert cuda_is_available() and not nn.cuda_is_simulated()
            as_ptrs = lambda arrays: (ctypes.c_void_p * len(arrays))(*(a.ctypes.data for a in arrays))

            def _static_outputs():
                return [np.full((1, 1, 16, 4), -111.0, dtype=np.float32) for _ in range(4)]

            in1 = [np.full((1, 1, 4, 4), 1.0, dtype=np.float32) for _ in range(3)]
            out1 = _static_outputs()
            assert sess._lib.otplan_execute(sess._handle, as_ptrs(in1), as_ptrs(out1)) == 1
            assert sess.state_seq_len == 4
            assert (out1[1][0, 0, :4, 0] == 1.0).all()
            assert (out1[3][0, 0, :4, 0] == 1.0).all()

            in2 = [np.full((1, 1, 4, 4), 2.0, dtype=np.float32) for _ in range(3)]
            out2 = _static_outputs()
            assert sess._lib.otplan_execute(sess._handle, as_ptrs(in2), as_ptrs(out2)) == 0
            assert sess.state_seq_len == 4
            assert all((buf == -111.0).all() for buf in out2)

            x1 = np.full((1, 1, 1, 4), 3.0, dtype=np.float32)
            past, present, _y, present_v = sess.run(x1, x1, x1)
            assert sess.state_seq_len == 5
            np.testing.assert_array_equal(past.data[0, 0, :, 0], [1.0, 1.0, 1.0, 1.0])
            np.testing.assert_array_equal(present.data[0, 0, :, 0], [1.0, 1.0, 1.0, 1.0, 3.0])
            np.testing.assert_array_equal(present_v.data[0, 0, :, 0], [1.0, 1.0, 1.0, 1.0, 3.0])


def test_cuda_decode_graph_replay_scratch_expansion_and_reset_rebuild(tmp_path):
    if not cuda_is_available():
        pytest.skip("CUDA backend unavailable")
    if os.environ.get("BUG02_REQUIRE_REAL_CUDA") == "1":
        assert cuda_is_available() and not nn.cuda_is_simulated()

    p = _export_kv_lm_plan(tmp_path / "kv_graph_epoch.otplan", max_seq=64)
    is_sim = nn.cuda_is_simulated()
    with OTPlanSession(p, device="cpu") as s_cpu, OTPlanSession(p, device="cuda") as s_cu:
        assert s_cu.kv_inplace_active is True

        prefill = np.array([[1, 3, 5, 7]], dtype=np.int64)
        ref_pre = s_cpu.run(prefill).data
        got_pre = s_cu.run(prefill).data
        np.testing.assert_allclose(got_pre, ref_pre, rtol=1e-4, atol=1e-4)
        assert s_cu.state_seq_len == 4
        assert s_cu.cuda_graph_captured is False
        assert s_cu.cuda_graph_captures == 0
        assert s_cu.cuda_graph_launches == 0

        # prefill -> first real capture -> replay reuse
        for step_idx, tok_val in enumerate((9, 11), start=1):
            tok = np.array([[tok_val]], dtype=np.int64)
            ref = s_cpu.run(tok).data
            guarded = np.full((1, 1, 16), -333.0, dtype=np.float32)
            cuda_reset_stats()
            got = s_cu.run(tok, out_buffers=guarded).data
            d2h_b = _cuda_d2h_bytes(s_cu)
            assert got is guarded
            assert s_cu.cuda_graph_captured is True
            assert s_cu.cuda_graph_captures == 1
            assert s_cu.cuda_graph_launches == step_idx
            assert s_cu.state_seq_len == 4 + step_idx
            assert d2h_b == guarded.nbytes
            np.testing.assert_allclose(got, ref, rtol=1e-4, atol=1e-4)

        # B: another CUDA op expands shared scratch slot 10 (batch*128*32*2*4 reservation).
        prev_dev = nn.get_default_device()
        try:
            nn.set_default_device("cuda")
            q = Tensor(1, 512, 1, 4, dtype="float32", data=np.ones((1, 512, 1, 4), dtype=np.float32))
            k = Tensor(1, 1, 1024, 4, dtype="float32", data=np.ones((1, 1, 1024, 4), dtype=np.float32))
            v = Tensor(1, 1, 1024, 4, dtype="float32", data=np.ones((1, 1, 1024, 4), dtype=np.float32))
            b_op = FlashAttention(["q", "k", "v"], ["y"], q_num_heads=512, kv_num_heads=1, scale=1.0, dtype="float32")
            b_out = b_op.forward(q, k, v)["tensor"]
            assert tuple(b_out.size) == (1, 512, 1, 4)
        finally:
            nn.set_default_device(prev_dev)
        assert s_cu.cuda_graph_captures == 1

        # A again after B expansion: stale scratch graph must invalidate and recapture.
        tok3 = np.array([[13]], dtype=np.int64)
        ref3 = s_cpu.run(tok3).data
        guarded3 = np.full((1, 1, 16), -334.0, dtype=np.float32)
        cuda_reset_stats()
        got3 = s_cu.run(tok3, out_buffers=guarded3).data
        d2h3 = _cuda_d2h_bytes(s_cu)
        assert got3 is guarded3
        assert s_cu.cuda_graph_captured is True
        # Host-sim FlashAttention does not allocate CUDA split-k scratch.
        assert s_cu.cuda_graph_captures == (1 if is_sim else 2)
        assert s_cu.cuda_graph_launches == 3
        assert s_cu.state_seq_len == 7
        assert d2h3 == guarded3.nbytes
        np.testing.assert_allclose(got3, ref3, rtol=1e-4, atol=1e-4)

        # Reset pool frees scratch and bumps epoch -> invalidate and rebuild.
        s_cu._lib.cuda_backend_reset_pool()
        tok4 = np.array([[15]], dtype=np.int64)
        ref4 = s_cpu.run(tok4).data
        guarded4 = np.full((1, 1, 16), -335.0, dtype=np.float32)
        cuda_reset_stats()
        got4 = s_cu.run(tok4, out_buffers=guarded4).data
        d2h4 = _cuda_d2h_bytes(s_cu)
        assert got4 is guarded4
        assert s_cu.cuda_graph_captured is True
        assert s_cu.cuda_graph_captures == (2 if is_sim else 3)
        assert s_cu.cuda_graph_launches == 4
        assert s_cu.state_seq_len == 8
        assert d2h4 == guarded4.nbytes
        np.testing.assert_allclose(got4, ref4, rtol=1e-4, atol=1e-4)


def test_bug04c_lora_attach_invalidates_decode_graph_sampling_and_restores_after_detach(tmp_path):
    from nn.hadamard_lora import export_lora_to_otlora

    if not cuda_is_available():
        pytest.skip("CUDA backend unavailable")
    plan = _export_kv_lm_plan(tmp_path / "lora_graph.otplan", max_seq=64)
    adapter_path = tmp_path / "head.otlora"
    export_lora_to_otlora(
        [
            {
                "step_index": -1,
                "A": np.ones((8, 1), dtype=np.float32),
                "B": np.linspace(-200, 200, 16, dtype=np.float32).reshape(1, 16),
                "scale": 1.0,
            }
        ],
        adapter_path,
    )
    prefill = np.array([[1, 3, 5, 7]], dtype=np.int64)
    dec1 = np.array([[9]], dtype=np.int64)
    dec2 = np.array([[11]], dtype=np.int64)

    def run_trace(device, stage, final_mode):
        with OTPlanSession(plan, device=device) as s:
            s.run(prefill)
            assert s.state_seq_len == 4
            if stage == "before":
                s.attach_lora(adapter_path, scale=1.0)
            s.run(dec1)
            assert s.state_seq_len == 5
            kv_mid = s.export_kv_prefix()
            if stage == "after":
                s.attach_lora(adapter_path, scale=1.0)
            elif stage == "detach":
                s.attach_lora(adapter_path, scale=1.0)
                s.detach_lora()
            launches_before = s.cuda_graph_launches if device == "cuda" else 0
            if final_mode == "run":
                token = int(s.run(dec2).data.reshape(-1).argmax())
            else:
                token = int(s.step_decode_sample([11], top_k=1, temperature=0.0)[0])
            assert s.state_seq_len == 6
            kv_final = s.export_kv_prefix()
            assert len(kv_final) == 6 * s.kv_bytes_per_token
            assert s.export_kv_prefix(5) == kv_mid
            launches_after = s.cuda_graph_launches if device == "cuda" else 0
            return token, launches_before, launches_after

    cpu_refs = {}
    for stage in ("plain", "before", "after", "detach"):
        for final_mode in ("run", "sample"):
            cpu_refs[(stage, final_mode)] = run_trace("cpu", stage, final_mode)[0]
        assert cpu_refs[(stage, "run")] == cpu_refs[(stage, "sample")]
    plain_token = cpu_refs[("plain", "run")]
    lora_token = cpu_refs[("before", "run")]
    assert plain_token != lora_token
    assert cpu_refs[("after", "run")] == lora_token
    assert cpu_refs[("detach", "run")] == plain_token

    for stage in ("plain", "before", "after", "detach"):
        for final_mode in ("run", "sample"):
            if os.environ.get("BUG02_REQUIRE_REAL_CUDA") == "1":
                assert cuda_is_available() and not nn.cuda_is_simulated()
            token, launches_before, launches_after = run_trace("cuda", stage, final_mode)
            assert token == cpu_refs[(stage, final_mode)]
            if stage == "before":
                assert launches_before == 0 and launches_after == 0
            elif stage == "after":
                assert launches_before >= 1 and launches_after == launches_before
            else:
                assert launches_after == launches_before + 1
