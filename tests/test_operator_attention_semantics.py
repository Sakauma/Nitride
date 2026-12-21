import math
import shutil
import subprocess
from pathlib import Path

from conftest import _disable_c_backend
from operator_test_context import *
from nn.Operators import Attention


ROOT = Path(__file__).resolve().parents[1]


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


def _round_to_logical_dtype_ref(values_f64, logical_dtype):
    if logical_dtype is None or logical_dtype == "float64":
        return values_f64
    if logical_dtype == "float32":
        return values_f64.astype(np.float32).astype(np.float64)
    if logical_dtype == "float16":
        return values_f64.astype(np.float32).astype(np.float16).astype(np.float64)
    if logical_dtype == "bfloat16":
        return _bf16_to_float32(_bf16_bits(values_f64.astype(np.float32))).astype(np.float64)
    return values_f64


def _expand_mask_plan_b_ref(attn_mask, target_shape):
    """Exact replica of tensor_ops/internal/attention_ext.h#L37-71 mask indexing."""
    b, qh, qs, ts = target_shape
    if attn_mask is None:
        return np.zeros(target_shape, dtype=np.float64)
    raw = np.asarray(attn_mask)
    if raw.ndim <= 0 or raw.ndim > 4:
        return np.zeros(target_shape, dtype=np.float64)
    if any(dim <= 0 for dim in raw.shape):
        return np.full(target_shape, -np.inf, dtype=np.float64)
    vals = np.where(raw.astype(bool), 0.0, -np.inf) if raw.dtype == np.bool_ else raw.astype(np.float64)
    arr = vals.reshape((1,) * (4 - raw.ndim) + raw.shape)

    last_sz = arr.shape[3]
    if last_sz < ts:
        padded = np.full(arr.shape[:3] + (ts,), -np.inf, dtype=np.float64)
        padded[..., :last_sz] = arr
        arr = padded
    elif last_sz == 1:
        arr = np.broadcast_to(arr, arr.shape[:3] + (ts,)).copy()
    else:
        arr = arr[..., :ts]

    for ax, tgt in ((0, b), (1, qh), (2, qs)):
        sz = arr.shape[ax]
        if sz == 1:
            shp = list(arr.shape)
            shp[ax] = tgt
            arr = np.broadcast_to(arr, tuple(shp)).copy()
        elif sz >= tgt:
            sl = [slice(None)] * 4
            sl[ax] = slice(0, tgt)
            arr = arr[tuple(sl)]
        else:
            shp = list(arr.shape)
            shp[ax] = tgt
            padded = np.full(tuple(shp), -np.inf, dtype=np.float64)
            sl = [slice(None)] * 4
            sl[ax] = slice(0, sz)
            padded[tuple(sl)] = arr
            arr = padded
    return arr


def _attention_plan_b_reference(
    q,
    k,
    v,
    *,
    attn_mask=None,
    past_key=None,
    past_value=None,
    nonpad_kv_seqlen=None,
    q_num_heads=None,
    kv_num_heads=None,
    scale=None,
    is_causal=False,
    softcap=None,
    softmax_precision=None,
    qk_matmul_output_mode=0,
    left_window_size=None,
    right_window_size=None,
    q_dtype="float32",
):
    """Independent Nitride S1 Plan B Attention reference.

    Nitride S1 internal contract (Plan B, aligned across C and CUDA backends):
      1) raw_s = (Q @ K^T) * scale
      2) capped_s = softcap * tanh(raw_s / softcap) if softcap > 0 else raw_s
      3) with_bias = capped_s + finite_bias + hard_mask(-inf)
         Hard masks (is_causal, left/right windows, nonpad_kv_seqlen, bool False,
         short mask out-of-bounds tail) are applied AFTER softcap so masked positions
         remain excluded from softmax. Finite negative bias is NOT a hard mask.
      4) qk_matmul_output_mode: 0/1 -> capped_s, 2 -> with_bias (pre-softmax rounding),
         3 -> softmax probabilities (0 on all-masked rows, no NaN).

    Historical note: locked ONNX 1.21.0 private `_compute_attention` applied softcap
    AFTER adding causal -inf, compressing -inf to -softcap and leaking future V into
    earlier queries (~0.1174 max abs diff on GQA float-mask, ~0.1426 on BF16).
    """
    q_arr = np.asarray(q, dtype=np.float64)
    k_arr = np.asarray(k, dtype=np.float64)
    v_arr = np.asarray(v, dtype=np.float64)
    input_rank = q_arr.ndim
    if input_rank == 3:
        b, qs, q_hid = q_arr.shape
        ks = k_arr.shape[1]
        qh, kvh = int(q_num_heads), int(kv_num_heads)
        hd = q_hid // qh
        vhd = v_arr.shape[2] // kvh
        q4 = q_arr.reshape(b, qs, qh, hd).transpose(0, 2, 1, 3)
        k4 = k_arr.reshape(b, ks, kvh, hd).transpose(0, 2, 1, 3)
        v4 = v_arr.reshape(b, ks, kvh, vhd).transpose(0, 2, 1, 3)
    else:
        b, qh, qs, hd = q_arr.shape
        kvh, ks = k_arr.shape[1], k_arr.shape[2]
        vhd = v_arr.shape[3]
        q4, k4, v4 = q_arr, k_arr, v_arr

    past_seq = 0
    if past_key is not None and past_value is not None:
        pk4 = np.asarray(past_key, dtype=np.float64)
        pv4 = np.asarray(past_value, dtype=np.float64)
        past_seq = pk4.shape[2]
        pres_k = np.concatenate([pk4, k4], axis=2)
        pres_v = np.concatenate([pv4, v4], axis=2)
    else:
        pres_k = k4.copy()
        pres_v = v4.copy()

    ts = past_seq + ks
    repeat = qh // kvh
    k_exp = np.repeat(pres_k, repeat, axis=1)
    v_exp = np.repeat(pres_v, repeat, axis=1)

    score_scale = (
        (1.0 / math.sqrt(float(hd)))
        if scale is None or float(scale) < 0.0
        else float(scale)
    )
    raw_s = np.matmul(q4, np.swapaxes(k_exp, -2, -1)) * score_scale
    cap = 0.0 if (softcap is None or float(softcap) <= 0.0) else float(softcap)
    capped_s = np.tanh(raw_s / cap) * cap if cap > 0.0 else raw_s

    bias = _expand_mask_plan_b_ref(attn_mask, (b, qh, qs, ts))
    if nonpad_kv_seqlen is not None:
        nonpad = np.asarray(nonpad_kv_seqlen, dtype=np.int64).reshape(b)
        offset = (nonpad - np.int64(qs)) if past_seq == 0 else np.full((b,), past_seq, dtype=np.int64)
    else:
        nonpad = None
        offset = np.full((b,), past_seq, dtype=np.int64)

    q_pos = np.arange(qs, dtype=np.int64)[None, :, None] + offset[:, None, None]
    k_pos = np.arange(ts, dtype=np.int64)[None, None, :]
    hard = np.zeros((b, qs, ts), dtype=bool)
    if is_causal:
        hard |= k_pos > q_pos
    lw = -1 if left_window_size is None else int(left_window_size)
    rw = -1 if right_window_size is None else int(right_window_size)
    diff = q_pos - k_pos
    if lw >= 0:
        hard |= diff > lw
    if rw >= 0:
        hard |= (-diff) > rw
    if nonpad is not None:
        hard |= k_pos >= nonpad[:, None, None]
    bias = bias + np.where(hard[:, None, :, :], -np.inf, 0.0)

    with_bias = capped_s + bias
    all_bias_neginf = np.all(np.isneginf(bias), axis=-1, keepdims=True)
    sm_dtype = None if softmax_precision is None else nn.onnx_dtype_mapping.get(int(softmax_precision))
    sm_in = _round_to_logical_dtype_ref(with_bias, sm_dtype)
    has_nan = np.any(np.isnan(sm_in), axis=-1, keepdims=True)
    sm_no_nan = np.where(np.isnan(sm_in), -np.inf, sm_in)
    max_score = np.max(sm_no_nan, axis=-1, keepdims=True)
    all_masked = all_bias_neginf | ((~has_nan) & np.isneginf(max_score))

    safe_max = np.where(all_masked | has_nan, 0.0, max_score)
    is_neginf = np.isneginf(sm_in)
    safe_in = np.where(is_neginf | all_masked | has_nan, safe_max, sm_in)
    w = np.where(is_neginf | all_masked, 0.0, np.exp(safe_in - safe_max))
    denom = np.sum(w, axis=-1, keepdims=True)
    inv_denom = np.where(denom > 0.0, 1.0 / np.where(denom > 0.0, denom, 1.0), 0.0)
    probs = _round_to_logical_dtype_ref(w * inv_denom, sm_dtype)
    probs = np.where(has_nan, np.nan, probs)
    probs = np.where(all_masked, 0.0, probs)

    pw = _round_to_logical_dtype_ref(probs, q_dtype)
    y4 = np.matmul(pw, v_exp)
    y4 = np.where(has_nan, np.nan, y4)
    y4 = np.where(all_masked, 0.0, y4)

    if input_rank == 3:
        y_out = y4.transpose(0, 2, 1, 3).reshape(b, qs, qh * vhd)
    else:
        y_out = y4

    if int(qk_matmul_output_mode) == 3:
        qk_out = probs
    elif int(qk_matmul_output_mode) == 2:
        qk_out = with_bias
    else:
        qk_out = capped_s
    return y_out.astype(np.float32), pres_k.astype(np.float32), pres_v.astype(np.float32), qk_out.astype(np.float32)


class _AttentionBackendSpyLib:
    """Instance-local wrapper proving native C or CUDA attention_ext_forward execution."""

    def __init__(self, orig_lib, expect_cuda):
        self._orig = orig_lib
        self._expect_cuda = bool(expect_cuda)
        self.ext_calls = 0
        self.cuda_calls = 0
        self.cpu_fallback_calls = 0
        self.legacy_calls = 0

    @property
    def is_cuda_backend(self):
        return bool(getattr(self._orig, "is_cuda_backend", False))

    def attention_ext_forward(self, *args):
        self.ext_calls += 1
        fn = self._orig.attention_ext_forward
        if self._expect_cuda:
            cuda_fn = getattr(fn, "_cuda_fn", None)
            cpu_fn = getattr(fn, "_cpu_fn", None)
            assert cuda_fn is not None, "Expected _CudaFuncProxy with _cuda_fn"
            from nn.cuda_backend import _args_use_supported_cuda_dtypes

            if cpu_fn is not None and not _args_use_supported_cuda_dtypes(args, fn._ctensor_cls):
                self.cpu_fallback_calls += 1
                return cpu_fn(*args)
            self.cuda_calls += 1
            return cuda_fn(*args)
        return fn(*args)

    def attention_forward(self, *args):
        self.legacy_calls += 1
        return self._orig.attention_forward(*args)

    def __getattr__(self, name):
        return getattr(self._orig, name)


def _attach_attention_spy(op, expect_cuda=False):
    assert op._has_attention_ext_c_backend is True
    assert bool(getattr(op.lib, "is_cuda_backend", False)) is bool(expect_cuda)
    spy = _AttentionBackendSpyLib(op.lib, expect_cuda=expect_cuda)
    op.lib = spy
    return spy


def _resolve_or_build_cuda_runtime_lib(tmp_path):
    env_lib = os.environ.get("TENSOR_OPS_CUDA_LIB")
    if env_lib and os.path.exists(env_lib):
        return Path(env_lib)
    script = ROOT / "tools" / "commands" / "build_cuda_runtime.sh"
    cuda_so = tmp_path / "tensor_ops_cuda.so"
    build_env = os.environ.copy()
    build_env.pop("LD_PRELOAD", None)
    if "CXX" not in build_env:
        probe = subprocess.run(
            ["g++", "-std=c++20", "-x", "c++", "-", "-fsyntax-only"],
            input="int main() { return 0; }\n",
            text=True,
            capture_output=True,
        )
        if probe.returncode != 0 and shutil.which("g++-10"):
            build_env["CXX"] = "g++-10"
    subprocess.run(
        ["bash", str(script), "--simulate-host", "--output", str(cuda_so)],
        cwd=ROOT,
        env=build_env,
        check=True,
        capture_output=True,
        text=True,
    )
    return cuda_so


def test_c_backend_attention_gqa_float_mask_causal_matches_plan_b():
    if not os.path.exists(nn.TENSOR_OPS_LIB_PATH):
        pytest.skip("C backend library is not built")

    q = np.linspace(-1.0, 1.0, 1 * 4 * 3 * 4, dtype=np.float32).reshape(1, 4, 3, 4)
    k = np.linspace(0.8, -0.9, 1 * 2 * 4 * 4, dtype=np.float32).reshape(1, 2, 4, 4)
    v = np.linspace(-0.6, 0.7, 1 * 2 * 4 * 3, dtype=np.float32).reshape(1, 2, 4, 3)
    mask = np.zeros((1, 1, 3, 4), dtype=np.float32)
    mask[0, 0, 2, 1] = -1e4
    expected = _attention_plan_b_reference(q, k, v, attn_mask=mask, is_causal=True, softcap=3.0)[0]

    op = Attention(["q", "k", "v", "mask"], ["y"], dtype="float32", is_causal=1, softcap=3.0)
    spy = _attach_attention_spy(op, expect_cuda=False)
    actual = op.forward(
        _tensor(q, "float32"),
        _tensor(k, "float32"),
        _tensor(v, "float32"),
        _tensor(mask, "float32"),
    )["tensor"]
    assert spy.ext_calls == 1 and spy.legacy_calls == 0
    np.testing.assert_allclose(actual.data, expected, rtol=2e-5, atol=2e-5)


def test_c_backend_attention_bfloat16_decodes_and_writes_bit_storage():
    if not os.path.exists(nn.TENSOR_OPS_LIB_PATH):
        pytest.skip("C backend library is not built")

    q_values = np.linspace(-1.0, 1.0, 1 * 4 * 3 * 4, dtype=np.float32).reshape(1, 4, 3, 4)
    k_values = np.linspace(0.8, -0.9, 1 * 2 * 5 * 4, dtype=np.float32).reshape(1, 2, 5, 4)
    v_values = np.linspace(-0.6, 0.7, 1 * 2 * 5 * 3, dtype=np.float32).reshape(1, 2, 5, 3)
    q_bits = _bf16_bits(q_values)
    k_bits = _bf16_bits(k_values)
    v_bits = _bf16_bits(v_values)
    expected = _attention_plan_b_reference(
        _bf16_to_float32(q_bits),
        _bf16_to_float32(k_bits),
        _bf16_to_float32(v_bits),
        is_causal=True,
        softcap=3.0,
        q_dtype="bfloat16",
    )[0]

    op = Attention(["q", "k", "v"], ["y"], dtype="bfloat16", is_causal=1, softcap=3.0)
    spy = _attach_attention_spy(op, expect_cuda=False)
    actual = op.forward(
        _tensor(q_bits, "bfloat16"),
        _tensor(k_bits, "bfloat16"),
        _tensor(v_bits, "bfloat16"),
    )["tensor"]
    assert spy.ext_calls == 1 and spy.legacy_calls == 0
    assert actual.data.dtype == np.uint16
    np.testing.assert_allclose(_bf16_to_float32(actual.data), _bf16_to_float32(_bf16_bits(expected)), rtol=2e-2, atol=2e-2)


def _assert_plan_b_analytical_suite(expect_cuda):
    q0 = np.zeros((1, 1, 2, 1), dtype=np.float32)
    k0 = np.zeros((1, 1, 2, 1), dtype=np.float32)
    v0 = np.array([[[[0.0], [1.0]]]], dtype=np.float32)
    v0_mut = np.array([[[[0.0], [99.0]]]], dtype=np.float32)

    # 1. Causal hard mask invariance under future V mutation (Q=K=0, V=[0,1], c=3)
    op_causal = Attention(["q", "k", "v"], ["y"], dtype="float32", is_causal=1, softcap=3.0)
    spy_causal = _attach_attention_spy(op_causal, expect_cuda=expect_cuda)
    if expect_cuda:
        nn.cuda_reset_stats()
    y_causal = op_causal.forward(_tensor(q0, "float32"), _tensor(k0, "float32"), _tensor(v0, "float32"))["tensor"]
    y_causal_mut = op_causal.forward(_tensor(q0, "float32"), _tensor(k0, "float32"), _tensor(v0_mut, "float32"))["tensor"]
    assert spy_causal.ext_calls == 2 and spy_causal.legacy_calls == 0
    if expect_cuda:
        assert spy_causal.cuda_calls == 2 and spy_causal.cpu_fallback_calls == 0
        st = nn.cuda_runtime_stats()
        assert st["h2d_transfers"] > 0 and st["d2h_transfers"] > 0
    np.testing.assert_allclose(y_causal.data.reshape(-1), [0.0, 0.5], rtol=1e-6, atol=1e-6)
    assert y_causal_mut.data[0, 0, 0, 0] == 0.0
    np.testing.assert_allclose(y_causal_mut.data[0, 0, 1, 0], 49.5, rtol=1e-5, atol=1e-5)

    # 2. Zero-score + finite bias [0, -3]: distinguishes Plan B (1/(1+e^3) ~= 0.047426) from Plan A (~0.092391)
    q1 = np.zeros((1, 1, 1, 1), dtype=np.float32)
    bias_0_m3 = np.array([[[[0.0, -3.0]]]], dtype=np.float32)
    expected_plan_b_zero = 1.0 / (1.0 + math.exp(3.0))
    plan_a_zero = 1.0 / (1.0 + math.exp(3.0 * math.tanh(1.0)))
    op_bias = Attention(["q", "k", "v", "m"], ["y"], dtype="float32", is_causal=0, softcap=3.0)
    spy_bias = _attach_attention_spy(op_bias, expect_cuda=expect_cuda)
    y_bias = op_bias.forward(
        _tensor(q1, "float32"), _tensor(k0, "float32"), _tensor(v0, "float32"), _tensor(bias_0_m3, "float32")
    )["tensor"]
    assert spy_bias.ext_calls == 1 and (not expect_cuda or (spy_bias.cuda_calls == 1 and spy_bias.cpu_fallback_calls == 0))
    np.testing.assert_allclose(y_bias.data.reshape(-1), [expected_plan_b_zero], rtol=1e-5, atol=1e-5)
    assert abs(float(y_bias.data.item()) - plan_a_zero) > 0.04

    # 3. Non-zero score + finite bias (catches omitted cap AND distinguishes Plan B from Plan A) + modes 0/1/2/3
    q_nz = np.array([[[[1.0]]]], dtype=np.float32)
    k_nz = np.array([[[[0.0], [6.0]]]], dtype=np.float32)
    expected_capped = 3.0 * math.tanh(2.0)
    expected_nz_y = 1.0 / (1.0 + math.exp(-(expected_capped - 3.0)))
    omitted_cap_y = 1.0 / (1.0 + math.exp(-3.0))
    plan_a_nz_y = 1.0 / (1.0 + math.exp(-(3.0 * math.tanh(1.0))))
    for mode in (0, 1, 2, 3):
        op_m = Attention(
            ["q", "k", "v", "m"],
            ["y", "pk", "pv", "qk"],
            dtype="float32",
            scale=1.0,
            is_causal=0,
            softcap=3.0,
            qk_matmul_output_mode=mode,
        )
        spy_m = _attach_attention_spy(op_m, expect_cuda=expect_cuda)
        outs = op_m.forward(
            _tensor(q_nz, "float32"), _tensor(k_nz, "float32"), _tensor(v0, "float32"), _tensor(bias_0_m3, "float32")
        )["tensor"]
        assert spy_m.ext_calls == 1 and (not expect_cuda or (spy_m.cuda_calls == 1 and spy_m.cpu_fallback_calls == 0))
        y_m, _pk, _pv, qk_m = outs
        np.testing.assert_allclose(y_m.data.reshape(-1), [expected_nz_y], rtol=1e-5, atol=1e-5)
        assert abs(float(y_m.data.item()) - omitted_cap_y) > 0.4
        assert abs(float(y_m.data.item()) - plan_a_nz_y) > 0.4
        if mode in (0, 1):
            np.testing.assert_allclose(qk_m.data.reshape(-1), [0.0, expected_capped], rtol=1e-5, atol=1e-5)
        elif mode == 2:
            np.testing.assert_allclose(qk_m.data.reshape(-1), [0.0, expected_capped - 3.0], rtol=1e-5, atol=1e-5)
        else:
            np.testing.assert_allclose(qk_m.data.reshape(-1), [1.0 - expected_nz_y, expected_nz_y], rtol=1e-5, atol=1e-5)

    # 4. Equal finite negative bias [-1e4, -1e4] is NOT a hard mask -> 0.5
    bias_neg = np.array([[[[-1e4, -1e4]]]], dtype=np.float32)
    op_neg = Attention(["q", "k", "v", "m"], ["y"], dtype="float32", is_causal=0, softcap=3.0)
    spy_neg = _attach_attention_spy(op_neg, expect_cuda=expect_cuda)
    y_neg = op_neg.forward(
        _tensor(q1, "float32"), _tensor(k0, "float32"), _tensor(v0, "float32"), _tensor(bias_neg, "float32")
    )["tensor"]
    assert spy_neg.ext_calls == 1 and (not expect_cuda or (spy_neg.cuda_calls == 1 and spy_neg.cpu_fallback_calls == 0))
    np.testing.assert_allclose(y_neg.data.reshape(-1), [0.5], rtol=1e-6, atol=1e-6)

    # 3b. C-equivalent scale contract: None/negative -> default 1/sqrt(head_size),
    #     zero is explicit 0, positive is explicit positive.
    q_scale = np.ones((1, 1, 1, 1), dtype=np.float32)
    k_scale = np.array([[[[0.0], [1.0]]]], dtype=np.float32)
    scale_inputs = [_tensor(q_scale, "float32"), _tensor(k_scale, "float32"), _tensor(v0, "float32")]
    for scale, expected_y in (
        (None, 1.0 / (1.0 + math.exp(-1.0))),
        (-1.0, 1.0 / (1.0 + math.exp(-1.0))),
        (0.0, 0.5),
        (1.0, 1.0 / (1.0 + math.exp(-1.0))),
        (2.0, 1.0 / (1.0 + math.exp(-2.0))),
    ):
        op_scale = Attention(["q", "k", "v"], ["y"], dtype="float32", scale=scale, is_causal=0)
        spy_scale = _attach_attention_spy(op_scale, expect_cuda=expect_cuda)
        if expect_cuda:
            nn.cuda_reset_stats()
        y_scale = op_scale.forward(*scale_inputs)["tensor"]
        assert spy_scale.ext_calls == 1 and (not expect_cuda or (spy_scale.cuda_calls == 1 and spy_scale.cpu_fallback_calls == 0))
        np.testing.assert_allclose(y_scale.data.reshape(-1), [expected_y], rtol=1e-6, atol=1e-6)

    # 5. All-masked bool row -> Y=0 and mode 3 qk=0 without NaN
    mask_false = np.array([[[[False, False]]]], dtype=np.bool_)
    op_allm = Attention(
        ["q", "k", "v", "m"], ["y", "pk", "pv", "qk"], dtype="float32", is_causal=0, softcap=3.0, qk_matmul_output_mode=3
    )
    spy_allm = _attach_attention_spy(op_allm, expect_cuda=expect_cuda)
    outs_allm = op_allm.forward(
        _tensor(q1, "float32"), _tensor(k0, "float32"), _tensor(v0, "float32"), _tensor(mask_false, "bool")
    )["tensor"]
    assert spy_allm.ext_calls == 1 and (not expect_cuda or (spy_allm.cuda_calls == 1 and spy_allm.cpu_fallback_calls == 0))
    assert np.all(outs_allm[0].data == 0.0) and not np.any(np.isnan(outs_allm[0].data))
    assert np.all(outs_allm[3].data == 0.0) and not np.any(np.isnan(outs_allm[3].data))


def test_c_backend_attention_plan_b_analytical_and_modes():
    if not os.path.exists(nn.TENSOR_OPS_LIB_PATH):
        pytest.skip("C backend library is not built")
    _assert_plan_b_analytical_suite(expect_cuda=False)


def test_cuda_backend_attention_plan_b_matches_c_and_analytical(tmp_path):
    if not os.path.exists(nn.TENSOR_OPS_LIB_PATH):
        pytest.skip("C backend library is not built")

    cuda_so = _resolve_or_build_cuda_runtime_lib(tmp_path)
    assert cuda_so.exists()

    q_gqa = np.linspace(-1.0, 1.0, 1 * 4 * 3 * 4, dtype=np.float32).reshape(1, 4, 3, 4)
    k_gqa = np.linspace(0.8, -0.9, 1 * 2 * 4 * 4, dtype=np.float32).reshape(1, 2, 4, 4)
    v_gqa = np.linspace(-0.6, 0.7, 1 * 2 * 4 * 3, dtype=np.float32).reshape(1, 2, 4, 3)
    m_gqa = np.zeros((1, 1, 3, 4), dtype=np.float32)
    m_gqa[0, 0, 2, 1] = -1e4
    cpu_gqa = Attention(["q", "k", "v", "m"], ["y"], dtype="float32", is_causal=1, softcap=3.0).forward(
        _tensor(q_gqa, "float32"), _tensor(k_gqa, "float32"), _tensor(v_gqa, "float32"), _tensor(m_gqa, "float32")
    )["tensor"].data

    q_bf = _bf16_bits(np.linspace(-1.0, 1.0, 1 * 4 * 3 * 4, dtype=np.float32).reshape(1, 4, 3, 4))
    k_bf = _bf16_bits(np.linspace(0.8, -0.9, 1 * 2 * 5 * 4, dtype=np.float32).reshape(1, 2, 5, 4))
    v_bf = _bf16_bits(np.linspace(-0.6, 0.7, 1 * 2 * 5 * 3, dtype=np.float32).reshape(1, 2, 5, 3))
    cpu_bf = Attention(["q", "k", "v"], ["y"], dtype="bfloat16", is_causal=1, softcap=3.0).forward(
        _tensor(q_bf, "bfloat16"), _tensor(k_bf, "bfloat16"), _tensor(v_bf, "bfloat16")
    )["tensor"].data

    try:
        lib = nn.load_cuda_backend(str(cuda_so), force_reload=True)
        assert lib is not None and nn.cuda_is_available() is True
        nn.set_default_device("cuda")

        _assert_plan_b_analytical_suite(expect_cuda=True)

        # GQA + float mask + causal + softcap on CUDA
        nn.cuda_reset_stats()
        op_gqa = Attention(["q", "k", "v", "m"], ["y"], dtype="float32", is_causal=1, softcap=3.0)
        spy_gqa = _attach_attention_spy(op_gqa, expect_cuda=True)
        cuda_gqa = op_gqa.forward(
            _tensor(q_gqa, "float32"), _tensor(k_gqa, "float32"), _tensor(v_gqa, "float32"), _tensor(m_gqa, "float32")
        )["tensor"].data
        assert spy_gqa.cuda_calls == 1 and spy_gqa.cpu_fallback_calls == 0
        st_gqa = nn.cuda_runtime_stats()
        assert st_gqa["h2d_transfers"] > 0 and st_gqa["d2h_transfers"] > 0
        np.testing.assert_allclose(cuda_gqa, cpu_gqa, rtol=2e-5, atol=2e-5)

        # BF16 + causal + softcap on CUDA
        nn.cuda_reset_stats()
        op_bf = Attention(["q", "k", "v"], ["y"], dtype="bfloat16", is_causal=1, softcap=3.0)
        spy_bf = _attach_attention_spy(op_bf, expect_cuda=True)
        cuda_bf = op_bf.forward(
            _tensor(q_bf, "bfloat16"), _tensor(k_bf, "bfloat16"), _tensor(v_bf, "bfloat16")
        )["tensor"].data
        assert spy_bf.cuda_calls == 1 and spy_bf.cpu_fallback_calls == 0
        st_bf = nn.cuda_runtime_stats()
        assert st_bf["h2d_transfers"] > 0 and st_bf["d2h_transfers"] > 0
        assert cuda_bf.dtype == np.uint16
        np.testing.assert_allclose(_bf16_to_float32(cuda_bf), _bf16_to_float32(cpu_bf), rtol=2e-2, atol=2e-2)

        # Graph-level GOP_ATTENTION_EXT CUDA dispatch check
        nn.cuda_reset_stats()
        g_cuda = Graph(
            [Attention(["q", "k", "v", "m"], ["y"], dtype="float32", is_causal=1, softcap=3.0)],
            ["q", "k", "v", "m"],
            ["y"],
            device="cuda",
        )
        y_graph = g_cuda.forward(
            _tensor(q_gqa, "float32"), _tensor(k_gqa, "float32"), _tensor(v_gqa, "float32"), _tensor(m_gqa, "float32")
        ).data
        st_graph = nn.cuda_runtime_stats()
        assert st_graph["h2d_transfers"] > 0 and st_graph["d2h_transfers"] > 0
        np.testing.assert_allclose(y_graph, cpu_gqa, rtol=2e-5, atol=2e-5)
    finally:
        nn.set_default_device("cpu")
        nn.unload_cuda_backend()


def _forbid_onnx_private_compute_attention(monkeypatch):
    import onnx.reference.ops.op_attention as ref_att_mod

    calls = {"count": 0}

    def _fail(*args, **kwargs):
        calls["count"] += 1
        raise AssertionError("Private onnx.reference.ops.op_attention._compute_attention must not be called")

    monkeypatch.setattr(ref_att_mod, "_compute_attention", _fail)
    return calls


def test_python_attention_fallback_3d_cache_and_qk_output_matches_reference(monkeypatch):
    private_calls = _forbid_onnx_private_compute_attention(monkeypatch)
    _disable_c_backend(monkeypatch)

    q = np.linspace(-0.8, 0.9, 1 * 2 * 16, dtype=np.float32).reshape(1, 2, 16)
    k = np.linspace(0.5, -0.7, 1 * 2 * 8, dtype=np.float32).reshape(1, 2, 8)
    v = np.linspace(-0.4, 0.6, 1 * 2 * 6, dtype=np.float32).reshape(1, 2, 6)
    past_key = np.linspace(-0.3, 0.2, 1 * 2 * 2 * 4, dtype=np.float32).reshape(1, 2, 2, 4)
    past_value = np.linspace(0.25, -0.15, 1 * 2 * 2 * 3, dtype=np.float32).reshape(1, 2, 2, 3)
    expected = _attention_plan_b_reference(
        q,
        k,
        v,
        past_key=past_key,
        past_value=past_value,
        q_num_heads=4,
        kv_num_heads=2,
        qk_matmul_output_mode=3,
    )
    op = Attention(
        ["q", "k", "v", "", "past_key", "past_value"],
        ["y", "present_key", "present_value", "qk"],
        q_num_heads=4,
        kv_num_heads=2,
        qk_matmul_output_mode=3,
        dtype="float32",
    )
    assert op._has_attention_ext_c_backend is False
    assert op._has_attention_c_backend is False
    actual = op.forward(
        _tensor(q, "float32"),
        _tensor(k, "float32"),
        _tensor(v, "float32"),
        None,
        _tensor(past_key, "float32"),
        _tensor(past_value, "float32"),
    )["tensor"]
    assert private_calls["count"] == 0
    assert len(actual) == 4
    assert tuple(actual[0].size) == (1, 2, 12)
    assert tuple(actual[1].size) == (1, 2, 4, 4)
    assert tuple(actual[2].size) == (1, 2, 4, 3)
    assert tuple(actual[3].size) == (1, 4, 2, 4)
    for got, exp in zip(actual, expected):
        np.testing.assert_allclose(got.data, exp, rtol=2e-5, atol=2e-5)


def test_python_attention_fallback_short_mask_windows_precision_and_plan_b(monkeypatch):
    has_c = os.path.exists(nn.TENSOR_OPS_LIB_PATH)
    private_calls = _forbid_onnx_private_compute_attention(monkeypatch)

    def _run_py_and_optionally_c(make_op, inputs):
        c_res = None
        if has_c:
            op_c = make_op()
            spy_c = _attach_attention_spy(op_c, expect_cuda=False)
            c_res = op_c.forward(*inputs)["tensor"]
            assert spy_c.ext_calls == 1
        with monkeypatch.context() as mp:
            _disable_c_backend(mp)
            op_py = make_op()
            assert op_py._has_attention_ext_c_backend is False
            assert op_py._has_attention_c_backend is False
            py_res = op_py.forward(*inputs)["tensor"]
        return py_res, c_res

    q0 = np.zeros((1, 1, 2, 1), dtype=np.float32)
    k0 = np.zeros((1, 1, 2, 1), dtype=np.float32)
    v0 = np.array([[[[0.0], [1.0]]]], dtype=np.float32)
    q1 = np.zeros((1, 1, 1, 1), dtype=np.float32)

    # 1. Short mask tail -inf (S1_REVISION#L167): total_seq=2, mask=[True] -> key 1 masked -> 0.0 (not 0.5!)
    short_bool = np.array([True], dtype=np.bool_)
    py_sm, c_sm = _run_py_and_optionally_c(
        lambda: Attention(["q", "k", "v", "m"], ["y"], is_causal=0, dtype="float32"),
        [_tensor(q1, "float32"), _tensor(k0, "float32"), _tensor(v0, "float32"), _tensor(short_bool, "bool")],
    )
    np.testing.assert_allclose(py_sm.data.reshape(-1), [0.0], rtol=1e-6, atol=1e-6)
    if c_sm is not None:
        np.testing.assert_allclose(py_sm.data, c_sm.data, rtol=1e-6, atol=1e-6)

    short_float = np.array([0.0], dtype=np.float32)
    py_smf, c_smf = _run_py_and_optionally_c(
        lambda: Attention(["q", "k", "v", "m"], ["y"], is_causal=0, dtype="float32"),
        [_tensor(q1, "float32"), _tensor(k0, "float32"), _tensor(v0, "float32"), _tensor(short_float, "float32")],
    )
    np.testing.assert_allclose(py_smf.data.reshape(-1), [0.0], rtol=1e-6, atol=1e-6)
    if c_smf is not None:
        np.testing.assert_allclose(py_smf.data, c_smf.data, rtol=1e-6, atol=1e-6)

    # 2. Independent left/right windows (S1_REVIEW_R2#L62):
    #    non-causal, no past, 2Q/2K, Q=K=0, V=[0,1]:
    #    (None, None) -> [0.5, 0.5], (-1, -1) -> [0.5, 0.5],
    #    (0, None) -> [0.5, 1.0], (None, 0) -> [0.0, 0.5], (0, 0) -> [0.0, 1.0]
    for lw, rw, expected_w in (
        (None, None, [0.5, 0.5]),
        (-1, -1, [0.5, 0.5]),
        (0, None, [0.5, 1.0]),
        (None, 0, [0.0, 0.5]),
        (0, 0, [0.0, 1.0]),
    ):
        py_w, c_w = _run_py_and_optionally_c(
            lambda lw=lw, rw=rw: Attention(
                ["q", "k", "v"], ["y"], is_causal=0, left_window_size=lw, right_window_size=rw, dtype="float32"
            ),
            [_tensor(q0, "float32"), _tensor(k0, "float32"), _tensor(v0, "float32")],
        )
        np.testing.assert_allclose(py_w.data.reshape(-1), expected_w, rtol=1e-6, atol=1e-6)
        if c_w is not None:
            np.testing.assert_allclose(py_w.data, c_w.data, rtol=1e-6, atol=1e-6)

    # 2b. Python fallback agrees with C scale sentinel: None/negative -> default, 0/positive explicit.
    for scale, expected_y in (
        (None, 1.0 / (1.0 + math.exp(-1.0))),
        (-1.0, 1.0 / (1.0 + math.exp(-1.0))),
        (0.0, 0.5),
        (1.0, 1.0 / (1.0 + math.exp(-1.0))),
        (2.0, 1.0 / (1.0 + math.exp(-2.0))),
    ):
        py_s, c_s = _run_py_and_optionally_c(
            lambda scale=scale: Attention(["q", "k", "v"], ["y"], is_causal=0, scale=scale, dtype="float32"),
            [
                _tensor(np.ones((1, 1, 1, 1), dtype=np.float32), "float32"),
                _tensor(np.array([[[[0.0], [1.0]]]], dtype=np.float32), "float32"),
                _tensor(v0, "float32"),
            ],
        )
        np.testing.assert_allclose(py_s.data.reshape(-1), [expected_y], rtol=1e-6, atol=1e-6)
        if c_s is not None:
            np.testing.assert_allclose(py_s.data, c_s.data, rtol=1e-6, atol=1e-6)

    # 3. Mode 2 pre-softmax rounding & FP16 softmax_precision (S1_REVIEW_R2#L63):
    #    FP32 zero scores, bias=[2048, 2048.5], FP16 softmax, V=[0, 1]:
    #    mode 2 preserves [2048, 2048.5], mode 3 -> [0.5, 0.5], Y -> 0.5.
    bias_fp16 = np.array([[[[2048.0, 2048.5]]]], dtype=np.float32)
    py_m2, c_m2 = _run_py_and_optionally_c(
        lambda: Attention(
            ["q", "k", "v", "m"],
            ["y", "pk", "pv", "qk"],
            is_causal=0,
            softmax_precision=TensorProto.FLOAT16,
            qk_matmul_output_mode=2,
            dtype="float32",
        ),
        [_tensor(q1, "float32"), _tensor(k0, "float32"), _tensor(v0, "float32"), _tensor(bias_fp16, "float32")],
    )
    py_m3, c_m3 = _run_py_and_optionally_c(
        lambda: Attention(
            ["q", "k", "v", "m"],
            ["y", "pk", "pv", "qk"],
            is_causal=0,
            softmax_precision=TensorProto.FLOAT16,
            qk_matmul_output_mode=3,
            dtype="float32",
        ),
        [_tensor(q1, "float32"), _tensor(k0, "float32"), _tensor(v0, "float32"), _tensor(bias_fp16, "float32")],
    )
    np.testing.assert_array_equal(py_m2[3].data.reshape(-1), np.array([2048.0, 2048.5], dtype=np.float32))
    np.testing.assert_allclose(py_m3[3].data.reshape(-1), [0.5, 0.5], rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(py_m2[0].data.reshape(-1), [0.5], rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(py_m3[0].data.reshape(-1), [0.5], rtol=1e-6, atol=1e-6)
    if c_m2 is not None and c_m3 is not None:
        for g_py, g_c in zip(py_m2, c_m2):
            np.testing.assert_allclose(g_py.data, g_c.data, rtol=1e-6, atol=1e-6)
        for g_py, g_c in zip(py_m3, c_m3):
            np.testing.assert_allclose(g_py.data, g_c.data, rtol=1e-6, atol=1e-6)

    # 4. Prob cast to Q dtype before matmul with V (S1_REVIEW_R2#L63):
    #    BF16 Q/K/V with FP32 softmax_precision and large V amplifies BF16 rounding of probs.
    q_bf1 = _bf16_bits(np.zeros((1, 1, 1, 1), dtype=np.float32))
    k_bf2 = _bf16_bits(np.zeros((1, 1, 2, 1), dtype=np.float32))
    v_bf2 = _bf16_bits(np.array([[[[0.0], [1024.0]]]], dtype=np.float32))
    bias_qcast = np.array([[[[0.0, -1.0]]]], dtype=np.float32)
    py_qc, c_qc = _run_py_and_optionally_c(
        lambda: Attention(
            ["q", "k", "v", "m"],
            ["y", "pk", "pv", "qk"],
            is_causal=0,
            softmax_precision=TensorProto.FLOAT,
            qk_matmul_output_mode=3,
            dtype="float32",
        ),
        [
            _tensor(q_bf1, "bfloat16"),
            _tensor(k_bf2, "bfloat16"),
            _tensor(v_bf2, "bfloat16"),
            _tensor(bias_qcast, "float32"),
        ],
    )
    p1_f32 = float(np.float32(1.0 / (1.0 + math.exp(1.0))))
    p1_bf16 = float(_bf16_to_float32(_bf16_bits(np.array([p1_f32], dtype=np.float32)))[0])
    np.testing.assert_allclose(py_qc[3].data.reshape(-1)[1], p1_f32, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(py_qc[0].data.reshape(-1)[0], p1_bf16 * 1024.0, rtol=1e-5, atol=1e-5)
    assert abs(float(py_qc[0].data.item()) - p1_f32 * 1024.0) > 0.5
    if c_qc is not None:
        np.testing.assert_allclose(py_qc[0].data, c_qc[0].data, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(py_qc[3].data, c_qc[3].data, rtol=1e-5, atol=1e-5)

    # 5. Plan B alignment, finite negative bias [-1e4, -1e4], and all-masked zero without NaN
    q_nz = np.array([[[[1.0]]]], dtype=np.float32)
    k_nz = np.array([[[[0.0], [6.0]]]], dtype=np.float32)
    bias_0_m3 = np.array([[[[0.0, -3.0]]]], dtype=np.float32)
    expected_capped = 3.0 * math.tanh(2.0)
    expected_nz_y = 1.0 / (1.0 + math.exp(-(expected_capped - 3.0)))
    for mode in (0, 1, 2, 3):
        py_pb, c_pb = _run_py_and_optionally_c(
            lambda m=mode: Attention(
                ["q", "k", "v", "m"],
                ["y", "pk", "pv", "qk"],
                scale=1.0,
                is_causal=0,
                softcap=3.0,
                qk_matmul_output_mode=m,
                dtype="float32",
            ),
            [_tensor(q_nz, "float32"), _tensor(k_nz, "float32"), _tensor(v0, "float32"), _tensor(bias_0_m3, "float32")],
        )
        np.testing.assert_allclose(py_pb[0].data.reshape(-1), [expected_nz_y], rtol=1e-5, atol=1e-5)
        if c_pb is not None:
            for g_py, g_c in zip(py_pb, c_pb):
                np.testing.assert_allclose(g_py.data, g_c.data, rtol=2e-5, atol=2e-5)

    mask_false = np.array([[[[False, False]]]], dtype=np.bool_)
    py_am, c_am = _run_py_and_optionally_c(
        lambda: Attention(
            ["q", "k", "v", "m"], ["y", "pk", "pv", "qk"], is_causal=0, softcap=3.0, qk_matmul_output_mode=3, dtype="float32"
        ),
        [_tensor(q1, "float32"), _tensor(k0, "float32"), _tensor(v0, "float32"), _tensor(mask_false, "bool")],
    )
    assert np.all(py_am[0].data == 0.0) and not np.any(np.isnan(py_am[0].data))
    assert np.all(py_am[3].data == 0.0) and not np.any(np.isnan(py_am[3].data))
    if c_am is not None:
        np.testing.assert_array_equal(py_am[0].data, c_am[0].data)
        np.testing.assert_array_equal(py_am[3].data, c_am[3].data)

    # All-masked nonpad=[0] -> Y=0 & mode3=0 without NaN
    nonpad_zero = np.array([0], dtype=np.int64)
    py_np0, c_np0 = _run_py_and_optionally_c(
        lambda: Attention(
            ["q", "k", "v", "", "", "", "np"],
            ["y", "pk", "pv", "qk"],
            is_causal=1,
            qk_matmul_output_mode=3,
            dtype="float32",
        ),
        [_tensor(q0, "float32"), _tensor(k0, "float32"), _tensor(v0, "float32"), None, None, None, _tensor(nonpad_zero, "int64")],
    )
    assert np.all(py_np0[0].data == 0.0) and not np.any(np.isnan(py_np0[0].data))
    assert np.all(py_np0[3].data == 0.0) and not np.any(np.isnan(py_np0[3].data))
    if c_np0 is not None:
        np.testing.assert_array_equal(py_np0[0].data, c_np0[0].data)
        np.testing.assert_array_equal(py_np0[3].data, c_np0[3].data)

    assert private_calls["count"] == 0


def test_python_attention_fallback_matches_c_on_3d_cache_windows_nonpad_and_bf16(monkeypatch):
    has_c = os.path.exists(nn.TENSOR_OPS_LIB_PATH)
    private_calls = _forbid_onnx_private_compute_attention(monkeypatch)
    rng = np.random.default_rng(20261210)

    # 1. Step 4 3D + KV cache + GQA + short mask + causal + softcap + sliding window across modes 0/1/2/3
    q3 = rng.standard_normal((2, 5, 32), dtype=np.float32)
    k3 = rng.standard_normal((2, 4, 16), dtype=np.float32)
    v3 = rng.standard_normal((2, 4, 12), dtype=np.float32)
    pk = rng.standard_normal((2, 2, 3, 8), dtype=np.float32)
    pv = rng.standard_normal((2, 2, 3, 6), dtype=np.float32)
    short_mask = rng.uniform(-1.0, 0.5, size=(5, 5)).astype(np.float32)

    for qk_mode in (0, 1, 2, 3):
        ref_outs = _attention_plan_b_reference(
            q3,
            k3,
            v3,
            attn_mask=short_mask,
            past_key=pk,
            past_value=pv,
            q_num_heads=4,
            kv_num_heads=2,
            is_causal=True,
            softcap=3.5,
            qk_matmul_output_mode=qk_mode,
            left_window_size=3,
            right_window_size=0,
            softmax_precision=TensorProto.FLOAT,
        )
        inputs3 = [
            _tensor(q3, "float32"),
            _tensor(k3, "float32"),
            _tensor(v3, "float32"),
            _tensor(short_mask, "float32"),
            _tensor(pk, "float32"),
            _tensor(pv, "float32"),
        ]
        make_op3 = lambda m=qk_mode: Attention(
            ["q", "k", "v", "mask", "pk", "pv"],
            ["y", "pres_k", "pres_v", "qk"],
            q_num_heads=4,
            kv_num_heads=2,
            is_causal=1,
            softcap=3.5,
            qk_matmul_output_mode=m,
            left_window_size=3,
            right_window_size=0,
            softmax_precision=TensorProto.FLOAT,
            dtype="float32",
            version="25",
        )
        c_outs = make_op3().forward(*inputs3)["tensor"] if has_c else None
        with monkeypatch.context() as mp:
            _disable_c_backend(mp)
            py_outs = make_op3().forward(*inputs3)["tensor"]
        for g_py, r_arr in zip(py_outs, ref_outs):
            np.testing.assert_allclose(g_py.data, r_arr, rtol=2e-5, atol=2e-5)
        if c_outs is not None:
            for g_py, g_c in zip(py_outs, c_outs):
                np.testing.assert_allclose(g_py.data, g_c.data, rtol=2e-5, atol=2e-5)

    # 2. Step 4 4D + GQA + nonpad_kv_seqlen + causal + window + mode 3
    q4 = rng.standard_normal((2, 4, 3, 8), dtype=np.float32)
    k4 = rng.standard_normal((2, 2, 6, 8), dtype=np.float32)
    v4 = rng.standard_normal((2, 2, 6, 8), dtype=np.float32)
    nonpad = np.array([5, 2], dtype=np.int64)
    ref_np = _attention_plan_b_reference(
        q4,
        k4,
        v4,
        nonpad_kv_seqlen=nonpad,
        is_causal=True,
        left_window_size=2,
        right_window_size=0,
        qk_matmul_output_mode=3,
    )
    inputs_np = [
        _tensor(q4, "float32"),
        _tensor(k4, "float32"),
        _tensor(v4, "float32"),
        None,
        None,
        None,
        _tensor(nonpad, "int64"),
    ]
    make_op_np = lambda: Attention(
        ["q", "k", "v", "", "", "", "nonpad"],
        ["y", "pk_o", "pv_o", "qk_o"],
        is_causal=1,
        left_window_size=2,
        right_window_size=0,
        qk_matmul_output_mode=3,
        dtype="float32",
        version="25",
    )
    c_np = make_op_np().forward(*inputs_np)["tensor"] if has_c else None
    with monkeypatch.context() as mp:
        _disable_c_backend(mp)
        py_np = make_op_np().forward(*inputs_np)["tensor"]
    for g_py, r_arr in zip(py_np, ref_np):
        np.testing.assert_allclose(g_py.data, r_arr, rtol=2e-5, atol=2e-5)
    if c_np is not None:
        for g_py, g_c in zip(py_np, c_np):
            np.testing.assert_allclose(g_py.data, g_c.data, rtol=2e-5, atol=2e-5)

    # 3. BF16 parity (uint16 bit storage preserved on Python fallback)
    q_bf = _bf16_bits(np.linspace(-1.0, 1.0, 1 * 4 * 3 * 4, dtype=np.float32).reshape(1, 4, 3, 4))
    k_bf = _bf16_bits(np.linspace(0.8, -0.9, 1 * 2 * 5 * 4, dtype=np.float32).reshape(1, 2, 5, 4))
    v_bf = _bf16_bits(np.linspace(-0.6, 0.7, 1 * 2 * 5 * 3, dtype=np.float32).reshape(1, 2, 5, 3))
    bf_inputs = [_tensor(q_bf, "bfloat16"), _tensor(k_bf, "bfloat16"), _tensor(v_bf, "bfloat16")]
    make_op_bf = lambda: Attention(["q", "k", "v"], ["y"], dtype="bfloat16", is_causal=1, softcap=3.0)
    c_bf = make_op_bf().forward(*bf_inputs)["tensor"] if has_c else None
    with monkeypatch.context() as mp:
        _disable_c_backend(mp)
        py_bf = make_op_bf().forward(*bf_inputs)["tensor"]
    assert py_bf.data.dtype == np.uint16
    if c_bf is not None:
        np.testing.assert_allclose(_bf16_to_float32(py_bf.data), _bf16_to_float32(c_bf.data), rtol=2e-2, atol=2e-2)

    # 4. Preserve _resolve_shapes validation on Python fallback
    with monkeypatch.context() as mp:
        _disable_c_backend(mp)
        with pytest.raises(ValueError, match="must not be specified for 4D"):
            Attention(["q", "k", "v"], ["y"], q_num_heads=4, kv_num_heads=2, version="25").forward(
                _tensor(q4, "float32"), _tensor(k4, "float32"), _tensor(v4, "float32")
            )
        with pytest.raises(ValueError, match="nonpad_kv_seqlen cannot be combined with past cache"):
            Attention(["q", "k", "v", "", "pk", "pv", "np"], ["y"], version="25").forward(
                _tensor(q4, "float32"),
                _tensor(k4, "float32"),
                _tensor(v4, "float32"),
                None,
                _tensor(pk[:2, :, :2, :], "float32"),
                _tensor(pv[:2, :, :2, :8] if pv.shape[3] >= 8 else np.zeros((2, 2, 2, 8), dtype=np.float32), "float32"),
                _tensor(nonpad, "int64"),
            )

    assert private_calls["count"] == 0


def test_onnx_import_attention_preserves_attributes(tmp_path):
    graph = helper.make_graph(
        [
            helper.make_node(
                "Attention",
                ["q", "k", "v"],
                ["y"],
                q_num_heads=4,
                kv_num_heads=2,
                scale=0.5,
                is_causal=1,
                softmax_precision=TensorProto.FLOAT,
                softcap=2.5,
                qk_matmul_output_mode=3,
            )
        ],
        "attention_import",
        [
            helper.make_tensor_value_info("q", TensorProto.FLOAT, [1, 2, 16]),
            helper.make_tensor_value_info("k", TensorProto.FLOAT, [1, 3, 8]),
            helper.make_tensor_value_info("v", TensorProto.FLOAT, [1, 3, 6]),
        ],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2, 12])],
    )
    model_path = tmp_path / "attention.onnx"
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 24)]), model_path)

    imported = [op for op in ONNXImport(str(model_path), strict=True) if isinstance(op, Attention)]
    assert len(imported) == 1
    assert imported[0].q_num_heads == 4
    assert imported[0].kv_num_heads == 2
    assert imported[0].scale == 0.5
    assert imported[0].is_causal == 1
    assert imported[0].softmax_precision == TensorProto.FLOAT
    assert imported[0].softcap == 2.5
    assert imported[0].qk_matmul_output_mode == 3
    assert imported[0].version == "24"
