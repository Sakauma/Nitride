import os
import subprocess
from pathlib import Path
import numpy as np
import onnx
from onnx import TensorProto, helper
from onnx.reference import ReferenceEvaluator
import pytest

import nn
from nn import Graph, Tensor
from nn.ONNXImport import ONNXImport
from nn.Operators import Attention, Resize
from tools.model_suite import _build_transformer_block, _build_vision_cnn


ROOT = Path(__file__).resolve().parents[1]


def _run_onnx_ref(node, inputs_info, outputs_info, feeds, opset=25):
    graph = helper.make_graph([node], "step4_ref", inputs_info, outputs_info)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", opset)])
    return ReferenceEvaluator(model).run(None, feeds)


def _step4_attention_plan_b_ref(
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
):
    """Independent Nitride S1 Plan B reference for Step 4 C-lowering tests.

    Locked ONNX 1.21.0 ReferenceEvaluator rejects opset 25 window attributes
    (`left_window_size`/`right_window_size`) and diverges from Plan B on
    `softcap + mask/causal`.
    """
    q_arr = np.asarray(q, dtype=np.float64)
    k_arr = np.asarray(k, dtype=np.float64)
    v_arr = np.asarray(v, dtype=np.float64)
    rank = q_arr.ndim
    if rank == 3:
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

    score_scale = (1.0 / np.sqrt(float(hd))) if scale is None else float(scale)
    raw_s = np.matmul(q4, np.swapaxes(k_exp, -2, -1)) * score_scale
    cap = 0.0 if (softcap is None or float(softcap) <= 0.0) else float(softcap)
    capped_s = np.tanh(raw_s / cap) * cap if cap > 0.0 else raw_s

    bias = np.zeros((b, qh, qs, ts), dtype=np.float64)
    if attn_mask is not None:
        raw_m = np.asarray(attn_mask)
        vals = np.where(raw_m.astype(bool), 0.0, -np.inf) if raw_m.dtype == np.bool_ else raw_m.astype(np.float64)
        arr = vals.reshape((1,) * (4 - raw_m.ndim) + raw_m.shape)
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
        bias = arr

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
    sm_in = with_bias.astype(np.float32).astype(np.float64) if softmax_precision == TensorProto.FLOAT else with_bias
    max_score = np.max(sm_in, axis=-1, keepdims=True)
    all_masked = all_bias_neginf | np.isneginf(max_score)
    safe_max = np.where(all_masked, 0.0, max_score)
    is_neginf = np.isneginf(sm_in)
    safe_in = np.where(is_neginf | all_masked, safe_max, sm_in)
    w = np.where(is_neginf | all_masked, 0.0, np.exp(safe_in - safe_max))
    denom = np.sum(w, axis=-1, keepdims=True)
    inv_denom = np.where(denom > 0.0, 1.0 / np.where(denom > 0.0, denom, 1.0), 0.0)
    probs = w * inv_denom
    if softmax_precision == TensorProto.FLOAT:
        probs = probs.astype(np.float32).astype(np.float64)
    probs = np.where(all_masked, 0.0, probs)

    pw = probs.astype(np.float32).astype(np.float64)
    y4 = np.where(all_masked, 0.0, np.matmul(pw, v_exp))
    y_out = y4.transpose(0, 2, 1, 3).reshape(b, qs, qh * vhd) if rank == 3 else y4

    if int(qk_matmul_output_mode) == 3:
        qk_out = probs
    elif int(qk_matmul_output_mode) == 2:
        qk_out = with_bias
    else:
        qk_out = capped_s
    return [y_out.astype(np.float32), pres_k.astype(np.float32), pres_v.astype(np.float32), qk_out.astype(np.float32)]


class _NativeCpuAttentionSpyLib:
    def __init__(self, orig_lib):
        self._orig = orig_lib
        self.ext_calls = 0

    def attention_ext_forward(self, *args):
        self.ext_calls += 1
        return self._orig.attention_ext_forward(*args)

    def __getattr__(self, name):
        return getattr(self._orig, name)


def test_pure_c_attention_covers_3d_kv_cache_sliding_window_nonpad_and_aux_modes(monkeypatch):
    import onnx.reference.ops.op_attention as ref_att_mod

    rng = np.random.default_rng(20261210)
    q3 = rng.standard_normal((2, 5, 32), dtype=np.float32)
    k3 = rng.standard_normal((2, 4, 16), dtype=np.float32)
    v3 = rng.standard_normal((2, 4, 12), dtype=np.float32)
    pk = rng.standard_normal((2, 2, 3, 8), dtype=np.float32)
    pv = rng.standard_normal((2, 2, 3, 6), dtype=np.float32)
    short_mask = rng.uniform(-1.0, 0.5, size=(5, 5)).astype(np.float32)

    for qk_mode in (0, 1, 2, 3):
        ref_outs = _step4_attention_plan_b_ref(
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

        monkeypatch.setattr(
            ref_att_mod,
            "_compute_attention",
            lambda *a, **kw: (_ for _ in ()).throw(AssertionError("Private ONNX fallback invoked")),
        )
        monkeypatch.setattr(
            Attention,
            "_forward_python",
            lambda *a, **kw: (_ for _ in ()).throw(AssertionError("Python fallback invoked")),
        )
        op = Attention(
            ["q", "k", "v", "mask", "pk", "pv"],
            ["y", "pres_k", "pres_v", "qk"],
            q_num_heads=4,
            kv_num_heads=2,
            is_causal=1,
            softcap=3.5,
            qk_matmul_output_mode=qk_mode,
            left_window_size=3,
            right_window_size=0,
            softmax_precision=TensorProto.FLOAT,
            dtype="float32",
            version="25",
        )
        assert op._has_attention_ext_c_backend is True
        assert not getattr(op.lib, "is_cuda_backend", False)
        spy = _NativeCpuAttentionSpyLib(op.lib)
        op.lib = spy
        got = op.forward(
            Tensor(*q3.shape, data=q3),
            Tensor(*k3.shape, data=k3),
            Tensor(*v3.shape, data=v3),
            Tensor(*short_mask.shape, data=short_mask),
            Tensor(*pk.shape, data=pk),
            Tensor(*pv.shape, data=pv),
        )["tensor"]
        monkeypatch.undo()

        assert spy.ext_calls == 1
        for g_t, r_arr in zip(got, ref_outs):
            np.testing.assert_allclose(g_t.data, r_arr, rtol=2e-5, atol=2e-5)

    q4 = rng.standard_normal((2, 4, 3, 8), dtype=np.float32)
    k4 = rng.standard_normal((2, 2, 6, 8), dtype=np.float32)
    v4 = rng.standard_normal((2, 2, 6, 8), dtype=np.float32)
    nonpad = np.array([5, 2], dtype=np.int64)
    ref_np = _step4_attention_plan_b_ref(
        q4,
        k4,
        v4,
        nonpad_kv_seqlen=nonpad,
        is_causal=True,
        left_window_size=2,
        right_window_size=0,
        qk_matmul_output_mode=3,
    )

    monkeypatch.setattr(
        ref_att_mod,
        "_compute_attention",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("Private ONNX fallback invoked")),
    )
    monkeypatch.setattr(
        Attention,
        "_forward_python",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("Python fallback invoked")),
    )
    op_np = Attention(
        ["q", "k", "v", "", "", "", "nonpad"],
        ["y", "pk_o", "pv_o", "qk_o"],
        is_causal=1,
        left_window_size=2,
        right_window_size=0,
        qk_matmul_output_mode=3,
        dtype="float32",
        version="25",
    )
    assert op_np._has_attention_ext_c_backend is True
    assert not getattr(op_np.lib, "is_cuda_backend", False)
    spy_np = _NativeCpuAttentionSpyLib(op_np.lib)
    op_np.lib = spy_np
    got_np = op_np.forward(
        Tensor(*q4.shape, data=q4),
        Tensor(*k4.shape, data=k4),
        Tensor(*v4.shape, data=v4),
        None,
        None,
        None,
        Tensor(*nonpad.shape, dtype="int64", data=nonpad),
    )["tensor"]
    monkeypatch.undo()

    assert spy_np.ext_calls == 1
    for g_t, r_arr in zip(got_np, ref_np):
        np.testing.assert_allclose(g_t.data, r_arr, rtol=2e-5, atol=2e-5)

@pytest.mark.parametrize(
    "mode,antialias,exclude_outside,coord_mode,policy,axes,dtype,proto",
    [
        ("cubic", 0, 0, "half_pixel", "stretch", None, "float32", TensorProto.FLOAT),
        ("cubic", 1, 1, "half_pixel", "not_larger", [2, 3], "float32", TensorProto.FLOAT),
        ("linear", 1, 0, "pytorch_half_pixel", "not_smaller", [-2, -1], "float64", TensorProto.DOUBLE),
        ("cubic", 1, 0, "half_pixel_symmetric", "not_larger", [2, 3], "uint8", TensorProto.UINT8),
        ("linear", 0, 0, "tf_crop_and_resize", "stretch", [2, 3], "float32", TensorProto.FLOAT),
        ("nearest", 0, 0, "tf_crop_and_resize", "stretch", [2, 3], "int8", TensorProto.INT8),
    ],
)
def test_pure_c_resize_covers_cubic_antialias_crop_axes_and_aspect_policies(
    monkeypatch, mode, antialias, exclude_outside, coord_mode, policy, axes, dtype, proto
):
    rng = np.random.default_rng(77)
    if dtype == "uint8":
        x = rng.integers(0, 256, size=(1, 2, 10, 5), dtype=np.uint8)
    elif dtype == "int8":
        x = rng.integers(-100, 100, size=(1, 2, 8, 6), dtype=np.int8)
    elif dtype == "float64":
        x = rng.standard_normal((1, 2, 9, 7)).astype(np.float64)
    else:
        x = rng.standard_normal((1, 2, 10, 5)).astype(np.float32)

    sizes = np.array([5, 5], dtype=np.int64) if axes is not None else np.array([1, 2, 6, 7], dtype=np.int64)
    roi = np.array([-0.2, 0.1, 1.25, 0.9], dtype=np.float32) if axes is not None else np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.float32)

    kwargs = dict(
        mode=mode,
        coordinate_transformation_mode=coord_mode,
        cubic_coeff_a=-0.5,
        exclude_outside=exclude_outside,
        extrapolation_value=-7.0,
        antialias=antialias,
        keep_aspect_ratio_policy=policy,
    )
    if axes is not None:
        kwargs["axes"] = [a + x.ndim if a < 0 else a for a in axes]

    node = helper.make_node("Resize", ["X", "roi", "", "sizes"], ["Y"], **kwargs)
    ref_y = _run_onnx_ref(
        node,
        [
            helper.make_tensor_value_info("X", proto, list(x.shape)),
            helper.make_tensor_value_info("roi", TensorProto.FLOAT, list(roi.shape)),
            helper.make_tensor_value_info("sizes", TensorProto.INT64, list(sizes.shape)),
        ],
        [helper.make_tensor_value_info("Y", proto, None)],
        {"X": x, "roi": roi, "sizes": sizes},
        opset=19,
    )[0]

    monkeypatch.setattr(
        Resize,
        "_run_reference_resize",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("Python ReferenceEvaluator fallback invoked")),
    )
    op = Resize(
        ["X", "roi", "", "sizes"],
        ["Y"],
        mode=mode,
        coord_mode=coord_mode,
        cubic_coeff_a=-0.5,
        exclude_outside=exclude_outside,
        extrapolation_value=-7.0,
        antialias=antialias,
        axes=axes,
        keep_aspect_ratio_policy=policy,
        dtype=dtype,
        version="19",
    )
    xt = Tensor(*x.shape, dtype=dtype, data=x)
    rt = Tensor(*roi.shape, dtype="float32", data=roi)
    st = Tensor(*sizes.shape, dtype="int64", data=sizes)
    shape_meta = op.forward_(nn.Tensor_(*x.shape, dtype=dtype), rt, None, st)["tensor"]
    got_y = op.forward(xt, rt, None, st)["tensor"]

    assert tuple(shape_meta.size) == tuple(ref_y.shape)
    assert tuple(got_y.size) == tuple(ref_y.shape)
    if dtype in {"uint8", "int8"}:
        np.testing.assert_array_equal(got_y.data, ref_y)
    elif dtype == "float64":
        np.testing.assert_allclose(got_y.data, ref_y, rtol=1e-12, atol=1e-12)
    else:
        np.testing.assert_allclose(got_y.data, ref_y, rtol=1e-5, atol=1e-5)


def test_build_cuda_runtime_script_nvcc_forwarding_and_fresh_cache(tmp_path):
    script = ROOT / "tools" / "commands" / "build_cuda_runtime.sh"
    fake_nvcc = tmp_path / "fake_nvcc.sh"
    log_file = tmp_path / "nvcc_args.log"
    out_so = tmp_path / "mock_cuda.so"
    fake_nvcc.write_text(
        f"""#!/usr/bin/env bash
set -euo pipefail
if [ "${{1:-}}" = "--version" ]; then
  printf 'fake nvcc 12.8\\n'
  exit 0
fi
printf '%s\\n' "$*" > "{log_file}"
out=""
while [ "$#" -gt 0 ]; do
  if [ "$1" = "-o" ]; then out="$2"; shift 2; continue; fi
  shift
done
printf 'mock_so\\n' > "$out"
""",
        encoding="utf-8",
    )
    fake_nvcc.chmod(0o755)
    env = os.environ.copy()
    env.pop("LD_PRELOAD", None)
    env["NVCC"] = str(fake_nvcc)

    r1 = subprocess.run(
        ["bash", str(script), "--output", str(out_so), "--arch", "sm_80"],
        cwd=ROOT,
        env=env,
        text=True,
        capture_output=True,
        check=True,
    )
    assert out_so.exists()
    assert "-arch=sm_80" in log_file.read_text(encoding="utf-8")
    assert "Built online CUDA runtime library" in r1.stdout

    r2 = subprocess.run(
        ["bash", str(script), "--output", str(out_so), "--arch", "sm_80"],
        cwd=ROOT,
        env=env,
        text=True,
        capture_output=True,
        check=True,
    )
    assert "is fresh" in r2.stdout


def test_online_cuda_runtime_backend_end_to_end_models_weight_residency_and_fallback(tmp_path):
    script = ROOT / "tools" / "commands" / "build_cuda_runtime.sh"
    cuda_so = tmp_path / "tensor_ops_cuda.so"
    build_env = os.environ.copy()
    build_env.pop("LD_PRELOAD", None)
    subprocess.run(
        ["bash", str(script), "--simulate-host", "--output", str(cuda_so)],
        cwd=ROOT,
        env=build_env,
        check=True,
        capture_output=True,
        text=True,
    )
    assert cuda_so.exists()

    try:
        lib = nn.load_cuda_backend(str(cuda_so), force_reload=True)
        assert lib is not None
        assert nn.cuda_is_available() is True
        assert nn.cuda_device_count() >= 1
        assert nn.cuda_is_simulated() is True

        rng_m = np.random.default_rng(1234)
        cnn_path = _build_vision_cnn(tmp_path)
        cnn_model = onnx.load(cnn_path)
        cnn_img = rng_m.standard_normal((1, 3, 16, 16), dtype=np.float32)
        cnn_ref = ReferenceEvaluator(cnn_model).run(None, {"image": cnn_img})[0]

        nn.cuda_reset_pool()
        nn.cuda_reset_stats()
        cnn_ops = ONNXImport(str(cnn_path), strict=True)
        g_cuda = Graph(cnn_ops, ["image"], ["probs"], device="cuda")
        assert g_cuda.device == "cuda"

        init_stats = nn.cuda_runtime_stats()
        assert init_stats["cached_weight_count"] >= 4
        assert init_stats["cached_weight_bytes"] > 0

        nn.cuda_reset_stats()
        x_in = Tensor(*cnn_img.shape, dtype="float32", data=cnn_img)
        out1 = g_cuda.forward(x_in)
        stats_1 = nn.cuda_runtime_stats()
        np.testing.assert_allclose(out1.data, cnn_ref, rtol=1e-5, atol=1e-5)
        assert stats_1["h2d_transfers"] > 0
        assert stats_1["d2h_transfers"] > 0

        h2d_per_run = stats_1["h2d_transfers"]
        assert h2d_per_run <= len(g_cuda._compiled_steps)
        for _ in range(3):
            out_next = g_cuda.forward(x_in)
            np.testing.assert_allclose(out_next.data, cnn_ref, rtol=1e-5, atol=1e-5)
        stats_4 = nn.cuda_runtime_stats()
        assert stats_4["h2d_transfers"] == 4 * h2d_per_run

        tf_path = _build_transformer_block(tmp_path)
        tf_model = onnx.load(tf_path)
        tf_tok = rng_m.standard_normal((2, 4, 8), dtype=np.float32)
        tf_ref = ReferenceEvaluator(tf_model).run(None, {"tokens": tf_tok})[0]
        g_tf = Graph(ONNXImport(str(tf_path), strict=True), ["tokens"], ["normalized"], device="auto")
        assert g_tf.device == "cuda"
        tf_out_cuda = g_tf.forward(Tensor(*tf_tok.shape, dtype="float32", data=tf_tok))
        np.testing.assert_allclose(tf_out_cuda.data, tf_ref, rtol=1e-5, atol=1e-5)

        g_tf.to("cpu")
        assert g_tf.device == "cpu"
        tf_out_cpu = g_tf.forward(Tensor(*tf_tok.shape, dtype="float32", data=tf_tok))
        np.testing.assert_allclose(tf_out_cpu.data, tf_ref, rtol=1e-5, atol=1e-5)

        rng = np.random.default_rng(99)
        q = rng.standard_normal((1, 4, 16), dtype=np.float32)
        k = rng.standard_normal((1, 4, 8), dtype=np.float32)
        v = rng.standard_normal((1, 4, 8), dtype=np.float32)
        att_op = Attention(
            ["q", "k", "v"],
            ["att_y"],
            q_num_heads=2,
            kv_num_heads=1,
            is_causal=1,
            left_window_size=2,
            right_window_size=0,
            softcap=2.0,
            dtype="float32",
            version="25",
        )
        rsz_sizes = nn.Operators.Constant([], ["sz"], value=np.array([1, 8, 8], dtype=np.int64), dtype="int64")
        rsz_op = Resize(["att_y", "", "", "sz"], ["y"], mode="cubic", antialias=1, dtype="float32", version="19")
        g_ar_cpu = Graph([att_op, rsz_sizes, rsz_op], ["q", "k", "v"], ["y"], device="cpu")
        y_cpu = g_ar_cpu.forward(Tensor(*q.shape, data=q), Tensor(*k.shape, data=k), Tensor(*v.shape, data=v))

        att_op2 = Attention(
            ["q", "k", "v"],
            ["att_y"],
            q_num_heads=2,
            kv_num_heads=1,
            is_causal=1,
            left_window_size=2,
            right_window_size=0,
            softcap=2.0,
            dtype="float32",
            version="25",
        )
        rsz_sizes2 = nn.Operators.Constant([], ["sz"], value=np.array([1, 8, 8], dtype=np.int64), dtype="int64")
        rsz_op2 = Resize(["att_y", "", "", "sz"], ["y"], mode="cubic", antialias=1, dtype="float32", version="19")
        g_ar_cuda = Graph([att_op2, rsz_sizes2, rsz_op2], ["q", "k", "v"], ["y"], device="cuda")
        y_cuda = g_ar_cuda.forward(Tensor(*q.shape, data=q), Tensor(*k.shape, data=k), Tensor(*v.shape, data=v))
        np.testing.assert_allclose(y_cuda.data, y_cpu.data, rtol=2e-5, atol=2e-5)

        add_i4_a = Tensor(4, dtype="int4", data=np.array([1, -2, 3, -4], dtype=np.int8))
        add_i4_b = Tensor(4, dtype="int4", data=np.array([2, 1, -1, 2], dtype=np.int8))
        g_hybrid = Graph([nn.Operators.ADD(["a", "b"], ["y"], dtype="int4")], ["a", "b"], ["y"], device="cuda")
        y_i4 = g_hybrid.forward(add_i4_a, add_i4_b)
        np.testing.assert_array_equal(y_i4.data, np.array([3, -1, 2, -2], dtype=np.int8))
    finally:
        nn.set_default_device("cpu")
        nn.unload_cuda_backend()

    assert nn.cuda_is_available() is False
    with pytest.raises(RuntimeError, match="unavailable"):
        Graph([nn.Operators.RELU(["x"], ["y"], dtype="float32")], ["x"], ["y"], device="cuda")
