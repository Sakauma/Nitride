import os
from pathlib import Path
import shutil
import subprocess
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
from onnx.reference import ReferenceEvaluator
import pytest

import nn
from nn import (
    FlashAttention,
    Graph,
    MambaSelectiveScan,
    OTPlanSession,
    Tensor,
    cuda_reset_pool,
    cuda_reset_stats,
    cuda_runtime_stats,
    load_cuda_backend,
    partition_for_tensorrt,
)
from nn.ONNXImport import ONNXImport


REPO_ROOT = Path(__file__).resolve().parent.parent


def _clean_compiler_env() -> dict:
    env = dict(os.environ)
    env.pop("LD_PRELOAD", None)
    env.pop("ASAN_OPTIONS", None)
    env.pop("UBSAN_OPTIONS", None)
    env.pop("TENSOR_OPS_LIB", None)
    return env


def _ensure_cuda_sim_lib(tmp_path: Path, monkeypatch) -> Path:
    so_path = tmp_path / "tensor_ops_cuda_p4.so"
    script = REPO_ROOT / "tools" / "commands" / "build_cuda_runtime.sh"
    env = _clean_compiler_env()
    subprocess.run(
        ["bash", str(script), "--simulate-host", "--output", str(so_path)],
        check=True,
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
    )
    monkeypatch.setenv("TENSOR_OPS_CUDA_LIB", str(so_path))
    nn.unload_cuda_backend()
    load_cuda_backend(str(so_path), force_reload=True)
    return so_path


def _ref_flash_attention_f64(
    q,
    k,
    v,
    *,
    q_heads=0,
    kv_heads=0,
    scale=0.0,
    is_causal=0,
    window_size=-1,
    softcap=0.0,
    attn_bias=None,
    past_k=None,
    past_v=None,
):
    q = np.asarray(q, dtype=np.float64)
    k = np.asarray(k, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    rank = q.ndim
    b = q.shape[0]
    if rank == 4:
        qh, qs, hd = q.shape[1], q.shape[2], q.shape[3]
        kvh, ks, vd = k.shape[1], k.shape[2], v.shape[3]
        q4, k4, v4 = q, k, v
    else:
        qs, ks = q.shape[1], k.shape[1]
        qh = q_heads if q_heads > 0 else 1
        kvh = kv_heads if kv_heads > 0 else qh
        hd = q.shape[2] // qh
        vd = v.shape[2] // kvh
        q4 = q.reshape(b, qs, qh, hd).transpose(0, 2, 1, 3)
        k4 = k.reshape(b, ks, kvh, hd).transpose(0, 2, 1, 3)
        v4 = v.reshape(b, ks, kvh, vd).transpose(0, 2, 1, 3)

    ps = 0
    if past_k is not None:
        pk4 = np.asarray(past_k, dtype=np.float64)
        ps = pk4.shape[2]
        k4 = np.concatenate([pk4, k4], axis=2)
    if past_v is not None:
        pv4 = np.asarray(past_v, dtype=np.float64)
        v4 = np.concatenate([pv4, v4], axis=2)

    rep = qh // kvh
    ke = np.repeat(k4, rep, axis=1) if rep > 1 else k4
    ve = np.repeat(v4, rep, axis=1) if rep > 1 else v4
    sc = (1.0 / np.sqrt(float(hd))) if scale == 0.0 else float(scale)
    scores = np.matmul(q4, np.swapaxes(ke, -1, -2)) * sc
    if softcap > 0.0:
        scores = softcap * np.tanh(scores / softcap)
    ts = ps + ks
    if is_causal or window_size >= 0:
        qp = (ps + np.arange(qs))[:, None]
        kp = np.arange(ts)[None, :]
        mask = np.zeros((qs, ts), dtype=bool)
        if is_causal:
            mask |= kp > qp
        if window_size >= 0:
            mask |= kp < (qp - window_size)
        scores = np.where(mask[None, None, :, :], -np.inf, scores)
    if attn_bias is not None:
        if attn_bias.dtype == np.bool_:
            scores = np.where(attn_bias, scores, -np.inf)
        else:
            scores = scores + np.asarray(attn_bias, dtype=np.float64)
    mx = np.max(scores, axis=-1, keepdims=True)
    mx_safe = np.where(np.isfinite(mx), mx, 0.0)
    ex = np.where(scores == -np.inf, 0.0, np.exp(scores - mx_safe))
    dn = np.sum(ex, axis=-1, keepdims=True)
    pr = np.where(dn > 0.0, ex / np.where(dn > 0.0, dn, 1.0), 0.0)
    out4 = np.matmul(pr, ve)
    out = out4.transpose(0, 2, 1, 3).reshape(b, qs, qh * vd) if rank == 3 else out4
    return out, k4, v4


def _ref_mamba_scan_f64(
    u,
    dt,
    a,
    b_ssm,
    c_ssm,
    *,
    d_skip=None,
    z=None,
    dt_bias=None,
    past_state=None,
    delta_softplus=True,
    channel_last=False,
):
    ua = np.asarray(u, dtype=np.float64)
    dta = np.asarray(dt, dtype=np.float64)
    aa = np.asarray(a, dtype=np.float64)
    ba = np.asarray(b_ssm, dtype=np.float64)
    ca = np.asarray(c_ssm, dtype=np.float64)
    if channel_last:
        ua = np.swapaxes(ua, 1, 2)
        dta = np.swapaxes(dta, 1, 2)
        ba = np.swapaxes(ba, 1, 2) if ba.ndim == 3 else np.moveaxis(ba, 1, -1)
        ca = np.swapaxes(ca, 1, 2) if ca.ndim == 3 else np.moveaxis(ca, 1, -1)
    bsz, dsz, lsz = ua.shape
    nsz = aa.shape[1]
    if dt_bias is not None:
        dta = dta + np.asarray(dt_bias, dtype=np.float64)[None, :, None]
    if delta_softplus:
        dta = np.maximum(dta, 0.0) + np.log1p(np.exp(-np.abs(dta)))
    if ba.ndim == 3:
        be = np.broadcast_to(ba[:, None, :, :], (bsz, dsz, nsz, lsz))
        ce = np.broadcast_to(ca[:, None, :, :], (bsz, dsz, nsz, lsz))
    else:
        g = ba.shape[1]
        be = np.repeat(ba, dsz // g, axis=1)
        ce = np.repeat(ca, dsz // g, axis=1)
    h = np.zeros((bsz, dsz, nsz), dtype=np.float64) if past_state is None else np.asarray(past_state, dtype=np.float64).copy()
    y = np.zeros((bsz, dsz, lsz), dtype=np.float64)
    dv = None if d_skip is None else np.asarray(d_skip, dtype=np.float64)
    for t in range(lsz):
        dt_t = dta[:, :, t:t + 1]
        u_t = ua[:, :, t:t + 1]
        h = np.exp(dt_t * aa[None, :, :]) * h + (dt_t * u_t) * be[:, :, :, t]
        yt = np.sum(h * ce[:, :, :, t], axis=-1)
        if dv is not None:
            yt = yt + dv[None, :] * ua[:, :, t]
        y[:, :, t] = yt
    if z is not None:
        za = np.asarray(z, dtype=np.float64)
        if channel_last:
            za = np.swapaxes(za, 1, 2)
        y = y * (za / (1.0 + np.exp(-za)))
    out = np.swapaxes(y, 1, 2) if channel_last else y
    return out, h


def test_flash_attention_tiled_online_softmax_gqa_kvcache_window_cpu_and_cuda(tmp_path, monkeypatch):
    _ensure_cuda_sim_lib(tmp_path, monkeypatch)
    rng = np.random.default_rng(20260401)

    q_long = rng.standard_normal((1, 8, 96, 32)).astype(np.float32) * 0.25
    k_long = rng.standard_normal((1, 2, 96, 32)).astype(np.float32) * 0.25
    v_long = rng.standard_normal((1, 2, 96, 32)).astype(np.float32) * 0.25
    bias_long = rng.standard_normal((1, 1, 96, 96)).astype(np.float32) * 0.1

    ref_y, _, _ = _ref_flash_attention_f64(
        q_long,
        k_long,
        v_long,
        is_causal=1,
        window_size=19,
        softcap=25.0,
        attn_bias=bias_long,
    )

    for dev in ("cpu", "cuda"):
        fa = FlashAttention(
            ["q", "k", "v", "b"],
            ["y"],
            is_causal=1,
            window_size=19,
            softcap=25.0,
            dtype="float32",
        )
        g = Graph([fa], ["q", "k", "v", "b"], ["y"], device=dev)
        out = g.forward(
            Tensor(*q_long.shape, dtype="float32", data=q_long),
            Tensor(*k_long.shape, dtype="float32", data=k_long),
            Tensor(*v_long.shape, dtype="float32", data=v_long),
            Tensor(*bias_long.shape, dtype="float32", data=bias_long),
        )
        assert g.arena_memory_stats()["c_vm_active"] is True
        np.testing.assert_allclose(out.data, ref_y.astype(np.float32), rtol=1e-4, atol=1e-4)

    b, qh, kvh, hd = 2, 6, 2, 16
    s_tot = 15
    q_all = rng.standard_normal((b, s_tot, qh * hd)).astype(np.float32) * 0.3
    k_all = rng.standard_normal((b, s_tot, kvh * hd)).astype(np.float32) * 0.3
    v_all = rng.standard_normal((b, s_tot, kvh * hd)).astype(np.float32) * 0.3
    full_ref, full_pk, full_pv = _ref_flash_attention_f64(
        q_all, k_all, v_all, q_heads=qh, kv_heads=kvh, is_causal=1
    )

    prefill_len = 11
    g_pre = Graph(
        [FlashAttention(["q", "k", "v"], ["y", "pk", "pv"], q_num_heads=qh, kv_num_heads=kvh, is_causal=1)],
        ["q", "k", "v"],
        ["y", "pk", "pv"],
    )
    y_pre, pk_t, pv_t = g_pre.forward(
        Tensor(b, prefill_len, qh * hd, data=np.ascontiguousarray(q_all[:, :prefill_len, :])),
        Tensor(b, prefill_len, kvh * hd, data=np.ascontiguousarray(k_all[:, :prefill_len, :])),
        Tensor(b, prefill_len, kvh * hd, data=np.ascontiguousarray(v_all[:, :prefill_len, :])),
    )

    g_dec = Graph(
        [
            FlashAttention(
                ["q", "k", "v", "", "pk_in", "pv_in"],
                ["y", "pk_out", "pv_out"],
                q_num_heads=qh,
                kv_num_heads=kvh,
                is_causal=1,
            )
        ],
        ["q", "k", "v", "pk_in", "pv_in"],
        ["y", "pk_out", "pv_out"],
    )
    rem = s_tot - prefill_len
    y_dec, pk_final, pv_final = g_dec.forward(
        Tensor(b, rem, qh * hd, data=np.ascontiguousarray(q_all[:, prefill_len:, :])),
        Tensor(b, rem, kvh * hd, data=np.ascontiguousarray(k_all[:, prefill_len:, :])),
        Tensor(b, rem, kvh * hd, data=np.ascontiguousarray(v_all[:, prefill_len:, :])),
        pk_t,
        pv_t,
    )
    y_cat = np.concatenate([y_pre.data, y_dec.data], axis=1)
    np.testing.assert_allclose(y_cat, full_ref.astype(np.float32), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(pk_final.data, full_pk.astype(np.float32), rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(pv_final.data, full_pv.astype(np.float32), rtol=1e-6, atol=1e-6)

    q_fp16 = q_long[:, :4, :24, :16].astype(np.float16)
    k_fp16 = k_long[:, :2, :24, :16].astype(np.float16)
    v_fp16 = v_long[:, :2, :24, :16].astype(np.float16)
    mask_bool = (rng.uniform(size=(1, 1, 24, 24)) > 0.2)
    mask_bool[:, :, :, 0] = True
    ref_fp16, _, _ = _ref_flash_attention_f64(q_fp16, k_fp16, v_fp16, attn_bias=mask_bool)
    g16 = Graph([FlashAttention(["q", "k", "v", "m"], ["y"], dtype="float16")], ["q", "k", "v", "m"], ["y"])
    out16 = g16.forward(
        Tensor(*q_fp16.shape, dtype="float16", data=q_fp16),
        Tensor(*k_fp16.shape, dtype="float16", data=k_fp16),
        Tensor(*v_fp16.shape, dtype="float16", data=v_fp16),
        Tensor(*mask_bool.shape, dtype="bool", data=mask_bool),
    )
    np.testing.assert_allclose(out16.data.astype(np.float32), ref_fp16.astype(np.float32), rtol=5e-3, atol=5e-3)


def test_mamba_selective_scan_streaming_state_and_sequence_ops_c_vm(tmp_path, monkeypatch):
    _ensure_cuda_sim_lib(tmp_path, monkeypatch)
    rng = np.random.default_rng(20260402)

    b, d, l_tot, n, g_cnt = 2, 16, 11, 8, 4
    u = rng.standard_normal((b, d, l_tot)).astype(np.float32) * 0.4
    dt = rng.standard_normal((b, d, l_tot)).astype(np.float32) * 0.3
    a_log = -np.exp(rng.uniform(-1.5, 0.2, size=(d, n))).astype(np.float32)
    b_ssm = rng.standard_normal((b, g_cnt, n, l_tot)).astype(np.float32) * 0.25
    c_ssm = rng.standard_normal((b, g_cnt, n, l_tot)).astype(np.float32) * 0.25
    d_skip = rng.standard_normal((d,)).astype(np.float32) * 0.2
    z = rng.standard_normal((b, d, l_tot)).astype(np.float32) * 0.5
    dt_bias = rng.uniform(-1.0, 0.5, size=(d,)).astype(np.float32)
    init_state = rng.standard_normal((b, d, n)).astype(np.float32) * 0.1

    ref_full, ref_h = _ref_mamba_scan_f64(
        u,
        dt,
        a_log,
        b_ssm,
        c_ssm,
        d_skip=d_skip,
        z=z,
        dt_bias=dt_bias,
        past_state=init_state,
        delta_softplus=True,
        channel_last=False,
    )

    for dev in ("cpu", "cuda"):
        op_full = MambaSelectiveScan(
            ["u", "dt", "A", "B", "C", "D", "z", "db", "h0"],
            ["y", "h1"],
            delta_softplus=1,
            channel_last=0,
            dtype="float32",
        )
        g_full = Graph(
            [op_full],
            ["u", "dt", "A", "B", "C", "D", "z", "db", "h0"],
            ["y", "h1"],
            device=dev,
        )
        y_full, h_full = g_full.forward(
            Tensor(*u.shape, data=u),
            Tensor(*dt.shape, data=dt),
            Tensor(*a_log.shape, data=a_log),
            Tensor(*b_ssm.shape, data=b_ssm),
            Tensor(*c_ssm.shape, data=c_ssm),
            Tensor(*d_skip.shape, data=d_skip),
            Tensor(*z.shape, data=z),
            Tensor(*dt_bias.shape, data=dt_bias),
            Tensor(*init_state.shape, data=init_state),
        )
        assert g_full.arena_memory_stats()["c_vm_active"] is True
        np.testing.assert_allclose(y_full.data, ref_full.astype(np.float32), rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(h_full.data, ref_h.astype(np.float32), rtol=1e-5, atol=1e-5)

        splits = [(0, 7), (7, 10), (10, 11)]
        h_cur = Tensor(*init_state.shape, data=init_state.copy())
        y_chunks = []
        for s0, s1 in splits:
            ych, h_cur = g_full.forward(
                Tensor(b, d, s1 - s0, data=np.ascontiguousarray(u[:, :, s0:s1])),
                Tensor(b, d, s1 - s0, data=np.ascontiguousarray(dt[:, :, s0:s1])),
                Tensor(*a_log.shape, data=a_log),
                Tensor(b, g_cnt, n, s1 - s0, data=np.ascontiguousarray(b_ssm[:, :, :, s0:s1])),
                Tensor(b, g_cnt, n, s1 - s0, data=np.ascontiguousarray(c_ssm[:, :, :, s0:s1])),
                Tensor(*d_skip.shape, data=d_skip),
                Tensor(b, d, s1 - s0, data=np.ascontiguousarray(z[:, :, s0:s1])),
                Tensor(*dt_bias.shape, data=dt_bias),
                h_cur,
            )
            y_chunks.append(ych.data)
        np.testing.assert_allclose(np.concatenate(y_chunks, axis=2), ref_full.astype(np.float32), rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(h_cur.data, ref_h.astype(np.float32), rtol=1e-5, atol=1e-5)

    u_cl = np.ascontiguousarray(np.swapaxes(u, 1, 2))
    dt_cl = np.ascontiguousarray(np.swapaxes(dt, 1, 2))
    b_cl = np.ascontiguousarray(rng.standard_normal((b, l_tot, n)).astype(np.float32) * 0.2)
    c_cl = np.ascontiguousarray(rng.standard_normal((b, l_tot, n)).astype(np.float32) * 0.2)
    z_cl = np.ascontiguousarray(np.swapaxes(z, 1, 2))
    ref_cl, _ = _ref_mamba_scan_f64(u_cl, dt_cl, a_log, b_cl, c_cl, z=z_cl, channel_last=True)
    g_cl = Graph(
        [MambaSelectiveScan(["u", "dt", "A", "B", "C", "", "z"], ["y"], channel_last=1)],
        ["u", "dt", "A", "B", "C", "z"],
        ["y"],
    )
    out_cl = g_cl.forward(
        Tensor(*u_cl.shape, data=u_cl),
        Tensor(*dt_cl.shape, data=dt_cl),
        Tensor(*a_log.shape, data=a_log),
        Tensor(*b_cl.shape, data=b_cl),
        Tensor(*c_cl.shape, data=c_cl),
        Tensor(*z_cl.shape, data=z_cl),
    )
    np.testing.assert_allclose(out_cl.data, ref_cl.astype(np.float32), rtol=1e-5, atol=1e-5)

    rope_x = rng.standard_normal((2, 4, 6, 32)).astype(np.float32)
    cos_c = rng.standard_normal((16, 16)).astype(np.float32)
    sin_c = rng.standard_normal((16, 16)).astype(np.float32)
    pos_ids = np.array([[2, 3, 4, 5, 6, 7], [0, 1, 2, 3, 4, 5]], dtype=np.int64)
    for inter in (0, 1):
        rope_op = nn.Operators.RotaryEmbedding(["x", "cos", "sin", "pos"], ["y"], interleaved=inter)
        ref_rope = rope_op.forward(
            Tensor(*rope_x.shape, data=rope_x),
            Tensor(*cos_c.shape, data=cos_c),
            Tensor(*sin_c.shape, data=sin_c),
            Tensor(*pos_ids.shape, dtype="int64", data=pos_ids),
        )["tensor"].data
        for dev in ("cpu", "cuda"):
            g_rope = Graph(
                [nn.Operators.RotaryEmbedding(["x", "cos", "sin", "pos"], ["y"], interleaved=inter)],
                ["x", "cos", "sin", "pos"],
                ["y"],
                device=dev,
            )
            out_rope = g_rope.forward(
                Tensor(*rope_x.shape, data=rope_x),
                Tensor(*cos_c.shape, data=cos_c),
                Tensor(*sin_c.shape, data=sin_c),
                Tensor(*pos_ids.shape, dtype="int64", data=pos_ids),
            )
            assert g_rope.arena_memory_stats()["c_vm_active"] is True
            np.testing.assert_allclose(out_rope.data, ref_rope, rtol=1e-5, atol=1e-5)

    la_q = rng.standard_normal((2, 5, 16)).astype(np.float32) * 0.2
    la_k = rng.standard_normal((2, 5, 8)).astype(np.float32) * 0.2
    la_v = rng.standard_normal((2, 5, 8)).astype(np.float32) * 0.2
    la_dec = rng.uniform(-0.5, -0.05, size=(2, 5, 2)).astype(np.float32)
    la_beta = rng.uniform(0.1, 0.9, size=(2, 5, 2)).astype(np.float32)
    la_ref_op = nn.Operators.LinearAttention(
        ["q", "k", "v", "", "dec", "beta"],
        ["y", "st"],
        q_num_heads=4,
        kv_num_heads=2,
        update_rule="gated_delta",
    )
    la_ref_y, la_ref_st = la_ref_op.forward(
        Tensor(*la_q.shape, data=la_q),
        Tensor(*la_k.shape, data=la_k),
        Tensor(*la_v.shape, data=la_v),
        None,
        Tensor(*la_dec.shape, data=la_dec),
        Tensor(*la_beta.shape, data=la_beta),
    )["tensor"]
    for dev in ("cpu", "cuda"):
        g_la = Graph(
            [
                nn.Operators.LinearAttention(
                    ["q", "k", "v", "", "dec", "beta"],
                    ["y", "st"],
                    q_num_heads=4,
                    kv_num_heads=2,
                    update_rule="gated_delta",
                )
            ],
            ["q", "k", "v", "dec", "beta"],
            ["y", "st"],
            device=dev,
        )
        y_la, st_la = g_la.forward(
            Tensor(*la_q.shape, data=la_q),
            Tensor(*la_k.shape, data=la_k),
            Tensor(*la_v.shape, data=la_v),
            Tensor(*la_dec.shape, data=la_dec),
            Tensor(*la_beta.shape, data=la_beta),
        )
        assert g_la.arena_memory_stats()["c_vm_active"] is True
        np.testing.assert_allclose(y_la.data, la_ref_y.data, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(st_la.data, la_ref_st.data, rtol=1e-5, atol=1e-5)


def test_multidomain_onnx_import_and_sdpa_mamba_fusions():
    rng = np.random.default_rng(20260403)

    b, h, s, d = 2, 4, 8, 16
    scale_init = numpy_helper.from_array(np.array(1.0 / np.sqrt(float(d)), dtype=np.float32), "sc")
    sdpa_graph = helper.make_graph(
        [
            helper.make_node("Transpose", ["k"], ["kt"], perm=[0, 1, 3, 2]),
            helper.make_node("MatMul", ["q", "kt"], ["qk"]),
            helper.make_node("Mul", ["qk", "sc"], ["qk_s"]),
            helper.make_node("Add", ["qk_s", "bias"], ["qk_b"]),
            helper.make_node("Softmax", ["qk_b"], ["probs"], axis=-1),
            helper.make_node("MatMul", ["probs", "v"], ["y"]),
        ],
        "sdpa_4d",
        [
            helper.make_tensor_value_info("q", TensorProto.FLOAT, [b, h, s, d]),
            helper.make_tensor_value_info("k", TensorProto.FLOAT, [b, h, s, d]),
            helper.make_tensor_value_info("v", TensorProto.FLOAT, [b, h, s, d]),
            helper.make_tensor_value_info("bias", TensorProto.FLOAT, [1, 1, s, s]),
        ],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [b, h, s, d])],
        initializer=[scale_init],
    )
    sdpa_model = helper.make_model(sdpa_graph, opset_imports=[helper.make_opsetid("", 17)])
    g_sdpa = Graph(ONNXImport(sdpa_model, strict=True, optimize=True), ["q", "k", "v", "bias"], ["y"])
    opt_classes = [op.__class__.__name__ for op in g_sdpa._optimized_exec_ops if op.__class__.__name__ != "Constant"]
    assert opt_classes == ["FlashAttention"]

    q_np = rng.standard_normal((b, h, s, d)).astype(np.float32) * 0.3
    k_np = rng.standard_normal((b, h, s, d)).astype(np.float32) * 0.3
    v_np = rng.standard_normal((b, h, s, d)).astype(np.float32) * 0.3
    b_np = rng.standard_normal((1, 1, s, s)).astype(np.float32) * 0.1
    ref_sdpa = ReferenceEvaluator(sdpa_model).run(None, {"q": q_np, "k": k_np, "v": v_np, "bias": b_np})[0]
    out_sdpa = g_sdpa.forward(
        Tensor(*q_np.shape, data=q_np),
        Tensor(*k_np.shape, data=k_np),
        Tensor(*v_np.shape, data=v_np),
        Tensor(*b_np.shape, data=b_np),
    )
    np.testing.assert_allclose(out_sdpa.data, ref_sdpa, rtol=1e-5, atol=1e-5)

    g_trt = partition_for_tensorrt(
        g_sdpa,
        sample_inputs=[
            Tensor(*q_np.shape, data=q_np),
            Tensor(*k_np.shape, data=k_np),
            Tensor(*v_np.shape, data=v_np),
            Tensor(*b_np.shape, data=b_np),
        ],
        min_subgraph_ops=1,
    )
    assert [op.__class__.__name__ for op in g_trt.ops.values()] == ["TensorRTSubgraphOp"]
    out_trt_fb = g_trt.forward(
        Tensor(*q_np.shape, data=q_np),
        Tensor(*k_np.shape, data=k_np),
        Tensor(*v_np.shape, data=v_np),
        Tensor(*b_np.shape, data=b_np),
    )
    np.testing.assert_allclose(out_trt_fb.data, ref_sdpa, rtol=1e-5, atol=1e-5)

    c_dim, l_len, k_sz, n_st = 8, 6, 4, 4
    conv_w = rng.standard_normal((c_dim, 1, k_sz)).astype(np.float32) * 0.2
    conv_b = rng.standard_normal((c_dim,)).astype(np.float32) * 0.05
    a_mat = -np.exp(rng.uniform(-1.0, 0.0, size=(c_dim, n_st))).astype(np.float32)
    mamba_graph = helper.make_graph(
        [
            helper.make_node("CausalConvWithState", ["u", "cw", "cb"], ["u_conv", "conv_st"], activation="none"),
            helper.make_node("Sigmoid", ["u_conv"], ["u_sig"]),
            helper.make_node("Mul", ["u_conv", "u_sig"], ["u_act"]),
            helper.make_node(
                "MambaSelectiveScan",
                ["u_act", "dt", "A", "B", "C"],
                ["ssm_raw", "ssm_st"],
                domain="mamba",
                delta_softplus=1,
            ),
            helper.make_node("Sigmoid", ["z"], ["z_sig"]),
            helper.make_node("Mul", ["z", "z_sig"], ["z_act"]),
            helper.make_node("Mul", ["ssm_raw", "z_act"], ["y"]),
        ],
        "mamba_fuse_test",
        [
            helper.make_tensor_value_info("u", TensorProto.FLOAT, [1, c_dim, l_len]),
            helper.make_tensor_value_info("dt", TensorProto.FLOAT, [1, c_dim, l_len]),
            helper.make_tensor_value_info("B", TensorProto.FLOAT, [1, n_st, l_len]),
            helper.make_tensor_value_info("C", TensorProto.FLOAT, [1, n_st, l_len]),
            helper.make_tensor_value_info("z", TensorProto.FLOAT, [1, c_dim, l_len]),
        ],
        [
            helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, c_dim, l_len]),
            helper.make_tensor_value_info("conv_st", TensorProto.FLOAT, [1, c_dim, k_sz - 1]),
            helper.make_tensor_value_info("ssm_st", TensorProto.FLOAT, [1, c_dim, n_st]),
        ],
        initializer=[
            numpy_helper.from_array(conv_w, "cw"),
            numpy_helper.from_array(conv_b, "cb"),
            numpy_helper.from_array(a_mat, "A"),
        ],
    )
    mamba_model = helper.make_model(
        mamba_graph,
        opset_imports=[helper.make_opsetid("", 27), helper.make_opsetid("mamba", 1)],
    )
    g_m_raw = Graph(
        ONNXImport(mamba_model, strict=True, optimize=False),
        ["u", "dt", "B", "C", "z"],
        ["y", "conv_st", "ssm_st"],
        optimize_ir=False,
    )
    g_m_opt = Graph(
        ONNXImport(mamba_model, strict=True, optimize=True),
        ["u", "dt", "B", "C", "z"],
        ["y", "conv_st", "ssm_st"],
        optimize_ir=True,
    )
    non_const = [op for op in g_m_opt._optimized_exec_ops if op.__class__.__name__ != "Constant"]
    assert [op.__class__.__name__ for op in non_const] == ["CausalConvWithState", "MambaSelectiveScan"]
    assert non_const[0].activation_code == 1
    assert non_const[1].inputs[6] == "z"

    u_t = Tensor(1, c_dim, l_len, data=rng.standard_normal((1, c_dim, l_len)).astype(np.float32))
    dt_t = Tensor(1, c_dim, l_len, data=rng.standard_normal((1, c_dim, l_len)).astype(np.float32) * 0.2)
    b_t = Tensor(1, n_st, l_len, data=rng.standard_normal((1, n_st, l_len)).astype(np.float32) * 0.2)
    c_t = Tensor(1, n_st, l_len, data=rng.standard_normal((1, n_st, l_len)).astype(np.float32) * 0.2)
    z_t = Tensor(1, c_dim, l_len, data=rng.standard_normal((1, c_dim, l_len)).astype(np.float32))

    raw_outs = g_m_raw.forward(u_t, dt_t, b_t, c_t, z_t)
    opt_outs = g_m_opt.forward(u_t, dt_t, b_t, c_t, z_t)
    for ro, oo in zip(raw_outs, opt_outs):
        np.testing.assert_allclose(oo.data, ro.data, rtol=1e-5, atol=1e-5)

    cos_ms = rng.standard_normal((8, 4)).astype(np.float32)
    sin_ms = rng.standard_normal((8, 4)).astype(np.float32)
    rms_w = rng.uniform(0.8, 1.2, size=(16,)).astype(np.float32)
    ms_graph = helper.make_graph(
        [
            helper.make_node(
                "RotaryEmbedding",
                ["q", "pos", "cos", "sin"],
                ["q_rot"],
                domain="com.microsoft",
                num_heads=2,
            ),
            helper.make_node(
                "GroupQueryAttention",
                ["q_rot", "k", "v"],
                ["attn_out"],
                domain="com.microsoft",
                num_heads=2,
                kv_num_heads=1,
                is_causal=1,
            ),
            helper.make_node(
                "SkipSimplifiedLayerNormalization",
                ["q", "attn_out", "rms_w"],
                ["norm_y"],
                domain="com.microsoft",
                epsilon=1e-5,
            ),
        ],
        "ms_contrib_block",
        [
            helper.make_tensor_value_info("q", TensorProto.FLOAT, [1, 4, 16]),
            helper.make_tensor_value_info("k", TensorProto.FLOAT, [1, 4, 8]),
            helper.make_tensor_value_info("v", TensorProto.FLOAT, [1, 4, 8]),
            helper.make_tensor_value_info("pos", TensorProto.INT64, [1, 4]),
        ],
        [helper.make_tensor_value_info("norm_y", TensorProto.FLOAT, [1, 4, 16])],
        initializer=[
            numpy_helper.from_array(cos_ms, "cos"),
            numpy_helper.from_array(sin_ms, "sin"),
            numpy_helper.from_array(rms_w, "rms_w"),
        ],
    )
    ms_model = helper.make_model(
        ms_graph,
        opset_imports=[helper.make_opsetid("", 23), helper.make_opsetid("com.microsoft", 1)],
    )
    g_ms = Graph(ONNXImport(ms_model, strict=True, optimize=True), ["q", "k", "v", "pos"], ["norm_y"])
    out_ms = g_ms.forward(
        Tensor(1, 4, 16, data=rng.standard_normal((1, 4, 16)).astype(np.float32)),
        Tensor(1, 4, 8, data=rng.standard_normal((1, 4, 8)).astype(np.float32)),
        Tensor(1, 4, 8, data=rng.standard_normal((1, 4, 8)).astype(np.float32)),
        Tensor(1, 4, dtype="int64", data=np.array([[1, 2, 3, 4]], dtype=np.int64)),
    )
    assert out_ms.size == (1, 4, 16)
    assert g_ms.arena_memory_stats()["c_vm_active"] is True


def _build_modern_transformer_and_mamba_models(rng):
    b, s, d, qh, kvh, hd, ff = 1, 6, 32, 4, 2, 8, 64
    wq = rng.standard_normal((d, qh * hd)).astype(np.float32) * 0.1
    wk = rng.standard_normal((d, kvh * hd)).astype(np.float32) * 0.1
    wv = rng.standard_normal((d, kvh * hd)).astype(np.float32) * 0.1
    wo = rng.standard_normal((qh * hd, d)).astype(np.float32) * 0.1
    cos_c = rng.standard_normal((32, hd // 2)).astype(np.float32)
    sin_c = rng.standard_normal((32, hd // 2)).astype(np.float32)
    rms1 = rng.uniform(0.8, 1.2, size=(d,)).astype(np.float32)
    wg = rng.standard_normal((d, ff)).astype(np.float32) * 0.1
    wu = rng.standard_normal((d, ff)).astype(np.float32) * 0.1
    wd = rng.standard_normal((ff, d)).astype(np.float32) * 0.1
    rms2 = rng.uniform(0.8, 1.2, size=(d,)).astype(np.float32)

    tf_graph = helper.make_graph(
        [
            helper.make_node("MatMul", ["x", "wq"], ["q0"]),
            helper.make_node("MatMul", ["x", "wk"], ["k0"]),
            helper.make_node("MatMul", ["x", "wv"], ["v0"]),
            helper.make_node("RotaryEmbedding", ["q0", "cos", "sin", "pos"], ["q"], num_heads=qh),
            helper.make_node("RotaryEmbedding", ["k0", "cos", "sin", "pos"], ["k"], num_heads=kvh),
            helper.make_node(
                "FlashAttention",
                ["q", "k", "v0"],
                ["attn_y", "present_k", "present_v"],
                domain="orin.arch",
                q_num_heads=qh,
                kv_num_heads=kvh,
                is_causal=1,
            ),
            helper.make_node("MatMul", ["attn_y", "wo"], ["attn_proj"]),
            helper.make_node("Add", ["x", "attn_proj"], ["res1"]),
            helper.make_node("RMSNormalization", ["res1", "rms1"], ["norm1"], axis=-1, epsilon=1e-5),
            helper.make_node("MatMul", ["norm1", "wg"], ["gate"]),
            helper.make_node("MatMul", ["norm1", "wu"], ["up"]),
            helper.make_node("Swish", ["gate"], ["gate_act"]),
            helper.make_node("Mul", ["gate_act", "up"], ["mlp_h"]),
            helper.make_node("MatMul", ["mlp_h", "wd"], ["mlp_y"]),
            helper.make_node("Add", ["res1", "mlp_y"], ["res2"]),
            helper.make_node("RMSNormalization", ["res2", "rms2"], ["y"], axis=-1, epsilon=1e-5),
        ],
        "modern_transformer_otplan",
        [
            helper.make_tensor_value_info("x", TensorProto.FLOAT, [b, s, d]),
            helper.make_tensor_value_info("pos", TensorProto.INT64, [b, s]),
        ],
        [
            helper.make_tensor_value_info("y", TensorProto.FLOAT, [b, s, d]),
            helper.make_tensor_value_info("present_k", TensorProto.FLOAT, [b, kvh, s, hd]),
            helper.make_tensor_value_info("present_v", TensorProto.FLOAT, [b, kvh, s, hd]),
        ],
        initializer=[
            numpy_helper.from_array(wq, "wq"),
            numpy_helper.from_array(wk, "wk"),
            numpy_helper.from_array(wv, "wv"),
            numpy_helper.from_array(wo, "wo"),
            numpy_helper.from_array(cos_c, "cos"),
            numpy_helper.from_array(sin_c, "sin"),
            numpy_helper.from_array(rms1, "rms1"),
            numpy_helper.from_array(wg, "wg"),
            numpy_helper.from_array(wu, "wu"),
            numpy_helper.from_array(wd, "wd"),
            numpy_helper.from_array(rms2, "rms2"),
        ],
    )
    tf_model = helper.make_model(
        tf_graph,
        opset_imports=[helper.make_opsetid("", 24), helper.make_opsetid("orin.arch", 1)],
    )

    md, ml, mk, mn = 16, 4, 4, 8
    w_in_u = rng.standard_normal((md, md)).astype(np.float32) * 0.1
    w_in_z = rng.standard_normal((md, md)).astype(np.float32) * 0.1
    w_dt = rng.standard_normal((md, md)).astype(np.float32) * 0.1
    w_b = rng.standard_normal((md, mn)).astype(np.float32) * 0.1
    w_c = rng.standard_normal((md, mn)).astype(np.float32) * 0.1
    cw = rng.standard_normal((md, 1, mk)).astype(np.float32) * 0.2
    cb = rng.standard_normal((md,)).astype(np.float32) * 0.05
    a_m = -np.exp(rng.uniform(-1.2, 0.0, size=(md, mn))).astype(np.float32)
    d_m = rng.standard_normal((md,)).astype(np.float32) * 0.1
    dtb = rng.uniform(-0.8, 0.3, size=(md,)).astype(np.float32)
    w_out = rng.standard_normal((md, md)).astype(np.float32) * 0.1
    m_rms = rng.uniform(0.8, 1.2, size=(md,)).astype(np.float32)

    mamba_block_graph = helper.make_graph(
        [
            helper.make_node("MatMul", ["mx", "w_in_u"], ["u_bl"]),
            helper.make_node("MatMul", ["mx", "w_in_z"], ["z_bl"]),
            helper.make_node("MatMul", ["mx", "w_dt"], ["dt_bl"]),
            helper.make_node("MatMul", ["mx", "w_b"], ["b_bl"]),
            helper.make_node("MatMul", ["mx", "w_c"], ["c_bl"]),
            helper.make_node("Transpose", ["u_bl"], ["u_bdl"], perm=[0, 2, 1]),
            helper.make_node("Transpose", ["z_bl"], ["z_bdl"], perm=[0, 2, 1]),
            helper.make_node("Transpose", ["dt_bl"], ["dt_bdl"], perm=[0, 2, 1]),
            helper.make_node("Transpose", ["b_bl"], ["b_bnl"], perm=[0, 2, 1]),
            helper.make_node("Transpose", ["c_bl"], ["c_bnl"], perm=[0, 2, 1]),
            helper.make_node(
                "CausalConvWithState",
                ["u_bdl", "cw", "cb", "conv_past"],
                ["u_conv", "conv_present"],
                activation="none",
            ),
            helper.make_node("Swish", ["u_conv"], ["u_silu"]),
            helper.make_node(
                "MambaSelectiveScan",
                ["u_silu", "dt_bdl", "A", "b_bnl", "c_bnl", "D", "", "dtb", "ssm_past"],
                ["ssm_raw", "ssm_present"],
                domain="orin.arch",
                delta_softplus=1,
            ),
            helper.make_node("Swish", ["z_bdl"], ["z_silu"]),
            helper.make_node("Mul", ["ssm_raw", "z_silu"], ["ssm_gated"]),
            helper.make_node("Transpose", ["ssm_gated"], ["ssm_bld"], perm=[0, 2, 1]),
            helper.make_node("MatMul", ["ssm_bld", "w_out"], ["proj_y"]),
            helper.make_node("Add", ["mx", "proj_y"], ["m_res"]),
            helper.make_node("RMSNormalization", ["m_res", "m_rms"], ["my"], axis=-1, epsilon=1e-5),
        ],
        "modern_mamba_otplan",
        [
            helper.make_tensor_value_info("mx", TensorProto.FLOAT, [1, ml, md]),
            helper.make_tensor_value_info("conv_past", TensorProto.FLOAT, [1, md, mk - 1]),
            helper.make_tensor_value_info("ssm_past", TensorProto.FLOAT, [1, md, mn]),
        ],
        [
            helper.make_tensor_value_info("my", TensorProto.FLOAT, [1, ml, md]),
            helper.make_tensor_value_info("conv_present", TensorProto.FLOAT, [1, md, mk - 1]),
            helper.make_tensor_value_info("ssm_present", TensorProto.FLOAT, [1, md, mn]),
        ],
        initializer=[
            numpy_helper.from_array(w_in_u, "w_in_u"),
            numpy_helper.from_array(w_in_z, "w_in_z"),
            numpy_helper.from_array(w_dt, "w_dt"),
            numpy_helper.from_array(w_b, "w_b"),
            numpy_helper.from_array(w_c, "w_c"),
            numpy_helper.from_array(cw, "cw"),
            numpy_helper.from_array(cb, "cb"),
            numpy_helper.from_array(a_m, "A"),
            numpy_helper.from_array(d_m, "D"),
            numpy_helper.from_array(dtb, "dtb"),
            numpy_helper.from_array(w_out, "w_out"),
            numpy_helper.from_array(m_rms, "m_rms"),
        ],
    )
    mamba_model = helper.make_model(
        mamba_block_graph,
        opset_imports=[helper.make_opsetid("", 27), helper.make_opsetid("orin.arch", 1)],
    )
    return tf_model, mamba_model


def test_python_free_otplan_serialization_c_cli_and_cpp17_sdk(tmp_path, monkeypatch):
    cuda_so = _ensure_cuda_sim_lib(tmp_path, monkeypatch)
    rng = np.random.default_rng(20260404)
    tf_model, mamba_model = _build_modern_transformer_and_mamba_models(rng)

    g_tf = Graph(
        ONNXImport(tf_model, strict=True, optimize=True),
        ["x", "pos"],
        ["y", "present_k", "present_v"],
        optimize_ir=True,
    )
    x_np = rng.standard_normal((1, 6, 32)).astype(np.float32) * 0.3
    pos_np = np.array([[0, 1, 2, 3, 4, 5]], dtype=np.int64)
    tx = Tensor(*x_np.shape, dtype="float32", data=x_np)
    tpos = Tensor(*pos_np.shape, dtype="int64", data=pos_np)
    py_tf_y, py_tf_pk, py_tf_pv = g_tf.forward(tx, tpos)

    tf_plan_path = tmp_path / "modern_transformer.otplan"
    tf_meta = g_tf.export_otplan(tf_plan_path, tx, tpos)
    assert tf_meta["file_bytes"] > 128
    assert tf_meta["num_steps"] > 0

    g_mb = Graph(
        ONNXImport(mamba_model, strict=True, optimize=True),
        ["mx", "conv_past", "ssm_past"],
        ["my", "conv_present", "ssm_present"],
        optimize_ir=True,
    )
    mx_np = rng.standard_normal((1, 4, 16)).astype(np.float32) * 0.3
    cp_np = rng.standard_normal((1, 16, 3)).astype(np.float32) * 0.1
    sp_np = rng.standard_normal((1, 16, 8)).astype(np.float32) * 0.1
    tmx = Tensor(*mx_np.shape, dtype="float32", data=mx_np)
    tcp = Tensor(*cp_np.shape, dtype="float32", data=cp_np)
    tsp = Tensor(*sp_np.shape, dtype="float32", data=sp_np)
    py_my, py_cp, py_sp = g_mb.forward(tmx, tcp, tsp)

    mb_plan_path = tmp_path / "modern_mamba.otplan"
    mb_meta = g_mb.export_otplan(mb_plan_path, tmx, tcp, tsp)
    assert mb_meta["file_bytes"] > 128

    sess_cpu = OTPlanSession(tf_plan_path, device="cpu")
    s_y, s_pk, s_pv = sess_cpu.run(x_np, pos_np)
    np.testing.assert_allclose(s_y.data, py_tf_y.data, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(s_pk.data, py_tf_pk.data, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(s_pv.data, py_tf_pv.data, rtol=1e-6, atol=1e-6)
    sess_cpu.close()

    cuda_reset_pool()
    sess_cuda = OTPlanSession(mb_plan_path.read_bytes(), device="cuda")
    cuda_reset_stats()
    cu_my, cu_cp, cu_sp = sess_cuda.run(mx_np, cp_np, sp_np)
    cu_stats = cuda_runtime_stats()
    assert cu_stats["h2d_transfers"] == 3
    assert cu_stats["d2h_transfers"] == 3
    np.testing.assert_allclose(cu_my.data, py_my.data, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(cu_cp.data, py_cp.data, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(cu_sp.data, py_sp.data, rtol=1e-5, atol=1e-5)
    sess_cuda.close()

    env = _clean_compiler_env()
    runner_bin = tmp_path / "otplan_runner"
    subprocess.run(
        [
            "bash",
            str(REPO_ROOT / "tools" / "commands" / "build_standalone_runner.sh"),
            "--output",
            str(runner_bin),
        ],
        check=True,
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
    )
    if shutil.which("ldd"):
        ldd_out = subprocess.run(["ldd", str(runner_bin)], check=True, env=env, capture_output=True, text=True).stdout
        assert "python" not in ldd_out.lower()

    x_bin = tmp_path / "in_x.bin"
    pos_bin = tmp_path / "in_pos.bin"
    y_bin = tmp_path / "out_y.bin"
    pk_bin = tmp_path / "out_pk.bin"
    pv_bin = tmp_path / "out_pv.bin"
    x_bin.write_bytes(x_np.tobytes())
    pos_bin.write_bytes(pos_np.tobytes())

    cpu_lib_path = REPO_ROOT / "tensor_ops.so"
    insp_res = subprocess.run(
        [
            str(runner_bin),
            "--model",
            str(tf_plan_path),
            "--backend",
            str(cpu_lib_path),
            "--inspect",
        ],
        check=True,
        env=env,
        capture_output=True,
        text=True,
    )
    assert '"present_k"' in insp_res.stdout
    cli_res = subprocess.run(
        [
            str(runner_bin),
            "--model",
            str(tf_plan_path),
            "--backend",
            str(cpu_lib_path),
            "--input",
            str(x_bin),
            "--input",
            str(pos_bin),
            "--output",
            str(y_bin),
            "--output",
            str(pk_bin),
            "--output",
            str(pv_bin),
            "--bench",
            "3",
        ],
        check=True,
        env=env,
        capture_output=True,
        text=True,
    )
    assert '"avg_latency_us"' in cli_res.stdout
    np.testing.assert_allclose(
        np.frombuffer(y_bin.read_bytes(), dtype=np.float32).reshape(py_tf_y.size),
        py_tf_y.data,
        rtol=1e-6,
        atol=1e-6,
    )
    np.testing.assert_allclose(
        np.frombuffer(pk_bin.read_bytes(), dtype=np.float32).reshape(py_tf_pk.size),
        py_tf_pk.data,
        rtol=1e-6,
        atol=1e-6,
    )

    gxx = shutil.which("g++")
    if gxx:
        cpp_src = tmp_path / "verify_cpp_sdk.cpp"
        cpp_bin = tmp_path / "verify_cpp_sdk"
        cpp_src.write_text(
            """#include "otplan_cpp.hpp"
#include <cstdio>
#include <fstream>
#include <vector>

static std::vector<uint8_t> read_raw(const char* p) {
    std::ifstream ifs(p, std::ios::binary | std::ios::ate);
    size_t sz = static_cast<size_t>(ifs.tellg());
    ifs.seekg(0, std::ios::beg);
    std::vector<uint8_t> buf(sz);
    if (sz > 0) ifs.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(sz));
    return buf;
}

static void write_raw(const char* p, const void* ptr, size_t sz) {
    std::ofstream ofs(p, std::ios::binary);
    ofs.write(reinterpret_cast<const char*>(ptr), static_cast<std::streamsize>(sz));
}

int main(int argc, char** argv) {
    if (argc < 8) return 2;
    ot::Session sess(argv[1], argv[2]);
    if (sess.num_inputs() != 3 || sess.num_outputs() != 3) return 3;
    auto in0 = read_raw(argv[3]);
    auto in1 = read_raw(argv[4]);
    auto in2 = read_raw(argv[5]);
    std::vector<uint8_t> out0(sess.output_info(0).nbytes);
    std::vector<uint8_t> out1(sess.output_info(1).nbytes);
    std::vector<uint8_t> out2(sess.output_info(2).nbytes);
    sess.run({in0.data(), in1.data(), in2.data()}, {out0.data(), out1.data(), out2.data()});
    write_raw(argv[6], out0.data(), out0.size());
    write_raw(argv[7], out2.data(), out2.size());
    return 0;
}
""",
            encoding="utf-8",
        )
        subprocess.run(
            [
                gxx,
                "-std=c++20",
                "-O2",
                "-Wall",
                "-Wextra",
                "-Werror",
                f"-I{REPO_ROOT / 'c_runtime'}",
                str(cpp_src),
                "-o",
                str(cpp_bin),
                "-ldl",
            ],
            check=True,
            env=env,
            capture_output=True,
            text=True,
        )
        mx_b = tmp_path / "mx.bin"
        cp_b = tmp_path / "cp.bin"
        sp_b = tmp_path / "sp.bin"
        my_out_b = tmp_path / "my_cpp.bin"
        sp_out_b = tmp_path / "sp_cpp.bin"
        mx_b.write_bytes(mx_np.tobytes())
        cp_b.write_bytes(cp_np.tobytes())
        sp_b.write_bytes(sp_np.tobytes())

        for backend_so in (cpu_lib_path, cuda_so):
            subprocess.run(
                [
                    str(cpp_bin),
                    str(mb_plan_path),
                    str(backend_so),
                    str(mx_b),
                    str(cp_b),
                    str(sp_b),
                    str(my_out_b),
                    str(sp_out_b),
                ],
                check=True,
                env=env,
                capture_output=True,
                text=True,
            )
            np.testing.assert_allclose(
                np.frombuffer(my_out_b.read_bytes(), dtype=np.float32).reshape(py_my.size),
                py_my.data,
                rtol=1e-5,
                atol=1e-5,
            )
            np.testing.assert_allclose(
                np.frombuffer(sp_out_b.read_bytes(), dtype=np.float32).reshape(py_sp.size),
                py_sp.data,
                rtol=1e-5,
                atol=1e-5,
            )
