import json
import os
from pathlib import Path
import shutil
import subprocess
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
from onnx.reference import ReferenceEvaluator

import nn
from nn import (
    FlashAttention,
    FusedQKVRoPE,
    GeGLU,
    Graph,
    LLMGenerator,
    LogitsSampler,
    MatMulNBits,
    MoEGatedFFN,
    OTPlanSession,
    PagedAttention,
    PagedKVCacheManager,
    SamplingConfig,
    SpeculativeDecoder,
    StaticRingKVCache,
    Tensor,
    apply_lora_adapters_to_graph,
    build_rope_cos_sin_cache,
    compute_alibi_slopes,
    dequantize_weights_nbits,
    load_cuda_backend,
    pack_weights_nbits,
    profile_llm_graph,
    quantize_graph_weights_nbits,
    sample_logits,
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
    so_path = tmp_path / "tensor_ops_cuda_p5.so"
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


def test_matmul_nbits_w4_w8_quantizer_c_vm_cuda_and_otplan(tmp_path, monkeypatch):
    _ensure_cuda_sim_lib(tmp_path, monkeypatch)
    rng = np.random.default_rng(20260501)

    for bits, sym, k_dim in ((4, True, 70), (4, False, 96), (8, False, 64)):
        n_dim, bs = 48, 32
        w_orig = rng.standard_normal((k_dim, n_dim)).astype(np.float32) * 0.2
        bias = rng.standard_normal((n_dim,)).astype(np.float32) * 0.05
        bq, sc, zp = pack_weights_nbits(w_orig, block_size=bs, bits=bits, symmetric=sym)
        w_deq = dequantize_weights_nbits(bq, sc, zp, K=k_dim, N=n_dim, block_size=bs, bits=bits)
        a_np = rng.standard_normal((2, 5, k_dim)).astype(np.float32) * 0.4
        expected = a_np @ w_deq + bias

        for dev in ("cpu", "cuda"):
            ins = ["a", "bq", "sc", "zp" if zp is not None else "", "", "bias"]
            op = MatMulNBits(ins, ["y"], K=k_dim, N=n_dim, block_size=bs, bits=bits, dtype="float32")
            g_ins = ["a", "bq", "sc"] + (["zp"] if zp is not None else []) + ["bias"]
            g = Graph([op], g_ins, ["y"], device=dev)
            call_args = [
                Tensor(*a_np.shape, data=a_np),
                Tensor(*bq.shape, dtype="uint8", data=bq),
                Tensor(*sc.shape, dtype="float32", data=sc),
            ]
            if zp is not None:
                call_args.append(Tensor(*zp.shape, dtype="uint8", data=zp))
            call_args.append(Tensor(*bias.shape, dtype="float32", data=bias))

            out = g.forward(*call_args)
            assert g.arena_memory_stats()["c_vm_active"] is True
            np.testing.assert_allclose(out.data, expected, rtol=1e-5, atol=1e-5)

    d, ff = 64, 192
    w1 = rng.standard_normal((d, ff)).astype(np.float32) * 0.1
    w2 = rng.standard_normal((d, ff)).astype(np.float32) * 0.1
    w3 = rng.standard_normal((ff, d)).astype(np.float32) * 0.1
    mlp_graph = helper.make_graph(
        [
            helper.make_node("MatMul", ["x", "w1"], ["g"], name="gate_proj"),
            helper.make_node("MatMul", ["x", "w2"], ["u"], name="up_proj"),
            helper.make_node("Swish", ["g"], ["ga"]),
            helper.make_node("Mul", ["ga", "u"], ["h"]),
            helper.make_node("MatMul", ["h", "w3"], ["y"], name="down_proj"),
        ],
        "fp32_mlp",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 8, d])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 8, d])],
        initializer=[
            numpy_helper.from_array(w1, "w1"),
            numpy_helper.from_array(w2, "w2"),
            numpy_helper.from_array(w3, "w3"),
        ],
    )
    mlp_model = helper.make_model(mlp_graph, opset_imports=[helper.make_opsetid("", 24)])
    g_fp32 = Graph(ONNXImport(mlp_model, strict=True, optimize=False), ["x"], ["y"], optimize_ir=False)
    g_w4, q_rep = g_fp32.quantize_weights_nbits(bits=4, block_size=32, symmetric=True)
    assert q_rep["num_quantized_layers"] == 3
    assert q_rep["compression_ratio"] > 3.2
    assert q_rep["mean_sqnr_db"] > 18.0

    x_test = rng.standard_normal((1, 8, d)).astype(np.float32) * 0.3
    tx = Tensor(*x_test.shape, data=x_test)
    y_fp32 = g_fp32.forward(tx).data
    y_w4 = g_w4.forward(tx).data
    assert g_w4.arena_memory_stats()["c_vm_active"] is True
    cos_sim = float(np.sum(y_fp32 * y_w4) / (np.linalg.norm(y_fp32) * np.linalg.norm(y_w4)))
    assert cos_sim > 0.98
    g_w8, q_rep8 = g_fp32.quantize_weights_nbits(bits=8, block_size=32, symmetric=False)
    y_w8 = g_w8.forward(tx).data
    cos_sim8 = float(np.sum(y_fp32 * y_w8) / (np.linalg.norm(y_fp32) * np.linalg.norm(y_w8)))
    assert cos_sim8 > 0.999
    assert q_rep8["compression_ratio"] > 1.85

    otplan_w4 = tmp_path / "mlp_w4.otplan"
    g_w4.export_otplan(otplan_w4, tx)
    for dev in ("cpu", "cuda"):
        sess = OTPlanSession(otplan_w4, device=dev)
        sy = sess.run(x_test)
        np.testing.assert_allclose(sy.data, y_w4, rtol=1e-5, atol=1e-5)
        sess.close()


def test_paged_attention_cow_prefix_manager_alibi_and_ring_sink_cache(tmp_path, monkeypatch):
    _ensure_cuda_sim_lib(tmp_path, monkeypatch)
    rng = np.random.default_rng(20260502)

    qh, kvh, hd, blk_sz = 8, 2, 16, 4
    mgr = PagedKVCacheManager(
        num_layers=1,
        num_blocks=24,
        kv_num_heads=kvh,
        block_size=blk_sz,
        head_dim=hd,
    )
    sys_seq = mgr.allocate_sequence()
    k_sys = rng.standard_normal((1, 6, kvh * hd)).astype(np.float32) * 0.25
    v_sys = rng.standard_normal((1, 6, kvh * hd)).astype(np.float32) * 0.25
    mgr.append_kv(sys_seq, 0, k_sys, v_sys)
    free_after_sys = mgr.num_free_blocks

    child_a = mgr.fork_sequence(sys_seq)
    child_b = mgr.fork_sequence(sys_seq)
    assert mgr.num_free_blocks == free_after_sys

    k_a = rng.standard_normal((1, 3, kvh * hd)).astype(np.float32) * 0.25
    v_a = rng.standard_normal((1, 3, kvh * hd)).astype(np.float32) * 0.25
    mgr.append_kv(child_a, 0, k_a, v_a)

    k_b = rng.standard_normal((1, 5, kvh * hd)).astype(np.float32) * 0.25
    v_b = rng.standard_normal((1, 5, kvh * hd)).astype(np.float32) * 0.25
    mgr.append_kv(child_b, 0, k_b, v_b)
    assert mgr.sequence_length(sys_seq) == 6
    assert mgr.sequence_length(child_a) == 9
    assert mgr.sequence_length(child_b) == 11

    alibi = compute_alibi_slopes(qh)
    q_batch = rng.standard_normal((2, 2, qh * hd)).astype(np.float32) * 0.25
    kc_t, vc_t, bt_t, cl_t = mgr.get_paged_tensors(0, [child_a, child_b])

    for dev in ("cpu", "cuda"):
        pa_op = PagedAttention(
            ["q", "kc", "vc", "bt", "cl", "al"],
            ["y"],
            q_num_heads=qh,
            kv_num_heads=kvh,
            is_causal=1,
            softcap=20.0,
        )
        g_pa = Graph([pa_op], ["q", "kc", "vc", "bt", "cl", "al"], ["y"], device=dev)
        out_pa = g_pa.forward(
            Tensor(*q_batch.shape, data=q_batch),
            kc_t,
            vc_t,
            bt_t,
            cl_t,
            alibi,
        )
        assert g_pa.arena_memory_stats()["c_vm_active"] is True

        for idx, (k_ext, v_ext, clen) in enumerate([(k_a, v_a, 9), (k_b, v_b, 11)]):
            k_cat = np.concatenate([k_sys, k_ext], axis=1)
            v_cat = np.concatenate([v_sys, v_ext], axis=1)
            q_pos = (np.array([clen - 2, clen - 1])[:, None])
            k_pos = np.arange(clen)[None, :]
            bias = alibi.data[:, None, None] * (k_pos - q_pos)[None, :, :]
            bias = np.where(k_pos[None, :, :] > q_pos[None, :, :], -np.inf, bias)[None, :, :, :].astype(np.float32)
            fa_ref = FlashAttention(
                ["q", "k", "v", "b"],
                ["y"],
                q_num_heads=qh,
                kv_num_heads=kvh,
                is_causal=0,
                softcap=20.0,
            ).forward(
                Tensor(1, 2, qh * hd, data=q_batch[idx:idx + 1]),
                Tensor(*k_cat.shape, data=k_cat),
                Tensor(*v_cat.shape, data=v_cat),
                Tensor(*bias.shape, data=bias),
            )["tensor"].data
            np.testing.assert_allclose(out_pa.data[idx:idx + 1], fa_ref, rtol=1e-4, atol=1e-4)

    mgr.truncate_sequence(child_b, 7)
    assert mgr.sequence_length(child_b) == 7
    mgr.free_sequence(child_a)
    mgr.free_sequence(child_b)
    mgr.free_sequence(sys_seq)
    assert mgr.num_free_blocks == 24

    ring = StaticRingKVCache(kv_num_heads=2, head_dim=8, sink_tokens=3, window_tokens=5)
    full_stream_k = rng.standard_normal((1, 2, 20, 8)).astype(np.float32)
    full_stream_v = rng.standard_normal((1, 2, 20, 8)).astype(np.float32)
    pk, pv = ring.update(
        Tensor(1, 2, 6, 8, data=full_stream_k[:, :, :6, :]),
        Tensor(1, 2, 6, 8, data=full_stream_v[:, :, :6, :]),
    )
    for step in range(6, 20):
        nk = np.concatenate([pk.data, full_stream_k[:, :, step:step + 1, :]], axis=2)
        nv = np.concatenate([pv.data, full_stream_v[:, :, step:step + 1, :]], axis=2)
        pk, pv = ring.update(Tensor(*nk.shape, data=nk), Tensor(*nv.shape, data=nv))
    assert ring.current_length == 8
    np.testing.assert_array_equal(pk.data[:, :, :3, :], full_stream_k[:, :, :3, :])
    np.testing.assert_array_equal(pk.data[:, :, 3:, :], full_stream_k[:, :, -5:, :])


def test_moe_gated_ffn_geglu_and_fused_qkv_rope_optimizer_fusions(tmp_path, monkeypatch):
    _ensure_cuda_sim_lib(tmp_path, monkeypatch)
    rng = np.random.default_rng(20260503)

    b, s, d, e_cnt, inter = 2, 4, 24, 6, 32
    h_np = rng.standard_normal((b, s, d)).astype(np.float32) * 0.3
    r_np = rng.standard_normal((b, s, e_cnt)).astype(np.float32)
    gu_np = rng.standard_normal((e_cnt, d, 2 * inter)).astype(np.float32) * 0.1
    dn_np = rng.standard_normal((e_cnt, inter, d)).astype(np.float32) * 0.1
    sgu_np = rng.standard_normal((d, 2 * 16)).astype(np.float32) * 0.1
    sdn_np = rng.standard_normal((16, d)).astype(np.float32) * 0.1

    for mode in ("softmax", "sigmoid"):
        py_op = MoEGatedFFN(["h", "r", "gu", "dn", "sgu", "sdn"], ["y"], top_k=2, renorm=1, scoring_mode=mode, routed_scale=1.2)
        py_op._has_c_backend = False
        ref_moe = py_op.forward(
            Tensor(*h_np.shape, data=h_np),
            Tensor(*r_np.shape, data=r_np),
            Tensor(*gu_np.shape, data=gu_np),
            Tensor(*dn_np.shape, data=dn_np),
            Tensor(*sgu_np.shape, data=sgu_np),
            Tensor(*sdn_np.shape, data=sdn_np),
        )["tensor"].data

        for dev in ("cpu", "cuda"):
            g_moe = Graph(
                [MoEGatedFFN(["h", "r", "gu", "dn", "sgu", "sdn"], ["y"], top_k=2, renorm=1, scoring_mode=mode, routed_scale=1.2)],
                ["h", "r", "gu", "dn", "sgu", "sdn"],
                ["y"],
                device=dev,
            )
            out_moe = g_moe.forward(
                Tensor(*h_np.shape, data=h_np),
                Tensor(*r_np.shape, data=r_np),
                Tensor(*gu_np.shape, data=gu_np),
                Tensor(*dn_np.shape, data=dn_np),
                Tensor(*sgu_np.shape, data=sgu_np),
                Tensor(*sdn_np.shape, data=sdn_np),
            )
            assert g_moe.arena_memory_stats()["c_vm_active"] is True
            np.testing.assert_allclose(out_moe.data, ref_moe, rtol=1e-4, atol=1e-4)

    qh, kvh, hd = 4, 2, 8
    wq = rng.standard_normal((d, qh * hd)).astype(np.float32) * 0.1
    wk = rng.standard_normal((d, kvh * hd)).astype(np.float32) * 0.1
    wv = rng.standard_normal((d, kvh * hd)).astype(np.float32) * 0.1
    wo = rng.standard_normal((qh * hd, d)).astype(np.float32) * 0.1
    wg = rng.standard_normal((d, 48)).astype(np.float32) * 0.1
    wu = rng.standard_normal((d, 48)).astype(np.float32) * 0.1
    wd = rng.standard_normal((48, d)).astype(np.float32) * 0.1
    cos_t, sin_t = build_rope_cos_sin_cache(32, hd)

    fuse_graph = helper.make_graph(
        [
            helper.make_node("MatMul", ["x", "wq"], ["q0"]),
            helper.make_node("MatMul", ["x", "wk"], ["k0"]),
            helper.make_node("MatMul", ["x", "wv"], ["v0"]),
            helper.make_node("RotaryEmbedding", ["q0", "cos", "sin", "pos"], ["q"], num_heads=qh),
            helper.make_node("RotaryEmbedding", ["k0", "cos", "sin", "pos"], ["k"], num_heads=kvh),
            helper.make_node("Attention", ["q", "k", "v0"], ["attn"], q_num_heads=qh, kv_num_heads=kvh, is_causal=1),
            helper.make_node("MatMul", ["attn", "wo"], ["proj"]),
            helper.make_node("MatMul", ["proj", "wg"], ["gg"]),
            helper.make_node("MatMul", ["proj", "wu"], ["gu"]),
            helper.make_node("Gelu", ["gg"], ["gg_act"], approximate="tanh"),
            helper.make_node("Mul", ["gg_act", "gu"], ["geglu_h"]),
            helper.make_node("MatMul", ["geglu_h", "wd"], ["y"]),
        ],
        "qkv_rope_geglu_fusion",
        [
            helper.make_tensor_value_info("x", TensorProto.FLOAT, [b, s, d]),
            helper.make_tensor_value_info("pos", TensorProto.INT64, [b, s]),
        ],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [b, s, d])],
        initializer=[
            numpy_helper.from_array(wq, "wq"),
            numpy_helper.from_array(wk, "wk"),
            numpy_helper.from_array(wv, "wv"),
            numpy_helper.from_array(wo, "wo"),
            numpy_helper.from_array(wg, "wg"),
            numpy_helper.from_array(wu, "wu"),
            numpy_helper.from_array(wd, "wd"),
            numpy_helper.from_array(cos_t.data, "cos"),
            numpy_helper.from_array(sin_t.data, "sin"),
        ],
    )
    fuse_model = helper.make_model(fuse_graph, opset_imports=[helper.make_opsetid("", 24)])
    g_opt = Graph(ONNXImport(fuse_model, strict=True, optimize=True), ["x", "pos"], ["y"], optimize_ir=True)
    opt_cls = [op.__class__.__name__ for op in g_opt._optimized_exec_ops if op.__class__.__name__ != "Constant"]
    assert "FusedQKVRoPE" in opt_cls
    assert "GeGLU" in opt_cls

    pos_np = np.array([[0, 1, 2, 3], [2, 3, 4, 5]], dtype=np.int64)
    ref_y = ReferenceEvaluator(fuse_model).run(None, {"x": h_np, "pos": pos_np})[0]
    for dev in ("cpu", "cuda"):
        g_opt.to(dev)
        out_y = g_opt.forward(Tensor(*h_np.shape, data=h_np), Tensor(*pos_np.shape, dtype="int64", data=pos_np))
        assert g_opt.arena_memory_stats()["c_vm_active"] is True
        np.testing.assert_allclose(out_y.data, ref_y, rtol=1e-4, atol=1e-4)


def test_rope_yarn_ntk_lora_dora_roofline_and_cli_toolkit(tmp_path):
    rng = np.random.default_rng(20260504)

    for mode in ("none", "linear", "ntk", "dynamic_ntk", "yarn"):
        c_t, s_t = build_rope_cos_sin_cache(4096, 32, scaling_type=mode, scaling_factor=4.0, original_max_position_embeddings=1024)
        assert c_t.size == (4096, 16)
        assert s_t.size == (4096, 16)
        assert np.all(np.isfinite(c_t.data))
        if mode == "yarn":
            expected_amp = 0.1 * np.log(4.0) + 1.0
            np.testing.assert_allclose(np.hypot(c_t.data[10], s_t.data[10]), expected_amp, rtol=1e-5, atol=1e-5)

    w_base = rng.standard_normal((32, 48)).astype(np.float32) * 0.1
    lora_a = rng.standard_normal((32, 4)).astype(np.float32) * 0.05
    lora_b = rng.standard_normal((4, 48)).astype(np.float32) * 0.05
    dora_mag = rng.uniform(0.8, 1.4, size=(48,)).astype(np.float32)

    base_graph = helper.make_graph(
        [helper.make_node("MatMul", ["x", "w"], ["y"])],
        "lora_test",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 32])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, 48])],
        initializer=[numpy_helper.from_array(w_base, "w")],
    )
    base_proto = helper.make_model(base_graph, opset_imports=[helper.make_opsetid("", 17)])
    g_base = Graph(ONNXImport(base_proto, strict=True), ["x"], ["y"])

    g_dora, l_rep = apply_lora_adapters_to_graph(
        g_base,
        {"w": {"lora_A": lora_a, "lora_B": lora_b, "rank": 4, "alpha": 8.0, "dora_magnitude": dora_mag}},
    )
    assert l_rep["num_merged_adapters"] == 1
    assert l_rep["adapters"][0]["is_dora"] is True

    x_in = rng.standard_normal((2, 32)).astype(np.float32)
    w_dir = w_base.astype(np.float64) + 2.0 * (lora_a.astype(np.float64) @ lora_b.astype(np.float64))
    w_dora_ref = (w_dir / np.linalg.norm(w_dir, axis=0, keepdims=True)) * dora_mag[None, :]
    np.testing.assert_allclose(
        g_dora.forward(Tensor(2, 32, data=x_in)).data,
        (x_in @ w_dora_ref).astype(np.float32),
        rtol=1e-5,
        atol=1e-5,
    )

    gu_c = nn.Operators.Constant([], ["gu"], value=rng.standard_normal((4, 32, 64)).astype(np.float32), dtype="float32")
    dn_c = nn.Operators.Constant([], ["dn"], value=rng.standard_normal((4, 32, 32)).astype(np.float32), dtype="float32")
    g_moe_prof = Graph(
        [gu_c, dn_c, MoEGatedFFN(["x", "r", "gu", "dn"], ["y"], top_k=1)],
        ["x", "r"],
        ["y"],
    )
    prof = g_moe_prof.profile_llm(seq_len=256, hardware="agx_orin_64gb")
    assert prof["moe_layers"] == 1
    assert prof["active_parameters_per_token"] * 4 == prof["total_parameters"]
    assert prof["decode_bound"] == "memory_bandwidth"

    onnx_file = tmp_path / "base_linear.onnx"
    onnx.save(base_proto, onnx_file)
    ot_out = tmp_path / "base_w4.otplan"
    env = _clean_compiler_env()
    cli_q = subprocess.run(
        [
            "python3",
            str(REPO_ROOT / "tools" / "cli.py"),
            "llm-toolkit",
            "quantize-otplan",
            "--model",
            str(onnx_file),
            "--output",
            str(ot_out),
            "--bits",
            "4",
            "--block-size",
            "16",
            "--input-spec",
            "x:float32:2,32",
        ],
        check=True,
        env=env,
        capture_output=True,
        text=True,
    )
    q_json = json.loads(cli_q.stdout)
    assert q_json["quantization"]["num_quantized_layers"] == 1
    assert ot_out.exists()


def test_c_native_logits_sampler_generator_speculative_decoding_and_cpp17_llm_sdk(tmp_path, monkeypatch):
    cuda_so = _ensure_cuda_sim_lib(tmp_path, monkeypatch)
    rng = np.random.default_rng(20260505)

    logits = np.array([[[2.5, 2.4, 0.5, -1.0, 3.0, 0.1]]], dtype=np.float32)
    hist = np.array([[4, 4, 4, 0]], dtype=np.int64)
    cfg_pen = SamplingConfig(temperature=0.0, repetition_penalty=2.0, frequency_penalty=0.5)
    for dev in ("cpu", "cuda"):
        tok = sample_logits(logits, cfg_pen, token_history=hist, device=dev)
        assert tok == 1

    s_op = LogitsSampler(["l", "h", "u"], ["id"], top_k=3, temperature=0.8, top_p=0.9, repetition_penalty=1.5)
    g_samp = Graph([s_op], ["l", "h", "u"], ["id"])
    t_l = Tensor(*logits.shape, data=logits)
    t_h = Tensor(*hist.shape, dtype="int64", data=hist)
    t_u = Tensor(1, dtype="float32", data=np.array([0.45], dtype=np.float32))
    sid = g_samp.forward(t_l, t_h, t_u)
    assert g_samp.arena_memory_stats()["c_vm_active"] is True
    samp_plan = tmp_path / "sampler.otplan"
    g_samp.export_otplan(samp_plan, t_l, t_h, t_u)
    sess_s = OTPlanSession(samp_plan, device="cpu")
    assert int(sess_s.run(logits, hist, np.array([0.45], dtype=np.float32)).data[0]) == int(sid.data[0])
    sess_s.close()

    vocab = 16
    trans_table = np.zeros((vocab, vocab), dtype=np.float32)
    for v in range(vocab):
        trans_table[v, (v * 3 + 1) % vocab] = 6.0
        trans_table[v, (v + 2) % vocab] = 2.0
    draft_table = trans_table.copy()
    draft_table[7] = np.roll(trans_table[7], 1)

    def target_step(tokens_2d, state):
        seq = [int(x) for x in tokens_2d[0]]
        cur_hist = list(state or [])
        outs = []
        for tok_id in seq:
            cur_hist.append(tok_id)
            bias = (len(cur_hist) % 3) * 0.05
            row = trans_table[tok_id].copy()
            row[(tok_id * 3 + 1) % vocab] += bias
            outs.append(row)
        arr = np.asarray([outs], dtype=np.float32)
        return Tensor(*arr.shape, data=arr), cur_hist

    def draft_step(tokens_2d, state):
        seq = [int(x) for x in tokens_2d[0]]
        cur_hist = list(state or [])
        outs = []
        for tok_id in seq:
            cur_hist.append(tok_id)
            row = draft_table[tok_id].copy()
            outs.append(row)
        arr = np.asarray([outs], dtype=np.float32)
        return Tensor(*arr.shape, data=arr), cur_hist

    def rollback_fn(t_st, d_st, t_len, d_len):
        return list(t_st[:t_len]), list(d_st[:d_len])

    gen_cfg = SamplingConfig(max_new_tokens=18, temperature=0.0, seed=123)
    base_res = LLMGenerator(target_step).generate([2, 5, 3], gen_cfg)
    spec_res = SpeculativeDecoder(target_step, draft_step, gamma=4, rollback_state_fn=rollback_fn).generate([2, 5, 3], gen_cfg)

    assert spec_res["generated_ids"] == base_res["generated_ids"]
    assert spec_res["tokens_per_target_forward"] >= 2.2
    assert spec_res["target_forwards"] < 10

    stoch_cfg = SamplingConfig(max_new_tokens=12, temperature=0.7, seed=99)
    stoch_res = SpeculativeDecoder(target_step, draft_step, gamma=3, rollback_state_fn=rollback_fn).generate([1, 4], stoch_cfg)
    assert len(stoch_res["generated_ids"]) == 12
    assert 0.0 <= stoch_res["acceptance_rate"] <= 1.0

    gxx = shutil.which("g++")
    if gxx:
        env = _clean_compiler_env()
        cpp_src = tmp_path / "test_llm_sdk.cpp"
        cpp_bin = tmp_path / "test_llm_sdk"
        cpp_src.write_text(
            """#include "otplan_llm.hpp"
#include <cassert>

int main(int argc, char** argv) {
    if (argc < 2) return 2;
    ot::LLMSampler sampler(argv[1]);
    float logits[5] = {0.2f, 4.5f, 1.0f, 5.0f, -1.0f};
    ot::SamplingParams p;
    p.temperature = 0.0f;
    p.repetition_penalty = 3.0f;
    int64_t id = sampler.sample_f32(logits, 5, {3, 3}, p, 0.0f);
    if (id != 1) return 3;

    ot::PagedKVPool pool(8, 2, 4, 4);
    int s0 = pool.allocate_sequence();
    float kv[8] = {1, 2, 3, 4, 5, 6, 7, 8};
    for (int i = 0; i < 4; ++i) pool.append_token_kv(s0, kv, kv);
    int f_before = pool.free_block_count();
    int s1 = pool.fork_sequence(s0);
    if (pool.free_block_count() != f_before) return 4;
    pool.append_token_kv(s1, kv, kv);
    if (pool.context_len(s0) != 4 || pool.context_len(s1) != 5) return 5;
    pool.free_sequence(s0);
    pool.free_sequence(s1);
    if (pool.free_block_count() != 8) return 6;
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
        for so_file in (REPO_ROOT / "tensor_ops.so", cuda_so):
            subprocess.run([str(cpp_bin), str(so_file)], check=True, env=env)
