import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tracemalloc
import numpy as np
import onnx
from onnx.reference import ReferenceEvaluator
import pytest

import nn
from nn import (
    BPETokenizer,
    FlashAttention,
    FlashAttentionKVQuant,
    GeGLU,
    Graph,
    MatMulNBits,
    MatMulTransB,
    OTPlanSession,
    QuantizedKVAttention,
    Tensor,
    TensorRTSubgraphOp,
    TiedEmbeddingGather,
    build_rope_cos_sin_cache,
    convert_hf_safetensors_to_otplan,
    convert_hf_tokenizer_json_to_otbpe,
    cuda_is_available,
    cuda_reset_stats,
    cuda_runtime_stats,
    cuda_set_uma_zero_copy,
    encode_bytes_to_gpt2_unicode,
    export_trt_hybrid_to_otplan,
    generate_trt_llm_plugins_source,
    pack_weights_nbits,
    parse_hf_rope_scaling,
    partition_for_tensorrt,
    save_safetensors_file,
    set_otplan_trt_shim_path,
    stream_hf_safetensors_to_otplan,
)
from nn.Operators import ADD, Constant, RMSNormalization, RotaryEmbedding, SwiGLU


REPO_ROOT = Path(__file__).resolve().parents[1]


def _clean_env() -> dict:
    env = dict(os.environ)
    for k in ("LD_PRELOAD", "ASAN_OPTIONS", "UBSAN_OPTIONS", "TENSOR_OPS_LIB"):
        env.pop(k, None)
    return env


def _sqnr_db(ref: np.ndarray, approx: np.ndarray) -> float:
    r = np.asarray(ref, dtype=np.float64)
    a = np.asarray(approx, dtype=np.float64)
    sig = float(np.sum(r * r))
    err = float(np.sum((r - a) ** 2))
    if err <= 1e-24:
        return 99.0
    return float(10.0 * np.log10(max(sig, 1e-24) / err))


@pytest.fixture(scope="module", autouse=True)
def _phase8_isolated_cuda_sim(tmp_path_factory):
    so_dir = tmp_path_factory.mktemp("p8_cuda_sim")
    so_path = so_dir / "tensor_ops_cuda_p8.so"
    script = REPO_ROOT / "tools/commands/build_cuda_runtime.sh"
    subprocess.run(
        ["bash", "--norc", str(script), "--simulate-host", "--force", "--output", str(so_path)],
        cwd=str(REPO_ROOT),
        env=_clean_env(),
        check=True,
        capture_output=True,
        text=True,
    )
    prev_env = os.environ.get("TENSOR_OPS_CUDA_LIB")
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


def _write_tied_hf_checkpoint(
    ckpt_dir: Path,
    *,
    hidden: int = 64,
    inter: int = 128,
    layers: int = 2,
    vocab: int = 512,
    tied: bool = True,
    rope_scaling: dict | None = None,
):
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261212)
    q_heads = 4
    kv_heads = 2
    head_dim = hidden // q_heads
    cfg = {
        "model_type": "qwen2",
        "hidden_size": hidden,
        "intermediate_size": inter,
        "num_hidden_layers": layers,
        "num_attention_heads": q_heads,
        "num_key_value_heads": kv_heads,
        "head_dim": head_dim,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "vocab_size": vocab,
        "hidden_act": "silu",
        "tie_word_embeddings": bool(tied),
    }
    if rope_scaling is not None:
        cfg["rope_scaling"] = rope_scaling
    (ckpt_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    emb_w = (rng.standard_normal((vocab, hidden)) * 0.12).astype(np.float32)
    tensors = {
        "model.embed_tokens.weight": emb_w.astype(np.float16),
        "model.norm.weight": (1.0 + 0.05 * rng.standard_normal((hidden,))).astype(np.float32),
    }
    if not tied:
        tensors["lm_head.weight"] = emb_w.copy().astype(np.float32)

    for l_idx in range(layers):
        lp = f"model.layers.{l_idx}."
        tensors[f"{lp}input_layernorm.weight"] = np.ones((hidden,), dtype=np.float32)
        tensors[f"{lp}self_attn.q_proj.weight"] = (rng.standard_normal((q_heads * head_dim, hidden)) * 0.12).astype(np.float32)
        tensors[f"{lp}self_attn.k_proj.weight"] = (rng.standard_normal((kv_heads * head_dim, hidden)) * 0.12).astype(np.float32)
        tensors[f"{lp}self_attn.v_proj.weight"] = (rng.standard_normal((kv_heads * head_dim, hidden)) * 0.12).astype(np.float32)
        tensors[f"{lp}self_attn.o_proj.weight"] = (rng.standard_normal((hidden, q_heads * head_dim)) * 0.12).astype(np.float32)
        tensors[f"{lp}post_attention_layernorm.weight"] = np.ones((hidden,), dtype=np.float32)
        tensors[f"{lp}mlp.gate_proj.weight"] = (rng.standard_normal((inter, hidden)) * 0.12).astype(np.float32)
        tensors[f"{lp}mlp.up_proj.weight"] = (rng.standard_normal((inter, hidden)) * 0.12).astype(np.float32)
        tensors[f"{lp}mlp.down_proj.weight"] = (rng.standard_normal((hidden, inter)) * 0.12).astype(np.float32)

    save_safetensors_file(ckpt_dir / "model.safetensors", tensors)
    return cfg


def test_tied_vocabulary_q8_fp16_q4_and_low_precision_kv_fp16_int8(tmp_path):
    untied_dir = tmp_path / "untied_ckpt"
    tied_dir = tmp_path / "tied_ckpt"
    _write_tied_hf_checkpoint(untied_dir, hidden=64, inter=128, layers=2, vocab=512, tied=False)
    _write_tied_hf_checkpoint(tied_dir, hidden=64, inter=128, layers=2, vocab=512, tied=True)

    p_untied_f32 = tmp_path / "untied_f32.otplan"
    p_tied_f16 = tmp_path / "tied_f16_kv16.otplan"
    p_tied_q8_kv16 = tmp_path / "tied_q8_kv16.otplan"
    p_tied_q8_kvi8 = tmp_path / "tied_q8_kvi8.otplan"
    p_tied_q4 = tmp_path / "tied_q4.otplan"

    r_ref = convert_hf_safetensors_to_otplan(
        untied_dir, p_untied_f32, bits=8, max_seq_len=32, stateful_kv=True, vocab_dtype="float32", kv_dtype="float32"
    )
    r_f16 = stream_hf_safetensors_to_otplan(
        tied_dir, p_tied_f16, bits=8, max_seq_len=32, stateful_kv=True, vocab_dtype="float16", kv_dtype="float16"
    )
    r_q8_kv16 = stream_hf_safetensors_to_otplan(
        tied_dir, p_tied_q8_kv16, bits=8, max_seq_len=32, stateful_kv=True, vocab_dtype="q8", kv_dtype="float16"
    )
    r_q8_kvi8 = stream_hf_safetensors_to_otplan(
        tied_dir, p_tied_q8_kvi8, bits=8, max_seq_len=32, stateful_kv=True, vocab_dtype="q8", kv_dtype="int8"
    )
    r_q4 = stream_hf_safetensors_to_otplan(
        tied_dir, p_tied_q4, bits=8, max_seq_len=32, stateful_kv=True, vocab_dtype="q4", kv_dtype="int8"
    )

    assert r_f16["tied_word_embeddings"] is True
    assert r_q8_kv16["tied_word_embeddings"] is True
    assert r_q4["otplan_file_bytes"] < r_q8_kv16["otplan_file_bytes"] < r_f16["otplan_file_bytes"] < r_ref["otplan_file_bytes"]
    saved_vocab_bytes = r_ref["otplan_file_bytes"] - r_q8_kv16["otplan_file_bytes"]
    assert saved_vocab_bytes > 200000

    seq = np.array([[4, 19, 108, 331, 77, 255, 12]], dtype=np.int64)
    devices = ["cpu", "cuda"] if cuda_is_available() else ["cpu"]

    for dev in devices:
        with (
            OTPlanSession(p_untied_f32, device=dev) as s_ref,
            OTPlanSession(p_tied_f16, device=dev) as s_f16,
            OTPlanSession(p_tied_q8_kv16, device=dev) as s_q8_16,
            OTPlanSession(p_tied_q8_kvi8, device=dev) as s_q8_i8,
        ):
            y_ref_pre = s_ref.run(seq[:, :4]).data
            y_f16_pre = s_f16.run(seq[:, :4]).data
            y_q8_16_pre = s_q8_16.run(seq[:, :4]).data
            y_q8_i8_pre = s_q8_i8.run(seq[:, :4]).data

            assert _sqnr_db(y_ref_pre, y_f16_pre) > 45.0
            assert _sqnr_db(y_ref_pre, y_q8_16_pre) > 35.0
            assert _sqnr_db(y_ref_pre, y_q8_i8_pre) > 32.0

            for step in range(4, 7):
                tok = seq[:, step : step + 1]
                yr = s_ref.run(tok).data
                yf = s_f16.run(tok).data
                yq16 = s_q8_16.run(tok).data
                yqi8 = s_q8_i8.run(tok).data
                assert s_q8_i8.state_seq_len == step + 1
                assert _sqnr_db(yr, yf) > 45.0
                assert _sqnr_db(yr, yq16) > 35.0
                assert _sqnr_db(yr, yqi8) > 30.0

            s_q8_i8.reset_state()
            assert s_q8_i8.state_seq_len == 0
            y_re = s_q8_i8.run(seq[:, :4]).data
            np.testing.assert_allclose(y_re, y_q8_i8_pre, rtol=1e-5, atol=1e-5)


def test_true_disk_streaming_otplan_exporter_low_peak_ram(tmp_path):
    ckpt_dir = tmp_path / "stream_6l"
    _write_tied_hf_checkpoint(ckpt_dir, hidden=128, inter=384, layers=6, vocab=1024, tied=True)
    out_plan = tmp_path / "streamed_6l.otplan"

    gc_mod = __import__("gc")
    gc_mod.collect()
    tracemalloc.start()
    rep = stream_hf_safetensors_to_otplan(
        ckpt_dir,
        out_plan,
        bits=4,
        block_size=32,
        max_seq_len=2048,
        stateful_kv=True,
        vocab_dtype="q8",
        kv_dtype="int8",
    )
    _, peak_py_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    hypothetical_dummy_kv_fp32 = 6 * 2 * 4 * 2048 * 32 * 4
    assert rep["streamed_to_disk"] is True
    assert rep["peak_layer_scratch_bytes"] <= 1024 * 128 * 4
    assert peak_py_bytes < hypothetical_dummy_kv_fp32
    with OTPlanSession(out_plan) as sess:
        out = sess.run(np.array([[1, 2, 3, 4]], dtype=np.int64)).data
        assert out.shape == (1, 4, 1024)
        assert sess.state_seq_len == 4


def test_rope_scaling_llama3_and_yarn_exact_reference_parity(tmp_path):
    max_seq = 128
    rot_dim = 64
    base = 500000.0
    factor = 8.0
    low_f = 1.0
    high_f = 4.0
    orig_ctx = 8192

    l3_cfg = {
        "rope_scaling": {
            "rope_type": "llama3",
            "factor": factor,
            "low_freq_factor": low_f,
            "high_freq_factor": high_f,
            "original_max_position_embeddings": orig_ctx,
        }
    }
    parsed_l3 = parse_hf_rope_scaling(l3_cfg)
    assert parsed_l3["scaling_type"] == "llama3"
    cos_t, sin_t = build_rope_cos_sin_cache(max_seq, rot_dim, base=base, rope_scaling=l3_cfg["rope_scaling"])

    dim_idx = np.arange(0, rot_dim, 2, dtype=np.float64)
    inv_base = 1.0 / (base ** (dim_idx / rot_dim))
    wavelen = 2.0 * math.pi / inv_base
    low_wl = orig_ctx / low_f
    high_wl = orig_ctx / high_f
    ref_inv = []
    for inv_v, wl in zip(inv_base, wavelen):
        if wl < high_wl:
            ref_inv.append(inv_v)
        elif wl > low_wl:
            ref_inv.append(inv_v / factor)
        else:
            sm = (orig_ctx / wl - low_f) / (high_f - low_f)
            ref_inv.append((1.0 - sm) * (inv_v / factor) + sm * inv_v)
    ref_freqs = np.outer(np.arange(max_seq, dtype=np.float64), np.asarray(ref_inv))
    np.testing.assert_allclose(cos_t.data, np.cos(ref_freqs).astype(np.float32), rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(sin_t.data, np.sin(ref_freqs).astype(np.float32), rtol=1e-6, atol=1e-6)

    yarn_rs = {
        "rope_type": "yarn",
        "factor": 4.0,
        "original_max_position_embeddings": 4096,
        "mscale": 1.0,
        "mscale_all_dim": 0.0,
    }
    cos_y, sin_y = build_rope_cos_sin_cache(64, 32, base=1000000.0, rope_scaling=yarn_rs)
    expected_mscale = 0.1 * math.log(4.0) + 1.0
    np.testing.assert_allclose(cos_y.data[0], np.full((16,), expected_mscale, dtype=np.float32), rtol=1e-6, atol=1e-6)

    ckpt_l3 = tmp_path / "l3_rope_ckpt"
    _write_tied_hf_checkpoint(ckpt_l3, hidden=32, inter=64, layers=1, vocab=64, tied=True, rope_scaling=l3_cfg["rope_scaling"])
    l3_plan = tmp_path / "l3_rope.otplan"
    rep = stream_hf_safetensors_to_otplan(ckpt_l3, l3_plan, bits=4, max_seq_len=32)
    assert rep["rope_scaling_type"] == "llama3"
    with OTPlanSession(l3_plan) as s:
        assert s.run(np.array([[1, 2, 3]], dtype=np.int64)).data.shape == (1, 3, 64)


def test_otbpe_c_pretokenizer_qwen2_llama3_gpt2_contractions_and_digits(tmp_path):
    vocab = {encode_bytes_to_gpt2_unicode(bytes([b])): b for b in range(256)}
    merges = []
    nid = 256

    def add_m(lb: bytes, rb: bytes) -> int:
        nonlocal nid
        ls, rs = encode_bytes_to_gpt2_unicode(lb), encode_bytes_to_gpt2_unicode(rb)
        vocab[ls + rs] = nid
        merges.append(f"{ls} {rs}")
        nid += 1
        return nid - 1

    id_12 = add_m(b"1", b"2")
    id_123 = add_m(b"12", b"3")
    id_1234 = add_m(b"123", b"4")
    add_m(b"'", b"t")
    id_apos_t = nid - 1
    add_m(b"'", b"l")
    id_apos_ll = add_m(b"'l", b"l")
    add_m(b"d", b"o")
    id_don = add_m(b"do", b"n")
    add_m(b"n", b"'t")
    id_sp2 = add_m(b" ", b" ")
    id_sp_d = add_m(b" ", b"d")
    id_sp_don = add_m(b" d", b"o")
    id_sp_don_full = add_m(b" do", b"n")
    _ = (id_sp_d, id_sp_don)

    base_tok = {
        "model": {"type": "BPE", "vocab": vocab, "merges": merges},
        "pre_tokenizer": {"type": "ByteLevel"},
        "decoder": {"type": "ByteLevel"},
        "added_tokens": [{"id": nid, "content": "<|im_end|>", "special": True}],
    }

    qwen_otbpe = tmp_path / "qwen2.otbpe"
    llama_otbpe = tmp_path / "llama3.otbpe"
    gpt2_otbpe = tmp_path / "gpt2.otbpe"
    convert_hf_tokenizer_json_to_otbpe(base_tok, qwen_otbpe, pretok_mode="qwen2")
    convert_hf_tokenizer_json_to_otbpe(base_tok, llama_otbpe, pretok_mode="llama3")
    convert_hf_tokenizer_json_to_otbpe(base_tok, gpt2_otbpe, pretok_mode="gpt2")

    devices = ["cpu", "cuda"] if cuda_is_available() else ["cpu"]
    for dev in devices:
        with (
            BPETokenizer(qwen_otbpe, device=dev) as t_qwen,
            BPETokenizer(llama_otbpe, device=dev) as t_llama,
            BPETokenizer(gpt2_otbpe, device=dev) as t_gpt2,
        ):
            assert t_qwen.pretok_mode == "qwen2"
            assert t_llama.pretok_mode == "llama3"
            assert t_gpt2.pretok_mode == "gpt2"

            q_num = t_qwen.encode("1234")
            l_num = t_llama.encode("1234")
            g_num = t_gpt2.encode("1234")
            assert q_num == [ord("1"), ord("2"), ord("3"), ord("4")]
            assert l_num == [id_123, ord("4")]
            assert g_num == [id_1234]
            assert id_12 not in q_num

            c_ids = t_qwen.encode("   don't We'll 推理 1234!<|im_end|>")
            assert id_sp2 in c_ids
            assert id_sp_don_full in c_ids
            assert id_apos_t in c_ids
            assert id_apos_ll not in t_gpt2.encode("WE'LL")
            assert t_qwen.decode(c_ids) == "   don't We'll 推理 1234!<|im_end|>"


def test_orin_uma_session_pool_and_readonly_mmap_graceful_fallback(tmp_path, _phase8_isolated_cuda_sim):
    ckpt_dir = tmp_path / "uma_ckpt"
    _write_tied_hf_checkpoint(ckpt_dir, hidden=32, inter=64, layers=2, vocab=64, tied=True)
    plan_p = tmp_path / "uma_model.otplan"
    stream_hf_safetensors_to_otplan(ckpt_dir, plan_p, bits=4, max_seq_len=32, vocab_dtype="q8", kv_dtype="float16")

    ids = np.array([[2, 9, 15, 31]], dtype=np.int64)
    with OTPlanSession(plan_p, device="cpu") as s_cpu:
        ref_out = s_cpu.run(ids).data

    cuda_set_uma_zero_copy(True)
    cuda_reset_stats()
    with OTPlanSession(plan_p, device="cuda") as s_uma:
        assert s_uma.is_mmapped is True
        assert s_uma.uma_session_pool_active is True
        assert s_uma.uma_ro_fallback_used is False
        in_uma = nn.cuda_alloc_uma_array(ids.shape, "int64")
        in_uma[...] = ids
        out_uma = nn.cuda_alloc_uma_array((1, 4, 64), "float32")
        s_uma.run(in_uma, out_buffers=[out_uma]) if False else None
        got = s_uma.run(in_uma).data
        np.testing.assert_allclose(got, ref_out, rtol=1e-4, atol=1e-4)
        st = cuda_runtime_stats()
        assert st["h2d_transfers"] == 0

    env_fb = _clean_env()
    env_fb["TENSOR_OPS_CUDA_LIB"] = str(_phase8_isolated_cuda_sim)
    env_fb["ONNX_CUDA_FORCE_UMA"] = "1"
    env_fb["ONNX_CUDA_SIMULATE_RO_MMAP_FAIL"] = "1"
    py_check = f"""
import numpy as np
import nn
nn.load_cuda_backend({str(_phase8_isolated_cuda_sim)!r}, force_reload=True)
nn.cuda_set_uma_zero_copy(True)
nn.cuda_reset_stats()
with nn.OTPlanSession({str(plan_p)!r}, device="cuda") as sess:
    assert sess.is_mmapped is True
    assert sess.uma_session_pool_active is True
    assert sess.uma_ro_fallback_used is True
    nn.cuda_reset_stats()
    inp = nn.cuda_alloc_uma_array((1, 4), "int64")
    inp[...] = np.array([[2, 9, 15, 31]], dtype=np.int64)
    y = sess.run(inp).data
    st = nn.cuda_runtime_stats()
    assert st["h2d_transfers"] == 0, st
    np.save({str(tmp_path / 'fb_out.npy')!r}, y)
"""
    proc = subprocess.run([sys.executable, "-c", py_check], cwd=str(REPO_ROOT), env=env_fb, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    fb_out = np.load(tmp_path / "fb_out.npy")
    np.testing.assert_allclose(fb_out, ref_out, rtol=1e-4, atol=1e-4)


def test_route_a_trt_non_fragmenting_llm_plugins_and_pure_cpp17_dlopen_bridge(tmp_path, _phase8_isolated_cuda_sim):
    rng = np.random.default_rng(20260808)
    B, S, H, q_h, kv_h, hd, inter, V = 1, 5, 32, 4, 2, 8, 64, 48
    cos_t, sin_t = build_rope_cos_sin_cache(16, hd)

    ln1_w = np.ones((H,), dtype=np.float32)
    wq = (rng.standard_normal((H, q_h * hd)) * 0.15).astype(np.float32)
    wk = (rng.standard_normal((H, kv_h * hd)) * 0.15).astype(np.float32)
    wv = (rng.standard_normal((H, kv_h * hd)) * 0.15).astype(np.float32)
    wo = (rng.standard_normal((q_h * hd, H)) * 0.15).astype(np.float32)
    wg = (rng.standard_normal((H, inter)) * 0.15).astype(np.float32)
    wu = (rng.standard_normal((H, inter)) * 0.15).astype(np.float32)
    wd = (rng.standard_normal((inter, H)) * 0.15).astype(np.float32)
    w_tied = (rng.standard_normal((V, H)) * 0.15).astype(np.float32)

    from nn.Operators import MatMul

    ops_dense = [
        Constant([], ["c_cos"], value=cos_t.data, dtype="float32", version="17"),
        Constant([], ["c_sin"], value=sin_t.data, dtype="float32", version="17"),
        Constant([], ["ln1"], value=ln1_w, dtype="float32", version="17"),
        Constant([], ["wq"], value=wq, dtype="float32", version="17"),
        Constant([], ["wk"], value=wk, dtype="float32", version="17"),
        Constant([], ["wv"], value=wv, dtype="float32", version="17"),
        Constant([], ["wo"], value=wo, dtype="float32", version="17"),
        Constant([], ["wg"], value=wg, dtype="float32", version="17"),
        Constant([], ["wu"], value=wu, dtype="float32", version="17"),
        Constant([], ["wd"], value=wd, dtype="float32", version="17"),
        Constant([], ["wt"], value=w_tied, dtype="float32", version="17"),
        RMSNormalization(["x", "ln1"], ["x_n"], axis=-1, epsilon=1e-6, dtype="float32", version="23"),
        MatMul(["x_n", "wq"], ["qr"], dtype="float32", version="13"),
        MatMul(["x_n", "wk"], ["kr"], dtype="float32", version="13"),
        MatMul(["x_n", "wv"], ["v"], dtype="float32", version="13"),
        RotaryEmbedding(["qr", "c_cos", "c_sin"], ["q"], num_heads=q_h, dtype="float32", version="23"),
        RotaryEmbedding(["kr", "c_cos", "c_sin"], ["k"], num_heads=kv_h, dtype="float32", version="23"),
        FlashAttention(["q", "k", "v"], ["attn"], q_num_heads=q_h, kv_num_heads=kv_h, is_causal=1, dtype="float32"),
        MatMul(["attn", "wo"], ["ao"], dtype="float32", version="13"),
        ADD(["x", "ao"], ["r1"], dtype="float32", version="17"),
        MatMul(["r1", "wg"], ["g"], dtype="float32", version="13"),
        MatMul(["r1", "wu"], ["u"], dtype="float32", version="13"),
        GeGLU(["g", "u"], ["ffn"], approximate=1, dtype="float32"),
        MatMul(["ffn", "wd"], ["do"], dtype="float32", version="13"),
        ADD(["r1", "do"], ["r2"], dtype="float32", version="17"),
        MatMulTransB(["r2", "wt"], ["logits"], dtype="float32"),
    ]
    g_llm = Graph(ops_dense, ["x"], ["logits"], optimize_ir=False)
    x_sample = Tensor(B, S, H, dtype="float32", data=rng.standard_normal((B, S, H)).astype(np.float32))
    ref_logits = g_llm.forward(x_sample).data

    trt_g = partition_for_tensorrt(g_llm, sample_inputs=[x_sample], min_subgraph_ops=1)
    trt_sub_ops = [op for op in trt_g.ops.values() if isinstance(op, TensorRTSubgraphOp)]
    assert len(trt_sub_ops) == 1
    onnx.checker.check_model(trt_sub_ops[0].onnx_model)
    onnx_eval = ReferenceEvaluator(trt_sub_ops[0].onnx_model)
    (onnx_logits,) = onnx_eval.run(None, {"x": x_sample.data})
    np.testing.assert_allclose(onnx_logits, ref_logits, rtol=1e-4, atol=1e-4)

    bq, bsc, _ = pack_weights_nbits(wq, block_size=16, bits=4)
    ops_q_plug = [
        Constant([], ["bq"], value=bq, dtype="uint8", version="17"),
        Constant([], ["bsc"], value=bsc, dtype="float32", version="17"),
        MatMulNBits(["x", "bq", "bsc"], ["q_proj"], K=H, N=H, block_size=16, bits=4, dtype="float32"),
    ]
    g_q_plug = Graph(ops_q_plug, ["x"], ["q_proj"], optimize_ir=False)
    trt_plug_g = partition_for_tensorrt(
        g_q_plug,
        sample_inputs=[x_sample],
        plugin_ops={("orin.llm", "MatMulNBits"), ("orin.llm", "QuantizedKVAttention")},
        min_subgraph_ops=1,
    )
    plug_subs = [op for op in trt_plug_g.ops.values() if isinstance(op, TensorRTSubgraphOp)]
    assert len(plug_subs) == 1
    assert any(n.domain == "orin.llm" and n.op_type == "MatMulNBits" for n in plug_subs[0].onnx_model.graph.node)

    plug_proj_dir = tmp_path / "trt_llm_plugins"
    subprocess.run(
        [sys.executable, str(REPO_ROOT / "tools/llm_toolkit.py"), "generate-trt-llm-plugins", "--output-dir", str(plug_proj_dir)],
        cwd=str(REPO_ROOT),
        env=_clean_env(),
        check=True,
        capture_output=True,
        text=True,
    )
    gen_cu_src = generate_trt_llm_plugins_source()
    assert "OtMatMulNBitsPlugin" in gen_cu_src
    assert "OtQuantizedKVAttentionPlugin" in gen_cu_src
    assert "initLibOtTrtPlugins" in gen_cu_src

    stub_inc = tmp_path / "trt_stub_inc"
    stub_inc.mkdir(parents=True, exist_ok=True)
    (stub_inc / "cuda_runtime.h").write_text(
        r"""#pragma once
#include <cstddef>
#include <cstdlib>
#include <cstring>
using cudaStream_t = void*;
enum cudaError_t { cudaSuccess = 0 };
constexpr unsigned int cudaStreamNonBlocking = 1;
enum cudaMemcpyKind { cudaMemcpyHostToDevice = 1, cudaMemcpyDeviceToHost = 2 };
inline cudaError_t cudaGetLastError() { return cudaSuccess; }
inline cudaError_t cudaStreamCreateWithFlags(cudaStream_t* s, unsigned int) { *s = (void*)0x1; return cudaSuccess; }
inline cudaError_t cudaStreamDestroy(cudaStream_t) { return cudaSuccess; }
inline cudaError_t cudaStreamSynchronize(cudaStream_t) { return cudaSuccess; }
inline cudaError_t cudaMalloc(void** p, size_t n) { *p = std::malloc(n > 0 ? n : 16); return *p ? cudaSuccess : (cudaError_t)1; }
inline cudaError_t cudaFree(void* p) { std::free(p); return cudaSuccess; }
inline cudaError_t cudaMemcpyAsync(void* dst, const void* src, size_t n, cudaMemcpyKind, cudaStream_t) { std::memcpy(dst, src, n); return cudaSuccess; }
""",
        encoding="utf-8",
    )
    (stub_inc / "cuda_fp16.h").write_text(
        r"""#pragma once
#include <cstdint>
struct __half { float v; };
inline float __half2float(__half h) { return h.v; }
inline __half __float2half(float f) { return __half{f}; }
""",
        encoding="utf-8",
    )
    (stub_inc / "NvInfer.h").write_text(
        r"""#pragma once
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>
#include "cuda_runtime.h"

namespace nvinfer1 {
enum class DataType : int32_t { kFLOAT = 0, kHALF = 1, kINT8 = 2, kINT32 = 3, kBOOL = 4, kUINT8 = 5 };
enum class TensorFormat : int32_t { kLINEAR = 0 };
enum class TensorIOMode : int32_t { kNONE = 0, kINPUT = 1, kOUTPUT = 2 };
enum class PluginFieldType : int32_t { kFLOAT16 = 0, kFLOAT32 = 1, kFLOAT64 = 2, kINT8 = 3, kINT16 = 4, kINT32 = 5 };

struct Dims { int32_t nbDims = 0; int64_t d[8] = {0}; };
class IDimensionExpr { public: virtual ~IDimensionExpr() = default; };
struct DimsExprs { int32_t nbDims = 0; const IDimensionExpr* d[8] = {nullptr}; };
class IExprBuilder {
public:
    virtual ~IExprBuilder() = default;
    virtual const IDimensionExpr* constant(int64_t) { static IDimensionExpr e; return &e; }
};
struct PluginTensorDesc { Dims dims; DataType type = DataType::kFLOAT; TensorFormat format = TensorFormat::kLINEAR; float scale = 1.0f; };
struct DynamicPluginTensorDesc { PluginTensorDesc desc; Dims min; Dims max; };
struct PluginField { const char* name = nullptr; const void* data = nullptr; PluginFieldType type = PluginFieldType::kINT32; int32_t length = 0; };
struct PluginFieldCollection { int32_t nbFields = 0; const PluginField* fields = nullptr; };

class ILogger {
public:
    enum class Severity : int32_t { kINTERNAL_ERROR = 0, kERROR = 1, kWARNING = 2, kINFO = 3, kVERBOSE = 4 };
    virtual ~ILogger() = default;
    virtual void log(Severity severity, const char* msg) noexcept = 0;
};

class IPluginV2 {
public:
    virtual ~IPluginV2() = default;
    virtual const char* getPluginType() const noexcept = 0;
    virtual const char* getPluginVersion() const noexcept = 0;
    virtual int getNbOutputs() const noexcept = 0;
    virtual int initialize() noexcept = 0;
    virtual void terminate() noexcept = 0;
    virtual size_t getSerializationSize() const noexcept = 0;
    virtual void serialize(void* buffer) const noexcept = 0;
    virtual void destroy() noexcept = 0;
    virtual void setPluginNamespace(const char* pluginNamespace) noexcept = 0;
    virtual const char* getPluginNamespace() const noexcept = 0;
};

class IPluginV2Ext : public IPluginV2 {
public:
    virtual DataType getOutputDataType(int index, const DataType* inputTypes, int nbInputs) const noexcept = 0;
};

class IPluginV2DynamicExt : public IPluginV2Ext {
public:
    virtual IPluginV2DynamicExt* clone() const noexcept = 0;
    virtual DimsExprs getOutputDimensions(int outputIndex, const DimsExprs* inputs, int nbInputs, IExprBuilder& exprBuilder) noexcept = 0;
    virtual bool supportsFormatCombination(int pos, const PluginTensorDesc* inOut, int nbInputs, int nbOutputs) noexcept = 0;
    virtual void configurePlugin(const DynamicPluginTensorDesc* in, int nbInputs, const DynamicPluginTensorDesc* out, int nbOutputs) noexcept = 0;
    virtual size_t getWorkspaceSize(const PluginTensorDesc* inputs, int nbInputs, const PluginTensorDesc* outputs, int nbOutputs) const noexcept = 0;
    virtual int enqueue(const PluginTensorDesc* inputDesc, const PluginTensorDesc* outputDesc, const void* const* inputs, void* const* outputs, void* workspace, cudaStream_t stream) noexcept = 0;
};

class IPluginCreator {
public:
    virtual ~IPluginCreator() = default;
    virtual const char* getPluginName() const noexcept = 0;
    virtual const char* getPluginVersion() const noexcept = 0;
    virtual const PluginFieldCollection* getFieldNames() noexcept = 0;
    virtual IPluginV2* createPlugin(const char* name, const PluginFieldCollection* fc) noexcept = 0;
    virtual IPluginV2* deserializePlugin(const char* name, const void* serialData, size_t serialLength) noexcept = 0;
    virtual void setPluginNamespace(const char* pluginNamespace) noexcept = 0;
    virtual const char* getPluginNamespace() const noexcept = 0;
};

class IPluginRegistry {
public:
    std::vector<IPluginCreator*> creators;
    bool registerCreator(IPluginCreator& c, const char*) noexcept { creators.push_back(&c); return true; }
};

class IExecutionContext {
public:
    Dims in_dims{};
    void* addrs[2] = {nullptr, nullptr};
    float scale_factor = 1.0f;
    virtual ~IExecutionContext() = default;
    virtual bool setInputShape(const char*, Dims const& d) noexcept { in_dims = d; return true; }
    virtual bool setTensorAddress(const char* name, void* data) noexcept {
        addrs[std::strcmp(name, "in0") == 0 ? 0 : 1] = data;
        return true;
    }
    virtual bool enqueueV3(cudaStream_t) noexcept {
        if (!addrs[0] || !addrs[1]) return false;
        size_t n = 1;
        for (int i = 0; i < in_dims.nbDims; ++i) n *= (size_t)in_dims.d[i];
        const float* src = (const float*)addrs[0];
        float* dst = (float*)addrs[1];
        for (size_t i = 0; i < n; ++i) dst[i] = src[i] * scale_factor + 0.5f;
        return true;
    }
};

class ICudaEngine {
public:
    float factor = 2.0f;
    virtual ~ICudaEngine() = default;
    virtual int getNbIOTensors() const noexcept { return 2; }
    virtual const char* getIOTensorName(int32_t idx) const noexcept { return idx == 0 ? "in0" : "out0"; }
    virtual TensorIOMode getTensorIOMode(const char* name) const noexcept {
        return std::strcmp(name, "in0") == 0 ? TensorIOMode::kINPUT : TensorIOMode::kOUTPUT;
    }
    virtual IExecutionContext* createExecutionContext() noexcept {
        auto* c = new IExecutionContext();
        c->scale_factor = factor;
        return c;
    }
};

class IRuntime {
public:
    virtual ~IRuntime() = default;
    virtual ICudaEngine* deserializeCudaEngine(const void* blob, size_t sz) noexcept {
        auto* e = new ICudaEngine();
        if (blob && sz >= sizeof(float)) std::memcpy(&e->factor, blob, sizeof(float));
        return e;
    }
};

inline IRuntime* createInferRuntime(ILogger&) noexcept { return new IRuntime(); }
}

inline nvinfer1::IPluginRegistry* getPluginRegistry() {
    static nvinfer1::IPluginRegistry reg;
    return &reg;
}
#define REGISTER_TENSORRT_PLUGIN(creator) static creator g_reg_##creator
""",
        encoding="utf-8",
    )

    host_plug_cpp = tmp_path / "ot_trt_llm_plugins_host.cpp"
    import re as _re

    host_cu = gen_cu_src.replace("__device__", "").replace("__global__", "")
    host_cu = (
        "#include <cmath>\n"
        "struct Dim3Stub { unsigned int x = 0, y = 0, z = 0; };\n"
        "static Dim3Stub blockIdx, blockDim{1,1,1}, threadIdx;\n"
        "inline float rsqrtf(float x) { return 1.0f / std::sqrt(x); }\n"
        + _re.sub(r"(\w+)\s*<<<([^,>]+),([^,>]+),([^,>]+),([^>]+)>>>\s*\(", r"(void)(\2); (void)(\5); \1(", host_cu)
    )
    host_plug_cpp.write_text(host_cu, encoding="utf-8")
    plug_so = tmp_path / "libot_trt_plugins.so"
    subprocess.run(
        ["g++", "-std=c++20", "-O2", "-fPIC", "-shared", "-Wall", "-Wextra", f"-I{stub_inc}", str(host_plug_cpp), "-o", str(plug_so)],
        check=True,
        env=_clean_env(),
    )

    shim_so = tmp_path / "libot_trt_c_shim.so"
    subprocess.run(
        [
            "g++",
            "-std=c++20",
            "-O2",
            "-fPIC",
            "-shared",
            "-Wall",
            "-Wextra",
            f"-I{REPO_ROOT / 'c_runtime'}",
            f"-I{stub_inc}",
            str(REPO_ROOT / "c_runtime/ot_trt_c_shim.cpp"),
            "-o",
            str(shim_so),
            "-ldl",
        ],
        check=True,
        env=_clean_env(),
    )

    factor_blob = np.array([3.0], dtype=np.float32).tobytes()
    simple_ops = [
        Constant([], ["w_s"], value=np.array(3.0, dtype=np.float32), dtype="float32", version="17"),
        Constant([], ["w_b"], value=np.array(0.5, dtype=np.float32), dtype="float32", version="17"),
        nn.Operators.MUL(["x", "w_s"], ["xs"], dtype="float32", version="14"),
        ADD(["xs", "w_b"], ["y"], dtype="float32", version="17"),
    ]
    g_s = Graph(simple_ops, ["x"], ["y"], optimize_ir=False)
    xs_in = Tensor(1, 6, 4, dtype="float32", data=rng.standard_normal((1, 6, 4)).astype(np.float32))
    trt_s = partition_for_tensorrt(g_s, sample_inputs=[xs_in], min_subgraph_ops=1)
    hyb_plan = tmp_path / "hybrid_trt.otplan"
    h_meta = export_trt_hybrid_to_otplan(
        trt_s,
        hyb_plan,
        xs_in,
        engine_overrides={"TensorRTSubgraph.0": factor_blob},
    )
    assert h_meta["num_trt_engine_steps"] == 1

    for dev in (["cpu", "cuda"] if cuda_is_available() else ["cpu"]):
        set_otplan_trt_shim_path(shim_so, plug_so, device=dev)
        with OTPlanSession(hyb_plan, device=dev) as hs:
            x_dyn = rng.standard_normal((1, 3, 4)).astype(np.float32)
            y_got = hs.run(x_dyn).data
            np.testing.assert_allclose(y_got, x_dyn * 3.0 + 0.5, rtol=1e-6, atol=1e-6)

    cpp_trt_test = tmp_path / "verify_cpp_trt_bridge.cpp"
    cpp_trt_bin = tmp_path / "verify_cpp_trt_bridge"
    cpp_trt_test.write_text(
        f"""#include <cmath>
#include <vector>
#include "{(REPO_ROOT / 'c_runtime/otplan_cpp.hpp').as_posix()}"
#include "{(REPO_ROOT / 'c_runtime/otplan_trt_bridge.hpp').as_posix()}"

int main() {{
    float factor = 4.0f;
    ot::TrtEngineSession direct(&factor, sizeof(float), "{shim_so.as_posix()}", "{plug_so.as_posix()}");
    std::vector<float> x = {{1.0f, 2.0f, -1.0f, 0.5f}};
    std::vector<float> y(4, 0.0f);
    direct.run({{x.data()}}, {{{{1, 4}}}}, {{4}}, {{y.data()}}, {{{{1, 4}}}}, {{4}});
    for (size_t i = 0; i < 4; ++i) {{
        if (std::fabs(y[i] - (x[i] * 4.0f + 0.5f)) > 1e-5f) return 2;
    }}

    ot::Session plan_sess("{hyb_plan.as_posix()}", "{(REPO_ROOT / 'tensor_ops.so').as_posix()}", false, "{shim_so.as_posix()}", "{plug_so.as_posix()}");
    std::vector<float> xd(8, 2.0f);
    auto outs = plan_sess.run_dynamic_allocated({{xd.data()}}, {{{{1, 2, 4}}}});
    const float* yp = reinterpret_cast<const float*>(outs[0].data.data());
    for (int i = 0; i < 8; ++i) {{
        if (std::fabs(yp[i] - 6.5f) > 1e-5f) return 3;
    }}
    return 0;
}}
""",
        encoding="utf-8",
    )
    subprocess.run(
        ["g++", "-std=c++20", "-O2", "-Wall", "-Wextra", str(cpp_trt_test), "-o", str(cpp_trt_bin), "-ldl"],
        check=True,
        env=_clean_env(),
    )
    assert subprocess.run([str(cpp_trt_bin)], env=_clean_env()).returncode == 0
