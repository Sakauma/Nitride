import json
import os
from pathlib import Path
import subprocess
import sys
import numpy as np
import pytest

import nn
from nn import (
    BPETokenizer,
    Graph,
    LogMelFilterbank,
    MambaSelectiveScan,
    MatMulNBits,
    OTPlanSession,
    SafeTensorsArchive,
    Tensor,
    build_mel_filterbank_and_window,
    convert_hf_safetensors_to_otplan,
    convert_hf_tokenizer_json_to_otbpe,
    convert_tiktoken_to_otbpe,
    cuda_alloc_uma_array,
    cuda_get_uma_zero_copy,
    cuda_is_available,
    cuda_register_uma_array,
    cuda_reset_stats,
    cuda_runtime_stats,
    cuda_set_uma_zero_copy,
    cuda_unregister_uma_array,
    dequantize_weights_nbits,
    encode_bytes_to_gpt2_unicode,
    pack_weights_nbits,
    quantize_graph_weights_nbits,
    save_safetensors_file,
)
from nn.Operators import CausalConvWithState, Constant, MatMul


REPO_ROOT = Path(__file__).resolve().parents[1]


def _clean_compiler_env() -> dict:
    env = dict(os.environ)
    for k in ("LD_PRELOAD", "ASAN_OPTIONS", "UBSAN_OPTIONS", "TENSOR_OPS_LIB"):
        env.pop(k, None)
    return env


@pytest.fixture(scope="module", autouse=True)
def _phase7_isolated_cuda_sim(tmp_path_factory):
    so_dir = tmp_path_factory.mktemp("p7_cuda_sim")
    so_path = so_dir / "tensor_ops_cuda_p7.so"
    script = REPO_ROOT / "tools/commands/build_cuda_runtime.sh"
    subprocess.run(
        ["bash", "--norc", str(script), "--simulate-host", "--force", "--output", str(so_path)],
        cwd=str(REPO_ROOT),
        env=_clean_compiler_env(),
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


def _compute_sqnr_db(ref: np.ndarray, approx: np.ndarray) -> float:
    r = np.asarray(ref, dtype=np.float64)
    a = np.asarray(approx, dtype=np.float64)
    sig = float(np.sum(r * r))
    err = float(np.sum((r - a) ** 2))
    if err <= 1e-24:
        return 99.0
    return float(10.0 * np.log10(max(sig, 1e-24) / err))


def _write_synthetic_sharded_hf_checkpoint(ckpt_dir: Path, *, hidden: int = 32, inter: int = 64, layers: int = 2, vocab: int = 48):
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261211)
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
    }
    (ckpt_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    shard1 = {
        "model.embed_tokens.weight": (rng.standard_normal((vocab, hidden)) * 0.15).astype(np.float16),
        "model.norm.weight": (1.0 + 0.05 * rng.standard_normal((hidden,))).astype(np.float32),
    }
    shard2 = {
        "lm_head.weight": (rng.standard_normal((vocab, hidden)) * 0.15).astype(np.float16),
    }

    for l_idx in range(layers):
        target = shard1 if l_idx == 0 else shard2
        lp = f"model.layers.{l_idx}."
        target[f"{lp}input_layernorm.weight"] = np.ones((hidden,), dtype=np.float32)
        target[f"{lp}self_attn.q_proj.weight"] = (rng.standard_normal((q_heads * head_dim, hidden)) * 0.15).astype(np.float32)
        target[f"{lp}self_attn.k_proj.weight"] = (rng.standard_normal((kv_heads * head_dim, hidden)) * 0.15).astype(np.float32)
        target[f"{lp}self_attn.v_proj.weight"] = (rng.standard_normal((kv_heads * head_dim, hidden)) * 0.15).astype(np.float32)
        target[f"{lp}self_attn.o_proj.weight"] = (rng.standard_normal((hidden, q_heads * head_dim)) * 0.15).astype(np.float32)
        target[f"{lp}post_attention_layernorm.weight"] = np.ones((hidden,), dtype=np.float32)
        target[f"{lp}mlp.gate_proj.weight"] = (rng.standard_normal((inter, hidden)) * 0.15).astype(np.float32)
        target[f"{lp}mlp.up_proj.weight"] = (rng.standard_normal((inter, hidden)) * 0.15).astype(np.float32)
        target[f"{lp}mlp.down_proj.weight"] = (rng.standard_normal((hidden, inter)) * 0.15).astype(np.float32)

    s1_name = "model-00001-of-00002.safetensors"
    s2_name = "model-00002-of-00002.safetensors"
    save_safetensors_file(ckpt_dir / s1_name, shard1)
    save_safetensors_file(ckpt_dir / s2_name, shard2)

    weight_map = {k: s1_name for k in shard1}
    weight_map.update({k: s2_name for k in shard2})
    (ckpt_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": 0}, "weight_map": weight_map}, indent=2),
        encoding="utf-8",
    )
    return cfg


def test_safetensors_mmap_sharded_and_streaming_otplan_conversion(tmp_path):
    ckpt_dir = tmp_path / "hf_sharded"
    _write_synthetic_sharded_hf_checkpoint(ckpt_dir)

    bf16_file = tmp_path / "bf16_check.safetensors"
    orig_bf = np.array([-3.5, -0.25, 0.0, 1.25, 7.75], dtype=np.float32)
    u32 = orig_bf.view(np.uint32)
    bf16_u16 = (u32 >> 16).astype(np.uint16)
    save_safetensors_file(bf16_file, {"bf_w": (bf16_u16, "BF16")})
    with SafeTensorsArchive(bf16_file) as bf_arch:
        got_bf = bf_arch.get_float32("bf_w")
        np.testing.assert_allclose(got_bf, orig_bf, atol=1e-2)

    with SafeTensorsArchive(ckpt_dir) as arch:
        assert "model.embed_tokens.weight" in arch
        assert "lm_head.weight" in arch
        emb = arch.get_float32("model.embed_tokens.weight")
        assert emb.shape == (48, 32)

    fp32_plan = tmp_path / "hf_fp32.otplan"
    w8_plan = tmp_path / "hf_w8.otplan"
    w4_plan = tmp_path / "hf_w4.otplan"
    rep_fp32 = convert_hf_safetensors_to_otplan(ckpt_dir, fp32_plan, bits=None, max_seq_len=16)
    rep_w8 = convert_hf_safetensors_to_otplan(ckpt_dir, w8_plan, bits=8, block_size=32, max_seq_len=16)
    rep_w4 = convert_hf_safetensors_to_otplan(ckpt_dir, w4_plan, bits=4, block_size=32, max_seq_len=16)

    assert rep_w4["peak_layer_scratch_bytes"] < rep_w4["total_fp32_param_bytes"]
    assert rep_w4["quantized_linear_layers"] == 14
    assert rep_w4["otplan_file_bytes"] < rep_w8["otplan_file_bytes"] < rep_fp32["otplan_file_bytes"]

    ids = np.array([[1, 5, 9, 12, 3]], dtype=np.int64)
    with OTPlanSession(fp32_plan) as s_ref, OTPlanSession(w8_plan) as s_w8, OTPlanSession(w4_plan) as s_w4:
        assert s_ref.is_mmapped is True
        assert s_w8.is_mmapped is True
        assert s_w4.is_mmapped is True
        y_ref = s_ref.run(ids).data
        y_w8 = s_w8.run(ids).data
        y_w4 = s_w4.run(ids).data
        assert y_ref.shape == (1, 5, 48)
        assert y_w8.shape == (1, 5, 48)
        assert y_w4.shape == (1, 5, 48)
        assert _compute_sqnr_db(y_ref, y_w8) > 32.0
        assert _compute_sqnr_db(y_ref, y_w4) > 10.0


def test_hf_tokenizer_json_and_tiktoken_direct_to_otbpe(tmp_path):
    vocab = {}
    for b in range(256):
        vocab[encode_bytes_to_gpt2_unicode(bytes([b]))] = b

    merges = []
    next_id = 256

    def add_bpe_merge(left_b: bytes, right_b: bytes):
        nonlocal next_id
        ls = encode_bytes_to_gpt2_unicode(left_b)
        rs = encode_bytes_to_gpt2_unicode(right_b)
        vocab[ls + rs] = next_id
        merges.append(f"{ls} {rs}")
        next_id += 1

    add_bpe_merge(b" ", b"O")
    add_bpe_merge(b" O", b"rin") if False else None
    add_bpe_merge(b"r", b"i")
    add_bpe_merge(b"ri", b"n")
    add_bpe_merge(b" O", b"rin")
    add_bpe_merge("推".encode("utf-8")[:2], "推".encode("utf-8")[2:])

    tok_json = {
        "model": {"type": "BPE", "vocab": vocab, "merges": merges},
        "pre_tokenizer": {"type": "ByteLevel"},
        "decoder": {"type": "ByteLevel"},
        "added_tokens": [
            {"id": next_id, "content": "<|im_start|>", "special": True},
            {"id": next_id + 1, "content": "<|im_end|>", "special": True},
            {"id": next_id + 2, "content": "<image>", "special": True},
        ],
    }
    tj_path = tmp_path / "tokenizer.json"
    tj_path.write_text(json.dumps(tok_json, ensure_ascii=False), encoding="utf-8")
    otbpe_path = tmp_path / "qwen_bytelevel.otbpe"
    rep = convert_hf_tokenizer_json_to_otbpe(
        tj_path,
        otbpe_path,
        bos_token="<|im_start|>",
        eos_token="<|im_end|>",
    )
    assert rep["num_special_tokens"] == 3
    assert rep["bos_id"] == next_id
    assert rep["eos_id"] == next_id + 1

    sample_text = "<|im_start|>Hello Orin 推理引擎 100%!<image><|im_end|>"
    with BPETokenizer(otbpe_path) as tok:
        ids = tok.encode(sample_text)
        assert ids[0] == next_id
        assert ids[-1] == next_id + 1
        assert (next_id + 2) in ids
        assert vocab[encode_bytes_to_gpt2_unicode(b" Orin")] in ids
        assert tok.decode(ids) == sample_text

    import base64

    tik_lines = [f"{base64.b64encode(bytes([b])).decode('ascii')} {b}" for b in range(256)]
    tik_lines.append(f"{base64.b64encode(b'in').decode('ascii')} 256")
    tik_lines.append(f"{base64.b64encode(b'Or').decode('ascii')} 257")
    tik_lines.append(f"{base64.b64encode(b'Orin').decode('ascii')} 258")
    tik_path = tmp_path / "cl100k_mini.tiktoken"
    tik_path.write_text("\n".join(tik_lines) + "\n", encoding="utf-8")
    tik_otbpe = tmp_path / "tik.otbpe"
    tik_rep = convert_tiktoken_to_otbpe(
        tik_path,
        tik_otbpe,
        special_tokens={"<|endoftext|>": 259},
        eos_token="<|endoftext|>",
    )
    assert tik_rep["num_merges"] == 3
    with BPETokenizer(tik_otbpe) as t_tok:
        e_ids = t_tok.encode("Orin<|endoftext|>")
        assert e_ids == [258, 259]
        assert t_tok.decode(e_ids) == "Orin<|endoftext|>"


def test_otplan_dynamic_shapes_stateful_kv_and_mamba_persistent_state(tmp_path):
    ckpt_dir = tmp_path / "hf_stateful"
    _write_synthetic_sharded_hf_checkpoint(ckpt_dir, hidden=32, inter=64, layers=2, vocab=40)

    stateless_plan = tmp_path / "stateless.otplan"
    stateful_plan = tmp_path / "stateful.otplan"
    convert_hf_safetensors_to_otplan(ckpt_dir, stateless_plan, bits=4, max_seq_len=16, stateful_kv=False)
    convert_hf_safetensors_to_otplan(ckpt_dir, stateful_plan, bits=4, max_seq_len=16, stateful_kv=True)

    full_seq = np.array([[2, 7, 11, 19, 23, 5, 13]], dtype=np.int64)
    devices = ["cpu", "cuda"] if cuda_is_available() else ["cpu"]

    for dev in devices:
        with OTPlanSession(stateless_plan, device=dev) as s_full, OTPlanSession(stateful_plan, device=dev) as s_st:
            assert s_full.is_mmapped is True
            assert s_st.is_mmapped is True
            assert s_st.num_inputs == 1
            assert s_st.num_outputs == 1

            y_full = s_full.run(full_seq).data
            assert y_full.shape == (1, 7, 40)

            y_prefill = s_st.run(full_seq[:, :4]).data
            assert y_prefill.shape == (1, 4, 40)
            assert s_st.state_seq_len == 4
            np.testing.assert_allclose(y_prefill, y_full[:, :4, :], rtol=1e-4, atol=1e-4)

            for step_i in range(4, 7):
                y_tok = s_st.run(full_seq[:, step_i : step_i + 1]).data
                assert y_tok.shape == (1, 1, 40)
                assert s_st.state_seq_len == step_i + 1
                np.testing.assert_allclose(y_tok[:, 0, :], y_full[:, step_i, :], rtol=1e-4, atol=1e-4)

            s_st.reset_state()
            assert s_st.state_seq_len == 0
            y_prefill_again = s_st.run(full_seq[:, :4]).data
            np.testing.assert_allclose(y_prefill_again, y_prefill, rtol=1e-5, atol=1e-5)

            with pytest.raises(RuntimeError):
                s_full.run(np.zeros((1, 20), dtype=np.int64))

    rng = np.random.default_rng(77)
    B, D, K, N = 1, 8, 4, 4
    w_conv = rng.standard_normal((D, 1, K)).astype(np.float32) * 0.2
    b_conv = rng.standard_normal((D,)).astype(np.float32) * 0.05
    a_ssm = -np.exp(rng.uniform(-1.0, 0.0, size=(D, N))).astype(np.float32)
    d_skip = rng.standard_normal((D,)).astype(np.float32) * 0.1

    ops_mamba = [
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
    g_m = Graph(ops_mamba, ["u", "dt", "b_t", "c_t", "past_c", "past_s"], ["y", "pres_c", "pres_s"], optimize_ir=False)
    max_L = 8
    mamba_plan = tmp_path / "mamba_state.otplan"
    g_m.export_otplan(
        mamba_plan,
        Tensor(B, D, max_L, dtype="float32", data=np.zeros((B, D, max_L), dtype=np.float32)),
        Tensor(B, D, max_L, dtype="float32", data=np.zeros((B, D, max_L), dtype=np.float32)),
        Tensor(B, N, max_L, dtype="float32", data=np.zeros((B, N, max_L), dtype=np.float32)),
        Tensor(B, N, max_L, dtype="float32", data=np.zeros((B, N, max_L), dtype=np.float32)),
        Tensor(B, D, K - 1, dtype="float32", data=np.zeros((B, D, K - 1), dtype=np.float32)),
        Tensor(B, D, N, dtype="float32", data=np.zeros((B, D, N), dtype=np.float32)),
        state_pairs={
            "past_c": {"next_output": "pres_c", "kind": "state"},
            "past_s": {"next_output": "pres_s", "kind": "state"},
        },
    )

    u_all = rng.standard_normal((B, D, 6)).astype(np.float32)
    dt_all = rng.standard_normal((B, D, 6)).astype(np.float32) * 0.2
    bt_all = rng.standard_normal((B, N, 6)).astype(np.float32) * 0.2
    ct_all = rng.standard_normal((B, N, 6)).astype(np.float32) * 0.2
    ref_y, _, _ = g_m.forward(
        Tensor(*u_all.shape, data=u_all),
        Tensor(*dt_all.shape, data=dt_all),
        Tensor(*bt_all.shape, data=bt_all),
        Tensor(*ct_all.shape, data=ct_all),
        Tensor(B, D, K - 1, data=np.zeros((B, D, K - 1), dtype=np.float32)),
        Tensor(B, D, N, data=np.zeros((B, D, N), dtype=np.float32)),
    )

    with OTPlanSession(mamba_plan) as sm:
        y1 = sm.run(u_all[:, :, :3], dt_all[:, :, :3], bt_all[:, :, :3], ct_all[:, :, :3]).data
        y2 = sm.run(u_all[:, :, 3:4], dt_all[:, :, 3:4], bt_all[:, :, 3:4], ct_all[:, :, 3:4]).data
        y3 = sm.run(u_all[:, :, 4:6], dt_all[:, :, 4:6], bt_all[:, :, 4:6], ct_all[:, :, 4:6]).data
        y_cat = np.concatenate([y1, y2, y3], axis=2)
        np.testing.assert_allclose(y_cat, ref_y.data, rtol=1e-5, atol=1e-5)

    cpp_src = tmp_path / "verify_dyn_cpp.cpp"
    cpp_bin = tmp_path / "verify_dyn_cpp"
    cpp_src.write_text(
        f"""
#include <cmath>
#include <cstdint>
#include <iostream>
#include <vector>
#include "{(REPO_ROOT / 'c_runtime/otplan_cpp.hpp').as_posix()}"

int main() {{
    ot::Session sess("{stateful_plan.as_posix()}", "{(REPO_ROOT / 'tensor_ops.so').as_posix()}");
    if (!sess.is_mmapped()) return 2;
    std::vector<int64_t> prefill = {{2, 7, 11, 19}};
    auto out0 = sess.run_dynamic_allocated({{prefill.data()}}, {{{{1, 4}}}});
    if (out0[0].shape.size() != 3 || out0[0].shape[1] != 4 || sess.state_seq_len() != 4) return 3;
    int64_t tok = 23;
    auto out1 = sess.run_dynamic_allocated({{&tok}}, {{{{1, 1}}}});
    if (out1[0].shape[1] != 1 || sess.state_seq_len() != 5) return 4;
    sess.reset_state();
    if (sess.state_seq_len() != 0) return 5;
    return 0;
}}
""",
        encoding="utf-8",
    )
    subprocess.run(
        ["g++", "-std=c++20", "-O2", str(cpp_src), "-o", str(cpp_bin), "-ldl"],
        check=True,
        env=_clean_compiler_env(),
    )
    res = subprocess.run([str(cpp_bin)], env=_clean_compiler_env(), capture_output=True, text=True)
    assert res.returncode == 0


def test_orin_uma_zero_copy_and_cuda_fp16_nbits_kernels(tmp_path):
    rng = np.random.default_rng(202607)
    w_f32 = rng.standard_normal((64, 48)).astype(np.float32) * 0.2
    bq, qsc, _ = pack_weights_nbits(w_f32, block_size=32, bits=4, symmetric=True)

    ops = [
        Constant([], ["bq"], value=bq, dtype="uint8", version="17"),
        Constant([], ["sc"], value=qsc, dtype="float32", version="17"),
        MatMulNBits(["x", "bq", "sc"], ["y"], K=64, N=48, block_size=32, bits=4, dtype="float32"),
    ]
    g_cpu = Graph(ops, ["x"], ["y"], device="cpu")
    plan_path = tmp_path / "uma_nbits.otplan"
    g_cpu.export_otplan(plan_path, Tensor(4, 64, dtype="float32", data=np.zeros((4, 64), dtype=np.float32)), prefer_cuda=True)

    prev_uma = cuda_get_uma_zero_copy()
    try:
        cuda_set_uma_zero_copy(True)
        assert cuda_get_uma_zero_copy() is True
        with OTPlanSession(plan_path, device="cuda") as sess_uma:
            x_uma = cuda_alloc_uma_array((4, 64), dtype=np.float32)
            y_uma = cuda_alloc_uma_array((4, 48), dtype=np.float32)
            x_uma[:] = rng.standard_normal((4, 64)).astype(np.float32)

            cuda_reset_stats()
            out_t = sess_uma.run(x_uma, out_buffers=y_uma)
            st = cuda_runtime_stats()
            assert st["h2d_transfers"] == 0
            assert st["d2h_transfers"] == 0
            assert st["uma_zero_copy_hits"] >= 2

            ref_t = g_cpu.forward(Tensor(4, 64, dtype="float32", data=x_uma.copy()))
            np.testing.assert_allclose(out_t.data, ref_t.data, rtol=1e-5, atol=1e-5)

        host_arr = np.ones((16,), dtype=np.float32)
        assert cuda_register_uma_array(host_arr) is True
        cuda_unregister_uma_array(host_arr)
    finally:
        cuda_set_uma_zero_copy(prev_uma)

    a_f16 = rng.standard_normal((19, 37)).astype(np.float16)
    b_f16 = rng.standard_normal((37, 29)).astype(np.float16)
    g_mm_cpu = Graph([MatMul(["a", "b"], ["y"], dtype="float16", version="13")], ["a", "b"], ["y"], device="cpu")
    g_mm_cuda = Graph([MatMul(["a", "b"], ["y"], dtype="float16", version="13")], ["a", "b"], ["y"], device="cuda")
    yc = g_mm_cpu.forward(Tensor(19, 37, dtype="float16", data=a_f16), Tensor(37, 29, dtype="float16", data=b_f16))
    yg = g_mm_cuda.forward(Tensor(19, 37, dtype="float16", data=a_f16), Tensor(37, 29, dtype="float16", data=b_f16))
    np.testing.assert_allclose(yg.data.astype(np.float32), yc.data.astype(np.float32), rtol=2e-2, atol=2e-2)


def test_w4a8_w8a8_integer_microkernel_and_stockham_rfft_speech(tmp_path):
    rng = np.random.default_rng(20260704)
    K, N = 100, 36
    x_arr = rng.standard_normal((5, K)).astype(np.float32)
    w_arr = rng.standard_normal((K, N)).astype(np.float32) * 0.25
    bias_arr = rng.standard_normal((N,)).astype(np.float32) * 0.1

    for bits, symmetric, min_sqnr in ((4, True, 22.0), (4, False, 22.0), (8, True, 38.0), (8, False, 38.0)):
        bq, qsc, qzp = pack_weights_nbits(w_arr, block_size=32, bits=bits, symmetric=symmetric)
        w_deq = dequantize_weights_nbits(bq, qsc, qzp, K=K, N=N, block_size=32, bits=bits)
        y_deq_ref = x_arr @ w_deq + bias_arr

        ins = ["x", "bq", "sc", "zp" if qzp is not None else "", "", "bi"]
        consts = [
            Constant([], ["bq"], value=bq, dtype="uint8", version="17"),
            Constant([], ["sc"], value=qsc, dtype="float32", version="17"),
            Constant([], ["bi"], value=bias_arr, dtype="float32", version="17"),
        ]
        if qzp is not None:
            consts.append(Constant([], ["zp"], value=qzp, dtype="uint8", version="17"))

        op_i8 = MatMulNBits(ins, ["y"], K=K, N=N, block_size=32, bits=bits, act_quant=1, dtype="float32")
        g_cpu = Graph([*consts, op_i8], ["x"], ["y"], device="cpu", optimize_ir=False)
        y_cpu = g_cpu.forward(Tensor(*x_arr.shape, dtype="float32", data=x_arr)).data
        assert _compute_sqnr_db(y_deq_ref, y_cpu) >= min_sqnr

        p_i8 = tmp_path / f"w{bits}a8_{int(symmetric)}.otplan"
        g_cpu.export_otplan(p_i8, Tensor(*x_arr.shape, dtype="float32", data=x_arr))
        with OTPlanSession(p_i8, device="cpu") as s_cpu:
            np.testing.assert_allclose(s_cpu.run(x_arr).data, y_cpu, rtol=1e-5, atol=1e-5)
        if cuda_is_available():
            with OTPlanSession(p_i8, device="cuda") as s_cuda:
                np.testing.assert_allclose(s_cuda.run(x_arr).data, y_cpu, rtol=1e-4, atol=1e-4)

    g_fp = Graph(
        [Constant([], ["w"], value=w_arr, dtype="float32", version="17"), MatMul(["x", "w"], ["y"], dtype="float32", version="13")],
        ["x"],
        ["y"],
    )
    qg_w4a8, _ = quantize_graph_weights_nbits(g_fp, bits=4, block_size=32, act_quant=True)
    y_qg = qg_w4a8.forward(Tensor(*x_arr.shape, dtype="float32", data=x_arr)).data
    assert _compute_sqnr_db(x_arr @ w_arr, y_qg) > 18.0

    for n_fft, hop, n_samples in ((400, 160, 16000), (512, 128, 8192), (480, 120, 4920), (130, 65, 1365)):
        win, mel_fb = build_mel_filterbank_and_window(n_fft=n_fft, n_mels=80, sample_rate=16000)
        wav = rng.standard_normal((2, n_samples)).astype(np.float32) * 0.2
        op_mel = LogMelFilterbank(["wav", "win", "fb"], ["mel"], n_fft=n_fft, hop_length=hop, center_pad=1, log_floor=1e-10)
        g_mel = Graph(
            [
                Constant([], ["win"], value=win.data, dtype="float32", version="17"),
                Constant([], ["fb"], value=mel_fb.data, dtype="float32", version="17"),
                op_mel,
            ],
            ["wav"],
            ["mel"],
            optimize_ir=False,
        )
        got_mel = g_mel.forward(Tensor(*wav.shape, dtype="float32", data=wav)).data

        pad = n_fft // 2
        padded = np.pad(wav, ((0, 0), (pad, pad)), mode="reflect")
        n_frames = (padded.shape[1] - n_fft) // hop + 1
        frames = np.lib.stride_tricks.as_strided(
            padded,
            shape=(2, n_frames, n_fft),
            strides=(padded.strides[0], padded.strides[1] * hop, padded.strides[1]),
        )
        spec = np.fft.rfft(frames * win.data[None, None, :], n=n_fft, axis=-1)
        power = (spec.real ** 2 + spec.imag ** 2).astype(np.float32)
        ref_mel = np.log10(np.maximum(np.einsum("mf,btf->bmt", mel_fb.data, power), 1e-10))
        np.testing.assert_allclose(got_mel, ref_mel, rtol=1e-4, atol=1e-4)


def test_llm_toolkit_cli_hf_subcommands(tmp_path):
    ckpt_dir = tmp_path / "cli_hf"
    _write_synthetic_sharded_hf_checkpoint(ckpt_dir, hidden=32, inter=64, layers=1, vocab=32)
    out_plan = tmp_path / "cli_hf.otplan"
    cmd_st = [
        sys.executable,
        str(REPO_ROOT / "tools/llm_toolkit.py"),
        "convert-hf-safetensors",
        "--source",
        str(ckpt_dir),
        "--output",
        str(out_plan),
        "--bits",
        "4",
        "--act-quant",
        "--stateful-kv",
        "--max-seq-len",
        "12",
    ]
    proc = subprocess.run(cmd_st, env=_clean_compiler_env(), capture_output=True, text=True, check=True)
    rep = json.loads(proc.stdout)
    assert rep["stateful_kv"] is True
    assert out_plan.exists()


def test_dynamic_otplan_speech_mel_and_awq_w4a8_and_uma_env_autodetect(tmp_path):
    rng = np.random.default_rng(202612)
    win, mel_fb = build_mel_filterbank_and_window(n_fft=400, n_mels=80, sample_rate=16000)
    g_mel = Graph(
        [
            Constant([], ["win"], value=win.data, dtype="float32", version="17"),
            Constant([], ["fb"], value=mel_fb.data, dtype="float32", version="17"),
            LogMelFilterbank(["wav", "win", "fb"], ["mel"], n_fft=400, hop_length=160, center_pad=1, log_floor=1e-10),
        ],
        ["wav"],
        ["mel"],
        optimize_ir=False,
    )
    mel_plan = tmp_path / "whisper_dyn_mel.otplan"
    g_mel.export_otplan(mel_plan, Tensor(1, 80000, dtype="float32", data=np.zeros((1, 80000), dtype=np.float32)))

    with OTPlanSession(mel_plan) as sm:
        for n_samp in (16000, 48000, 80000):
            wav = rng.standard_normal((1, n_samp)).astype(np.float32) * 0.1
            out_dyn = sm.run(wav).data
            out_ref = g_mel.forward(Tensor(1, n_samp, dtype="float32", data=wav)).data
            assert out_dyn.shape == (1, 80, n_samp // 160 + 1)
            np.testing.assert_allclose(out_dyn, out_ref, rtol=1e-5, atol=1e-5)

    from nn.Operators import RMSNormalization
    from nn.vlm_quant_tools import calibrate_awq_scales_and_quantize

    D = 64
    w_proj = rng.standard_normal((D, 48)).astype(np.float32) * 0.25
    ln_sc = np.ones((D,), dtype=np.float32)
    ln_sc[3] = 12.0
    g_awq_src = Graph(
        [
            Constant([], ["ln_s"], value=ln_sc, dtype="float32", version="17"),
            Constant([], ["wp"], value=w_proj, dtype="float32", version="17"),
            RMSNormalization(["x", "ln_s"], ["xn"], axis=-1, epsilon=1e-6, dtype="float32", version="23"),
            MatMul(["xn", "wp"], ["y"], dtype="float32", version="13"),
        ],
        ["x"],
        ["y"],
        optimize_ir=False,
    )
    calib = [[Tensor(4, D, dtype="float32", data=rng.standard_normal((4, D)).astype(np.float32))] for _ in range(4)]
    awq_g, awq_rep = calibrate_awq_scales_and_quantize(g_awq_src, calib, bits=4, block_size=32, act_quant=True)
    assert awq_rep["num_calibrated_layers"] == 1
    x_eval = Tensor(4, D, dtype="float32", data=rng.standard_normal((4, D)).astype(np.float32))
    assert _compute_sqnr_db(g_awq_src.forward(x_eval).data, awq_g.forward(x_eval).data) > 22.0

    if cuda_is_available():
        env_uma = _clean_compiler_env()
        env_uma["ONNX_CUDA_FORCE_UMA"] = "1"
        code = "import nn; assert nn.cuda_is_integrated_uma() is True; assert nn.cuda_get_uma_zero_copy() is True"
        p_uma = subprocess.run([sys.executable, "-c", code], cwd=str(REPO_ROOT), env=env_uma, capture_output=True, text=True)
        assert p_uma.returncode == 0, p_uma.stderr


def test_pure_cpp17_streaming_chat_engine_qwen2_and_llama3_bundles(tmp_path, _phase7_isolated_cuda_sim):
    hf_dir = tmp_path / "qwen2_hf_dir"
    _write_synthetic_sharded_hf_checkpoint(hf_dir, hidden=32, inter=64, layers=2, vocab=320)

    vocab = {encode_bytes_to_gpt2_unicode(bytes([b])): b for b in range(256)}
    merges = []
    nid = 256
    for lb, rb in ((b" ", b"O"), (b"r", b"i"), (b"ri", b"n"), (b" O", b"rin")):
        ls, rs = encode_bytes_to_gpt2_unicode(lb), encode_bytes_to_gpt2_unicode(rb)
        vocab[ls + rs] = nid
        merges.append(f"{ls} {rs}")
        nid += 1

    tok_json = {
        "model": {"type": "BPE", "vocab": vocab, "merges": merges},
        "pre_tokenizer": {"type": "ByteLevel"},
        "decoder": {"type": "ByteLevel"},
        "added_tokens": [
            {"id": 260, "content": "<|im_start|>", "special": True},
            {"id": 261, "content": "<|im_end|>", "special": True},
            {"id": 262, "content": "<|endoftext|>", "special": True},
        ],
    }
    (hf_dir / "tokenizer.json").write_text(json.dumps(tok_json, ensure_ascii=False), encoding="utf-8")
    (hf_dir / "tokenizer_config.json").write_text(
        json.dumps({"bos_token": "<|im_start|>", "eos_token": "<|im_end|>"}, ensure_ascii=False),
        encoding="utf-8",
    )

    bundle_dir = tmp_path / "qwen2_bundle"
    subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "tools/llm_toolkit.py"),
            "export-hf-bundle",
            "--model-dir",
            str(hf_dir),
            "--output-dir",
            str(bundle_dir),
            "--bits",
            "4",
            "--act-quant",
            "--max-seq-len",
            "128",
        ],
        cwd=str(REPO_ROOT),
        env=_clean_compiler_env(),
        check=True,
        capture_output=True,
        text=True,
    )
    assert (bundle_dir / "model.otplan").exists()
    assert (bundle_dir / "tokenizer.otbpe").exists()
    assert (bundle_dir / "bundle_meta.json").exists()

    chat_bin = tmp_path / "otplan_chat_bin"
    subprocess.run(
        ["bash", "--norc", str(REPO_ROOT / "tools/commands/build_chat_runner.sh"), "--output", str(chat_bin)],
        cwd=str(REPO_ROOT),
        env=_clean_compiler_env(),
        check=True,
        capture_output=True,
        text=True,
    )
    assert chat_bin.exists()

    proc_cpu = subprocess.run(
        [
            str(chat_bin),
            "--bundle-dir",
            str(bundle_dir),
            "--backend",
            str(REPO_ROOT / "tensor_ops.so"),
            "--prompt",
            "Hello Orin 推理",
            "--prompt",
            "第二轮续写",
            "--max-new-tokens",
            "6",
            "--temp",
            "0.7",
            "--top-k",
            "8",
            "--json-stats",
            "--quiet",
        ],
        cwd=str(REPO_ROOT),
        env=_clean_compiler_env(),
        check=True,
        capture_output=True,
        text=True,
    )
    stat_lines = [json.loads(ln) for ln in proc_cpu.stderr.strip().splitlines() if ln.strip().startswith("{")]
    assert len(stat_lines) == 2
    assert stat_lines[0]["template"] == "chatml"
    assert stat_lines[0]["mmapped"] is True
    assert stat_lines[0]["backend"] == "cpu"
    assert stat_lines[1]["kv_seq_len"] > stat_lines[0]["kv_seq_len"]

    proc_uma = subprocess.run(
        [
            str(chat_bin),
            "--bundle-dir",
            str(bundle_dir),
            "--backend",
            str(_phase7_isolated_cuda_sim),
            "--uma",
            "--interactive",
            "--max-new-tokens",
            "4",
            "--json-stats",
            "--quiet",
        ],
        input="Orin UMA 测试\n/reset\n重置后再问\n/exit\n",
        cwd=str(REPO_ROOT),
        env=_clean_compiler_env(),
        check=True,
        capture_output=True,
        text=True,
    )
    uma_stats = [json.loads(ln) for ln in proc_uma.stderr.strip().splitlines() if ln.strip().startswith("{")]
    assert len(uma_stats) == 2
    assert uma_stats[0]["backend"] == "cuda"
    assert uma_stats[0]["uma_zero_copy"] is True
    assert uma_stats[0]["uma_hits"] > 0

    llama_dir = tmp_path / "llama3_hf_dir"
    _write_synthetic_sharded_hf_checkpoint(llama_dir, hidden=32, inter=64, layers=1, vocab=320)
    llama_tok = {
        "model": {"type": "BPE", "vocab": vocab, "merges": merges},
        "pre_tokenizer": {"type": "ByteLevel"},
        "decoder": {"type": "ByteLevel"},
        "added_tokens": [
            {"id": 260, "content": "<|begin_of_text|>", "special": True},
            {"id": 261, "content": "<|start_header_id|>", "special": True},
            {"id": 262, "content": "<|end_header_id|>", "special": True},
            {"id": 263, "content": "<|eot_id|>", "special": True},
        ],
    }
    (llama_dir / "tokenizer.json").write_text(json.dumps(llama_tok, ensure_ascii=False), encoding="utf-8")
    llama_bundle = tmp_path / "llama3_bundle"
    subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "tools/llm_toolkit.py"),
            "export-hf-bundle",
            "--model-dir",
            str(llama_dir),
            "--output-dir",
            str(llama_bundle),
            "--bits",
            "8",
            "--max-seq-len",
            "128",
        ],
        cwd=str(REPO_ROOT),
        env=_clean_compiler_env(),
        check=True,
        capture_output=True,
        text=True,
    )
    proc_l3 = subprocess.run(
        [
            str(chat_bin),
            "--bundle-dir",
            str(llama_bundle),
            "--backend",
            str(REPO_ROOT / "tensor_ops.so"),
            "--prompt",
            "LLaMA-3 streaming check",
            "--max-new-tokens",
            "3",
            "--json-stats",
            "--quiet",
        ],
        cwd=str(REPO_ROOT),
        env=_clean_compiler_env(),
        check=True,
        capture_output=True,
        text=True,
    )
    l3_stats = [json.loads(ln) for ln in proc_l3.stderr.strip().splitlines() if ln.strip().startswith("{")]
    assert len(l3_stats) == 1
    assert l3_stats[0]["template"] == "llama3"

    utf8_src = tmp_path / "verify_utf8_stream.cpp"
    utf8_bin = tmp_path / "verify_utf8_stream"
    utf8_src.write_text(
        f"""
#include <string>
#include "{(REPO_ROOT / 'c_runtime/otplan_llm.hpp').as_posix()}"

int main() {{
    std::string buf;
    size_t cur = 0;
    const char p1[] = {{char(0xE6), char(0x8E)}};
    const char p2[] = {{char(0xA8)}};
    const char p3[] = {{char(0xF0), char(0x9F)}};
    const char p4[] = {{char(0x9A), char(0x80)}};
    buf.append(p1, 2);
    if (!ot::decode_utf8_stream_chunk(buf, cur, false).empty() || cur != 0) return 2;
    buf.append(p2, 1);
    if (ot::decode_utf8_stream_chunk(buf, cur, false) != "推" || cur != 3) return 3;
    buf.append(p3, 2);
    if (!ot::decode_utf8_stream_chunk(buf, cur, false).empty() || cur != 3) return 4;
    buf.append(p4, 2);
    if (ot::decode_utf8_stream_chunk(buf, cur, false) != "🚀" || cur != 7) return 5;
    return 0;
}}
""",
        encoding="utf-8",
    )
    subprocess.run(
        ["g++", "-std=c++20", "-O2", str(utf8_src), "-o", str(utf8_bin), "-ldl"],
        check=True,
        env=_clean_compiler_env(),
    )
    assert subprocess.run([str(utf8_bin)], env=_clean_compiler_env()).returncode == 0
