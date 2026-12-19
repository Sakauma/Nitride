from __future__ import annotations

import ctypes
import json
import os
from pathlib import Path
import struct
import subprocess
import sys

import numpy as np
import pytest

import nn
from nn import Tensor
from nn.hf_converter import convert_hf_safetensors_to_otplan
from nn.llm_ops import MatMulNBits
from nn.vlm_ops import QuantizedKVAttention
from nn.otplan import OTPlanSession
from nn.trt_plugin_template import generate_trt_llm_plugins_source
from tests.test_phase9_four_bottlenecks import (
    _write_synthetic_trt_cuda_headers,
    _write_synthetic_trt_runtime_lib,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _write_safetensors(path: Path, tensors: dict[str, np.ndarray]) -> None:
    header: dict[str, object] = {}
    blobs: list[bytes] = []
    offset = 0
    for name, arr in tensors.items():
        c_arr = np.ascontiguousarray(arr)
        dt_str = "F32" if c_arr.dtype == np.float32 else "F16"
        raw = c_arr.tobytes()
        header[name] = {
            "dtype": dt_str,
            "shape": list(c_arr.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        blobs.append(raw)
        offset += len(raw)
    hdr_bytes = json.dumps(header).encode("utf-8")
    pad = (8 - (len(hdr_bytes) % 8)) % 8
    if pad:
        hdr_bytes += b" " * pad
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for b in blobs:
            f.write(b)


_CACHED_CUDA_SO: Path | None = None


def _compile_cuda_sim_backend(out_dir: Path) -> Path:
    global _CACHED_CUDA_SO
    if _CACHED_CUDA_SO is not None and _CACHED_CUDA_SO.exists():
        return _CACHED_CUDA_SO
    so_path = out_dir / "tensor_ops_cuda_p10.so"
    cu_files = sorted((REPO_ROOT / "cuda_runtime").glob("*.cu"))
    cmd = [
        "g++",
        "-x",
        "c++",
        "-std=c++20",
        "-O3",
        "-fPIC",
        "-shared",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-DONNX_CUDA_SIMULATE_DEVICE",
        f"-I{REPO_ROOT / 'tensor_ops'}",
        f"-I{REPO_ROOT / 'cuda_runtime'}",
        *[str(p) for p in cu_files],
        "-lm",
        "-lpthread",
        "-ldl",
        "-o",
        str(so_path),
    ]
    subprocess.run(cmd, check=True)
    _CACHED_CUDA_SO = so_path
    return so_path


def _build_gemma2_ckpt(ckpt_dir: Path, *, vocab_size: int = 2048, hidden: int = 32, layers: int = 2) -> None:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261215)
    inter = hidden * 2
    qh, kvh, hd = 4, 2, hidden // 4
    cfg = {
        "architectures": ["Gemma2ForCausalLM"],
        "model_type": "gemma2",
        "vocab_size": vocab_size,
        "hidden_size": hidden,
        "intermediate_size": inter,
        "num_hidden_layers": layers,
        "num_attention_heads": qh,
        "num_key_value_heads": kvh,
        "head_dim": hd,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "sliding_window": 8,
        "attn_logit_softcapping": 30.0,
        "final_logit_softcapping": 30.0,
        "query_pre_attn_scalar": float(hd),
        "tie_word_embeddings": True,
    }
    (ckpt_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    t: dict[str, np.ndarray] = {
        "model.embed_tokens.weight": (rng.standard_normal((vocab_size, hidden)) * 0.08).astype(np.float32),
        "model.norm.weight": (rng.standard_normal((hidden,)) * 0.05).astype(np.float32),
    }
    for i in range(layers):
        p = f"model.layers.{i}"
        t[f"{p}.input_layernorm.weight"] = (rng.standard_normal((hidden,)) * 0.05).astype(np.float32)
        t[f"{p}.post_attention_layernorm.weight"] = (rng.standard_normal((hidden,)) * 0.05).astype(np.float32)
        t[f"{p}.pre_feedforward_layernorm.weight"] = (rng.standard_normal((hidden,)) * 0.05).astype(np.float32)
        t[f"{p}.post_feedforward_layernorm.weight"] = (rng.standard_normal((hidden,)) * 0.05).astype(np.float32)
        t[f"{p}.self_attn.q_proj.weight"] = (rng.standard_normal((qh * hd, hidden)) * 0.08).astype(np.float32)
        t[f"{p}.self_attn.k_proj.weight"] = (rng.standard_normal((kvh * hd, hidden)) * 0.08).astype(np.float32)
        t[f"{p}.self_attn.v_proj.weight"] = (rng.standard_normal((kvh * hd, hidden)) * 0.08).astype(np.float32)
        t[f"{p}.self_attn.o_proj.weight"] = (rng.standard_normal((hidden, qh * hd)) * 0.08).astype(np.float32)
        t[f"{p}.mlp.gate_proj.weight"] = (rng.standard_normal((inter, hidden)) * 0.08).astype(np.float32)
        t[f"{p}.mlp.up_proj.weight"] = (rng.standard_normal((inter, hidden)) * 0.08).astype(np.float32)
        t[f"{p}.mlp.down_proj.weight"] = (rng.standard_normal((hidden, inter)) * 0.08).astype(np.float32)
    _write_safetensors(ckpt_dir / "model.safetensors", t)


def _build_qwen3_cyclic_bundle(ckpt_dir: Path) -> tuple[list[str], str]:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    words = ["alpha", "beta", "gamma", "delta", "omega", "zeta"]
    vocab_tokens = [
        "<pad>",
        "<|im_start|>",
        "<|im_end|>",
        "system",
        "user",
        "assistant",
        "\n",
        " ",
        "You",
        "are",
        "helpful",
        ".",
    ]
    for w in words:
        vocab_tokens.append(w)
        vocab_tokens.append(" " + w)
    while len(vocab_tokens) < 64:
        vocab_tokens.append(f"tok_{len(vocab_tokens)}")

    vocab_map = {tok: idx for idx, tok in enumerate(vocab_tokens)}
    tok_json = {
        "model": {
            "type": "BPE",
            "vocab": vocab_map,
            "merges": [],
        },
        "added_tokens": [
            {"id": 1, "content": "<|im_start|>", "special": True},
            {"id": 2, "content": "<|im_end|>", "special": True},
        ],
    }
    (ckpt_dir / "tokenizer.json").write_text(json.dumps(tok_json), encoding="utf-8")
    (ckpt_dir / "tokenizer_config.json").write_text(
        json.dumps({"eos_token": "<|im_end|>", "bos_token": None}),
        encoding="utf-8",
    )

    hidden = 32
    inter = 64
    qh, kvh, hd = 4, 2, 8
    vocab_size = len(vocab_tokens)
    cfg = {
        "architectures": ["Qwen3ForCausalLM"],
        "model_type": "qwen3",
        "vocab_size": vocab_size,
        "hidden_size": hidden,
        "intermediate_size": inter,
        "num_hidden_layers": 2,
        "num_attention_heads": qh,
        "num_key_value_heads": kvh,
        "head_dim": hd,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "tie_word_embeddings": False,
    }
    (ckpt_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")

    rng = np.random.default_rng(777)
    embed = (rng.standard_normal((vocab_size, hidden)) * 0.02).astype(np.float32)
    lm_head = (rng.standard_normal((vocab_size, hidden)) * 0.02).astype(np.float32)

    cycle_ids = [vocab_map[" alpha"], vocab_map[" beta"], vocab_map[" gamma"], vocab_map[" delta"]]
    plain_alpha_id = vocab_map["alpha"]
    nl_id = vocab_map["\n"]

    basis = np.eye(hidden, dtype=np.float32)
    for idx, cid in enumerate(cycle_ids):
        embed[cid] = basis[idx] * 2.0
    embed[plain_alpha_id] = basis[0] * 2.0
    embed[nl_id] = basis[4] * 2.0
    embed[vocab_map[" zeta"]] = basis[5] * 2.0

    for idx, cid in enumerate(cycle_ids):
        next_cid = cycle_ids[(idx + 1) % len(cycle_ids)]
        lm_head[next_cid] += basis[idx] * 14.0
    lm_head[cycle_ids[0]] += basis[4] * 14.0
    lm_head[cycle_ids[0]] += basis[5] * 14.0

    t: dict[str, np.ndarray] = {
        "model.embed_tokens.weight": embed,
        "model.norm.weight": np.ones((hidden,), dtype=np.float32),
        "lm_head.weight": lm_head,
    }
    for i in range(2):
        p = f"model.layers.{i}"
        t[f"{p}.input_layernorm.weight"] = np.ones((hidden,), dtype=np.float32)
        t[f"{p}.post_attention_layernorm.weight"] = np.ones((hidden,), dtype=np.float32)
        t[f"{p}.self_attn.q_norm.weight"] = np.ones((hd,), dtype=np.float32)
        t[f"{p}.self_attn.k_norm.weight"] = np.ones((hd,), dtype=np.float32)
        t[f"{p}.self_attn.q_proj.weight"] = (rng.standard_normal((qh * hd, hidden)) * 1e-4).astype(np.float32)
        t[f"{p}.self_attn.k_proj.weight"] = (rng.standard_normal((kvh * hd, hidden)) * 1e-4).astype(np.float32)
        t[f"{p}.self_attn.v_proj.weight"] = (rng.standard_normal((kvh * hd, hidden)) * 1e-4).astype(np.float32)
        t[f"{p}.self_attn.o_proj.weight"] = (rng.standard_normal((hidden, qh * hd)) * 1e-4).astype(np.float32)
        t[f"{p}.mlp.gate_proj.weight"] = (rng.standard_normal((inter, hidden)) * 1e-4).astype(np.float32)
        t[f"{p}.mlp.up_proj.weight"] = (rng.standard_normal((inter, hidden)) * 1e-4).astype(np.float32)
        t[f"{p}.mlp.down_proj.weight"] = (rng.standard_normal((hidden, inter)) * 1e-4).astype(np.float32)
    _write_safetensors(ckpt_dir / "model.safetensors", t)
    prompt = " alpha beta gamma zeta alpha beta gamma delta alpha beta"
    return words, prompt


def test_upgrade1_tail_token_slicing_and_chunked_prefill(tmp_path: Path) -> None:
    ckpt_dir = tmp_path / "gemma2_tail"
    _build_gemma2_ckpt(ckpt_dir, vocab_size=2048, hidden=32, layers=2)

    p_full = tmp_path / "full.otplan"
    p_t1 = tmp_path / "tail1.otplan"
    p_t8 = tmp_path / "tail8.otplan"

    st_full = convert_hf_safetensors_to_otplan(
        ckpt_dir, p_full, bits=4, block_size=32, max_seq_len=96, stateful_kv=True, kv_dtype="float16", logits_tail_k=0
    )
    st_t1 = convert_hf_safetensors_to_otplan(
        ckpt_dir, p_t1, bits=4, block_size=32, max_seq_len=96, stateful_kv=True, kv_dtype="float16", logits_tail_k=1
    )
    st_t8 = convert_hf_safetensors_to_otplan(
        ckpt_dir, p_t8, bits=4, block_size=32, max_seq_len=96, stateful_kv=True, kv_dtype="float16", logits_tail_k=8
    )

    assert st_full["logits_tail_k"] == 0
    assert st_t1["logits_tail_k"] == 1
    assert st_t8["logits_tail_k"] == 8
    assert st_t8["otplan"]["arena_stats"]["arena_pooled_bytes"] < st_full["otplan"]["arena_stats"]["arena_pooled_bytes"] * 0.25
    assert st_t1["otplan"]["arena_stats"]["arena_pooled_bytes"] < st_full["otplan"]["arena_stats"]["arena_pooled_bytes"] * 0.15

    cuda_so = _compile_cuda_sim_backend(tmp_path)
    rng = np.random.default_rng(101)
    ids_long = rng.integers(0, 2048, size=(1, 20), dtype=np.int64)
    ids_spec = rng.integers(0, 2048, size=(1, 5), dtype=np.int64)
    ids_next = rng.integers(0, 2048, size=(1, 1), dtype=np.int64)

    nn.load_cuda_backend(str(cuda_so))
    try:
        with (
            OTPlanSession(p_full, device="cpu") as s_full,
            OTPlanSession(p_t1, device="cpu") as s_t1,
            OTPlanSession(p_t8, device="cpu") as s_t8,
            OTPlanSession(p_t8, device="cpu") as s_chunk_cpu,
            OTPlanSession(p_t8, device="cuda") as s_chunk_cuda,
        ):
            y_full = s_full.run_dynamic(ids_long).data
            y_t1 = s_t1.run_dynamic(ids_long).data
            y_t8 = s_t8.run_dynamic(ids_long).data
            assert y_full.shape == (1, 20, 2048)
            assert y_t1.shape == (1, 1, 2048)
            assert y_t8.shape == (1, 1, 2048)
            np.testing.assert_allclose(y_t1, y_full[:, -1:, :], rtol=1e-5, atol=1e-5)
            np.testing.assert_allclose(y_t8, y_full[:, -1:, :], rtol=1e-5, atol=1e-5)

            y_chunk_cpu = s_chunk_cpu.run_prefill_chunked(ids_long, chunk_size=6).data
            y_chunk_cuda = s_chunk_cuda.run_prefill_chunked(ids_long, chunk_size=6).data
            assert s_chunk_cpu.state_seq_len == 20
            assert s_chunk_cuda.state_seq_len == 20
            np.testing.assert_allclose(y_chunk_cpu[:, -1:, :], y_full[:, -1:, :], rtol=1e-4, atol=1e-4)
            np.testing.assert_allclose(y_chunk_cuda, y_chunk_cpu, rtol=3e-5, atol=3e-5)

            d_full = s_full.run_dynamic(ids_next).data
            d_t8 = s_t8.run_dynamic(ids_next).data
            d_chunk_cpu = s_chunk_cpu.run_dynamic(ids_next).data
            d_chunk_cuda = s_chunk_cuda.run_dynamic(ids_next).data
            np.testing.assert_allclose(d_t8, d_full, rtol=1e-5, atol=1e-5)
            np.testing.assert_allclose(d_chunk_cpu, d_full, rtol=1e-4, atol=1e-4)
            np.testing.assert_allclose(d_chunk_cuda, d_chunk_cpu, rtol=3e-5, atol=3e-5)

            s_full.reset_state()
            s_t8.reset_state()
            ys_full = s_full.run_dynamic(ids_spec).data
            ys_t8 = s_t8.run_dynamic(ids_spec).data
            assert ys_t8.shape == (1, 5, 2048)
            np.testing.assert_allclose(ys_t8, ys_full, rtol=1e-5, atol=1e-5)


    finally:
        nn.unload_cuda_backend()


def test_upgrade2_cuda_graph_decode_replay_and_gpu_inplace_sampling(tmp_path: Path) -> None:
    ckpt_dir = tmp_path / "gemma2_graph"
    _build_gemma2_ckpt(ckpt_dir, vocab_size=1024, hidden=32, layers=2)
    cuda_so = _compile_cuda_sim_backend(tmp_path)
    nn.load_cuda_backend(str(cuda_so))
    cuda_lib = ctypes.CDLL(str(cuda_so))
    cuda_lib.cuda_backend_set_uma_zero_copy.argtypes = [ctypes.c_int]
    cuda_lib.cuda_backend_reset_stats.argtypes = []
    cuda_lib.cuda_backend_d2h_bytes.restype = ctypes.c_size_t
    cuda_lib.cuda_backend_d2h_transfers.restype = ctypes.c_size_t
    cuda_lib.cuda_backend_set_uma_zero_copy(0)

    for kv_dt in ("float32", "float16", "int8"):
        plan_p = tmp_path / f"m_{kv_dt}.otplan"
        convert_hf_safetensors_to_otplan(
            ckpt_dir, plan_p, bits=4, block_size=32, max_seq_len=64, stateful_kv=True, kv_dtype=kv_dt, logits_tail_k=8
        )
        rng = np.random.default_rng(202)
        prefill_ids = rng.integers(0, 1024, size=(1, 9), dtype=np.int64)
        dec_tokens = rng.integers(0, 1024, size=(6, 1, 1), dtype=np.int64)

        with (
            OTPlanSession(plan_p, device="cpu") as s_cpu,
            OTPlanSession(plan_p, device="cuda") as s_cuda,
        ):
            assert s_cuda.cuda_graph_captured is False
            assert s_cuda.cuda_graph_launches == 0
            p_cpu = s_cpu.run_dynamic(prefill_ids).data
            p_cuda = s_cuda.run_dynamic(prefill_ids).data
            assert s_cuda.cuda_graph_captured is False
            np.testing.assert_allclose(p_cuda, p_cpu, rtol=1e-4, atol=1e-4)

            for step_idx in range(6):
                d_cpu = s_cpu.run_dynamic(dec_tokens[step_idx]).data
                d_cuda = s_cuda.run_dynamic(dec_tokens[step_idx]).data
                assert s_cuda.cuda_graph_captured is True
                assert s_cuda.cuda_graph_launches == step_idx + 1
                np.testing.assert_allclose(d_cuda, d_cpu, rtol=1e-4, atol=1e-4)

            s_cpu.reset_state()
            s_cuda.reset_state()
            s_cpu.run_dynamic(prefill_ids)
            s_cuda.run_dynamic(prefill_ids)
            launches_before = s_cuda.cuda_graph_launches
            cuda_lib.cuda_backend_reset_stats()

            hist = list(prefill_ids.reshape(-1))
            cur_tok = int(dec_tokens[0, 0, 0])
            for step_idx in range(5):
                u_val = np.array([0.23 + 0.11 * step_idx], dtype=np.float32)
                t_cpu = s_cpu.step_decode_sample(
                    [cur_tok],
                    history_ids=hist,
                    top_k=12,
                    temperature=0.75,
                    top_p=0.88,
                    min_p=0.05,
                    repetition_penalty=1.12,
                    presence_penalty=0.15,
                    frequency_penalty=0.08,
                    rng_uniform=u_val,
                )
                t_cuda = s_cuda.step_decode_sample(
                    [cur_tok],
                    history_ids=hist,
                    top_k=12,
                    temperature=0.75,
                    top_p=0.88,
                    min_p=0.05,
                    repetition_penalty=1.12,
                    presence_penalty=0.15,
                    frequency_penalty=0.08,
                    rng_uniform=u_val,
                )
                assert int(t_cuda[0]) == int(t_cpu[0])
                hist.append(int(t_cuda[0]))
                cur_tok = int(t_cuda[0])

            assert s_cuda.cuda_graph_launches == launches_before + 5
            d2h_total = int(cuda_lib.cuda_backend_d2h_bytes())
            assert d2h_total == 5 * 8
            assert int(cuda_lib.cuda_backend_d2h_transfers()) == 5
    nn.unload_cuda_backend()


def test_upgrade3_vectorized_int4_dp4a_and_trt_dual_abi_plugins(tmp_path: Path) -> None:
    plugin_src = generate_trt_llm_plugins_source(plugin_namespace="")
    assert "//" not in plugin_src
    assert "/*" not in plugin_src
    assert "ot_trt_dp4a_s8" in plugin_src
    assert "ot_trt_matmul_nbits_dp4a_warp_kernel" in plugin_src
    assert "ot_trt_matmul_nbits_wmma_tc_kernel" in plugin_src
    assert "sm_qi8_pack" in plugin_src

    cuda_so = _compile_cuda_sim_backend(tmp_path)
    rng = np.random.default_rng(303)
    M, K, N, blk = 2, 128, 16, 32
    n_blks = K // blk
    a_np = rng.standard_normal((1, M, K)).astype(np.float32)
    q4_np = rng.integers(0, 256, size=(N, n_blks, blk // 2), dtype=np.uint8)
    sc_np = (np.abs(rng.standard_normal((N, n_blks))).astype(np.float32) * 0.04 + 0.01)
    zp4_np = rng.integers(0, 256, size=(N, (n_blks + 1) // 2), dtype=np.uint8)
    bias_np = (rng.standard_normal((N,)) * 0.1).astype(np.float32)

    op_w4a8 = MatMulNBits(["a", "b", "s", "zp", "bias"], ["y"], K=K, N=N, bits=4, block_size=blk, accuracy_level=4)
    ref_w4a8 = op_w4a8.forward(
        Tensor(*a_np.shape, dtype="float32", data=a_np),
        Tensor(*q4_np.shape, dtype="uint8", data=q4_np),
        Tensor(*sc_np.shape, dtype="float32", data=sc_np),
        Tensor(*zp4_np.shape, dtype="uint8", data=zp4_np),
        None,
        Tensor(*bias_np.shape, dtype="float32", data=bias_np),
    )["tensor"].data

    cuda_cdll = ctypes.CDLL(str(cuda_so))

    class _CTensor(ctypes.Structure):
        _fields_ = [
            ("data", ctypes.c_void_p),
            ("shape", ctypes.POINTER(ctypes.c_int)),
            ("ndim", ctypes.c_int),
            ("size", ctypes.c_size_t),
            ("dtype", ctypes.c_int),
        ]

    keep_shapes = []

    def _mk_ct(arr: np.ndarray, dt_code: int) -> _CTensor:
        sh_arr = (ctypes.c_int * arr.ndim)(*[int(d) for d in arr.shape])
        keep_shapes.append(sh_arr)
        ct = _CTensor()
        ct.data = arr.ctypes.data
        ct.shape = ctypes.cast(sh_arr, ctypes.POINTER(ctypes.c_int))
        ct.ndim = arr.ndim
        ct.size = int(arr.size)
        ct.dtype = dt_code
        return ct

    out_cuda = np.zeros((1, M, N), dtype=np.float32)
    ct_a = _mk_ct(a_np, 4)
    ct_b = _mk_ct(q4_np, 8)
    ct_sc = _mk_ct(sc_np, 4)
    ct_zp = _mk_ct(zp4_np, 8)
    ct_bias = _mk_ct(bias_np, 4)
    ct_y = _mk_ct(out_cuda, 4)
    cuda_cdll.matmul_nbits_int8_forward(
        ctypes.byref(ct_a),
        ctypes.byref(ct_b),
        ctypes.byref(ct_sc),
        ctypes.byref(ct_zp),
        ctypes.byref(ct_bias),
        ctypes.byref(ct_y),
        K,
        N,
        blk,
        4,
    )
    np.testing.assert_allclose(out_cuda, ref_w4a8, rtol=1e-5, atol=1e-5)

    for trt_major in (8, 10):
        abi_dir = tmp_path / f"trt_p10_v{trt_major}"
        inc_dir = abi_dir / "include"
        src_dir = abi_dir / "src"
        inc_dir.mkdir(parents=True)
        src_dir.mkdir(parents=True)
        _write_synthetic_trt_cuda_headers(inc_dir, trt_major=trt_major)
        mock_so = _write_synthetic_trt_runtime_lib(src_dir, inc_dir)

        plug_cu = src_dir / "ot_trt_llm_plugins.cu"
        plug_cu.write_text(plugin_src, encoding="utf-8")
        plug_so = abi_dir / f"libot_trt_llm_plugins_p10_v{trt_major}.so"
        subprocess.run(
            [
                "g++",
                "-x",
                "c++",
                "-std=c++20",
                "-O2",
                "-fPIC",
                "-shared",
                "-Wall",
                "-Wextra",
                "-Werror",
                f"-I{inc_dir}",
                str(plug_cu),
                "-x",
                "none",
                str(mock_so),
                "-o",
                str(plug_so),
            ],
            check=True,
        )

        harness_cpp = src_dir / "plugin_direct_harness.cpp"
        harness_cpp.write_text(
            r"""#if defined(__GNUC__)
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#endif
#include <NvInfer.h>
#include <cstdint>
#include <cstring>
#include <vector>

extern "C" bool initLibOtTrtPlugins(void* logger, const char* libNamespace);

extern "C" int run_nbits_plugin_test(
    int32_t K, int32_t N, int32_t blk, int32_t bits, int32_t act_quant, int32_t M,
    const float* a, const uint8_t* q, const float* sc, const uint8_t* zp, const float* bias, float* y
) {
    initLibOtTrtPlugins(nullptr, "");
    auto* reg = nvinfer1::getPluginRegistry();
    auto* cr = reg->getPluginCreator("MatMulNBits", "1", "");
    if (!cr) return 10;
    std::vector<nvinfer1::PluginField> flds = {
        {"K", &K, nvinfer1::PluginFieldType::kINT32, 1},
        {"N", &N, nvinfer1::PluginFieldType::kINT32, 1},
        {"block_size", &blk, nvinfer1::PluginFieldType::kINT32, 1},
        {"bits", &bits, nvinfer1::PluginFieldType::kINT32, 1},
        {"act_quant", &act_quant, nvinfer1::PluginFieldType::kINT32, 1},
    };
    nvinfer1::PluginFieldCollection fc{(int32_t)flds.size(), flds.data()};
    auto* base = cr->createPlugin("nb_test", &fc);
    if (!base) return 11;
    size_t ssz = base->getSerializationSize();
    std::vector<uint8_t> sbuf(ssz);
    base->serialize(sbuf.data());
    base->destroy();
    auto* dbase = cr->deserializePlugin("nb_test_d", sbuf.data(), sbuf.size());
    if (!dbase) return 12;
    auto* plug = static_cast<nvinfer1::IPluginV2DynamicExt*>(dbase);

    int nb_in = 5;
    nvinfer1::DynamicPluginTensorDesc din[5]{};
    nvinfer1::DynamicPluginTensorDesc dout[1]{};
    plug->configurePlugin(din, nb_in, dout, 1);

    nvinfer1::PluginTensorDesc in_desc[5]{};
    in_desc[0].dims.nbDims = 3; in_desc[0].dims.d[0] = 1; in_desc[0].dims.d[1] = M; in_desc[0].dims.d[2] = K;
    in_desc[0].type = nvinfer1::DataType::kFLOAT; in_desc[0].format = nvinfer1::TensorFormat::kLINEAR;
    in_desc[1].dims.nbDims = 2; in_desc[1].dims.d[0] = N; in_desc[1].dims.d[1] = K / 2;
    in_desc[1].type = nvinfer1::DataType::kUINT8; in_desc[1].format = nvinfer1::TensorFormat::kLINEAR;
    in_desc[2].dims.nbDims = 2; in_desc[2].dims.d[0] = N; in_desc[2].dims.d[1] = (K + blk - 1) / blk;
    in_desc[2].type = nvinfer1::DataType::kFLOAT; in_desc[2].format = nvinfer1::TensorFormat::kLINEAR;
    in_desc[3].dims.nbDims = 2; in_desc[3].dims.d[0] = N; in_desc[3].dims.d[1] = ((K + blk - 1) / blk + 1) / 2;
    in_desc[3].type = nvinfer1::DataType::kUINT8; in_desc[3].format = nvinfer1::TensorFormat::kLINEAR;
    in_desc[4].dims.nbDims = 1; in_desc[4].dims.d[0] = N;
    in_desc[4].type = nvinfer1::DataType::kFLOAT; in_desc[4].format = nvinfer1::TensorFormat::kLINEAR;

    nvinfer1::PluginTensorDesc out_desc[1]{};
    out_desc[0].dims.nbDims = 3; out_desc[0].dims.d[0] = 1; out_desc[0].dims.d[1] = M; out_desc[0].dims.d[2] = N;
    out_desc[0].type = nvinfer1::DataType::kFLOAT; out_desc[0].format = nvinfer1::TensorFormat::kLINEAR;

    const void* ins[5] = {a, q, sc, zp, bias};
    void* outs[1] = {y};
    int rc = plug->enqueue(in_desc, out_desc, ins, outs, nullptr, nullptr);
    plug->destroy();
    return rc;
}
""",
            encoding="utf-8",
        )
        harness_so = abi_dir / f"libharness_v{trt_major}.so"
        subprocess.run(
            [
                "g++",
                "-std=c++20",
                "-O2",
                "-fPIC",
                "-shared",
                "-Wall",
                "-Wextra",
                "-Werror",
                f"-I{inc_dir}",
                str(harness_cpp),
                str(mock_so),
                str(plug_so),
                "-o",
                str(harness_so),
            ],
            check=True,
        )

        child_py = abi_dir / "run_child_p10.py"
        child_py.write_text(
            r"""import ctypes
import sys
import numpy as np

repo_root, mock_p, plug_p, harn_p = sys.argv[1:5]
sys.path.insert(0, repo_root)
import nn
from nn import Tensor
from nn.llm_ops import MatMulNBits

ctypes.CDLL(mock_p, mode=ctypes.RTLD_GLOBAL)
ctypes.CDLL(plug_p, mode=ctypes.RTLD_GLOBAL)
h = ctypes.CDLL(harn_p)
h.run_nbits_plugin_test.argtypes = [
    ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
]
h.run_nbits_plugin_test.restype = ctypes.c_int

rng = np.random.default_rng(404)
M, K, N, blk = 3, 64, 24, 32
nb = K // blk
a = rng.standard_normal((1, M, K)).astype(np.float32)
q4 = rng.integers(0, 256, size=(N, nb, blk // 2), dtype=np.uint8)
sc = (np.abs(rng.standard_normal((N, nb))).astype(np.float32) * 0.05 + 0.01)
zp4 = rng.integers(0, 256, size=(N, (nb + 1) // 2), dtype=np.uint8)
bias = (rng.standard_normal((N,)) * 0.1).astype(np.float32)

for act_q, acc_lvl in ((0, 0), (1, 4)):
    ref = MatMulNBits(["a", "b", "s", "zp", "", "bias"], ["y"], K=K, N=N, bits=4, block_size=blk, accuracy_level=acc_lvl).forward(
        Tensor(*a.shape, dtype="float32", data=a),
        Tensor(*q4.shape, dtype="uint8", data=q4),
        Tensor(*sc.shape, dtype="float32", data=sc),
        Tensor(*zp4.shape, dtype="uint8", data=zp4),
        None,
        Tensor(*bias.shape, dtype="float32", data=bias),
    )["tensor"].data
    y = np.zeros_like(ref)
    rc = h.run_nbits_plugin_test(
        K, N, blk, 4, act_q, M,
        a.ctypes.data, q4.ctypes.data, sc.ctypes.data, zp4.ctypes.data, bias.ctypes.data, y.ctypes.data
    )
    assert rc == 0
    np.testing.assert_allclose(y, ref, rtol=1e-5, atol=1e-5)

q8 = rng.integers(0, 256, size=(N, nb, blk), dtype=np.uint8)
zp8 = rng.integers(100, 156, size=(N, nb), dtype=np.uint8)
ref8 = MatMulNBits(["a", "b", "s", "zp", "", "bias"], ["y"], K=K, N=N, bits=8, block_size=blk, accuracy_level=4).forward(
    Tensor(*a.shape, dtype="float32", data=a),
    Tensor(*q8.shape, dtype="uint8", data=q8),
    Tensor(*sc.shape, dtype="float32", data=sc),
    Tensor(*zp8.shape, dtype="uint8", data=zp8),
    None,
    Tensor(*bias.shape, dtype="float32", data=bias),
)["tensor"].data
y8 = np.zeros_like(ref8)
rc8 = h.run_nbits_plugin_test(
    K, N, blk, 8, 1, M,
    a.ctypes.data, q8.ctypes.data, sc.ctypes.data, zp8.ctypes.data, bias.ctypes.data, y8.ctypes.data
)
assert rc8 == 0
np.testing.assert_allclose(y8, ref8, rtol=1e-5, atol=1e-5)
""",
            encoding="utf-8",
        )
        subprocess.run(
            [sys.executable, str(child_py), str(REPO_ROOT), str(mock_so), str(plug_so), str(harness_so)],
            check=True,
        )


def test_upgrade4_speculative_ngram_rollback_and_attention_sink_cli(tmp_path: Path) -> None:
    ckpt_g2 = tmp_path / "gemma2_kv"
    _build_gemma2_ckpt(ckpt_g2, vocab_size=512, hidden=32, layers=2)
    cuda_so = _compile_cuda_sim_backend(tmp_path)
    nn.load_cuda_backend(str(cuda_so))

    for kv_dt in ("float16", "int8"):
        plan_kv = tmp_path / f"kv_ops_{kv_dt}.otplan"
        convert_hf_safetensors_to_otplan(
            ckpt_g2, plan_kv, bits=4, block_size=32, max_seq_len=40, stateful_kv=True, kv_dtype=kv_dt, logits_tail_k=8
        )
        rng = np.random.default_rng(505)
        pre_ids = rng.integers(0, 512, size=(1, 10), dtype=np.int64)
        spec_try = rng.integers(0, 512, size=(1, 4), dtype=np.int64)
        good_next = rng.integers(0, 512, size=(1, 1), dtype=np.int64)

        for sess_kwargs in ({"device": "cpu"}, {"device": "cuda"}):
            with (
                OTPlanSession(plan_kv, **sess_kwargs) as s_roll,
                OTPlanSession(plan_kv, **sess_kwargs) as s_clean,
            ):
                s_roll.run_dynamic(pre_ids)
                s_clean.run_dynamic(pre_ids)

                s_roll.run_dynamic(spec_try)
                assert s_roll.state_seq_len == 14
                s_roll.set_state_seq_len(12)
                assert s_roll.state_seq_len == 12
                y_after_roll = s_roll.run_dynamic(good_next).data

                s_clean.run_dynamic(spec_try[:, :2])
                assert s_clean.state_seq_len == 12
                y_clean = s_clean.run_dynamic(good_next).data
                np.testing.assert_allclose(y_after_roll, y_clean, rtol=1e-6, atol=1e-6)

        long_ids = rng.integers(0, 512, size=(1, 30), dtype=np.int64)
        probe_tok = rng.integers(0, 512, size=(1, 1), dtype=np.int64)
        with (
            OTPlanSession(plan_kv, device="cpu") as s_ev_cpu,
            OTPlanSession(plan_kv, device="cuda") as s_ev_cuda,
        ):
            s_ev_cpu.run_dynamic(long_ids)
            s_ev_cuda.run_dynamic(long_ids)
            assert s_ev_cpu.state_seq_len == 30
            assert s_ev_cuda.state_seq_len == 30

            s_ev_cpu.evict_kv_window(sink_tokens=4, keep_recent=12)
            s_ev_cuda.evict_kv_window(sink_tokens=4, keep_recent=12)
            assert s_ev_cpu.state_seq_len == 16
            assert s_ev_cuda.state_seq_len == 16

            y_ev_cpu = s_ev_cpu.run_dynamic(probe_tok).data
            y_ev_cuda = s_ev_cuda.run_dynamic(probe_tok).data
            assert np.all(np.isfinite(y_ev_cpu))
            np.testing.assert_allclose(y_ev_cuda, y_ev_cpu, rtol=1e-5, atol=1e-5)

    cyc_ckpt = tmp_path / "qwen3_cyclic"
    _, spec_prompt = _build_qwen3_cyclic_bundle(cyc_ckpt)
    bundle_dir = tmp_path / "bundle_qwen3"
    subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "tools" / "llm_toolkit.py"),
            "export-hf-bundle",
            "--model-dir",
            str(cyc_ckpt),
            "--output-dir",
            str(bundle_dir),
            "--bits",
            "8",
            "--block-size",
            "32",
            "--max-seq-len",
            "64",
            "--kv-dtype",
            "int8",
            "--logits-tail-k",
            "8",
        ],
        check=True,
    )

    chat_bin = tmp_path / "otplan_chat_p10"
    subprocess.run(
        [
            "g++",
            "-std=c++20",
            "-O3",
            "-Wall",
            "-Wextra",
            "-Werror",
            f"-I{REPO_ROOT / 'c_runtime'}",
            str(REPO_ROOT / "c_runtime" / "otplan_chat_cli.cpp"),
            "-ldl",
            "-o",
            str(chat_bin),
        ],
        check=True,
    )

    cpu_so = REPO_ROOT / "tensor_ops.so"
    assert cpu_so.exists()

    for backend_so, extra_flags in ((cpu_so, []), (cuda_so, ["--uma"])):
        base_cmd = [
            str(chat_bin),
            "--bundle-dir",
            str(bundle_dir),
            "--backend",
            str(backend_so),
            *extra_flags,
            "--system",
            "You are helpful.",
            "--prompt",
            spec_prompt,
            "--max-new-tokens",
            "16",
            "--temp",
            "0.0",
            "--top-k",
            "1",
            "--rep-penalty",
            "1.0",
            "--quiet",
            "--json-stats",
        ]
        res_base = subprocess.run([*base_cmd, "--spec-k", "0"], capture_output=True, text=True, check=True)
        res_spec = subprocess.run([*base_cmd, "--spec-k", "4"], capture_output=True, text=True, check=True)

        assert res_spec.stdout == res_base.stdout
        assert "alpha beta gamma delta" in res_spec.stdout
        st_base = json.loads(res_base.stderr.strip().splitlines()[-1])
        st_spec = json.loads(res_spec.stderr.strip().splitlines()[-1])
        assert st_spec["generated_tokens"] == 16
        assert st_spec["spec_drafted"] >= 8
        assert st_spec["spec_accepted"] >= 6
        assert st_spec["forward_passes"] < st_base["forward_passes"]
        if extra_flags:
            assert st_base["cuda_graph_launches"] >= 14

        multi_cmd = [
            str(chat_bin),
            "--bundle-dir",
            str(bundle_dir),
            "--backend",
            str(backend_so),
            *extra_flags,
            "--system",
            "You are helpful.",
            "--prefill-chunk",
            "8",
            "--spec-k",
            "3",
            "--sink-tokens",
            "4",
            "--sliding-keep",
            "18",
            "--max-new-tokens",
            "14",
            "--temp",
            "0.0",
            "--top-k",
            "1",
            "--rep-penalty",
            "1.0",
            "--quiet",
            "--json-stats",
            "--prompt",
            spec_prompt,
            "--prompt",
            spec_prompt,
            "--prompt",
            spec_prompt,
            "--prompt",
            spec_prompt,
        ]
        res_multi = subprocess.run(multi_cmd, capture_output=True, text=True, check=True)
        stat_lines = [json.loads(line) for line in res_multi.stderr.strip().splitlines() if line.strip().startswith("{")]
        assert len(stat_lines) == 4
        assert stat_lines[0]["prefill_chunks"] >= 2
        total_evictions = sum(s["kv_evictions"] for s in stat_lines)
        assert total_evictions >= 2
        for s in stat_lines:
            assert s["generated_tokens"] == 14
            assert s["kv_seq_len"] <= 64

    nn.unload_cuda_backend()
