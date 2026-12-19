from __future__ import annotations

import ctypes
import json
from pathlib import Path
import struct
import subprocess
import sys

import numpy as np
import pytest

import nn
from nn import Tensor
from nn.hf_converter import (
    convert_hf_safetensors_to_otplan,
    convert_hf_tokenizer_json_to_otbpe,
    pack_awq_linear_tensors,
    pack_gptq_linear_tensors,
    unpack_awq_linear_to_nbits,
    unpack_gptq_linear_to_nbits,
)
from nn.json_grammar import JsonSchemaConstraint
from nn.llm_ops import MatMulNBits
from nn.llm_tools import (
    dequantize_weights_nbits,
    dequantize_weights_q4_k,
    pack_weights_nbits,
    pack_weights_q4_k,
)
from nn.otplan import OTPlanSession
from nn.trt_plugin_template import generate_trt_llm_plugins_source
from nn.vlm_quant_tools import BPETokenizer
from tests.test_phase9_four_bottlenecks import (
    _write_synthetic_trt_cuda_headers,
    _write_synthetic_trt_runtime_lib,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
_CACHED_CUDA_SO: Path | None = None


def _compile_cuda_sim_backend(out_dir: Path) -> Path:
    global _CACHED_CUDA_SO
    if _CACHED_CUDA_SO is not None and _CACHED_CUDA_SO.exists():
        return _CACHED_CUDA_SO
    so_path = out_dir / "tensor_ops_cuda_p11.so"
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


class _CTensor(ctypes.Structure):
    _fields_ = [
        ("data", ctypes.c_void_p),
        ("shape", ctypes.POINTER(ctypes.c_int)),
        ("ndim", ctypes.c_int),
        ("size", ctypes.c_size_t),
        ("dtype", ctypes.c_int),
    ]


def _mk_ctensor(arr: np.ndarray, dt_code: int, keep: list) -> _CTensor:
    sh = (ctypes.c_int * arr.ndim)(*[int(d) for d in arr.shape])
    keep.append(sh)
    ct = _CTensor()
    ct.data = arr.ctypes.data
    ct.shape = ctypes.cast(sh, ctypes.POINTER(ctypes.c_int))
    ct.ndim = arr.ndim
    ct.size = int(arr.size)
    ct.dtype = dt_code
    return ct


def _write_safetensors_multi_dtype(path: Path, tensors: dict[str, np.ndarray]) -> None:
    dt_map = {
        np.dtype(np.float32): "F32",
        np.dtype(np.float16): "F16",
        np.dtype(np.int32): "I32",
        np.dtype(np.int64): "I64",
        np.dtype(np.uint8): "U8",
        np.dtype(np.int8): "I8",
    }
    header: dict[str, object] = {}
    blobs: list[bytes] = []
    offset = 0
    for name, arr in tensors.items():
        c_arr = np.ascontiguousarray(arr)
        dt_str = dt_map[c_arr.dtype]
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


def _sqnr_db(ref: np.ndarray, approx: np.ndarray) -> float:
    r = ref.astype(np.float64)
    e = r - approx.astype(np.float64)
    p_sig = float(np.sum(r * r))
    p_err = float(np.sum(e * e))
    if p_err <= 1e-30:
        return 99.0
    return float(10.0 * np.log10(p_sig / p_err))


def _build_gpt2_byte_unicode() -> tuple[dict[int, str], dict[str, int]]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(0xA1, 0xAC + 1))
        + list(range(0xAE, 0xFF + 1))
    )
    cs = list(bs)
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    b2u = {b: chr(c) for b, c in zip(bs, cs)}
    u2b = {chr(c): b for b, c in zip(bs, cs)}
    return b2u, u2b


def _build_json_qwen3_checkpoint(ckpt_dir: Path) -> tuple[BPETokenizer, dict[str, int]]:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    b2u, _ = _build_gpt2_byte_unicode()

    vocab_list: list[str] = [
        "<pad>",
        "<|im_start|>",
        "<|im_end|>",
    ]
    seen = set(vocab_list)
    for b in range(256):
        ch = b2u[b]
        if ch not in seen:
            vocab_list.append(ch)
            seen.add(ch)

    merges: list[str] = []

    def _add_word(raw_bytes: bytes) -> str:
        syms = [b2u[b] for b in raw_bytes]
        cur = syms[0]
        for nxt in syms[1:]:
            merged = cur + nxt
            pair = f"{cur} {nxt}"
            if merged not in seen:
                vocab_list.append(merged)
                seen.add(merged)
                merges.append(pair)
            cur = merged
        return cur

    for s in [
        "system",
        "user",
        "assistant",
        '{"',
        '":',
        '":"',
        '","',
        ',"',
        '"}',
        "name",
        "role",
        "score",
        "active",
        "tags",
        "orin",
        "x86",
        "edge",
        "true",
        "false",
        "null",
        "42",
        "98.5",
        '["',
        '"]',
    ]:
        _add_word(s.encode("utf-8"))

    zh_bytes = "端侧".encode("utf-8")
    _add_word(zh_bytes[:4])
    _add_word(zh_bytes[4:])

    vocab_map = {tok: idx for idx, tok in enumerate(vocab_list)}
    tok_json = {
        "model": {
            "type": "BPE",
            "vocab": vocab_map,
            "merges": merges,
        },
        "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": False},
        "decoder": {"type": "ByteLevel"},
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

    vocab_size = len(vocab_list)
    hidden = 32
    inter = 64
    qh, kvh, hd = 4, 2, 8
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

    rng = np.random.default_rng(202611)
    embed = (rng.standard_normal((vocab_size, hidden)) * 0.01).astype(np.float32)
    lm_head = (rng.standard_normal((vocab_size, hidden)) * 0.01).astype(np.float32)
    embed[:, 0] = 1.0

    zh_part1 = "".join(b2u[b] for b in zh_bytes[:4])
    zh_part2 = "".join(b2u[b] for b in zh_bytes[4:])

    static_priors = [
        ('{"', 5.2),
        (',"', 5.1),
        ('","', 5.0),
        ('"]', 4.9),
        (b2u[ord("}")], 4.8),
        ('":"', 4.7),
        ('":', 4.6),
        ('["', 4.5),
        ("name", 4.4),
        ("role", 4.3),
        ("score", 4.2),
        ("active", 4.1),
        ("tags", 4.0),
        ("false", 3.1),
        ("orin", 3.9),
        ("42", 3.8),
        ("true", 3.7),
        ("edge", 3.6),
        ("x86", 3.5),
        (zh_part1, 3.4),
        (zh_part2, 3.3),
    ]
    for tok_s, val in static_priors:
        if tok_s in vocab_map:
            lm_head[vocab_map[tok_s], 0] = val

    chain = [
        ("name", '":"', 1),
        ('":"', zh_part1, 2),
        (zh_part1, zh_part2, 3),
        (zh_part2, '","', 4),
        ("role", '":', 5),
        ("orin", '",', 0),
        ("42", ',"', 6),
        ("true", ',"', 7),
        ("tags", '":', 8),
        ('["', "edge", 9),
        ("edge", '","', 10),
        ('","', "x86", 12),
        ("x86", '"]', 11),
    ]
    for src_t, dst_t, dim_i in chain:
        if dim_i > 0 and src_t in vocab_map and dst_t in vocab_map:
            embed[vocab_map[src_t], dim_i] = 3.0
            lm_head[vocab_map[dst_t], dim_i] = 14.0
    embed[vocab_map["role"], 5] = 3.0
    lm_head[vocab_map['":"'], 5] = 14.0
    lm_head[vocab_map['":'], 5] = -5.0
    embed[vocab_map['":"'], 2] = 3.0
    lm_head[vocab_map["orin"], 2] = 13.5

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
        t[f"{p}.self_attn.q_proj.weight"] = (rng.standard_normal((qh * hd, hidden)) * 1e-3).astype(np.float32)
        t[f"{p}.self_attn.k_proj.weight"] = (rng.standard_normal((kvh * hd, hidden)) * 1e-3).astype(np.float32)
        t[f"{p}.self_attn.v_proj.weight"] = (rng.standard_normal((kvh * hd, hidden)) * 1e-3).astype(np.float32)
        t[f"{p}.self_attn.o_proj.weight"] = (rng.standard_normal((hidden, qh * hd)) * 1e-3).astype(np.float32)
        t[f"{p}.mlp.gate_proj.weight"] = (rng.standard_normal((inter, hidden)) * 1e-3).astype(np.float32)
        t[f"{p}.mlp.up_proj.weight"] = (rng.standard_normal((inter, hidden)) * 1e-3).astype(np.float32)
        t[f"{p}.mlp.down_proj.weight"] = (rng.standard_normal((hidden, inter)) * 1e-3).astype(np.float32)
    _write_safetensors_multi_dtype(ckpt_dir / "model.safetensors", t)
    otbpe_p = ckpt_dir / "tok.otbpe"
    convert_hf_tokenizer_json_to_otbpe(ckpt_dir, otbpe_p)
    tok = BPETokenizer(otbpe_p)
    return tok, vocab_map


def test_upgrade1_q4k_superblock_sqnr_and_cpu_cuda_parity(tmp_path: Path) -> None:
    rng = np.random.default_rng(1101)
    K, N = 512, 32
    w_kn = rng.standard_normal((K, N)).astype(np.float32) * 0.08
    for sup in range(K // 256):
        hot_sb = (sup * 3 + 1) % 8
        r0 = sup * 256 + hot_sb * 32
        w_kn[r0 : r0 + 32, :] *= 7.5
        w_kn[r0 : r0 + 32, :] += 0.35

    bq_q4k, sc_q4k = pack_weights_q4_k(w_kn)
    assert bq_q4k.dtype == np.uint8 and bq_q4k.shape == (N, K // 256, 128)
    assert sc_q4k.dtype == np.uint8 and sc_q4k.shape == (N, K // 256, 16)
    bpw = float((bq_q4k.nbytes + sc_q4k.nbytes) * 8) / float(K * N)
    assert abs(bpw - 4.50) < 1e-9

    w_deq_q4k = dequantize_weights_q4_k(bq_q4k, sc_q4k, K=K, N=N)
    w_deq_auto = dequantize_weights_nbits(bq_q4k, sc_q4k, None, K=K, N=N, block_size=256, bits=4)
    np.testing.assert_array_equal(w_deq_q4k, w_deq_auto)

    bq_std256, sc_std256, zp_std256 = pack_weights_nbits(w_kn, block_size=256, bits=4, symmetric=False)
    w_deq_std256 = dequantize_weights_nbits(bq_std256, sc_std256, zp_std256, K=K, N=N, block_size=256, bits=4)
    sqnr_q4k = _sqnr_db(w_kn, w_deq_q4k)
    sqnr_std256 = _sqnr_db(w_kn, w_deq_std256)
    assert sqnr_q4k > 20.0
    assert (sqnr_q4k - sqnr_std256) > 6.0

    cuda_so = _compile_cuda_sim_backend(tmp_path)
    cuda_cdll = ctypes.CDLL(str(cuda_so))

    for k_test in (512, 320):
        w_cur = rng.standard_normal((k_test, 24)).astype(np.float32) * 0.12
        bq, sc = pack_weights_q4_k(w_cur)
        w_ref = dequantize_weights_q4_k(bq, sc, K=k_test, N=24)
        a_in = np.ascontiguousarray(rng.standard_normal((2, 3, k_test)).astype(np.float32))
        bias = np.ascontiguousarray((rng.standard_normal((24,)) * 0.05).astype(np.float32))
        y_ref = a_in @ w_ref + bias

        op_f32 = MatMulNBits(["a", "b", "s", "", "", "bias"], ["y"], K=k_test, N=24, block_size=256, bits=4, act_quant=0)
        y_cpu_f32 = op_f32.forward(
            Tensor(*a_in.shape, dtype="float32", data=a_in),
            Tensor(*bq.shape, dtype="uint8", data=bq),
            Tensor(*sc.shape, dtype="uint8", data=sc),
            None,
            None,
            Tensor(*bias.shape, dtype="float32", data=bias),
        )["tensor"].data
        np.testing.assert_allclose(y_cpu_f32, y_ref, rtol=1e-5, atol=1e-5)

        op_i8 = MatMulNBits(["a", "b", "s", "", "", "bias"], ["y"], K=k_test, N=24, block_size=256, bits=4, act_quant=1)
        y_cpu_i8 = op_i8.forward(
            Tensor(*a_in.shape, dtype="float32", data=a_in),
            Tensor(*bq.shape, dtype="uint8", data=bq),
            Tensor(*sc.shape, dtype="uint8", data=sc),
            None,
            None,
            Tensor(*bias.shape, dtype="float32", data=bias),
        )["tensor"].data
        cos = float(np.sum(y_cpu_i8 * y_ref) / (np.linalg.norm(y_cpu_i8) * np.linalg.norm(y_ref)))
        assert cos > 0.9995

        keep: list = []
        y_cuda_f32 = np.zeros_like(y_cpu_f32)
        y_cuda_i8 = np.zeros_like(y_cpu_i8)
        ct_a = _mk_ctensor(a_in, 4, keep)
        ct_bq = _mk_ctensor(bq, 8, keep)
        ct_sc = _mk_ctensor(sc, 8, keep)
        ct_bias = _mk_ctensor(bias, 4, keep)
        ct_yf = _mk_ctensor(y_cuda_f32, 4, keep)
        ct_yi = _mk_ctensor(y_cuda_i8, 4, keep)

        cuda_cdll.matmul_nbits_forward(
            ctypes.byref(ct_a),
            ctypes.byref(ct_bq),
            ctypes.byref(ct_sc),
            None,
            ctypes.byref(ct_bias),
            ctypes.byref(ct_yf),
            k_test,
            24,
            256,
            4,
        )
        np.testing.assert_allclose(y_cuda_f32, y_cpu_f32, rtol=1e-5, atol=1e-5)

        cuda_cdll.matmul_nbits_int8_forward(
            ctypes.byref(ct_a),
            ctypes.byref(ct_bq),
            ctypes.byref(ct_sc),
            None,
            ctypes.byref(ct_bias),
            ctypes.byref(ct_yi),
            k_test,
            24,
            256,
            4,
        )
        np.testing.assert_allclose(y_cuda_i8, y_cpu_i8, rtol=1e-5, atol=1e-5)


def test_upgrade1_hf_awq_and_gptq_direct_safetensors_streaming(tmp_path: Path) -> None:
    rng = np.random.default_rng(1102)
    K, N, G = 64, 32, 32
    w_kn = (rng.standard_normal((K, N)) * 0.1).astype(np.float32)

    awq_d = pack_awq_linear_tensors(w_kn, group_size=G)
    assert awq_d["qweight"].shape == (K, N // 8) and awq_d["qweight"].dtype == np.int32
    assert awq_d["qzeros"].shape == (K // G, N // 8) and awq_d["qzeros"].dtype == np.int32
    assert awq_d["scales"].shape == (K // G, N) and awq_d["scales"].dtype == np.float16
    bq_awq, sc_awq, zp_awq, k_a, n_a, g_a = unpack_awq_linear_to_nbits(
        awq_d["qweight"], awq_d["qzeros"], awq_d["scales"]
    )
    assert (k_a, n_a, g_a) == (K, N, G)
    w_awq_rec = dequantize_weights_nbits(bq_awq, sc_awq, zp_awq, K=K, N=N, block_size=G, bits=4)
    assert _sqnr_db(w_kn, w_awq_rec) > 20.0

    gptq_d = pack_gptq_linear_tensors(w_kn, group_size=G, desc_act=False)
    assert gptq_d["qweight"].shape == (K // 8, N) and gptq_d["qweight"].dtype == np.int32
    bq_g, sc_g, zp_g, k_g, n_g, blk_g, sc_dt_g = unpack_gptq_linear_to_nbits(
        gptq_d["qweight"], gptq_d["qzeros"], gptq_d["scales"], gptq_d["g_idx"], target_format="standard"
    )
    assert (k_g, n_g, blk_g, sc_dt_g) == (K, N, G, "float32")
    w_gptq_rec = dequantize_weights_nbits(bq_g, sc_g, zp_g, K=K, N=N, block_size=G, bits=4)
    assert _sqnr_db(w_kn, w_gptq_rec) > 20.0

    cuda_so = _compile_cuda_sim_backend(tmp_path)
    vocab_sz, hidden, inter, qh, kvh, hd = 128, 64, 128, 4, 2, 16
    base_cfg = {
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "vocab_size": vocab_sz,
        "hidden_size": hidden,
        "intermediate_size": inter,
        "num_hidden_layers": 1,
        "num_attention_heads": qh,
        "num_key_value_heads": kvh,
        "head_dim": hd,
        "rms_norm_eps": 1e-5,
        "rope_theta": 10000.0,
        "tie_word_embeddings": True,
    }
    embed_w = (rng.standard_normal((vocab_sz, hidden)) * 0.06).astype(np.float32)
    norm_w = np.ones((hidden,), dtype=np.float32)
    in_ln = np.ones((hidden,), dtype=np.float32)
    post_ln = np.ones((hidden,), dtype=np.float32)
    linears_nk = {
        "model.layers.0.self_attn.q_proj": (rng.standard_normal((qh * hd, hidden)) * 0.06).astype(np.float32),
        "model.layers.0.self_attn.k_proj": (rng.standard_normal((kvh * hd, hidden)) * 0.06).astype(np.float32),
        "model.layers.0.self_attn.v_proj": (rng.standard_normal((kvh * hd, hidden)) * 0.06).astype(np.float32),
        "model.layers.0.self_attn.o_proj": (rng.standard_normal((hidden, qh * hd)) * 0.06).astype(np.float32),
        "model.layers.0.mlp.gate_proj": (rng.standard_normal((inter, hidden)) * 0.06).astype(np.float32),
        "model.layers.0.mlp.up_proj": (rng.standard_normal((inter, hidden)) * 0.06).astype(np.float32),
        "model.layers.0.mlp.down_proj": (rng.standard_normal((hidden, inter)) * 0.06).astype(np.float32),
    }

    fp_dir = tmp_path / "hf_fp32"
    fp_dir.mkdir()
    (fp_dir / "config.json").write_text(json.dumps(base_cfg), encoding="utf-8")
    fp_tensors = {
        "model.embed_tokens.weight": embed_w,
        "model.norm.weight": norm_w,
        "model.layers.0.input_layernorm.weight": in_ln,
        "model.layers.0.post_attention_layernorm.weight": post_ln,
        **{f"{k}.weight": v for k, v in linears_nk.items()},
    }
    _write_safetensors_multi_dtype(fp_dir / "model.safetensors", fp_tensors)
    fp_plan = tmp_path / "ref_fp.otplan"
    convert_hf_safetensors_to_otplan(fp_dir, fp_plan, bits=8, block_size=32, max_seq_len=32, stateful_kv=True, kv_dtype="float32")

    awq_dir = tmp_path / "hf_awq"
    awq_dir.mkdir()
    awq_cfg = {
        **base_cfg,
        "quantization_config": {"quant_method": "awq", "bits": 4, "group_size": 32, "zero_point": True, "version": "gemm"},
    }
    (awq_dir / "config.json").write_text(json.dumps(awq_cfg), encoding="utf-8")
    awq_tensors: dict[str, np.ndarray] = {
        "model.embed_tokens.weight": embed_w.astype(np.float16),
        "model.norm.weight": norm_w.astype(np.float16),
        "model.layers.0.input_layernorm.weight": in_ln.astype(np.float16),
        "model.layers.0.post_attention_layernorm.weight": post_ln.astype(np.float16),
    }
    for pfx, w_nk in linears_nk.items():
        pk = pack_awq_linear_tensors(np.ascontiguousarray(w_nk.T), group_size=32)
        awq_tensors[f"{pfx}.qweight"] = pk["qweight"]
        awq_tensors[f"{pfx}.qzeros"] = pk["qzeros"]
        awq_tensors[f"{pfx}.scales"] = pk["scales"]
    _write_safetensors_multi_dtype(awq_dir / "model.safetensors", awq_tensors)
    awq_plan = tmp_path / "awq.otplan"
    awq_meta = convert_hf_safetensors_to_otplan(awq_dir, awq_plan, max_seq_len=32, stateful_kv=True, kv_dtype="float32")
    assert awq_meta["prequant_method"] == "awq"

    gptq_dir = tmp_path / "hf_gptq_desc"
    gptq_dir.mkdir()
    gptq_cfg = {
        **base_cfg,
        "quantization_config": {"quant_method": "gptq", "bits": 4, "group_size": 32, "desc_act": True},
    }
    (gptq_dir / "config.json").write_text(json.dumps(gptq_cfg), encoding="utf-8")
    gptq_tensors: dict[str, np.ndarray] = {
        "model.embed_tokens.weight": embed_w.astype(np.float16),
        "model.norm.weight": norm_w.astype(np.float16),
        "model.layers.0.input_layernorm.weight": in_ln.astype(np.float16),
        "model.layers.0.post_attention_layernorm.weight": post_ln.astype(np.float16),
    }
    for pfx, w_nk in linears_nk.items():
        k_in = w_nk.shape[1]
        perm = rng.permutation(k_in).astype(np.int32)
        pk = pack_gptq_linear_tensors(np.ascontiguousarray(w_nk.T), group_size=32, desc_act=True, perm=perm)
        gptq_tensors[f"{pfx}.qweight"] = pk["qweight"]
        gptq_tensors[f"{pfx}.qzeros"] = pk["qzeros"]
        gptq_tensors[f"{pfx}.scales"] = pk["scales"]
        gptq_tensors[f"{pfx}.g_idx"] = pk["g_idx"]
    _write_safetensors_multi_dtype(gptq_dir / "model.safetensors", gptq_tensors)
    gptq_plan = tmp_path / "gptq_q4k.otplan"
    gptq_meta = convert_hf_safetensors_to_otplan(
        gptq_dir, gptq_plan, quant_format="q4_k", max_seq_len=32, stateful_kv=True, kv_dtype="float32"
    )
    assert gptq_meta["prequant_method"] == "gptq"
    assert gptq_meta["quant_format"] == "q4_k"

    ids = np.array([[3, 11, 27, 45]], dtype=np.int64)
    nn.load_cuda_backend(str(cuda_so))
    try:
        with (
            OTPlanSession(fp_plan, device="cpu") as s_ref,
            OTPlanSession(awq_plan, device="cpu") as s_awq_cpu,
            OTPlanSession(awq_plan, device="cuda") as s_awq_cuda,
            OTPlanSession(gptq_plan, device="cpu") as s_gptq_cpu,
            OTPlanSession(gptq_plan, device="cuda") as s_gptq_cuda,
        ):
            y_ref = s_ref.run_dynamic(ids).data
            y_awq_cpu = s_awq_cpu.run_dynamic(ids).data
            y_awq_cuda = s_awq_cuda.run_dynamic(ids).data
            y_gptq_cpu = s_gptq_cpu.run_dynamic(ids).data
            y_gptq_cuda = s_gptq_cuda.run_dynamic(ids).data

            np.testing.assert_allclose(y_awq_cuda, y_awq_cpu, rtol=1e-4, atol=1e-4)
            np.testing.assert_allclose(y_gptq_cuda, y_gptq_cpu, rtol=1e-4, atol=1e-4)
            cos_awq = float(np.sum(y_awq_cpu * y_ref) / (np.linalg.norm(y_awq_cpu) * np.linalg.norm(y_ref)))
            cos_gptq = float(np.sum(y_gptq_cpu * y_ref) / (np.linalg.norm(y_gptq_cpu) * np.linalg.norm(y_ref)))
            assert cos_awq > 0.990
            assert cos_gptq > 0.980
    finally:
        nn.unload_cuda_backend()


def test_upgrade2_json_and_json_schema_constrained_decoding_gpu_8b_d2h(tmp_path: Path) -> None:
    ckpt_dir = tmp_path / "qwen3_json"
    tok, _ = _build_json_qwen3_checkpoint(ckpt_dir)
    plan_path = tmp_path / "qwen3_json_q4k.otplan"
    convert_hf_safetensors_to_otplan(
        ckpt_dir,
        plan_path,
        quant_format="q4_k",
        max_seq_len=192,
        stateful_kv=True,
        kv_dtype="int8",
        logits_tail_k=8,
    )

    schema = {
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "role": {"type": "string", "enum": ["orin", "x86"]},
            "score": {"type": "integer"},
            "active": {"type": "boolean"},
            "tags": {"type": "array", "items": {"type": "string"}, "minItems": 2, "maxItems": 3},
        },
        "required": ["name", "role", "score", "active", "tags"],
        "additionalProperties": False,
    }

    g_cpu = JsonSchemaConstraint(tok, schema=schema)
    g_cuda = JsonSchemaConstraint(tok, schema=schema)

    cuda_so = _compile_cuda_sim_backend(tmp_path)
    nn.load_cuda_backend(str(cuda_so))
    cuda_lib = ctypes.CDLL(str(cuda_so))
    cuda_lib.cuda_backend_set_uma_zero_copy.argtypes = [ctypes.c_int]
    cuda_lib.cuda_backend_reset_stats.argtypes = []
    cuda_lib.cuda_backend_d2h_bytes.restype = ctypes.c_size_t
    cuda_lib.cuda_backend_d2h_transfers.restype = ctypes.c_size_t
    cuda_lib.cuda_backend_set_uma_zero_copy(0)

    try:
        prompt_ids = np.array([tok.encode("user\noutput json")], dtype=np.int64)
        with (
            OTPlanSession(plan_path, device="cpu") as s_cpu,
            OTPlanSession(plan_path, device="cuda") as s_cuda,
        ):
            y_pre_cpu = s_cpu.run_dynamic(prompt_ids).data[0, -1].copy()
            y_pre_cuda = s_cuda.run_dynamic(prompt_ids).data[0, -1].copy()
            np.testing.assert_allclose(y_pre_cuda, y_pre_cpu, rtol=1e-4, atol=1e-4)

            mask0 = g_cpu.compute_bitmask()
            words = mask0.shape[0]
            best_t0 = -1
            best_v0 = -1e38
            for tid in range(y_pre_cpu.shape[0]):
                if (int(mask0[tid >> 5]) >> (tid & 31)) & 1:
                    if float(y_pre_cpu[tid]) > best_v0:
                        best_v0 = float(y_pre_cpu[tid])
                        best_t0 = tid
            assert best_t0 >= 0
            assert g_cpu.commit_token(best_t0)
            assert g_cuda.commit_token(best_t0)

            gen_cpu = [best_t0]
            gen_cuda = [best_t0]
            cur_tok = best_t0
            cuda_lib.cuda_backend_reset_stats()
            steps = 0
            while not g_cpu.is_self_delimited_complete() and steps < 64:
                bitmask = g_cpu.compute_bitmask()
                assert bitmask.dtype == np.uint32 and bitmask.shape == (words,)
                u_rng = np.array([0.37], dtype=np.float32)
                t_cpu = int(
                    s_cpu.step_decode_sample(
                        [cur_tok],
                        allowed_token_bitmask=bitmask,
                        top_k=8,
                        temperature=0.0,
                        rng_uniform=u_rng,
                    )[0]
                )
                t_cuda = int(
                    s_cuda.step_decode_sample(
                        [cur_tok],
                        allowed_token_bitmask=g_cuda.compute_bitmask(),
                        top_k=8,
                        temperature=0.0,
                        rng_uniform=u_rng,
                    )[0]
                )
                assert t_cuda == t_cpu
                assert g_cpu.commit_token(t_cpu)
                assert g_cuda.commit_token(t_cuda)
                gen_cpu.append(t_cpu)
                gen_cuda.append(t_cuda)
                cur_tok = t_cpu
                steps += 1

            assert g_cpu.is_complete()
            assert gen_cpu == gen_cuda
            assert steps > 4
            assert int(cuda_lib.cuda_backend_d2h_bytes()) == steps * 8
            assert int(cuda_lib.cuda_backend_d2h_transfers()) == steps
            assert s_cuda.cuda_graph_captured is True
            assert s_cuda.cuda_graph_launches == steps

            out_str = tok.decode(gen_cpu)
            parsed = json.loads(out_str)
            assert set(parsed.keys()) == {"name", "role", "score", "active", "tags"}
            assert parsed["name"] == "端侧"
            assert parsed["role"] in ("orin", "x86")
            assert isinstance(parsed["score"], int) and not isinstance(parsed["score"], bool)
            assert isinstance(parsed["active"], bool)
            assert isinstance(parsed["tags"], list) and 2 <= len(parsed["tags"]) <= 3
    finally:
        nn.unload_cuda_backend()

    chat_bin = tmp_path / "otplan_chat_p11"
    subprocess.run(
        [
            "g++",
            "-std=c++20",
            "-O2",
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
    schema_file = tmp_path / "schema.json"
    schema_file.write_text(json.dumps(schema), encoding="utf-8")

    otbpe_cli = ckpt_dir / "tok.otbpe"
    for backend_args in (
        ["--backend", str(REPO_ROOT / "tensor_ops.so")],
        ["--uma", "--backend", str(cuda_so)],
    ):
        proc = subprocess.run(
            [
                str(chat_bin),
                "--model",
                str(plan_path),
                "--tokenizer",
                str(otbpe_cli),
                *backend_args,
                "--quiet",
                "--prompt",
                '{"name":"端侧","role":"orin","score":42,"active":true,"tags":["edge","x86"]}',
                "--json-schema-file",
                str(schema_file),
                "--spec-k",
                "3",
                "--temp",
                "0",
                "--rep-penalty",
                "1.0",
                "--max-new-tokens",
                "64",
                "--json-stats",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        cli_obj = json.loads(proc.stdout.strip())
        assert set(cli_obj.keys()) == {"name", "role", "score", "active", "tags"}
        assert cli_obj["role"] in ("orin", "x86")
        assert isinstance(cli_obj["score"], int)
        assert isinstance(cli_obj["active"], bool)
        assert 2 <= len(cli_obj["tags"]) <= 3

        stats = json.loads(proc.stderr.strip().splitlines()[-1])
        assert stats["grammar_constrained"] is True
        assert stats["stop_reason"] == "grammar_complete"
        assert stats["spec_accepted"] >= 2

    proc_generic = subprocess.run(
        [
            str(chat_bin),
            "--model",
            str(plan_path),
            "--tokenizer",
            str(otbpe_cli),
            "--backend",
            str(REPO_ROOT / "tensor_ops.so"),
            "--quiet",
            "--prompt",
            "emit any valid json",
            "--json-mode",
            "--temp",
            "0",
            "--rep-penalty",
            "1.45",
            "--max-new-tokens",
            "64",
            "--json-stats",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    _ = json.loads(proc_generic.stdout.strip())
    st_gen = json.loads(proc_generic.stderr.strip().splitlines()[-1])
    assert st_gen["grammar_constrained"] is True
    assert st_gen["stop_reason"] == "grammar_complete"


def test_upgrade3_ampere_cp_async_swar_dp4a_and_trt_dual_abi_q4k_plugins(tmp_path: Path) -> None:
    plugin_src = generate_trt_llm_plugins_source(plugin_namespace="")
    assert "//" not in plugin_src
    assert "/*" not in plugin_src
    for expected_tok in (
        "cp.async.ca.shared.global",
        "cp.async.commit_group",
        "cp.async.wait_group",
        "0x0F0F0F0FU",
        "sm_wq[2][8][144]",
        "sm_aq_even[36]",
        "sh_a[2][384]",
        "sm_a[16][33]",
        "ot_trt_is_q4k",
        "ot_trt_matmul_nbits_dp4a_cpasync_kernel",
    ):
        assert expected_tok in plugin_src

    orin_cu_src = (REPO_ROOT / "cuda_runtime" / "cuda_kernels_orin_tc.cu").read_text(encoding="utf-8")
    for expected_cu in (
        "cp.async.ca.shared.global",
        "0x0F0F0F0FU",
        "sm_wq[2][8][144]",
        "sA[2][384]",
        "crt_nbits_w4a8_cpasync_swar_kernel",
    ):
        assert expected_cu in orin_cu_src

    cuda_so = _compile_cuda_sim_backend(tmp_path)
    cuda_cdll = ctypes.CDLL(str(cuda_so))
    rng = np.random.default_rng(1103)
    for blk_sz in (32, 64, 128):
        K_t, N_t, M_t = 256, 24, 3
        nb_t = K_t // blk_sz
        a_t = np.ascontiguousarray(rng.standard_normal((1, M_t, K_t)).astype(np.float32))
        q_t = np.ascontiguousarray(rng.integers(0, 256, size=(N_t, nb_t, blk_sz // 2), dtype=np.uint8))
        s_t = np.ascontiguousarray(np.abs(rng.standard_normal((N_t, nb_t))).astype(np.float32) * 0.04 + 0.01)
        z_t = np.ascontiguousarray(rng.integers(0, 256, size=(N_t, (nb_t + 1) // 2), dtype=np.uint8))
        b_t = np.ascontiguousarray((rng.standard_normal((N_t,)) * 0.05).astype(np.float32))

        op_cpu = MatMulNBits(["a", "b", "s", "z", "", "bias"], ["y"], K=K_t, N=N_t, block_size=blk_sz, bits=4, act_quant=1)
        y_cpu = op_cpu.forward(
            Tensor(*a_t.shape, dtype="float32", data=a_t),
            Tensor(*q_t.shape, dtype="uint8", data=q_t),
            Tensor(*s_t.shape, dtype="float32", data=s_t),
            Tensor(*z_t.shape, dtype="uint8", data=z_t),
            None,
            Tensor(*b_t.shape, dtype="float32", data=b_t),
        )["tensor"].data

        keep: list = []
        y_cu = np.zeros_like(y_cpu)
        ct_a = _mk_ctensor(a_t, 4, keep)
        ct_q = _mk_ctensor(q_t, 8, keep)
        ct_s = _mk_ctensor(s_t, 4, keep)
        ct_z = _mk_ctensor(z_t, 8, keep)
        ct_b = _mk_ctensor(b_t, 4, keep)
        ct_y = _mk_ctensor(y_cu, 4, keep)
        cuda_cdll.matmul_nbits_int8_forward(
            ctypes.byref(ct_a),
            ctypes.byref(ct_q),
            ctypes.byref(ct_s),
            ctypes.byref(ct_z),
            ctypes.byref(ct_b),
            ctypes.byref(ct_y),
            K_t,
            N_t,
            blk_sz,
            4,
        )
        np.testing.assert_allclose(y_cu, y_cpu, rtol=1e-5, atol=1e-5)

    for trt_major in (8, 10):
        abi_dir = tmp_path / f"trt_p11_v{trt_major}"
        inc_dir = abi_dir / "include"
        src_dir = abi_dir / "src"
        inc_dir.mkdir(parents=True)
        src_dir.mkdir(parents=True)
        _write_synthetic_trt_cuda_headers(inc_dir, trt_major=trt_major)
        mock_so = _write_synthetic_trt_runtime_lib(src_dir, inc_dir)

        plug_cu = src_dir / "ot_trt_llm_plugins.cu"
        plug_cu.write_text(plugin_src, encoding="utf-8")
        plug_so = abi_dir / f"libot_trt_llm_plugins_p11_v{trt_major}.so"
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

        harness_cpp = src_dir / "q4k_plugin_harness.cpp"
        harness_cpp.write_text(
            r"""#if defined(__GNUC__)
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#endif
#include <NvInfer.h>
#include <cstdint>
#include <cstring>
#include <vector>

extern "C" bool initLibOtTrtPlugins(void* logger, const char* libNamespace);

extern "C" int run_q4k_plugin_test(
    int32_t K, int32_t N, int32_t act_quant, int32_t M,
    const float* a, const uint8_t* bq, const uint8_t* bsc, const float* bias, float* y
) {
    initLibOtTrtPlugins(nullptr, "");
    auto* reg = nvinfer1::getPluginRegistry();
    auto* cr = reg->getPluginCreator("MatMulNBits", "1", "");
    if (!cr) return 10;
    int32_t blk = 256;
    int32_t bits = 4;
    std::vector<nvinfer1::PluginField> flds = {
        {"K", &K, nvinfer1::PluginFieldType::kINT32, 1},
        {"N", &N, nvinfer1::PluginFieldType::kINT32, 1},
        {"block_size", &blk, nvinfer1::PluginFieldType::kINT32, 1},
        {"bits", &bits, nvinfer1::PluginFieldType::kINT32, 1},
        {"act_quant", &act_quant, nvinfer1::PluginFieldType::kINT32, 1},
    };
    nvinfer1::PluginFieldCollection fc{(int32_t)flds.size(), flds.data()};
    auto* base = cr->createPlugin("q4k_test", &fc);
    if (!base) return 11;
    size_t ssz = base->getSerializationSize();
    std::vector<uint8_t> sbuf(ssz);
    base->serialize(sbuf.data());
    base->destroy();
    auto* dbase = cr->deserializePlugin("q4k_test_d", sbuf.data(), sbuf.size());
    if (!dbase) return 12;
    auto* plug = static_cast<nvinfer1::IPluginV2DynamicExt*>(dbase);

    int nb_in = (bias != nullptr) ? 4 : 3;
    int n_sup = (K + 255) / 256;
    nvinfer1::PluginTensorDesc io_desc[5]{};
    io_desc[0].dims.nbDims = 3; io_desc[0].dims.d[0] = 1; io_desc[0].dims.d[1] = M; io_desc[0].dims.d[2] = K;
    io_desc[0].type = nvinfer1::DataType::kFLOAT; io_desc[0].format = nvinfer1::TensorFormat::kLINEAR;
    io_desc[1].dims.nbDims = 3; io_desc[1].dims.d[0] = N; io_desc[1].dims.d[1] = n_sup; io_desc[1].dims.d[2] = 128;
    io_desc[1].type = nvinfer1::DataType::kUINT8; io_desc[1].format = nvinfer1::TensorFormat::kLINEAR;
    io_desc[2].dims.nbDims = 3; io_desc[2].dims.d[0] = N; io_desc[2].dims.d[1] = n_sup; io_desc[2].dims.d[2] = 16;
    io_desc[2].type = nvinfer1::DataType::kUINT8; io_desc[2].format = nvinfer1::TensorFormat::kLINEAR;
    if (bias != nullptr) {
        io_desc[3].dims.nbDims = 1; io_desc[3].dims.d[0] = N;
        io_desc[3].type = nvinfer1::DataType::kFLOAT; io_desc[3].format = nvinfer1::TensorFormat::kLINEAR;
    }
    io_desc[nb_in].dims.nbDims = 3; io_desc[nb_in].dims.d[0] = 1; io_desc[nb_in].dims.d[1] = M; io_desc[nb_in].dims.d[2] = N;
    io_desc[nb_in].type = nvinfer1::DataType::kFLOAT; io_desc[nb_in].format = nvinfer1::TensorFormat::kLINEAR;

    for (int pos = 0; pos <= nb_in; ++pos) {
        if (!plug->supportsFormatCombination(pos, io_desc, nb_in, 1)) {
            plug->destroy();
            return 20 + pos;
        }
    }

    nvinfer1::DynamicPluginTensorDesc din[4]{};
    nvinfer1::DynamicPluginTensorDesc dout[1]{};
    plug->configurePlugin(din, nb_in, dout, 1);

    const void* ins[4] = {a, bq, bsc, bias};
    void* outs[1] = {y};
    int rc = plug->enqueue(io_desc, &io_desc[nb_in], ins, outs, nullptr, nullptr);
    plug->destroy();
    return rc;
}
""",
            encoding="utf-8",
        )
        harness_so = abi_dir / f"libq4k_harness_v{trt_major}.so"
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

        child_py = abi_dir / "run_child_p11.py"
        child_py.write_text(
            r"""import ctypes
import sys
import numpy as np

repo_root, mock_p, plug_p, harn_p = sys.argv[1:5]
sys.path.insert(0, repo_root)
from nn import Tensor
from nn.llm_ops import MatMulNBits
from nn.llm_tools import pack_weights_q4_k

ctypes.CDLL(mock_p, mode=ctypes.RTLD_GLOBAL)
ctypes.CDLL(plug_p, mode=ctypes.RTLD_GLOBAL)
h = ctypes.CDLL(harn_p)
h.run_q4k_plugin_test.argtypes = [
    ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
]
h.run_q4k_plugin_test.restype = ctypes.c_int

rng = np.random.default_rng(1104)
K, N = 512, 24
w_kn = (rng.standard_normal((K, N)) * 0.1).astype(np.float32)
bq, bsc = pack_weights_q4_k(w_kn)
bias = (rng.standard_normal((N,)) * 0.08).astype(np.float32)

for M, act_q in ((1, 0), (16, 0), (3, 1)):
    a = rng.standard_normal((1, M, K)).astype(np.float32)
    ref = MatMulNBits(["a", "b", "s", "", "", "bias"], ["y"], K=K, N=N, block_size=256, bits=4, act_quant=act_q).forward(
        Tensor(*a.shape, dtype="float32", data=a),
        Tensor(*bq.shape, dtype="uint8", data=bq),
        Tensor(*bsc.shape, dtype="uint8", data=bsc),
        None,
        None,
        Tensor(*bias.shape, dtype="float32", data=bias),
    )["tensor"].data
    y = np.zeros_like(ref)
    rc = h.run_q4k_plugin_test(
        K, N, act_q, M,
        a.ctypes.data, bq.ctypes.data, bsc.ctypes.data, bias.ctypes.data, y.ctypes.data
    )
    assert rc == 0, f"rc={rc}"
    np.testing.assert_allclose(y, ref, rtol=1e-5, atol=1e-5)
""",
            encoding="utf-8",
        )
        subprocess.run(
            [sys.executable, str(child_py), str(REPO_ROOT), str(mock_so), str(plug_so), str(harness_so)],
            check=True,
        )
