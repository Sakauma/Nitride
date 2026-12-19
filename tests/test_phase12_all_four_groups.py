from __future__ import annotations

import ctypes
import json
from pathlib import Path
import subprocess
import time
import urllib.request
import numpy as np
import pytest
import nn
from tests.test_phase11_q4k_json_cpasync import _compile_cuda_sim_backend

from nn import Graph, Tensor
from nn.Operators import Constant, Split
from nn.arch_ops import FlashAttention
from nn.gguf_converter import (
    GGML_TYPE_F32,
    GGML_TYPE_IQ4_NL,
    GGML_TYPE_Q3_K,
    GGML_TYPE_Q4_K,
    GGML_TYPE_Q8_0,
    convert_gguf_to_otplan,
    pack_gguf_iq4_nl_blocks,
    pack_gguf_q3_k_blocks,
    pack_gguf_q4_k_blocks,
    pack_gguf_q8_0_blocks,
    save_gguf_file,
)
from nn.hf_converter import convert_hf_safetensors_to_otplan, save_safetensors_file
from nn.llm_ops import GeGLU, MatMulNBits
from nn.llm_tools import (
    KVALUES_IQ4NL,
    dequantize_weights_iq4_nl,
    dequantize_weights_q3_k,
    pack_weights_iq4_nl,
    pack_weights_nbits,
    pack_weights_q3_k,
)
from nn.Operators import SwiGLU
from nn.optimizer import fuse_horizontal_matmul_nbits
from nn.otplan import OTPlanSession, PrefixKVCache
from nn.paged_scheduler import ContinuousBatchEngine
from nn.trt_backend import export_subgraph_to_onnx
from nn.trt_plugin_template import generate_trt_llm_plugins_source
from tests.test_phase9_four_bottlenecks import _write_synthetic_trt_cuda_headers, _write_synthetic_trt_runtime_lib
from nn.vlm_pipeline import (
    DraftSpeculativeSession,
    MultimodalVLMSession,
    apply_vlm_multimodal_rope,
    build_vlm_3d_position_ids,
    export_audio_encoder_to_otplan,
    export_multimodal_llm_to_otplan,
    export_vision_encoder_to_otplan,
)
from nn.vlm_quant_tools import serialize_otbpe_vocabulary


REPO_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(autouse=True)
def _scoped_cuda_backend(tmp_path_factory):
    cdir = tmp_path_factory.mktemp("p12_cuda_rt")
    cso = _compile_cuda_sim_backend(cdir)
    nn.load_cuda_backend(str(cso), force_reload=True)
    try:
        yield cso
    finally:
        nn.set_default_device("cpu")
        nn.unload_cuda_backend()


def _write_synthetic_hf_model(hf_dir: Path, *, H: int = 64, I: int = 128, V: int = 96, L: int = 2, model_type: str = "llama", seed: int = 42):
    rng = np.random.default_rng(seed)
    hf_dir.mkdir(parents=True, exist_ok=True)
    cfg = {
        "model_type": model_type,
        "hidden_size": H,
        "intermediate_size": I,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "num_hidden_layers": L,
        "vocab_size": V,
        "max_position_embeddings": 128,
        "rms_norm_eps": 1e-5,
    }
    if model_type == "gemma2":
        cfg["hidden_act"] = "gelu_pytorch_tanh"
        cfg["sliding_window"] = 8
        cfg["attn_logit_softcapping"] = 30.0
        cfg["final_logit_softcapping"] = 30.0
    (hf_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    tensors = {
        "model.embed_tokens.weight": (rng.standard_normal((V, H)) * 0.05).astype(np.float32),
        "model.norm.weight": np.ones((H,), dtype=np.float32),
        "lm_head.weight": (rng.standard_normal((V, H)) * 0.05).astype(np.float32),
    }
    for l_idx in range(L):
        pfx = f"model.layers.{l_idx}."
        tensors[pfx + "input_layernorm.weight"] = np.ones((H,), dtype=np.float32)
        tensors[pfx + "post_attention_layernorm.weight"] = np.ones((H,), dtype=np.float32)
        if model_type == "gemma2":
            tensors[pfx + "pre_feedforward_layernorm.weight"] = np.ones((H,), dtype=np.float32)
            tensors[pfx + "post_feedforward_layernorm.weight"] = np.ones((H,), dtype=np.float32)
        tensors[pfx + "self_attn.q_proj.weight"] = (rng.standard_normal((H, H)) * 0.05).astype(np.float32)
        tensors[pfx + "self_attn.k_proj.weight"] = (rng.standard_normal((H // 2, H)) * 0.05).astype(np.float32)
        tensors[pfx + "self_attn.v_proj.weight"] = (rng.standard_normal((H // 2, H)) * 0.05).astype(np.float32)
        tensors[pfx + "self_attn.o_proj.weight"] = (rng.standard_normal((H, H)) * 0.05).astype(np.float32)
        if model_type == "qwen3":
            tensors[pfx + "self_attn.q_norm.weight"] = np.ones((H // 4,), dtype=np.float32)
            tensors[pfx + "self_attn.k_norm.weight"] = np.ones((H // 4,), dtype=np.float32)
        tensors[pfx + "mlp.gate_proj.weight"] = (rng.standard_normal((I, H)) * 0.05).astype(np.float32)
        tensors[pfx + "mlp.up_proj.weight"] = (rng.standard_normal((I, H)) * 0.05).astype(np.float32)
        tensors[pfx + "mlp.down_proj.weight"] = (rng.standard_normal((H, I)) * 0.05).astype(np.float32)
    save_safetensors_file(hf_dir / "model.safetensors", tensors)
    return cfg, tensors


def _write_ascii_otbpe(out_path: Path, vocab_size: int = 128) -> Path:
    ascii_toks = [bytes([c]) for c in range(32, 127)]
    tok_bytes = [b"<pad>", b"<bos>", b"<eos>"] + ascii_toks
    while len(tok_bytes) < vocab_size:
        tok_bytes.append(f"w{len(tok_bytes)}".encode("utf-8"))
    blob = serialize_otbpe_vocabulary(tok_bytes, [], special_token_ids={0, 1, 2}, bos_id=1, eos_id=2, pretok_mode="gpt2")
    out_path.write_bytes(blob)
    return out_path


def test_group1_horizontal_fusion_int8_tc_and_flash_attn2_prefill(tmp_path: Path):
    rng = np.random.default_rng(11)
    gu_arr = rng.standard_normal((4, 32)).astype(np.float32)
    sw1 = SwiGLU(["gu"], ["y"]).forward(Tensor(4, 32, dtype="float32", data=gu_arr))["tensor"].data
    sw2 = SwiGLU(["g", "u"], ["y"]).forward(
        Tensor(4, 16, dtype="float32", data=np.ascontiguousarray(gu_arr[:, :16])),
        Tensor(4, 16, dtype="float32", data=np.ascontiguousarray(gu_arr[:, 16:])),
    )["tensor"].data
    assert np.max(np.abs(sw1 - sw2)) < 1e-6

    ge1 = GeGLU(["gu"], ["y"], approximate="tanh").forward(Tensor(4, 32, dtype="float32", data=gu_arr))["tensor"].data
    ge2 = GeGLU(["g", "u"], ["y"], approximate="tanh").forward(
        Tensor(4, 16, dtype="float32", data=np.ascontiguousarray(gu_arr[:, :16])),
        Tensor(4, 16, dtype="float32", data=np.ascontiguousarray(gu_arr[:, 16:])),
    )["tensor"].data
    assert np.max(np.abs(ge1 - ge2)) < 1e-6

    bq1, sc1, _ = pack_weights_nbits(rng.standard_normal((64, 32)).astype(np.float32), block_size=32, bits=4, symmetric=True)
    bq2, sc2, _ = pack_weights_nbits(rng.standard_normal((64, 16)).astype(np.float32), block_size=32, bits=4, symmetric=True)
    g_ops = {
        "0_Constant": Constant([], ["bq1"], value=bq1, dtype="uint8"),
        "1_Constant": Constant([], ["sc1"], value=sc1, dtype="float32"),
        "2_Constant": Constant([], ["bq2"], value=bq2, dtype="uint8"),
        "3_Constant": Constant([], ["sc2"], value=sc2, dtype="float32"),
        "4_MatMulNBits": MatMulNBits(["x", "bq1", "sc1"], ["y1"], K=64, N=32, block_size=32, bits=4),
        "5_MatMulNBits": MatMulNBits(["x", "bq2", "sc2"], ["y2"], K=64, N=16, block_size=32, bits=4),
    }
    raw_g = Graph(list(g_ops.values()), ["x"], ["y1", "y2"], optimize_ir=False)
    fused_g, rep = fuse_horizontal_matmul_nbits(raw_g)
    assert rep["fused_groups"] == 1 and rep["eliminated_matmul_nbits"] == 1
    assert any(isinstance(o, Split) for o in fused_g.ops.values())

    for mtype in ("llama", "qwen3", "gemma2"):
        hf_dir = tmp_path / f"hf_{mtype}"
        _write_synthetic_hf_model(hf_dir, model_type=mtype, seed=21)
        p_u = tmp_path / f"u_{mtype}.otplan"
        p_f = tmp_path / f"f_{mtype}.otplan"
        mu = convert_hf_safetensors_to_otplan(hf_dir, p_u, bits=4, max_seq_len=24, stateful_kv=True, act_quant=True, fuse_qkv_gateup=False)
        mf = convert_hf_safetensors_to_otplan(hf_dir, p_f, bits=4, max_seq_len=24, stateful_kv=True, act_quant=True, fuse_qkv_gateup=True)
        assert mu["quantized_linear_layers"] == 14 and mf["quantized_linear_layers"] == 14
        assert mf["fused_qkv_layers"] == 2 and mf["fused_gateup_layers"] == 2
        assert mf["otplan"]["num_steps"] < mu["otplan"]["num_steps"]
        ids = rng.integers(0, 96, size=(1, 20), dtype=np.int64)
        lu_c = OTPlanSession(str(p_u), device="cpu").run(ids).data
        lf_c = OTPlanSession(str(p_f), device="cpu").run(ids).data
        lf_g = OTPlanSession(str(p_f), device="cuda").run(ids).data
        assert np.max(np.abs(lu_c - lf_c)) < 1e-4
        assert np.max(np.abs(lf_c - lf_g)) < 5e-3


def test_group1_and_group2_tensorrt_dual_abi_plugins(tmp_path: Path):
    fa_op = FlashAttention(["q", "k", "v"], ["y"], q_num_heads=4, kv_num_heads=2, is_causal=1, window_size=4, softcap=20.0)
    edge_meta = {
        "q": ((1, 8, 64), "float32"),
        "k": ((1, 8, 32), "float32"),
        "v": ((1, 8, 32), "float32"),
        "y": ((1, 8, 64), "float32"),
    }
    model_proto = export_subgraph_to_onnx([fa_op], ["q", "k", "v"], ["y"], edge_meta, opset=20)
    assert any(n.domain == "orin.arch" and n.op_type == "FlashAttention" for n in model_proto.graph.node)

    plugin_src = generate_trt_llm_plugins_source(plugin_namespace="")
    assert "//" not in plugin_src and "/*" not in plugin_src
    for tok in ("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32", "OtFlashAttentionPlugin", "ot_trt_quant_kind", "ot_trt_iq4nl_lut", "ot_trt_q3k_unpack_q3"):
        assert tok in plugin_src

    rng = np.random.default_rng(33)
    q = np.ascontiguousarray(rng.standard_normal((1, 8, 64)).astype(np.float32) * 0.2)
    k = np.ascontiguousarray(rng.standard_normal((1, 8, 32)).astype(np.float32) * 0.2)
    v = np.ascontiguousarray(rng.standard_normal((1, 8, 32)).astype(np.float32) * 0.2)
    fa_ref = fa_op.forward(
        Tensor(1, 8, 64, dtype="float32", data=q),
        Tensor(1, 8, 32, dtype="float32", data=k),
        Tensor(1, 8, 32, dtype="float32", data=v),
    )["tensor"].data

    a_mat = np.ascontiguousarray(rng.standard_normal((1, 20, 256)).astype(np.float32) * 0.2)
    w_mat = (rng.standard_normal((256, 16)) * 0.1).astype(np.float32)
    bq3, sc3 = pack_weights_q3_k(w_mat)
    biq, sciq = pack_weights_iq4_nl(w_mat)
    ref_q3 = MatMulNBits(["a", "b", "s"], ["y"], K=256, N=16, block_size=256, bits=4, act_quant=1).forward(
        Tensor(1, 20, 256, dtype="float32", data=a_mat),
        Tensor(*bq3.shape, dtype="uint8", data=bq3),
        Tensor(*sc3.shape, dtype="uint8", data=sc3),
    )["tensor"].data
    ref_iq = MatMulNBits(["a", "b", "s"], ["y"], K=256, N=16, block_size=32, bits=4, act_quant=1).forward(
        Tensor(1, 20, 256, dtype="float32", data=a_mat),
        Tensor(*biq.shape, dtype="uint8", data=biq),
        Tensor(*sciq.shape, dtype="uint8", data=sciq),
    )["tensor"].data

    for trt_major in (8, 10):
        abi_dir = tmp_path / f"trt_p12_v{trt_major}"
        inc_dir = abi_dir / "include"
        src_dir = abi_dir / "src"
        inc_dir.mkdir(parents=True)
        src_dir.mkdir(parents=True)
        _write_synthetic_trt_cuda_headers(inc_dir, trt_major=trt_major)
        mock_so = _write_synthetic_trt_runtime_lib(src_dir, inc_dir)
        plug_cu = src_dir / "ot_trt_llm_plugins.cu"
        plug_cu.write_text(plugin_src, encoding="utf-8")
        plug_so = abi_dir / f"libot_trt_p12_v{trt_major}.so"
        subprocess.run(
            ["g++", "-x", "c++", "-std=c++20", "-O2", "-fPIC", "-shared", "-Wall", "-Wextra", "-Werror",
             f"-I{inc_dir}", str(plug_cu), "-x", "none", str(mock_so), "-o", str(plug_so)],
            check=True,
        )

        harness_cpp = src_dir / "p12_harness.cpp"
        harness_cpp.write_text(
            r"""#if defined(__GNUC__)
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#endif
#include <NvInfer.h>
#include <cstdint>
#include <vector>

extern "C" bool initLibOtTrtPlugins(void* logger, const char* libNamespace);

extern "C" int verify_p12_trt(
    const float* q, const float* k, const float* v, float* fa_out,
    const float* a, const uint8_t* bq_q3k, const uint8_t* sc_q3k, float* y_q3k,
    const uint8_t* bq_iq4, const uint8_t* sc_iq4, float* y_iq4
) {
    initLibOtTrtPlugins(nullptr, "");
    auto* reg = nvinfer1::getPluginRegistry();

    auto* fa_cr = reg->getPluginCreator("FlashAttention", "1", "");
    if (!fa_cr) return 10;
    int32_t qh = 4, kvh = 2, causal = 1, win = 4;
    float sc = 0.25f, cap = 20.0f;
    std::vector<nvinfer1::PluginField> fa_f = {
        {"q_num_heads", &qh, nvinfer1::PluginFieldType::kINT32, 1},
        {"kv_num_heads", &kvh, nvinfer1::PluginFieldType::kINT32, 1},
        {"is_causal", &causal, nvinfer1::PluginFieldType::kINT32, 1},
        {"window_size", &win, nvinfer1::PluginFieldType::kINT32, 1},
        {"scale", &sc, nvinfer1::PluginFieldType::kFLOAT32, 1},
        {"softcap", &cap, nvinfer1::PluginFieldType::kFLOAT32, 1},
    };
    nvinfer1::PluginFieldCollection fa_fc{(int32_t)fa_f.size(), fa_f.data()};
    auto* fa_b = fa_cr->createPlugin("fa_test", &fa_fc);
    if (!fa_b) return 11;
    std::vector<uint8_t> fa_ser(fa_b->getSerializationSize());
    fa_b->serialize(fa_ser.data());
    fa_b->destroy();
    auto* fa_p = static_cast<nvinfer1::IPluginV2DynamicExt*>(fa_cr->deserializePlugin("fa_d", fa_ser.data(), fa_ser.size()));
    if (!fa_p) return 12;

    nvinfer1::PluginTensorDesc fa_io[4]{};
    fa_io[0].dims.nbDims = 3; fa_io[0].dims.d[0] = 1; fa_io[0].dims.d[1] = 8; fa_io[0].dims.d[2] = 64; fa_io[0].type = nvinfer1::DataType::kFLOAT;
    fa_io[1].dims.nbDims = 3; fa_io[1].dims.d[0] = 1; fa_io[1].dims.d[1] = 8; fa_io[1].dims.d[2] = 32; fa_io[1].type = nvinfer1::DataType::kFLOAT;
    fa_io[2].dims.nbDims = 3; fa_io[2].dims.d[0] = 1; fa_io[2].dims.d[1] = 8; fa_io[2].dims.d[2] = 32; fa_io[2].type = nvinfer1::DataType::kFLOAT;
    fa_io[3].dims.nbDims = 3; fa_io[3].dims.d[0] = 1; fa_io[3].dims.d[1] = 8; fa_io[3].dims.d[2] = 64; fa_io[3].type = nvinfer1::DataType::kFLOAT;
    nvinfer1::DynamicPluginTensorDesc fa_din[3]{}, fa_dout[1]{};
    fa_p->configurePlugin(fa_din, 3, fa_dout, 1);
    const void* fa_ins[3] = {q, k, v};
    void* fa_outs[1] = {fa_out};
    if (fa_p->enqueue(fa_io, &fa_io[3], fa_ins, fa_outs, nullptr, nullptr) != 0) return 13;
    fa_p->destroy();

    auto* mm_cr = reg->getPluginCreator("MatMulNBits", "1", "");
    if (!mm_cr) return 20;
    auto run_mm = [&](int32_t blk, int d1, int qb, int sb, const uint8_t* bq, const uint8_t* bsc, float* y_out) -> int {
        int32_t K = 256, N = 16, bits = 4, aq = 1;
        std::vector<nvinfer1::PluginField> mf = {
            {"K", &K, nvinfer1::PluginFieldType::kINT32, 1},
            {"N", &N, nvinfer1::PluginFieldType::kINT32, 1},
            {"block_size", &blk, nvinfer1::PluginFieldType::kINT32, 1},
            {"bits", &bits, nvinfer1::PluginFieldType::kINT32, 1},
            {"act_quant", &aq, nvinfer1::PluginFieldType::kINT32, 1},
        };
        nvinfer1::PluginFieldCollection mfc{(int32_t)mf.size(), mf.data()};
        auto* mp = static_cast<nvinfer1::IPluginV2DynamicExt*>(mm_cr->createPlugin("mm", &mfc));
        if (!mp) return 21;
        nvinfer1::PluginTensorDesc mio[4]{};
        mio[0].dims.nbDims = 3; mio[0].dims.d[0] = 1; mio[0].dims.d[1] = 20; mio[0].dims.d[2] = 256; mio[0].type = nvinfer1::DataType::kFLOAT;
        mio[1].dims.nbDims = 3; mio[1].dims.d[0] = 16; mio[1].dims.d[1] = d1; mio[1].dims.d[2] = qb; mio[1].type = nvinfer1::DataType::kUINT8;
        mio[2].dims.nbDims = 3; mio[2].dims.d[0] = 16; mio[2].dims.d[1] = d1; mio[2].dims.d[2] = sb; mio[2].type = nvinfer1::DataType::kUINT8;
        mio[3].dims.nbDims = 3; mio[3].dims.d[0] = 1; mio[3].dims.d[1] = 20; mio[3].dims.d[2] = 16; mio[3].type = nvinfer1::DataType::kFLOAT;
        nvinfer1::DynamicPluginTensorDesc mdin[3]{}, mdout[1]{};
        mp->configurePlugin(mdin, 3, mdout, 1);
        const void* mins[3] = {a, bq, bsc};
        void* mouts[1] = {y_out};
        int rc = mp->enqueue(mio, &mio[3], mins, mouts, nullptr, nullptr);
        mp->destroy();
        return rc;
    };
    if (run_mm(256, 1, 96, 14, bq_q3k, sc_q3k, y_q3k) != 0) return 22;
    if (run_mm(32, 8, 16, 2, bq_iq4, sc_iq4, y_iq4) != 0) return 23;
    return 0;
}
""",
            encoding="utf-8",
        )
        harness_so = abi_dir / f"libp12_harness_v{trt_major}.so"
        subprocess.run(
            ["g++", "-std=c++20", "-O2", "-fPIC", "-shared", "-Wall", "-Wextra", "-Werror",
             f"-I{inc_dir}", str(harness_cpp), str(mock_so), str(plug_so), "-o", str(harness_so)],
            check=True,
        )

        child_py = abi_dir / "run_child_p12.py"
        child_py.write_text(
            r"""import ctypes, sys
import numpy as np
mock_p, plug_p, harn_p, npz_in, npz_out = sys.argv[1:6]
ctypes.CDLL(mock_p, mode=ctypes.RTLD_GLOBAL)
ctypes.CDLL(plug_p, mode=ctypes.RTLD_GLOBAL)
hlib = ctypes.CDLL(harn_p)
d = np.load(npz_in)
q, k, v = np.ascontiguousarray(d["q"]), np.ascontiguousarray(d["k"]), np.ascontiguousarray(d["v"])
a = np.ascontiguousarray(d["a"])
bq3, sc3 = np.ascontiguousarray(d["bq3"]), np.ascontiguousarray(d["sc3"])
biq, sciq = np.ascontiguousarray(d["biq"]), np.ascontiguousarray(d["sciq"])
fa_out = np.zeros((1, 8, 64), dtype=np.float32)
yq3 = np.zeros((1, 20, 16), dtype=np.float32)
yiq = np.zeros((1, 20, 16), dtype=np.float32)
rc = hlib.verify_p12_trt(
    ctypes.c_void_p(q.ctypes.data), ctypes.c_void_p(k.ctypes.data), ctypes.c_void_p(v.ctypes.data), ctypes.c_void_p(fa_out.ctypes.data),
    ctypes.c_void_p(a.ctypes.data), ctypes.c_void_p(bq3.ctypes.data), ctypes.c_void_p(sc3.ctypes.data), ctypes.c_void_p(yq3.ctypes.data),
    ctypes.c_void_p(biq.ctypes.data), ctypes.c_void_p(sciq.ctypes.data), ctypes.c_void_p(yiq.ctypes.data),
)
assert rc == 0, f"rc={rc}"
np.savez(npz_out, fa_out=fa_out, yq3=yq3, yiq=yiq)
""",
            encoding="utf-8",
        )
        in_npz = abi_dir / "in.npz"
        out_npz = abi_dir / "out.npz"
        np.savez(in_npz, q=q, k=k, v=v, a=a_mat, bq3=bq3, sc3=sc3, biq=biq, sciq=sciq)
        subprocess.run(["python3", str(child_py), str(mock_so), str(plug_so), str(harness_so), str(in_npz), str(out_npz)], check=True)
        got = np.load(out_npz)
        assert np.max(np.abs(got["fa_out"] - fa_ref)) < 1e-4
        assert np.max(np.abs(got["yq3"] - ref_q3)) < 1e-4
        assert np.max(np.abs(got["yiq"] - ref_iq)) < 1e-4


def test_group2_q3k_iq4nl_and_gguf_zero_loss_streaming(tmp_path: Path):
    assert len(KVALUES_IQ4NL) == 16 and int(KVALUES_IQ4NL[0]) == -127 and int(KVALUES_IQ4NL[-1]) == 113
    rng = np.random.default_rng(77)
    w = (rng.standard_normal((256, 32)) * 0.15).astype(np.float32)

    bq3, sc3 = pack_weights_q3_k(w)
    assert (bq3.nbytes + sc3.nbytes) * 8.0 / w.size == 3.4375
    w3 = dequantize_weights_q3_k(bq3, sc3, K=256, N=32)
    cos3 = float(np.sum(w * w3) / (np.linalg.norm(w) * np.linalg.norm(w3)))
    assert cos3 > 0.96

    biq, sciq = pack_weights_iq4_nl(w)
    assert (biq.nbytes + sciq.nbytes) * 8.0 / w.size == 4.5
    wiq = dequantize_weights_iq4_nl(biq, sciq, K=256, N=32)
    cos_iq = float(np.sum(w * wiq) / (np.linalg.norm(w) * np.linalg.norm(wiq)))
    assert cos_iq > 0.99

    H, I, V = 256, 256, 64
    meta = {
        "general.architecture": (8, "llama"),
        "llama.embedding_length": (4, H),
        "llama.feed_forward_length": (4, I),
        "llama.block_count": (4, 1),
        "llama.attention.head_count": (4, 4),
        "llama.attention.head_count_kv": (4, 2),
        "llama.attention.layer_norm_rms_epsilon": (6, 1e-5),
        "tokenizer.ggml.model": (8, "gpt2"),
        "tokenizer.ggml.tokens": (9, (8, [f"tok_{i}" for i in range(V)])),
        "tokenizer.ggml.merges": (9, (8, [])),
        "tokenizer.ggml.bos_token_id": (4, 1),
        "tokenizer.ggml.eos_token_id": (4, 2),
    }
    for label, gtype, pfn in [
        ("q3_k", GGML_TYPE_Q3_K, pack_gguf_q3_k_blocks),
        ("iq4_nl", GGML_TYPE_IQ4_NL, pack_gguf_iq4_nl_blocks),
        ("q4_k", GGML_TYPE_Q4_K, pack_gguf_q4_k_blocks),
        ("q8_0", GGML_TYPE_Q8_0, pack_gguf_q8_0_blocks),
    ]:
        mk = lambda r, c, f=pfn: f((rng.standard_normal((r, c)) * 0.05).astype(np.float32))
        gt = [
            ("token_embd.weight", (V, H), GGML_TYPE_F32, (rng.standard_normal((V, H)) * 0.05).astype(np.float32)),
            ("output_norm.weight", (H,), GGML_TYPE_F32, np.ones((H,), dtype=np.float32)),
            ("output.weight", (V, H), gtype, mk(V, H)),
            ("blk.0.attn_norm.weight", (H,), GGML_TYPE_F32, np.ones((H,), dtype=np.float32)),
            ("blk.0.ffn_norm.weight", (H,), GGML_TYPE_F32, np.ones((H,), dtype=np.float32)),
            ("blk.0.attn_q.weight", (H, H), gtype, mk(H, H)),
            ("blk.0.attn_k.weight", (H // 2, H), gtype, mk(H // 2, H)),
            ("blk.0.attn_v.weight", (H // 2, H), gtype, mk(H // 2, H)),
            ("blk.0.attn_output.weight", (H, H), gtype, mk(H, H)),
            ("blk.0.ffn_gate.weight", (I, H), gtype, mk(I, H)),
            ("blk.0.ffn_up.weight", (I, H), gtype, mk(I, H)),
            ("blk.0.ffn_down.weight", (H, I), gtype, mk(H, I)),
        ]
        gguf_p = tmp_path / f"m_{label}.gguf"
        save_gguf_file(gguf_p, metadata=meta, tensors=gt)
        ot_p = tmp_path / f"m_{label}.otplan"
        bpe_p = tmp_path / f"m_{label}.otbpe"
        info = convert_gguf_to_otplan(gguf_p, ot_p, output_otbpe_path=bpe_p, max_seq_len=32, kv_dtype="float32", act_quant=True)
        assert info["zero_loss_transcoded_tensors"] == 8 and bpe_p.exists()
        ids = rng.integers(0, V, size=(1, 18), dtype=np.int64)
        oc = OTPlanSession(str(ot_p), device="cpu").run(ids).data
        og = OTPlanSession(str(ot_p), device="cuda").run(ids).data
        assert np.max(np.abs(oc - og)) < (2.5e-2 if label == "iq4_nl" else 1e-4)


def test_group3_prefix_kv_cache_paged_scheduler_and_otplan_serve(tmp_path: Path):
    hf_dir = tmp_path / "hf_g3"
    cfg, tensors = _write_synthetic_hf_model(hf_dir, V=128, seed=105)
    bpe_p = _write_ascii_otbpe(tmp_path / "tok.otbpe", 128)
    ot_p = tmp_path / "g3.otplan"
    convert_hf_safetensors_to_otplan(hf_dir, ot_p, bits=4, quant_format="iq4_nl", max_seq_len=256, stateful_kv=True, kv_dtype="float16", logits_tail_k=8)

    for dev in ("cpu", "cuda"):
        s_ref = OTPlanSession(str(ot_p), device=dev)
        s_cac = OTPlanSession(str(ot_p), device=dev)
        pc = PrefixKVCache(block_tokens=4, max_entries=16)
        pfx = [1, 4, 8, 12, 16, 20, 24, 28]
        _, st1 = pc.prefill_with_cache(s_cac, [pfx + [5, 6, 7]])
        assert st1["cached_tokens"] == 0
        out2, st2 = pc.prefill_with_cache(s_cac, [pfx + [9, 10, 11]])
        assert st2["cached_tokens"] == 8
        ref2 = s_ref.run_dynamic(np.array([pfx + [9, 10, 11]], dtype=np.int64))
        assert np.max(np.abs(out2.data[:, -1:, :] - ref2.data[:, -1:, :])) == 0.0

        snap_p = tmp_path / f"s_{dev}.otkv"
        s_ref.reset_state()
        s_ref.run_dynamic(np.array([pfx], dtype=np.int64))
        s_ref.save_kv_snapshot(snap_p, pfx)
        s_ld = OTPlanSession(str(ot_p), device=dev)
        assert s_ld.load_kv_snapshot(snap_p) == pfx
        out_ld = s_ld.run_dynamic(np.array([[9, 10, 11]], dtype=np.int64))
        assert np.max(np.abs(out_ld.data[:, -1:, :] - ref2.data[:, -1:, :])) == 0.0

    cb1 = ContinuousBatchEngine(tensors, cfg, num_kv_blocks=64, block_size=4, quantize_weights=False)
    cb1.add_request("a", [1, 4, 8, 12, 16, 20, 24, 28, 3, 5], max_new_tokens=4)
    solo_a = cb1.run_until_complete()["a"].generated_ids

    cb2 = ContinuousBatchEngine(tensors, cfg, num_kv_blocks=64, block_size=4, quantize_weights=False)
    cb2.add_request("b", [1, 4, 8, 12, 16, 20, 24, 28, 7, 9, 11], max_new_tokens=6)
    solo_b = cb2.run_until_complete()["b"].generated_ids

    cbb = ContinuousBatchEngine(tensors, cfg, num_kv_blocks=64, block_size=4, quantize_weights=False)
    cbb.add_request("a", [1, 4, 8, 12, 16, 20, 24, 28, 3, 5], max_new_tokens=4)
    cbb.add_request("b", [1, 4, 8, 12, 16, 20, 24, 28, 7, 9, 11], max_new_tokens=6)
    cbb.step()
    cbb.add_request("c", [1, 4, 8, 12, 33, 34], max_new_tokens=3)
    res = cbb.run_until_complete()
    assert res["a"].generated_ids == solo_a and res["b"].generated_ids == solo_b
    assert res["b"].cached_prefix_tokens == 8 and res["c"].cached_prefix_tokens == 4
    assert cbb.max_observed_batch_size == 3

    serve_bin = REPO_ROOT / "otplan_serve"
    assert serve_bin.exists()
    port_file = tmp_path / "serve_port.txt"
    proc = subprocess.Popen(
        [
            str(serve_bin),
            "--model", str(ot_p),
            "--tokenizer", str(bpe_p),
            "--backend", str(_compile_cuda_sim_backend(tmp_path)),
            "--prefix-cache-block", "4",
            "--port", "0",
            "--port-file", str(port_file),
            "--max-requests", "4",
            "--quiet",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        for _ in range(50):
            if port_file.exists() and port_file.read_text().strip():
                break
            time.sleep(0.05)
        port = int(port_file.read_text().strip())
        base = f"http://127.0.0.1:{port}"

        with urllib.request.urlopen(f"{base}/health") as r:
            assert json.loads(r.read().decode())["status"] == "ok"
        with urllib.request.urlopen(f"{base}/v1/models") as r:
            assert json.loads(r.read().decode())["object"] == "list"

        sys_m = {"role": "system", "content": "Output valid sensor JSON."}
        schema = {
            "type": "object",
            "properties": {"ok": {"type": "boolean"}, "tag": {"type": "string", "enum": ["a", "b"]}},
            "required": ["ok", "tag"],
            "additionalProperties": False,
        }
        req_js = urllib.request.Request(
            f"{base}/v1/chat/completions",
            data=json.dumps({
                "messages": [sys_m, {"role": "user", "content": "q1"}],
                "max_tokens": 64,
                "temperature": 0.0,
                "response_format": {"type": "json_schema", "json_schema": {"name": "s", "schema": schema}},
            }).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req_js) as r:
            resp_js = json.loads(r.read().decode())
        obj = json.loads(resp_js["choices"][0]["message"]["content"])
        assert isinstance(obj["ok"], bool) and obj["tag"] in ("a", "b")

        req_sse = urllib.request.Request(
            f"{base}/v1/chat/completions",
            data=json.dumps({
                "messages": [sys_m, {"role": "user", "content": "q2"}],
                "max_tokens": 8,
                "temperature": 0.0,
                "stream": True,
            }).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        done_seen = False
        cached_toks = 0
        sse_pieces = []
        with urllib.request.urlopen(req_sse) as r:
            for raw_ln in r:
                ln = raw_ln.decode("utf-8").strip()
                if not ln.startswith("data: "):
                    continue
                pl = ln[6:]
                if pl == "[DONE]":
                    done_seen = True
                    break
                ev = json.loads(pl)
                d = ev["choices"][0]["delta"]
                if "content" in d:
                    sse_pieces.append(d["content"])
                if "usage" in ev:
                    cached_toks = ev["usage"]["prompt_tokens_details"]["cached_tokens"]
        assert done_seen and cached_toks >= 8 and len("".join(sse_pieces)) > 0
        proc.wait(timeout=5)
        assert proc.returncode == 0
    finally:
        if proc.poll() is None:
            proc.kill()


def test_group4_multimodal_vlm_audio_and_heterogeneous_draft_speculative(tmp_path: Path):
    rng = np.random.default_rng(404)
    pos3d = build_vlm_3d_position_ids([10, 100, 100, 100, 100, 20], image_token_id=100, grid_thw=(1, 2, 2))
    assert pos3d.shape == (3, 1, 6)
    assert pos3d[:, 0, 1].tolist() == [1, 1, 1] and pos3d[:, 0, 4].tolist() == [1, 2, 2]
    assert pos3d[:, 0, 5].tolist() == [3, 3, 3]

    cos_c = np.ones((16, 8), dtype=np.float32)
    sin_c = np.zeros((16, 8), dtype=np.float32)
    x_in = rng.standard_normal((1, 6, 32)).astype(np.float32)
    y_mrope = apply_vlm_multimodal_rope(x_in, cos_c, sin_c, pos3d, num_heads=2, mrope_section=(2, 3, 3))
    assert np.max(np.abs(y_mrope - x_in)) < 1e-6

    hf_dir = tmp_path / "hf_vlm"
    _, tensors = _write_synthetic_hf_model(hf_dir, H=64, I=128, V=128, L=2, seed=55)
    bpe_p = _write_ascii_otbpe(tmp_path / "vlm.otbpe", 128)

    vis_weights = {
        "patch_weight": (rng.standard_normal((32, 3, 4, 4)) * 0.05).astype(np.float32),
        "patch_bias": np.zeros((32,), dtype=np.float32),
        "pos_embed": (rng.standard_normal((16, 32)) * 0.02).astype(np.float32),
        "ln1_scale": np.ones((32,), dtype=np.float32),
        "ln1_bias": np.zeros((32,), dtype=np.float32),
        "wq": (rng.standard_normal((32, 32)) * 0.05).astype(np.float32),
        "wk": (rng.standard_normal((32, 32)) * 0.05).astype(np.float32),
        "wv": (rng.standard_normal((32, 32)) * 0.05).astype(np.float32),
        "wo": (rng.standard_normal((32, 32)) * 0.05).astype(np.float32),
        "ln2_scale": np.ones((32,), dtype=np.float32),
        "ln2_bias": np.zeros((32,), dtype=np.float32),
        "fc1": (rng.standard_normal((32, 64)) * 0.05).astype(np.float32),
        "fc2": (rng.standard_normal((64, 32)) * 0.05).astype(np.float32),
        "merge_proj_weight": (rng.standard_normal((128, 64)) * 0.05).astype(np.float32),
        "merge_proj_bias": np.zeros((64,), dtype=np.float32),
    }
    vis_ot = tmp_path / "vision.otplan"
    vis_info = export_vision_encoder_to_otplan(vis_ot, vis_weights)
    assert vis_info["merged_vision_tokens"] == 4

    aud_weights = {
        "mel_fb": np.abs(rng.standard_normal((16, 33)).astype(np.float32)) * 0.1,
        "proj_w1": (rng.standard_normal((16, 32)) * 0.05).astype(np.float32),
        "proj_b1": np.zeros((32,), dtype=np.float32),
        "proj_w2": (rng.standard_normal((32, 64)) * 0.05).astype(np.float32),
        "proj_b2": np.zeros((64,), dtype=np.float32),
    }
    aud_ot = tmp_path / "audio.otplan"
    aud_info = export_audio_encoder_to_otplan(aud_ot, aud_weights)
    assert aud_info["audio_frames"] == 11

    llm_emb_ot = tmp_path / "llm_embeds.otplan"
    emb_npy = tmp_path / "embed.npy"
    export_multimodal_llm_to_otplan(hf_dir, llm_emb_ot, emb_npy, quant_format="iq4_nl", max_seq_len=64)

    img = rng.standard_normal((1, 3, 16, 16)).astype(np.float32)
    wav = rng.standard_normal((1, 320)).astype(np.float32) * 0.2
    vlm_cpu = MultimodalVLMSession(llm_emb_ot, emb_npy, vision_otplan_path=vis_ot, audio_otplan_path=aud_ot, device="cpu")
    vlm_gpu = MultimodalVLMSession(llm_emb_ot, emb_npy, vision_otplan_path=vis_ot, audio_otplan_path=aud_ot, device="cuda", encoder_device="cpu")
    gen_c, m_c = vlm_cpu.generate([1, 100, 15, 101, 20], pixel_values=img, waveform=wav, max_new_tokens=5)
    gen_g, m_g = vlm_gpu.generate([1, 100, 15, 101, 20], pixel_values=img, waveform=wav, max_new_tokens=5)
    assert m_c["vision_tokens"] == 4 and m_c["audio_tokens"] == 11
    assert gen_c == gen_g and len(gen_c) == 5

    emb_bin = tmp_path / "embed.bin"
    np.load(emb_npy).astype(np.float32).tofile(emb_bin)
    img_bin = tmp_path / "img.bin"
    img.astype(np.float32).tofile(img_bin)
    chat_bin = REPO_ROOT / "otplan_chat"
    res_vlm_cli = subprocess.run(
        [
            str(chat_bin),
            "--model", str(llm_emb_ot),
            "--tokenizer", str(bpe_p),
            "--backend", str(_compile_cuda_sim_backend(tmp_path)),
            "--vision-model", str(vis_ot),
            "--embed-table", str(emb_bin),
            "--image-f32", str(img_bin),
            "--prompt", "hi",
            "--max-new-tokens", "4",
            "--json-stats",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    st_vlm = json.loads(res_vlm_cli.stderr.strip().splitlines()[-1])
    assert st_vlm["vision_tokens"] == 4 and st_vlm["generated_tokens"] == 4

    target_ot = tmp_path / "target_ids.otplan"
    draft_same_ot = tmp_path / "draft_same.otplan"
    draft_q3_ot = tmp_path / "draft_q3.otplan"
    convert_hf_safetensors_to_otplan(hf_dir, target_ot, bits=4, quant_format="iq4_nl", max_seq_len=96, stateful_kv=True, kv_dtype="float16", logits_tail_k=8)
    convert_hf_safetensors_to_otplan(hf_dir, draft_same_ot, bits=4, quant_format="iq4_nl", max_seq_len=96, stateful_kv=True, kv_dtype="float16", logits_tail_k=2)
    convert_hf_safetensors_to_otplan(hf_dir, draft_q3_ot, bits=4, quant_format="q3_k", max_seq_len=96, stateful_kv=True, kv_dtype="float16", logits_tail_k=2)

    prompt = [1, 8, 14, 22, 35, 41]
    base_sess = OTPlanSession(str(target_ot), device="cuda")
    l0 = base_sess.run_dynamic(np.array([prompt], dtype=np.int64)).data
    ref_ids = [int(np.argmax(l0[0, -1]))]
    for _ in range(11):
        li = base_sess.run_dynamic(np.array([[ref_ids[-1]]], dtype=np.int64)).data
        ref_ids.append(int(np.argmax(li[0, -1])))

    spec_same = DraftSpeculativeSession(target_ot, draft_same_ot, target_device="cuda", draft_device="cpu", draft_k=3)
    ids_same, meta_same = spec_same.generate(prompt, max_new_tokens=12)
    assert ids_same == ref_ids
    assert meta_same["target_forward_passes"] < 10 and meta_same["acceptance_rate"] == 1.0

    spec_q3 = DraftSpeculativeSession(target_ot, draft_q3_ot, target_device="cuda", draft_device="cpu", draft_k=3)
    ids_q3, _ = spec_q3.generate(prompt, max_new_tokens=12)
    assert ids_q3 == ref_ids

    r_base = subprocess.run(
        [
            str(chat_bin), "--model", str(target_ot), "--tokenizer", str(bpe_p),
            "--backend", str(_compile_cuda_sim_backend(tmp_path)),
            "--prompt", "test speculative", "--max-new-tokens", "12",
            "--temp", "0", "--top-k", "1", "--rep-penalty", "1.0", "--json-stats", "--quiet",
        ],
        capture_output=True, text=True, check=True,
    )
    r_draft = subprocess.run(
        [
            str(chat_bin), "--model", str(target_ot), "--tokenizer", str(bpe_p),
            "--backend", str(_compile_cuda_sim_backend(tmp_path)),
            "--draft-model", str(draft_same_ot), "--draft-backend", str(REPO_ROOT / "tensor_ops.so"),
            "--spec-k", "3", "--prompt", "test speculative", "--max-new-tokens", "12",
            "--temp", "0", "--top-k", "1", "--rep-penalty", "1.0", "--json-stats", "--quiet",
        ],
        capture_output=True, text=True, check=True,
    )
    assert r_base.stdout == r_draft.stdout
    st_base = json.loads(r_base.stderr.strip().splitlines()[-1])
    st_draft = json.loads(r_draft.stderr.strip().splitlines()[-1])
    assert st_draft["draft_model"] is True
    assert st_draft["spec_accepted"] > 0
    assert st_draft["forward_passes"] < st_base["forward_passes"]
