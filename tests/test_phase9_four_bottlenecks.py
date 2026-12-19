import ctypes
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import numpy as np
import pytest

import nn
from nn import Graph, Tensor
from nn.Operators import Constant, RMSNormalization
from nn.hf_converter import (
    convert_hf_safetensors_to_otplan,
    save_safetensors_file,
    stream_hf_safetensors_to_otplan,
)
from nn.llm_ops import GeGLU, MatMulNBits
from nn.llm_tools import _compute_sqnr_db, pack_weights_nbits
from nn.otplan import OTPlanSession, set_otplan_trt_shim_path
from nn.trt_backend import export_trt_hybrid_to_otplan, partition_for_tensorrt
from nn.trt_plugin_template import generate_trt_llm_plugins_source
from nn.vlm_ops import QuantizedKVAttention
from tools.orin_e2e_bench import run_benchmark

REPO_ROOT = Path(__file__).resolve().parents[1]


def _ensure_sim_cuda_lib(tmp_dir: Path) -> Path:
    out_so = tmp_dir / "tensor_ops_cuda_p9.so"
    subprocess.run(
        ["bash", "--norc", str(REPO_ROOT / "tools" / "commands" / "build_cuda_runtime.sh"), "--simulate-host", "--output", str(out_so)],
        cwd=str(REPO_ROOT),
        check=True,
        capture_output=True,
        text=True,
    )
    return out_so


def test_bottleneck1_inplace_strided_kv_zero_prefix_copy_and_zero_arena_kv_bloat(tmp_path):
    rng = np.random.default_rng(9001)
    vocab, hidden, inter, n_layers, qh, kvh, hd, max_seq = 128, 64, 128, 4, 4, 2, 16, 128
    cfg = {
        "model_type": "qwen2",
        "vocab_size": vocab,
        "hidden_size": hidden,
        "intermediate_size": inter,
        "num_hidden_layers": n_layers,
        "num_attention_heads": qh,
        "num_key_value_heads": kvh,
        "head_dim": hd,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "tie_word_embeddings": True,
    }
    ckpt = tmp_path / "b1_ckpt"
    ckpt.mkdir()
    (ckpt / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    tensors = {
        "model.embed_tokens.weight": (rng.standard_normal((vocab, hidden)) * 0.05).astype(np.float32),
        "model.norm.weight": np.ones((hidden,), dtype=np.float32),
    }
    for i in range(n_layers):
        p = f"model.layers.{i}."
        tensors[f"{p}input_layernorm.weight"] = np.ones((hidden,), dtype=np.float32)
        tensors[f"{p}self_attn.q_proj.weight"] = (rng.standard_normal((qh * hd, hidden)) * 0.05).astype(np.float32)
        tensors[f"{p}self_attn.k_proj.weight"] = (rng.standard_normal((kvh * hd, hidden)) * 0.05).astype(np.float32)
        tensors[f"{p}self_attn.v_proj.weight"] = (rng.standard_normal((kvh * hd, hidden)) * 0.05).astype(np.float32)
        tensors[f"{p}self_attn.o_proj.weight"] = (rng.standard_normal((hidden, qh * hd)) * 0.05).astype(np.float32)
        tensors[f"{p}post_attention_layernorm.weight"] = np.ones((hidden,), dtype=np.float32)
        tensors[f"{p}mlp.gate_proj.weight"] = (rng.standard_normal((inter, hidden)) * 0.05).astype(np.float32)
        tensors[f"{p}mlp.up_proj.weight"] = (rng.standard_normal((inter, hidden)) * 0.05).astype(np.float32)
        tensors[f"{p}mlp.down_proj.weight"] = (rng.standard_normal((hidden, inter)) * 0.05).astype(np.float32)
    save_safetensors_file(ckpt / "model.safetensors", tensors)

    stateless_plan = tmp_path / "stateless_fp32.otplan"
    stateful_fp32 = tmp_path / "stateful_fp32.otplan"
    stateful_fp16 = tmp_path / "stateful_fp16.otplan"
    stateful_i8 = tmp_path / "stateful_i8.otplan"

    meta_stateless = convert_hf_safetensors_to_otplan(ckpt, stateless_plan, bits=None, vocab_dtype="float32", stateful_kv=False, batch_size=2, max_seq_len=max_seq)
    meta_fp32 = stream_hf_safetensors_to_otplan(ckpt, stateful_fp32, bits=None, vocab_dtype="float32", kv_dtype="float32", batch_size=2, max_seq_len=max_seq)
    meta_fp16 = stream_hf_safetensors_to_otplan(ckpt, stateful_fp16, bits=None, vocab_dtype="float16", kv_dtype="float16", batch_size=2, max_seq_len=max_seq)
    meta_i8 = stream_hf_safetensors_to_otplan(ckpt, stateful_i8, bits=8, vocab_dtype="q8", kv_dtype="int8", batch_size=2, max_seq_len=max_seq)

    assert meta_fp32["otplan"]["arena_stats"]["arena_pooled_bytes"] == meta_stateless["otplan"]["arena_stats"]["arena_pooled_bytes"]
    assert meta_fp16["otplan"]["arena_stats"]["arena_pooled_bytes"] == meta_stateless["otplan"]["arena_stats"]["arena_pooled_bytes"]
    assert meta_i8["otplan"]["arena_stats"]["arena_pooled_bytes"] <= meta_stateless["otplan"]["arena_stats"]["arena_pooled_bytes"]

    full_seq = np.array(
        [
            [3, 7, 11, 15, 19, 23, 27, 31, 35, 39],
            [4, 8, 12, 16, 20, 24, 28, 32, 36, 40],
        ],
        dtype=np.int64,
    )
    with OTPlanSession(stateless_plan, device="cpu") as ref_s:
        dense_logits = ref_s.run_dynamic(full_seq).data

    cuda_so = _ensure_sim_cuda_lib(tmp_path)
    try:
        nn.load_cuda_backend(str(cuda_so))
        for dev, uma_mode in [("cpu", False), ("cuda", False), ("cuda", True)]:
            if dev == "cuda":
                nn.cuda_set_uma_zero_copy(uma_mode)
            with OTPlanSession(stateful_fp32, device=dev) as s32, OTPlanSession(stateful_fp16, device=dev) as s16, OTPlanSession(stateful_i8, device=dev) as si8:
                assert s32.kv_inplace_active is True
                assert s16.kv_inplace_active is True
                assert si8.kv_inplace_active is True

                p_len = 6
                y32_p = s32.run_dynamic(full_seq[:, :p_len]).data
                y16_p = s16.run_dynamic(full_seq[:, :p_len]).data
                yi8_p = si8.run_dynamic(full_seq[:, :p_len]).data
                np.testing.assert_allclose(y32_p, dense_logits[:, :p_len, :], rtol=1e-5, atol=1e-5)
                assert _compute_sqnr_db(dense_logits[:, :p_len, :], y16_p) > 55.0
                assert _compute_sqnr_db(dense_logits[:, :p_len, :], yi8_p) > 33.0

                if dev == "cuda":
                    nn.cuda_reset_stats()
                for step_i in range(p_len, full_seq.shape[1]):
                    tok = full_seq[:, step_i : step_i + 1]
                    d32 = s32.run_dynamic(tok).data
                    d16 = s16.run_dynamic(tok).data
                    di8 = si8.run_dynamic(tok).data
                    ref_step = dense_logits[:, step_i : step_i + 1, :]
                    np.testing.assert_allclose(d32, ref_step, rtol=1e-5, atol=1e-5)
                    assert _compute_sqnr_db(ref_step, d16) > 55.0
                    assert _compute_sqnr_db(ref_step, di8) > 31.5
                    assert s32.state_seq_len == step_i + 1
                    assert si8.state_seq_len == step_i + 1

                s32.reset_state()
                assert s32.state_seq_len == 0
                y32_again = s32.run_dynamic(full_seq[:, :p_len]).data
                np.testing.assert_allclose(y32_again, dense_logits[:, :p_len, :], rtol=1e-5, atol=1e-5)
    finally:
        nn.unload_cuda_backend()


def _write_synthetic_trt_cuda_headers(inc_dir: Path, trt_major: int) -> None:
    (inc_dir / "NvInferVersion.h").write_text(
        f"""#ifndef NV_INFER_VERSION_H
#define NV_INFER_VERSION_H
#define NV_TENSORRT_MAJOR {trt_major}
#define NV_TENSORRT_MINOR 4
#define NV_TENSORRT_PATCH 0
#endif
""",
        encoding="utf-8",
    )
    (inc_dir / "cuda_fp16.h").write_text(
        """#ifndef MOCK_CUDA_FP16_H
#define MOCK_CUDA_FP16_H
#include <cstdint>
struct __half { uint16_t x; };
#endif
""",
        encoding="utf-8",
    )
    (inc_dir / "cuda_runtime.h").write_text(
        """#ifndef MOCK_CUDA_RUNTIME_H
#define MOCK_CUDA_RUNTIME_H
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#define CUDART_VERSION 12020
typedef int cudaError_t;
static const cudaError_t cudaSuccess = 0;
static const cudaError_t cudaErrorInvalidValue = 1;
typedef void* cudaStream_t;
static const unsigned int cudaStreamNonBlocking = 1;

enum cudaMemcpyKind {
    cudaMemcpyHostToHost = 0,
    cudaMemcpyHostToDevice = 1,
    cudaMemcpyDeviceToHost = 2,
    cudaMemcpyDeviceToDevice = 3
};

enum cudaMemoryType {
    cudaMemoryTypeUnregistered = 0,
    cudaMemoryTypeHost = 1,
    cudaMemoryTypeDevice = 2,
    cudaMemoryTypeManaged = 3
};

struct cudaPointerAttributes {
    cudaMemoryType type;
    int device;
    void* devicePointer;
    void* hostPointer;
};

extern "C" {
cudaError_t cudaGetLastError(void);
cudaError_t cudaStreamCreateWithFlags(cudaStream_t* pStream, unsigned int flags);
cudaError_t cudaStreamDestroy(cudaStream_t stream);
cudaError_t cudaStreamSynchronize(cudaStream_t stream);
cudaError_t cudaMalloc(void** devPtr, size_t size);
cudaError_t cudaFree(void* devPtr);
cudaError_t cudaMemcpyAsync(void* dst, const void* src, size_t count, cudaMemcpyKind kind, cudaStream_t stream);
cudaError_t cudaPointerGetAttributes(cudaPointerAttributes* attr, const void* ptr);
void mock_register_uma_ptr(const void* ptr);
void mock_reset_cuda_counters(void);
int mock_get_malloc_count(void);
int mock_get_memcpy_count(void);
int mock_get_sync_count(void);
int mock_get_profile_switch_count(void);
}
#endif
""",
        encoding="utf-8",
    )
    (inc_dir / "NvInfer.h").write_text(
        """#ifndef MOCK_NV_INFER_H
#define MOCK_NV_INFER_H
#include <cstddef>
#include <cstdint>
#include "NvInferVersion.h"
#include "cuda_runtime.h"

namespace nvinfer1 {

class ILogger {
public:
    enum class Severity : int32_t { kINTERNAL_ERROR = 0, kERROR = 1, kWARNING = 2, kINFO = 3, kVERBOSE = 4 };
    virtual ~ILogger() noexcept = default;
    virtual void log(Severity severity, const char* msg) noexcept = 0;
};

enum class DataType : int32_t { kFLOAT = 0, kHALF = 1, kINT8 = 2, kINT32 = 3, kBOOL = 4, kUINT8 = 5 };
enum class TensorFormat : int32_t { kLINEAR = 0 };
enum class TensorIOMode : int32_t { kNONE = 0, kINPUT = 1, kOUTPUT = 2 };
enum class OptProfileSelector : int32_t { kMIN = 0, kOPT = 1, kMAX = 2 };
enum class PluginFieldType : int32_t { kFLOAT16 = 0, kFLOAT32 = 1, kFLOAT64 = 2, kINT8 = 3, kINT16 = 4, kINT32 = 5, kCHAR = 6, kDIMS = 7, kUNKNOWN = 8 };

struct Dims {
    static const int32_t MAX_DIMS = 8;
    int32_t nbDims;
#if NV_TENSORRT_MAJOR >= 10
    int64_t d[MAX_DIMS];
#else
    int32_t d[MAX_DIMS];
#endif
};

class IDimensionExpr {
public:
    virtual ~IDimensionExpr() noexcept = default;
    virtual bool isConstant() const noexcept = 0;
    virtual int64_t getConstantValue() const noexcept = 0;
};

struct DimsExprs {
    int32_t nbDims;
    const IDimensionExpr* d[8];
};

class IExprBuilder {
public:
    virtual ~IExprBuilder() noexcept = default;
    virtual const IDimensionExpr* constant(int64_t value) noexcept = 0;
};

struct PluginTensorDesc {
    Dims dims;
    DataType type;
    TensorFormat format;
    float scale;
};

struct DynamicPluginTensorDesc {
    PluginTensorDesc desc;
    Dims min;
    Dims max;
};

struct PluginField {
    const char* name;
    const void* data;
    PluginFieldType type;
    int32_t length;
};

struct PluginFieldCollection {
    int32_t nbFields;
    const PluginField* fields;
};

#if NV_TENSORRT_MAJOR >= 10
#define MOCK_TRT_DEPRECATED [[deprecated("Deprecated in TensorRT 10")]]
#else
#define MOCK_TRT_DEPRECATED
#endif

#if defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#endif
class MOCK_TRT_DEPRECATED IPluginV2 {
public:
    virtual ~IPluginV2() noexcept = default;
    virtual const char* getPluginType() const noexcept = 0;
    virtual const char* getPluginVersion() const noexcept = 0;
    virtual int32_t getNbOutputs() const noexcept = 0;
    virtual int32_t initialize() noexcept = 0;
    virtual void terminate() noexcept = 0;
    virtual size_t getSerializationSize() const noexcept = 0;
    virtual void serialize(void* buffer) const noexcept = 0;
    virtual void destroy() noexcept = 0;
    virtual void setPluginNamespace(const char* pluginNamespace) noexcept = 0;
    virtual const char* getPluginNamespace() const noexcept = 0;
};

class MOCK_TRT_DEPRECATED IPluginV2Ext : public IPluginV2 {
public:
    virtual DataType getOutputDataType(int32_t index, const DataType* inputTypes, int32_t nbInputs) const noexcept = 0;
};

class MOCK_TRT_DEPRECATED IPluginV2DynamicExt : public IPluginV2Ext {
public:
    virtual IPluginV2DynamicExt* clone() const noexcept = 0;
    virtual DimsExprs getOutputDimensions(int32_t outputIndex, const DimsExprs* inputs, int32_t nbInputs, IExprBuilder& exprBuilder) noexcept = 0;
    virtual bool supportsFormatCombination(int32_t pos, const PluginTensorDesc* inOut, int32_t nbInputs, int32_t nbOutputs) noexcept = 0;
    virtual void configurePlugin(const DynamicPluginTensorDesc* in, int32_t nbInputs, const DynamicPluginTensorDesc* out, int32_t nbOutputs) noexcept = 0;
    virtual size_t getWorkspaceSize(const PluginTensorDesc* inputs, int32_t nbInputs, const PluginTensorDesc* outputs, int32_t nbOutputs) const noexcept = 0;
    virtual int32_t enqueue(const PluginTensorDesc* inputDesc, const PluginTensorDesc* outputDesc, const void* const* inputs, void* const* outputs, void* workspace, cudaStream_t stream) noexcept = 0;
};

class MOCK_TRT_DEPRECATED IPluginCreator {
public:
    virtual ~IPluginCreator() noexcept = default;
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
    virtual ~IPluginRegistry() noexcept = default;
    virtual bool registerCreator(IPluginCreator& creator, const char* pluginNamespace) noexcept = 0;
    virtual IPluginCreator* getPluginCreator(const char* pluginType, const char* pluginVersion, const char* pluginNamespace = "") noexcept = 0;
};

#if defined(__GNUC__)
#pragma GCC diagnostic pop
#endif

class IExecutionContext {
public:
    virtual ~IExecutionContext() noexcept = default;
    virtual bool setOptimizationProfileAsync(int32_t profileIndex, cudaStream_t stream) noexcept = 0;
    virtual bool setInputShape(const char* tensorName, Dims const& dims) noexcept = 0;
    virtual bool setTensorAddress(const char* tensorName, void* data) noexcept = 0;
    virtual bool allInputDimensionsSpecified() const noexcept = 0;
    virtual bool enqueueV3(cudaStream_t stream) noexcept = 0;
};

class ICudaEngine {
public:
    virtual ~ICudaEngine() noexcept = default;
    virtual int32_t getNbIOTensors() const noexcept = 0;
    virtual const char* getIOTensorName(int32_t index) const noexcept = 0;
    virtual TensorIOMode getTensorIOMode(const char* tensorName) const noexcept = 0;
    virtual int32_t getNbOptimizationProfiles() const noexcept = 0;
    virtual Dims getProfileShape(const char* tensorName, int32_t profileIndex, OptProfileSelector select) const noexcept = 0;
    virtual IExecutionContext* createExecutionContext() noexcept = 0;
};

class IRuntime {
public:
    virtual ~IRuntime() noexcept = default;
    virtual ICudaEngine* deserializeCudaEngine(const void* blob, size_t size) noexcept = 0;
};

extern "C" IPluginRegistry* getPluginRegistry() noexcept;
IRuntime* createInferRuntime(ILogger& logger) noexcept;

}

#define REGISTER_TENSORRT_PLUGIN(name) static int __attribute__((unused)) _reg_##name = 0
#endif
""",
        encoding="utf-8",
    )
    (inc_dir / "NvInferRuntime.h").write_text('#include "NvInfer.h"\n', encoding="utf-8")


def _write_synthetic_trt_runtime_lib(src_dir: Path, inc_dir: Path) -> Path:
    rt_cpp = src_dir / "mock_nvinfer_cudart.cpp"
    rt_cpp.write_text(
        r"""#if defined(__GNUC__)
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#endif
#include <NvInfer.h>
#include <cuda_runtime.h>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace {
std::unordered_set<const void*> g_dev_ptrs;
std::unordered_set<const void*> g_uma_ptrs;
int g_malloc_cnt = 0;
int g_memcpy_cnt = 0;
int g_sync_cnt = 0;
int g_prof_switch_cnt = 0;

class MockRegistry final : public nvinfer1::IPluginRegistry {
public:
    std::unordered_map<std::string, nvinfer1::IPluginCreator*> creators;
    bool registerCreator(nvinfer1::IPluginCreator& creator, const char* ns) noexcept override {
        std::string key = std::string(ns ? ns : "") + "::" + creator.getPluginName() + "::" + creator.getPluginVersion();
        creators[key] = &creator;
        return true;
    }
    nvinfer1::IPluginCreator* getPluginCreator(const char* t, const char* v, const char* ns) noexcept override {
        std::string key = std::string(ns ? ns : "") + "::" + (t ? t : "") + "::" + (v ? v : "");
        auto it = creators.find(key);
        return it == creators.end() ? nullptr : it->second;
    }
};

MockRegistry& reg_singleton() {
    static MockRegistry r;
    return r;
}

class MockContext final : public nvinfer1::IExecutionContext {
public:
    std::string mode;
    int profile_idx = 0;
    std::unordered_map<std::string, nvinfer1::Dims> shapes;
    std::unordered_map<std::string, void*> addrs;
    explicit MockContext(std::string m) : mode(std::move(m)) {}

    bool setOptimizationProfileAsync(int32_t idx, cudaStream_t) noexcept override {
        profile_idx = idx;
        g_prof_switch_cnt++;
        return true;
    }
    bool setInputShape(const char* name, nvinfer1::Dims const& d) noexcept override {
        shapes[name] = d;
        return true;
    }
    bool setTensorAddress(const char* name, void* data) noexcept override {
        addrs[name] = data;
        return true;
    }
    bool allInputDimensionsSpecified() const noexcept override {
        return !shapes.empty();
    }
    bool enqueueV3(cudaStream_t stream) noexcept override {
        if (mode == "plugin_nbits") {
            auto* cr = reg_singleton().getPluginCreator("MatMulNBits", "1", "");
            if (!cr) return false;
            nvinfer1::Dims da = shapes["a"];
            nvinfer1::Dims dbq = shapes["bq"];
            int32_t N = (int32_t)dbq.d[0];
            int32_t K = (int32_t)da.d[da.nbDims - 1];
            int32_t bs = 32, bits = 4, aq = 0;
            nvinfer1::PluginField fields[5] = {
                {"K", &K, nvinfer1::PluginFieldType::kINT32, 1},
                {"N", &N, nvinfer1::PluginFieldType::kINT32, 1},
                {"block_size", &bs, nvinfer1::PluginFieldType::kINT32, 1},
                {"bits", &bits, nvinfer1::PluginFieldType::kINT32, 1},
                {"act_quant", &aq, nvinfer1::PluginFieldType::kINT32, 1},
            };
            nvinfer1::PluginFieldCollection fc{5, fields};
            auto* raw_p = cr->createPlugin("nb", &fc);
            auto* dyn_p = static_cast<nvinfer1::IPluginV2DynamicExt*>(raw_p);
            nvinfer1::PluginTensorDesc in_d[3] = {
                {shapes["a"], nvinfer1::DataType::kFLOAT, nvinfer1::TensorFormat::kLINEAR, 1.0f},
                {shapes["bq"], nvinfer1::DataType::kUINT8, nvinfer1::TensorFormat::kLINEAR, 1.0f},
                {shapes["sc"], nvinfer1::DataType::kFLOAT, nvinfer1::TensorFormat::kLINEAR, 1.0f},
            };
            nvinfer1::Dims dy = da;
            dy.d[dy.nbDims - 1] = N;
            nvinfer1::PluginTensorDesc out_d[1] = {{dy, nvinfer1::DataType::kFLOAT, nvinfer1::TensorFormat::kLINEAR, 1.0f}};
            nvinfer1::DataType in_t[3] = {nvinfer1::DataType::kFLOAT, nvinfer1::DataType::kUINT8, nvinfer1::DataType::kFLOAT};
            (void)dyn_p->getOutputDataType(0, in_t, 3);
            const void* ins[3] = {addrs["a"], addrs["bq"], addrs["sc"]};
            void* outs[1] = {addrs["y"]};
            int rc = dyn_p->enqueue(in_d, out_d, ins, outs, nullptr, stream);
            dyn_p->destroy();
            return rc == 0;
        }
        if (mode == "plugin_qkv") {
            auto* cr = reg_singleton().getPluginCreator("QuantizedKVAttention", "1", "");
            if (!cr) return false;
            nvinfer1::Dims dq = shapes["q"];
            nvinfer1::Dims dk = shapes["k"];
            int32_t qh = (int32_t)dq.d[1], kvh = (int32_t)dk.d[1], ic = 1, ws = -1;
            float sc = 0.0f, cap = 0.0f;
            nvinfer1::PluginField fields[6] = {
                {"q_num_heads", &qh, nvinfer1::PluginFieldType::kINT32, 1},
                {"kv_num_heads", &kvh, nvinfer1::PluginFieldType::kINT32, 1},
                {"is_causal", &ic, nvinfer1::PluginFieldType::kINT32, 1},
                {"window_size", &ws, nvinfer1::PluginFieldType::kINT32, 1},
                {"scale", &sc, nvinfer1::PluginFieldType::kFLOAT32, 1},
                {"softcap", &cap, nvinfer1::PluginFieldType::kFLOAT32, 1},
            };
            nvinfer1::PluginFieldCollection fc{6, fields};
            auto* dyn_p = static_cast<nvinfer1::IPluginV2DynamicExt*>(cr->createPlugin("qkv", &fc));
            nvinfer1::PluginTensorDesc in_d[5] = {
                {shapes["q"], nvinfer1::DataType::kFLOAT, nvinfer1::TensorFormat::kLINEAR, 1.0f},
                {shapes["k"], nvinfer1::DataType::kINT8, nvinfer1::TensorFormat::kLINEAR, 1.0f},
                {shapes["v"], nvinfer1::DataType::kINT8, nvinfer1::TensorFormat::kLINEAR, 1.0f},
                {shapes["ks"], nvinfer1::DataType::kFLOAT, nvinfer1::TensorFormat::kLINEAR, 1.0f},
                {shapes["vs"], nvinfer1::DataType::kFLOAT, nvinfer1::TensorFormat::kLINEAR, 1.0f},
            };
            nvinfer1::PluginTensorDesc out_d[1] = {{shapes["q"], nvinfer1::DataType::kFLOAT, nvinfer1::TensorFormat::kLINEAR, 1.0f}};
            size_t wsz = dyn_p->getWorkspaceSize(in_d, 5, out_d, 1);
            if (dq.d[2] <= 4 && wsz == 0) { dyn_p->destroy(); return false; }
            std::vector<uint8_t> wbuf(wsz > 0 ? wsz : 16, 0);
            const void* ins[5] = {addrs["q"], addrs["k"], addrs["v"], addrs["ks"], addrs["vs"]};
            void* outs[1] = {addrs["y"]};
            int rc = dyn_p->enqueue(in_d, out_d, ins, outs, wbuf.data(), stream);
            dyn_p->destroy();
            return rc == 0;
        }
        nvinfer1::Dims dx = shapes["x"];
        size_t n = 1;
        for (int i = 0; i < dx.nbDims; ++i) n *= (size_t)dx.d[i];
        const float* px = (const float*)addrs["x"];
        float* py = (float*)addrs["y"];
        float factor = (profile_idx == 1) ? 3.0f : 2.0f;
        for (size_t i = 0; i < n; ++i) py[i] = px[i] * factor;
        return true;
    }
};

class MockEngine final : public nvinfer1::ICudaEngine {
public:
    std::string mode;
    std::vector<std::string> io_names;
    std::vector<nvinfer1::TensorIOMode> io_modes;
    explicit MockEngine(std::string m) : mode(std::move(m)) {
        if (mode == "plugin_nbits") {
            io_names = {"a", "bq", "sc", "y"};
            io_modes = {nvinfer1::TensorIOMode::kINPUT, nvinfer1::TensorIOMode::kINPUT, nvinfer1::TensorIOMode::kINPUT, nvinfer1::TensorIOMode::kOUTPUT};
        } else if (mode == "plugin_qkv") {
            io_names = {"q", "k", "v", "ks", "vs", "y"};
            io_modes = {nvinfer1::TensorIOMode::kINPUT, nvinfer1::TensorIOMode::kINPUT, nvinfer1::TensorIOMode::kINPUT, nvinfer1::TensorIOMode::kINPUT, nvinfer1::TensorIOMode::kINPUT, nvinfer1::TensorIOMode::kOUTPUT};
        } else {
            io_names = {"x", "y"};
            io_modes = {nvinfer1::TensorIOMode::kINPUT, nvinfer1::TensorIOMode::kOUTPUT};
        }
    }
    int32_t getNbIOTensors() const noexcept override { return (int32_t)io_names.size(); }
    const char* getIOTensorName(int32_t idx) const noexcept override { return io_names[(size_t)idx].c_str(); }
    nvinfer1::TensorIOMode getTensorIOMode(const char* name) const noexcept override {
        for (size_t i = 0; i < io_names.size(); ++i) if (io_names[i] == name) return io_modes[i];
        return nvinfer1::TensorIOMode::kNONE;
    }
    int32_t getNbOptimizationProfiles() const noexcept override { return mode == "dual_profile" ? 2 : 1; }
    nvinfer1::Dims getProfileShape(const char*, int32_t p, nvinfer1::OptProfileSelector sel) const noexcept override {
        if (p == 0) {
            if (sel == nvinfer1::OptProfileSelector::kMIN) return nvinfer1::Dims{3, {1, 1, 16, 0, 0, 0, 0, 0}};
            return nvinfer1::Dims{3, {1, 4, 16, 0, 0, 0, 0, 0}};
        }
        if (sel == nvinfer1::OptProfileSelector::kMIN) return nvinfer1::Dims{3, {1, 5, 16, 0, 0, 0, 0, 0}};
        return nvinfer1::Dims{3, {1, 128, 16, 0, 0, 0, 0, 0}};
    }
    nvinfer1::IExecutionContext* createExecutionContext() noexcept override { return new MockContext(mode); }
};

class MockRuntime final : public nvinfer1::IRuntime {
public:
    nvinfer1::ICudaEngine* deserializeCudaEngine(const void* blob, size_t size) noexcept override {
        std::string s((const char*)blob, size);
        return new MockEngine(s);
    }
};

}

extern "C" {
cudaError_t cudaGetLastError(void) { return cudaSuccess; }
cudaError_t cudaStreamCreateWithFlags(cudaStream_t* p, unsigned int) { *p = (void*)0x1234; return cudaSuccess; }
cudaError_t cudaStreamDestroy(cudaStream_t) { return cudaSuccess; }
cudaError_t cudaStreamSynchronize(cudaStream_t) { g_sync_cnt++; return cudaSuccess; }
cudaError_t cudaMalloc(void** p, size_t sz) {
    *p = std::malloc(sz > 0 ? sz : 16);
    g_dev_ptrs.insert(*p);
    g_malloc_cnt++;
    return cudaSuccess;
}
cudaError_t cudaFree(void* p) {
    g_dev_ptrs.erase(p);
    std::free(p);
    return cudaSuccess;
}
cudaError_t cudaMemcpyAsync(void* dst, const void* src, size_t sz, cudaMemcpyKind, cudaStream_t) {
    if (dst != src && sz > 0) std::memcpy(dst, src, sz);
    g_memcpy_cnt++;
    return cudaSuccess;
}
cudaError_t cudaPointerGetAttributes(cudaPointerAttributes* attr, const void* ptr) {
    std::memset(attr, 0, sizeof(*attr));
    if (g_dev_ptrs.count(ptr)) {
        attr->type = cudaMemoryTypeDevice;
        attr->devicePointer = const_cast<void*>(ptr);
        return cudaSuccess;
    }
    if (g_uma_ptrs.count(ptr)) {
        attr->type = cudaMemoryTypeHost;
        attr->devicePointer = const_cast<void*>(ptr);
        attr->hostPointer = const_cast<void*>(ptr);
        return cudaSuccess;
    }
    return cudaErrorInvalidValue;
}
void mock_register_uma_ptr(const void* ptr) { g_uma_ptrs.insert(ptr); }
void mock_reset_cuda_counters(void) { g_malloc_cnt = 0; g_memcpy_cnt = 0; g_sync_cnt = 0; g_prof_switch_cnt = 0; }
int mock_get_malloc_count(void) { return g_malloc_cnt; }
int mock_get_memcpy_count(void) { return g_memcpy_cnt; }
int mock_get_sync_count(void) { return g_sync_cnt; }
int mock_get_profile_switch_count(void) { return g_prof_switch_cnt; }
nvinfer1::IPluginRegistry* getPluginRegistry() noexcept { return &reg_singleton(); }
}

namespace nvinfer1 {
IRuntime* createInferRuntime(ILogger&) noexcept { return new MockRuntime(); }
}
""",
        encoding="utf-8",
    )
    mock_so = src_dir / "libmock_nvinfer.so"
    subprocess.run(
        ["g++", "-std=c++20", "-O2", "-fPIC", "-shared", "-Wall", "-Wextra", "-Werror", f"-I{inc_dir}", str(rt_cpp), "-o", str(mock_so)],
        check=True,
    )
    return mock_so


def test_bottleneck2_and_3_trt_8_10_dual_abi_splitk_plugins_and_shared_stream_zero_copy(tmp_path):
    for trt_major in (8, 10):
        sub_d = tmp_path / f"trt_{trt_major}"
        inc_d = sub_d / "include"
        inc_d.mkdir(parents=True)
        _write_synthetic_trt_cuda_headers(inc_d, trt_major)
        mock_so = _write_synthetic_trt_runtime_lib(sub_d, inc_d)

        plug_cpp = sub_d / "ot_trt_llm_plugins_host.cpp"
        plug_cpp.write_text(generate_trt_llm_plugins_source(), encoding="utf-8")
        plug_so = sub_d / "libot_trt_plugins.so"
        subprocess.run(
            [
                "g++", "-std=c++20", "-O2", "-fPIC", "-shared", "-Wall", "-Wextra", "-Werror",
                f"-I{inc_d}", str(plug_cpp), str(mock_so), f"-Wl,-rpath,{sub_d}", "-o", str(plug_so),
            ],
            check=True,
        )

        shim_so = sub_d / "libot_trt_c_shim.so"
        subprocess.run(
            [
                "g++", "-std=c++20", "-O2", "-fPIC", "-shared", "-Wall", "-Wextra", "-Werror",
                f"-I{inc_d}", f"-I{REPO_ROOT / 'c_runtime'}",
                str(REPO_ROOT / "c_runtime" / "ot_trt_c_shim.cpp"),
                str(mock_so), f"-Wl,-rpath,{sub_d}", "-ldl", "-o", str(shim_so),
            ],
            check=True,
        )

        child_py = sub_d / "run_abi_check.py"
        child_py.write_text(
            r"""import ctypes
import sys
import numpy as np
sys.path.insert(0, sys.argv[1])
from nn import Tensor
from nn.llm_ops import MatMulNBits
from nn.llm_tools import pack_weights_nbits
from nn.vlm_ops import QuantizedKVAttention

mock_so, shim_so, plug_so = sys.argv[2], sys.argv[3], sys.argv[4]
mock_cdll = ctypes.CDLL(mock_so, mode=ctypes.RTLD_GLOBAL)
shim_cdll = ctypes.CDLL(shim_so, mode=ctypes.RTLD_LOCAL)
shim_cdll.ot_trt_create_session.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_char_p]
shim_cdll.ot_trt_create_session.restype = ctypes.c_void_p
shim_cdll.ot_trt_destroy_session.argtypes = [ctypes.c_void_p]
shim_cdll.ot_trt_destroy_session.restype = None
shim_cdll.ot_trt_execute_on_stream.argtypes = [
    ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_void_p),
    ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.POINTER(ctypes.c_int)), ctypes.POINTER(ctypes.c_int),
    ctypes.c_int, ctypes.POINTER(ctypes.c_void_p),
    ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.POINTER(ctypes.c_int)), ctypes.POINTER(ctypes.c_int),
    ctypes.c_void_p, ctypes.c_int,
]
shim_cdll.ot_trt_execute_on_stream.restype = ctypes.c_int
mock_cdll.mock_register_uma_ptr.argtypes = [ctypes.c_void_p]

rng = np.random.default_rng(9002)
K, N = 64, 32
a_arr = rng.standard_normal((2, K)).astype(np.float32)
w_kn = (rng.standard_normal((K, N)) * 0.1).astype(np.float32)
bq, qsc, _ = pack_weights_nbits(w_kn, block_size=32, bits=4, symmetric=True)
ref_nb = MatMulNBits(
    ["a", "bq", "sc"], ["y"], K=K, N=N, block_size=32, bits=4
).forward(
    Tensor(*a_arr.shape, dtype="float32", data=a_arr),
    Tensor(*bq.shape, dtype="uint8", data=bq),
    Tensor(*qsc.shape, dtype="float32", data=qsc),
)["tensor"].data

y_nb = np.zeros((2, N), dtype=np.float32)
eng_nb = b"plugin_nbits"
sess_nb = shim_cdll.ot_trt_create_session(ctypes.c_char_p(eng_nb), len(eng_nb), plug_so.encode("utf-8"))
assert sess_nb
in_p = (ctypes.c_void_p * 3)(a_arr.ctypes.data, bq.ctypes.data, qsc.ctypes.data)
in_nd = (ctypes.c_int * 3)(2, 3, 2)
s_a = (ctypes.c_int * 2)(*a_arr.shape)
s_bq = (ctypes.c_int * 3)(*bq.shape)
s_sc = (ctypes.c_int * 2)(*qsc.shape)
in_sh = (ctypes.POINTER(ctypes.c_int) * 3)(
    ctypes.cast(s_a, ctypes.POINTER(ctypes.c_int)),
    ctypes.cast(s_bq, ctypes.POINTER(ctypes.c_int)),
    ctypes.cast(s_sc, ctypes.POINTER(ctypes.c_int)),
)
in_dt = (ctypes.c_int * 3)(4, 8, 4)
out_p = (ctypes.c_void_p * 1)(y_nb.ctypes.data)
out_nd = (ctypes.c_int * 1)(2)
s_y = (ctypes.c_int * 2)(*y_nb.shape)
out_sh = (ctypes.POINTER(ctypes.c_int) * 1)(ctypes.cast(s_y, ctypes.POINTER(ctypes.c_int)))
out_dt = (ctypes.c_int * 1)(4)
assert shim_cdll.ot_trt_execute_on_stream(sess_nb, 3, in_p, in_nd, in_sh, in_dt, 1, out_p, out_nd, out_sh, out_dt, None, 1) == 1
shim_cdll.ot_trt_destroy_session(sess_nb)
np.testing.assert_allclose(y_nb, ref_nb, rtol=1e-5, atol=1e-5)

q_arr = rng.standard_normal((1, 4, 1, 16)).astype(np.float32)
k_i8 = rng.integers(-60, 60, size=(1, 2, 96, 16), dtype=np.int8)
v_i8 = rng.integers(-60, 60, size=(1, 2, 96, 16), dtype=np.int8)
ks_arr = (np.abs(rng.standard_normal((1, 2, 96))).astype(np.float32) * 0.02 + 0.005)
vs_arr = (np.abs(rng.standard_normal((1, 2, 96))).astype(np.float32) * 0.02 + 0.005)
ref_qkv = QuantizedKVAttention(
    ["q", "k", "v", "ks", "vs"], ["y"], q_num_heads=4, kv_num_heads=2, is_causal=1
).forward(
    Tensor(*q_arr.shape, dtype="float32", data=q_arr),
    Tensor(*k_i8.shape, dtype="int8", data=k_i8),
    Tensor(*v_i8.shape, dtype="int8", data=v_i8),
    Tensor(*ks_arr.shape, dtype="float32", data=ks_arr),
    Tensor(*vs_arr.shape, dtype="float32", data=vs_arr),
)["tensor"].data

y_qkv = np.zeros_like(q_arr)
eng_qkv = b"plugin_qkv"
sess_qkv = shim_cdll.ot_trt_create_session(ctypes.c_char_p(eng_qkv), len(eng_qkv), plug_so.encode("utf-8"))
assert sess_qkv
in_p5 = (ctypes.c_void_p * 5)(q_arr.ctypes.data, k_i8.ctypes.data, v_i8.ctypes.data, ks_arr.ctypes.data, vs_arr.ctypes.data)
in_nd5 = (ctypes.c_int * 5)(4, 4, 4, 3, 3)
sq4 = (ctypes.c_int * 4)(*q_arr.shape)
sk4 = (ctypes.c_int * 4)(*k_i8.shape)
sv4 = (ctypes.c_int * 4)(*v_i8.shape)
sks3 = (ctypes.c_int * 3)(*ks_arr.shape)
svs3 = (ctypes.c_int * 3)(*vs_arr.shape)
in_sh5 = (ctypes.POINTER(ctypes.c_int) * 5)(
    ctypes.cast(sq4, ctypes.POINTER(ctypes.c_int)),
    ctypes.cast(sk4, ctypes.POINTER(ctypes.c_int)),
    ctypes.cast(sv4, ctypes.POINTER(ctypes.c_int)),
    ctypes.cast(sks3, ctypes.POINTER(ctypes.c_int)),
    ctypes.cast(svs3, ctypes.POINTER(ctypes.c_int)),
)
in_dt5 = (ctypes.c_int * 5)(4, 7, 7, 4, 4)
out_pq = (ctypes.c_void_p * 1)(y_qkv.ctypes.data)
out_ndq = (ctypes.c_int * 1)(4)
out_shq = (ctypes.POINTER(ctypes.c_int) * 1)(ctypes.cast(sq4, ctypes.POINTER(ctypes.c_int)))
out_dtq = (ctypes.c_int * 1)(4)
assert shim_cdll.ot_trt_execute_on_stream(sess_qkv, 5, in_p5, in_nd5, in_sh5, in_dt5, 1, out_pq, out_ndq, out_shq, out_dtq, None, 1) == 1
shim_cdll.ot_trt_destroy_session(sess_qkv)
np.testing.assert_allclose(y_qkv, ref_qkv, rtol=1e-4, atol=1e-4)

eng_dp = b"dual_profile"
sess_dp = shim_cdll.ot_trt_create_session(ctypes.c_char_p(eng_dp), len(eng_dp), None)
assert sess_dp
x_prefill = np.ones((1, 8, 16), dtype=np.float32) * 5.0
y_prefill = np.zeros_like(x_prefill)
x_decode = np.ones((1, 1, 16), dtype=np.float32) * 7.0
y_decode = np.zeros_like(x_decode)
for arr in (x_prefill, y_prefill, x_decode, y_decode):
    mock_cdll.mock_register_uma_ptr(ctypes.c_void_p(arr.ctypes.data))
mock_cdll.mock_reset_cuda_counters()

sp3 = (ctypes.c_int * 3)(1, 8, 16)
sd3 = (ctypes.c_int * 3)(1, 1, 16)
assert shim_cdll.ot_trt_execute_on_stream(
    sess_dp,
    1, (ctypes.c_void_p * 1)(x_prefill.ctypes.data), (ctypes.c_int * 1)(3),
    (ctypes.POINTER(ctypes.c_int) * 1)(ctypes.cast(sp3, ctypes.POINTER(ctypes.c_int))), (ctypes.c_int * 1)(4),
    1, (ctypes.c_void_p * 1)(y_prefill.ctypes.data), (ctypes.c_int * 1)(3),
    (ctypes.POINTER(ctypes.c_int) * 1)(ctypes.cast(sp3, ctypes.POINTER(ctypes.c_int))), (ctypes.c_int * 1)(4),
    ctypes.c_void_p(0x9999), 0,
) == 1
assert mock_cdll.mock_get_malloc_count() == 0
assert mock_cdll.mock_get_memcpy_count() == 0
assert mock_cdll.mock_get_sync_count() == 0
assert mock_cdll.mock_get_profile_switch_count() == 1
np.testing.assert_allclose(y_prefill, 15.0)

assert shim_cdll.ot_trt_execute_on_stream(
    sess_dp,
    1, (ctypes.c_void_p * 1)(x_decode.ctypes.data), (ctypes.c_int * 1)(3),
    (ctypes.POINTER(ctypes.c_int) * 1)(ctypes.cast(sd3, ctypes.POINTER(ctypes.c_int))), (ctypes.c_int * 1)(4),
    1, (ctypes.c_void_p * 1)(y_decode.ctypes.data), (ctypes.c_int * 1)(3),
    (ctypes.POINTER(ctypes.c_int) * 1)(ctypes.cast(sd3, ctypes.POINTER(ctypes.c_int))), (ctypes.c_int * 1)(4),
    ctypes.c_void_p(0x9999), 0,
) == 1
assert mock_cdll.mock_get_malloc_count() == 0
assert mock_cdll.mock_get_memcpy_count() == 0
assert mock_cdll.mock_get_sync_count() == 0
assert mock_cdll.mock_get_profile_switch_count() == 2
np.testing.assert_allclose(y_decode, 14.0)
shim_cdll.ot_trt_destroy_session(sess_dp)
""",
            encoding="utf-8",
        )
        subprocess.run(
            [sys.executable, str(child_py), str(REPO_ROOT), str(mock_so), str(shim_so), str(plug_so)],
            check=True,
        )
    w_sc = np.ones((16,), dtype=np.float32)
    g = Graph(
        [
            Constant([], ["w"], value=w_sc, dtype="float32", version="17"),
            RMSNormalization(["x", "w"], ["h"], axis=-1, epsilon=1e-6),
            GeGLU(["h", "h"], ["y"], approximate="tanh"),
        ],
        ["x"],
        ["y"],
    )
    sample_x = Tensor(1, 12, 16, dtype="float32", data=np.ones((1, 12, 16), dtype=np.float32))
    trt_g = partition_for_tensorrt(g, [sample_x], dynamic_seq=True, min_seq_len=1, opt_seq_len=32, max_seq_len=512)
    sub_op = [op for op in trt_g.ops.values() if op.__class__.__name__ == "TensorRTSubgraphOp"][0]
    in_vi = sub_op.onnx_model.graph.input[0]
    assert in_vi.type.tensor_type.shape.dim[1].dim_param == "seq_len"
    min_s, opt_s, max_s = sub_op.runner.resolve_optimization_profile_shapes({"x": (1, 12, 16)})
    assert min_s["x"] == (1, 1, 16)
    assert opt_s["x"] == (1, 32, 16)
    assert max_s["x"] == (1, 512, 16)
    assert sub_op.runner.cache_key({"x": (1, 12, 16)}) == sub_op.runner.cache_key({"x": (1, 1, 16)})


def _rms_np(x: np.ndarray, w: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    ms = np.mean(x.astype(np.float64) ** 2, axis=-1, keepdims=True)
    return (x.astype(np.float64) / np.sqrt(ms + eps) * w.astype(np.float64)).astype(np.float32)


def _apply_rope_np(x: np.ndarray, heads: int, hd: int, theta: float = 10000.0) -> np.ndarray:
    b, s, _ = x.shape
    xh = x.reshape(b, s, heads, hd).astype(np.float64)
    inv_f = 1.0 / (theta ** (np.arange(0, hd, 2, dtype=np.float64) / hd))
    pos = np.arange(s, dtype=np.float64)[:, None]
    ang = pos * inv_f[None, :]
    cs, sn = np.cos(ang)[None, :, None, :], np.sin(ang)[None, :, None, :]
    x1, x2 = xh[..., : hd // 2], xh[..., hd // 2 :]
    out = np.concatenate([x1 * cs - x2 * sn, x2 * cs + x1 * sn], axis=-1)
    return out.reshape(b, s, heads * hd).astype(np.float32)


def _causal_gqa_np(q: np.ndarray, k: np.ndarray, v: np.ndarray, qh: int, kvh: int, hd: int, scale: float, softcap: float = 0.0, win: int = -1) -> np.ndarray:
    b, s, _ = q.shape
    q4 = q.reshape(b, s, qh, hd).transpose(0, 2, 1, 3).astype(np.float64)
    k4 = np.repeat(k.reshape(b, s, kvh, hd).transpose(0, 2, 1, 3), qh // kvh, axis=1).astype(np.float64)
    v4 = np.repeat(v.reshape(b, s, kvh, hd).transpose(0, 2, 1, 3), qh // kvh, axis=1).astype(np.float64)
    scores = np.matmul(q4, k4.transpose(0, 1, 3, 2)) * scale
    if softcap > 0.0:
        scores = softcap * np.tanh(scores / softcap)
    for qi in range(s):
        for ki in range(s):
            if ki > qi or (win >= 0 and ki < qi - win):
                scores[:, :, qi, ki] = -1e30
    scores -= np.max(scores, axis=-1, keepdims=True)
    probs = np.exp(scores)
    probs /= np.sum(probs, axis=-1, keepdims=True)
    out = np.matmul(probs, v4).transpose(0, 2, 1, 3).reshape(b, s, qh * hd)
    return out.astype(np.float32)


def test_bottleneck4_qwen3_gemma2_and_sparse_moe_streaming_parity_and_bench(tmp_path):
    rng = np.random.default_rng(9004)
    ids = np.array([[2, 5, 9, 14, 19]], dtype=np.int64)
    cuda_so = _ensure_sim_cuda_lib(tmp_path)

    try:
        nn.load_cuda_backend(str(cuda_so))

        q3_dir = tmp_path / "qwen3_ckpt"
        q3_dir.mkdir()
        vocab, D, I, qh, kvh, hd = 64, 32, 64, 4, 2, 8
        q3_cfg = {
            "model_type": "qwen3", "vocab_size": vocab, "hidden_size": D, "intermediate_size": I,
            "num_hidden_layers": 1, "num_attention_heads": qh, "num_key_value_heads": kvh, "head_dim": hd,
            "rms_norm_eps": 1e-6, "rope_theta": 10000.0, "tie_word_embeddings": True,
        }
        (q3_dir / "config.json").write_text(json.dumps(q3_cfg), encoding="utf-8")
        emb_w = (rng.standard_normal((vocab, D)) * 0.08).astype(np.float32)
        ln1 = (rng.uniform(0.8, 1.2, (D,))).astype(np.float32)
        wq = (rng.standard_normal((qh * hd, D)) * 0.08).astype(np.float32)
        wk = (rng.standard_normal((kvh * hd, D)) * 0.08).astype(np.float32)
        wv = (rng.standard_normal((kvh * hd, D)) * 0.08).astype(np.float32)
        qnw = (rng.uniform(0.7, 1.3, (hd,))).astype(np.float32)
        knw = (rng.uniform(0.7, 1.3, (hd,))).astype(np.float32)
        wo = (rng.standard_normal((D, qh * hd)) * 0.08).astype(np.float32)
        ln2 = (rng.uniform(0.8, 1.2, (D,))).astype(np.float32)
        wg = (rng.standard_normal((I, D)) * 0.08).astype(np.float32)
        wu = (rng.standard_normal((I, D)) * 0.08).astype(np.float32)
        wd = (rng.standard_normal((D, I)) * 0.08).astype(np.float32)
        fn = (rng.uniform(0.8, 1.2, (D,))).astype(np.float32)
        save_safetensors_file(q3_dir / "model.safetensors", {
            "model.embed_tokens.weight": emb_w, "model.norm.weight": fn,
            "model.layers.0.input_layernorm.weight": ln1,
            "model.layers.0.self_attn.q_proj.weight": wq, "model.layers.0.self_attn.k_proj.weight": wk,
            "model.layers.0.self_attn.v_proj.weight": wv, "model.layers.0.self_attn.q_norm.weight": qnw,
            "model.layers.0.self_attn.k_norm.weight": knw, "model.layers.0.self_attn.o_proj.weight": wo,
            "model.layers.0.post_attention_layernorm.weight": ln2,
            "model.layers.0.mlp.gate_proj.weight": wg, "model.layers.0.mlp.up_proj.weight": wu,
            "model.layers.0.mlp.down_proj.weight": wd,
        })
        h0 = emb_w[ids]
        h_n1 = _rms_np(h0, ln1)
        q_r = _rms_np((h_n1 @ wq.T).reshape(1, 5, qh, hd), qnw).reshape(1, 5, qh * hd)
        k_r = _rms_np((h_n1 @ wk.T).reshape(1, 5, kvh, hd), knw).reshape(1, 5, kvh * hd)
        v_r = h_n1 @ wv.T
        ao = _causal_gqa_np(_apply_rope_np(q_r, qh, hd), _apply_rope_np(k_r, kvh, hd), v_r, qh, kvh, hd, 1.0 / np.sqrt(hd))
        hr1 = h0 + (ao @ wo.T)
        hn2 = _rms_np(hr1, ln2)
        gv = hn2 @ wg.T
        ff = ((gv / (1.0 + np.exp(-gv))) * (hn2 @ wu.T)) @ wd.T
        q3_ref = _rms_np(hr1 + ff, fn) @ emb_w.T

        q3_plan = tmp_path / "qwen3.otplan"
        q3_meta = stream_hf_safetensors_to_otplan(q3_dir, q3_plan, bits=None, vocab_dtype="float32", kv_dtype="float32", max_seq_len=32)
        assert q3_meta["qk_norm_layers"] == 1
        for dev in ("cpu", "cuda"):
            with OTPlanSession(q3_plan, device=dev) as s:
                out_p = s.run_dynamic(ids[:, :3]).data
                out_d1 = s.run_dynamic(ids[:, 3:4]).data
                out_d2 = s.run_dynamic(ids[:, 4:5]).data
                joined = np.concatenate([out_p, out_d1, out_d2], axis=1)
                np.testing.assert_allclose(joined, q3_ref, rtol=1e-4, atol=1e-4)

        gm_dir = tmp_path / "gemma2_ckpt"
        gm_dir.mkdir()
        gm_cfg = {
            "model_type": "gemma2", "vocab_size": vocab, "hidden_size": D, "intermediate_size": I,
            "num_hidden_layers": 1, "num_attention_heads": qh, "num_key_value_heads": kvh, "head_dim": hd,
            "rms_norm_eps": 1e-6, "rope_theta": 10000.0, "query_pre_attn_scalar": 16,
            "attn_logit_softcapping": 50.0, "final_logit_softcapping": 30.0, "sliding_window": 3,
        }
        (gm_dir / "config.json").write_text(json.dumps(gm_cfg), encoding="utf-8")
        pan = (rng.uniform(-0.1, 0.1, (D,))).astype(np.float32)
        pff = (rng.uniform(-0.1, 0.1, (D,))).astype(np.float32)
        poff = (rng.uniform(-0.1, 0.1, (D,))).astype(np.float32)
        save_safetensors_file(gm_dir / "model.safetensors", {
            "model.embed_tokens.weight": emb_w, "model.norm.weight": fn - 1.0,
            "model.layers.0.input_layernorm.weight": ln1 - 1.0,
            "model.layers.0.self_attn.q_proj.weight": wq, "model.layers.0.self_attn.k_proj.weight": wk,
            "model.layers.0.self_attn.v_proj.weight": wv, "model.layers.0.self_attn.o_proj.weight": wo,
            "model.layers.0.post_attention_layernorm.weight": pan,
            "model.layers.0.pre_feedforward_layernorm.weight": pff,
            "model.layers.0.post_feedforward_layernorm.weight": poff,
            "model.layers.0.mlp.gate_proj.weight": wg, "model.layers.0.mlp.up_proj.weight": wu,
            "model.layers.0.mlp.down_proj.weight": wd,
        })
        gh0 = emb_w[ids] * np.float32(np.sqrt(float(D)))
        gh_n1 = _rms_np(gh0, ln1)
        gao = _causal_gqa_np(
            _apply_rope_np(gh_n1 @ wq.T, qh, hd),
            _apply_rope_np(gh_n1 @ wk.T, kvh, hd),
            gh_n1 @ wv.T, qh, kvh, hd, 1.0 / np.sqrt(16.0), softcap=50.0, win=3,
        )
        ghr1 = gh0 + _rms_np(gao @ wo.T, pan + 1.0)
        gff_in = _rms_np(ghr1, pff + 1.0)
        gg = (gff_in @ wg.T).astype(np.float64)
        gelu_t = 0.5 * gg * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (gg + 0.044715 * (gg ** 3))))
        gff_out = _rms_np((gelu_t.astype(np.float32) * (gff_in @ wu.T)) @ wd.T, poff + 1.0)
        g_raw_logits = _rms_np(ghr1 + gff_out, fn) @ emb_w.T
        gm_ref = (30.0 * np.tanh(g_raw_logits / 30.0)).astype(np.float32)

        gm_plan = tmp_path / "gemma2.otplan"
        stream_hf_safetensors_to_otplan(gm_dir, gm_plan, bits=None, vocab_dtype="float32", kv_dtype="float32", max_seq_len=32)
        for dev in ("cpu", "cuda"):
            with OTPlanSession(gm_plan, device=dev) as s:
                y_gm = np.concatenate([s.run_dynamic(ids[:, :3]).data, s.run_dynamic(ids[:, 3:5]).data], axis=1)
                np.testing.assert_allclose(y_gm, gm_ref, rtol=1e-4, atol=1e-4)

        moe_dir = tmp_path / "moe_ckpt"
        moe_dir.mkdir()
        n_exp, top_k, moe_I = 4, 2, 24
        moe_cfg = {
            "model_type": "qwen2_moe", "vocab_size": vocab, "hidden_size": D, "intermediate_size": I,
            "num_hidden_layers": 1, "num_attention_heads": qh, "num_key_value_heads": kvh, "head_dim": hd,
            "num_experts": n_exp, "num_experts_per_tok": top_k, "norm_topk_prob": True,
            "rms_norm_eps": 1e-6, "rope_theta": 10000.0, "tie_word_embeddings": True,
        }
        (moe_dir / "config.json").write_text(json.dumps(moe_cfg), encoding="utf-8")
        r_w = (rng.standard_normal((n_exp, D)) * 0.2).astype(np.float32)
        sh_gate_w = (rng.standard_normal((1, D)) * 0.2).astype(np.float32)
        moe_tensors = {
            "model.embed_tokens.weight": emb_w, "model.norm.weight": fn,
            "model.layers.0.input_layernorm.weight": ln1,
            "model.layers.0.self_attn.q_proj.weight": wq, "model.layers.0.self_attn.k_proj.weight": wk,
            "model.layers.0.self_attn.v_proj.weight": wv, "model.layers.0.self_attn.o_proj.weight": wo,
            "model.layers.0.post_attention_layernorm.weight": ln2,
            "model.layers.0.mlp.gate.weight": r_w,
            "model.layers.0.mlp.shared_expert_gate.weight": sh_gate_w,
            "model.layers.0.mlp.shared_expert.gate_proj.weight": wg,
            "model.layers.0.mlp.shared_expert.up_proj.weight": wu,
            "model.layers.0.mlp.shared_expert.down_proj.weight": wd,
        }
        exp_ws = []
        for e in range(n_exp):
            eg = (rng.standard_normal((moe_I, D)) * 0.08).astype(np.float32)
            eu = (rng.standard_normal((moe_I, D)) * 0.08).astype(np.float32)
            ed = (rng.standard_normal((D, moe_I)) * 0.08).astype(np.float32)
            moe_tensors[f"model.layers.0.mlp.experts.{e}.gate_proj.weight"] = eg
            moe_tensors[f"model.layers.0.mlp.experts.{e}.up_proj.weight"] = eu
            moe_tensors[f"model.layers.0.mlp.experts.{e}.down_proj.weight"] = ed
            exp_ws.append((eg, eu, ed))
        save_safetensors_file(moe_dir / "model.safetensors", moe_tensors)

        m_h0 = emb_w[ids]
        m_n1 = _rms_np(m_h0, ln1)
        m_ao = _causal_gqa_np(_apply_rope_np(m_n1 @ wq.T, qh, hd), _apply_rope_np(m_n1 @ wk.T, kvh, hd), m_n1 @ wv.T, qh, kvh, hd, 1.0 / np.sqrt(hd))
        m_hr1 = m_h0 + (m_ao @ wo.T)
        m_in = _rms_np(m_hr1, ln2)
        rl = (m_in @ r_w.T).astype(np.float64)
        rl -= np.max(rl, axis=-1, keepdims=True)
        rp = np.exp(rl) / np.sum(np.exp(rl), axis=-1, keepdims=True)
        routed_y = np.zeros_like(m_in)
        for t in range(ids.shape[1]):
            top_idx = np.argsort(-rp[0, t])[:top_k]
            tw = rp[0, t, top_idx]
            tw = tw / np.sum(tw)
            xt = m_in[0, t]
            for ei, wi in zip(top_idx, tw):
                eg, eu, ed = exp_ws[int(ei)]
                gv_e = xt @ eg.T
                routed_y[0, t] += float(wi) * (((gv_e / (1.0 + np.exp(-gv_e))) * (xt @ eu.T)) @ ed.T)
        sh_g = m_in @ wg.T
        sh_y = ((sh_g / (1.0 + np.exp(-sh_g))) * (m_in @ wu.T)) @ wd.T
        sh_sig = 1.0 / (1.0 + np.exp(-(m_in @ sh_gate_w.T)))
        moe_ref = _rms_np(m_hr1 + routed_y + sh_y * sh_sig, fn) @ emb_w.T

        moe_plan = tmp_path / "qwen2_moe.otplan"
        moe_meta = stream_hf_safetensors_to_otplan(moe_dir, moe_plan, bits=None, vocab_dtype="float32", kv_dtype="float32", max_seq_len=32)
        assert moe_meta["moe_layers"] == 1
        for dev in ("cpu", "cuda"):
            with OTPlanSession(moe_plan, device=dev) as s:
                y_moe = np.concatenate([s.run_dynamic(ids[:, :3]).data, s.run_dynamic(ids[:, 3:5]).data], axis=1)
                np.testing.assert_allclose(y_moe, moe_ref, rtol=1e-4, atol=1e-4)

        bench_rep = run_benchmark(
            model_dir=None,
            cuda_lib=str(cuda_so),
            arch="sm_87",
            max_seq_len=128,
            decode_steps=6,
            output_json=str(tmp_path / "bench.json"),
        )
        assert bench_rep["cpu_quant"]["kv_inplace_active"] is True
        assert bench_rep["cuda_quant"]["kv_inplace_active"] is True
        assert bench_rep["cuda_quant"]["uma_session_pool_active"] is True
        assert bench_rep["cuda_quant"]["max_abs_diff_vs_cpu_quant"] < 1e-4
    finally:
        set_otplan_trt_shim_path(None, None, device="cpu")
        nn.unload_cuda_backend()
