import ctypes
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
from typing import Callable

from nn.custom_ops import register_custom_op


_ATTR_TYPE_INFO = {
    "float": ("float", "nvinfer1::PluginFieldType::kFLOAT32", "float"),
    "c_float": ("float", "nvinfer1::PluginFieldType::kFLOAT32", "float"),
    "double": ("double", "nvinfer1::PluginFieldType::kFLOAT64", "double"),
    "c_double": ("double", "nvinfer1::PluginFieldType::kFLOAT64", "double"),
    "int": ("int32_t", "nvinfer1::PluginFieldType::kINT32", "int"),
    "c_int": ("int32_t", "nvinfer1::PluginFieldType::kINT32", "int"),
    "int64": ("int64_t", "nvinfer1::PluginFieldType::kINT32", "int64"),
    "c_int64": ("int64_t", "nvinfer1::PluginFieldType::kINT32", "int64"),
}


def _to_snake_case(name: str) -> str:
    s1 = re.sub(r"(.)([A-Z][a-z]+)", r"\1_\2", name)
    s2 = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", s1)
    cleaned = re.sub(r"[^a-zA-Z0-9_]+", "_", s2).strip("_").lower()
    if not cleaned or cleaned[0].isdigit():
        cleaned = f"op_{cleaned}"
    return cleaned


def _to_pascal_case(name: str) -> str:
    parts = [p for p in re.split(r"[^a-zA-Z0-9]+", name) if p]
    if not parts:
        return "CustomOrinOp"
    out = "".join(p[0].upper() + p[1:] for p in parts)
    return f"Op{out}" if out[0].isdigit() else out


@dataclass
class TRTPluginSpec:
    op_type: str
    domain: str = "orin.custom"
    plugin_version: str = "1"
    plugin_namespace: str = ""
    num_inputs: int = 1
    num_outputs: int = 1
    attrs: list[tuple[str, str, float | int]] = field(default_factory=list)
    scalar_expr: str = "out0 = x0 / (1.0f + expf(-x0));"
    output_input_index: list[int] | None = None
    shape_fn: Callable | None = None
    output_dtypes: list[str] | None = None

    def normalized_attrs(self) -> list[tuple[str, str, str, str, float | int]]:
        norm = []
        for item in self.attrs:
            a_name = str(item[0])
            if not re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", a_name):
                raise ValueError(f"Invalid C identifier for plugin attribute: {a_name!r}")
            kind = str(item[1])
            if kind not in _ATTR_TYPE_INFO:
                raise ValueError(f"Unsupported plugin attribute type {kind!r}; supported={sorted(_ATTR_TYPE_INFO)}")
            c_ty, trt_ft, py_kind = _ATTR_TYPE_INFO[kind]
            default_val = item[2] if len(item) >= 3 else 0
            norm.append((a_name, c_ty, trt_ft, py_kind, default_val))
        return norm


PRESET_PLUGIN_SPECS: dict[str, Callable[..., TRTPluginSpec]] = {
    "fused_silu_scale_bias": lambda op_type="OrinFusedSiluScaleBias", domain="orin.custom": TRTPluginSpec(
        op_type=op_type,
        domain=domain,
        num_inputs=2,
        num_outputs=1,
        attrs=[("scale", "float", 1.0), ("beta", "float", 1.0)],
        scalar_expr="float v = x0 * scale + x1; out0 = v / (1.0f + expf(-beta * v));",
    ),
    "coord_gate": lambda op_type="OrinCoordGate", domain="orin.custom": TRTPluginSpec(
        op_type=op_type,
        domain=domain,
        num_inputs=1,
        num_outputs=1,
        attrs=[("alpha", "float", 1.0), ("shift", "float", 0.0)],
        scalar_expr="out0 = x0 * (1.0f / (1.0f + expf(-(alpha * x0 + shift))));",
    ),
    "affine_clamp": lambda op_type="OrinAffineClamp", domain="orin.custom": TRTPluginSpec(
        op_type=op_type,
        domain=domain,
        num_inputs=3,
        num_outputs=1,
        attrs=[("min_val", "float", -6.0), ("max_val", "float", 6.0)],
        scalar_expr="float v = x0 * x1 + x2; out0 = fminf(fmaxf(v, min_val), max_val);",
    ),
}


def make_preset_trt_plugin_spec(
    preset_name: str,
    *,
    op_type: str | None = None,
    domain: str = "orin.custom",
) -> TRTPluginSpec:
    if preset_name not in PRESET_PLUGIN_SPECS:
        raise ValueError(f"Unknown TRT plugin preset {preset_name!r}; available={sorted(PRESET_PLUGIN_SPECS)}")
    kwargs = {"domain": domain}
    if op_type is not None:
        kwargs["op_type"] = op_type
    return PRESET_PLUGIN_SPECS[preset_name](**kwargs)


def _format_c_literal(c_ty: str, val: float | int) -> str:
    if c_ty == "float":
        s = f"{float(val):.9g}"
        if "." not in s and "e" not in s and "E" not in s:
            s += ".0"
        return f"{s}f"
    if c_ty == "double":
        s = f"{float(val):.17g}"
        if "." not in s and "e" not in s and "E" not in s:
            s += ".0"
        return s
    if c_ty == "int64_t":
        return f"(int64_t){int(val)}LL"
    return f"{int(val)}"


def generate_trt_plugin_source(spec: TRTPluginSpec) -> str:
    if spec.num_inputs < 1 or spec.num_inputs > 8:
        raise ValueError("TRTPluginSpec.num_inputs must be in [1, 8]")
    if spec.num_outputs < 1 or spec.num_outputs > 4:
        raise ValueError("TRTPluginSpec.num_outputs must be in [1, 4]")

    snake = _to_snake_case(spec.op_type)
    cls_base = _to_pascal_case(spec.op_type)
    plugin_cls = f"{cls_base}Plugin"
    creator_cls = f"{cls_base}PluginCreator"
    params_struct = f"{cls_base}Params"
    norm_attrs = spec.normalized_attrs()
    out_map = list(spec.output_input_index or [0] * spec.num_outputs)
    if len(out_map) < spec.num_outputs:
        out_map.extend([0] * (spec.num_outputs - len(out_map)))

    param_fields = []
    for a_name, c_ty, _tft, _pk, d_val in norm_attrs:
        param_fields.append(f"    {c_ty} {a_name};")
    if not param_fields:
        param_fields.append("    int32_t reserved_pad;")

    default_init_lines = []
    for a_name, c_ty, _tft, _pk, d_val in norm_attrs:
        default_init_lines.append(f"    p.{a_name} = {_format_c_literal(c_ty, d_val)};")
    if not default_init_lines:
        default_init_lines.append("    p.reserved_pad = 0;")

    unpack_params_lines = []
    for a_name, c_ty, _tft, _pk, _d in norm_attrs:
        unpack_params_lines.append(f"    const {c_ty} {a_name} = params.{a_name}; (void){a_name};")
    if not unpack_params_lines:
        unpack_params_lines.append("    (void)params;")

    load_inputs_lines = []
    for i in range(spec.num_inputs):
        load_inputs_lines.append(
            f"    const float x{i} = (in_sizes[{i}] > 0) ? plugin_load_as_f32(ins[{i}], elem_dtype, idx % in_sizes[{i}]) : 0.0f; (void)x{i};"
        )

    init_outputs_lines = [f"    float out{o} = 0.0f;" for o in range(spec.num_outputs)]
    store_outputs_lines = [
        f"    if (idx < out_sizes[{o}]) {{ plugin_store_from_f32(outs[{o}], elem_dtype, idx, out{o}); }}"
        for o in range(spec.num_outputs)
    ]

    c_abi_sig_parts = [f"const PluginCTensor* in{i}" for i in range(spec.num_inputs)]
    c_abi_sig_parts.extend([f"PluginCTensor* out{o}" for o in range(spec.num_outputs)])
    c_abi_sig_parts.extend([f"{c_ty} {a_name}" for a_name, c_ty, _tft, _pk, _d in norm_attrs])
    c_abi_sig = ", ".join(c_abi_sig_parts)

    c_abi_call_args = [f"in{i}" for i in range(spec.num_inputs)]
    c_abi_call_args.extend([f"out{o}" for o in range(spec.num_outputs)])
    c_abi_call_args.extend([a_name for a_name, _c, _t, _p, _d in norm_attrs])
    c_abi_fwd_args = ", ".join(c_abi_call_args)

    pack_from_abi_lines = [f"    {params_struct} p = make_default_params();"]
    for a_name, _c, _t, _p, _d in norm_attrs:
        pack_from_abi_lines.append(f"    p.{a_name} = {a_name};")

    in_ptrs_init = ", ".join(f"in{i} ? in{i}->data : nullptr" for i in range(spec.num_inputs))
    in_sizes_init = ", ".join(f"in{i} ? in{i}->size : 0" for i in range(spec.num_inputs))
    out_ptrs_init = ", ".join(f"out{o} ? out{o}->data : nullptr" for o in range(spec.num_outputs))
    out_sizes_init = ", ".join(f"out{o} ? out{o}->size : 0" for o in range(spec.num_outputs))

    meta_obj = {
        "op_type": spec.op_type,
        "domain": spec.domain,
        "plugin_version": spec.plugin_version,
        "plugin_namespace": spec.plugin_namespace,
        "num_inputs": spec.num_inputs,
        "num_outputs": spec.num_outputs,
        "attrs": [[a, c] for a, c, _t, _p, _d in norm_attrs],
    }
    meta_escaped = json.dumps(meta_obj, sort_keys=True).replace("\\", "\\\\").replace('"', '\\"')

    field_setup_lines = []
    field_parse_lines = []
    for a_name, c_ty, trt_ft, _pk, _d in norm_attrs:
        field_setup_lines.append(
            f'        mFields.emplace_back(nvinfer1::PluginField("{a_name}", nullptr, {trt_ft}, 1));'
        )
        field_parse_lines.append(
            f'                if (std::strcmp(f.name, "{a_name}") == 0 && f.data != nullptr) {{'
        )
        if c_ty == "float":
            field_parse_lines.append(
                f"                    if (f.type == nvinfer1::PluginFieldType::kFLOAT64) p.{a_name} = static_cast<float>(*static_cast<const double*>(f.data));"
            )
            field_parse_lines.append(
                f"                    else p.{a_name} = *static_cast<const float*>(f.data);"
            )
        elif c_ty == "double":
            field_parse_lines.append(
                f"                    if (f.type == nvinfer1::PluginFieldType::kFLOAT32) p.{a_name} = static_cast<double>(*static_cast<const float*>(f.data));"
            )
            field_parse_lines.append(
                f"                    else p.{a_name} = *static_cast<const double*>(f.data);"
            )
        elif c_ty == "int64_t":
            field_parse_lines.append(
                f"                    p.{a_name} = static_cast<int64_t>(*static_cast<const int32_t*>(f.data));"
            )
        else:
            field_parse_lines.append(
                f"                    p.{a_name} = *static_cast<const int32_t*>(f.data);"
            )
        field_parse_lines.append("                }")

    out_dim_cases = []
    for o_idx in range(spec.num_outputs):
        ref_in = min(max(0, int(out_map[o_idx])), spec.num_inputs - 1)
        out_dim_cases.append(f"        if (outputIndex == {o_idx}) return inputs[{ref_in}];")

    code = f"""#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#if defined(__CUDACC__)
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#define PLUGIN_HD __host__ __device__
#else
#define PLUGIN_HD
#endif

#if defined(ONNX_TRT_ENABLE_NVINFER)
#if defined(__has_include)
#if __has_include(<NvInferVersion.h>)
#include <NvInferVersion.h>
#endif
#endif
#if defined(__GNUC__) && defined(NV_TENSORRT_MAJOR) && NV_TENSORRT_MAJOR >= 10
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#endif
#include <NvInfer.h>
#if defined(__has_include)
#if __has_include(<NvInferRuntime.h>)
#include <NvInferRuntime.h>
#endif
#endif
#endif

extern "C" {{
typedef struct {{
    void* data;
    int* shape;
    int ndim;
    size_t size;
    int dtype;
}} PluginCTensor;
}}

struct {params_struct} {{
{chr(10).join(param_fields)}
}};

static inline {params_struct} make_default_params() {{
    {params_struct} p;
    std::memset(&p, 0, sizeof(p));
{chr(10).join(default_init_lines)}
    return p;
}}

static inline float host_fp16_bits_to_f32(uint16_t h) {{
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0;
    if (exp == 0) {{
        if (mant == 0) {{
            bits = sign;
        }} else {{
            exp = 1;
            while ((mant & 0x0400u) == 0) {{
                mant <<= 1;
                exp--;
            }}
            mant &= 0x03FFu;
            bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
        }}
    }} else if (exp == 31) {{
        bits = sign | 0x7F800000u | (mant << 13);
    }} else {{
        bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }}
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(float));
    return out;
}}

static inline uint16_t host_f32_to_fp16_bits(float v) {{
    uint32_t bits = 0;
    std::memcpy(&bits, &v, sizeof(uint32_t));
    uint32_t sign = (bits >> 16) & 0x8000u;
    int32_t exp = (int32_t)((bits >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = bits & 0x007FFFFFu;
    if (((bits >> 23) & 0xFFu) == 0xFFu) {{
        return (uint16_t)(sign | 0x7C00u | (mant ? 0x0200u : 0u));
    }}
    if (exp <= 0) {{
        if (exp < -10) return (uint16_t)sign;
        mant = (mant | 0x00800000u) >> (1 - exp);
        return (uint16_t)(sign | ((mant + 0x00001000u) >> 13));
    }}
    if (exp >= 31) {{
        return (uint16_t)(sign | 0x7C00u);
    }}
    return (uint16_t)(sign | ((uint32_t)exp << 10) | ((mant + 0x00001000u) >> 13));
}}

PLUGIN_HD static inline float plugin_load_as_f32(const void* ptr, int elem_dtype, size_t idx) {{
    if (!ptr) return 0.0f;
    if (elem_dtype == 10) {{
#if defined(__CUDA_ARCH__)
        return __half2float(((const __half*)ptr)[idx]);
#else
        return host_fp16_bits_to_f32(((const uint16_t*)ptr)[idx]);
#endif
    }}
    if (elem_dtype == 11) {{
        return (float)(((const double*)ptr)[idx]);
    }}
    return ((const float*)ptr)[idx];
}}

PLUGIN_HD static inline void plugin_store_from_f32(void* ptr, int elem_dtype, size_t idx, float val) {{
    if (!ptr) return;
    if (elem_dtype == 10) {{
#if defined(__CUDA_ARCH__)
        ((__half*)ptr)[idx] = __float2half(val);
#else
        ((uint16_t*)ptr)[idx] = host_f32_to_fp16_bits(val);
#endif
        return;
    }}
    if (elem_dtype == 11) {{
        ((double*)ptr)[idx] = (double)val;
        return;
    }}
    ((float*)ptr)[idx] = val;
}}

struct {cls_base}IoPack {{
    const void* ins[{spec.num_inputs}];
    size_t in_sizes[{spec.num_inputs}];
    void* outs[{spec.num_outputs}];
    size_t out_sizes[{spec.num_outputs}];
}};

PLUGIN_HD static inline void {snake}_eval_point(
    size_t idx,
    const void* const* ins,
    const size_t* in_sizes,
    void* const* outs,
    const size_t* out_sizes,
    int elem_dtype,
    const {params_struct}& params
) {{
{chr(10).join(unpack_params_lines)}
{chr(10).join(load_inputs_lines)}
{chr(10).join(init_outputs_lines)}
    {{
        {spec.scalar_expr}
    }}
{chr(10).join(store_outputs_lines)}
}}

#if defined(__CUDACC__)
__global__ static void {snake}_cuda_kernel(
    {cls_base}IoPack pack,
    size_t max_elems,
    int elem_dtype,
    {params_struct} params
) {{
    size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    if (idx >= max_elems) return;
    {snake}_eval_point(idx, pack.ins, pack.in_sizes, pack.outs, pack.out_sizes, elem_dtype, params);
}}
#endif

static void {snake}_dispatch_host(
    const {cls_base}IoPack& pack,
    size_t max_elems,
    int elem_dtype,
    const {params_struct}& params
) {{
    for (size_t idx = 0; idx < max_elems; ++idx) {{
        {snake}_eval_point(idx, pack.ins, pack.in_sizes, pack.outs, pack.out_sizes, elem_dtype, params);
    }}
}}

#if defined(__CUDACC__)
static int {snake}_elem_bytes(int elem_dtype) {{
    if (elem_dtype == 10) return 2;
    if (elem_dtype == 11) return 8;
    return 4;
}}

static bool {snake}_is_device_ptr(const void* p) {{
    if (!p) return false;
    cudaPointerAttributes attr;
    cudaError_t err = cudaPointerGetAttributes(&attr, p);
    if (err != cudaSuccess) {{
        cudaGetLastError();
        return false;
    }}
#if CUDART_VERSION >= 10000
    return attr.type == cudaMemoryTypeDevice || attr.type == cudaMemoryTypeManaged;
#else
    return attr.memoryType == cudaMemoryTypeDevice;
#endif
}}

static int {snake}_launch_device(
    const {cls_base}IoPack& pack,
    size_t max_elems,
    int elem_dtype,
    const {params_struct}& params,
    cudaStream_t stream
) {{
    if (max_elems == 0) return 0;
    int threads = 256;
    int blocks = (int)((max_elems + (size_t)threads - 1) / (size_t)threads);
    {snake}_cuda_kernel<<<blocks, threads, 0, stream>>>(pack, max_elems, elem_dtype, params);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}}
#endif

static int {snake}_map_ctensor_dtype(int ct_dtype) {{
    if (ct_dtype == 2) return 10;
    if (ct_dtype == 5) return 11;
    return 1;
}}

extern "C" {{

const char* {snake}_plugin_metadata_json() {{
    return "{meta_escaped}";
}}

int {snake}_has_nvinfer_plugin() {{
#if defined(ONNX_TRT_ENABLE_NVINFER)
    return 1;
#else
    return 0;
#endif
}}

size_t {snake}_param_struct_size() {{
    return sizeof({params_struct});
}}

void {snake}_cpu_forward({c_abi_sig}) {{
{chr(10).join(pack_from_abi_lines)}
    {cls_base}IoPack pack = {{
        {{{in_ptrs_init}}},
        {{{in_sizes_init}}},
        {{{out_ptrs_init}}},
        {{{out_sizes_init}}}
    }};
    size_t max_elems = 0;
    for (int o = 0; o < {spec.num_outputs}; ++o) {{
        if (pack.out_sizes[o] > max_elems) max_elems = pack.out_sizes[o];
    }}
    int elem_dt = {snake}_map_ctensor_dtype(out0 ? out0->dtype : 4);
    {snake}_dispatch_host(pack, max_elems, elem_dt, p);
}}

void {snake}_cuda_forward({c_abi_sig}) {{
#if defined(__CUDACC__)
{chr(10).join(pack_from_abi_lines)}
    {cls_base}IoPack host_pack = {{
        {{{in_ptrs_init}}},
        {{{in_sizes_init}}},
        {{{out_ptrs_init}}},
        {{{out_sizes_init}}}
    }};
    size_t max_elems = 0;
    for (int o = 0; o < {spec.num_outputs}; ++o) {{
        if (host_pack.out_sizes[o] > max_elems) max_elems = host_pack.out_sizes[o];
    }}
    if (max_elems == 0) return;
    int elem_dt = {snake}_map_ctensor_dtype(out0 ? out0->dtype : 4);
    size_t eb = (size_t){snake}_elem_bytes(elem_dt);
    {cls_base}IoPack dev_pack = host_pack;
    std::vector<void*> temp_allocs;
    for (int i = 0; i < {spec.num_inputs}; ++i) {{
        if (host_pack.ins[i] && host_pack.in_sizes[i] > 0 && !{snake}_is_device_ptr(host_pack.ins[i])) {{
            void* dp = nullptr;
            size_t nb = host_pack.in_sizes[i] * eb;
            if (cudaMalloc(&dp, nb) == cudaSuccess) {{
                cudaMemcpy(dp, host_pack.ins[i], nb, cudaMemcpyHostToDevice);
                dev_pack.ins[i] = dp;
                temp_allocs.push_back(dp);
            }}
        }}
    }}
    void* staged_outs[{spec.num_outputs}] = {{nullptr}};
    for (int o = 0; o < {spec.num_outputs}; ++o) {{
        if (host_pack.outs[o] && host_pack.out_sizes[o] > 0 && !{snake}_is_device_ptr(host_pack.outs[o])) {{
            void* dp = nullptr;
            size_t nb = host_pack.out_sizes[o] * eb;
            if (cudaMalloc(&dp, nb) == cudaSuccess) {{
                dev_pack.outs[o] = dp;
                staged_outs[o] = dp;
                temp_allocs.push_back(dp);
            }}
        }}
    }}
    {snake}_launch_device(dev_pack, max_elems, elem_dt, p, 0);
    for (int o = 0; o < {spec.num_outputs}; ++o) {{
        if (staged_outs[o]) {{
            cudaMemcpy(host_pack.outs[o], staged_outs[o], host_pack.out_sizes[o] * eb, cudaMemcpyDeviceToHost);
        }}
    }}
    for (void* dp : temp_allocs) cudaFree(dp);
#else
    {snake}_cpu_forward({c_abi_fwd_args});
#endif
}}

}}

#if defined(ONNX_TRT_ENABLE_NVINFER)
namespace {{

static const char* kPluginName = "{spec.op_type}";
static const char* kPluginVersion = "{spec.plugin_version}";

class {plugin_cls} final : public nvinfer1::IPluginV2DynamicExt {{
public:
    explicit {plugin_cls}(const {params_struct}& params)
        : mParams(params), mNamespace("{spec.plugin_namespace}") {{}}

    {plugin_cls}(const void* serialData, size_t serialLength)
        : mParams(make_default_params()), mNamespace("{spec.plugin_namespace}") {{
        if (serialData != nullptr && serialLength >= sizeof({params_struct})) {{
            std::memcpy(&mParams, serialData, sizeof({params_struct}));
        }}
    }}

    nvinfer1::IPluginV2DynamicExt* clone() const noexcept override {{
        auto* p = new {plugin_cls}(mParams);
        p->setPluginNamespace(mNamespace.c_str());
        return p;
    }}

    nvinfer1::DimsExprs getOutputDimensions(
        int outputIndex,
        const nvinfer1::DimsExprs* inputs,
        int nbInputs,
        nvinfer1::IExprBuilder& exprBuilder
    ) noexcept override {{
        (void)nbInputs;
        (void)exprBuilder;
{chr(10).join(out_dim_cases)}
        return inputs[0];
    }}

    bool supportsFormatCombination(
        int pos,
        const nvinfer1::PluginTensorDesc* inOut,
        int nbInputs,
        int nbOutputs
    ) noexcept override {{
        (void)nbInputs;
        (void)nbOutputs;
        const auto& desc = inOut[pos];
        if (desc.format != nvinfer1::TensorFormat::kLINEAR) return false;
        if (pos == 0) {{
            return desc.type == nvinfer1::DataType::kFLOAT || desc.type == nvinfer1::DataType::kHALF;
        }}
        return desc.type == inOut[0].type;
    }}

    void configurePlugin(
        const nvinfer1::DynamicPluginTensorDesc* in,
        int nbInputs,
        const nvinfer1::DynamicPluginTensorDesc* out,
        int nbOutputs
    ) noexcept override {{
        (void)in;
        (void)nbInputs;
        (void)out;
        (void)nbOutputs;
    }}

    size_t getWorkspaceSize(
        const nvinfer1::PluginTensorDesc* inputs,
        int nbInputs,
        const nvinfer1::PluginTensorDesc* outputs,
        int nbOutputs
    ) const noexcept override {{
        (void)inputs;
        (void)nbInputs;
        (void)outputs;
        (void)nbOutputs;
        return 0;
    }}

    int enqueue(
        const nvinfer1::PluginTensorDesc* inputDesc,
        const nvinfer1::PluginTensorDesc* outputDesc,
        const void* const* inputs,
        void* const* outputs,
        void* workspace,
        cudaStream_t stream
    ) noexcept override {{
        (void)workspace;
        {cls_base}IoPack pack;
        for (int i = 0; i < {spec.num_inputs}; ++i) {{
            pack.ins[i] = inputs[i];
            size_t vol = 1;
            for (int d = 0; d < inputDesc[i].dims.nbDims; ++d) {{
                vol *= (size_t)(inputDesc[i].dims.d[d] > 0 ? inputDesc[i].dims.d[d] : 0);
            }}
            pack.in_sizes[i] = (inputDesc[i].dims.nbDims == 0) ? 1 : vol;
        }}
        size_t max_elems = 0;
        for (int o = 0; o < {spec.num_outputs}; ++o) {{
            pack.outs[o] = outputs[o];
            size_t vol = 1;
            for (int d = 0; d < outputDesc[o].dims.nbDims; ++d) {{
                vol *= (size_t)(outputDesc[o].dims.d[d] > 0 ? outputDesc[o].dims.d[d] : 0);
            }}
            pack.out_sizes[o] = (outputDesc[o].dims.nbDims == 0) ? 1 : vol;
            if (pack.out_sizes[o] > max_elems) max_elems = pack.out_sizes[o];
        }}
        int elem_dt = (outputDesc[0].type == nvinfer1::DataType::kHALF) ? 10 : 1;
#if defined(__CUDACC__)
        return {snake}_launch_device(pack, max_elems, elem_dt, mParams, stream);
#else
        (void)stream;
        {snake}_dispatch_host(pack, max_elems, elem_dt, mParams);
        return 0;
#endif
    }}

    nvinfer1::DataType getOutputDataType(
        int index,
        const nvinfer1::DataType* inputTypes,
        int nbInputs
    ) const noexcept override {{
        (void)index;
        (void)nbInputs;
        return inputTypes[0];
    }}

    const char* getPluginType() const noexcept override {{ return kPluginName; }}
    const char* getPluginVersion() const noexcept override {{ return kPluginVersion; }}
    int getNbOutputs() const noexcept override {{ return {spec.num_outputs}; }}
    int initialize() noexcept override {{ return 0; }}
    void terminate() noexcept override {{}}
    size_t getSerializationSize() const noexcept override {{ return sizeof({params_struct}); }}
    void serialize(void* buffer) const noexcept override {{
        if (buffer != nullptr) std::memcpy(buffer, &mParams, sizeof({params_struct}));
    }}
    void destroy() noexcept override {{ delete this; }}
    void setPluginNamespace(const char* pluginNamespace) noexcept override {{
        mNamespace = pluginNamespace ? pluginNamespace : "";
    }}
    const char* getPluginNamespace() const noexcept override {{ return mNamespace.c_str(); }}

private:
    {params_struct} mParams;
    std::string mNamespace;
}};

class {creator_cls} final : public nvinfer1::IPluginCreator {{
public:
    {creator_cls}() : mNamespace("{spec.plugin_namespace}") {{
{chr(10).join(field_setup_lines) if field_setup_lines else "        mFields.clear();"}
        mFC.nbFields = static_cast<int>(mFields.size());
        mFC.fields = mFields.empty() ? nullptr : mFields.data();
    }}

    const char* getPluginName() const noexcept override {{ return kPluginName; }}
    const char* getPluginVersion() const noexcept override {{ return kPluginVersion; }}
    const nvinfer1::PluginFieldCollection* getFieldNames() noexcept override {{ return &mFC; }}

    nvinfer1::IPluginV2* createPlugin(
        const char* name,
        const nvinfer1::PluginFieldCollection* fc
    ) noexcept override {{
        (void)name;
        {params_struct} p = make_default_params();
        if (fc != nullptr && fc->fields != nullptr) {{
            for (int i = 0; i < fc->nbFields; ++i) {{
                const auto& f = fc->fields[i];
                if (!f.name) continue;
{chr(10).join(field_parse_lines) if field_parse_lines else "                (void)f;"}
            }}
        }}
        auto* plugin = new {plugin_cls}(p);
        plugin->setPluginNamespace(mNamespace.c_str());
        return plugin;
    }}

    nvinfer1::IPluginV2* deserializePlugin(
        const char* name,
        const void* serialData,
        size_t serialLength
    ) noexcept override {{
        (void)name;
        auto* plugin = new {plugin_cls}(serialData, serialLength);
        plugin->setPluginNamespace(mNamespace.c_str());
        return plugin;
    }}

    void setPluginNamespace(const char* pluginNamespace) noexcept override {{
        mNamespace = pluginNamespace ? pluginNamespace : "";
    }}
    const char* getPluginNamespace() const noexcept override {{ return mNamespace.c_str(); }}

private:
    std::string mNamespace;
    std::vector<nvinfer1::PluginField> mFields;
    nvinfer1::PluginFieldCollection mFC{{0, nullptr}};
}};

REGISTER_TENSORRT_PLUGIN({creator_cls});

}}
#endif
"""
    return code


def generate_trt_plugin_makefile(spec: TRTPluginSpec, source_filename: str | None = None, lib_filename: str | None = None) -> str:
    snake = _to_snake_case(spec.op_type)
    src_name = source_filename or f"{snake}_plugin.cu"
    so_name = lib_filename or f"lib{snake}_plugin.so"
    lines = [
        "NVCC ?= nvcc",
        "CXX ?= g++",
        "UNAME_M := $(shell uname -m 2>/dev/null || echo unknown)",
        "TEGRA_ORIN := $(shell if [ -f /proc/device-tree/compatible ] && tr '\\0' '\\n' </proc/device-tree/compatible 2>/dev/null | grep -qi tegra234; then echo 1; else echo 0; fi)",
        "ifeq ($(TEGRA_ORIN),1)",
        "CUDA_ARCH ?= sm_87",
        "HOST_CFLAGS ?= -mcpu=cortex-a78ae",
        "else",
        "CUDA_ARCH ?= sm_86",
        "HOST_CFLAGS ?=",
        "endif",
        "TRT_INC ?= /usr/include/aarch64-linux-gnu",
        "TRT_LIB ?= /usr/lib/aarch64-linux-gnu",
        f"TARGET = {so_name}",
        f"SRC = {src_name}",
        "",
        ".PHONY: all simulate clean",
        "",
        "all: $(TARGET)",
        "",
        "$(TARGET): $(SRC)",
        "\t$(NVCC) -std=c++20 -O3 -arch=$(CUDA_ARCH) -DONNX_TRT_ENABLE_NVINFER -I$(TRT_INC) --compiler-options '-fPIC -Wall -Wextra' -shared $(SRC) -o $(TARGET) -L$(TRT_LIB) -lnvinfer -lcudart",
        "",
        "simulate: $(SRC)",
        "\t$(CXX) -x c++ -std=c++20 -O3 -fPIC $(HOST_CFLAGS) -Wall -Wextra -DONNX_CUDA_SIMULATE_DEVICE -shared $(SRC) -o $(TARGET) -lm -lpthread",
        "",
        "clean:",
        "\trm -f $(TARGET)",
        "",
    ]
    return "\n".join(lines)


def write_trt_plugin_project(
    spec: TRTPluginSpec,
    output_dir: str | Path,
) -> dict[str, Path]:
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    snake = _to_snake_case(spec.op_type)
    cu_path = out_root / f"{snake}_plugin.cu"
    mk_path = out_root / "Makefile"
    so_path = out_root / f"lib{snake}_plugin.so"

    cu_path.write_text(generate_trt_plugin_source(spec), encoding="utf-8")
    mk_path.write_text(generate_trt_plugin_makefile(spec, cu_path.name, so_path.name), encoding="utf-8")
    return {
        "source": cu_path,
        "makefile": mk_path,
        "library": so_path,
    }


def build_trt_plugin(
    spec: TRTPluginSpec,
    output_dir: str | Path,
    *,
    arch: str | None = None,
    simulate_host: bool | None = None,
    require_trt: bool = False,
) -> dict:
    paths = write_trt_plugin_project(spec, output_dir)
    cu_path = paths["source"]
    so_path = paths["library"]
    script = Path(__file__).resolve().parent.parent / "tools" / "commands" / "build_trt_plugin.sh"

    use_sim = simulate_host
    if use_sim is None:
        has_nvcc = shutil.which("nvcc") is not None or Path("/usr/local/cuda/bin/nvcc").exists()
        use_sim = not has_nvcc

    cmd = ["bash", str(script), "--source", str(cu_path), "--output", str(so_path)]
    if arch:
        cmd.extend(["--arch", str(arch)])
    if use_sim:
        cmd.append("--simulate-host")
    if require_trt:
        cmd.append("--require-trt")

    env = os.environ.copy()
    env.pop("LD_PRELOAD", None)
    subprocess.run(cmd, check=True, env=env, capture_output=True, text=True)

    snake = _to_snake_case(spec.op_type)
    cdll = ctypes.CDLL(str(so_path.resolve()))
    meta_fn = getattr(cdll, f"{snake}_plugin_metadata_json")
    meta_fn.restype = ctypes.c_char_p
    has_trt_fn = getattr(cdll, f"{snake}_has_nvinfer_plugin")
    has_trt_fn.restype = ctypes.c_int

    metadata = json.loads(meta_fn().decode("utf-8"))
    return {
        "source": cu_path,
        "makefile": paths["makefile"],
        "library": so_path,
        "cpu_symbol": f"{snake}_cpu_forward",
        "cuda_symbol": f"{snake}_cuda_forward",
        "has_nvinfer_plugin": bool(has_trt_fn()),
        "simulated_host": bool(use_sim),
        "metadata": metadata,
    }


def build_and_register_trt_plugin(
    spec: TRTPluginSpec,
    output_dir: str | Path,
    *,
    arch: str | None = None,
    simulate_host: bool | None = None,
    require_trt: bool = False,
    versions: list[int] | tuple[int, ...] | None = None,
) -> dict:
    built = build_trt_plugin(
        spec,
        output_dir,
        arch=arch,
        simulate_host=simulate_host,
        require_trt=require_trt,
    )
    attr_sig = [
        (a_name, py_kind, d_val)
        for a_name, _c_ty, _tft, py_kind, d_val in spec.normalized_attrs()
    ]
    out_map = list(spec.output_input_index or [0] * spec.num_outputs)
    if len(out_map) < spec.num_outputs:
        out_map.extend([0] * (spec.num_outputs - len(out_map)))

    if spec.shape_fn is not None:
        shape_fn = spec.shape_fn
    elif spec.num_outputs == 1:
        ref0 = min(max(0, int(out_map[0])), spec.num_inputs - 1)
        shape_fn = lambda *in_shapes, _r=ref0, **kw: in_shapes[_r]
    else:
        refs = [min(max(0, int(idx)), spec.num_inputs - 1) for idx in out_map[:spec.num_outputs]]
        shape_fn = lambda *in_shapes, _rs=refs, **kw: [in_shapes[r] for r in _rs]

    so_str = str(Path(built["library"]).resolve())
    register_custom_op(
        spec.op_type,
        domain=spec.domain,
        versions=versions,
        shape_fn=shape_fn,
        output_dtypes=spec.output_dtypes,
        c_library=so_str,
        c_symbol=built["cpu_symbol"],
        cuda_library=so_str,
        cuda_symbol=built["cuda_symbol"],
        attr_signature=attr_sig,
        trt_plugin_library=so_str,
        trt_plugin_name=spec.op_type,
    )
    return built


def generate_trt_llm_plugins_source(*, plugin_namespace: str = "") -> str:
    ns_lit = json.dumps(str(plugin_namespace))
    return f"""#if defined(__has_include)
#if __has_include(<NvInferVersion.h>)
#include <NvInferVersion.h>
#endif
#endif
#if defined(__GNUC__) && defined(NV_TENSORRT_MAJOR) && NV_TENSORRT_MAJOR >= 10
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#endif
#include <NvInfer.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#if defined(__CUDACC__)
#if defined(__has_include)
#if __has_include(<mma.h>)
#include <mma.h>
#define OT_TRT_HAS_WMMA 1
#endif
#if __has_include(<sm_61_intrinsics.h>)
#include <sm_61_intrinsics.h>
#endif
#else
#include <mma.h>
#include <sm_61_intrinsics.h>
#define OT_TRT_HAS_WMMA 1
#endif
#endif
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace ot_trt_llm {{

struct MatMulNBitsParams {{
    int32_t K;
    int32_t N;
    int32_t block_size;
    int32_t bits;
    int32_t act_quant;
}};

struct QuantKVAttnParams {{
    int32_t q_num_heads;
    int32_t kv_num_heads;
    int32_t is_causal;
    int32_t window_size;
    float scale;
    float softcap;
}};

#if defined(__CUDACC__)
#define OT_TRT_HD __host__ __device__
#else
#define OT_TRT_HD
#endif

OT_TRT_HD static inline float dev_read_f(const void* ptr, nvinfer1::DataType dt, size_t idx) {{
#if defined(__CUDACC__)
    if (dt == nvinfer1::DataType::kHALF) return __half2float(((const __half*)ptr)[idx]);
#else
    if (dt == nvinfer1::DataType::kHALF) {{
        uint16_t h = ((const uint16_t*)ptr)[idx];
        uint32_t s = ((uint32_t)h & 0x8000U) << 16;
        uint32_t e = (h >> 10) & 0x1FU;
        uint32_t m = h & 0x3FFU;
        uint32_t b = (e == 0) ? s : ((e == 31) ? (s | 0x7F800000U | (m << 13)) : (s | ((e - 15U + 127U) << 23) | (m << 13)));
        float f = 0.0f;
        std::memcpy(&f, &b, sizeof(float));
        return f;
    }}
#endif
    if (dt == nvinfer1::DataType::kINT8) return (float)(((const int8_t*)ptr)[idx]);
    return ((const float*)ptr)[idx];
}}

OT_TRT_HD static inline void dev_write_f(void* ptr, nvinfer1::DataType dt, size_t idx, float val) {{
#if defined(__CUDACC__)
    if (dt == nvinfer1::DataType::kHALF) ((__half*)ptr)[idx] = __float2half(val);
    else ((float*)ptr)[idx] = val;
#else
    if (dt == nvinfer1::DataType::kHALF) {{
        uint32_t b = 0;
        std::memcpy(&b, &val, sizeof(float));
        uint16_t s = (uint16_t)((b >> 16) & 0x8000U);
        int32_t e = (int32_t)((b >> 23) & 0xFFU) - 127 + 15;
        uint16_t m = (uint16_t)((b >> 13) & 0x3FFU);
        ((uint16_t*)ptr)[idx] = (e <= 0) ? s : ((e >= 31) ? (uint16_t)(s | 0x7C00U) : (uint16_t)(s | ((uint16_t)e << 10) | m));
    }} else {{
        ((float*)ptr)[idx] = val;
    }}
#endif
}}

OT_TRT_HD static inline int32_t ot_trt_dp4a_s8(int32_t a, int32_t b, int32_t c) {{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 610)
    return __dp4a(a, b, c);
#else
    const int8_t* pa = (const int8_t*)&a;
    const int8_t* pb = (const int8_t*)&b;
    return c + (int32_t)pa[0] * (int32_t)pb[0] + (int32_t)pa[1] * (int32_t)pb[1] +
           (int32_t)pa[2] * (int32_t)pb[2] + (int32_t)pa[3] * (int32_t)pb[3];
#endif
}}

OT_TRT_HD static inline bool ot_trt_is_q4k(MatMulNBitsParams p, nvinfer1::DataType dt_sc, int has_zp) {{
    return p.bits == 4 && p.block_size == 256 && has_zp == 0 &&
           (dt_sc == nvinfer1::DataType::kUINT8 || dt_sc == nvinfer1::DataType::kINT8);
}}

OT_TRT_HD static inline float ot_trt_f16_bits_to_f32(uint16_t h) {{
#if defined(__CUDA_ARCH__)
    return __half2float(*reinterpret_cast<const __half*>(&h));
#else
    uint32_t sign = ((uint32_t)h & 0x8000U) << 16;
    uint32_t exp = (h >> 10) & 0x1FU;
    uint32_t mant = h & 0x03FFU;
    uint32_t bits = 0;
    if (exp == 0) {{
        if (mant == 0) {{
            bits = sign;
        }} else {{
            exp = 1;
            while ((mant & 0x0400U) == 0) {{
                mant <<= 1;
                exp--;
            }}
            mant &= 0x03FFU;
            bits = sign | ((exp + 112U) << 23) | (mant << 13);
        }}
    }} else if (exp == 31U) {{
        bits = sign | 0x7F800000U | (mant << 13);
    }} else {{
        bits = sign | ((exp + 112U) << 23) | (mant << 13);
    }}
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(float));
    return f;
#endif
}}

OT_TRT_HD static inline void ot_trt_q4k_decode_header(const uint8_t* hdr16, float eff_sc[8], float eff_min[8]) {{
    uint16_t db = (uint16_t)hdr16[0] | ((uint16_t)hdr16[1] << 8);
    uint16_t mb = (uint16_t)hdr16[2] | ((uint16_t)hdr16[3] << 8);
    float d = ot_trt_f16_bits_to_f32(db);
    float dmin = ot_trt_f16_bits_to_f32(mb);
    const uint8_t* sm = hdr16 + 4;
    for (int sb = 0; sb < 4; ++sb) {{
        eff_sc[sb] = d * (float)(sm[sb] & 63U);
        eff_min[sb] = dmin * (float)(sm[sb + 4] & 63U);
        eff_sc[sb + 4] = d * (float)((sm[sb + 8] & 0x0FU) | ((sm[sb] >> 6) << 4));
        eff_min[sb + 4] = dmin * (float)((sm[sb + 8] >> 4) | ((sm[sb + 4] >> 6) << 4));
    }}
}}

OT_TRT_HD static inline float eval_q4k_elem(int k, int n, int n_sup, const uint8_t* dq, const uint8_t* dsc_u8) {{
    int sp = k >> 8;
    int rem = k & 255;
    int sb = rem >> 5;
    int off = rem & 31;
    const uint8_t* hdr = dsc_u8 + ((size_t)n * (size_t)n_sup + (size_t)sp) * 16U;
    uint16_t db = (uint16_t)hdr[0] | ((uint16_t)hdr[1] << 8);
    uint16_t mb = (uint16_t)hdr[2] | ((uint16_t)hdr[3] << 8);
    const uint8_t* sm = hdr + 4;
    uint8_t sq = (sb < 4) ? (sm[sb] & 63U) : (uint8_t)((sm[sb + 4] & 0x0FU) | ((sm[sb - 4] >> 6) << 4));
    uint8_t mq = (sb < 4) ? (sm[sb + 4] & 63U) : (uint8_t)((sm[sb + 4] >> 4) | ((sm[sb] >> 6) << 4));
    const uint8_t* qb = dq + ((size_t)n * (size_t)n_sup + (size_t)sp) * 128U + (size_t)sb * 16U;
    uint8_t bv = qb[off >> 1];
    uint8_t qv = (off & 1) ? ((bv >> 4) & 0x0FU) : (bv & 0x0FU);
    return ot_trt_f16_bits_to_f32(db) * (float)sq * (float)qv - ot_trt_f16_bits_to_f32(mb) * (float)mq;
}}

OT_TRT_HD static inline int ot_trt_quant_kind(
    MatMulNBitsParams p, nvinfer1::DataType dt_sc, int has_zp, size_t elems_sc
) {{
    if (p.bits != 4 || has_zp != 0) return 0;
    if (dt_sc != nvinfer1::DataType::kUINT8 && dt_sc != nvinfer1::DataType::kINT8) return 0;
    if (p.block_size == 256) {{
        size_t n_sup = (size_t)((p.K + 255) / 256);
        if (elems_sc == (size_t)p.N * n_sup * 14U) return 2;
        return 1;
    }}
    if (p.block_size == 32) {{
        size_t n_blk = (size_t)((p.K + 31) / 32);
        if (elems_sc == (size_t)p.N * n_blk * 2U) return 3;
    }}
    return 0;
}}

OT_TRT_HD static inline int8_t ot_trt_iq4nl_lut(uint8_t idx) {{
    static const int8_t tbl[16] = {{-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113}};
    return tbl[idx & 0x0FU];
}}

OT_TRT_HD static inline float eval_iq4nl_elem(int k, int n, int n_blk, const uint8_t* dq, const uint8_t* dsc_u8) {{
    int blk = k >> 5;
    int off = k & 31;
    const uint8_t* sp = dsc_u8 + ((size_t)n * (size_t)n_blk + (size_t)blk) * 2U;
    float d = ot_trt_f16_bits_to_f32((uint16_t)sp[0] | ((uint16_t)sp[1] << 8));
    const uint8_t* qb = dq + ((size_t)n * (size_t)n_blk + (size_t)blk) * 16U;
    uint8_t idx = (off < 16) ? (qb[off] & 0x0FU) : ((qb[off - 16] >> 4) & 0x0FU);
    return d * (float)ot_trt_iq4nl_lut(idx);
}}

OT_TRT_HD static inline int8_t ot_trt_q3k_unpack_q3(const uint8_t* qb96, int off) {{
    int hf = off >> 7;
    int rem = off & 127;
    int grp = rem >> 5;
    int l = rem & 31;
    uint8_t low2 = (qb96[hf * 32 + l] >> (grp * 2)) & 3U;
    uint8_t hbit = (qb96[64 + l] >> (hf * 4 + grp)) & 1U;
    return (int8_t)((int)(low2 | (hbit << 2)) - 4);
}}

OT_TRT_HD static inline void ot_trt_q3k_decode_header(const uint8_t* hdr14, float eff_sc[16]) {{
    uint16_t db = (uint16_t)hdr14[12] | ((uint16_t)hdr14[13] << 8);
    float d = ot_trt_f16_bits_to_f32(db);
    for (int j = 0; j < 4; ++j) {{
        uint8_t h = hdr14[8 + j];
        eff_sc[j] = d * (float)((int)((hdr14[j] & 0x0FU) | (((h >> 0) & 3U) << 4)) - 32);
        eff_sc[j + 4] = d * (float)((int)((hdr14[4 + j] & 0x0FU) | (((h >> 2) & 3U) << 4)) - 32);
        eff_sc[j + 8] = d * (float)((int)(((hdr14[j] >> 4) & 0x0FU) | (((h >> 4) & 3U) << 4)) - 32);
        eff_sc[j + 12] = d * (float)((int)(((hdr14[4 + j] >> 4) & 0x0FU) | (((h >> 6) & 3U) << 4)) - 32);
    }}
}}

OT_TRT_HD static inline float eval_q3k_elem(int k, int n, int n_sup, const uint8_t* dq, const uint8_t* dsc_u8) {{
    int sp = k >> 8;
    int rem = k & 255;
    int sb = rem >> 4;
    float eff_sc[16];
    ot_trt_q3k_decode_header(dsc_u8 + ((size_t)n * (size_t)n_sup + (size_t)sp) * 14U, eff_sc);
    const uint8_t* qb = dq + ((size_t)n * (size_t)n_sup + (size_t)sp) * 96U;
    return eff_sc[sb] * (float)ot_trt_q3k_unpack_q3(qb, rem);
}}

OT_TRT_HD static inline float eval_nbits_block_elem(
    int blk, int off, int n, int n_blks, int blob_sz, MatMulNBitsParams p,
    const uint8_t* dq, float sc, float zv
) {{
    const uint8_t* qb = dq + ((size_t)n * (size_t)n_blks + (size_t)blk) * (size_t)blob_sz;
    uint8_t qv = (p.bits == 4) ? ((off & 1) ? ((qb[off >> 1] >> 4) & 0x0F) : (qb[off >> 1] & 0x0F)) : qb[off];
    return ((float)qv - zv) * sc;
}}

#if defined(__CUDACC__)
__device__ __forceinline__ static void ot_trt_cp_async16(void* smem_ptr, const void* gmem_ptr, bool pred) {{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t smem_u32 = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    int src_sz = pred ? 16 : 0;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;" :: "r"(smem_u32), "l"(gmem_ptr), "r"(src_sz));
#else
    if (pred) {{
        uint4 v = *reinterpret_cast<const uint4*>(gmem_ptr);
        *reinterpret_cast<uint4*>(smem_ptr) = v;
    }} else {{
        *reinterpret_cast<uint4*>(smem_ptr) = make_uint4(0U, 0U, 0U, 0U);
    }}
#endif
}}

__device__ __forceinline__ static void ot_trt_cp_async_commit() {{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.commit_group;" ::);
#endif
}}

__device__ __forceinline__ static void ot_trt_cp_async_wait_one() {{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.wait_group 1;" ::);
#endif
}}

__device__ __forceinline__ static void ot_trt_cp_async_wait_all() {{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.wait_group 0;" ::);
#endif
}}

__device__ __forceinline__ static void ot_trt_mma_m16n8k32_s8(
    int32_t d[4], const uint32_t a[4], const uint32_t b[2], const int32_t c[4]
) {{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{{%0, %1, %2, %3}}, {{%4, %5, %6, %7}}, {{%8, %9}}, {{%10, %11, %12, %13}};"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]),
          "r"(c[0]), "r"(c[1]), "r"(c[2]), "r"(c[3])
    );
#else
    d[0] = ot_trt_dp4a_s8((int32_t)a[0], (int32_t)b[0], c[0]);
    d[1] = ot_trt_dp4a_s8((int32_t)a[1], (int32_t)b[0], c[1]);
    d[2] = ot_trt_dp4a_s8((int32_t)a[2], (int32_t)b[1], c[2]);
    d[3] = ot_trt_dp4a_s8((int32_t)a[3], (int32_t)b[1], c[3]);
#endif
}}

__global__ static void ot_trt_matmul_nbits_int8_tc_mma_kernel(
    size_t M, MatMulNBitsParams p, int q_kind,
    const void* da, nvinfer1::DataType dt_a,
    const uint8_t* dq, const void* dsc, nvinfer1::DataType dt_sc,
    const uint8_t* dzp, int has_zp,
    const void* dbias, nvinfer1::DataType dt_b, int has_bias,
    void* dy, nvinfer1::DataType dt_y
) {{
    __shared__ alignas(16) int8_t sm_a_i8[16][40];
    __shared__ alignas(16) int8_t sm_b_i8[8][40];
    __shared__ float sm_a_sc[16];
    __shared__ int32_t sm_a_sum[16];
    __shared__ float sm_b_sc[8];
    __shared__ float sm_b_min[8];
    __shared__ int32_t sm_c_tile[16][12];

    int lane = (int)threadIdx.x & 31;
    int tile_m = (int)blockIdx.y * 16;
    int tile_n = (int)blockIdx.x * 8;
    if (tile_m >= (int)M || tile_n >= p.N) return;

    float out_acc[16] = {{0.0f}};
    if (lane < 8 && (tile_n + lane) < p.N && has_bias && dbias) {{
        float bv = dev_read_f(dbias, dt_b, (size_t)(tile_n + lane));
        for (int r = 0; r < 16; ++r) out_acc[r] = bv;
    }}

    int n_sup = (p.K + 255) / 256;
    int n_blks = (p.K + p.block_size - 1) / p.block_size;
    int blob_sz = (p.block_size + 1) / 2;

    for (int k0 = 0; k0 < p.K; k0 += 32) {{
        int vk = (k0 + 32 <= p.K) ? 32 : (p.K - k0);
        for (int r = lane; r < 16; r += 32) {{
            int gm = tile_m + r;
            float amax = 0.0f;
            if (gm < (int)M) {{
                for (int j = 0; j < vk; ++j) {{
                    float av = fabsf(dev_read_f(da, dt_a, (size_t)gm * (size_t)p.K + (size_t)(k0 + j)));
                    if (av > amax) amax = av;
                }}
            }}
            float asc = (amax > 1e-30f) ? (amax / 127.0f) : 0.0f;
            float inv = (amax > 1e-30f) ? (127.0f / amax) : 0.0f;
            int32_t asum = 0;
            for (int j = 0; j < 32; ++j) {{
                int iv = 0;
                if (gm < (int)M && j < vk && asc > 0.0f) {{
                    float qf = dev_read_f(da, dt_a, (size_t)gm * (size_t)p.K + (size_t)(k0 + j)) * inv;
                    iv = (int)(qf >= 0.0f ? (qf + 0.5f) : (qf - 0.5f));
                    iv = iv > 127 ? 127 : (iv < -127 ? -127 : iv);
                }}
                sm_a_i8[r][j] = (int8_t)iv;
                asum += iv;
            }}
            sm_a_sc[r] = asc;
            sm_a_sum[r] = asum;
        }}
        if (lane < 8) {{
            int gn = tile_n + lane;
            float bsc = 0.0f, bmin = 0.0f;
            if (gn < p.N) {{
                if (q_kind == 1) {{
                    int sp = k0 >> 8;
                    int sb = (k0 & 255) >> 5;
                    float esc[8], emin[8];
                    ot_trt_q4k_decode_header((const uint8_t*)dsc + ((size_t)gn * (size_t)n_sup + (size_t)sp) * 16U, esc, emin);
                    bsc = esc[sb]; bmin = emin[sb];
                    const uint8_t* q_sb = dq + ((size_t)gn * (size_t)n_sup + (size_t)sp) * 128U + (size_t)sb * 16U;
                    for (int j = 0; j < 32; ++j) {{
                        uint8_t bv = (j < vk) ? q_sb[j >> 1] : 0U;
                        sm_b_i8[lane][j] = (int8_t)((j & 1) ? ((bv >> 4) & 0x0FU) : (bv & 0x0FU));
                    }}
                }} else if (q_kind == 3) {{
                    int blk = k0 >> 5;
                    const uint8_t* sp = (const uint8_t*)dsc + ((size_t)gn * (size_t)n_blks + (size_t)blk) * 2U;
                    bsc = ot_trt_f16_bits_to_f32((uint16_t)sp[0] | ((uint16_t)sp[1] << 8));
                    bmin = 0.0f;
                    const uint8_t* qb = dq + ((size_t)gn * (size_t)n_blks + (size_t)blk) * 16U;
                    for (int j = 0; j < 16; ++j) {{
                        sm_b_i8[lane][j] = (j < vk) ? ot_trt_iq4nl_lut(qb[j] & 0x0FU) : 0;
                        sm_b_i8[lane][j + 16] = (j + 16 < vk) ? ot_trt_iq4nl_lut(qb[j] >> 4) : 0;
                    }}
                }} else {{
                    int blk = k0 / p.block_size;
                    int off = k0 - blk * p.block_size;
                    bsc = dev_read_f(dsc, dt_sc, (size_t)gn * (size_t)n_blks + (size_t)blk);
                    int zp = 8;
                    if (has_zp && dzp) {{
                        uint8_t zb = dzp[(size_t)gn * (size_t)((n_blks + 1) / 2) + (size_t)(blk >> 1)];
                        zp = (int)((blk & 1) ? ((zb >> 4) & 0x0F) : (zb & 0x0F));
                    }}
                    bmin = bsc * (float)zp;
                    const uint8_t* q_blk = dq + ((size_t)gn * (size_t)n_blks + (size_t)blk) * (size_t)blob_sz + (size_t)(off >> 1);
                    for (int j = 0; j < 32; ++j) {{
                        uint8_t bv = (j < vk) ? q_blk[j >> 1] : 0U;
                        sm_b_i8[lane][j] = (int8_t)((j & 1) ? ((bv >> 4) & 0x0FU) : (bv & 0x0FU));
                    }}
                }}
            }} else {{
                for (int j = 0; j < 32; ++j) sm_b_i8[lane][j] = 0;
            }}
            sm_b_sc[lane] = bsc;
            sm_b_min[lane] = bmin;
        }}
        __syncwarp();
        int gid = lane >> 2;
        int tid_g = lane & 3;
        uint32_t frag_a[4], frag_b[2];
        std::memcpy(&frag_a[0], &sm_a_i8[gid][tid_g * 4], 4);
        std::memcpy(&frag_a[1], &sm_a_i8[gid + 8][tid_g * 4], 4);
        std::memcpy(&frag_a[2], &sm_a_i8[gid][16 + tid_g * 4], 4);
        std::memcpy(&frag_a[3], &sm_a_i8[gid + 8][16 + tid_g * 4], 4);
        std::memcpy(&frag_b[0], &sm_b_i8[gid][tid_g * 4], 4);
        std::memcpy(&frag_b[1], &sm_b_i8[gid][16 + tid_g * 4], 4);
        int32_t zc[4] = {{0, 0, 0, 0}}, fd[4];
        ot_trt_mma_m16n8k32_s8(fd, frag_a, frag_b, zc);
        sm_c_tile[gid][tid_g * 2] = fd[0];
        sm_c_tile[gid][tid_g * 2 + 1] = fd[1];
        sm_c_tile[gid + 8][tid_g * 2] = fd[2];
        sm_c_tile[gid + 8][tid_g * 2 + 1] = fd[3];
        __syncwarp();
        if (lane < 8 && (tile_n + lane) < p.N) {{
            for (int r = 0; r < 16; ++r) {{
                if (sm_a_sc[r] > 0.0f) {{
                    out_acc[r] += sm_a_sc[r] * (sm_b_sc[lane] * (float)sm_c_tile[r][lane] - sm_b_min[lane] * (float)sm_a_sum[r]);
                }}
            }}
        }}
        __syncwarp();
    }}
    if (lane < 8 && (tile_n + lane) < p.N) {{
        int gn = tile_n + lane;
        for (int r = 0; r < 16; ++r) {{
            int gm = tile_m + r;
            if (gm < (int)M) dev_write_f(dy, dt_y, (size_t)gm * (size_t)p.N + (size_t)gn, out_acc[r]);
        }}
    }}
}}

__global__ static void ot_trt_matmul_nbits_dp4a_cpasync_kernel(
    size_t M, MatMulNBitsParams p, int is_q4k,
    const void* da, nvinfer1::DataType dt_a,
    const uint8_t* dq, const void* dsc, nvinfer1::DataType dt_sc,
    const uint8_t* dzp, int has_zp,
    const void* dbias, nvinfer1::DataType dt_b, int has_bias,
    void* dy, nvinfer1::DataType dt_y
) {{
    __shared__ float sm_amax[8];
    __shared__ float sm_asc[8];
    __shared__ int32_t sm_asum[8];
    __shared__ int32_t sm_aq_even[36];
    __shared__ int32_t sm_aq_odd[36];
    __shared__ alignas(16) uint8_t sm_wq[2][8][144];

    int warp_id = (int)threadIdx.x >> 5;
    int lane = (int)threadIdx.x & 31;
    size_t m = (size_t)blockIdx.y;
    int n_col = (int)blockIdx.x * 8 + warp_id;
    if (m >= M) return;

    int n_sup = (p.K + 255) / 256;
    int n_blks = (p.K + p.block_size - 1) / p.block_size;
    int blob_sz = (p.block_size + 1) / 2;
    float total = (lane == 0 && n_col < p.N && has_bias && dbias) ? dev_read_f(dbias, dt_b, (size_t)n_col) : 0.0f;

    auto prefetch_weights = [&](int stg, int sp) {{
        uint8_t* dst = sm_wq[stg][warp_id];
        if (n_col < p.N && sp < n_sup) {{
            if (is_q4k) {{
                const uint8_t* q_src = dq + ((size_t)n_col * (size_t)n_sup + (size_t)sp) * 128U;
                const uint8_t* s_src = (const uint8_t*)dsc + ((size_t)n_col * (size_t)n_sup + (size_t)sp) * 16U;
                if (lane < 8) {{
                    if ((((uintptr_t)q_src) & 15U) == 0U) ot_trt_cp_async16(dst + lane * 16, q_src + lane * 16, true);
                    else std::memcpy(dst + lane * 16, q_src + lane * 16, 16);
                }} else if (lane == 8) {{
                    if ((((uintptr_t)s_src) & 15U) == 0U) ot_trt_cp_async16(dst + 128, s_src, true);
                    else std::memcpy(dst + 128, s_src, 16);
                }}
            }} else {{
                int k_base = sp * 256;
                int rem_k = p.K - k_base;
                int bytes_valid = (rem_k >= 256) ? 128 : ((rem_k > 0) ? ((rem_k + 1) >> 1) : 0);
                const uint8_t* q_src = dq + (size_t)n_col * (size_t)n_blks * (size_t)blob_sz + (size_t)(sp * 128);
                if (lane < 8) {{
                    int chunk_off = lane * 16;
                    if (chunk_off + 16 <= bytes_valid && ((((uintptr_t)(q_src + chunk_off)) & 15U) == 0U)) {{
                        ot_trt_cp_async16(dst + chunk_off, q_src + chunk_off, true);
                    }} else {{
                        for (int b = 0; b < 16; ++b) dst[chunk_off + b] = (chunk_off + b < bytes_valid) ? q_src[chunk_off + b] : 0U;
                    }}
                }}
            }}
        }} else if (lane < 9) {{
            std::memset(dst + lane * 16, 0, 16);
        }}
        ot_trt_cp_async_commit();
    }};

    if (n_sup > 0) prefetch_weights(0, 0);
    size_t a_row_base = m * (size_t)p.K;

    for (int sp = 0; sp < n_sup; ++sp) {{
        if (sp + 1 < n_sup) prefetch_weights((sp + 1) & 1, sp + 1);

        int sb = warp_id;
        int k0 = sp * 256 + sb * 32;
        float aval = (k0 + lane < p.K) ? dev_read_f(da, dt_a, a_row_base + (size_t)(k0 + lane)) : 0.0f;
        float amax = fabsf(aval);
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffU, amax, off));
        if (lane == 0) sm_amax[sb] = amax;
        __syncthreads();

        int act_grp = is_q4k ? 1 : ((p.block_size >= 128) ? 4 : ((p.block_size >= 64) ? 2 : 1));
        int grp_base = (sb / act_grp) * act_grp;
        float blk_amax = 0.0f;
        for (int g = 0; g < act_grp; ++g) {{
            if (sm_amax[grp_base + g] > blk_amax) blk_amax = sm_amax[grp_base + g];
        }}
        float a_sc = (blk_amax > 1e-30f) ? (blk_amax / 127.0f) : 0.0f;
        float inv_a = (blk_amax > 1e-30f) ? (127.0f / blk_amax) : 0.0f;
        int iv = 0;
        if (a_sc > 0.0f && (k0 + lane < p.K)) {{
            float qf = aval * inv_a;
            iv = (int)(qf >= 0.0f ? (qf + 0.5f) : (qf - 0.5f));
            iv = iv > 127 ? 127 : (iv < -127 ? -127 : iv);
        }}
        int asum = iv;
        for (int off = 16; off > 0; off >>= 1) asum += __shfl_down_sync(0xffffffffU, asum, off);
        if (lane == 0) {{
            sm_asc[sb] = a_sc;
            sm_asum[sb] = asum;
        }}
        int grp8 = lane >> 3;
        int sub8 = lane & 7;
        uint32_t byte_u = (uint32_t)(uint8_t)(int8_t)iv;
        uint32_t even_part = ((sub8 & 1) == 0) ? (byte_u << ((sub8 >> 1) * 8)) : 0U;
        uint32_t odd_part = ((sub8 & 1) == 1) ? (byte_u << ((sub8 >> 1) * 8)) : 0U;
        for (int off = 4; off > 0; off >>= 1) {{
            even_part |= __shfl_xor_sync(0xffffffffU, even_part, off);
            odd_part |= __shfl_xor_sync(0xffffffffU, odd_part, off);
        }}
        if (sub8 == 0) {{
            int v8_idx = sb * 4 + grp8;
            sm_aq_even[v8_idx] = (int32_t)even_part;
            sm_aq_odd[v8_idx] = (int32_t)odd_part;
        }}

        if (sp + 1 < n_sup) ot_trt_cp_async_wait_one();
        else ot_trt_cp_async_wait_all();
        __syncthreads();

        if (n_col < p.N) {{
            const uint8_t* w_stg = sm_wq[sp & 1][warp_id];
            int my_sb = lane >> 2;
            int k_sub = sp * 256 + my_sb * 32;
            float lane_contrib = 0.0f;
            if (k_sub < p.K && sm_asc[my_sb] > 0.0f) {{
                uint32_t w32 = 0;
                std::memcpy(&w32, w_stg + lane * 4, 4);
                int32_t wp_even = (int32_t)(w32 & 0x0F0F0F0FU);
                int32_t wp_odd = (int32_t)((w32 >> 4) & 0x0F0F0F0FU);
                int32_t dot_i32 = ot_trt_dp4a_s8(wp_even, sm_aq_even[lane], 0);
                dot_i32 = ot_trt_dp4a_s8(wp_odd, sm_aq_odd[lane], dot_i32);

                if (is_q4k) {{
                    float eff_sc[8], eff_min[8];
                    ot_trt_q4k_decode_header(w_stg + 128, eff_sc, eff_min);
                    lane_contrib = sm_asc[my_sb] * eff_sc[my_sb] * (float)dot_i32;
                    if ((lane & 3) == 0) lane_contrib -= sm_asc[my_sb] * eff_min[my_sb] * (float)sm_asum[my_sb];
                }} else {{
                    int blk = k_sub / p.block_size;
                    float w_sc = dev_read_f(dsc, dt_sc, (size_t)n_col * (size_t)n_blks + (size_t)blk);
                    int zp = 8;
                    if (has_zp && dzp) {{
                        uint8_t zb = dzp[(size_t)n_col * (size_t)((n_blks + 1) / 2) + (size_t)(blk >> 1)];
                        zp = (int)((blk & 1) ? ((zb >> 4) & 0x0F) : (zb & 0x0F));
                    }}
                    lane_contrib = (sm_asc[my_sb] * w_sc) * (float)dot_i32;
                    if ((lane & 3) == 0) lane_contrib -= (sm_asc[my_sb] * w_sc) * (float)(zp * sm_asum[my_sb]);
                }}
            }}
            for (int off = 16; off > 0; off >>= 1) lane_contrib += __shfl_down_sync(0xffffffffU, lane_contrib, off);
            if (lane == 0) total += lane_contrib;
        }}
        __syncthreads();
    }}

    if (n_col < p.N && lane == 0) {{
        dev_write_f(dy, dt_y, m * (size_t)p.N + (size_t)n_col, total);
    }}
}}

__global__ static void ot_trt_matmul_nbits_q4k_cpasync_f32_kernel(
    size_t M, MatMulNBitsParams p,
    const void* da, nvinfer1::DataType dt_a,
    const uint8_t* dq, const uint8_t* dsc,
    const void* dbias, nvinfer1::DataType dt_b, int has_bias,
    void* dy, nvinfer1::DataType dt_y
) {{
    __shared__ float sm_a[260];
    __shared__ float sm_asum[8];
    __shared__ alignas(16) uint8_t sm_wq[2][8][144];

    int warp_id = (int)threadIdx.x >> 5;
    int lane = (int)threadIdx.x & 31;
    size_t m = (size_t)blockIdx.y;
    int n_col = (int)blockIdx.x * 8 + warp_id;
    if (m >= M) return;

    int n_sup = (p.K + 255) / 256;
    float total = (lane == 0 && n_col < p.N && has_bias && dbias) ? dev_read_f(dbias, dt_b, (size_t)n_col) : 0.0f;

    auto prefetch_q4k = [&](int stg, int sp) {{
        uint8_t* dst = sm_wq[stg][warp_id];
        if (n_col < p.N && sp < n_sup) {{
            const uint8_t* q_src = dq + ((size_t)n_col * (size_t)n_sup + (size_t)sp) * 128U;
            const uint8_t* s_src = dsc + ((size_t)n_col * (size_t)n_sup + (size_t)sp) * 16U;
            if (lane < 8) {{
                if ((((uintptr_t)q_src) & 15U) == 0U) ot_trt_cp_async16(dst + lane * 16, q_src + lane * 16, true);
                else std::memcpy(dst + lane * 16, q_src + lane * 16, 16);
            }} else if (lane == 8) {{
                if ((((uintptr_t)s_src) & 15U) == 0U) ot_trt_cp_async16(dst + 128, s_src, true);
                else std::memcpy(dst + 128, s_src, 16);
            }}
        }} else if (lane < 9) {{
            std::memset(dst + lane * 16, 0, 16);
        }}
        ot_trt_cp_async_commit();
    }};

    if (n_sup > 0) prefetch_q4k(0, 0);
    size_t a_base = m * (size_t)p.K;

    for (int sp = 0; sp < n_sup; ++sp) {{
        if (sp + 1 < n_sup) prefetch_q4k((sp + 1) & 1, sp + 1);
        int idx = (int)threadIdx.x;
        float av = (sp * 256 + idx < p.K) ? dev_read_f(da, dt_a, a_base + (size_t)(sp * 256 + idx)) : 0.0f;
        sm_a[idx] = av;
        float sub_s = av;
        for (int off = 16; off > 0; off >>= 1) sub_s += __shfl_down_sync(0xffffffffU, sub_s, off);
        if (lane == 0) sm_asum[warp_id] = sub_s;

        if (sp + 1 < n_sup) ot_trt_cp_async_wait_one();
        else ot_trt_cp_async_wait_all();
        __syncthreads();

        if (n_col < p.N) {{
            const uint8_t* w_stg = sm_wq[sp & 1][warp_id];
            float eff_sc[8], eff_min[8];
            ot_trt_q4k_decode_header(w_stg + 128, eff_sc, eff_min);
            int my_sb = lane >> 2;
            int a_off = lane * 8;
            uint32_t w32 = 0;
            std::memcpy(&w32, w_stg + lane * 4, 4);
            float dot = 0.0f;
            for (int u = 0; u < 8; ++u) {{
                float qv = (float)((w32 >> (u * 4)) & 0x0FU);
                dot = fmaf(sm_a[a_off + u], qv, dot);
            }}
            float contrib = eff_sc[my_sb] * dot;
            if ((lane & 3) == 0) contrib -= eff_min[my_sb] * sm_asum[my_sb];
            for (int off = 16; off > 0; off >>= 1) contrib += __shfl_down_sync(0xffffffffU, contrib, off);
            if (lane == 0) total += contrib;
        }}
        __syncthreads();
    }}
    if (n_col < p.N && lane == 0) {{
        dev_write_f(dy, dt_y, m * (size_t)p.N + (size_t)n_col, total);
    }}
}}

__global__ static void ot_trt_matmul_nbits_warp_gemv_kernel(
    size_t M, MatMulNBitsParams p, int is_q4k,
    const void* da, nvinfer1::DataType dt_a,
    const uint8_t* dq, const void* dsc, nvinfer1::DataType dt_sc,
    const uint8_t* dzp, int has_zp,
    const void* dbias, nvinfer1::DataType dt_b, int has_bias,
    void* dy, nvinfer1::DataType dt_y
) {{
    int warp_global = ((int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x) >> 5;
    int lane = (int)threadIdx.x & 31;
    size_t total_out = M * (size_t)p.N;
    if ((size_t)warp_global >= total_out) return;
    size_t m = (size_t)warp_global / (size_t)p.N;
    int n = (int)((size_t)warp_global % (size_t)p.N);
    int n_blks = (p.K + p.block_size - 1) / p.block_size;
    int blob_sz = (p.bits == 4) ? ((p.block_size + 1) / 2) : p.block_size;
    float def_zp = (p.bits == 4) ? 8.0f : 128.0f;
    float acc = 0.0f;

    if (is_q4k) {{
        for (int k = lane; k < p.K; k += 32) {{
            float w = eval_q4k_elem(k, n, n_blks, dq, (const uint8_t*)dsc);
            float a = dev_read_f(da, dt_a, m * (size_t)p.K + (size_t)k);
            acc = fmaf(a, w, acc);
        }}
    }} else if (p.bits == 4 && (p.block_size & 7) == 0 && (p.K & 7) == 0) {{
        int total_vec8 = p.K >> 3;
        int vec8_per_blk = p.block_size >> 3;
        for (int v8 = lane; v8 < total_vec8; v8 += 32) {{
            int blk = v8 / vec8_per_blk;
            int byte_off = (v8 - blk * vec8_per_blk) << 2;
            float sc = dev_read_f(dsc, dt_sc, (size_t)n * (size_t)n_blks + (size_t)blk);
            float zv = def_zp;
            if (has_zp && dzp) {{
                uint8_t zb = dzp[(size_t)n * (size_t)((n_blks + 1) / 2) + (size_t)(blk >> 1)];
                zv = (float)((blk & 1) ? ((zb >> 4) & 0x0F) : (zb & 0x0F));
            }}
            const uint8_t* qb = dq + ((size_t)n * (size_t)n_blks + (size_t)blk) * (size_t)blob_sz + (size_t)byte_off;
            uint32_t w32 = 0;
            std::memcpy(&w32, qb, 4);
            size_t k_base = m * (size_t)p.K + (size_t)(v8 << 3);
            float b_acc = 0.0f;
            for (int u = 0; u < 8; ++u) {{
                float qv = (float)((w32 >> (u * 4)) & 0x0FU) - zv;
                b_acc = fmaf(dev_read_f(da, dt_a, k_base + (size_t)u), qv, b_acc);
            }}
            acc = fmaf(b_acc, sc, acc);
        }}
    }} else {{
        for (int k = lane; k < p.K; k += 32) {{
            int blk = k / p.block_size;
            int off = k - blk * p.block_size;
            float sc = dev_read_f(dsc, dt_sc, (size_t)n * (size_t)n_blks + (size_t)blk);
            float zv = def_zp;
            if (has_zp && dzp) {{
                if (p.bits == 4) {{
                    uint8_t zb = dzp[(size_t)n * (size_t)((n_blks + 1) / 2) + (size_t)(blk / 2)];
                    zv = (float)((blk & 1) ? ((zb >> 4) & 0x0F) : (zb & 0x0F));
                }} else {{
                    zv = (float)dzp[(size_t)n * (size_t)n_blks + (size_t)blk];
                }}
            }}
            float w = eval_nbits_block_elem(blk, off, n, n_blks, blob_sz, p, dq, sc, zv);
            float a = dev_read_f(da, dt_a, m * (size_t)p.K + (size_t)k);
            acc = fmaf(a, w, acc);
        }}
    }}
    for (int offset = 16; offset > 0; offset >>= 1) {{
        acc += __shfl_down_sync(0xffffffffU, acc, offset);
    }}
    if (lane == 0) {{
        if (has_bias && dbias) acc += dev_read_f(dbias, dt_b, (size_t)n);
        dev_write_f(dy, dt_y, (size_t)warp_global, acc);
    }}
}}

__global__ static void ot_trt_matmul_nbits_dp4a_warp_kernel(
    size_t M, MatMulNBitsParams p,
    const void* da, nvinfer1::DataType dt_a,
    const uint8_t* dq, const void* dsc, nvinfer1::DataType dt_sc,
    const uint8_t* dzp, int has_zp,
    const void* dbias, nvinfer1::DataType dt_b, int has_bias,
    void* dy, nvinfer1::DataType dt_y
) {{
    int warp_global = ((int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x) >> 5;
    int lane = (int)threadIdx.x & 31;
    size_t total_out = M * (size_t)p.N;
    if ((size_t)warp_global >= total_out) return;
    size_t m = (size_t)warp_global / (size_t)p.N;
    int n = (int)((size_t)warp_global % (size_t)p.N);
    int n_blks = (p.K + p.block_size - 1) / p.block_size;
    int blob_sz = (p.bits == 4) ? ((p.block_size + 1) / 2) : p.block_size;
    int def_zp = (p.bits == 4) ? 8 : 128;
    float acc = 0.0f;

    for (int blk = lane; blk < n_blks; blk += 32) {{
        int k0 = blk * p.block_size;
        int vk = (k0 + p.block_size <= p.K) ? p.block_size : (p.K - k0);
        int lim = vk <= 128 ? vk : 128;
        float amax = 0.0f;
        for (int j = 0; j < lim; ++j) {{
            float av = fabsf(dev_read_f(da, dt_a, m * (size_t)p.K + (size_t)(k0 + j)));
            if (av > amax) amax = av;
        }}
        if (amax <= 1e-30f) continue;
        float a_sc = amax / 127.0f;
        float inv_a = 127.0f / amax;
        int8_t aq[128];
        int32_t a_sum = 0;
        for (int j = 0; j < lim; ++j) {{
            float v = dev_read_f(da, dt_a, m * (size_t)p.K + (size_t)(k0 + j)) * inv_a;
            int iv = (int)(v >= 0.0f ? (v + 0.5f) : (v - 0.5f));
            iv = iv > 127 ? 127 : (iv < -127 ? -127 : iv);
            aq[j] = (int8_t)iv;
            a_sum += iv;
        }}
        for (int j = lim; j < ((lim + 7) & ~7); ++j) aq[j] = 0;

        float w_sc = dev_read_f(dsc, dt_sc, (size_t)n * (size_t)n_blks + (size_t)blk);
        int zp = def_zp;
        if (has_zp && dzp) {{
            if (p.bits == 4) {{
                uint8_t zb = dzp[(size_t)n * (size_t)((n_blks + 1) / 2) + (size_t)(blk >> 1)];
                zp = (int)((blk & 1) ? ((zb >> 4) & 0x0F) : (zb & 0x0F));
            }} else {{
                zp = (int)dzp[(size_t)n * (size_t)n_blks + (size_t)blk];
            }}
        }}
        const uint8_t* qb = dq + ((size_t)n * (size_t)n_blks + (size_t)blk) * (size_t)blob_sz;
        int32_t dot_i32 = 0;
        if (p.bits == 4) {{
            int j = 0;
            for (; j + 8 <= lim; j += 8) {{
                uint32_t w32 = 0;
                std::memcpy(&w32, qb + (j >> 1), 4);
                int32_t wp_ev = (int32_t)(w32 & 0x0F0F0F0FU);
                int32_t wp_od = (int32_t)((w32 >> 4) & 0x0F0F0F0FU);
                int8_t ae[4] = {{aq[j], aq[j + 2], aq[j + 4], aq[j + 6]}};
                int8_t ao[4] = {{aq[j + 1], aq[j + 3], aq[j + 5], aq[j + 7]}};
                int32_t ap_ev = 0, ap_od = 0;
                std::memcpy(&ap_ev, ae, 4);
                std::memcpy(&ap_od, ao, 4);
                dot_i32 = ot_trt_dp4a_s8(wp_ev, ap_ev, dot_i32);
                dot_i32 = ot_trt_dp4a_s8(wp_od, ap_od, dot_i32);
            }}
            for (; j < lim; ++j) {{
                uint8_t bv = qb[j >> 1];
                int qv = (j & 1) ? ((bv >> 4) & 0x0F) : (bv & 0x0F);
                dot_i32 += qv * (int32_t)aq[j];
            }}
            dot_i32 -= zp * a_sum;
        }} else {{
            int j = 0;
            for (; j + 4 <= lim; j += 4) {{
                uint32_t u32 = 0;
                std::memcpy(&u32, qb + j, 4);
                int8_t ws[4] = {{(int8_t)((int)(u32 & 0xFFU) - 128), (int8_t)((int)((u32 >> 8) & 0xFFU) - 128),
                                 (int8_t)((int)((u32 >> 16) & 0xFFU) - 128), (int8_t)((int)((u32 >> 24) & 0xFFU) - 128)}};
                int32_t wp = 0, ap = 0;
                std::memcpy(&wp, ws, 4); std::memcpy(&ap, aq + j, 4);
                dot_i32 = ot_trt_dp4a_s8(wp, ap, dot_i32);
            }}
            for (; j < lim; ++j) dot_i32 += ((int32_t)qb[j] - 128) * (int32_t)aq[j];
            dot_i32 += (128 - zp) * a_sum;
        }}
        acc += (a_sc * w_sc) * (float)dot_i32;
    }}
    for (int offset = 16; offset > 0; offset >>= 1) acc += __shfl_down_sync(0xffffffffU, acc, offset);
    if (lane == 0) {{
        if (has_bias && dbias) acc += dev_read_f(dbias, dt_b, (size_t)n);
        dev_write_f(dy, dt_y, (size_t)warp_global, acc);
    }}
}}

__global__ static void ot_trt_matmul_nbits_wmma_tc_kernel(
    size_t M, MatMulNBitsParams p, int is_q4k,
    const void* da, nvinfer1::DataType dt_a,
    const uint8_t* dq, const void* dsc, nvinfer1::DataType dt_sc,
    const uint8_t* dzp, int has_zp,
    const void* dbias, nvinfer1::DataType dt_b, int has_bias,
    void* dy, nvinfer1::DataType dt_y
) {{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700) && defined(OT_TRT_HAS_WMMA)
    using namespace nvcuda;
    int tile_n = (int)blockIdx.x * 16;
    int tile_m = (int)blockIdx.y * 16;
    if (tile_m >= (int)M || tile_n >= p.N) return;
    int lane = (int)threadIdx.x & 31;
    int n_blks = (p.K + p.block_size - 1) / p.block_size;
    int blob_sz = (p.bits == 4) ? ((p.block_size + 1) / 2) : p.block_size;
    float def_zp = (p.bits == 4) ? 8.0f : 128.0f;

    __shared__ alignas(16) __half sh_a[2][384];
    __shared__ alignas(16) __half sh_b[2][384];
    __shared__ alignas(16) float sh_c[256];
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc_frag;
    wmma::fill_fragment(acc_frag, 0.0f);

    auto load_stage = [&](int stg, int k0) {{
        for (int idx = lane; idx < 256; idx += 32) {{
            int r = idx >> 4;
            int c = idx & 15;
            int gm = tile_m + r;
            int gk = k0 + c;
            float av = (gm < (int)M && gk < p.K) ? dev_read_f(da, dt_a, (size_t)gm * (size_t)p.K + (size_t)gk) : 0.0f;
            sh_a[stg][r * 24 + c] = __float2half(av);

            int bk = k0 + r;
            int bn = tile_n + c;
            float wv = 0.0f;
            if (bk < p.K && bn < p.N) {{
                if (is_q4k) {{
                    wv = eval_q4k_elem(bk, bn, n_blks, dq, (const uint8_t*)dsc);
                }} else {{
                    int blk = bk / p.block_size;
                    int off = bk - blk * p.block_size;
                    float sc = dev_read_f(dsc, dt_sc, (size_t)bn * (size_t)n_blks + (size_t)blk);
                    float zv = def_zp;
                    if (has_zp && dzp) {{
                        if (p.bits == 4) {{
                            uint8_t zb = dzp[(size_t)bn * (size_t)((n_blks + 1) / 2) + (size_t)(blk >> 1)];
                            zv = (float)((blk & 1) ? ((zb >> 4) & 0x0F) : (zb & 0x0F));
                        }} else {{
                            zv = (float)dzp[(size_t)bn * (size_t)n_blks + (size_t)blk];
                        }}
                    }}
                    wv = eval_nbits_block_elem(blk, off, bn, n_blks, blob_sz, p, dq, sc, zv);
                }}
            }}
            sh_b[stg][r * 24 + c] = __float2half(wv);
        }}
    }};

    int num_tiles = (p.K + 15) / 16;
    if (num_tiles > 0) {{
        load_stage(0, 0);
        __syncwarp();
        for (int t = 0; t < num_tiles; ++t) {{
            if (t + 1 < num_tiles) load_stage((t + 1) & 1, (t + 1) * 16);
            __syncwarp();
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a_frag;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> b_frag;
            wmma::load_matrix_sync(a_frag, sh_a[t & 1], 24);
            wmma::load_matrix_sync(b_frag, sh_b[t & 1], 24);
            wmma::mma_sync(acc_frag, a_frag, b_frag, acc_frag);
            __syncwarp();
        }}
    }}
    wmma::store_matrix_sync(sh_c, acc_frag, 16, wmma::mem_row_major);
    __syncwarp();
    for (int idx = lane; idx < 256; idx += 32) {{
        int r = idx >> 4;
        int c = idx & 15;
        int gm = tile_m + r;
        int gn = tile_n + c;
        if (gm < (int)M && gn < p.N) {{
            float v = sh_c[idx];
            if (has_bias && dbias) v += dev_read_f(dbias, dt_b, (size_t)gn);
            dev_write_f(dy, dt_y, (size_t)gm * (size_t)p.N + (size_t)gn, v);
        }}
    }}
#else
    (void)M; (void)p; (void)is_q4k; (void)da; (void)dt_a; (void)dq; (void)dsc; (void)dt_sc;
    (void)dzp; (void)has_zp; (void)dbias; (void)dt_b; (void)has_bias; (void)dy; (void)dt_y;
#endif
}}

__global__ static void ot_trt_matmul_nbits_tiled_kernel(
    size_t M, MatMulNBitsParams p, int is_q4k,
    const void* da, nvinfer1::DataType dt_a,
    const uint8_t* dq, const void* dsc, nvinfer1::DataType dt_sc,
    const uint8_t* dzp, int has_zp,
    const void* dbias, nvinfer1::DataType dt_b, int has_bias,
    void* dy, nvinfer1::DataType dt_y
) {{
    __shared__ float sm_a[16][33];
    int tx = (int)threadIdx.x;
    int ty = (int)threadIdx.y;
    int n = (int)blockIdx.x * 16 + tx;
    size_t m = (size_t)blockIdx.y * 16U + (size_t)ty;
    int n_blks = (p.K + p.block_size - 1) / p.block_size;
    int blob_sz = (p.bits == 4) ? ((p.block_size + 1) / 2) : p.block_size;
    float def_zp = (p.bits == 4) ? 8.0f : 128.0f;
    float acc = 0.0f;

    for (int kt = 0; kt < p.K; kt += 32) {{
        for (int c = tx; c < 32; c += 16) {{
            if (m < M && (kt + c) < p.K) sm_a[ty][c] = dev_read_f(da, dt_a, m * (size_t)p.K + (size_t)(kt + c));
            else sm_a[ty][c] = 0.0f;
        }}
        __syncthreads();
        if (m < M && n < p.N) {{
            int kend = (kt + 32 <= p.K) ? 32 : (p.K - kt);
            for (int c = 0; c < kend; ++c) {{
                int k = kt + c;
                float w = 0.0f;
                if (is_q4k) {{
                    w = eval_q4k_elem(k, n, n_blks, dq, (const uint8_t*)dsc);
                }} else {{
                    int blk = k / p.block_size;
                    int off = k - blk * p.block_size;
                    float sc = dev_read_f(dsc, dt_sc, (size_t)n * (size_t)n_blks + (size_t)blk);
                    float zv = def_zp;
                    if (has_zp && dzp) {{
                        if (p.bits == 4) {{
                            uint8_t zb = dzp[(size_t)n * (size_t)((n_blks + 1) / 2) + (size_t)(blk / 2)];
                            zv = (float)((blk & 1) ? ((zb >> 4) & 0x0F) : (zb & 0x0F));
                        }} else {{
                            zv = (float)dzp[(size_t)n * (size_t)n_blks + (size_t)blk];
                        }}
                    }}
                    w = eval_nbits_block_elem(blk, off, n, n_blks, blob_sz, p, dq, sc, zv);
                }}
                acc = fmaf(sm_a[ty][c], w, acc);
            }}
        }}
        __syncthreads();
    }}
    if (m < M && n < p.N) {{
        if (has_bias && dbias) acc += dev_read_f(dbias, dt_b, (size_t)n);
        dev_write_f(dy, dt_y, m * (size_t)p.N + (size_t)n, acc);
    }}
}}

__global__ static void ot_trt_quant_kv_splitk_part_kernel(
    int total_q, int num_splits, int B, int qh, int kvh, int sq, int skv, int hd, int vd,
    QuantKVAttnParams p,
    const void* dq, nvinfer1::DataType dt_q,
    const int8_t* dk, const int8_t* dv,
    const void* dks, nvinfer1::DataType dt_ks,
    const void* dvs, nvinfer1::DataType dt_vs,
    float* partial_ml, float* partial_o
) {{
    (void)B;
    int q_row = (int)blockIdx.x;
    int sp = (int)blockIdx.y;
    if (q_row >= total_q || sp >= num_splits || hd > 256 || vd > 256) return;
    int s_q = q_row % sq;
    int rem = q_row / sq;
    int h = rem % qh;
    int b = rem / qh;
    int kh = h / (qh / kvh);
    int past_len = (skv >= sq) ? (skv - sq) : 0;
    int max_k = p.is_causal ? (past_len + s_q + 1) : skv;
    if (max_k > skv) max_k = skv;
    int min_all = (p.window_size >= 0 && (past_len + s_q - p.window_size) > 0) ? (past_len + s_q - p.window_size) : 0;

    int chunk = (max_k + num_splits - 1) / num_splits;
    int ks = sp * chunk;
    int ke = (ks + chunk < max_k) ? (ks + chunk) : max_k;
    if (ks < min_all) ks = min_all;

    size_t p_idx = (size_t)q_row * (size_t)num_splits + (size_t)sp;
    if (ks >= ke) {{
        if (threadIdx.x == 0) {{ partial_ml[p_idx * 2U] = -1e30f; partial_ml[p_idx * 2U + 1U] = 0.0f; }}
        for (int d = (int)threadIdx.x; d < vd; d += (int)blockDim.x) partial_o[p_idx * (size_t)vd + (size_t)d] = 0.0f;
        return;
    }}

    float eff_sc = (p.scale > 0.0f) ? p.scale : rsqrtf((float)hd);
    size_t q_off = (((size_t)b * (size_t)qh + (size_t)h) * (size_t)sq + (size_t)s_q) * (size_t)hd;
    __shared__ float sm_q[256];
    __shared__ int32_t sm_qi8_pack[64];
    __shared__ float sm_qi8_scale;
    __shared__ float sm_acc[256];
    __shared__ float sm_ml[2];
    for (int d = (int)threadIdx.x; d < hd; d += (int)blockDim.x) sm_q[d] = dev_read_f(dq, dt_q, q_off + (size_t)d);
    for (int d = (int)threadIdx.x; d < vd; d += (int)blockDim.x) sm_acc[d] = 0.0f;
    if (threadIdx.x == 0) {{ sm_ml[0] = -1e30f; sm_ml[1] = 0.0f; }}
    __syncthreads();
    int use_dp4a = ((hd & 3) == 0) ? 1 : 0;
    if (use_dp4a && threadIdx.x == 0) {{
        float qm = 0.0f;
        for (int d = 0; d < hd; ++d) {{ float av = fabsf(sm_q[d]); if (av > qm) qm = av; }}
        float qsc = (qm > 1e-12f) ? (qm / 127.0f) : 1.0f;
        float qinv = 1.0f / qsc;
        sm_qi8_scale = qsc;
        for (int d4 = 0; d4 < (hd >> 2); ++d4) {{
            int8_t q4[4];
            for (int u = 0; u < 4; ++u) {{
                int qi = (int)lrintf(sm_q[d4 * 4 + u] * qinv);
                q4[u] = (int8_t)(qi < -127 ? -127 : (qi > 127 ? 127 : qi));
            }}
            std::memcpy(&sm_qi8_pack[d4], q4, 4);
        }}
    }}
    __syncthreads();

    for (int ki = ks; ki < ke; ++ki) {{
        size_t kv_idx = ((size_t)b * (size_t)kvh + (size_t)kh) * (size_t)skv + (size_t)ki;
        float ksc = dev_read_f(dks, dt_ks, kv_idx);
        float vsc = dev_read_f(dvs, dt_vs, kv_idx);
        const int8_t* kptr = dk + kv_idx * (size_t)hd;
        float pdot = 0.0f;
        if (use_dp4a) {{
            int32_t idot = 0;
            int n4 = hd >> 2;
            for (int d4 = (int)threadIdx.x; d4 < n4; d4 += (int)blockDim.x) {{
                int32_t kp = 0;
                std::memcpy(&kp, kptr + d4 * 4, 4);
                idot = ot_trt_dp4a_s8(sm_qi8_pack[d4], kp, idot);
            }}
            pdot = (float)idot * (sm_qi8_scale * ksc);
        }} else {{
            for (int d = (int)threadIdx.x; d < hd; d += (int)blockDim.x) {{
                pdot = fmaf(sm_q[d], (float)kptr[d] * ksc, pdot);
            }}
        }}
        for (int off = 16; off > 0; off >>= 1) pdot += __shfl_down_sync(0xffffffffU, pdot, off);
        __shared__ float wdots[4];
        int wid = (int)threadIdx.x >> 5;
        int lane = (int)threadIdx.x & 31;
        if (lane == 0 && wid < 4) wdots[wid] = pdot;
        __syncthreads();
        if (threadIdx.x == 0) {{
            int nw = ((int)blockDim.x + 31) >> 5;
            float dot = 0.0f;
            for (int w = 0; w < nw && w < 4; ++w) dot += wdots[w];
            float sv = dot * eff_sc;
            if (p.softcap > 0.0f) sv = p.softcap * tanhf(sv / p.softcap);
            float m_old = sm_ml[0];
            float m_new = fmaxf(m_old, sv);
            float al = (m_old <= -1e29f) ? 0.0f : expf(m_old - m_new);
            float pr = expf(sv - m_new);
            sm_ml[0] = m_new;
            sm_ml[1] = sm_ml[1] * al + pr;
            wdots[0] = al;
            wdots[1] = pr * vsc;
        }}
        __syncthreads();
        float al = wdots[0], pv_sc = wdots[1];
        const int8_t* vptr = dv + kv_idx * (size_t)vd;
        for (int d = (int)threadIdx.x; d < vd; d += (int)blockDim.x) {{
            sm_acc[d] = sm_acc[d] * al + pv_sc * (float)vptr[d];
        }}
        __syncthreads();
    }}
    if (threadIdx.x == 0) {{ partial_ml[p_idx * 2U] = sm_ml[0]; partial_ml[p_idx * 2U + 1U] = sm_ml[1]; }}
    for (int d = (int)threadIdx.x; d < vd; d += (int)blockDim.x) partial_o[p_idx * (size_t)vd + (size_t)d] = sm_acc[d];
}}

__global__ static void ot_trt_quant_kv_splitk_reduce_kernel(
    int total_q, int num_splits, int qh, int sq, int vd,
    const float* partial_ml, const float* partial_o,
    void* dy, nvinfer1::DataType dt_y
) {{
    int q_row = (int)blockIdx.x;
    if (q_row >= total_q) return;
    int s_q = q_row % sq;
    int rem = q_row / sq;
    int h = rem % qh;
    int b = rem / qh;

    float m_max = -1e30f;
    for (int sp = 0; sp < num_splits; ++sp) {{
        float ms = partial_ml[((size_t)q_row * (size_t)num_splits + (size_t)sp) * 2U];
        if (ms > m_max) m_max = ms;
    }}
    float l_sum = 0.0f;
    for (int sp = 0; sp < num_splits; ++sp) {{
        size_t pi = (size_t)q_row * (size_t)num_splits + (size_t)sp;
        float ms = partial_ml[pi * 2U], ls = partial_ml[pi * 2U + 1U];
        if (ls > 0.0f) l_sum += ls * expf(ms - m_max);
    }}
    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    size_t y_off = (((size_t)b * (size_t)qh + (size_t)h) * (size_t)sq + (size_t)s_q) * (size_t)vd;
    for (int d = (int)threadIdx.x; d < vd; d += (int)blockDim.x) {{
        float acc = 0.0f;
        if (l_sum > 0.0f) {{
            for (int sp = 0; sp < num_splits; ++sp) {{
                size_t pi = (size_t)q_row * (size_t)num_splits + (size_t)sp;
                float ms = partial_ml[pi * 2U], ls = partial_ml[pi * 2U + 1U];
                if (ls > 0.0f) acc += expf(ms - m_max) * partial_o[pi * (size_t)vd + (size_t)d];
            }}
        }}
        dev_write_f(dy, dt_y, y_off + (size_t)d, acc * inv_l);
    }}
}}

__global__ static void ot_trt_quant_kv_warp_prefill_kernel(
    size_t total_q, int B, int qh, int kvh, int sq, int skv, int hd, int vd,
    QuantKVAttnParams p,
    const void* dq, nvinfer1::DataType dt_q,
    const int8_t* dk, const int8_t* dv,
    const void* dks, nvinfer1::DataType dt_ks,
    const void* dvs, nvinfer1::DataType dt_vs,
    void* dy, nvinfer1::DataType dt_y
) {{
    (void)B;
    int warp_id = ((int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x) >> 5;
    int lane = (int)threadIdx.x & 31;
    if ((size_t)warp_id >= total_q) return;
    int s_q = warp_id % sq;
    int rem = warp_id / sq;
    int h = rem % qh;
    int b = rem / qh;
    int kh = h / (qh / kvh);
    int past_len = (skv >= sq) ? (skv - sq) : 0;
    int max_k = p.is_causal ? (past_len + s_q + 1) : skv;
    if (max_k > skv) max_k = skv;
    int min_k = (p.window_size >= 0 && (past_len + s_q - p.window_size) > 0) ? (past_len + s_q - p.window_size) : 0;
    float eff_sc = (p.scale > 0.0f) ? p.scale : rsqrtf((float)hd);

    float acc[8] = {{0.0f}};
    float m_i = -1e30f, l_i = 0.0f;
    size_t q_off = (((size_t)b * (size_t)qh + (size_t)h) * (size_t)sq + (size_t)s_q) * (size_t)hd;

    for (int ki = min_k; ki < max_k; ++ki) {{
        size_t kv_idx = ((size_t)b * (size_t)kvh + (size_t)kh) * (size_t)skv + (size_t)ki;
        float ksc = dev_read_f(dks, dt_ks, kv_idx);
        float vsc = dev_read_f(dvs, dt_vs, kv_idx);
        const int8_t* kptr = dk + kv_idx * (size_t)hd;
        float dot = 0.0f;
        for (int d = lane; d < hd; d += 32) {{
            dot = fmaf(dev_read_f(dq, dt_q, q_off + (size_t)d), (float)kptr[d] * ksc, dot);
        }}
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xffffffffU, dot, off);
        dot = __shfl_sync(0xffffffffU, dot, 0);
        float s_val = dot * eff_sc;
        if (p.softcap > 0.0f) s_val = p.softcap * tanhf(s_val / p.softcap);
        float m_new = fmaxf(m_i, s_val);
        float alpha = (m_i <= -1e29f) ? 0.0f : expf(m_i - m_new);
        float prob = expf(s_val - m_new);
        l_i = l_i * alpha + prob;
        const int8_t* vptr = dv + kv_idx * (size_t)vd;
        for (int idx = 0, d = lane; d < vd && idx < 8; d += 32, ++idx) {{
            acc[idx] = acc[idx] * alpha + prob * ((float)vptr[d] * vsc);
        }}
        m_i = m_new;
    }}
    float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    size_t y_off = (((size_t)b * (size_t)qh + (size_t)h) * (size_t)sq + (size_t)s_q) * (size_t)vd;
    for (int idx = 0, d = lane; d < vd && idx < 8; d += 32, ++idx) {{
        dev_write_f(dy, dt_y, y_off + (size_t)d, acc[idx] * inv_l);
    }}
}}
#else
static void ot_trt_matmul_nbits_host_sim(
    size_t M, MatMulNBitsParams p, int q_kind,
    const void* da, nvinfer1::DataType dt_a,
    const uint8_t* dq, const void* dsc, nvinfer1::DataType dt_sc,
    const uint8_t* dzp, int has_zp,
    const void* dbias, nvinfer1::DataType dt_b, int has_bias,
    void* dy, nvinfer1::DataType dt_y
) {{
    if (q_kind == 2) {{
        int n_sup = (p.K + 255) / 256;
        const uint8_t* ds_u8 = (const uint8_t*)dsc;
        for (size_t m = 0; m < M; ++m) {{
            for (int n = 0; n < p.N; ++n) {{
                float acc = (has_bias && dbias) ? dev_read_f(dbias, dt_b, (size_t)n) : 0.0f;
                if (p.act_quant != 0) {{
                    for (int sp = 0; sp < n_sup; ++sp) {{
                        float eff_sc[16];
                        ot_trt_q3k_decode_header(ds_u8 + ((size_t)n * (size_t)n_sup + (size_t)sp) * 14U, eff_sc);
                        const uint8_t* qb = dq + ((size_t)n * (size_t)n_sup + (size_t)sp) * 96U;
                        for (int s32 = 0; s32 < 8; ++s32) {{
                            int k32 = sp * 256 + s32 * 32;
                            if (k32 >= p.K) break;
                            int vk32 = (k32 + 32 <= p.K) ? 32 : (p.K - k32);
                            float amax = 0.0f;
                            for (int j = 0; j < vk32; ++j) {{
                                float av = std::fabs(dev_read_f(da, dt_a, m * (size_t)p.K + (size_t)(k32 + j)));
                                if (av > amax) amax = av;
                            }}
                            if (amax <= 1e-16f) continue;
                            float a_sc = amax / 127.0f, inv_a = 127.0f / amax;
                            int8_t aq[32] = {{0}};
                            for (int j = 0; j < vk32; ++j) {{
                                int iv = (int)std::lrint(dev_read_f(da, dt_a, m * (size_t)p.K + (size_t)(k32 + j)) * inv_a);
                                aq[j] = (int8_t)(iv > 127 ? 127 : (iv < -127 ? -127 : iv));
                            }}
                            for (int h = 0; h < 2; ++h) {{
                                int sb = s32 * 2 + h;
                                int k0 = k32 + h * 16;
                                if (k0 >= p.K) break;
                                int vk = (k0 + 16 <= p.K) ? 16 : (p.K - k0);
                                int8_t wq[16] = {{0}};
                                for (int j = 0; j < vk; ++j) wq[j] = ot_trt_q3k_unpack_q3(qb, sb * 16 + j);
                                int32_t dot = 0;
                                for (int j = 0; j < 16; j += 4) {{
                                    int32_t pw = 0, pa = 0;
                                    std::memcpy(&pw, wq + j, 4);
                                    std::memcpy(&pa, aq + h * 16 + j, 4);
                                    dot = ot_trt_dp4a_s8(pw, pa, dot);
                                }}
                                acc += (a_sc * eff_sc[sb]) * (float)dot;
                            }}
                        }}
                    }}
                }} else {{
                    for (int k = 0; k < p.K; ++k) acc += dev_read_f(da, dt_a, m * (size_t)p.K + (size_t)k) * eval_q3k_elem(k, n, n_sup, dq, ds_u8);
                }}
                dev_write_f(dy, dt_y, m * (size_t)p.N + (size_t)n, acc);
            }}
        }}
        return;
    }}
    if (q_kind == 3) {{
        int n_blk = (p.K + 31) / 32;
        const uint8_t* ds_u8 = (const uint8_t*)dsc;
        for (size_t m = 0; m < M; ++m) {{
            for (int n = 0; n < p.N; ++n) {{
                float acc = (has_bias && dbias) ? dev_read_f(dbias, dt_b, (size_t)n) : 0.0f;
                if (p.act_quant != 0) {{
                    for (int blk = 0; blk < n_blk; ++blk) {{
                        int k0 = blk * 32;
                        int vk = (k0 + 32 <= p.K) ? 32 : (p.K - k0);
                        float amax = 0.0f;
                        for (int j = 0; j < vk; ++j) {{
                            float av = std::fabs(dev_read_f(da, dt_a, m * (size_t)p.K + (size_t)(k0 + j)));
                            if (av > amax) amax = av;
                        }}
                        if (amax <= 1e-16f) continue;
                        float a_sc = amax / 127.0f, inv_a = 127.0f / amax;
                        int8_t aq[32] = {{0}}, wq[32] = {{0}};
                        for (int j = 0; j < vk; ++j) {{
                            int iv = (int)std::lrint(dev_read_f(da, dt_a, m * (size_t)p.K + (size_t)(k0 + j)) * inv_a);
                            aq[j] = (int8_t)(iv > 127 ? 127 : (iv < -127 ? -127 : iv));
                        }}
                        const uint8_t* qb = dq + ((size_t)n * (size_t)n_blk + (size_t)blk) * 16U;
                        for (int j = 0; j < 16; ++j) {{
                            wq[j] = ot_trt_iq4nl_lut(qb[j] & 0x0FU);
                            wq[j + 16] = ot_trt_iq4nl_lut(qb[j] >> 4);
                        }}
                        int32_t dot = 0;
                        for (int j = 0; j < vk; j += 4) {{
                            int32_t pw = 0, pa = 0;
                            std::memcpy(&pw, wq + j, 4);
                            std::memcpy(&pa, aq + j, 4);
                            dot = ot_trt_dp4a_s8(pw, pa, dot);
                        }}
                        const uint8_t* sp = ds_u8 + ((size_t)n * (size_t)n_blk + (size_t)blk) * 2U;
                        float d = ot_trt_f16_bits_to_f32((uint16_t)sp[0] | ((uint16_t)sp[1] << 8));
                        acc += (a_sc * d) * (float)dot;
                    }}
                }} else {{
                    for (int k = 0; k < p.K; ++k) acc += dev_read_f(da, dt_a, m * (size_t)p.K + (size_t)k) * eval_iq4nl_elem(k, n, n_blk, dq, ds_u8);
                }}
                dev_write_f(dy, dt_y, m * (size_t)p.N + (size_t)n, acc);
            }}
        }}
        return;
    }}
    if (q_kind == 1) {{
        int n_sup = (p.K + 255) / 256;
        const uint8_t* ds_u8 = (const uint8_t*)dsc;
        if (p.act_quant != 0) {{
            for (size_t m = 0; m < M; ++m) {{
                for (int n = 0; n < p.N; ++n) {{
                    float acc = (has_bias && dbias) ? dev_read_f(dbias, dt_b, (size_t)n) : 0.0f;
                    for (int sp = 0; sp < n_sup; ++sp) {{
                        float eff_sc[8], eff_min[8];
                        ot_trt_q4k_decode_header(ds_u8 + ((size_t)n * (size_t)n_sup + (size_t)sp) * 16U, eff_sc, eff_min);
                        const uint8_t* q_sp = dq + ((size_t)n * (size_t)n_sup + (size_t)sp) * 128U;
                        for (int sb = 0; sb < 8; ++sb) {{
                            int k0 = sp * 256 + sb * 32;
                            if (k0 >= p.K) break;
                            int vk = (k0 + 32 <= p.K) ? 32 : (p.K - k0);
                            float amax = 0.0f;
                            for (int j = 0; j < vk; ++j) {{
                                float av = std::fabs(dev_read_f(da, dt_a, m * (size_t)p.K + (size_t)(k0 + j)));
                                if (av > amax) amax = av;
                            }}
                            if (amax <= 1e-30f) continue;
                            float a_sc = amax / 127.0f, inv_a = 127.0f / amax;
                            int8_t aq[32] = {{0}};
                            int32_t asum = 0;
                            for (int j = 0; j < vk; ++j) {{
                                float v = dev_read_f(da, dt_a, m * (size_t)p.K + (size_t)(k0 + j)) * inv_a;
                                int iv = (int)(v >= 0.0f ? (v + 0.5f) : (v - 0.5f));
                                iv = iv > 127 ? 127 : (iv < -127 ? -127 : iv);
                                aq[j] = (int8_t)iv;
                                asum += iv;
                            }}
                            const uint8_t* qb = q_sp + (size_t)sb * 16U;
                            int32_t dot_i32 = 0;
                            int j = 0;
                            for (; j + 8 <= vk; j += 8) {{
                                uint32_t w32 = 0;
                                std::memcpy(&w32, qb + (j >> 1), 4);
                                int32_t wp_ev = (int32_t)(w32 & 0x0F0F0F0FU);
                                int32_t wp_od = (int32_t)((w32 >> 4) & 0x0F0F0F0FU);
                                int8_t ae[4] = {{aq[j], aq[j + 2], aq[j + 4], aq[j + 6]}};
                                int8_t ao[4] = {{aq[j + 1], aq[j + 3], aq[j + 5], aq[j + 7]}};
                                int32_t ap_ev = 0, ap_od = 0;
                                std::memcpy(&ap_ev, ae, 4);
                                std::memcpy(&ap_od, ao, 4);
                                dot_i32 = ot_trt_dp4a_s8(wp_ev, ap_ev, dot_i32);
                                dot_i32 = ot_trt_dp4a_s8(wp_od, ap_od, dot_i32);
                            }}
                            for (; j < vk; ++j) {{
                                uint8_t bv = qb[j >> 1];
                                int qv = (j & 1) ? ((bv >> 4) & 0x0F) : (bv & 0x0F);
                                dot_i32 += qv * (int32_t)aq[j];
                            }}
                            acc += a_sc * (eff_sc[sb] * (float)dot_i32 - eff_min[sb] * (float)asum);
                        }}
                    }}
                    dev_write_f(dy, dt_y, m * (size_t)p.N + (size_t)n, acc);
                }}
            }}
        }} else {{
            for (size_t m = 0; m < M; ++m) {{
                for (int n = 0; n < p.N; ++n) {{
                    float acc = (has_bias && dbias) ? dev_read_f(dbias, dt_b, (size_t)n) : 0.0f;
                    for (int k = 0; k < p.K; ++k) {{
                        acc += dev_read_f(da, dt_a, m * (size_t)p.K + (size_t)k) * eval_q4k_elem(k, n, n_sup, dq, ds_u8);
                    }}
                    dev_write_f(dy, dt_y, m * (size_t)p.N + (size_t)n, acc);
                }}
            }}
        }}
        return;
    }}

    int n_blks = (p.K + p.block_size - 1) / p.block_size;
    int blob_sz = (p.bits == 4) ? ((p.block_size + 1) / 2) : p.block_size;
    float def_zp = (p.bits == 4) ? 8.0f : 128.0f;
    if (p.act_quant != 0 && p.block_size <= 128) {{
        int i_def_zp = (p.bits == 4) ? 8 : 128;
        for (size_t m = 0; m < M; ++m) {{
            for (int n = 0; n < p.N; ++n) {{
                float acc = (has_bias && dbias) ? dev_read_f(dbias, dt_b, (size_t)n) : 0.0f;
                for (int blk = 0; blk < n_blks; ++blk) {{
                    int k0 = blk * p.block_size;
                    int vk = (k0 + p.block_size <= p.K) ? p.block_size : (p.K - k0);
                    float amax = 0.0f;
                    for (int j = 0; j < vk; ++j) {{
                        float av = std::fabs(dev_read_f(da, dt_a, m * (size_t)p.K + (size_t)(k0 + j)));
                        if (av > amax) amax = av;
                    }}
                    if (amax <= 1e-30f) continue;
                    float a_sc = amax / 127.0f, inv_a = 127.0f / amax;
                    int8_t aq[128] = {{0}};
                    int32_t a_sum = 0;
                    for (int j = 0; j < vk; ++j) {{
                        float v = dev_read_f(da, dt_a, m * (size_t)p.K + (size_t)(k0 + j)) * inv_a;
                        int iv = (int)(v >= 0.0f ? (v + 0.5f) : (v - 0.5f));
                        iv = iv > 127 ? 127 : (iv < -127 ? -127 : iv);
                        aq[j] = (int8_t)iv;
                        a_sum += iv;
                    }}
                    float w_sc = dev_read_f(dsc, dt_sc, (size_t)n * (size_t)n_blks + (size_t)blk);
                    int zp = i_def_zp;
                    if (has_zp && dzp) {{
                        if (p.bits == 4) {{
                            uint8_t zb = dzp[(size_t)n * (size_t)((n_blks + 1) / 2) + (size_t)(blk >> 1)];
                            zp = (int)((blk & 1) ? ((zb >> 4) & 0x0F) : (zb & 0x0F));
                        }} else zp = (int)dzp[(size_t)n * (size_t)n_blks + (size_t)blk];
                    }}
                    const uint8_t* qb = dq + ((size_t)n * (size_t)n_blks + (size_t)blk) * (size_t)blob_sz;
                    int32_t dot_i32 = 0;
                    if (p.bits == 4) {{
                        int j = 0;
                        for (; j + 8 <= vk; j += 8) {{
                            uint32_t w32 = 0;
                            std::memcpy(&w32, qb + (j >> 1), 4);
                            int32_t wp_ev = (int32_t)(w32 & 0x0F0F0F0FU);
                            int32_t wp_od = (int32_t)((w32 >> 4) & 0x0F0F0F0FU);
                            int8_t ae[4] = {{aq[j], aq[j + 2], aq[j + 4], aq[j + 6]}};
                            int8_t ao[4] = {{aq[j + 1], aq[j + 3], aq[j + 5], aq[j + 7]}};
                            int32_t ap_ev = 0, ap_od = 0;
                            std::memcpy(&ap_ev, ae, 4);
                            std::memcpy(&ap_od, ao, 4);
                            dot_i32 = ot_trt_dp4a_s8(wp_ev, ap_ev, dot_i32);
                            dot_i32 = ot_trt_dp4a_s8(wp_od, ap_od, dot_i32);
                        }}
                        for (; j < vk; ++j) {{
                            uint8_t bv = qb[j >> 1];
                            int qv = (j & 1) ? ((bv >> 4) & 0x0F) : (bv & 0x0F);
                            dot_i32 += qv * (int32_t)aq[j];
                        }}
                        dot_i32 -= zp * a_sum;
                    }} else {{
                        int j = 0;
                        for (; j + 4 <= vk; j += 4) {{
                            uint32_t u32 = 0;
                            std::memcpy(&u32, qb + j, 4);
                            int8_t ws[4] = {{(int8_t)((int)(u32 & 0xFFU) - 128), (int8_t)((int)((u32 >> 8) & 0xFFU) - 128),
                                             (int8_t)((int)((u32 >> 16) & 0xFFU) - 128), (int8_t)((int)((u32 >> 24) & 0xFFU) - 128)}};
                            int32_t wp = 0, ap = 0;
                            std::memcpy(&wp, ws, 4); std::memcpy(&ap, aq + j, 4);
                            dot_i32 = ot_trt_dp4a_s8(wp, ap, dot_i32);
                        }}
                        for (; j < vk; ++j) dot_i32 += ((int32_t)qb[j] - 128) * (int32_t)aq[j];
                        dot_i32 += (128 - zp) * a_sum;
                    }}
                    acc += (a_sc * w_sc) * (float)dot_i32;
                }}
                dev_write_f(dy, dt_y, m * (size_t)p.N + (size_t)n, acc);
            }}
        }}
        return;
    }}
    if (p.bits == 4 && (p.block_size & 7) == 0 && (p.K & 7) == 0) {{
        int total_vec8 = p.K >> 3;
        int vec8_per_blk = p.block_size >> 3;
        for (size_t m = 0; m < M; ++m) {{
            for (int n = 0; n < p.N; ++n) {{
                float acc = 0.0f;
                for (int v8 = 0; v8 < total_vec8; ++v8) {{
                    int blk = v8 / vec8_per_blk;
                    int byte_off = (v8 - blk * vec8_per_blk) << 2;
                    float sc = dev_read_f(dsc, dt_sc, (size_t)n * (size_t)n_blks + (size_t)blk);
                    float zv = def_zp;
                    if (has_zp && dzp) {{
                        uint8_t zb = dzp[(size_t)n * (size_t)((n_blks + 1) / 2) + (size_t)(blk >> 1)];
                        zv = (float)((blk & 1) ? ((zb >> 4) & 0x0F) : (zb & 0x0F));
                    }}
                    const uint8_t* qb = dq + ((size_t)n * (size_t)n_blks + (size_t)blk) * (size_t)blob_sz + (size_t)byte_off;
                    uint32_t w32 = 0;
                    std::memcpy(&w32, qb, 4);
                    size_t k_base = m * (size_t)p.K + (size_t)(v8 << 3);
                    float b_acc = 0.0f;
                    for (int u = 0; u < 8; ++u) {{
                        float qv = (float)((w32 >> (u * 4)) & 0x0FU) - zv;
                        b_acc += dev_read_f(da, dt_a, k_base + (size_t)u) * qv;
                    }}
                    acc += b_acc * sc;
                }}
                if (has_bias && dbias) acc += dev_read_f(dbias, dt_b, (size_t)n);
                dev_write_f(dy, dt_y, m * (size_t)p.N + (size_t)n, acc);
            }}
        }}
        return;
    }}
    for (size_t m = 0; m < M; ++m) {{
        for (int n = 0; n < p.N; ++n) {{
            float acc = 0.0f;
            for (int k = 0; k < p.K; ++k) {{
                int blk = k / p.block_size;
                int off = k - blk * p.block_size;
                float sc = dev_read_f(dsc, dt_sc, (size_t)n * (size_t)n_blks + (size_t)blk);
                float zv = def_zp;
                if (has_zp && dzp) {{
                    if (p.bits == 4) {{
                        uint8_t zb = dzp[(size_t)n * (size_t)((n_blks + 1) / 2) + (size_t)(blk / 2)];
                        zv = (float)((blk & 1) ? ((zb >> 4) & 0x0F) : (zb & 0x0F));
                    }} else {{
                        zv = (float)dzp[(size_t)n * (size_t)n_blks + (size_t)blk];
                    }}
                }}
                float w = eval_nbits_block_elem(blk, off, n, n_blks, blob_sz, p, dq, sc, zv);
                acc += dev_read_f(da, dt_a, m * (size_t)p.K + (size_t)k) * w;
            }}
            if (has_bias && dbias) acc += dev_read_f(dbias, dt_b, (size_t)n);
            dev_write_f(dy, dt_y, m * (size_t)p.N + (size_t)n, acc);
        }}
    }}
}}

static void ot_trt_quant_kv_host_sim(
    int B, int qh, int kvh, int sq, int skv, int hd, int vd,
    QuantKVAttnParams p,
    const void* dq, nvinfer1::DataType dt_q,
    const int8_t* dk, const int8_t* dv,
    const void* dks, nvinfer1::DataType dt_ks,
    const void* dvs, nvinfer1::DataType dt_vs,
    void* dy, nvinfer1::DataType dt_y
) {{
    int past_len = (skv >= sq) ? (skv - sq) : 0;
    float eff_sc = (p.scale > 0.0f) ? p.scale : (1.0f / std::sqrt((float)hd));
    std::vector<float> acc((size_t)vd, 0.0f);
    for (int b = 0; b < B; ++b) {{
        for (int h = 0; h < qh; ++h) {{
            int kh = h / (qh / kvh);
            for (int s_q = 0; s_q < sq; ++s_q) {{
                int max_k = p.is_causal ? (past_len + s_q + 1) : skv;
                if (max_k > skv) max_k = skv;
                int min_k = (p.window_size >= 0 && (past_len + s_q - p.window_size) > 0) ? (past_len + s_q - p.window_size) : 0;
                std::fill(acc.begin(), acc.end(), 0.0f);
                float m_i = -1e30f, l_i = 0.0f;
                size_t q_off = (((size_t)b * (size_t)qh + (size_t)h) * (size_t)sq + (size_t)s_q) * (size_t)hd;
                for (int ki = min_k; ki < max_k; ++ki) {{
                    size_t kv_idx = ((size_t)b * (size_t)kvh + (size_t)kh) * (size_t)skv + (size_t)ki;
                    float ksc = dev_read_f(dks, dt_ks, kv_idx);
                    float vsc = dev_read_f(dvs, dt_vs, kv_idx);
                    const int8_t* kptr = dk + kv_idx * (size_t)hd;
                    float dot = 0.0f;
                    for (int d = 0; d < hd; ++d) dot += dev_read_f(dq, dt_q, q_off + (size_t)d) * ((float)kptr[d] * ksc);
                    float sv = dot * eff_sc;
                    if (p.softcap > 0.0f) sv = p.softcap * std::tanh(sv / p.softcap);
                    float m_new = sv > m_i ? sv : m_i;
                    float al = (m_i <= -1e29f) ? 0.0f : std::exp(m_i - m_new);
                    float pr = std::exp(sv - m_new);
                    l_i = l_i * al + pr;
                    const int8_t* vptr = dv + kv_idx * (size_t)vd;
                    for (int d = 0; d < vd; ++d) acc[(size_t)d] = acc[(size_t)d] * al + pr * ((float)vptr[d] * vsc);
                    m_i = m_new;
                }}
                float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
                size_t y_off = (((size_t)b * (size_t)qh + (size_t)h) * (size_t)sq + (size_t)s_q) * (size_t)vd;
                for (int d = 0; d < vd; ++d) dev_write_f(dy, dt_y, y_off + (size_t)d, acc[(size_t)d] * inv_l);
            }}
        }}
    }}
}}
#endif

class OtMatMulNBitsPlugin final : public nvinfer1::IPluginV2DynamicExt {{
public:
    explicit OtMatMulNBitsPlugin(MatMulNBitsParams p) : m_p(p), m_ns({ns_lit}) {{}}
    OtMatMulNBitsPlugin(const void* data, size_t length) : m_ns({ns_lit}) {{
        if (data && length >= sizeof(MatMulNBitsParams)) std::memcpy(&m_p, data, sizeof(MatMulNBitsParams));
    }}

    nvinfer1::IPluginV2DynamicExt* clone() const noexcept override {{
        auto* p = new OtMatMulNBitsPlugin(m_p);
        p->setPluginNamespace(m_ns.c_str());
        return p;
    }}

    nvinfer1::DimsExprs getOutputDimensions(
        int outputIndex, const nvinfer1::DimsExprs* inputs, int nbInputs, nvinfer1::IExprBuilder& exprBuilder
    ) noexcept override {{
        (void)outputIndex; (void)nbInputs;
        nvinfer1::DimsExprs out = inputs[0];
        out.d[out.nbDims - 1] = exprBuilder.constant(m_p.N);
        return out;
    }}

    bool supportsFormatCombination(
        int pos, const nvinfer1::PluginTensorDesc* inOut, int nbInputs, int nbOutputs
    ) noexcept override {{
        (void)nbOutputs;
        const auto& desc = inOut[pos];
        if (desc.format != nvinfer1::TensorFormat::kLINEAR) return false;
        if (pos == 0) return desc.type == nvinfer1::DataType::kFLOAT || desc.type == nvinfer1::DataType::kHALF;
        if (pos == 1) return desc.type == nvinfer1::DataType::kUINT8 || desc.type == nvinfer1::DataType::kINT8;
        if (pos == 2) {{
            return desc.type == nvinfer1::DataType::kFLOAT || desc.type == nvinfer1::DataType::kHALF ||
                   desc.type == nvinfer1::DataType::kUINT8 || desc.type == nvinfer1::DataType::kINT8;
        }}
        if (pos < nbInputs) {{
            return desc.type == nvinfer1::DataType::kUINT8 || desc.type == nvinfer1::DataType::kINT8 ||
                   desc.type == nvinfer1::DataType::kFLOAT || desc.type == nvinfer1::DataType::kHALF;
        }}
        return desc.type == inOut[0].type;
    }}

    void configurePlugin(
        const nvinfer1::DynamicPluginTensorDesc* in, int nbInputs,
        const nvinfer1::DynamicPluginTensorDesc* out, int nbOutputs
    ) noexcept override {{ (void)in; (void)out; (void)nbOutputs; m_nb_inputs = nbInputs; }}

    size_t getWorkspaceSize(
        const nvinfer1::PluginTensorDesc* inputs, int nbInputs,
        const nvinfer1::PluginTensorDesc* outputs, int nbOutputs
    ) const noexcept override {{ (void)inputs; (void)nbInputs; (void)outputs; (void)nbOutputs; return 0; }}

    int enqueue(
        const nvinfer1::PluginTensorDesc* inputDesc, const nvinfer1::PluginTensorDesc* outputDesc,
        const void* const* inputs, void* const* outputs, void* workspace, cudaStream_t stream
    ) noexcept override {{
        (void)workspace;
        size_t elems_a = 1;
        for (int d = 0; d < inputDesc[0].dims.nbDims; ++d) elems_a *= (size_t)inputDesc[0].dims.d[d];
        size_t M = (m_p.K > 0) ? (elems_a / (size_t)m_p.K) : 0;
        size_t total = M * (size_t)m_p.N;
        if (total == 0) return 0;

        int has_zp = 0, has_bias = 0;
        const uint8_t* dzp = nullptr;
        const void* dbias = nullptr;
        nvinfer1::DataType dt_b = nvinfer1::DataType::kFLOAT;
        if (m_nb_inputs >= 4 && inputs[3] != nullptr) {{
            if (inputDesc[3].type == nvinfer1::DataType::kUINT8 || inputDesc[3].type == nvinfer1::DataType::kINT8) {{
                has_zp = 1; dzp = (const uint8_t*)inputs[3];
            }} else {{
                has_bias = 1; dbias = inputs[3]; dt_b = inputDesc[3].type;
            }}
        }}
        if (m_nb_inputs >= 5 && inputs[4] != nullptr) {{
            has_bias = 1; dbias = inputs[4]; dt_b = inputDesc[4].type;
        }}
        size_t elems_sc = 1;
        for (int d = 0; d < inputDesc[2].dims.nbDims; ++d) elems_sc *= (size_t)inputDesc[2].dims.d[d];
        int q_kind = ot_trt_quant_kind(m_p, inputDesc[2].type, has_zp, elems_sc);
#if defined(__CUDACC__)
        int is_q4k = (q_kind == 1) ? 1 : 0;
        if (m_p.act_quant != 0 && M >= 16 && (m_p.K % 32) == 0 &&
            (q_kind == 1 || q_kind == 3 || (q_kind == 0 && m_p.bits == 4 && (m_p.block_size == 32 || m_p.block_size == 64 || m_p.block_size == 128)))) {{
            dim3 grid((unsigned int)((m_p.N + 7) / 8), (unsigned int)((M + 15) / 16), 1U);
            ot_trt_matmul_nbits_int8_tc_mma_kernel<<<grid, 32, 0, stream>>>(
                M, m_p, q_kind, inputs[0], inputDesc[0].type,
                (const uint8_t*)inputs[1], inputs[2], inputDesc[2].type,
                dzp, has_zp, dbias, dt_b, has_bias, outputs[0], outputDesc[0].type
            );
        }} else if (m_p.act_quant != 0 && M <= 16 &&
            (is_q4k || (q_kind == 0 && m_p.bits == 4 && (m_p.block_size == 32 || m_p.block_size == 64 || m_p.block_size == 128) && (m_p.K % 32) == 0))) {{
            dim3 grid((unsigned int)((m_p.N + 7) / 8), (unsigned int)M, 1U);
            ot_trt_matmul_nbits_dp4a_cpasync_kernel<<<grid, 256, 0, stream>>>(
                M, m_p, is_q4k, inputs[0], inputDesc[0].type,
                (const uint8_t*)inputs[1], inputs[2], inputDesc[2].type,
                dzp, has_zp, dbias, dt_b, has_bias, outputs[0], outputDesc[0].type
            );
        }} else if (m_p.act_quant != 0 && !is_q4k && m_p.block_size <= 128 && M <= 8) {{
            unsigned int warps_per_block = 4;
            unsigned int threads = warps_per_block * 32;
            unsigned int blocks = (unsigned int)((total + warps_per_block - 1) / warps_per_block);
            ot_trt_matmul_nbits_dp4a_warp_kernel<<<blocks, threads, 0, stream>>>(
                M, m_p, inputs[0], inputDesc[0].type,
                (const uint8_t*)inputs[1], inputs[2], inputDesc[2].type,
                dzp, has_zp, dbias, dt_b, has_bias, outputs[0], outputDesc[0].type
            );
        }} else if (is_q4k && M <= 8) {{
            dim3 grid((unsigned int)((m_p.N + 7) / 8), (unsigned int)M, 1U);
            ot_trt_matmul_nbits_q4k_cpasync_f32_kernel<<<grid, 256, 0, stream>>>(
                M, m_p, inputs[0], inputDesc[0].type,
                (const uint8_t*)inputs[1], (const uint8_t*)inputs[2],
                dbias, dt_b, has_bias, outputs[0], outputDesc[0].type
            );
        }} else if (M <= 4) {{
            unsigned int warps_per_block = 4;
            unsigned int threads = warps_per_block * 32;
            unsigned int blocks = (unsigned int)((total + warps_per_block - 1) / warps_per_block);
            ot_trt_matmul_nbits_warp_gemv_kernel<<<blocks, threads, 0, stream>>>(
                M, m_p, is_q4k, inputs[0], inputDesc[0].type,
                (const uint8_t*)inputs[1], inputs[2], inputDesc[2].type,
                dzp, has_zp, dbias, dt_b, has_bias, outputs[0], outputDesc[0].type
            );
        }} else if (M >= 16 && (m_p.K % 16) == 0 && (m_p.N % 16) == 0) {{
            dim3 block(32, 1, 1);
            dim3 grid((unsigned int)((m_p.N + 15) / 16), (unsigned int)((M + 15) / 16), 1);
            ot_trt_matmul_nbits_wmma_tc_kernel<<<grid, block, 0, stream>>>(
                M, m_p, is_q4k, inputs[0], inputDesc[0].type,
                (const uint8_t*)inputs[1], inputs[2], inputDesc[2].type,
                dzp, has_zp, dbias, dt_b, has_bias, outputs[0], outputDesc[0].type
            );
        }} else {{
            dim3 block(16, 16, 1);
            dim3 grid((unsigned int)((m_p.N + 15) / 16), (unsigned int)((M + 15) / 16), 1);
            ot_trt_matmul_nbits_tiled_kernel<<<grid, block, 0, stream>>>(
                M, m_p, is_q4k, inputs[0], inputDesc[0].type,
                (const uint8_t*)inputs[1], inputs[2], inputDesc[2].type,
                dzp, has_zp, dbias, dt_b, has_bias, outputs[0], outputDesc[0].type
            );
        }}
        return cudaGetLastError() == cudaSuccess ? 0 : 1;
#else
        (void)stream;
        ot_trt_matmul_nbits_host_sim(
            M, m_p, q_kind, inputs[0], inputDesc[0].type,
            (const uint8_t*)inputs[1], inputs[2], inputDesc[2].type,
            dzp, has_zp, dbias, dt_b, has_bias, outputs[0], outputDesc[0].type
        );
        return 0;
#endif
    }}

    nvinfer1::DataType getOutputDataType(int index, const nvinfer1::DataType* inputTypes, int nbInputs) const noexcept override {{
        (void)index;
        m_nb_inputs = nbInputs;
        return inputTypes[0];
    }}

    const char* getPluginType() const noexcept override {{ return "MatMulNBits"; }}
    const char* getPluginVersion() const noexcept override {{ return "1"; }}
    int getNbOutputs() const noexcept override {{ return 1; }}
    int initialize() noexcept override {{ return 0; }}
    void terminate() noexcept override {{}}
    size_t getSerializationSize() const noexcept override {{ return sizeof(MatMulNBitsParams); }}
    void serialize(void* buffer) const noexcept override {{ std::memcpy(buffer, &m_p, sizeof(MatMulNBitsParams)); }}
    void destroy() noexcept override {{ delete this; }}
    void setPluginNamespace(const char* pluginNamespace) noexcept override {{ m_ns = pluginNamespace ? pluginNamespace : ""; }}
    const char* getPluginNamespace() const noexcept override {{ return m_ns.c_str(); }}

private:
    MatMulNBitsParams m_p{{}};
    mutable int m_nb_inputs = 3;
    std::string m_ns;
}};

class OtMatMulNBitsPluginCreator final : public nvinfer1::IPluginCreator {{
public:
    OtMatMulNBitsPluginCreator() : m_ns({ns_lit}) {{
        m_fields.push_back(nvinfer1::PluginField{{"K", nullptr, nvinfer1::PluginFieldType::kINT32, 1}});
        m_fields.push_back(nvinfer1::PluginField{{"N", nullptr, nvinfer1::PluginFieldType::kINT32, 1}});
        m_fields.push_back(nvinfer1::PluginField{{"block_size", nullptr, nvinfer1::PluginFieldType::kINT32, 1}});
        m_fields.push_back(nvinfer1::PluginField{{"bits", nullptr, nvinfer1::PluginFieldType::kINT32, 1}});
        m_fields.push_back(nvinfer1::PluginField{{"act_quant", nullptr, nvinfer1::PluginFieldType::kINT32, 1}});
        m_fc.nbFields = (int)m_fields.size();
        m_fc.fields = m_fields.data();
    }}

    const char* getPluginName() const noexcept override {{ return "MatMulNBits"; }}
    const char* getPluginVersion() const noexcept override {{ return "1"; }}
    const nvinfer1::PluginFieldCollection* getFieldNames() noexcept override {{ return &m_fc; }}

    nvinfer1::IPluginV2* createPlugin(const char* name, const nvinfer1::PluginFieldCollection* fc) noexcept override {{
        (void)name;
        MatMulNBitsParams p{{0, 0, 32, 4, 0}};
        if (fc) {{
            for (int i = 0; i < fc->nbFields; ++i) {{
                const auto& f = fc->fields[i];
                if (!f.name || !f.data) continue;
                if (std::strcmp(f.name, "K") == 0) p.K = *(const int32_t*)f.data;
                else if (std::strcmp(f.name, "N") == 0) p.N = *(const int32_t*)f.data;
                else if (std::strcmp(f.name, "block_size") == 0) p.block_size = *(const int32_t*)f.data;
                else if (std::strcmp(f.name, "bits") == 0) p.bits = *(const int32_t*)f.data;
                else if (std::strcmp(f.name, "act_quant") == 0) p.act_quant = *(const int32_t*)f.data;
            }}
        }}
        auto* plug = new OtMatMulNBitsPlugin(p);
        plug->setPluginNamespace(m_ns.c_str());
        return plug;
    }}

    nvinfer1::IPluginV2* deserializePlugin(const char* name, const void* serialData, size_t serialLength) noexcept override {{
        (void)name;
        auto* plug = new OtMatMulNBitsPlugin(serialData, serialLength);
        plug->setPluginNamespace(m_ns.c_str());
        return plug;
    }}

    void setPluginNamespace(const char* pluginNamespace) noexcept override {{ m_ns = pluginNamespace ? pluginNamespace : ""; }}
    const char* getPluginNamespace() const noexcept override {{ return m_ns.c_str(); }}

private:
    std::vector<nvinfer1::PluginField> m_fields;
    nvinfer1::PluginFieldCollection m_fc{{0, nullptr}};
    std::string m_ns;
}};

class OtQuantizedKVAttentionPlugin final : public nvinfer1::IPluginV2DynamicExt {{
public:
    explicit OtQuantizedKVAttentionPlugin(QuantKVAttnParams p) : m_p(p), m_ns({ns_lit}) {{}}
    OtQuantizedKVAttentionPlugin(const void* data, size_t length) : m_ns({ns_lit}) {{
        if (data && length >= sizeof(QuantKVAttnParams)) std::memcpy(&m_p, data, sizeof(QuantKVAttnParams));
    }}

    nvinfer1::IPluginV2DynamicExt* clone() const noexcept override {{
        auto* p = new OtQuantizedKVAttentionPlugin(m_p);
        p->setPluginNamespace(m_ns.c_str());
        return p;
    }}

    nvinfer1::DimsExprs getOutputDimensions(
        int outputIndex, const nvinfer1::DimsExprs* inputs, int nbInputs, nvinfer1::IExprBuilder& exprBuilder
    ) noexcept override {{
        (void)outputIndex; (void)nbInputs; (void)exprBuilder;
        nvinfer1::DimsExprs out = inputs[0];
        if (inputs[0].nbDims == 4 && inputs[2].nbDims == 4) out.d[3] = inputs[2].d[3];
        return out;
    }}

    bool supportsFormatCombination(
        int pos, const nvinfer1::PluginTensorDesc* inOut, int nbInputs, int nbOutputs
    ) noexcept override {{
        (void)nbOutputs;
        const auto& desc = inOut[pos];
        if (desc.format != nvinfer1::TensorFormat::kLINEAR) return false;
        if (pos == 0) return desc.type == nvinfer1::DataType::kFLOAT || desc.type == nvinfer1::DataType::kHALF;
        if (pos == 1 || pos == 2) return desc.type == nvinfer1::DataType::kINT8;
        if (pos < nbInputs) return desc.type == nvinfer1::DataType::kFLOAT || desc.type == nvinfer1::DataType::kHALF;
        return desc.type == inOut[0].type;
    }}

    void configurePlugin(
        const nvinfer1::DynamicPluginTensorDesc* in, int nbInputs,
        const nvinfer1::DynamicPluginTensorDesc* out, int nbOutputs
    ) noexcept override {{ (void)in; (void)nbInputs; (void)out; (void)nbOutputs; }}

    size_t getWorkspaceSize(
        const nvinfer1::PluginTensorDesc* inputs, int nbInputs,
        const nvinfer1::PluginTensorDesc* outputs, int nbOutputs
    ) const noexcept override {{
        (void)nbInputs; (void)outputs; (void)nbOutputs;
        int B = (int)(inputs[0].dims.d[0] > 0 ? inputs[0].dims.d[0] : 1);
        int qh = (inputs[0].dims.nbDims == 4) ? (int)inputs[0].dims.d[1] : m_p.q_num_heads;
        int sq = (inputs[0].dims.nbDims == 4) ? (int)inputs[0].dims.d[2] : (int)inputs[0].dims.d[1];
        int vd = (inputs[2].dims.nbDims == 4 && inputs[2].dims.d[3] > 0) ? (int)inputs[2].dims.d[3] : 256;
        if (sq > 4 || qh <= 0) return 0;
        size_t rows = (size_t)B * (size_t)qh * (size_t)(sq > 0 ? sq : 4);
        return rows * 32U * (size_t)(2 + vd) * sizeof(float) + 256U;
    }}

    int enqueue(
        const nvinfer1::PluginTensorDesc* inputDesc, const nvinfer1::PluginTensorDesc* outputDesc,
        const void* const* inputs, void* const* outputs, void* workspace, cudaStream_t stream
    ) noexcept override {{
        int B = (int)inputDesc[0].dims.d[0];
        int qh = (inputDesc[0].dims.nbDims == 4) ? (int)inputDesc[0].dims.d[1] : m_p.q_num_heads;
        int sq = (inputDesc[0].dims.nbDims == 4) ? (int)inputDesc[0].dims.d[2] : (int)inputDesc[0].dims.d[1];
        int kvh = (int)inputDesc[1].dims.d[1];
        int skv = (int)inputDesc[1].dims.d[2];
        int hd = (int)inputDesc[1].dims.d[3];
        int vd = (int)inputDesc[2].dims.d[3];
        size_t total_q = (size_t)B * (size_t)qh * (size_t)sq;
        if (total_q == 0) return 0;
#if defined(__CUDACC__)
        if (sq <= 4 && skv >= 64 && hd <= 256 && vd <= 256 && workspace != nullptr) {{
            int num_splits = (skv + 63) / 64;
            if (num_splits > 32) num_splits = 32;
            float* p_ml = (float*)workspace;
            float* p_o = p_ml + total_q * (size_t)num_splits * 2U;
            dim3 grid((unsigned int)total_q, (unsigned int)num_splits, 1U);
            ot_trt_quant_kv_splitk_part_kernel<<<grid, 128, 0, stream>>>(
                (int)total_q, num_splits, B, qh, kvh, sq, skv, hd, vd, m_p,
                inputs[0], inputDesc[0].type,
                (const int8_t*)inputs[1], (const int8_t*)inputs[2],
                inputs[3], inputDesc[3].type, inputs[4], inputDesc[4].type,
                p_ml, p_o
            );
            ot_trt_quant_kv_splitk_reduce_kernel<<<(unsigned int)total_q, 128, 0, stream>>>(
                (int)total_q, num_splits, qh, sq, vd, p_ml, p_o, outputs[0], outputDesc[0].type
            );
        }} else {{
            unsigned int warps_per_blk = 4;
            unsigned int threads = warps_per_blk * 32;
            unsigned int blocks = (unsigned int)((total_q + warps_per_blk - 1) / warps_per_blk);
            ot_trt_quant_kv_warp_prefill_kernel<<<blocks, threads, 0, stream>>>(
                total_q, B, qh, kvh, sq, skv, hd, vd, m_p,
                inputs[0], inputDesc[0].type,
                (const int8_t*)inputs[1], (const int8_t*)inputs[2],
                inputs[3], inputDesc[3].type, inputs[4], inputDesc[4].type,
                outputs[0], outputDesc[0].type
            );
        }}
        return cudaGetLastError() == cudaSuccess ? 0 : 1;
#else
        (void)workspace;
        (void)stream;
        ot_trt_quant_kv_host_sim(
            B, qh, kvh, sq, skv, hd, vd, m_p,
            inputs[0], inputDesc[0].type,
            (const int8_t*)inputs[1], (const int8_t*)inputs[2],
            inputs[3], inputDesc[3].type, inputs[4], inputDesc[4].type,
            outputs[0], outputDesc[0].type
        );
        return 0;
#endif
    }}

    nvinfer1::DataType getOutputDataType(int index, const nvinfer1::DataType* inputTypes, int nbInputs) const noexcept override {{
        (void)index; (void)nbInputs;
        return inputTypes[0];
    }}

    const char* getPluginType() const noexcept override {{ return "QuantizedKVAttention"; }}
    const char* getPluginVersion() const noexcept override {{ return "1"; }}
    int getNbOutputs() const noexcept override {{ return 1; }}
    int initialize() noexcept override {{ return 0; }}
    void terminate() noexcept override {{}}
    size_t getSerializationSize() const noexcept override {{ return sizeof(QuantKVAttnParams); }}
    void serialize(void* buffer) const noexcept override {{ std::memcpy(buffer, &m_p, sizeof(QuantKVAttnParams)); }}
    void destroy() noexcept override {{ delete this; }}
    void setPluginNamespace(const char* pluginNamespace) noexcept override {{ m_ns = pluginNamespace ? pluginNamespace : ""; }}
    const char* getPluginNamespace() const noexcept override {{ return m_ns.c_str(); }}

private:
    QuantKVAttnParams m_p{{}};
    std::string m_ns;
}};

class OtQuantizedKVAttentionPluginCreator final : public nvinfer1::IPluginCreator {{
public:
    OtQuantizedKVAttentionPluginCreator() : m_ns({ns_lit}) {{
        m_fields.push_back(nvinfer1::PluginField{{"q_num_heads", nullptr, nvinfer1::PluginFieldType::kINT32, 1}});
        m_fields.push_back(nvinfer1::PluginField{{"kv_num_heads", nullptr, nvinfer1::PluginFieldType::kINT32, 1}});
        m_fields.push_back(nvinfer1::PluginField{{"is_causal", nullptr, nvinfer1::PluginFieldType::kINT32, 1}});
        m_fields.push_back(nvinfer1::PluginField{{"window_size", nullptr, nvinfer1::PluginFieldType::kINT32, 1}});
        m_fields.push_back(nvinfer1::PluginField{{"scale", nullptr, nvinfer1::PluginFieldType::kFLOAT32, 1}});
        m_fields.push_back(nvinfer1::PluginField{{"softcap", nullptr, nvinfer1::PluginFieldType::kFLOAT32, 1}});
        m_fc.nbFields = (int)m_fields.size();
        m_fc.fields = m_fields.data();
    }}

    const char* getPluginName() const noexcept override {{ return "QuantizedKVAttention"; }}
    const char* getPluginVersion() const noexcept override {{ return "1"; }}
    const nvinfer1::PluginFieldCollection* getFieldNames() noexcept override {{ return &m_fc; }}

    nvinfer1::IPluginV2* createPlugin(const char* name, const nvinfer1::PluginFieldCollection* fc) noexcept override {{
        (void)name;
        QuantKVAttnParams p{{1, 1, 1, -1, 0.0f, 0.0f}};
        if (fc) {{
            for (int i = 0; i < fc->nbFields; ++i) {{
                const auto& f = fc->fields[i];
                if (!f.name || !f.data) continue;
                if (std::strcmp(f.name, "q_num_heads") == 0) p.q_num_heads = *(const int32_t*)f.data;
                else if (std::strcmp(f.name, "kv_num_heads") == 0) p.kv_num_heads = *(const int32_t*)f.data;
                else if (std::strcmp(f.name, "is_causal") == 0) p.is_causal = *(const int32_t*)f.data;
                else if (std::strcmp(f.name, "window_size") == 0) p.window_size = *(const int32_t*)f.data;
                else if (std::strcmp(f.name, "scale") == 0) p.scale = *(const float*)f.data;
                else if (std::strcmp(f.name, "softcap") == 0) p.softcap = *(const float*)f.data;
            }}
        }}
        auto* plug = new OtQuantizedKVAttentionPlugin(p);
        plug->setPluginNamespace(m_ns.c_str());
        return plug;
    }}

    nvinfer1::IPluginV2* deserializePlugin(const char* name, const void* serialData, size_t serialLength) noexcept override {{
        (void)name;
        auto* plug = new OtQuantizedKVAttentionPlugin(serialData, serialLength);
        plug->setPluginNamespace(m_ns.c_str());
        return plug;
    }}

    void setPluginNamespace(const char* pluginNamespace) noexcept override {{ m_ns = pluginNamespace ? pluginNamespace : ""; }}
    const char* getPluginNamespace() const noexcept override {{ return m_ns.c_str(); }}

private:
    std::vector<nvinfer1::PluginField> m_fields;
    nvinfer1::PluginFieldCollection m_fc{{0, nullptr}};
    std::string m_ns;
}};

#if defined(__CUDACC__)
__global__ static void ot_trt_flash_attn2_tiled_kernel(
    int rank, int B, int qh, int kvh, int sq, int skv, int hd, int vd,
    QuantKVAttnParams p,
    const void* dq, nvinfer1::DataType dt_q,
    const void* dk, nvinfer1::DataType dt_k,
    const void* dv, nvinfer1::DataType dt_v,
    void* dy, nvinfer1::DataType dt_y
) {{
    __shared__ float sm_k[32][132];
    __shared__ float sm_v[32][132];
    int warp_id = (int)threadIdx.x >> 5;
    int lane = (int)threadIdx.x & 31;
    int bh_idx = (int)blockIdx.y;
    int q_tile = (int)blockIdx.x * 16;
    int b = bh_idx / qh;
    int h = bh_idx % qh;
    if (b >= B || hd > 128 || vd > 128) return;
    int kh = h / (qh / kvh);
    int past_len = (skv >= sq) ? (skv - sq) : 0;
    float eff_sc = (p.scale > 0.0f) ? p.scale : rsqrtf((float)hd);

    for (int qr = warp_id; qr < 16; qr += 4) {{
        int s_q = q_tile + qr;
        bool q_ok = (s_q < sq);
        float q_reg[4] = {{0.0f, 0.0f, 0.0f, 0.0f}};
        float o_reg[4] = {{0.0f, 0.0f, 0.0f, 0.0f}};
        if (q_ok) {{
            size_t q_off = (rank == 4)
                ? ((((size_t)b * (size_t)qh + (size_t)h) * (size_t)sq + (size_t)s_q) * (size_t)hd)
                : ((((size_t)b * (size_t)sq + (size_t)s_q) * (size_t)qh + (size_t)h) * (size_t)hd);
            for (int u = 0, d = lane; d < hd && u < 4; d += 32, ++u) q_reg[u] = dev_read_f(dq, dt_q, q_off + (size_t)d);
        }}
        float m_i = -1e30f, l_i = 0.0f;
        int max_k = p.is_causal ? (past_len + s_q + 1) : skv;
        if (max_k > skv) max_k = skv;
        int min_k = (p.window_size >= 0 && (past_len + s_q - p.window_size) > 0) ? (past_len + s_q - p.window_size) : 0;

        for (int kt0 = 0; kt0 < skv; kt0 += 32) {{
            __syncthreads();
            int tlen = (kt0 + 32 <= skv) ? 32 : (skv - kt0);
            for (int idx = (int)threadIdx.x; idx < tlen * hd; idx += 128) {{
                int r = idx / hd, c = idx % hd, ki = kt0 + r;
                size_t koff = (rank == 4)
                    ? ((((size_t)b * (size_t)kvh + (size_t)kh) * (size_t)skv + (size_t)ki) * (size_t)hd + (size_t)c)
                    : ((((size_t)b * (size_t)skv + (size_t)ki) * (size_t)kvh + (size_t)kh) * (size_t)hd + (size_t)c);
                sm_k[r][c] = dev_read_f(dk, dt_k, koff);
            }}
            for (int idx = (int)threadIdx.x; idx < tlen * vd; idx += 128) {{
                int r = idx / vd, c = idx % vd, ki = kt0 + r;
                size_t voff = (rank == 4)
                    ? ((((size_t)b * (size_t)kvh + (size_t)kh) * (size_t)skv + (size_t)ki) * (size_t)vd + (size_t)c)
                    : ((((size_t)b * (size_t)skv + (size_t)ki) * (size_t)kvh + (size_t)kh) * (size_t)vd + (size_t)c);
                sm_v[r][c] = dev_read_f(dv, dt_v, voff);
            }}
            __syncthreads();
            if (q_ok) {{
                for (int r = 0; r < tlen; ++r) {{
                    int ki = kt0 + r;
                    if (ki < min_k || ki >= max_k) continue;
                    float dot = 0.0f;
                    for (int u = 0, d = lane; d < hd && u < 4; d += 32, ++u) dot = fmaf(q_reg[u], sm_k[r][d], dot);
                    for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xffffffffU, dot, off);
                    dot = __shfl_sync(0xffffffffU, dot, 0);
                    float sv = dot * eff_sc;
                    if (p.softcap > 0.0f) sv = p.softcap * tanhf(sv / p.softcap);
                    float mn = fmaxf(m_i, sv);
                    float al = (m_i <= -1e29f) ? 0.0f : expf(m_i - mn);
                    float pr = expf(sv - mn);
                    l_i = l_i * al + pr;
                    for (int u = 0, d = lane; d < vd && u < 4; d += 32, ++u) o_reg[u] = o_reg[u] * al + pr * sm_v[r][d];
                    m_i = mn;
                }}
            }}
        }}
        if (q_ok) {{
            float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
            size_t y_off = (rank == 4)
                ? ((((size_t)b * (size_t)qh + (size_t)h) * (size_t)sq + (size_t)s_q) * (size_t)vd)
                : ((((size_t)b * (size_t)sq + (size_t)s_q) * (size_t)qh + (size_t)h) * (size_t)vd);
            for (int u = 0, d = lane; d < vd && u < 4; d += 32, ++u) dev_write_f(dy, dt_y, y_off + (size_t)d, o_reg[u] * inv_l);
        }}
    }}
}}
#else
static void ot_trt_flash_attn_host_sim(
    int rank, int B, int qh, int kvh, int sq, int skv, int hd, int vd,
    QuantKVAttnParams p,
    const void* dq, nvinfer1::DataType dt_q,
    const void* dk, nvinfer1::DataType dt_k,
    const void* dv, nvinfer1::DataType dt_v,
    void* dy, nvinfer1::DataType dt_y
) {{
    int past_len = (skv >= sq) ? (skv - sq) : 0;
    float eff_sc = (p.scale > 0.0f) ? p.scale : (1.0f / std::sqrt((float)hd));
    std::vector<float> acc((size_t)vd, 0.0f);
    for (int b = 0; b < B; ++b) {{
        for (int h = 0; h < qh; ++h) {{
            int kh = h / (qh / kvh);
            for (int s_q = 0; s_q < sq; ++s_q) {{
                int max_k = p.is_causal ? (past_len + s_q + 1) : skv;
                if (max_k > skv) max_k = skv;
                int min_k = (p.window_size >= 0 && (past_len + s_q - p.window_size) > 0) ? (past_len + s_q - p.window_size) : 0;
                std::fill(acc.begin(), acc.end(), 0.0f);
                float m_i = -1e30f, l_i = 0.0f;
                size_t q_off = (rank == 4)
                    ? ((((size_t)b * (size_t)qh + (size_t)h) * (size_t)sq + (size_t)s_q) * (size_t)hd)
                    : ((((size_t)b * (size_t)sq + (size_t)s_q) * (size_t)qh + (size_t)h) * (size_t)hd);
                for (int ki = min_k; ki < max_k; ++ki) {{
                    size_t k_off = (rank == 4)
                        ? ((((size_t)b * (size_t)kvh + (size_t)kh) * (size_t)skv + (size_t)ki) * (size_t)hd)
                        : ((((size_t)b * (size_t)skv + (size_t)ki) * (size_t)kvh + (size_t)kh) * (size_t)hd);
                    size_t v_off = (rank == 4)
                        ? ((((size_t)b * (size_t)kvh + (size_t)kh) * (size_t)skv + (size_t)ki) * (size_t)vd)
                        : ((((size_t)b * (size_t)skv + (size_t)ki) * (size_t)kvh + (size_t)kh) * (size_t)vd);
                    float dot = 0.0f;
                    for (int d = 0; d < hd; ++d) dot += dev_read_f(dq, dt_q, q_off + (size_t)d) * dev_read_f(dk, dt_k, k_off + (size_t)d);
                    float sv = dot * eff_sc;
                    if (p.softcap > 0.0f) sv = p.softcap * std::tanh(sv / p.softcap);
                    float mn = sv > m_i ? sv : m_i;
                    float al = (m_i <= -1e29f) ? 0.0f : std::exp(m_i - mn);
                    float pr = std::exp(sv - mn);
                    l_i = l_i * al + pr;
                    for (int d = 0; d < vd; ++d) acc[(size_t)d] = acc[(size_t)d] * al + pr * dev_read_f(dv, dt_v, v_off + (size_t)d);
                    m_i = mn;
                }}
                float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
                size_t y_off = (rank == 4)
                    ? ((((size_t)b * (size_t)qh + (size_t)h) * (size_t)sq + (size_t)s_q) * (size_t)vd)
                    : ((((size_t)b * (size_t)sq + (size_t)s_q) * (size_t)qh + (size_t)h) * (size_t)vd);
                for (int d = 0; d < vd; ++d) dev_write_f(dy, dt_y, y_off + (size_t)d, acc[(size_t)d] * inv_l);
            }}
        }}
    }}
}}
#endif

class OtFlashAttentionPlugin final : public nvinfer1::IPluginV2DynamicExt {{
public:
    explicit OtFlashAttentionPlugin(QuantKVAttnParams p) : m_p(p), m_ns({ns_lit}) {{}}
    OtFlashAttentionPlugin(const void* data, size_t length) : m_ns({ns_lit}) {{
        if (data && length >= sizeof(QuantKVAttnParams)) std::memcpy(&m_p, data, sizeof(QuantKVAttnParams));
    }}

    nvinfer1::IPluginV2DynamicExt* clone() const noexcept override {{
        auto* p = new OtFlashAttentionPlugin(m_p);
        p->setPluginNamespace(m_ns.c_str());
        return p;
    }}

    nvinfer1::DimsExprs getOutputDimensions(
        int outputIndex, const nvinfer1::DimsExprs* inputs, int nbInputs, nvinfer1::IExprBuilder& exprBuilder
    ) noexcept override {{
        (void)outputIndex; (void)nbInputs;
        nvinfer1::DimsExprs out = inputs[0];
        if (inputs[0].nbDims == 4 && inputs[2].nbDims == 4) out.d[3] = inputs[2].d[3];
        else if (inputs[0].nbDims == 3) {{
            (void)exprBuilder;
            int qh = m_p.q_num_heads > 0 ? m_p.q_num_heads : 1;
            int kvh = m_p.kv_num_heads > 0 ? m_p.kv_num_heads : qh;
            if (qh == kvh) out.d[2] = inputs[2].d[2];
        }}
        return out;
    }}

    bool supportsFormatCombination(
        int pos, const nvinfer1::PluginTensorDesc* inOut, int nbInputs, int nbOutputs
    ) noexcept override {{
        (void)nbInputs; (void)nbOutputs;
        const auto& desc = inOut[pos];
        if (desc.format != nvinfer1::TensorFormat::kLINEAR) return false;
        if (pos == 0) return desc.type == nvinfer1::DataType::kFLOAT || desc.type == nvinfer1::DataType::kHALF;
        return desc.type == inOut[0].type;
    }}

    void configurePlugin(
        const nvinfer1::DynamicPluginTensorDesc* in, int nbInputs,
        const nvinfer1::DynamicPluginTensorDesc* out, int nbOutputs
    ) noexcept override {{ (void)in; (void)nbInputs; (void)out; (void)nbOutputs; }}

    size_t getWorkspaceSize(
        const nvinfer1::PluginTensorDesc* inputs, int nbInputs,
        const nvinfer1::PluginTensorDesc* outputs, int nbOutputs
    ) const noexcept override {{ (void)inputs; (void)nbInputs; (void)outputs; (void)nbOutputs; return 0; }}

    int enqueue(
        const nvinfer1::PluginTensorDesc* inputDesc, const nvinfer1::PluginTensorDesc* outputDesc,
        const void* const* inputs, void* const* outputs, void* workspace, cudaStream_t stream
    ) noexcept override {{
        (void)workspace;
        int rank = inputDesc[0].dims.nbDims;
        int B = (int)inputDesc[0].dims.d[0];
        int qh = (rank == 4) ? (int)inputDesc[0].dims.d[1] : (m_p.q_num_heads > 0 ? m_p.q_num_heads : 1);
        int kvh = (rank == 4) ? (int)inputDesc[1].dims.d[1] : (m_p.kv_num_heads > 0 ? m_p.kv_num_heads : qh);
        int sq = (rank == 4) ? (int)inputDesc[0].dims.d[2] : (int)inputDesc[0].dims.d[1];
        int skv = (rank == 4) ? (int)inputDesc[1].dims.d[2] : (int)inputDesc[1].dims.d[1];
        int hd = (rank == 4) ? (int)inputDesc[0].dims.d[3] : ((int)inputDesc[0].dims.d[2] / qh);
        int vd = (rank == 4) ? (int)inputDesc[2].dims.d[3] : ((int)inputDesc[2].dims.d[2] / kvh);
        if (B <= 0 || sq <= 0 || skv <= 0) return 0;
#if defined(__CUDACC__)
        dim3 grid((unsigned int)((sq + 15) / 16), (unsigned int)(B * qh), 1U);
        ot_trt_flash_attn2_tiled_kernel<<<grid, 128, 0, stream>>>(
            rank, B, qh, kvh, sq, skv, hd, vd, m_p,
            inputs[0], inputDesc[0].type, inputs[1], inputDesc[1].type, inputs[2], inputDesc[2].type,
            outputs[0], outputDesc[0].type
        );
        return cudaGetLastError() == cudaSuccess ? 0 : 1;
#else
        (void)stream;
        ot_trt_flash_attn_host_sim(
            rank, B, qh, kvh, sq, skv, hd, vd, m_p,
            inputs[0], inputDesc[0].type, inputs[1], inputDesc[1].type, inputs[2], inputDesc[2].type,
            outputs[0], outputDesc[0].type
        );
        return 0;
#endif
    }}

    nvinfer1::DataType getOutputDataType(int index, const nvinfer1::DataType* inputTypes, int nbInputs) const noexcept override {{
        (void)index; (void)nbInputs;
        return inputTypes[0];
    }}

    const char* getPluginType() const noexcept override {{ return "FlashAttention"; }}
    const char* getPluginVersion() const noexcept override {{ return "1"; }}
    int getNbOutputs() const noexcept override {{ return 1; }}
    int initialize() noexcept override {{ return 0; }}
    void terminate() noexcept override {{}}
    size_t getSerializationSize() const noexcept override {{ return sizeof(QuantKVAttnParams); }}
    void serialize(void* buffer) const noexcept override {{ std::memcpy(buffer, &m_p, sizeof(QuantKVAttnParams)); }}
    void destroy() noexcept override {{ delete this; }}
    void setPluginNamespace(const char* pluginNamespace) noexcept override {{ m_ns = pluginNamespace ? pluginNamespace : ""; }}
    const char* getPluginNamespace() const noexcept override {{ return m_ns.c_str(); }}

private:
    QuantKVAttnParams m_p{{}};
    std::string m_ns;
}};

class OtFlashAttentionPluginCreator final : public nvinfer1::IPluginCreator {{
public:
    OtFlashAttentionPluginCreator() : m_ns({ns_lit}) {{
        m_fields.push_back(nvinfer1::PluginField{{"q_num_heads", nullptr, nvinfer1::PluginFieldType::kINT32, 1}});
        m_fields.push_back(nvinfer1::PluginField{{"kv_num_heads", nullptr, nvinfer1::PluginFieldType::kINT32, 1}});
        m_fields.push_back(nvinfer1::PluginField{{"is_causal", nullptr, nvinfer1::PluginFieldType::kINT32, 1}});
        m_fields.push_back(nvinfer1::PluginField{{"window_size", nullptr, nvinfer1::PluginFieldType::kINT32, 1}});
        m_fields.push_back(nvinfer1::PluginField{{"scale", nullptr, nvinfer1::PluginFieldType::kFLOAT32, 1}});
        m_fields.push_back(nvinfer1::PluginField{{"softcap", nullptr, nvinfer1::PluginFieldType::kFLOAT32, 1}});
        m_fc.nbFields = (int)m_fields.size();
        m_fc.fields = m_fields.data();
    }}

    const char* getPluginName() const noexcept override {{ return "FlashAttention"; }}
    const char* getPluginVersion() const noexcept override {{ return "1"; }}
    const nvinfer1::PluginFieldCollection* getFieldNames() noexcept override {{ return &m_fc; }}

    nvinfer1::IPluginV2* createPlugin(const char* name, const nvinfer1::PluginFieldCollection* fc) noexcept override {{
        (void)name;
        QuantKVAttnParams p{{1, 1, 1, -1, 0.0f, 0.0f}};
        if (fc) {{
            for (int i = 0; i < fc->nbFields; ++i) {{
                const auto& f = fc->fields[i];
                if (!f.name || !f.data) continue;
                if (std::strcmp(f.name, "q_num_heads") == 0) p.q_num_heads = *(const int32_t*)f.data;
                else if (std::strcmp(f.name, "kv_num_heads") == 0) p.kv_num_heads = *(const int32_t*)f.data;
                else if (std::strcmp(f.name, "is_causal") == 0) p.is_causal = *(const int32_t*)f.data;
                else if (std::strcmp(f.name, "window_size") == 0) p.window_size = *(const int32_t*)f.data;
                else if (std::strcmp(f.name, "scale") == 0) p.scale = *(const float*)f.data;
                else if (std::strcmp(f.name, "softcap") == 0) p.softcap = *(const float*)f.data;
            }}
        }}
        auto* plug = new OtFlashAttentionPlugin(p);
        plug->setPluginNamespace(m_ns.c_str());
        return plug;
    }}

    nvinfer1::IPluginV2* deserializePlugin(const char* name, const void* serialData, size_t serialLength) noexcept override {{
        (void)name;
        auto* plug = new OtFlashAttentionPlugin(serialData, serialLength);
        plug->setPluginNamespace(m_ns.c_str());
        return plug;
    }}

    void setPluginNamespace(const char* pluginNamespace) noexcept override {{ m_ns = pluginNamespace ? pluginNamespace : ""; }}
    const char* getPluginNamespace() const noexcept override {{ return m_ns.c_str(); }}

private:
    std::vector<nvinfer1::PluginField> m_fields;
    nvinfer1::PluginFieldCollection m_fc{{0, nullptr}};
    std::string m_ns;
}};

REGISTER_TENSORRT_PLUGIN(OtMatMulNBitsPluginCreator);
REGISTER_TENSORRT_PLUGIN(OtQuantizedKVAttentionPluginCreator);
REGISTER_TENSORRT_PLUGIN(OtFlashAttentionPluginCreator);

}}

extern "C" bool initLibOtTrtPlugins(void* logger, const char* libNamespace) {{
    (void)logger;
    static ot_trt_llm::OtMatMulNBitsPluginCreator c_nbits;
    static ot_trt_llm::OtQuantizedKVAttentionPluginCreator c_qkv;
    static ot_trt_llm::OtFlashAttentionPluginCreator c_fa;
    if (libNamespace) {{
        c_nbits.setPluginNamespace(libNamespace);
        c_qkv.setPluginNamespace(libNamespace);
        c_fa.setPluginNamespace(libNamespace);
    }}
    using namespace nvinfer1;
    auto* reg = getPluginRegistry();
    if (!reg) return false;
    reg->registerCreator(c_nbits, libNamespace ? libNamespace : "");
    reg->registerCreator(c_qkv, libNamespace ? libNamespace : "");
    reg->registerCreator(c_fa, libNamespace ? libNamespace : "");
    return true;
}}

#if defined(__GNUC__) && defined(NV_TENSORRT_MAJOR) && NV_TENSORRT_MAJOR >= 10
#pragma GCC diagnostic pop
#endif
"""


def write_trt_llm_plugins_project(output_dir: str | Path, *, plugin_namespace: str = "", arch: str = "sm_87") -> dict:
    out_d = Path(output_dir)
    out_d.mkdir(parents=True, exist_ok=True)
    cu_path = out_d / "ot_trt_llm_plugins.cu"
    mk_path = out_d / "Makefile"
    cu_src = generate_trt_llm_plugins_source(plugin_namespace=plugin_namespace)
    cu_path.write_text(cu_src, encoding="utf-8")
    mk_src = (
        "NVCC ?= nvcc\n"
        f"CUDA_ARCH ?= {arch}\n"
        "TRT_INC ?= /usr/include/aarch64-linux-gnu\n"
        "TRT_LIB ?= /usr/lib/aarch64-linux-gnu\n"
        "TARGET = libot_trt_plugins.so\n\n"
        "all: $(TARGET)\n\n"
        "$(TARGET): ot_trt_llm_plugins.cu\n"
        "\t$(NVCC) -std=c++20 -O3 -arch=$(CUDA_ARCH) -Xcompiler -fPIC -shared "
        "-I$(TRT_INC) $< -o $@ -L$(TRT_LIB) -lnvinfer\n\n"
        "clean:\n"
        "\trm -f $(TARGET)\n"
    )
    mk_path.write_text(mk_src, encoding="utf-8")
    return {
        "source_path": str(cu_path),
        "makefile_path": str(mk_path),
        "plugins": ["MatMulNBits", "QuantizedKVAttention", "FlashAttention"],
    }
